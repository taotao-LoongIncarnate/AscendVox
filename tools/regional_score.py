#!/usr/bin/env python3
"""Offline WER, CER and optional critical phrase coverage by evaluation group. Reads the output of Direct batch."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import json
import re
import sys
import unicodedata


def words(text):
    normalized = unicodedata.normalize("NFC", text).casefold()
    return "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in normalized).split()


def _literal(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def _boundary(outside, numeric, left=False):
    """Read outwards from a phrase edge. Keep numeric fragments out of a match."""
    if not outside:
        return True
    if unicodedata.category(outside[0])[0] in "LMN" or outside[0] == "_":
        return False
    if not numeric:
        return not (outside[0] in "'’" and outside[1:2].isalpha())
    if left and outside[0] in ".,٫":  # .50 must not pass as 50
        return False
    # Allow ordinary punctuation, but reject a longer number, date or phone.
    rest = outside.lstrip(" .,:/()'’‐‑–—⁄٫٬")
    return not rest or not (rest[0].isnumeric() or rest[0] in "+-−%‰" or unicodedata.category(rest[0]) == "Sc")


def _end(text, phrase, start):
    numeric = any(c.isnumeric() for c in phrase)
    pos = text.find(phrase, start)
    while pos >= 0:
        end = pos + len(phrase)
        if _boundary(text[:pos][::-1], numeric, left=True) and _boundary(text[end:], numeric):
            return end
        pos = text.find(phrase, pos + 1)
    return len(text) + 1


def _phrases(ref, line):
    slots = ref["critical_phrases"]
    text = _literal(ref["reference"])
    error = f"invalid critical_phrases on reference line {line}"
    if not isinstance(slots, list) or not slots:
        raise ValueError(error)
    result, start = [], 0
    for index, slot in enumerate(slots, 1):
        choices = [slot] if isinstance(slot, str) else slot
        if not isinstance(choices, list) or not choices or any(
            not isinstance(s, str) or not any(c.isalnum() for c in s) for s in choices
        ):
            raise ValueError(error)
        variants = [_literal(s) for s in choices]
        start = _end(text, variants[0], start)
        if start > len(text):
            raise ValueError(f"{error}. First form of item {index} must occur in order in the reference")
        result.append(variants)
    return result


def _matched(text, slots):
    # ends[k] is the earliest end of k ordered, non-overlapping matches.
    text, ends = _literal(text), [0]
    for choices in slots:
        best = ends + [len(text) + 1]
        for count, start in enumerate(ends, 1):
            hit = min(_end(text, s, start) for s in choices)
            best[count] = min(best[count], hit)
        if best[-1] > len(text):
            best.pop()
        ends = best
    return len(ends) - 1


def edits(x, y):
    """Exact unit-cost Levenshtein distance for word lists or Unicode strings."""
    if x == y:
        return 0
    if len(x) < len(y):
        x, y = y, x
    # Equal leading and trailing symbols contribute zero to the optimum.
    # Most calibration trials agree on almost the whole transcript.
    start = 0
    while start < len(y) and x[start] == y[start]:
        start += 1
    end_x, end_y = len(x), len(y)
    while end_y > start and x[end_x - 1] == y[end_y - 1]:
        end_x -= 1
        end_y -= 1
    if end_y == start:
        return end_x - start
    x, y = x[start:end_x], y[start:end_y]
    last = list(range(len(y) + 1))
    for i, a in enumerate(x, 1):
        row = [i]
        for j, b in enumerate(y, 1):
            row.append(min(last[j] + 1, row[-1] + 1, last[j - 1] + (a != b)))
        last = row
    return last[-1]


def rows(path):
    with path.open("r", encoding="utf-8-sig") as file:
        for number, line in enumerate(file, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("request_id"), str) or not row["request_id"].strip():
                raise ValueError(f"missing request_id on line {number}")
            yield number, row


def score(refs, output, *, by_language=False):
    pending = {}
    groups = defaultdict(Counter)
    for n, ref in rows(refs):
        key = ref["request_id"]
        if by_language:
            ref["group"] = ref["language"]
        group = ref.get("group")
        if not isinstance(group, str) or not group.strip() or len(group) > 96:
            raise ValueError(f"expected a short, non-empty public group name on reference line {n}")
        if key in pending:
            raise ValueError(f"duplicate reference ID on line {n}")
        if not isinstance(ref.get("reference"), str) or not words(ref["reference"]):
            raise ValueError(f"expected a non-empty transcript on reference line {n}")
        digest = ref.get("pcm_sha256")
        if digest is not None and (not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)):
            raise ValueError(f"invalid PCM digest on reference line {n}")
        if "critical_phrases" in ref:
            ref["critical_phrases"] = _phrases(ref, n)
        pending[key] = ref
    if not pending:
        raise ValueError("empty reference list")
    count = len(pending)
    for n, row in rows(output):
        ref = pending.pop(row["request_id"], None)
        if ref is None:
            raise ValueError(f"duplicate or unknown output ID on line {n}")
        if ref.get("pcm_sha256") and ref["pcm_sha256"] != row.get("pcm_sha256"):
            raise ValueError(f"audio mismatch on line {n}")
        failed = (row.get("ok", True) is not True or row.get("eos", True) is not True
                  or row.get("error") is not None)
        if not failed and not isinstance(row.get("text"), str):
            raise ValueError(f"missing output text on line {n}")
        add(groups, ref, failed, "" if failed else row["text"], False)
    for ref in pending.values():
        add(groups, ref, True, "", True)
    for stat in groups.values():
        stat["wer_percent"] = 100 * stat["word_errors"] / stat["words"]
        stat["cer_percent"] = 100 * stat["character_errors"] / stat["chars"]
        if stat["critical_clips"]:
            stat["critical_recall_percent"] = 100 * stat["critical_matched"] / stat["critical_phrases"]
            stat["critical_all_matched_percent"] = 100 * stat["critical_all_matched"] / stat["critical_clips"]
    return {"records": count, "missing": len(pending), "groups": groups}


def add(groups, ref, failed, text, missing):
    reference, hyp = words(ref["reference"]), words(text)
    chars, output = "".join(reference), "".join(hyp)
    group = groups[ref["group"]]
    if slots := ref.get("critical_phrases"):
        matched = _matched(text, slots)
        group.update(critical_clips=1, critical_all_matched=int(matched == len(slots)),
                     critical_phrases=len(slots), critical_matched=matched, critical_missed=len(slots) - matched)
    group.update(
        clips=1, failed=int(failed), missing=int(missing), empty=int(not hyp),
        words=len(reference), word_errors=edits(reference, hyp),
        chars=len(chars), character_errors=edits(chars, output),
        verified_audio=int(not missing and bool(ref.get("pcm_sha256"))),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--references", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True, help="predictions JSONL from the batch command")
    args = cli.parse_args()
    try:
        report = score(args.references, args.output)
    except (OSError, UnicodeError, ValueError) as exc:
        print(f"Cannot score this input. {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2))
    return int(any(row["failed"] or row["empty"] or row.get("critical_missed")
                   for row in report["groups"].values()))


if __name__ == "__main__":
    sys.exit(main())
