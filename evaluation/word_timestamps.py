"""Check CLI word times against local labeled audio. Emit aggregate diagnostics only."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import stat
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.wer import words

# A match may be timed only when ALL minimum lexical edit paths agree.
DIAGONAL, DELETE, INSERT = 1, 2, 4
EPS = 1.e-6
SOURCES = ("human", "automatic", "synthetic", "phone_derived")
STRUCTURAL = ("missing_transcripts", "model_mismatches", "empty_transcripts", "missing_word_lists",
              "missing_word_times", "zero_length_words", "reversed_words", "overlapping_words",
              "outside_segment", "invalid_segments", "segment_text_mismatches", "duration_mismatches")


def require(condition, error):
    if not condition:
        raise ValueError(error)


def align(ref, hyp, max_cells=8_000_000):
    """Return mandatory exact pairs, ambiguous reference count and one edit inventory."""
    n, m = len(ref), len(hyp)
    counts = Counter()
    if ref == hyp:
        counts["correct"] = n
        return list(enumerate(range(n))), 0, counts
    if not n or not m:
        counts["deletions"], counts["insertions"] = n, m
        return [], 0, counts
    stride = m + 1
    require(stride * (n + 1) <= max_cells, "edit matrix limit exceeded, use shorter labeled recordings")
    links = bytearray(stride * n)
    prev = list(range(stride))
    for i, first in enumerate(ref):
        row = [i + 1]
        base = i * stride
        links[base] = DELETE
        for j, second in enumerate(hyp, 1):
            diagonal = prev[j - 1] + int(first != second)
            delete = prev[j] + 1
            insert = row[-1] + 1
            best = min(diagonal, delete, insert)
            row.append(best)
            links[base + j] = ((DIAGONAL if best == diagonal else 0)
                               | (DELETE if best == delete else 0)
                               | (INSERT if best == insert else 0))
        prev = row

    # Only this summary uses a tie break. Prefer diagonal, then deletion,
    # then insertion, without consulting clock values.
    i, j = n, m
    while i or j:
        options = links[(i - 1) * stride + j] if i else INSERT
        if options & DIAGONAL:
            i, j = i - 1, j - 1
            counts["correct" if ref[i] == hyp[j] else "substitutions"] += 1
        elif options & DELETE:
            i -= 1
            counts["deletions"] += 1
        else:
            j -= 1
            counts["insertions"] += 1

    # Walk the optimal-path graph in reverse. For a given reference unit,
    # any optimal path can cross its row via either a match or a non-match.
    reachable = bytearray(stride)
    reachable[-1] = 1
    mandatory, ambiguous = [], 0
    for i in range(n - 1, -1, -1):
        before = bytearray(stride)
        matches, omission = set(), False
        for j in range(m, -1, -1):
            if not reachable[j]:
                continue
            incoming = links[i * stride + j]
            if incoming & INSERT:
                reachable[j - 1] = 1
            if incoming & DELETE:
                before[j] = 1
                omission = True
            if incoming & DIAGONAL:
                before[j - 1] = 1
                if ref[i] == hyp[j - 1]:
                    matches.add(j - 1)
                else:
                    omission = True
        if len(matches) == 1 and not omission:
            mandatory.append((i, matches.pop()))
        elif matches:
            ambiguous += 1
        reachable = before
    return mandatory[::-1], ambiguous, counts


def _decode(raw):
    def unique(items):
        value = dict(items)
        require(len(value) == len(items), "duplicate JSON key")
        return value

    def reject(token):
        raise ValueError("invalid JSON number")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=reject)


def _prediction(root_fd, name, *, receipt=False):
    """Use local relative transcript paths with no link following at any level."""
    require(isinstance(name, str) and "\\" not in name and ":" not in name,
            "expected a relative transcript path")
    parts = name.split("/")
    require(parts[-1] == "transcript.json" and not set(parts) & {"", ".", ".."},
            "expected relative paths to transcript.json")
    folder = os.dup(root_fd)
    try:
        for part in parts[:-1]:
            nested = os.open(part, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW, dir_fd=folder)
            os.close(folder)
            folder = nested
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK

        def read(leaf):
            with os.fdopen(os.open(leaf, flags, dir_fd=folder), "rb") as stream:
                require(stat.S_ISREG(os.fstat(stream.fileno()).st_mode), "non-regular transcript")
                return _decode(stream.read())

        document = read(parts[-1])
        return (document, read("loaded.json")) if receipt else document
    except FileNotFoundError:
        return None
    finally:
        os.close(folder)


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _key(value):
    require(isinstance(value, str), "invalid word text")
    return " ".join(words(value))


def reference(record):
    duration = record["duration"]
    require(_number(duration) and 0 < duration <= 2**53 / 16000 and isinstance(record["words"], list), "bad reference")
    keys, times, previous = [], [], 0.
    for word in record["words"]:
        start, end = word["start"], word["end"]
        key = _key(word["word"])
        require(key and _number(start) and _number(end) and previous <= start < end <= duration,
                "reference requires positive, ordered, lexical words")
        keys.append(key)
        times.append((start, end))
        previous = end
    return keys, times


def hypothesis(document, duration, counts):
    segments, info = document["segments"], document["info"]
    require(isinstance(segments, list) and _number(info["duration"]), "bad transcript")
    same_duration = abs(info["duration"] - duration) <= 1 / 16000 + EPS
    counts["duration_mismatches"] += not same_duration
    keys, times, last_segment, last_word = [], [], 0., 0.
    for segment in segments:
        a, b = segment.get("start"), segment.get("end")
        good = (_number(a) and _number(b) and 0 <= a < b <= duration + EPS and a >= last_segment - EPS)
        if not good:
            counts["invalid_segments"] += 1
        else:
            last_segment = b
        pieces = segment.get("words")
        if pieces is None or pieces == []:
            counts["missing_word_lists"] += 1
            continue
        require(isinstance(pieces, list) and isinstance(segment["text"], str), "bad segment")
        if "".join(item["word"] for item in pieces) != segment["text"]:
            counts["segment_text_mismatches"] += 1
            good = False
        for item in pieces:
            key = _key(item["word"])
            start, end = item.get("start"), item.get("end")
            valid = good and same_duration
            if not _number(start) or not _number(end):
                counts["missing_word_times"] += 1
                valid = False
            else:
                if start == end:
                    counts["zero_length_words"] += 1
                    valid = False
                if start > end:
                    counts["reversed_words"] += 1
                    valid = False
                if not (0 <= start and end <= duration + EPS and _number(a) and _number(b)
                        and start >= a - EPS and end <= b + EPS):
                    counts["outside_segment"] += 1
                    valid = False
                if start < last_word - EPS:
                    counts["overlapping_words"] += 1
                    valid = False
                last_word = max(last_word, end)
            if key:
                keys.append(key)
                times.append((start, end) if valid else None)
            else:
                counts["nonlexical_words"] += 1
    return keys, times


def percentiles(values):
    if not values:
        return None
    values = sorted(values)

    def at(q):
        return round(values[math.ceil(q * len(values)) - 1], 6)

    return dict(p50=at(.50), p95=at(.95), maximum=at(1.))


class Measurement:
    def __init__(self, tolerance_ms, min_coverage, max_cells, expect_id=None):
        require(_number(tolerance_ms) and tolerance_ms >= 0 and
                _number(min_coverage) and 0 <= min_coverage <= 1
                and type(max_cells) is int and max_cells > 0, "invalid measurement settings")
        require(expect_id is None or isinstance(expect_id, str) and expect_id, "invalid expected model ID")
        self.tolerance, self.minimum, self.max_cells = tolerance_ms, min_coverage, max_cells
        self.expect_id = expect_id
        self.counts = Counter(dict.fromkeys((*STRUCTURAL, "clips", "reference_words", "predicted_words",
            "correct", "substitutions", "deletions", "insertions", "ambiguous_reference_words",
            "mandatory_matches", "valid_timed_matches", "within_tolerance", "nonlexical_words"), 0))
        self.start, self.end = [], []

    def add(self, record, document, *, observe=None):
        counts = self.counts
        ref, truth = reference(record)
        counts["clips"] += 1
        counts["reference_words"] += len(ref)
        if document is None:
            counts["missing_transcripts"] += 1
            counts["deletions"] += len(ref)
            return
        if self.expect_id is not None and document.get("model_id") != self.expect_id:
            counts["model_mismatches"] += 1
            counts["deletions"] += len(ref)
            return
        hyp, observed = hypothesis(document, record["duration"], counts)
        counts["predicted_words"] += len(hyp)
        if not hyp and ref:
            counts["empty_transcripts"] += 1
        pairs, ambiguous, edits = align(ref, hyp, self.max_cells)
        counts.update(edits)
        counts["mandatory_matches"] += len(pairs)
        counts["ambiguous_reference_words"] += ambiguous
        for i, j in pairs:
            if observed[j] is None:
                continue
            if observe is not None:
                observe(j, truth[i], observed[j])
            left = abs(truth[i][0] - observed[j][0]) * 1000
            right = abs(truth[i][1] - observed[j][1]) * 1000
            self.start.append(left)
            self.end.append(right)
            counts["valid_timed_matches"] += 1
            counts["within_tolerance"] += max(left, right) <= self.tolerance + 1.e-9

    def summary(self, source):
        counts = self.counts
        r, p, valid = counts["reference_words"], counts["predicted_words"], counts["valid_timed_matches"]
        within = counts["within_tolerance"]
        coverage = within / max(r, p) if max(r, p) else 0.
        edits = sum(counts[k] for k in ("insertions", "substitutions", "deletions"))
        passed = valid > 0 and coverage >= self.minimum and not any(counts[k] for k in STRUCTURAL)
        return dict(reported_reference_source=source, model_id_required=self.expect_id is not None,
                    metric_pass=passed, tolerance_ms=self.tolerance,
                    minimum_coverage=self.minimum, counts=dict(counts),
                    annotated_unit_error_rate=edits / r if r else None,
                    within_reference_fraction=within / r if r else None,
                    within_prediction_fraction=within / p if p else None, coverage=coverage,
                    above_tolerance_fraction=(valid - within) / valid if valid else None,
                    onset_absolute_ms=percentiles(self.start), offset_absolute_ms=percentiles(self.end))


def visit(manifest, consume, *, receipt=False):
    """Visit local transcripts one at a time with optional sibling load receipts."""
    require(manifest.is_file() and not manifest.is_symlink(), "expected a regular reference JSONL")
    root_fd = os.open(manifest.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    seen, predictions = set(), set()
    try:
        fd = os.open(manifest.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=root_fd)
        with os.fdopen(fd, "rb") as fp:
            require(stat.S_ISREG(os.fstat(fp.fileno()).st_mode), "non-regular reference file")
            for line, raw in enumerate(fp, 1):
                try:
                    record = _decode(raw)
                    key, path = record["request_id"], record["transcript"]
                    require(isinstance(key, str) and key and key not in seen and path not in predictions,
                            "missing or duplicate recording")
                    seen.add(key)
                    predictions.add(path)
                    consume(record, _prediction(root_fd, path, receipt=receipt))
                except (ValueError, TypeError, KeyError, AttributeError, OSError, OverflowError) as exc:
                    # No transcript content or customer identifiers in the report.
                    reason = "invalid recording, reference, transcript or path"
                    if isinstance(exc, ValueError) and str(exc).startswith("edit matrix limit exceeded"):
                        reason = "edit matrix limit exceeded, use shorter labeled recordings"
                    raise ValueError(f"line {line}: {reason}") from None
    finally:
        os.close(root_fd)
    require(seen, "empty reference manifest")


def evaluate(manifest, source, tolerance_ms, min_coverage, max_cells=8_000_000, expect_id=None):
    require(source in SOURCES, "invalid reference source")
    measurement = Measurement(tolerance_ms, min_coverage, max_cells, expect_id)
    visit(manifest, measurement.add)
    return measurement.summary(source)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--reference-source", required=True, choices=SOURCES,
                        help="declared by the caller, never inferred from transcript text")
    parser.add_argument("--tolerance-ms", type=float, required=True, help="limit for both word boundaries")
    parser.add_argument("--min-coverage", type=float, required=True,
                        help="fraction of both reference and predicted words within tolerance")
    parser.add_argument("--max-cells", type=int, default=8_000_000)
    parser.add_argument("--expect-id", help="require this registered model ID in all transcripts")
    args = parser.parse_args(argv)
    try:
        result = evaluate(args.references, args.reference_source, args.tolerance_ms,
                          args.min_coverage, args.max_cells, args.expect_id)
    except ValueError as exc:
        print(json.dumps(dict(error=str(exc))))
        return 2
    except OSError:
        print(json.dumps(dict(error="cannot read reference file")))
        return 2
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    return 0 if result["metric_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
