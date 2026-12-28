"""Compare two recognizers or speech translators on the same scheduled requests.

Full-source evaluation only. No model import, benchmark scheduler, resampling or
inferred language. Preserve raw transcripts in the caller's process only.
"""
import argparse
from collections import Counter, defaultdict
import json
from math import fsum
from pathlib import Path
import re
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.tts import ranks
from evaluation.wer import distance, words


SCHEMA = "speech-comparison-v1"
CONDITIONS = ("family", "model_id", "device", "precision", "environment", "protocol", "phase", "mode")
STATES = ("ok", "error", "timeout", "cancelled")
BOUNDARIES = ("start_ns", "end_ns")
INCREMENTS = ("first_output_ns", "first_commit_ns")
LANGUAGE = re.compile(r"[A-Za-z]{2,8}(?:-[A-Za-z0-9]{1,8})*")
IDENTIFIER = re.compile(r"[A-Za-z0-9][a-zA-Z0-9._:+-]{0,159}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fields(obj, required, optional=()):
    require(isinstance(obj, dict) and set(required) <= obj.keys() <= set(required) | set(optional),
            "missing or unknown field")


def integer(n, minimum=0):
    return type(n) is int and minimum <= n < 2**63


def valid_id(value):
    return isinstance(value, str) and IDENTIFIER.fullmatch(value)


def language(value):
    return isinstance(value, str) and len(value) <= 63 and LANGUAGE.fullmatch(value)


def cases(rows):
    require(isinstance(rows, list) and rows, "expected a nonempty schedule")
    recordings, labels, groups, ids = {}, {}, defaultdict(list), set()
    for row in rows:
        fields(row, ("id", "audio", "task", "source", "metric", "sample_rate", "samples", "reference"), ("target",))
        key, audio, ref = row["id"], row["audio"], row["reference"]
        require(valid_id(key) and key not in ids and valid_id(audio), "invalid or duplicate scheduled ID")
        ids.add(key)
        source, target = row["source"], row.get("target")
        task, metric = row["task"], row["metric"]
        require(language(source) and isinstance(ref, str), "invalid source language or label")
        if task == "transcribe":
            require("target" not in row and metric in ("wer", "cer"), "transcription needs WER or CER and no target")
        else:
            require(task == "translate" and language(target) and metric == "chrf" and ref.strip(),
                    "translation needs a target language, a nonempty translation and chrF")
        group = task, source.lower(), target.lower() if target else "", metric
        rate, samples = row["sample_rate"], row["samples"]
        require(integer(rate, 1) and integer(samples, 1), "invalid input duration")
        identity = rate, samples, group[1]
        require(recordings.setdefault(audio, identity) == identity, "conflicting audio metadata")
        require(labels.setdefault((audio, *group[:3]), (metric, ref)) == (metric, ref), "conflicting repeats")
        groups[group].append(row)
    return groups, ids


def validate_run(run, ids):
    fields(run, (*CONDITIONS, "engine", "results"))
    require(all(valid_id(run[name]) for name in (*CONDITIONS, "engine")), "use short, non-sensitive condition IDs")
    require(run["mode"] in ("single", "batch", "native", "windowed"), "invalid execution mode")
    require(run["phase"] in ("cold", "warm", "steady"), "invalid phase")
    results = run["results"]
    require(isinstance(results, list) and len(results) == len(ids), "report every scheduled attempt")
    timed = isinstance(results[0], dict) and "start_ns" in results[0]
    indexed = {}
    for row in results:
        require(isinstance(row, dict) and row.get("status") in STATES, "invalid attempt status")
        success = row["status"] == "ok"
        required, optional = ["id", "status"], []
        if timed:
            required.extend(BOUNDARIES)
        if success:
            required.append("text")
            if timed:
                required.extend(("dispatch_ns", "input_end_ns"))
                if run["mode"] in ("native", "windowed"):
                    optional.extend(INCREMENTS)
        fields(row, required, optional)
        key = row["id"]
        require(valid_id(key) and key in ids and key not in indexed, "unknown or duplicate result ID")
        indexed[key] = row
        if success:
            require(isinstance(row["text"], str), "missing recognition or translation")
        if not timed:
            continue
        require(all(integer(v) for k, v in row.items() if k.endswith("_ns")), "expected integer nanoseconds")
        start, end = row["start_ns"], row["end_ns"]
        require(start < end, "invalid request interval")
        if success:
            require(start <= row["dispatch_ns"] <= end and start <= row["input_end_ns"] <= end,
                    "inconsistent dispatch or last input time")
            if "first_output_ns" in row or "first_commit_ns" in row:
                # A preview can be fully retracted, but a committed prefix cannot.
                require(("first_commit_ns" not in row or row["text"].strip()) and "first_output_ns" in row and
                        row["dispatch_ns"] <= row["first_output_ns"] <= row.get("first_commit_ns", end) <= end,
                        "inconsistent visible output or commit time")
    return indexed, timed


def quality(rows, results, metric):
    if not rows:
        return None
    refs = [r["reference"] for r in rows]
    outputs = [results[r["id"]]["text"] for r in rows]
    info = dict(exact=sum(a == b for a, b in zip(refs, outputs)), attempts=len(rows))
    if metric == "chrf":
        try:
            from sacrebleu.metrics import CHRF
        except ImportError as exc:
            raise ValueError("speech translation scoring requires sacrebleu==2.5.1") from exc
        scorer = CHRF(char_order=6, word_order=0, beta=2)
        value = scorer.corpus_score(outputs, [refs]).score
        return dict(info, score=value, signature=str(scorer.get_signature()))

    def units(text):
        terms = words(text)
        return terms if metric == "wer" else "".join(terms)

    edits = total = 0
    for ref, output in zip(refs, outputs):
        a, b = units(ref), units(output)
        edits += distance(a, b)
        total += len(a)
    return dict(info, edits=edits, reference_units=total, score=100 * edits / total if total else None)


def latencies(results):
    def measure(start, end):
        values = [(r[end] - r[start]) / 1e6 for r in results if end in r]
        return dict(count=len(values), **ranks(values))
    return dict(queue=measure("start_ns", "dispatch_ns"), response=measure("start_ns", "end_ns"),
                tail=measure("input_end_ns", "end_ns"), first_output=measure("start_ns", "first_output_ns"),
                first_commit=measure("start_ns", "first_commit_ns"))


def summary(run, index, timed, rows):
    counts = Counter(r["status"] for r in index.values())
    result = {k: run[k] for k in (*CONDITIONS, "engine")}
    result["timed"] = timed
    result["attempts"] = {status: counts[status] for status in STATES}
    if timed:
        seconds = (max(r["end_ns"] for r in index.values()) - min(r["start_ns"] for r in index.values())) / 1e9
        audio = fsum(r["samples"] / r["sample_rate"] for r in rows if index[r["id"]]["status"] == "ok")
        result.update(wall_s=seconds, completed_input_s=audio, completed_input_s_per_s=audio / seconds)
    return result


def compare(document):
    """Pair by immutable case ID. Never echo labels, request IDs, transcripts or exceptions."""
    fields(document, ("schema", "cases", "baseline", "candidate"))
    require(document["schema"] == SCHEMA, "unknown comparison schema")
    groups, ids = cases(document["cases"])
    roles = ("baseline", "candidate")
    runs = {k: validate_run(document[k], ids) for k in roles}
    conditions = [k for k in CONDITIONS if document["baseline"][k] != document["candidate"][k]]
    if runs["baseline"][1] != runs["candidate"][1]:
        conditions.append("timed")
    report = dict(schema=SCHEMA, scheduled=len(ids), distinct_recordings=len({r["audio"] for r in document["cases"]}),
                  differing_conditions=conditions, groups=[])
    for role, (index, timed) in runs.items():
        report[role] = summary(document[role], index, timed, document["cases"])
    for (task, source, target, metric), rows in sorted(groups.items()):
        joint = {r["id"] for r in rows if all(s[r["id"]]["status"] == "ok" for s, _ in runs.values())}
        first = {}
        for r in rows:
            # Select before checking failures. A later lucky repeat cannot replace a lost first attempt.
            first.setdefault(r["audio"], r)
        distinct = [r for r in first.values() if r["id"] in joint]
        paired = [r for r in rows if r["id"] in joint]
        block = dict(task=task, source=source, target=target or None, metric=metric, scheduled=len(rows),
                     distinct_recordings=len(first), paired=len(joint), paired_first_attempts=len(distinct))
        for role, (index, timed) in runs.items():
            counts = Counter(index[r["id"]]["status"] for r in rows)
            block[role] = dict(attempts={s: counts[s] for s in STATES},
                               quality_first_attempts=quality(distinct, index, metric),
                               quality_all_pairs=quality(paired, index, metric),
                               latency_ms=latencies([index[r["id"]] for r in paired]) if timed else None)
        report["groups"].append(block)
    return report


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("input", type=Path, help="local speech-comparison-v1 document")
    args = parser.parse_args()
    try:
        data = json.loads(args.input.read_text(encoding="utf-8"), object_pairs_hook=unique)
        report = compare(data)
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    except (UnicodeError, OSError, RecursionError, json.JSONDecodeError):
        parser.exit(2, "Cannot read the comparison as local UTF-8 JSON\n")
    except ValueError as exc:
        parser.exit(2, f"Invalid comparison: {exc}\n")
    # An incomplete run is useful evidence and must not look like a clean acceptance.
    return 1 if any(g["scheduled"] != g["paired"] for g in report["groups"]) else 0


if __name__ == "__main__":
    sys.exit(main())
