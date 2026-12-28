"""Compare display and endpoint policies on the same registered SDK recording."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure_whisper_stream import audit
from models.whisper.shape import identity, load, require
from whisper_eval.sdk_stream import MS, NS, distribution, integer

CUTS = {"pause_lookback_ms", "early_pause"}
TAILS = {"retry_tail_ms", "retry_no_speech_threshold"}
POLICY = {"preview_ms", "first_preview_ms", "endpoint_preview_ms", "preview_queue_ms", "max_preview_tokens"}


def collect(folder):
    report = audit(folder)
    plan = load(folder / "plan.json")
    trace = load(folder / "trace.json", 128 << 20)
    require(report["plan_sha256"] == identity(plan) and report["trace_sha256"] == identity(trace),
            "evidence changed during review")
    return plan, trace, report


def summary(plan, trace, report):
    cfg = plan["settings"]
    out = dict(policy={k: cfg[k] for k in sorted(POLICY | CUTS | TAILS) if k in cfg}, error=report["error"],
               completed=report["successful_calls"], planned=report["planned_calls"],
               within_limits=report["within_requested_limits"], previews=report["preview_rounds"],
               exhausted=report["preview_exhaustions"], candidates=report.get("endpoint_previews", 0),
               reused=report.get("endpoint_reuses", 0), queue_ms=report["queue_ms"],
               service_ms=report["cumulative_service_ms"])
    if cfg.get("retry_tail_ms"):
        out.update(retries=report["tail_retries"], additions=report["tail_additions"],
                   retried_ms=report["retried_samples"] / 16)
    if "retry_no_speech_threshold" in cfg:
        out.update(checked=report["tail_checked"], filtered=report["tail_filtered"],
                   retry_log_prob_threshold=plan["decoding"]["retry_log_prob_threshold"])
    if report["quality"] is None:
        return out
    # One observation per committed segment. If a callback returns several
    # segments, they were delivered together and share that callback's cost.
    times = dict(held=[], queue=[], call=[], delivered=[])
    tails = []
    for event in trace["events"]:
        due = event["samples"] * NS
        start, cost = event["start_ns"], event["service_ns"]
        for _, begin, end, _, blocks in event["commits"]:
            # A long unassigned tail may be real silence. This diagnostic
            # never edits the transcript or guesses the end of speech.
            last = blocks[-1][2] if blocks else begin
            tails.append((end - last) * NS / MS)
            times["held"].append((due - end * NS) / MS)
            times["queue"].append((start - due) / MS)
            times["call"].append(cost / MS)
            times["delivered"].append((start + cost - end * NS) / MS)
    out.update(segment_end_ms={k: distribution(v) for k, v in times.items()},
               unassigned_tail_ms=distribution(tails), clip_ms=report["latency_ms"], segments=report["segments"], clips=report["clips"],
               covered=report["clips_with_commits"], quality=report["quality"],
               repeated=report["boundaries"]["repeat_candidates"],
               erased={k: v["all_displays"] for k, v in report["revisions"].items()})
    return out


def parent_windows(trace):
    """Collapse only the adjacent suffixes already validated in audit()."""
    for event in trace["events"]:
        stops = {i: b for i, _, b in event.get("tail_retries", ())}
        spans = []
        for i, a, b, _, _ in event["commits"]:
            if not spans or a >= spans[-1][1]:
                spans.append((a, stops.get(i, b)))
        yield event["samples"], event["pending"], spans


def clip_changes(left, right):
    """Count per-input regressions that a lower total edit count can hide."""
    result = {}
    for k, unit in enumerate(("words", "chars")):
        pairs = [(a[k], b[k]) for a, b in zip(left, right, strict=True)]
        # The reviewer already checked [correct, deletions, insertions,
        # substitutions, ambiguous reference units] for each input.
        delta = [sum(b[1:4])-sum(a[1:4]) for a, b in pairs]
        losses = [(a, b) for a, b in pairs if b[1] > a[1]]
        result[unit] = dict(fewer_errors=sum(x < 0 for x in delta), same_errors=delta.count(0),
                            more_errors=sum(x > 0 for x in delta), more_deletions=len(losses),
                            additional_deletions=sum(b[1]-a[1] for a, b in losses),
                            more_deletions_with_ambiguity=sum(bool(a[4] or b[4]) for a, b in losses))
    return result


def compare(left, right, allow_code_change=False, *, compare_pauses=False, compare_tails=False,
            max_unassigned_tail_ms=None):
    require(max_unassigned_tail_ms is None or integer(max_unassigned_tail_ms, 0, 30000), "invalid tail guard")
    require(not (compare_pauses and compare_tails), "compare one policy at a time")
    return _compare(collect(left), collect(right), allow_code_change,
                    compare_pauses=compare_pauses, compare_tails=compare_tails,
                    max_unassigned_tail_ms=max_unassigned_tail_ms)


def _compare(a, b, allow_code_change=False, *, compare_pauses=False, compare_tails=False,
             max_unassigned_tail_ms=None):
    """Compare the same two verified snapshots used for input and interval checks."""
    guard = compare_tails and any("retry_no_speech_threshold" in x[0]["settings"] for x in (a, b))
    varied = CUTS if compare_pauses else TAILS if compare_tails else POLICY
    if guard:
        varied = {"retry_no_speech_threshold"}

    def controls(plan):
        decoding = dict(plan["decoding"])
        if compare_tails:
            # audit() already bound this value to the stream tool's fixed
            # threshold for the optional additional candidate.
            decoding.pop("retry_log_prob_threshold", None)
        return dict(plan, decoding=decoding, settings={k: v for k, v in plan["settings"].items() if k not in varied})

    require(controls(a[0]) == controls(b[0]), "input, queue or final decode controls differ")
    first, second = (x[1]["binding"] for x in (a, b))
    changed = {k for k, v in first.items() if second[k] != v}
    require(not changed or (allow_code_change and "tool_sha256" in changed
                            and changed <= {"tool_sha256", "cache_key"}), "different runtime binding")
    out = dict(clock=a[0]["settings"]["clock"], metric=a[0]["settings"]["metric"],
               varied="pauses" if compare_pauses else "tails" if compare_tails else "previews",
               max_unassigned_tail_ms=max_unassigned_tail_ms,
               same_runtime=not changed, baseline=summary(*a), trial=summary(*b),
               same_commit_metadata=None, same_edit_counts=None, paired_ms=None, passed=False)
    if any(row[2]["quality"] is None for row in (a, b)):
        return out

    def committed(trace):
        return [(e["samples"], e["pending"], e["commits"]) for e in trace["events"]]

    out["same_commit_metadata"] = committed(a[1]) == committed(b[1])
    out["same_edit_counts"] = a[1]["scores"] == b[1]["scores"]
    covered = all(x[2]["clips"] == x[2]["clips_with_commits"] for x in (a, b))
    if covered and not changed and out["same_commit_metadata"] and out["same_edit_counts"]:
        earlier, later = (x[2]["per_clip_ms"] for x in (a, b))
        out["paired_ms"] = {k: distribution([j-i for i, j in zip(values, later[k], strict=True)])
                            for k, values in earlier.items()}
    tail = out["trial"]["unassigned_tail_ms"]["max"]
    quality_ok = out["same_commit_metadata"] and out["same_edit_counts"]
    if compare_pauses or compare_tails:
        # A different split may change words. Check both clocks and both
        # units, including regressions hidden by the selected main metric.
        quality_ok = all(b[2]["quality"][axis][k] <= a[2]["quality"][axis][k]
                         for axis in ("words", "chars") for k in ("errors", "continuous_errors"))
    if compare_tails:
        out["same_parent_windows"] = list(parent_windows(a[1])) == list(parent_windows(b[1]))
        out["quality_nonregression"] = quality_ok
        quality_ok = quality_ok and out["same_parent_windows"]
        if guard:
            # Isolate the acceptance rule. A filtered candidate may renumber
            # all later segments, but not change the samples that were retried.
            def attempts(trace):
                return [(e["samples"], start, end) for e in trace["events"]
                        for _, start, end in e.get("tail_retries", ())]

            out["same_retry_windows"] = attempts(a[1]) == attempts(b[1])
            out["per_clip_changes"] = clip_changes(a[1]["scores"]["clips"], b[1]["scores"]["clips"])
            quality_ok = quality_ok and out["same_retry_windows"]
    out["passed"] = (quality_ok and all(x[2]["within_requested_limits"] for x in (a, b))
                     and (max_unassigned_tail_ms is None or tail is not None and tail <= max_unassigned_tail_ms))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--trial", required=True, type=Path)
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--compare-pauses", action="store_true",
                        help="vary only the pause policy, require no increase in timed or continuous edit counts")
    policy.add_argument("--compare-tails", action="store_true",
                        help="vary only the tail retry policy, check parent intervals and both edit clocks")
    parser.add_argument("--max-unassigned-tail-ms", type=int,
                        help="fail if a trial segment extends this many ms past its last normalized word")
    parser.add_argument("--allow-code-change", action="store_true",
                        help="permit different code fingerprints for regression review, omit paired timings")
    args = parser.parse_args()
    try:
        result = compare(args.baseline, args.trial, args.allow_code_change,
                         compare_pauses=args.compare_pauses, compare_tails=args.compare_tails,
                         max_unassigned_tail_ms=args.max_unassigned_tail_ms)
    except Exception as exc:
        print(json.dumps(dict(result="rejected", category=type(exc).__name__,
                              hint="Check both reports, runtime, clip order and final decode settings.")),
              file=sys.stderr)
        return 2
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
