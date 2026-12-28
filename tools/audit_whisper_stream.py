"""Bind anonymous stream evidence to local inputs and inspect missed and revised intervals."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from compare_whisper_streams import _compare, clip_changes, collect, summary
from measure_whisper_stream import materialize
from models.whisper.shape import canonical, digest, identity, require
from whisper_eval.sdk_stream import MS, NS, Settings, UNITS, bounds, distribution, integer, plan_for


def measurement_digest(root):
    """Read the five files used for tool_sha256. Never import code from an evidence directory."""
    root = root.resolve(strict=True)
    runtime = root / "app" if (root / "app/core/contract.py").is_file() else root
    paths = [root / "tools/measure_whisper_stream.py", root / "tools/whisper_eval/sdk_stream.py",
             runtime / "models/whisper/streaming.py", runtime / "audio/vad.py", root / "app/SHA256SUMS"]
    for path in paths:
        require(path.is_file() and path.resolve() == path and 0 < path.stat().st_size <= 8 << 20,
                "missing or linked measurement file")
    return identity([digest(path) for path in paths])


def bind(entry, args, code):
    plan, trace, _ = entry
    cfg = Settings(**plan["settings"])
    require(cfg.device == args.device and cfg.clock == args.clock and plan["model_id"] == args.expect_id
            and trace["binding"]["tool_sha256"] == code, "unexpected measurement binding")
    audio, clips, lang, _, pin, clusters = materialize(args.manifest, args.references, cfg, with_clusters=True)
    expected = plan_for(cfg, clips, lang, args.expect_id, sha256(audio).hexdigest(), pin)
    require(canonical(expected) == canonical(plan), "local recording or annotations changed")
    return clusters


def intervals(plan, trace, report):
    """Cross-check arrival times and count returned audio spans independently of word assignment."""
    starts, ends = bounds(Settings(**plan["settings"]), plan["clips"])
    rows = [dict(ordinal=i+1, span_samples=0, first_visible=None, first_commit=None, last_commit_from_end=None,
                 stable_word=None, stable_char=None) for i in range(len(starts))]
    for event in trace["events"]:
        finish = event["start_ns"] + event["service_ns"]
        for _, a, b, _, parts in event["commits"]:
            # Segments are ordered and disjoint. Do not credit the inserted gaps as input.
            i = bisect_right(ends, a)
            while i < len(starts) and starts[i] < b:
                rows[i]["span_samples"] += min(ends[i], b) - max(starts[i], a)
                i += 1
            for i, *_ in parts:
                if rows[i]["first_commit"] is None:
                    rows[i]["first_commit"] = (finish - starts[i] * NS) / MS
                rows[i]["last_commit_from_end"] = (finish - ends[i] * NS) / MS
        for i, word, char in event["views"]:
            elapsed = (finish - starts[i] * NS) / MS
            if word[0] and rows[i]["first_visible"] is None:
                rows[i]["first_visible"] = elapsed
            for key, (size, kept, _) in (("stable_word", word), ("stable_char", char)):
                if not kept:
                    rows[i][key] = elapsed if size else None
    for i, row in enumerate(rows):
        require(integer(row["span_samples"], 0, ends[i]-starts[i])
                and all(row[key] == times[i] for key, times in report["per_clip_ms"].items()),
                "delivery times or span counts changed")
        row["source_samples"] = ends[i]-starts[i]
        for name, counts in zip(UNITS, trace["scores"]["clips"][i], strict=True):
            correct, deleted, inserted, replaced, ambiguous = counts
            require(bool(correct + inserted + replaced) == (row["first_commit"] is not None),
                    "hypothesis and delivery disagree")
            row[name] = dict(reference=correct+deleted+replaced, errors=deleted+inserted+replaced,
                             deletions=deleted, insertions=inserted, ambiguous=ambiguous)
    return rows


def summarize(entry, args):
    plan, trace, report = entry
    queue_budget_ms = args.queue_budget_ms
    output = summary(*entry)
    over = [] if queue_budget_ms is None else [
        e["samples"] for e in trace["events"] if e["start_ns"] - e["samples"] * NS > queue_budget_ms * MS]
    output.update(plan_sha256=report["plan_sha256"], trace_sha256=report["trace_sha256"],
                  settings=plan["settings"], source_samples=report["source_samples"],
                  input_samples=report["input_samples"], accepted_samples=report["accepted_samples"],
                  service_by_call_ms=report["service_by_call_ms"],
                  max_waiting_packets=report["max_waiting_packets"],
                  disabled_packets=report["packets_with_previews_disabled"],
                  over_budget_calls=len(over) if queue_budget_ms is not None else None,
                  first_over_budget_sample=over[0] if over else None,
                  passed=report["within_requested_limits"] and not over)
    if report["quality"] is None:
        return output, None
    rows = intervals(*entry)
    missing = [r for r in rows if r["first_commit"] is None]
    require(len(rows)-len(missing) == report["clips_with_commits"], "coverage mismatch")
    output.update(boundaries=report["boundaries"], missing=len(missing),
                  missing_with_segment=sum(r["span_samples"] > 0 for r in missing),
                  missing_after_display=sum(r["first_visible"] is not None for r in missing),
                  assigned_without_overlap=sum(r["first_commit"] is not None and not r["span_samples"]
                                               for r in rows))
    output["interval_counts"] = {
        name: dict(exact=sum(not r[name]["errors"] for r in rows),
                   with_deletions=sum(r[name]["deletions"] > 0 for r in rows),
                   with_insertions=sum(r[name]["insertions"] > 0 for r in rows),
                   ambiguous=sum(r[name]["ambiguous"] > 0 for r in rows)) for name in UNITS}
    unit = "words" if plan["settings"]["metric"] == "wer" else "chars"
    rates = [100 * r[unit]["errors"] / r[unit]["reference"] for r in rows]
    output["interval_error_percent"] = distribution(rates)
    if args.max_clip_error_percent is not None:
        output["over_limit_intervals"] = sum(r > args.max_clip_error_percent for r in rates)
        output["passed"] &= not output["over_limit_intervals"]
    if args.include_clips:
        output["intervals"] = rows
    return output, rows


def sensitivity(pairs, name, clusters):
    """Descriptive sensitivity of the timed error delta, without assuming independent clips."""
    reference, changes = Counter(), Counter()
    for group, (left, right) in zip(clusters, pairs, strict=True):
        reference[group] += left[name]["reference"]
        changes[group] += right[name]["errors"] - left[name]["errors"]
    denom, delta = sum(reference.values()), sum(changes.values())
    omitted = [100 * (delta-changes[g]) / (denom-count) for g, count in reference.items() if count < denom]
    return dict(groups=len(reference), worse_groups=sum(x > 0 for x in changes.values()),
                better_groups=sum(x < 0 for x in changes.values()), delta_pp=100*delta/denom,
                leave_one_group_out_min_pp=min(omitted, default=None),
                leave_one_group_out_max_pp=max(omitted, default=None))


def paired(left, right, original, candidate, clusters):
    pairs = list(zip(original, candidate, strict=True))
    both = [(x, y) for x, y in pairs if x["first_commit"] is not None and y["first_commit"] is not None]
    changes = clip_changes(left[1]["scores"]["clips"], right[1]["scores"]["clips"])
    for name in UNITS:
        increased = [(x[name], y[name]) for x, y in pairs if y[name]["insertions"] > x[name]["insertions"]]
        changes[name].update(more_insertions=len(increased),
                             additional_insertions=sum(y["insertions"]-x["insertions"] for x, y in increased),
                             more_insertions_with_ambiguity=sum(bool(x["ambiguous"] or y["ambiguous"])
                                                                for x, y in increased))
        if clusters is not None:
            changes[name]["sensitivity"] = sensitivity(pairs, name, clusters)
    times = {}
    for key in left[2]["per_clip_ms"]:
        differences = [y[key]-x[key] for x, y in both]
        times[key] = dict(distribution(differences), earlier=sum(d < 0 for d in differences),
                          later=sum(d > 0 for d in differences))
    return dict(common=len(both), lost=left[2]["clips_with_commits"]-len(both),
                recovered=right[2]["clips_with_commits"]-len(both),
                common_delivery_delta_ms=times, edits=changes)


def check(args):
    require(args.queue_budget_ms is None or integer(args.queue_budget_ms, 0, 120000), "invalid queue budget")
    require(args.max_clip_error_percent is None or 0 <= args.max_clip_error_percent <= 100,
            "invalid interval error limit")
    for value in (args.max_additional_deletions, args.max_additional_insertions):
        require(value is None or args.baseline is not None and integer(value), "invalid paired limit")
    require(args.baseline is not None or not (args.compare_pauses or args.compare_tails),
            "comparison policy requires a baseline")
    code = measurement_digest(args.measured_at)
    trial = collect(args.output)
    clusters = bind(trial, args, code)
    metrics, rows = summarize(trial, args)
    result = dict(tool_sha256=code, clusters=len(set(clusters)) if clusters is not None else None,
                  queue_budget_ms=args.queue_budget_ms, max_clip_error_percent=args.max_clip_error_percent,
                  max_additional_deletions=args.max_additional_deletions,
                  max_additional_insertions=args.max_additional_insertions, trial=metrics, passed=metrics["passed"])
    if args.baseline is not None:
        base = collect(args.baseline)
        require(bind(base, args, code) == clusters, "different annotation groups")
        comparison = _compare(base, trial, compare_pauses=args.compare_pauses, compare_tails=args.compare_tails)
        comparison.pop("baseline")
        comparison.pop("trial")
        control, original = summarize(base, args)
        result.update(baseline=control, comparison=comparison,
                      passed=result["passed"] and control["passed"] and comparison["passed"])
        if original and rows:
            result["paired"] = paired(base, trial, original, rows, clusters)
            unit = "words" if trial[0]["settings"]["metric"] == "wer" else "chars"
            edits = result["paired"]["edits"][unit]
            for key in ("additional_deletions", "additional_insertions"):
                limit = result["max_" + key]
                if limit is not None:
                    result["passed"] &= edits[key] <= limit
    require(code == measurement_digest(args.measured_at), "measurement files changed during review")
    return result


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError("invalid arguments")


def main():
    cli = Parser(description=__doc__, allow_abbrev=False)
    for key in ("output", "manifest", "references"):
        cli.add_argument("--" + key, required=True, type=Path)
    cli.add_argument("--expect-id", required=True)
    cli.add_argument("--clock", required=True, choices=("projected", "realtime"))
    cli.add_argument("--device", required=True, choices=("cpu", "910B3"))
    cli.add_argument("--measured-at", type=Path, default=ROOT, help="original measurement tree (read as data)")
    cli.add_argument("--include-clips", action="store_true", help="include numeric rows in manifest order")
    cli.add_argument("--queue-budget-ms", type=int, help="additional observed queue ceiling, in milliseconds")
    cli.add_argument("--max-clip-error-percent", type=float, help="limit each interval in the selected metric")
    cli.add_argument("--baseline", type=Path, help="compare previews unless a different policy is selected")
    cli.add_argument("--max-additional-deletions", type=int, help="sum of positive interval deltas vs baseline")
    cli.add_argument("--max-additional-insertions", type=int, help="sum of positive interval deltas vs baseline")
    policy = cli.add_mutually_exclusive_group()
    policy.add_argument("--compare-pauses", action="store_true")
    policy.add_argument("--compare-tails", action="store_true")
    try:
        result = check(cli.parse_args())
    except Exception as exc:
        print(json.dumps(dict(result="rejected", category=type(exc).__name__,
                              hint="Check arguments, local inputs, measurement files, receipts and controls.")),
              file=sys.stderr)
        return 2
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
