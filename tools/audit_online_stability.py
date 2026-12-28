"""Diagnose paired or independent audio replays, including failure concentration and conditional sample sizes."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import heapq
from itertools import groupby
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import audit_online_capacity as capacity
import audit_online_quality as quality
import audit_online_tail as tail
from model_shape import digest, emit, identity, require
from whisper_eval.plan import new_dir

SCHEMA = "whisper-online-stability-v1"
FAIL, GAP, INVALID = "failed", "insufficient_evidence", "invalid_evidence"
PASS = "met_recorded_targets"
PERCENTILES = (95, 99)
DURATION_SECONDS = (5, 10, 20)
MAX_WAVES = 20


def zero_upper_percent(n):
    """Exact one-sided 95% bound after zero breaches in n independent identically distributed episodes."""
    require(type(n) is int and n > 0, "need positive episode count")
    return -100 * math.expm1(math.log(.05) / n)


def minimum_runs(target):
    require(math.isfinite(target) and 1e-8 <= target < 100, "check episode risk percent")
    n = math.ceil(math.log(.05) / math.log1p(-target/100))
    while zero_upper_percent(n) > target:
        n += 1
    while n > 1 and zero_upper_percent(n-1) <= target:
        n -= 1
    return n


def quantiles(values):
    """Rank over all scheduled slots. An unavailable response ranks after every finite response."""
    rows = sorted(x for x in values if x is not None)
    def at(p):
        rank = (len(values)*p + 99)//100
        return rows[rank-1] if 0 < rank <= len(rows) else None
    return dict(planned=len(values), unavailable=len(values)-len(rows), max_delivered=max(rows, default=None),
                **{f"p{p}": at(p) for p in PERCENTILES})


def latency(e):
    return e["end_ms"] - e["due_ms"] if e["error"] is None else None


def classify(event, deadline):
    """A delayed signature change contributes to both causes, and only once to all misses."""
    missing = event["error"] is not None
    late = not missing and event["end_ms"] > event["due_ms"] + deadline
    blocked = not missing and event["end_ms"] > event["next_due_ms"]
    changed = event.get("changed") is True
    broken = missing or late or blocked
    require(event["kept_pace"] is (not broken and not changed), "inconsistent pacing")
    return dict(planned=1, undelivered=int(missing), late=int(late), behind_next=int(blocked), changed=int(changed),
                changed_and_late=int(changed and late), changed_only=int(changed and not broken),
                operational_misses=int(broken), strict_misses=int(broken or changed))


def physical(context, stage, reply):
    """Only associate slots to actual widths if the measured scheduler and joint clocks support it."""
    approved = quality.attribution(context, stage, reply)
    if approved["status"] != "inferred":
        return approved["status"], {}
    batches = defaultdict(list)
    for e in context["events"]:
        batches[e["timing_ms"]["backend"]].append(e)
    widths = {}
    for backend, rows in batches.items():
        # Assignment must lie inside every client interval after queueing and before inference.
        if max(e["sent_ms"] + e["timing_ms"]["queue"] for e in rows) > min(
                e["end_ms"] - backend for e in rows) + 2e-6:
            return "no_shared_assignment_clock", {}
        widths[backend] = len(rows)
    return "inferred", widths


def duration_band(samples):
    low = 0
    for n in DURATION_SECONDS:
        if samples <= n * 16000:
            return f"gt_{low}s_le_{n}s"
        low = n
    return f"over_{DURATION_SECONDS[-1]}s"


def components(e, width, flags):
    """Anonymous timing breakdown. A response reporting an error never receives a delivery latency."""
    clocks = e.get("timing_ms", {})
    sent, end = e["sent_ms"], e["end_ms"]
    return dict(listener=e["side"], outcome=tail.outcome(e), samples=e["samples"], inferred_width=width,
                late=bool(flags["late"]), behind_next=bool(flags["behind_next"]), changed=bool(flags["changed"]),
                arrival_ms=latency(e), send_lag_ms=None if sent is None else sent-e["due_ms"],
                queue_ms=clocks.get("queue"), backend_ms=clocks.get("backend"),
                server_other_ms=clocks["server"]-clocks["queue"]-clocks["backend"] if clocks else None,
                outside_server_ms=end-sent-clocks["server"] if clocks else None)


def worst_windows(events, deadline):
    """Windows are determined at scheduled capture end. Keep both listeners and the full tail."""
    worst = {f"p{k}": 0 for k in PERCENTILES}
    failed = Counter()
    for ix, members in groupby(events, key=lambda e: e["window_index"]):
        if ix is None:
            continue
        part = list(members)
        failed.update(windows=1, operational=int(any(classify(e, deadline)["operational_misses"] for e in part)),
                      strict=int(any(not e["kept_pace"] for e in part)))
        for side in (0, 1):
            dist = quantiles([latency(r) for r in part if r["side"] == side])
            for k, previous in worst.items():
                if previous is not None:
                    worst[k] = None if dist[k] is None else max(previous, dist[k])
    return dict(main=dict(failed), worst_listener_window_ms=worst)


def diagnostics(context, stage, report):
    events = context["events"]
    n, deadline = report["clients"], report["deadline_ms"]
    independent = report.get("arrival_pattern") == "independent"
    attribution, widths = physical(context, stage, report["reply_check"])
    measured = attribution == "measured"
    width_key = "physical_width" if measured else "inferred_width"
    sizes, cells, latencies = defaultdict(Counter), defaultdict(Counter), defaultdict(list)
    counts, waves, pairs, tail_counts = Counter(), Counter(), Counter(), Counter()
    pair_ms, examples = [], []
    for due, rows in groupby(events, key=lambda e: e["due_ms"]):
        wave = list(rows)
        size = len(wave)
        missed = []
        wave_causes = Counter()
        for e in wave:
            flags = classify(e, deadline)
            wave_causes.update(flags)
            if e["tail"]:
                tail_counts.update(flags)
            position = e.get("batch_position")
            width = widths.get(e.get("timing_ms", {}).get("backend"))
            if measured:
                width = position[2] if position else None
            key = size, duration_band(e["samples"]), width
            cells[key].update(flags)
            latencies[key].append(latency(e))
            if flags["strict_misses"]:
                details = components(e, None if measured else width, flags)
                if measured:
                    details.pop("inferred_width")
                    details.update(physical_width=width, batch=position[0] if position else None,
                                   row=position[1] if position else None)
                missed.append(details)
        if not independent:
            for _, members in groupby(wave, key=lambda e: e["pair"]):
                pair = list(members)
                require(len(pair) == 2 and [e["side"] for e in pair] == [0, 1], "invalid listener pair")
                a, b = (latency(e) for e in pair)
                pair_ms.append(None if a is None or b is None else max(a, b))
                pairs.update(total=1, operational=int(any(classify(e, deadline)["operational_misses"] for e in pair)),
                             strict=int(any(not e["kept_pace"] for e in pair)))
        counts.update(wave_causes)
        affected = dict(total=1, operational=int(wave_causes["operational_misses"] > 0), strict=int(bool(missed)))
        waves.update(affected)
        sizes[size].update(affected)
        if missed:
            priority = (wave_causes["operational_misses"], len(missed),
                        max((r["arrival_ms"] or 0 for r in missed)), -due)
            example = dict(due_ms=due, simultaneous=size, full=size == n, tail=wave[0]["tail"],
                           window=wave[0]["window_index"], counts=dict(wave_causes), misses=missed)
            heapq.heappush(examples, (priority, example))
            if len(examples) > MAX_WAVES:
                heapq.heappop(examples)
    slots = quantiles([latency(e) for e in events])
    require(counts["strict_misses"] == report["diagnostics"]["total"]["missed"]
            and counts["undelivered"] == slots["unavailable"]
            and counts["planned"] == (len(events) if independent else 2 * len(pair_ms)), "inconsistent miss count")
    windows = worst_windows(events, deadline)
    require(windows["main"]["windows"] == report["total_windows"]
            and windows["main"]["strict"] == report["total_windows"]-report["passed_windows"], "window mismatch")
    misses = {}
    for p in PERCENTILES:
        value = slots[f"p{p}"]
        within = value is not None and value <= deadline
        misses[f"p{p}"] = dict(within_deadline=within,
                               hides_operational_miss=within and bool(counts["operational_misses"]),
                               hides_strict_miss=within and bool(counts["strict_misses"]))
    return dict(counts=dict(counts), outcomes=report["diagnostics"]["total"]["outcomes"],
                all_slots_ms=slots, slower_listener_of_pair_ms=None if independent else quantiles(pair_ms),
                quantile_only=misses, pairs=None if independent else dict(pairs),
                waves=dict(waves), waves_by_size={str(k): dict(v) for k, v in sizes.items()},
                tail=dict(tail_counts), windows=windows, width_attribution=attribution,
                associations=[dict(simultaneous=s, duration=band, **{width_key: width}, counts=dict(c),
                                   all_slots_ms=quantiles(latencies[s, band, width]))
                              for (s, band, width), c in sorted(cells.items(), key=lambda kv: (*kv[0][:2], kv[0][2] or 0))],
                missed_waves_omitted=waves["strict"]-len(examples),
                missed_waves=[x for _, x in sorted(examples, reverse=True)])


def conditions(context, report, scored):
    """Separate deployments and arrival clocks. An additional seed does not repeat the same schedule."""
    plan = context["plan"]
    keys = ("clients", "requested_seconds", "window_seconds", "deadline_ms", "arrival_sha256",
            "arrival_pattern", "arrival_seed")
    return identity([capacity.deployment(context), context["reference_sha256"], context["manifest_sha256"],
                     plan["validation_digest"], [report[k] for k in keys],
                     scored and scored["alternatives_sha256"]])


def measure(args, root, build, labels, phase):
    context = {"retain_events": True}
    report = tail.trial(args, root, build, phase, context=context)
    scored = quality.evaluate(args, root, report, context, phase) if labels else None
    phase[0] = "measurements"
    require(scored is None or labels == scored["labels_sha256"], "labels changed across trials")
    evidence = diagnostics(context, args.recorded_stage, report)
    gaps = list(scored["evidence_gaps"] if scored else report["evidence_gaps"])
    if not scored:
        gaps.append("no_quality_assessment")
    if report.get("diagnostic_only") and getattr(args, "risk_target_percent", None) is not None:
        gaps.append("diagnostic_replay_cannot_verify_repetition")
    verdict = scored["quality_status"] if scored else "not_requested"
    strict = report["status"]
    status = FAIL if FAIL in (strict, verdict) else GAP if gaps or verdict != "met_quality_limits" else PASS
    keys = ("input_set_sha256", "trace_sha256", "clients", "requested_seconds", "window_seconds", "deadline_ms",
            "arrival_pattern", "arrival_seed", "arrival_sha256", "configured_width", "physical_widths",
            "batch_wait_ms", "eos_interval", "queue_capacity", "peak_queue", "issues", "reply_check")
    row = {k: report[k] for k in keys}
    row.update(status=status, condition_sha256=conditions(context, report, scored),
               strict_status=strict, strict_recorded_pass=context["result"]["ok"], evidence_gaps=gaps,
               diagnostic=evidence, quality_status=verdict, quality=scored)
    if report.get("diagnostic_only"):
        row.update(diagnostic_only=True, batch_diagnostics=report["batch_diagnostics"])
    interval = context["ready"]["start_ns"], context["final"]["exit_ns"]
    require(all(type(x) is int for x in interval) and interval[0] < interval[1], "invalid owner clocks")
    phase[0] = "evidence_changed"
    require(tail.recorded(args.recorded_stage) == build
            and digest(root / "replay/summary.json") == report["summary_sha256"]
            and digest(root / "replay/events.jsonl") == report["trace_sha256"], "trial changed during diagnosis")
    return row, interval


def summarize_conditions(trials, required):
    groups = defaultdict(list)
    for row in trials:
        groups[row["condition_sha256"]].append(row)
    result = []
    for pin, members in groups.items():
        states = Counter(x["status"] for x in members)
        n = len(members)
        diagnostic = any(row.get("diagnostic_only") for row in members)
        clean = states[PASS] == n and not diagnostic
        result.append(dict(condition_sha256=pin, trials=[r["trial"] for r in members], attempts=n,
                           failed=states[FAIL], insufficient=states[GAP],
                           **({"diagnostic_only": True} if diagnostic else {}),
                           if_iid_zero_failure_upper95_percent=zero_upper_percent(n) if clean else None,
                           too_few_runs=required is not None and n < required))
    return result


def audit(args):
    limits = (args.max_error_percent, args.max_delta_pp)
    require(tail.replay.SAFE_ID.fullmatch(args.expect_id) and args.min_seconds >= 0 and args.deadline_ms > 0,
            "invalid model, duration or deadline")
    if args.labels:
        require(all(v is not None and math.isfinite(v) and v >= 0 for v in limits), "supply both quality limits")
    else:
        require(not args.alternative and not getattr(args, "replica_alternative", ()) and all(v is None for v in limits), "supply labels for quality controls")
    required = None if args.risk_target_percent is None else minimum_runs(args.risk_target_percent)
    build = tail.recorded(args.recorded_stage)
    pin = digest(args.labels) if args.labels else None
    args.require_reply_proof, args.require_client_counts, args.batch_attribution = True, False, False
    trials, intervals, seen = [], [], set()
    for i, path in enumerate(args.trial, 1):
        phase = ["inputs"]
        try:
            row, interval = measure(args, path, build, pin, phase)
            phase[0] = "duplicate_trace"
            require(row["trace_sha256"] not in seen, "same trace supplied twice")
            seen.add(row["trace_sha256"])
            intervals.append(interval)
        except tail.BAD_INPUT:
            row = dict(status=INVALID, phase=phase[0])
        trials.append(dict(trial=i, **row))
    intervals.sort()
    overlap = any(a[1] > b[0] for a, b in zip(intervals, intervals[1:]))
    states = {r["status"] for r in trials}
    invalid = INVALID in states or overlap
    runs = [] if invalid else summarize_conditions(trials, required)
    short = any(r["too_few_runs"] for r in runs)
    status = INVALID if invalid else FAIL if FAIL in states else GAP if GAP in states or short else PASS
    scope = tail.replay.recording_scope(r["arrival_pattern"] for r in trials if "arrival_pattern" in r)
    summary = dict(schema=SCHEMA, scope=scope, status=status, trials=trials, conditions=runs,
                   exit_code={INVALID: 2, FAIL: 2, GAP: 3, PASS: 0}[status], overlapping_owners=overlap,
                   review_sha256=digest(Path(__file__)), recorded_build=build, expected_model=args.expect_id,
                   module_sha256={m.__name__: digest(Path(m.__file__)) for m in (tail, quality, capacity)},
                   min_seconds=args.min_seconds, deadline_ms=args.deadline_ms, labels_sha256=pin, metric=args.metric,
                   max_error_percent=args.max_error_percent, max_delta_pp=args.max_delta_pp,
                   risk_target_percent=args.risk_target_percent, required_zero_failure_runs=required,
                   prospective_registration_verified=False, hardware_exclusivity_verified=False,
                   independence_verified=False, archive_completeness_verified=False,
                   label_truth_verified=False, token_text_decoding_verified=False,
                   stable_capacity_verified=False, production_approved=False)
    out = new_dir(args.output, args.recorded_stage, args.reference, *args.alternative,
                  *getattr(args, "replica_alternative", ()), *args.trial)
    emit(out / "stability.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--trial", type=Path, action="append", required=True, help="parent of live/ and replay/")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--expect-id", required=True)
    parser.add_argument("--recorded-stage", type=Path, default=ROOT)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--alternative", action="append", default=[], type=Path)
    parser.add_argument("--replica-alternative", action="append", default=[], type=Path,
                        help="verified whole-batch repetitions prepared by audit_online_quality.py")
    parser.add_argument("--metric", choices=quality.METRICS, default="wer")
    parser.add_argument("--max-error-percent", type=float)
    parser.add_argument("--max-delta-pp", type=float)
    parser.add_argument("--deadline-ms", type=int, default=200)
    parser.add_argument("--min-seconds", type=int, default=0)
    parser.add_argument("--risk-target-percent", type=float,
                        help="sample size for a hypothetical independent repeated run breach bound")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__ or sys.version_info < (3, 11) or not sys.flags.isolated:
        parser.error("use Python 3.11+ with -I and assertions enabled")
    os.umask(0o077)
    try:
        result = audit(args)
    except tail.BAD_INPUT:
        parser.error("check build and data paths, metric limits, risk target and private output directory")
    print(json.dumps(dict(status=result["status"], exit_code=result["exit_code"], trials=len(result["trials"]),
                          conditions=len(result["conditions"]), required_zero_failure_runs=result["required_zero_failure_runs"],
                          report_sha256=digest(args.output / "stability.json"), stable_capacity_verified=False,
                          production_approved=False), allow_nan=False, sort_keys=True))
    return result["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
