"""Freeze and audit continuous recording load ladders from private owner archives. No inference."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import audit_online_tail as tail
import replay_online as replay
from eager_backend import FRONTENDS
from model_shape import digest, emit, identity, load, require
from models.whisper.greedy import INTERVALS
from serving.eager import checked_capacity, checked_wait
from whisper_eval.plan import check_limits, labels, new_dir, records
from whisper_eval.score import errors

SCHEMA = "whisper-online-capacity-v1"
OPTIONS = ("expect_id", "clients", "seconds", "window_seconds", "deadline_ms", "arrival_seeds", "min_repeats",
           "batch_size", "queue_capacity", "batch_wait_ms", "eos_interval", "frontend", "owner_sha256",
           "metric", "cer_languages", "max_error_percent", "max_clip_percent")
PASS = "met_protocol"
GAP = "insufficient_evidence"
FAIL = "failed"
INVALID = "invalid_evidence"


def workload(a, arrivals=True, *, minimum=2):
    independent = getattr(a, "arrival_pattern", None) == "independent"
    require(getattr(a, "arrival_pattern", None) in (None, "independent"), "invalid recording protocol")
    require(type(a.window_seconds) is int and a.window_seconds > 0 and len(a.clients) >= minimum
            and all(type(n) is int and (2 if independent else 4) <= n <= 128 and n % 2 == 0 for n in a.clients)
            and a.clients == sorted(set(a.clients)), "invalid client ladder")
    seeds = a.arrival_seeds
    if seeds is None:
        seeds = [17, 29] if arrivals else []
    require((not seeds and not arrivals and not independent) or
            (arrivals and minimum <= len(seeds) == len(set(seeds)) and
             all(type(seed) is int and 0 <= seed < 1 << 63 for seed in seeds)), "invalid or unsupported arrival seeds")
    return seeds


def patterns(seeds, independent):
    if not independent:
        yield "cyclic", None
    for seed in seeds:
        yield "independent" if independent else "shuffled", seed


def coverage(args):
    """Compute the first full window for each shape using only the recordings."""
    seeds = workload(args, minimum=1)
    independent = getattr(args, "arrival_pattern", None) == "independent"
    copies = 1 if independent else 2
    require(len(args.clients)*(len(seeds)+int(not independent)) <= 1024, "too many conditions")
    pin = digest(args.manifest)
    languages = sorted({r["language"] for r in records(args.manifest)})
    signed = replay.inputs(args.manifest, languages)
    sizes = [r[3] for r in signed]
    window = 16000 * args.window_seconds
    require(len({r[1] for r in signed}) == len({r[4] for r in signed}) == len(signed)
            and (independent or len(set(sizes)) >= 2) and max(sizes) <= window, "need distinct clips and valid lengths")

    def seconds(samples):
        return (samples+window-1) // window * args.window_seconds

    first, total = [], 0
    for n in args.clients:
        for pattern, seed in patterns(seeds, independent):
            seen = set()
            merged = replay.recording_clocks(sizes, n, pattern, seed)
            for pos, (due, _, _, k, _) in enumerate(merged, 1):
                total += copies
                require(pos*copies <= replay.MAX_PACED_EVENTS and due <= window*10000
                        and total <= 4_000_000, "no legal recording horizon")
                seen.add(k)
                if len(seen) == len(sizes):
                    break
            horizon = seconds(due)
            row = dict(clients=n, arrival_seed=seed, arrival_pattern=pattern, first_full_window_seconds=horizon)
            if independent:
                slots = replay.audio_schedule(signed, n, horizon, args.window_seconds, pattern, seed)
                row.update(replay.arrival_binding(slots, pattern, seed), planned=len(slots),
                           tail=sum(r["due_ms"] > 1000*horizon for r in slots),
                           listener_requests=[sum(r["side"] == i for r in slots) for i in (0, 1)])
                del slots
            first.append(row)
    cycle = None if independent else seconds(sum(sizes))
    joint = max(cycle or 0, *(x["first_full_window_seconds"] for x in first))
    # Confirm actual schedulability and distinct main-window clocks at this shared horizon.
    opts = dict(clients=args.clients, seconds=[joint], arrival_seeds=seeds, window_seconds=args.window_seconds)
    if independent:
        opts["arrival_pattern"] = "independent"
    cells = list(conditions(signed, opts, []))
    require(pin == digest(args.manifest) and signed == replay.inputs(args.manifest, languages), "changed manifest")
    timing = (dict(combined_seconds=joint, scope="independent_whole_recordings") if independent else
              dict(first_complete_cycle_window_seconds=cycle, combined_seconds_including_cycle=joint))
    return dict(schema=SCHEMA, exit_code=0, recordings=len(signed), manifest_sha256=pin, validation_digest=identity(signed),
                **timing, first=first, combined_conditions=cells, inference_performed=False)


def parameters(a, build):
    require(replay.SAFE_ID.fullmatch(a.expect_id) and a.frontend in FRONTENDS
            and (a.owner_sha256 is None or tail.HASH.fullmatch(a.owner_sha256)), "invalid target owner")
    require(all(type(n) is int for n in (a.deadline_ms, a.min_repeats, a.batch_size, a.eos_interval, *a.seconds))
            and 1 <= a.min_repeats <= 100 and 1 <= a.batch_size <= replay.MAX_ONLINE
            and a.eos_interval in INTERVALS and 1 <= a.deadline_ms <= 86400000, "invalid timing or batch limits")
    checked_capacity(a.queue_capacity)
    checked_wait(a.batch_wait_ms)
    seeds = workload(a, build["arrivals"])
    independent = getattr(a, "arrival_pattern", None) == "independent"
    require(not independent or build.get("independent"), "measurement build does not support independent clients")
    require(a.seconds and a.seconds == sorted(set(a.seconds))
            and all(h > 0 and h % a.window_seconds == 0 for h in a.seconds), "invalid horizons")
    require(len(a.clients)*len(a.seconds)*(int(not independent)+len(seeds)) <= 1024, "too many conditions")
    opts = dict({k: getattr(a, k) for k in OPTIONS}, arrival_seeds=seeds)
    if independent:
        opts["arrival_pattern"] = "independent"
    return opts


def references(args, opts, build):
    files = tail.reference_files(args.reference)
    require(all(p.is_file() and not p.is_symlink() for p in [*files, args.manifest]), "missing reference files")
    pins = [digest(p) for p in files]
    manifest = digest(args.manifest)
    meta, ref = load(files[0]), load(files[2])
    spec = meta["execution_plan"]
    require(ref["model"] == opts["expect_id"] and spec["engine"] == "eager"
            and spec.get("batch_size", 1) == 1 and len(ref["orders"]) == 1
            and meta["runtime"]["code_sha256"] == build["build_sha256"]
            and spec["graph_key"] == identity({k: v for k, v in spec.items() if k != "graph_key"}),
            "need one same-build eager reference order")
    signed = replay.inputs(args.manifest, spec["languages"])
    require(len({r[1] for r in signed}) == len({r[4] for r in signed}) == len(signed) == ref["calls"]
            and identity(ref["physical_widths"]) == identity({"1": len(signed)}), "duplicate PCM or wrong width")
    baseline, pin = replay.reference(args.reference, ref, signed)
    require(pin is None, "calibrated reference unsupported")
    clips = [dict(request_id=r[1], language=r[2]) for r in signed]
    policy = dict(metric=opts["metric"], max_error_percent=opts["max_error_percent"],
                  max_clip_percent=opts["max_clip_percent"], max_delta_pp=None)
    if opts["cer_languages"] is not None:
        policy["cer_languages"] = opts["cer_languages"]
    label_pin, refs = labels(args.labels, clips)
    check_limits(policy, refs is not None, clips)
    observed = []
    if refs is not None:
        for target, clip, r in zip(refs, clips, records(files[3]), strict=True):
            use_cer = policy["metric"] == "cer" or clip["language"] in policy.get("cer_languages", [])
            we, ce = errors(tuple(target), r["text"])
            observed.append((ce, len("".join(target))) if use_cer else (we, len(target)))
    require(pins == [digest(p) for p in files] and digest(args.manifest) == manifest
            and signed == replay.inputs(args.manifest, spec["languages"]), "reference changed during review")
    return signed, observed, dict(reference_sha256=identity(pins), reference_digest=identity(baseline),
                                  manifest_sha256=manifest, labels_sha256=label_pin,
                                  validation_digest=identity(signed), runtime_sha256=identity(meta["runtime"]),
                                  recordings=len(signed), device=spec["device"])


def quality(observed, counts, opts):
    if not observed:
        return None
    errors_all = units = qualified = 0
    limit = opts["max_clip_percent"]
    for i, (count, total) in enumerate(observed):
        errors_all += count * counts[i]
        units += total * counts[i]
        if limit is not None and 100*count <= limit*total:
            qualified += counts[i]
    threshold = opts["max_error_percent"]
    return dict(errors=errors_all, units=units, percent=100*errors_all/units,
                qualified_clips=qualified if limit is not None else None, planned=sum(counts.values()),
                passed=100*errors_all <= threshold*units if threshold is not None else None)


def conditions(signed, opts, observed):
    """Rebuild every cell, counting repeated exposure separately from unique recordings."""
    total = 0
    for seconds in opts["seconds"]:
        for n in opts["clients"]:
            seen = set()
            independent = opts.get("arrival_pattern") == "independent"
            for pattern, seed in patterns(opts["arrival_seeds"], independent):
                rows = replay.audio_schedule(signed, n, seconds, opts["window_seconds"], pattern, seed)
                total += len(rows)
                require(total <= 4_000_000, "reduce the number of workload cells")
                arrival = replay.arrival_binding(rows, pattern, seed)
                # Different indices with identical timestamps are not independent arrival shapes.
                h = hashlib.sha256()
                waves, counts = Counter(), Counter()
                for r in rows:
                    due = int(r["due_ms"]*16)
                    if due <= seconds*16000:
                        waves[due] += 1
                        h.update(due.to_bytes(8, "big"))
                    counts[r["index"]] += 1
                require(h.digest() not in seen, "two conditions have identical main-window arrivals")
                seen.add(h.digest())
                sides = (dict(listener_requests=[sum(r["side"] == i for r in rows) for i in (0, 1)])
                         if independent else {})
                yield dict(clients=n, seconds=seconds, **arrival, **sides, planned=len(rows), tail=len(rows)-sum(waves.values()),
                           peak_simultaneous=max(waves.values()), full_waves=sum(s == n for s in waves.values()),
                           reference_exposure=quality(observed, counts, opts))
                del rows


def freeze(args):
    build = tail.recorded(args.recorded_stage)
    opts = parameters(args, build)
    signed, observed, source = references(args, opts, build)
    cells = list(conditions(signed, opts, observed))
    return dict(schema=SCHEMA, options=opts, source=source, build=build, cells=cells,
                reference_unique=quality(observed, Counter(range(len(signed))), opts))


def owner_context(context, frozen):
    """Match immutable deployment and reference data. Ephemeral owner clocks stay private."""
    ready, final, meta, plan = (context[k] for k in ("ready", "final", "metadata", "plan"))
    opts, source = frozen["options"], frozen["source"]
    spec = ready["execution_plan"]
    require("batch_trace" not in spec, "diagnostic replay cannot establish capacity")
    require(all(context[k] == source[k] for k in ("reference_sha256", "manifest_sha256"))
            and all(plan[k] == source[k] for k in ("reference_digest", "validation_digest", "device"))
            and identity(meta["runtime"]) == source["runtime_sha256"], "different reference, inputs or runtime")
    require(ready["batch_size"] == opts["batch_size"] and ready["queue_capacity"] == opts["queue_capacity"]
            and ready["batch_wait_ms"] == spec.get("batch_wait_ms", 0) == opts["batch_wait_ms"]
            and spec.get("eos_interval", 1) == opts["eos_interval"] and spec["eager_frontend"] == opts["frontend"]
            and plan["window_seconds"] == opts["window_seconds"], "different scheduling policy")
    owner = deployment(context)
    require(opts["owner_sha256"] in (None, owner), "target deployment changed")
    interval = ready["start_ns"], final["exit_ns"]
    return owner, interval


def deployment(context):
    """Shared settings for one cohort. Owner IDs and cycle clocks stay local."""
    ready, meta, plan = (context[k] for k in ("ready", "metadata", "plan"))
    transient = {"pid", "ports", "start_ns", "ready_ns", "ready_ms", "warmup"}
    settings = {k: v for k, v in ready.items() if k not in transient}
    warmup = {k: v for k, v in ready.get("warmup", {}).items() if k not in ("begin_ns", "end_ns")}
    owner = identity([meta, settings, warmup, plan["require_prefetch"], plan["require_width"]])
    if "quality_request" in plan:
        owner = identity([owner, plan["quality_request"]])
    return owner


def cell_id(r):
    return r["clients"], r["seconds"], r["arrival_pattern"], r["arrival_seed"]


def read_trial(args, path, frozen, cells, phase):
    opts, build = frozen["options"], frozen["build"]
    request = SimpleNamespace(reference=args.reference, manifest=args.manifest, expect_id=opts["expect_id"],
                              recorded_stage=args.recorded_stage, deadline_ms=opts["deadline_ms"],
                              min_seconds=0, require_reply_proof=True)
    context = {}
    report = tail.trial(request, path, build, phase, context=context)
    phase[0] = "cohort"
    owner, interval = owner_context(context, frozen)
    diag = report["diagnostics"]
    whole = diag["total"]
    keys = ("clients", "arrival_pattern", "arrival_seed", "arrival_sha256", "trace_sha256",
            "input_set_sha256", "status", "reply_check", "evidence_gaps", "issues", "peak_queue",
            "batch_wait_ms", "fill_attempts", "fill_waits", "fill_ns", "eos_interval", "decoder_work",
            "serial_steps_checked", "physical_widths", "passed_windows", "total_windows", "elapsed_s")
    row = {k: report[k] for k in keys}
    row.update(seconds=report["requested_seconds"], owner_sha256=owner, planned=whole["planned"],
               missed=whole["missed"], outcomes=whole["outcomes"], tail=report["tail_requests"],
               missed_at_full_arrival=diag["missed_at_full_arrival"], slowest_delivered_ms=whole["max_delivered_ms"],
               delivered_arrival_ms=whole["delivered_arrival_ms"],
               worst_listener_window_p95_ms=max((s["delivered_arrival_ms"]["p95"] for w in diag["parts"]
                    if not w["tail"] for s in w["listeners"] if s["delivered_arrival_ms"]), default=None))
    phase[0] = "arrival_condition"
    cell = cells[cell_id(row)]
    if cell["arrival_pattern"] == "independent":
        row["listener_requests"] = [s["planned"] for s in diag["listeners"]]
        require(row["listener_requests"] == cell["listener_requests"], "different listener assignments")
    require(all(row[k] == cell[k] for k in ("arrival_sha256", "arrival_pattern", "planned", "tail")),
            "different workload")
    return row, interval


def classify(states):
    return FAIL if FAIL in states else GAP if not states or GAP in states else PASS


def assess(cell, rows, frozen):
    opts = frozen["options"]
    states = [r["status"] for r in rows]
    repeat_gap = len(rows) < opts["min_repeats"]
    timing = FAIL if FAIL in states else GAP if repeat_gap else PASS
    issues = []
    if repeat_gap:
        issues.append("too_few_attempts")
    if GAP in states:
        issues.append("missing_reply_proof")
    if not opts["arrival_seeds"]:
        issues.append("cyclic_only")
    quality = None
    if opts["max_error_percent"] is None:
        issues.append("no_absolute_quality_limit")
    elif rows and all(r["reply_check"] == "matched_delivered" and
                      sum(r["outcomes"].get(k, 0) for k in ("paced", "late", "behind_next_recording")) == r["planned"]
                      for r in rows):
        quality = frozen["reference_unique"]["passed"] and cell["reference_exposure"]["passed"]
    status = FAIL if timing == FAIL or quality is False else GAP if issues or quality is None else PASS
    return dict(**cell, attempts=len(rows), failures=states.count(FAIL), gaps=issues, status=status,
                observed_timing=timing, matched_quality_pass=quality, missed=sum(r["missed"] for r in rows),
                planned_across_attempts=sum(r["planned"] for r in rows))


def frontier(cells, clients, metric):
    """Stop at the first missing or failed requested step. Retain all higher observations."""
    rates = {n: classify([r[metric] for r in cells if r["clients"] == n]) for n in clients}
    lower, stop = None, None
    for n in clients:
        if rates[n] != PASS:
            stop = n
            break
        lower = n
    return dict(by_clients={str(n): state for n, state in rates.items()}, highest_consistent_tested_clients=lower,
                first_unconfirmed_clients=stop, passes_above_gap=[n for n in clients if stop and n > stop and rates[n] == PASS])


def summarize(frozen, trials, invalid):
    opts = frozen["options"]
    grouped = defaultdict(list)
    for row in trials:
        if row["status"] != INVALID:
            grouped[cell_id(row)].append(row)
    cells = [assess(c, grouped[cell_id(c)], frozen) for c in frozen["cells"]]
    state = INVALID if invalid else classify([c["status"] for c in cells])
    bands = []
    if invalid:
        for cell in cells:
            cell.update(status=INVALID, observed_timing=INVALID, matched_quality_pass=None)
    else:
        for seconds in opts["seconds"]:
            selected = [c for c in cells if c["seconds"] == seconds]
            covered = [c for c in cells if c["seconds"] <= seconds]
            bands.append(dict(seconds=seconds,
                              observed_by_pattern={p: frontier([c for c in selected if c["arrival_pattern"] == p],
                                                               opts["clients"], "observed_timing")
                                                   for p in sorted({c["arrival_pattern"] for c in selected})},
                              all_patterns_timing=frontier(selected, opts["clients"], "observed_timing"),
                              all_patterns_and_shorter_horizons=frontier(covered, opts["clients"], "status")))
    return dict(schema=SCHEMA, status=state, exit_code={INVALID: 2, FAIL: 2, GAP: 3, PASS: 0}[state],
                cells=cells, trials=trials, invalid_reasons=sorted(set(invalid)), horizons=bands,
                reference_unique=frozen["reference_unique"], options=opts, source=frozen["source"],
                scope=replay.recording_scope(c["arrival_pattern"] for c in cells), hardware_exclusivity_verified=False,
                preregistration_time_verified=False, archive_completeness_verified=False,
                stable_capacity_verified=False, production_approved=False)


def audit(args):
    require(args.plan.is_file() and not args.plan.is_symlink() and digest(args.plan) == args.plan_sha256,
            "different frozen plan")
    frozen = load(args.plan, limit=16 << 20)
    opts = {k: frozen["options"][k] for k in OPTIONS}
    if "arrival_pattern" in frozen["options"]:
        opts["arrival_pattern"] = frozen["options"]["arrival_pattern"]
    expected = freeze(SimpleNamespace(**opts, manifest=args.manifest, reference=args.reference, labels=args.labels,
                                      recorded_stage=args.recorded_stage))
    require(identity(frozen) == identity(expected), "measurement plan or frozen inputs changed")
    cells = {cell_id(c): c for c in frozen["cells"]}
    trials, intervals, owners, traces, invalid = [], [], set(), set(), []
    for i, path in enumerate(args.trial, 1):
        phase = ["inputs"]
        try:
            row, interval = read_trial(args, path, frozen, cells, phase)
        except tail.BAD_INPUT:
            invalid.append(phase[0])
            trials.append(dict(trial=i, status=INVALID, phase=phase[0]))
            continue
        trials.append(dict(trial=i, **row))
        owners.add(row["owner_sha256"])
        if row["trace_sha256"] in traces:
            invalid.append("duplicate_trace")
        traces.add(row["trace_sha256"])
        intervals.append(interval)
    if len(owners) > 1:
        invalid.append("mixed_owner_policies")
    intervals.sort()
    if any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
        invalid.append("overlapping_owners")
    require(digest(args.plan) == args.plan_sha256 and
            (not args.labels or digest(args.labels) == frozen["source"]["labels_sha256"]), "review inputs changed")
    report = summarize(frozen, trials, invalid)
    report.update(plan_sha256=args.plan_sha256, review_sha256=digest(Path(__file__)),
                  tail_review_sha256=digest(Path(tail.__file__)), recorded_build=frozen["build"])
    output = new_dir(args.output, args.plan.parent, args.reference, args.recorded_stage, *args.trial)
    emit(output / "capacity.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    precheck, create, review = (commands.add_parser(name, allow_abbrev=False) for name in ("coverage", "freeze", "audit"))
    for sub in (precheck, create, review):
        sub.add_argument("--manifest", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True)
    for sub in (precheck, create):
        sub.add_argument("--clients", type=int, nargs="+", required=True)
        sub.add_argument("--window-seconds", type=int, default=30)
        sub.add_argument("--arrival-pattern", choices=("independent",),
                         help="one recording clock per client, replacing the default paired cyclic and shuffled ladder")
        sub.add_argument("--arrival-seeds", "--arrival-seed", nargs="+", type=int,
                         help="distinct seeds, at least two to freeze a plan")
    for sub in (create, review):
        sub.add_argument("--reference", type=Path, required=True)
        sub.add_argument("--labels", type=Path)
        sub.add_argument("--recorded-stage", type=Path, default=ROOT)
    create.add_argument("--expect-id", required=True)
    create.add_argument("--seconds", type=int, nargs="+", required=True)
    create.add_argument("--deadline-ms", type=int, default=200)
    create.add_argument("--min-repeats", type=int, default=1)
    create.add_argument("--batch-size", type=int, required=True)
    create.add_argument("--queue-capacity", type=int, required=True)
    create.add_argument("--batch-wait-ms", type=int, default=0)
    create.add_argument("--eos-interval", type=int, default=1, choices=INTERVALS)
    create.add_argument("--frontend", choices=FRONTENDS, required=True)
    create.add_argument("--owner-sha256", help="optional immutable configuration hash from a previous audit")
    create.add_argument("--metric", choices=("wer", "cer", "mixed"), default="wer")
    create.add_argument("--cer-languages", nargs="+")
    create.add_argument("--max-error-percent", type=float)
    create.add_argument("--max-clip-percent", type=float)
    review.add_argument("--plan", type=Path, required=True)
    review.add_argument("--plan-sha256", required=True)
    review.add_argument("--trial", type=Path, action="append", required=True,
                        help="parent of live/ and replay/, repeat for every attempt")
    args = parser.parse_args()
    if not __debug__ or sys.version_info < (3, 11) or not sys.flags.isolated:
        parser.error("use Python 3.11+ with -I and assertions enabled")
    os.umask(0o077)
    try:
        if args.command == "coverage":
            report = coverage(args)
            emit(new_dir(args.output) / "coverage.json", report)
        elif args.command == "freeze":
            frozen = freeze(args)
            path = new_dir(args.output, args.reference, args.recorded_stage) / "capacity-plan.json"
            emit(path, frozen)
            report = dict(plan_sha256=digest(path), conditions=len(frozen["cells"]), exit_code=0)
        else:
            report = audit(args)
    except tail.BAD_INPUT:
        parser.error("check frozen plan, owner options, recording coverage, labels and same-build reference")
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return report["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
