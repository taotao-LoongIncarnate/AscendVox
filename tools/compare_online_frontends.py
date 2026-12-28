"""Run four explicit eager CPU frontends against one serial reference and fixed dual-port load."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import replay_online as replay
from core.hardware import host_resources
from eager_backend import CPU_TRIALS as FRONTENDS
from model_registry import registration_path
from model_runtime import bind_eager_options
from model_shape import decode, digest, emit, execution_plan, identity, load, require
from models.whisper.batches import batch_request, bind_width

APP = replay.APP
CLIENT = Path(replay.__file__)
SETTING = "ASCENDVOX_EAGER_FRONTEND"


@contextmanager
def frontend(mode):
    before = os.environ.get(SETTING)
    os.environ[SETTING] = mode
    try:
        yield
    finally:
        if before is None:
            os.environ.pop(SETTING, None)
        else:
            os.environ[SETTING] = before


def cpu_clock():
    """Container-wide context only. These counters cannot isolate this child."""
    now = time.monotonic_ns()
    try:
        values = dict(line.split() for line in Path("/sys/fs/cgroup/cpu.stat").read_text().splitlines())
        return now, {k: int(values[k]) for k in ("usage_usec", "nr_periods", "nr_throttled", "throttled_usec")}
    except (OSError, KeyError, ValueError):
        return now, {}


def cpu_delta(before, after):
    start, left = before
    end, right = after
    values = {k: right[k]-v for k, v in left.items()} if left.keys() == right.keys() else {}
    return dict(window_s=(end-start)/1e9, cgroup=values if values and min(values.values()) >= 0 else None)


def plan_for(card, device, width):
    plan = execution_plan(card, device, "eager")
    bind_width(plan, width, width)
    return bind_eager_options(plan)


def schedule(args, signed):
    batch_request("online", args.batch_size)
    require(args.clients > args.batch_size, "need more clients than the prefetched width")
    pattern, seed = replay.arrival_args(args)
    if args.audio_seconds is None:
        require(args.window_seconds is None and args.deadline_ms is None, "window and deadline require --audio-seconds")
        return replay.schedule(signed, args.clients, 1, 0)
    require(type(args.deadline_ms) is int and 0 < args.deadline_ms <= 86400000,
            "continuous recording requires --deadline-ms")
    if args.window_seconds is None:
        args.window_seconds = 30
    return replay.audio_schedule(signed, args.clients, args.audio_seconds, args.window_seconds, pattern, seed)


def audit(path, ready, frozen, planned, code):
    """Read the written trace independently, including all errors and the tail."""
    output, live = path / "replay", path / "live"
    summary = load(output / "summary.json", limit=128 << 20)
    plan = load(output / "plan.json")
    final = load(live / "exit.json")
    expected = ready["execution_plan"]
    mode, width = expected["eager_frontend"], ready["batch_size"]
    prefetch = mode.endswith("prefetch")
    fields = dict(schema=1, model_id=frozen["model_id"], device=frozen["device"], engine="eager", owner_pid=ready["pid"],
                  driver="threads", tool_sha256=frozen["client_sha256"], build_sha256=frozen["build_sha256"],
                  repeats=1 if frozen["audio_seconds"] is None else None, interval_ms=0,
                  validation_digest=frozen["validation_digest"], cache_key=ready["bound_model"]["cache_key"],
                  clients=frozen["clients"], reference=True, stop=True, require_width=width,
                  reference_digest=frozen["reference_digest"], calibration_sha256=None,
                  reference_calibration_sha256=None, configured_width=frozen["batch_size"], planned=len(planned),
                  eager_frontend=mode, require_prefetch=prefetch, queue_capacity=replay.verify_queue(ready),
                  batch_wait_ms=ready["batch_wait_ms"], queue_timeout_ms=ready["queue_timeout_ms"])
    if frozen["audio_seconds"] is not None:
        fields.update(traffic="continuous_audio", **{k: frozen[k] for k in ("audio_seconds","window_seconds","deadline_ms")})
        arrival = replay.arrival_binding(planned, frozen.get("arrival_pattern", "cyclic"), frozen.get("arrival_seed"))
        require(identity({k: frozen[k] for k in arrival}) == identity(arrival), "different arrival protocol")
        fields.update(arrival)
    require(identity({k: plan[k] for k in fields}) == identity(fields)
            and identity({k: summary[k] for k in plan}) == identity(plan)
            and summary["plan_sha256"] == digest(output / "plan.json")
            and summary["trace_sha256"] == digest(output / "events.jsonl"), "different replay or reference")
    replay.check_deployment(live, final, expected, False)
    require(all(identity(ready[k]) == identity(final[k]) for k in
                ("model","execution_plan","pid","ports","bound_model","start_ns","ready_ns","batch_size"))
            and final["stopped_cleanly"] is True and final["failure"] is None,
            "online worker did not shut down cleanly")
    events = []
    with (output / "events.jsonl").open("rb") as stream:
        for row, raw in zip(planned, stream, strict=True):
            require(len(raw) <= 8192, "oversized replay event")
            event = decode(raw)
            replay.check_slot(event, row)
            sent, end = event["sent_ms"], event["end_ms"]
            if sent is not None or end is not None:
                require(all(type(t) in (int,float) and math.isfinite(t) for t in (sent,end))
                        and (row["due_ms"] or 0)-1e-6 <= sent <= end, "invalid client timing")
            if event["error"] is None:
                require(type(event["status"]) is int and event["status"] == 200
                        and event["reused"] is True and type(event["changed"]) is bool,
                        "invalid success")
                replay.response_timing(event, end-sent)
            elif event.get("failure_verified") is True:
                require(event["status"] in replay.FAILURES and event["error"] == "http_"+str(event["status"])
                        and event["reused"] is True, "invalid bound error")
                replay.response_timing(event, end-sent)
            events.append(event)
    counts = final["counts"]
    require(replay.verify_queue(final) == fields["queue_capacity"]
            and type(summary["peak_queue"]) is int
            and summary["peak_queue"] == counts.get("peak_queue", 0)
            and 0 <= summary["peak_queue"] <= min(fields["queue_capacity"], counts.get("accepted", 0)),
            "inconsistent queue capacity or peak")
    replay.reconcile(counts, events)
    drain = summary["drain"]
    require(type(drain["stop_ns"]) is int and final["ready_ns"] <= drain["stop_ns"] <= final["exit_ns"]
            and all(type(drain[k]) is float and math.isfinite(drain[k])
                    for k in ("owner_exit_ms","observed_ms","verified_ms"))
            and (final["exit_ns"]-drain["stop_ns"])/1e6 == drain["owner_exit_ms"]
            <= drain["observed_ms"] <= drain["verified_ms"], "inconsistent drain timings")
    widths = {k[6:]: v for k, v in counts.items() if k.startswith("batch_") and v}
    require(identity(widths) == identity(summary["physical_widths"]) == identity(final["physical_widths"])
            and set(widths) <= set(map(str, range(1, width+1)))
            and sum(widths.values()) == counts.get("batches", 0)
            and sum(int(w)*n for w,n in widths.items()) == final["calls"] == counts.get("200",0)+counts.get("422",0)
            and identity(summary["frontend"]) == identity(final["frontend"])
            and summary["accounting"] == "matched", "inconsistent final counters")
    if prefetch:
        counters = {k.removeprefix("prefetch_"): v for k,v in counts.items() if k.startswith("prefetch_")}
        require(identity(summary["prefetch"]) == identity(counters), "prefetch counters changed")
    total = replay.metrics(events)
    elapsed = max((e["end_ms"] or 0) for e in events) / 1000
    changed = sum(e.get("changed") is True for e in events)
    listeners = [replay.metrics([event for event in events if event["side"] == side]) for side in (0, 1)]
    require(identity(summary["total"]) == identity(total) and identity(summary["listeners"]) == identity(listeners)
            and summary["elapsed_s"] == elapsed
            and elapsed <= (final["exit_ns"]-final["ready_ns"])/1e9 and summary["changed"] == changed,
            "different timings or outcomes")
    ok = (not total["failed"] and not changed and not summary["issues"] and str(width) in widths
          and (not prefetch or final["frontend"]["prepared_rows"] > 0))
    if frozen["audio_seconds"] is not None:
        def flags():
            names = ("on_time","kept_pace","tail","window_index","capture_start_ms",
                     "capture_crossed_boundary","completed_after_window")
            return identity([[e[k] for k in names] for e in events])
        prior = flags()
        clock = replay.audio_windows(events, frozen["clients"], frozen["audio_seconds"],
                                     frozen["window_seconds"], frozen["deadline_ms"])
        ok = ok and clock["passed"]
        clock.update(timing_pass=clock["passed"], passed=ok)
        require(prior == flags() and identity(summary["audio_clock"]) == identity(clock), "different window results")
        if "expected_reply_sha256" in frozen or "reply_proof" in plan:
            require(plan.get("reply_proof") == replay.REPLY_PROOF
                    and (summary["reply_sha256"] == frozen["expected_reply_sha256"]) == (not total["failed"] and not changed),
                    "ordered reply signatures differ from the recorded outcomes")
    rate = sum(e["samples"] for e in events)/16000/elapsed if ok else None
    require(summary["ok"] is ok and code == (0 if ok else 2) and summary["complete_audio_x"] == rate,
            "unsupported replay verdict")
    return dict(ok=ok, total=total, changed=changed, issues=summary["issues"], elapsed_s=elapsed,
                complete_audio_x=rate, frontend=final["frontend"], stage_ms=final["stage_ms"], drain=drain,
                physical_widths=widths, prefetch=summary.get("prefetch"), cache_key=plan["cache_key"],
                trace_sha256=summary["trace_sha256"], summary_sha256=digest(output / "summary.json"))


def finish(child, live):
    """Only signal the subprocess we started, even if its run directory changed."""
    if child.poll() is None and not (live / "STOP").is_file():
        child.terminate()
    try:
        return child.wait(timeout=180)
    except subprocess.TimeoutExpired:
        child.terminate()
        try:
            return child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            child.kill()
            return child.wait(timeout=30)


def trial(args, path, common, expected, frozen, planned):
    live, output = path / "live", path / "replay"
    command = [sys.executable, "-Bu", str(APP/"asr.py"), "online", *common, "--run", str(live),
               "--ports", "0", "0", "--batch-size", str(args.batch_size)]
    client = [sys.executable, "-B", "-S", str(CLIENT), "--owner", str(live), "--output", str(output),
              "--expect-id", args.expect_id, "--engine", "eager", "--device", args.device,
              "--manifest", str(args.manifest), "--reference", str(args.output/"reference"), "--stop",
              "--clients", str(args.clients), "--require-width", str(args.batch_size), "--timeout", str(args.timeout)]
    if expected["eager_frontend"].endswith("prefetch"):
        client.append("--require-prefetch")
    if args.audio_seconds is not None:
        client += ["--audio-seconds", str(args.audio_seconds), "--window-seconds", str(args.window_seconds),
                   "--deadline-ms", str(args.deadline_ms), "--arrival-pattern", frozen["arrival_pattern"]]
        if frozen["arrival_seed"] is not None:
            client += ["--arrival-seed", str(frozen["arrival_seed"])]
    with (path/"service.log").open("xb") as log, (path/"client.log").open("xb") as reply:
        child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        try:
            limit = time.monotonic()+args.startup_timeout
            while not (live/"ready.json").is_file():
                require(child.poll() is None and time.monotonic()<limit, "service did not become ready")
                time.sleep(.05)
            ready = replay.owner(live, args.expect_id, args.device, "eager")
            require(ready["pid"] == child.pid and identity(ready["execution_plan"]) == identity(expected)
                    and identity(load(live/"metadata.json")["runtime"]) == frozen["runtime_digest"],
                    "different execution plan or runtime")
            start = cpu_clock()
            code = subprocess.run(client, stdin=subprocess.DEVNULL, stdout=reply, stderr=subprocess.STDOUT,
                                  timeout=args.trial_timeout).returncode
            elapsed = cpu_delta(start, cpu_clock())
        finally:
            terminal = finish(child, live)
    require(terminal == 0, "service failed")
    return dict(**audit(path, ready, frozen, planned, code), pressure=elapsed)


def run(args):
    require(1 <= args.passes <= 8 and all(1 <= n <= 86400 for n in
            (args.timeout, args.startup_timeout, args.trial_timeout)), "invalid repetition or timeout")
    reg = registration_path(args.registered, args.expect_id)
    root = args.output = args.output.resolve()
    manifest = args.manifest = args.manifest.resolve(strict=True)
    require(not root.exists() and not root.is_relative_to(APP) and not root.is_relative_to(reg),
            "use a fresh external output directory")
    card = load(reg/"model.json")
    require(card["model_id"] == args.expect_id == reg.name, "different registered model")
    languages = sorted(card["spec"]["prompts"])
    signed = replay.inputs(manifest, languages)
    require(len({row[1] for row in signed}) == len(signed), "duplicate request ID")
    planned = schedule(args, signed)
    if args.audio_seconds is not None:
        require(args.trial_timeout > planned[-1]["due_ms"]/1000, "trial timeout must cover every recording and tail")
    common = ["--registered", str(reg), "--expect-id", reg.name, "--device", args.device, "--engine", "eager"]
    root.mkdir(mode=0o700, parents=True)
    reference = root/"reference"
    print("Starting full single-row reference", flush=True)
    with frontend("full"), (root/"reference.log").open("xb") as log:
        command = [sys.executable, "-Bu", str(APP/"asr.py"), "offline", *common, "--run", str(reference),
                   "--batch-size", "1", "--manifest", str(manifest)]
        subprocess.run(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                       timeout=args.trial_timeout, check=True)
        summary = load(reference/"summary.json")
        replay.check_deployment(reference, summary, plan_for(card, args.device, 1), False)
        baseline, pin = replay.reference(reference, summary, signed)
        require(pin is None and len(summary["orders"]) == 1 and
                identity(summary["physical_widths"]) == identity({"1": len(signed)}), "invalid reference")
    modes = [mode for i in range(args.passes) for mode in (FRONTENDS if not i%2 else FRONTENDS[::-1])]
    frozen = dict(schema=1, model_id=reg.name, device=args.device, batch_size=args.batch_size,
                  clients=args.clients, audio_seconds=args.audio_seconds, window_seconds=args.window_seconds,
                  deadline_ms=args.deadline_ms, planned=len(planned), sequence=modes,
                  validation_digest=identity(signed), reference_digest=identity(baseline),
                  runtime_digest=identity(load(reference/"metadata.json")["runtime"]),
                  build_sha256=digest(APP/"SHA256SUMS"), client_sha256=digest(CLIENT),
                  comparator_sha256=digest(Path(__file__)), manifest_sha256=digest(manifest),
                  host=host_resources())
    if args.audio_seconds is not None:
        frozen.update(replay.arrival_binding(planned, *replay.arrival_args(args)))
        frozen["expected_reply_sha256"] = identity([baseline[e["index"]] for e in planned])
    emit(root/"plan.json", frozen)
    trials = []
    for i, mode in enumerate(modes):
        key = f"{i:02d}-{mode}"
        print("Starting", key, flush=True)
        path = root/key
        path.mkdir(mode=0o700)
        with frontend(mode):
            require(digest(manifest) == frozen["manifest_sha256"] and signed == replay.inputs(manifest, languages)
                    and digest(CLIENT) == frozen["client_sha256"] and digest(APP/"SHA256SUMS") == frozen["build_sha256"],
                    "inputs or build changed during comparison")
            try:
                result = trial(args, path, common, plan_for(card, args.device, args.batch_size), frozen, planned)
            except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError) as exc:
                result = dict(ok=False, error=type(exc).__name__)
                with (path/"error.log").open("x", encoding="utf8") as stream:
                    print(exc, file=stream)
        record = dict(trial=key, mode=mode, **result)
        emit(path/"result.json", record)
        trials.append(record)
        print(key, json.dumps(result, sort_keys=True), flush=True)
    report = dict(plan_sha256=digest(root/"plan.json"), ok=all(t["ok"] for t in trials), trials=trials)
    emit(root/"comparison.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--registered", type=Path, required=True)
    parser.add_argument("--expect-id", required=True)
    parser.add_argument("--device", choices=("cpu","910B3"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clients", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--passes", type=int, default=1, help="1..8, reversing the order every other pass")
    parser.add_argument("--audio-seconds", type=int)
    replay.arrival_options(parser)
    parser.add_argument("--window-seconds", type=int)
    parser.add_argument("--deadline-ms", type=int)
    parser.add_argument("--timeout", type=int, default=120, help="socket timeout in seconds")
    parser.add_argument("--startup-timeout", type=int, default=900)
    parser.add_argument("--trial-timeout", type=int, default=3600)
    args = parser.parse_args(argv)
    os.umask(0o077)
    return 0 if run(args)["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
