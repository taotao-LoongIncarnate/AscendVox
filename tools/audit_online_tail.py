"""Validate archived dual-listener continuous-audio replays. No service, model or device is started."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import groupby
import json
import math
import os
from pathlib import Path
import re
import sys
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import replay_online as replay
from model_shape import decode, digest, emit, identity, load, require
from models.whisper.encoder_attention import validate_work as check_encoder
from models.whisper.fixed_decoder import validate_work as check_decoder

SCHEMA = "whisper-online-tail-v1"
FLAGS = ("on_time", "kept_pace", "tail", "window_index", "capture_start_ms",
         "capture_crossed_boundary", "completed_after_window")
HASH = re.compile("[0-9a-f]{64}")
BAD_INPUT = (OSError, EOFError, ValueError, TypeError, KeyError, AttributeError, IndexError,
             OverflowError, ZeroDivisionError, RecursionError, wave.Error)


def recorded(stage):
    """Archived scripts are compared as data. They never enter the review interpreter."""
    client = stage / "tools/replay_online.py"
    inventory = stage / "app/SHA256SUMS"
    require(client.is_file() and not client.is_symlink() and 0 < client.stat().st_size <= 4 << 20
            and inventory.is_file() and not inventory.is_symlink(), "missing measurement build")
    src = client.read_bytes()
    traits = dict(tool_sha256=digest(client), build_sha256=digest(inventory),
                  arrivals=replay.ARRIVAL_VERSION.encode() in src,
                  proof=replay.REPLY_PROOF.encode() in src, queue=b'queue_capacity=ready["queue_capacity"]' in src)
    if replay.INDEPENDENT_VERSION.encode() in src:
        traits["independent"] = True
    if b"--diagnose-batches" in src:
        traits["batch_trace"] = True
    return traits


def binding(live, plan, result, key, build):
    ready, final, meta = (load(live / name) for name in ("ready.json", "exit.json", "metadata.json"))
    bound = meta["execution_plan"]
    loaded = replay.check_load(live, key, plan["device"])
    width = ready["batch_size"]
    require(plan["schema"] == 1 and plan["engine"] == ready["mode"] == final["mode"] == bound["engine"] == "eager"
            and plan["model_id"] == ready["model"] == final["model"] == key
            and plan["owner_pid"] == ready["pid"] == final["pid"] and type(ready["pid"]) is int
            and ready["ports"] == final["ports"] and len(set(ready["ports"])) == len(ready["ports"]) == 2
            and all(type(x) is int and 0 < x < 65536 for x in ready["ports"])
            and plan["driver"] == "threads" and plan["traffic"] == "continuous_audio"
            and plan["stop"] is plan["reference"] is True and plan["repeats"] is None and plan["interval_ms"] == 0
            and plan["calibration_sha256"] is plan["reference_calibration_sha256"] is None
            and plan["build_sha256"] == build["build_sha256"] == meta["runtime"]["code_sha256"]
            and plan["tool_sha256"] == build["tool_sha256"] and plan["cache_key"] == loaded["cache_key"]
            and plan["eager_frontend"] == bound["eager_frontend"] and type(plan["require_prefetch"]) is bool
            and type(width) is int and 1 <= width <= replay.MAX_ONLINE
            and width == bound.get("batch_size", 1) == plan["configured_width"] == final["batch_size"]
            and bound["languages"] == ready["languages"] == final["languages"], "owner, plan or build differs")
    require(bound["graph_key"] == identity({k: v for k, v in bound.items() if k != "graph_key"})
            and HASH.fullmatch(loaded["probe_sha256"])
            and all(loaded[k] == bound["graphs"][k] for k in ("encoder_layers", "decoder_layers"))
            and loaded["projection"] == bound["operators"]["logits"][-1], "different graph or model dimensions")
    capacity = replay.verify_queue(ready)
    for owner in (ready, final):
        replay.binding(live, owner, loaded, None)
        replay.verify_warmup(owner)
        require(identity(owner["execution_plan"]) == identity(bound)
                and replay.verify_queue(owner) == capacity
                and identity(owner.get("warmup")) == identity(plan.get("warmup")), "owner settings changed")
    if "warmup" in plan:
        require(plan["startup_ms"] == (ready["ready_ns"] - ready["start_ns"]) / 1e6, "startup changed")
    replay.check_frontend(final, online=True)
    check_encoder(bound, final)
    check_decoder(bound, final)
    counts = final["counts"]
    peak = counts.get("peak_queue", 0)
    require(type(peak) is int and 0 <= peak <= min(counts.get("accepted", 0), capacity)
            and bool(peak) == bool(counts.get("accepted", 0)), "impossible queue depth")
    keys = ("queue_capacity", "batch_wait_ms", "queue_timeout_ms")
    if build["queue"] or "peak_queue" in result or any(k in plan for k in keys):
        require(identity([plan[k] for k in keys]) == identity([ready[k] for k in keys])
                and result["peak_queue"] == peak and type(result["peak_queue"]) is int, "queue limits changed")
    drain = result["drain"]
    require(ready["stopped_cleanly"] is False and final["stopped_cleanly"] is True and final["failure"] is None
            and result["accounting"] == "matched" and type(drain["stop_ns"]) is int
            and 0 < final["start_ns"] == ready["start_ns"] <= final["ready_ns"] == ready["ready_ns"]
            <= drain["stop_ns"] <= final["exit_ns"]
            and (final["exit_ns"] - drain["stop_ns"]) / 1e6 == drain["owner_exit_ms"]
            <= drain["observed_ms"] <= drain["verified_ms"] < math.inf, "inconsistent owner lifecycle")
    return ready, final, meta


def read_events(path, schedule):
    """Check planned slots and clocks before recalculating deadlines and summaries."""
    require(path.is_file() and not path.is_symlink(), "unsafe event archive")
    previous, blocked, events = defaultdict(float), set(), []
    with path.open("rb") as stream:
        for target in schedule:
            raw = stream.readline(8193)
            require(0 < len(raw) <= 8192, "missing or oversized request")
            row = decode(raw)
            replay.check_slot(row, target)
            lane = row["lane"]
            sent, end, status, error = (row[k] for k in ("sent_ms", "end_ms", "status", "error"))
            if sent is None:
                require(end is None and status is None and error in ("not_sent", "input_changed")
                        and "timing_ms" not in row, "inconsistent missing event")
            else:
                require(lane not in blocked and all(type(x) in (int, float) and math.isfinite(x) for x in (sent, end))
                        and previous[lane] <= sent <= end and row["due_ms"] - 1e-6 <= sent
                        and type(row["reused"]) is bool, "invalid request clock")
                previous[lane] = end
            if error is None:
                require(type(status) is int and status == 200 and row["reused"] is True
                        and type(row["changed"]) is bool and "failure_verified" not in row, "invalid delivered event")
                replay.response_timing(row, end - sent)
            elif replay.closed_reply(row):
                require(row.get("signature") is None, "lost connection cannot prove delivery")
                replay.response_timing(row, end - sent)
                blocked.add(lane)
            elif row.get("failure_verified") is True:
                require(type(status) is int and status in replay.FAILURES and error == "http_" + str(status)
                        and row["reused"] is True and "changed" not in row, "invalid attributed error")
                replay.response_timing(row, end - sent)
            else:
                require(isinstance(error, str) and error and "timing_ms" not in row and "changed" not in row
                        and (status is None or type(status) is int), "invalid transport failure")
                if sent is not None:
                    blocked.add(lane)
            events.append(row)
        require(not stream.read(1), "unexpected extra event")
    return events


def _pool_fields(execution, events, prefetch):
    # Pool summaries carry the owner's receipt and the first missed event.
    # Reject extra fields (including nested user-controlled strings) before copying either.
    keys = {"accounting", "drain", "peak_queue", "frontend", "physical_widths", "final_sha256"}
    if prefetch:
        keys.add("prefetch")
    require(set(execution) == keys and HASH.fullmatch(execution["final_sha256"])
            and execution["accounting"] == "matched" and type(execution["peak_queue"]) is int,
            "unexpected owner execution fields")
    base = {"owner_index", "signature", "index", "pair", "lane", "ordinal", "side", "samples", "due_ms",
            "next_due_ms", "sent_ms", "end_ms", "status", "error", *FLAGS}
    failures = {"input_changed", "not_sent", "connection_lost", "invalid_reply", "OSError", "ConnectionError",
                "ConnectionRefusedError", "ConnectionAbortedError", "ConnectionResetError", "BrokenPipeError",
                "EOFError", "TimeoutError", "HTTPException", "BadStatusLine", "IncompleteRead", "LineTooLong",
                "RemoteDisconnected", "ResponseNotReady", "CannotSendRequest", "CannotSendHeader", "ValueError"}
    for e in events:
        fields = base.copy()
        if e["sent_ms"] is not None:
            fields.add("reused")
        if e["error"] is None:
            fields.update(("timing_ms", "changed"))
            require(HASH.fullmatch(e["signature"]), "invalid successful signature")
        else:
            require(e["signature"] is None and
                    (e["error"] in failures or re.fullmatch(r"http_[1-5][0-9]{2}", e["error"])),
                    "unexpected pool failure field")
            if "failure_verified" in e:
                fields.add("failure_verified")
                require(type(e["failure_verified"]) is bool, "invalid attribution flag")
                if e["failure_verified"]:
                    fields.add("timing_ms")
        require(set(e) == fields, "unexpected pool event fields")


def _duration_groups(events, timeout):
    """Bound each assignment relative to the client clock. No absolute epoch is assumed."""
    buckets = defaultdict(list)
    for e in events:
        if "timing_ms" not in e:
            require(e["status"] not in (200, 422), "missing physical row timing")
            continue
        stamp = e["timing_ms"]
        require(set(stamp) == {"queue", "backend", "server"}
                and all(type(x) in (int, float) and 0 <= x < math.inf and round(x*1e6)/1e6 == x
                        for x in stamp.values()), "invalid or imprecise physical clock")
        q, b, total = (round(stamp[k]*1e6) for k in ("queue", "backend", "server"))
        require(q+b <= total, "impossible server timing")
        if e["status"] not in (200, 422):
            require(b == 0 and (q >= timeout*1_000_000 if e["status"] == 504 else q == 0),
                    "impossible clock on a rejected request")
            continue
        # The server can submit only after send and finish no later than receive.
        # The client clock is a float, so allow 2 ns for its conversion.
        begin = round(e["sent_ms"]*1e6) + q - 2
        end = round(e["end_ms"]*1e6) - b + 2
        require(b > 0 and begin <= end, "impossible backend duration")
        buckets[b].append((begin, end))
    for duration, intervals in buckets.items():
        intervals.sort()
        # Equal durations do occur on real devices. Separate groups with
        # disjoint time ranges before checking whether a common assignment fits.
        i = 0
        while i < len(intervals):
            first, right = intervals[i]
            left, last = first, right
            j = i+1
            while j < len(intervals) and intervals[j][0] <= last:
                left, end = intervals[j]
                right, last = min(end, right), max(end, last)
                j += 1
            yield duration, j-i, left, right, min(j-i, 1+(last-first)//duration)
            i = j


def check_physical_timing(final, events, execution, *, pool=False):
    """Check one dedicated FIFO. A clock coincidence is never proof of a batch or its row order."""
    drain, counts = execution["drain"], final["counts"]
    prefetch = final["execution_plan"]["eager_frontend"].endswith("prefetch")
    if pool:
        _pool_fields(execution, events, prefetch)
    require(set(drain) == {"stop_ns", "owner_exit_ms", "observed_ms", "verified_ms"}
            and all(type(x) in (int, float) and 0 <= x < math.inf for x in drain.values())
            and set(execution["frontend"]) == {"mode", "rows", "computed_frames", "compact_rows", "prepared_rows"}
            and identity(execution["frontend"]) == identity(final["frontend"])
            and ("prefetch" in execution) == prefetch, "unexpected owner drain or frontend fields")
    if prefetch:
        require(identity(execution["prefetch"]) ==
                identity({k[9:]: v for k, v in counts.items() if k.startswith("prefetch_")}),
                "different owner prefetch receipt")
    allowed = {"accepted", "peak_queue", "rejected_full", "duplicate_active_id",
               "write_failed", "connection_limit", "worker_start_failed", "batches", "backend_rows",
               "fill_attempts", "fill_waits", "fill_ns", "200", "422", "500", "503", "504"}
    # Prefetch names/counts have already passed check_frontend and check_counts.
    allowed.update("prefetch_"+k for k in execution.get("prefetch", {}))
    allowed.update("batch_"+str(i) for i in range(1, final["batch_size"]+1))
    require(set(counts) <= allowed, "unexpected owner counters")
    widths = Counter(final["physical_widths"])
    batches = sum(widths.values())
    require(identity(execution["physical_widths"]) == identity(dict(widths))
            and all(type(v) is int and v > 0 for v in widths.values()), "invalid physical batch counters")
    forced = Counter()
    groups = list(_duration_groups(events, final["queue_timeout_ms"]))
    require(sum(g[1] for g in groups) == final["calls"] and len(groups) <= batches,
            "different physical rows or too many distinct backend clocks")
    occupied, extra, base_ns = [], [], 0
    for ns, n, left, right, possible in groups:
        base_ns += ns
        if possible == 1 or len(groups) == batches:
            require(left <= right, "no common assignment for this batch")
            forced[str(n)] += 1
            # Every assignment in [left,right] consumes this compulsory interval.
            if right < left+ns:
                occupied.append((right, left+ns))
        else:
            require(n <= possible*final["batch_size"], "too many equal-duration rows")
            extra.extend([ns]*(possible-1))
    occupied.sort()
    require(not (forced-widths) and len(groups)+len(extra) >= batches and
            all(a[1] <= b[0] for a, b in zip(occupied, occupied[1:])), "impossible batch widths or overlap")
    # Ambiguous clusters may contain several equal-duration batches.
    # Conservatively bound busy time without inventing a particular grouping.
    extra.sort()
    add = batches-len(groups)
    floor = base_ns+sum(extra[:add])
    ceiling = base_ns+(sum(extra[-add:]) if add else 0)
    available = final["exit_ns"]-final["ready_ns"]
    stages = final["stage_ms"]
    names = {"features_ms", "transfer_ms", "encoder_ms", "decoder_ms", "output_ms"}
    require(floor <= available and (set(stages) == names | {"batch_ms"} if batches else not stages)
            and all(type(x) in (int, float) and 0 <= x < math.inf for x in stages.values()),
            "invalid backend lifetime or stage fields")
    if batches:
        # Each phase is rounded independently to 1 us. The unrounded model
        # clock is inside the backend timer, including waits for CPU prefetch.
        total = stages["batch_ms"]
        require(0 < total <= min(available, ceiling)/1e6 + .00001*batches
                and abs(math.fsum(stages[k] for k in names)-total) <= .003*batches,
                "model stages exceed physical backend time or disagree")


def reply_proof(plan, summary, events, baseline, required):
    if not required and "reply_proof" not in plan and "reply_sha256" not in summary:
        return "legacy_flags_only"
    require(plan.get("reply_proof") == replay.REPLY_PROOF and HASH.fullmatch(summary.get("reply_sha256", "")),
            "missing aggregate reply evidence")
    expected = replay.reply_digest(events, (baseline[e["index"]] for e in events))
    changed = any(e.get("changed") is True for e in events)
    require((summary["reply_sha256"] == expected) == (not changed), "aggregate replies disagree with drift")
    return "different" if changed else "matched_delivered" if any(e["error"] is None for e in events) else "none_delivered"


def reconcile(plan, final, summary, events):
    counts = final["counts"]
    replay.reconcile(counts, events)
    widths = {k[6:]: v for k, v in counts.items() if k.startswith("batch_") and v}
    require(identity(widths) == identity(final["physical_widths"]) == identity(summary["physical_widths"])
            and set(widths) <= {str(i+1) for i in range(plan["configured_width"])}
            and sum(widths.values()) == counts.get("batches", 0)
            and sum(int(w)*n for w, n in widths.items()) == counts.get("backend_rows", 0)
            == final["calls"] == counts.get("200", 0) + counts.get("422", 0)
            and identity(summary["frontend"]) == identity(final["frontend"]), "physical or frontend totals changed")
    if plan["eager_frontend"].endswith("prefetch"):
        require(identity(summary["prefetch"]) == identity({k[9:]: v for k, v in counts.items() if k.startswith("prefetch_")}),
                "prefetch counters changed")
    def flags():
        return identity([[r[k] for k in FLAGS] for r in events])
    before = flags()
    clock = replay.audio_windows(events, plan["clients"], plan["audio_seconds"], plan["window_seconds"], plan["deadline_ms"])
    require(before == flags(), "incorrect deadline, tail or window tags")
    total = replay.metrics(events)
    listeners = [replay.metrics([x for x in events if x["side"] == side]) for side in (0, 1)]
    end = max((e["end_ms"] or 0) for e in events) / 1000
    changed = sum(e.get("changed") is True for e in events)
    issues = []
    if plan["require_width"] is not None and max(map(int, widths), default=0) < plan["require_width"]:
        issues.append("required_width_not_observed")
    if plan["require_prefetch"] and not final["frontend"].get("prepared_rows"):
        issues.append("required_prefetch_not_observed")
    if not clock["passed"]:
        issues.append("audio_window_or_tail_failed")
    ok = not issues and not changed and total["failed"] == 0
    clock.update(timing_pass=clock["passed"], passed=ok)
    rate = sum(e["samples"] for e in events) / 16000 / end if ok and "batch_trace" not in plan else None
    require(identity(clock) == identity(summary["audio_clock"]) and identity(total) == identity(summary["total"])
            and identity(listeners) == identity(summary["listeners"]) and summary["changed"] == changed
            and summary["elapsed_s"] == end <= (final["exit_ns"] - final["ready_ns"]) / 1e9
            and summary["ok"] is ok and summary["issues"] == issues and summary["complete_audio_x"] == rate,
            "unsupported timing or delivery verdict")
    return clock


def outcome(event):
    """Name the primary reason once, never expose a free-form error or request identifier."""
    if event["kept_pace"]:
        return "paced"
    if event["sent_ms"] is None:
        return "unsent"
    if replay.closed_reply(event):
        return "connection_lost"
    if event.get("failure_verified") is True:
        return "http_" + str(event["status"])
    if event["error"] is not None:
        return "unverified_failure"
    if event["changed"]:
        return "changed"
    return "late" if not event["on_time"] else "behind_next_recording"


def profile(rows):
    counts = Counter(map(outcome, rows))
    ok = [e for e in rows if e["error"] is None]
    arrivals = [e["end_ms"] - e["due_ms"] for e in ok]
    timed = [e for e in rows if e["error"] is None or e.get("failure_verified") is True]
    return dict(planned=len(rows), delivered=len(ok), missed=len(rows)-counts["paced"], outcomes=dict(counts),
                delivered_arrival_ms=replay.distribution(arrivals), max_delivered_ms=max(arrivals, default=None),
                max_queue_ms=max((e["timing_ms"]["queue"] for e in timed), default=None),
                max_backend_ms=max((e["timing_ms"]["backend"] for e in timed), default=None),
                max_send_lag_ms=max((e["sent_ms"]-e["due_ms"] for e in rows if e["sent_ms"] is not None), default=None))


def diagnostic(rows, clients, period, pattern="cyclic"):
    """A wave is a set of requests due at precisely the same input sample."""
    failed, sizes = [], defaultdict(Counter)
    for due, group in groupby(rows, key=lambda e: e["due_ms"]):
        wave = list(group)
        bad = [e for e in wave if not e["kept_pace"]]
        sizes[len(wave)].update(waves=1, planned=len(wave), missed=len(bad), affected_waves=int(bool(bad)))
        if bad:
            cycle, offset = divmod(int(due * 16), period)
            failed.append(dict(due_ms=due, simultaneous=len(wave), full=clients == len(wave),
                               cycle=cycle if pattern == "cyclic" and not offset else None, window=wave[0]["window_index"],
                               tail=wave[0]["tail"], missed_only=profile(bad),
                               misses_per_listener=[sum(e["side"] == side for e in bad) for side in (0, 1)]))
    parts = []
    for index, members in groupby(rows, key=lambda e: e["window_index"]):
        part = list(members)
        parts.append(dict(index=index, tail=index is None, **profile(part),
                          listeners=[profile([e for e in part if e["side"] == s]) for s in (0, 1)]))
    return dict(total=profile(rows), listeners=[profile([e for e in rows if e["side"] == s]) for s in (0, 1)],
                parts=parts, manifest_duration_ms=period/16, wave_sizes={str(k): dict(v) for k, v in sizes.items()},
                missed_at_full_arrival=sizes[clients]["missed"], missed_waves=failed)


def arrivals(signed, plan, result, build):
    pattern, seed = plan.get("arrival_pattern", "cyclic"), plan.get("arrival_seed")
    require(pattern != "independent" or (build.get("independent") and build["arrivals"]),
            "measurement version does not support independent clients")
    slots = replay.audio_schedule(signed, plan["clients"], plan["audio_seconds"], plan["window_seconds"],
                                  pattern, seed)
    bound = replay.arrival_binding(slots, pattern, seed)
    for source in (plan, result):
        fields = {k: source[k] for k in replay.ARRIVAL_FIELDS if k in source}
        require(identity(fields) == identity(bound if build["arrivals"] else {}), "arrival binding changed")
    return slots, bound


def reference_files(root):
    return [*(root / (k + ".json") for k in ("metadata", "loaded", "summary")),
            root / "outputs/000.jsonl", root / "outputs/000.trace.json"]


def service_work(final, events, reference, proof):
    """Count actual fill activity separately from queued time, and validate useful decoder work."""
    plan, counts = final["execution_plan"], final["counts"]
    wait, interval = final["batch_wait_ms"], plan.get("eos_interval", 1)
    attempts, calls, ns = (counts.get(k, 0) for k in ("fill_attempts", "fill_waits", "fill_ns"))
    require(all(type(k) is int and k >= 0 for k in (attempts, calls, ns))
            and (not any((attempts, calls, ns)) or
                 (wait and final["batch_size"] > 1 and 0 < attempts <= calls and attempts <= counts["accepted"]
                  and 0 < ns <= final["exit_ns"] - final["ready_ns"])), "impossible fill accounting")
    work = None
    checked = False
    if "eos_interval" in plan:
        work = final["decoder_work"]
        require(work["interval"] == interval and work["rows"] == final["calls"]
                and all(type(n) is int and n >= 0 for n in work.values()), "inconsistent decoder work")
        if proof == "matched_delivered" and final["calls"] == sum(e["error"] is None for e in events):
            with (reference / "outputs/000.jsonl").open("rb") as stream:
                required = [len(decode(line)["tokens"]) + 1 for line in stream]
            steps = sum(required[e["index"]] for e in events if e["error"] is None)
            require(work["valid_row_steps"] == steps, "useful decoder work differs from serial replies")
            checked = True
    return dict(batch_wait_ms=wait, fill_attempts=attempts, fill_waits=calls, fill_ns=ns,
                eos_interval=interval, decoder_work=work, serial_steps_checked=checked)


def trial(args, path, build, phase, *, context=None):
    phase[0] = "frozen_plan"
    live, directory = path / "live", path / "replay"
    spec = directory / "plan.json"
    summary = directory / "summary.json"
    trace = directory / "events.jsonl"
    require(trace.is_file() and not trace.is_symlink(), "missing trace")
    reference = reference_files(args.reference)
    files = [spec, summary, trace, args.manifest, *(live / (k + ".json") for k in ("metadata", "loaded", "ready", "exit")),
             *reference]
    require(all(p.is_file() and not p.is_symlink() for p in files), "missing or unsafe trial evidence")
    pins = [digest(p) for p in files]
    plan, result = load(spec), load(summary, limit=128 << 20)
    traced = "batch_trace" in plan
    if traced:
        require(build.get("batch_trace") is True, "measurement build lacks batch records")
        import online_batch_trace as batches
        path_trace = live / batches.NAME
        helper = args.recorded_stage / "tools/online_batch_trace.py"
        require(path_trace.is_file() and not path_trace.is_symlink()
                and 0 < path_trace.stat().st_size <= batches.MAX_BYTES and helper.is_file() and not helper.is_symlink()
                and 0 < helper.stat().st_size <= 4 << 20, "missing batch measurements")
        files[-len(reference):-len(reference)] = [path_trace, helper]
        pins[-len(reference):-len(reference)] = [digest(path_trace), digest(helper)]
        require(pins[-len(reference)-1] == plan["batch_review_sha256"], "measurement helper changed")
    require(identity({k: result[k] for k in plan}) == identity(plan) and result["plan_sha256"] == pins[0]
            and result["trace_sha256"] == pins[2] and type(plan["deadline_ms"]) is int
            and plan["deadline_ms"] == args.deadline_ms > 0, "different schedule, deadline or archive")
    phase[0] = "owner_and_queue"
    ready, final, metadata = binding(live, plan, result, args.expect_id, build)
    phase[0] = "recordings_and_reference"
    signed = replay.inputs(args.manifest, ready["languages"])
    require(len({x[1] for x in signed}) == len(signed) and identity(signed) == plan["validation_digest"],
            "recordings do not match the measured order")
    baseline, pin = replay.reference(args.reference, ready, signed)
    require(pin is None and identity(baseline) == plan["reference_digest"], "different reference")
    prior = load(args.reference / "metadata.json")
    prior_plan = prior["execution_plan"]
    require(prior_plan["graph_key"] == identity({k: v for k, v in prior_plan.items() if k != "graph_key"}),
            "different reference graph")
    same_build = prior["runtime"]["code_sha256"] == plan["build_sha256"]
    single_row = prior_plan.get("batch_size", 1) == 1
    if single_row and prior_plan["engine"] == "eager":
        ref = load(args.reference / "summary.json")
        require(identity(ref["physical_widths"]) == identity({"1": ref["calls"]})
                and ref["calls"] == sum(row["count"] for row in ref["orders"]), "unconfirmed serial reference")
    phase[0] = "arrivals_and_events"
    slots, arrival = arrivals(signed, plan, result, build)
    require(type(plan["planned"]) is int and plan["planned"] == len(slots), "incomplete schedule")
    events = read_events(trace, slots)
    phase[0] = "reply_proof"
    proof = reply_proof(plan, result, events, baseline, build["proof"])
    phase[0] = "batch_diagnostics"
    extra = {}
    require(all(("batch_trace" in source) == traced for source in (final["execution_plan"], final, result))
            and all((k in source) == traced for source in (plan, result) for k in ("diagnostic_only", "batch_review_sha256"))
            and ("batch_measurement" in result) == traced, "different diagnostic mode")
    if traced:
        measurement = result["batch_measurement"]
        ordered = batches.verify(live, plan, final, events, measurement["epoch_ns"], result["drain"]["stop_ns"],
                                 reference=args.reference)
        require(identity(measurement) == identity(dict(state="verified", epoch_ns=measurement["epoch_ns"],
                                                       report_sha256=identity(ordered))), "batch report changed")
        extra.update(batch_diagnostics=ordered, diagnostic_only=True, batch_reviewer_sha256=digest(Path(batches.__file__)))
    else:
        require(not (live / "batches.jsonl").exists() and not (live / "batches.jsonl").is_symlink()
                and not any("batch_position" in e for e in events), "undeclared batch measurements")
    phase[0] = "windows_and_totals"
    clock = reconcile(plan, final, result, events)
    phase[0] = "physical_timing"
    check_physical_timing(final, events, result)
    phase[0] = "service_work"
    work = service_work(final, events, args.reference, proof)
    phase[0] = "evidence_changed"
    require([digest(p) for p in files] == pins and recorded(args.recorded_stage) == build
            and signed == replay.inputs(args.manifest, ready["languages"]), "inputs changed during review")
    if context is not None:
        # Keep owner identity and clocks in memory only. The cohort check
        # must use the very files inspected above, without reopening them.
        context.update(ready=ready, final=final, metadata=metadata, plan=plan, **extra,
                       manifest_sha256=pins[3], reference_sha256=identity(pins[-len(reference):]))
        if context.get("retain_events"):
            context.update(events=events, result=result, signed=signed, baseline=baseline)
    gaps = []
    if args.require_reply_proof and proof == "legacy_flags_only":
        gaps.append("legacy_flags_only")
    if not same_build:
        gaps.append("different_reference_build")
    if not single_row:
        gaps.append("batched_reference")
    if plan["audio_seconds"] < args.min_seconds:
        gaps.append("short_recording_horizon")
    status = "failed" if not result["ok"] else "insufficient_evidence" if gaps else "met_recorded_targets"
    return dict(schema=SCHEMA, status=status, evidence_gaps=gaps, reply_check=proof,
                same_reference_build=same_build, single_row_reference=single_row,
                input_set_sha256=identity(pins), plan_sha256=pins[0], summary_sha256=pins[1], trace_sha256=pins[2],
                device=plan["device"], clients=plan["clients"], deadline_ms=plan["deadline_ms"],
                requested_seconds=plan["audio_seconds"], window_seconds=plan["window_seconds"],
                total_windows=clock["total_windows"], passed_windows=clock["passed_windows"],
                tail_requests=clock["tail"]["planned"], issues=result["issues"], elapsed_s=result["elapsed_s"],
                configured_width=plan["configured_width"], physical_widths=final["physical_widths"],
                queue_capacity=ready["queue_capacity"], peak_queue=final["counts"].get("peak_queue", 0),
                **work, **arrival, **extra, diagnostics=diagnostic(events, plan["clients"], sum(x[3] for x in signed),
                                                  arrival["arrival_pattern"]))


def audit(args):
    require(replay.SAFE_ID.fullmatch(args.expect_id) and args.min_seconds >= 0 and args.deadline_ms > 0,
            "check model ID, minimum duration and deadline")
    out = args.output.resolve()
    require(not args.output.is_symlink() and not out.exists() and not any(out.is_relative_to(p.resolve())
            for p in (ROOT, args.reference, args.recorded_stage, *args.trial)), "use a new private output directory")
    build = recorded(args.recorded_stage)
    out.mkdir(mode=0o700, parents=True)
    seen, reports = set(), []
    for i, path in enumerate(args.trial, 1):
        phase = ["inputs"]
        try:
            report = trial(args, path, build, phase)
            phase[0] = "duplicate_trace"
            require(report["trace_sha256"] not in seen, "same events supplied twice")
        except BAD_INPUT:
            reports.append(dict(trial=i, status="invalid_evidence", phase=phase[0]))
            continue
        seen.add(report["trace_sha256"])
        file = out / f"trial-{i:03}.json"
        emit(file, report)
        total = report["diagnostics"]["total"]
        reports.append(dict(trial=i, status=report["status"], reply_check=report["reply_check"],
                            **({"diagnostic_only": True} if report.get("diagnostic_only") else {}),
                            arrival_pattern=report["arrival_pattern"], arrival_seed=report["arrival_seed"],
                            clients=report["clients"], seconds=report["requested_seconds"],
                            planned=total["planned"], missed=total["missed"], outcomes=total["outcomes"],
                            missed_at_full_arrival=report["diagnostics"]["missed_at_full_arrival"],
                            evidence_gaps=report["evidence_gaps"], report_sha256=digest(file)))
    statuses = {r["status"] for r in reports}
    code = 2 if statuses & {"invalid_evidence", "failed"} else 3 if "insufficient_evidence" in statuses else 0
    scope = replay.recording_scope(r["arrival_pattern"] for r in reports if "arrival_pattern" in r)
    summary = dict(schema=SCHEMA, scope=scope, trials=reports, exit_code=code,
                   review_sha256=digest(Path(__file__)), recorded_build=build, expected_model=args.expect_id,
                   min_seconds=args.min_seconds, deadline_ms=args.deadline_ms, require_reply_proof=args.require_reply_proof,
                   stable_capacity_verified=False, production_approved=False)
    emit(out / "online-audit.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--trial", type=Path, required=True, action="append", help="parent of live/ and replay/, repeatable")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="complete single-row reference run")
    parser.add_argument("--expect-id", required=True)
    parser.add_argument("--recorded-stage", type=Path, default=ROOT, help="measured build directory, read as data only")
    parser.add_argument("--deadline-ms", type=int, default=200)
    parser.add_argument("--min-seconds", type=int, default=0)
    parser.add_argument("--require-reply-proof", action="store_true", help="legacy reply flags alone are insufficient")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__ or sys.version_info < (3, 11) or not sys.flags.isolated:
        parser.error("use Python 3.11+ with -I and assertions enabled")
    os.umask(0o077)
    try:
        report = audit(args)
    except BAD_INPUT:
        parser.error("check the expected ID, measurement build, flags and private output path")
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return report["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
