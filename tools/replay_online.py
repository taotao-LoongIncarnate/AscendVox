"""Replay one PCM/WAV order concurrently against both registered full-window listeners.

Run against a local service. Clients can replay the same recording in pairs or draw separate streams.
--stop is for a dedicated fresh owner with no other traffic.
Raw requests, recognition text and tokens are never written to the replay output.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter
from contextlib import closing
import hashlib
import heapq
import http.client
import json
import math
import os
from pathlib import Path
import re
import secrets
import sys
import threading
import time
import wave

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))
from model_shape import canonical, decode, digest, emit, identity, load, require
from model_registry import SAFE_ID
from benchmarks.transport import HOST, MAX_RESPONSE, drive
from calibration import all_hits, check_binding, executed
from eager_backend import check_frontend
from serving.warmup import verify as verify_warmup
from serving.eager import verify_queue
from models.whisper.batches import MAX_ONLINE
from offline752 import ingest, read_request
from select_backend import check_load, check_output, check_trace, inputs, score
from verify_model import check_deployment, check_direct_shutdown, check_health, check_reply


class CalibrationEvidenceError(ValueError):
    """A clean HTTP drain alone cannot prove use of the requested operator."""


def binding(root, evidence, loaded, pin):
    check_binding(root, evidence, loaded, calibrated=pin is not None)
    if pin is not None:
        plan = evidence["execution_plan"]
        width = plan.get("batch_size", 1)
        require(plan["engine"] == "eager" and type(width) is int and width == 1
                and all_hits(evidence["bound_model"]["calibration"], pin, 0),
                "expected the pinned single-window calibration at startup")


def verified_calibration(root, evidence, pin):
    """Only publish counters after tying both snapshots to the original owner."""
    begin = evidence["bound_model"]["calibration"]
    calls = evidence["calls"]
    end = load(root / "calibration-final.json")
    require(type(calls) is int and calls > 0 and identity(evidence["physical_widths"]) == identity({"1": calls})
            and all_hits(end, pin, calls) and end["fingerprint"] == begin["fingerprint"]
            and end["selected_layers"] == begin["selected_layers"]
            and executed(root, pin, calls, begin["selected_layers"]),
            "single-window calibration changed, bypassed, reverted or missed calls")
    return {k: end[k] for k in ("status", "fingerprint", "selected_layers", "hits", "bypassed", "fallback_count")}


def owner(root, key, device, engine, pin=None):
    """Verify load and graph receipts before sending audio to a loopback port."""
    terminal = root / "calibration-final.json"
    require(not (root / "exit.json").exists() and not (root / "STOP").exists()
            and not terminal.exists() and not terminal.is_symlink(),
            "owner has stopped or is draining")
    ready = load(root / "ready.json")
    plan, ports = ready["execution_plan"], ready["ports"]
    require(plan["engine"] == engine and plan["device"] == device and plan["model_id"] == key,
            "owner identity or device differs")
    loaded = check_deployment(root, ready, plan, pin is not None)
    if pin is not None:
        binding(root, ready, loaded, pin)
    require(type(ready["pid"]) is int and ready["pid"] > 0
            and type(ports) is list and len(ports) == 2 and ports[0] != ports[1]
            and all(type(p) is int and 1 <= p <= 65535 for p in ports)
            and ready["languages"] == plan["languages"] and ready["languages"],
            "invalid online endpoints")
    if engine == "eager":
        verify_warmup(ready)
        verify_queue(ready)
        width = ready["batch_size"]
        require(ready["mode"] == "eager" and type(width) is int and 1 <= width <= MAX_ONLINE
                and type(plan.get("batch_size", 1)) is int and width == plan.get("batch_size", 1),
                "eager scheduling does not match the registered plan")
    else:
        require(engine == "direct" and device == "910B3" and ready["release"] == "AscendVox"
                and ready["mode"] == "DEXQ" and type(ready["active"]) is int
                and ready["active"] == plan["slots"], "different native owner")
    return ready


def health(conn, ready, timeout):
    conn.timeout = timeout
    conn.request("GET", "/healthz")
    with conn.getresponse() as response:
        require(response.status == 200 and response.version == 11 and not response.will_close
                and not response.headers.get_all("Transfer-Encoding")
                and len(response.headers.get_all("Content-Length", [])) == 1
                and response.length is not None and 0 < response.length <= MAX_RESPONSE,
                "invalid listener health response")
        info = decode(response.read())
    check_health(info, ready, ready["ports"].index(conn.port))


def reference(root, ready, signed, pin=None):
    """Optional exact token and text comparison against the first offline order."""
    key = ready["model"]
    loaded = check_load(root, key)
    summary = load(root / "summary.json")
    meta = load(root / "metadata.json")
    ref_pin = pin if "calibration" in summary["bound_model"] else None
    binding(root, summary, loaded, ref_pin)
    require(summary["model"] == key
            and identity(summary["execution_plan"]) == identity(meta["execution_plan"])
            and summary["stopped_cleanly"] is True and summary["orders"][0]["all_complete"] is True
            and loaded["probe_sha256"] == ready["bound_model"]["probe_sha256"]
            and summary["execution_plan"]["weights_sha256"] == ready["execution_plan"]["weights_sha256"],
            "offline reference has a different model or did not complete")
    plan, order = meta["execution_plan"], summary["orders"][0]
    if plan["engine"] == "eager":
        # The serial reference may deliberately use a different extractor.
        check_frontend(summary)
    require(0 < summary["start_ns"] <= summary["ready_ns"] <= order["finish"] <= summary["exit_ns"],
            "invalid offline reference lifecycle")
    values = []
    if ref_pin is not None:
        # A calibrated reference may contain several repeats. Validate all
        # counted rows, even though we compare replies to the first order.
        count = len(summary["orders"])
        if count > 1:
            trial, values = score(root, signed, count, key=key, calibrated=True)
            require(trial["equal"], "calibrated offline repeats diverged")
        measured = verified_calibration(root, summary, ref_pin)
        current = ready["bound_model"]["calibration"]
        require(summary["calls"] == count * len(signed)
                and all(measured[k] == current[k] for k in ("fingerprint", "selected_layers")),
                "offline reference used a different calibration or call count")
    if not values:
        with (root / "outputs/000.jsonl").open("rb") as stream:
            for raw, target in zip(stream, signed, strict=True):
                row = decode(raw)
                values.append((check_output(row, target), row["tokens"], row["text"]))
        check_trace(root, 0, order, signed, values, summary["ready_ns"], plan if plan["engine"] == "eager" else None)
    return [identity([tokens, text]) for _, tokens, text in values], ref_pin


def response_timing(response, roundtrip):
    timing = {k: response["timing_ms"][k] for k in ("queue", "backend", "server")}
    require(all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in timing.values())
            and timing["queue"] + timing["backend"] <= timing["server"] + 1e-6
            and timing["server"] <= roundtrip + 1e-6, "invalid server clock")
    return timing


def verify_reply(raw, ready, rid, target, roundtrip, capture=None, *, position=None):
    response = decode(raw)
    _, _, lang, _, pin = target
    check_reply(response, ready, rid, lang, pin)
    signature = identity([response["tokens"], response["text"]])
    timing = response_timing(response, roundtrip)
    if capture is not None:
        capture.observe(target[0], signature, response["text"])
    if position is not None:
        position(response)
    return signature, timing


FAILURES = {409: ("duplicate_active_id",), 422: ("no_eos",), 429: ("queue_full",),
            500: ("backend_failure",), 503: ("owner_failed", "not_ready"), 504: ("queue_timeout",)}


def verify_failure(raw, ready, rid, target, status, roundtrip, *, position=None):
    """Keep a server failure clock only for the same PCM, owner and protocol outcome."""
    response = decode(raw)
    _, _, lang, _, pin = target
    require(response["request_id"] == rid and response["language"] == lang
            and response["pcm_sha256"] == pin and response["mode"] == ready["mode"]
            and response["ok"] is False and response["eos"] is False
            and response["error"] in FAILURES[status], "unbound error response")
    tokens = response["tokens"]
    require(type(response["text"]) is str and type(tokens) is list
            and len(tokens) <= ready["execution_plan"]["max_tokens"]
            and all(type(t) is int and 0 <= t < ready["bound_model"]["projection"] for t in tokens)
            and (status == 422 or (not tokens and not response["text"])), "invalid error result")
    timing = response_timing(response, roundtrip)
    if status == 504 and ready["mode"] == "eager":
        require(timing["queue"] >= ready["queue_timeout_ms"] and timing["backend"] == 0,
                "inconsistent eager queue timeout")
    if response["error"] in ("duplicate_active_id", "queue_full", "not_ready"):
        require(timing["queue"] == timing["backend"] == 0, "unexpected work for a rejected request")
    if position is not None:
        position(response)
    return timing


def event(pair, index, lane, samples, due):
    return dict(pair=pair, index=index, side=lane % 2, lane=lane, samples=samples, due_ms=due,
                sent_ms=None, end_ms=None, status=None, error="not_sent")


def schedule(signed, clients, repeats, interval):
    pairs = len(signed) * repeats
    require(clients % 2 == 0 and 2 <= clients <= 128 and clients <= 2*pairs,
            "use an even client count, at most 128 and at most two per scheduled pair")
    return [event(i, i % len(signed), 2*(i % (clients//2))+side,
                  signed[i % len(signed)][3], i*interval if interval else None)
            for i in range(pairs) for side in (0, 1)]


MAX_PACED_EVENTS = 500_000
REPLY_PROOF = "ordered_signatures_v1"
ARRIVAL_VERSION = "paired_recordings_v1"
INDEPENDENT_VERSION = "independent_recordings_v1"
ARRIVAL_FIELDS = ("arrival_version", "arrival_pattern", "arrival_seed", "arrival_sha256")


def arrival_options(parser):
    parser.add_argument("--arrival-pattern", choices=("cyclic", "shuffled", "independent"),
                        help="paired rotation (default), paired draws, or independent draws per client")
    parser.add_argument("--arrival-seed", type=int, help="required with shuffled or independent, integer in [0, 2^63)")


def arrival_args(args):
    pattern, seed = getattr(args, "arrival_pattern", None), getattr(args, "arrival_seed", None)
    require(getattr(args, "audio_seconds", None) is not None or pattern is seed is None,
            "arrival options require --audio-seconds")
    return ("cyclic" if pattern is None else pattern), seed


def arrival_binding(events, pattern, seed):
    # Pin the actual schedule independently of its name and seed. A second
    # seed generating identical slots is not additional workload diversity.
    h = hashlib.sha256()
    independent = pattern == "independent"
    for row in events:
        require((row["pair"] is None) == ("ordinal" in row) == independent, "different stream protocol")
        stream = ([row["lane"], row["side"], row["ordinal"], row["index"]] if independent else
                  [row["pair"], row["index"], row["lane"]])
        h.update(canonical([*stream, row["samples"], int(row["due_ms"] * 16),
                            int(row["next_due_ms"] * 16)]) + b"\n")
    return dict(arrival_version=INDEPENDENT_VERSION if independent else ARRIVAL_VERSION,
                arrival_pattern=pattern, arrival_seed=seed,
                arrival_sha256=h.hexdigest())


def recording_scope(patterns):
    values = {p == "independent" for p in patterns}
    if not values:
        return "unverified"
    if len(values) == 2:
        return "mixed_whole_recordings"
    return "independent_whole_recordings" if True in values else "paired_whole_recordings"


def check_slot(row, target):
    keys = ("pair", "index", "lane", "side", "samples", "due_ms", "next_due_ms", "ordinal")
    require(identity({k: row[k] for k in keys if k in row}) ==
            identity({k: target[k] for k in keys if k in target}), "arrival order changed")


def draw_recording(seed, lane_pair, ordinal, count, *, version=ARRIVAL_VERSION):
    """Draw by (protocol, seed, stream, ordinal), stable across Python versions and client counts."""
    # Rejection sampling rather than rounding or taking a biased remainder.
    require(type(count) is int and 0 < count < 1 << 64, "invalid manifest length")
    bound = (1 << 64) // count * count
    retry = 0
    while True:
        key = f"{version}/{seed}/{lane_pair}/{ordinal}/{retry}".encode("ascii")
        value = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
        if value < bound:
            return value % count
        retry += 1


def reply_digest(events, signatures):
    """Bind successful token/text signatures in schedule order, including a slot for every failure."""
    return identity([sig if e["error"] is None else None
                     for e, sig in zip(events, signatures, strict=True)])


def closed_reply(event):
    """The listener returned a valid 200, but its verified connection did not survive."""
    return (type(event.get("status")) is int and event["status"] == 200
            and event.get("error") == "connection_lost" and event.get("reused") is False
            and event.get("failure_verified") is True and "changed" not in event)


def recording_clocks(sizes, clients, pattern, seed, *, horizon=None):
    """Merge per-stream sample clocks. The preflight consumes this same sequence without a horizon."""
    version = INDEPENDENT_VERSION if pattern == "independent" else ARRIVAL_VERSION
    copies = 1 if pattern == "independent" else 2

    def choose(stream, ordinal):
        if pattern == "cyclic":
            return (stream + ordinal) % len(sizes)
        return draw_recording(seed, stream, ordinal, len(sizes), version=version)

    queue = []
    for stream in range(clients//copies):
        index = choose(stream, 0)
        queue.append((sizes[index], stream, 0, index))
    heapq.heapify(queue)
    while queue:
        due, stream, ordinal, index = heapq.heappop(queue)
        nxt = choose(stream, ordinal + 1)
        yield due, stream, ordinal, index, due + sizes[nxt]
        if horizon is None or due < horizon:
            heapq.heappush(queue, (due + sizes[nxt], stream, ordinal+1, nxt))


def audio_schedule(signed, clients, seconds, window, pattern="cyclic", seed=None):
    """Run each stream to the end of its last complete recording, without clipping or replacing it."""
    require(type(clients) is int and 2 <= clients <= 128 and clients % 2 == 0, "use 2..128 even clients")
    require(type(window) is int and type(seconds) is int and 0 < window <= seconds and seconds % window == 0
            and seconds//window <= 10000, "use 1..10000 complete audio windows")
    sizes = [row[3] for row in signed]
    require(sizes and all(type(n) is int and 0 < n <= window*16000 for n in sizes),
            "the window must cover the longest recording")
    require((pattern == "cyclic" and seed is None) or
            (pattern in ("shuffled", "independent") and type(seed) is int and 0 <= seed < 1 << 63),
            "cyclic takes no seed, shuffled and independent need a seed in [0, 2^63)")
    require(pattern != "shuffled" or len(set(sizes)) > 1, "shuffled requires different recording lengths")

    limit = seconds * 16000
    # A very short or malformed manifest must not create an unbounded plan.
    lower = limit // sum(sizes) * len(sizes) if pattern == "cyclic" else (limit-1) // max(sizes) + 1
    require(lower * clients <= MAX_PACED_EVENTS, "audio schedule exceeds 500000 events")
    events, seen, main = [], set(), 0
    copies = 1 if pattern == "independent" else 2
    for due, stream, ordinal, index, nxt in recording_clocks(sizes, clients, pattern, seed, horizon=limit):
        require(len(events)+copies <= MAX_PACED_EVENTS, "audio schedule exceeds 500000 events")
        pair = len(events) // 2 if copies == 2 else None
        for lane in range(copies*stream, copies*(stream+1)):
            row = event(pair, index, lane, sizes[index], due/16)
            if copies == 1:
                row["ordinal"] = ordinal
            row["next_due_ms"] = nxt/16
            events.append(row)
        if due <= limit:
            seen.add(index)
            main += copies
    require(len(seen) == len(signed), "increase --audio-seconds to include the entire manifest")
    if pattern == "shuffled" and clients > 2:
        require(main % clients or any(events[i]["due_ms"] != events[i+clients-1]["due_ms"]
                                      for i in range(0, main, clients)),
                "all arrivals synchronized, increase --audio-seconds or vary recording lengths")
    return events


def replay(ready, signed, tasks, events, clients, timeout, *, capture=None, diagnostic=None, lane_owners=None, routing=None):
    """Keep at most one prepared recording per lane, and never reconnect a failed lane."""
    owners = [ready] * clients if lane_owners is None else lane_owners
    require(len(owners) == clients and (diagnostic is None or lane_owners is None),
            "expected a single owner for batch tracing or a verified owner per lane")
    nonce = diagnostic["session"] if diagnostic else secrets.token_hex(8)
    fingerprints = [None] * len(events)
    blocked = set()
    prepared = {}
    assignments = [[] for _ in range(clients)]
    for index, row in enumerate(events):
        assignments[row["lane"]].append(index)

    def work(lane):
        for index in assignments[lane]:
            if lane in blocked:
                break
            event = events[index]
            row, path = tasks[event["index"]]
            try:
                bound = dict(row, pcm_sha256=signed[event["index"]][-1])
                prepared[index] = read_request(bound, path)
            except (OSError, EOFError, ValueError, wave.Error):
                event["error"] = "input_changed"
                continue
            yield (event["due_ms"] or 0)/1000, index

    def prepare(index):
        event = events[index]
        home = owners[event["lane"]]
        rid = f"replay-{nonce}-{index}"
        target = signed[event["index"]]
        headers = {"X-Request-Id": rid, "X-Language": target[2], "Content-Type": "application/octet-stream"}

        def complete(start, sent, raw, error, reused):
            if routing is None:
                route, end = home, time.monotonic() - start
            else:
                route, end = routing.finish(index,start,time.monotonic)
            position = None
            if diagnostic is not None:
                diagnostic.setdefault("epoch_ns", round(start*1e9))
                position = lambda response: diagnostic["record"](response, event)
            status = 200 if not error else int(error[5:]) if error.startswith("http_") else None
            event.update(sent_ms=sent*1000, end_ms=end*1000, status=status, error=error, reused=reused)
            if status == 200:
                try:
                    signature, event["timing_ms"] = verify_reply(
                        raw, route, rid, target, (end-sent)*1000, capture if reused else None, position=position)
                    if reused:
                        fingerprints[index] = signature
                    else:
                        # The physical row still consumed backend work. Retain
                        # its clocks, never its signature or quality credit.
                        event.update(error="connection_lost", failure_verified=True)
                except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
                    event["error"] = "invalid_reply"
            elif status is not None and reused:
                try:
                    event["timing_ms"] = verify_failure(raw, route, rid, target, status, (end-sent)*1000,
                                                        position=position)
                    event["failure_verified"] = True
                except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
                    # Preserve HTTP status even if we cannot attribute the payload.
                    event["failure_verified"] = False
            if (not reused or status is None or event["error"] == "invalid_reply"
                    or event.get("failure_verified") is False):
                event["error"] = event["error"] or "connection_lost"
                blocked.add(event["lane"])
                return False
            return True

        return prepared.pop(index), headers, complete

    options = {}
    if routing is None:
        lanes = [(owner["ports"][i % 2], work(i)) for i, owner in enumerate(owners)]
        by_port = {port: owners[i] for i, (port, _) in enumerate(lanes)}
    else:
        require(diagnostic is None and lane_owners is not None, "use verified pool owners")
        lanes = [(tuple(o["ports"][i % 2] for o in routing.owners),work(i)) for i in range(clients)]
        by_port = {p:o for o in routing.owners for p in o["ports"]}
        options["dispatch"] = routing.start
    drive(lanes, lambda conn: health(conn, by_port[conn.port], timeout), prepare, time.monotonic,
          "threads", **options)
    return fingerprints


def reconcile(counts, events):
    """Only a dedicated owner can account for the complete run without a prior snapshot."""
    statuses = Counter(e["status"] for e in events)
    terminal = (200, 422, 500, 503, 504)
    require(all(type(n) is int and n >= 0 for n in counts.values())
            and all(counts.get(str(code), 0) == statuses[code] for code in terminal)
            and counts.get("accepted", 0) == sum(statuses[c] for c in terminal)
            and counts.get("rejected_full", 0) == statuses[429]
            and counts.get("duplicate_active_id", 0) == statuses[409]
            and not counts.get("write_failed") and not counts.get("connection_limit")
            and not counts.get("worker_start_failed"),
            "the owner handled other work or a response went missing")


def wait_calibration(path, limit):
    # execute() emits this *after* the HTTP owner's exit.json. emit() opens
    # the file exclusively then writes a single JSON record and a newline.
    while True:
        require(not path.is_symlink(), "unsafe final calibration receipt")
        if path.exists():
            require(path.is_file() and path.stat().st_size <= 32 << 20, "invalid final calibration receipt")
            with path.open("rb") as stream:
                if stream.seek(0, os.SEEK_END):
                    stream.seek(-1, os.SEEK_END)
                    if stream.read(1) == b"\n":
                        return
        require(time.monotonic() < limit, "calibration receipt timed out")
        time.sleep(.05)


def drain(root, ready, events, timeout, pin=None, *, details=None):
    stop = time.monotonic_ns()
    with (root / "STOP").open("xb"):
        pass
    if details is not None:
        details["drain"] = dict(stop_ns=stop, owner_exit_ms=None, observed_ms=None, verified_ms=None)
    limit = time.monotonic()+timeout
    while not (root / "exit.json").exists():
        require(time.monotonic() < limit, "owner drain timed out")
        time.sleep(.05)
    observed = time.monotonic_ns()
    if details is not None:
        details["drain"]["observed_ms"] = (observed-stop)/1e6
    final = load(root / "exit.json")
    require(all(identity(ready[k]) == identity(final[k]) for k in ("pid", "mode", "model", "execution_plan", "bound_model"))
            and final["stopped_cleanly"] is True, "unclean stop or different owner")
    loaded = check_deployment(root, final, ready["execution_plan"], pin is not None)
    if ready["execution_plan"]["engine"] == "direct":
        require(len(final["responses"]) == 2 and all(identity(ready[k]) == identity(final[k])
                for k in ("active", "release")), "native owner failed")
        check_direct_shutdown(final, sum(c.get("accepted", 0) for c in final["responses"]), online=True)
        for side, counts in enumerate(final["responses"]):
            reconcile(counts, [e for e in events if e["side"] == side])
        return {}, None
    require(identity(verify_warmup(final)) == identity(verify_warmup(ready)),
            "online warmup changed during service")
    require(final["failure"] is None and final["ports"] == ready["ports"]
            and type(final["batch_size"]) is int and final["batch_size"] == ready["batch_size"]
            and final["start_ns"] == ready["start_ns"] and final["ready_ns"] == ready["ready_ns"]
            and all(type(final[k]) is int for k in ("start_ns", "ready_ns", "exit_ns"))
            and 0 < final["start_ns"] <= final["ready_ns"] <= stop <= final["exit_ns"] <= observed,
            "eager owner failed")
    if details is not None:
        details["drain"]["owner_exit_ms"] = (final["exit_ns"]-stop)/1e6
    capacity = verify_queue(final)
    counts = final["counts"]
    peak = counts.get("peak_queue", 0)
    require(type(peak) is int and 0 <= peak <= min(counts.get("accepted", 0), capacity)
            and bool(peak) == bool(counts.get("accepted", 0)), "impossible peak queue depth")
    if details is not None:
        details["peak_queue"] = peak
    reconcile(counts, events)
    widths = {k[6:]: n for k, n in counts.items() if k.startswith("batch_") and n}
    require(set(widths) <= set(map(str, range(1, ready["batch_size"]+1)))
            and type(final["calls"]) is int and identity(widths) == identity(final["physical_widths"])
            and sum(widths.values()) == counts.get("batches", 0)
            and sum(int(n) * k for n, k in widths.items()) == counts.get("backend_rows", 0)
            == final["calls"] == counts.get("200", 0) + counts.get("422", 0),
            "physical batches do not match successful calls")
    if details is not None:
        details.update(frontend=final["frontend"])
        if final["execution_plan"]["eager_frontend"].endswith("prefetch"):
            details.update(prefetch={k.removeprefix("prefetch_"): v for k, v in counts.items()
                                     if k.startswith("prefetch_")})
    if pin is None:
        return widths, None
    try:
        wait_calibration(root / "calibration-final.json", limit)
        binding(root, final, loaded, pin)
        return widths, verified_calibration(root, final, pin)
    except (ValueError, KeyError, TypeError, OSError, RecursionError, OverflowError) as exc:
        raise CalibrationEvidenceError("final calibration receipt failed verification") from exc


def distribution(values):
    rows = sorted(values)
    if not rows:
        return None
    return {f"p{p}": rows[(len(rows)*p + 99)//100-1] for p in (50, 95, 99)}


def metrics(events):
    good = [e for e in events if e["error"] is None]
    failures = [e for e in events if e["error"] is not None]
    measured = [e for e in failures if e["sent_ms"] is not None and e["end_ms"] is not None]
    verified = [e for e in failures if e.get("failure_verified") is True]
    timing = dict(client_measured=len(measured), client_missing=len(failures)-len(measured),
                  server_verified=len(verified), server_unverified=len(failures)-len(verified),
                  response_ms=distribution(e["end_ms"]-e["sent_ms"] for e in measured),
                  arrival_to_end_ms=distribution(e["end_ms"]-e["due_ms"] for e in measured
                                                if e["due_ms"] is not None),
                  queue_ms=distribution(e["timing_ms"]["queue"] for e in verified),
                  backend_ms=distribution(e["timing_ms"]["backend"] for e in verified),
                  server_ms=distribution(e["timing_ms"]["server"] for e in verified))
    return dict(planned=len(events), sent=sum(e["sent_ms"] is not None for e in events),
                successful=len(good), failed=len(failures), failure_timing=timing,
                errors=dict(Counter(e["error"] for e in events if e["error"])),
                response_ms=distribution(e["end_ms"]-e["sent_ms"] for e in good),
                arrival_to_end_ms=distribution(e["end_ms"]-e["due_ms"] for e in good if e["due_ms"] is not None),
                send_lag_ms=distribution(e["sent_ms"]-e["due_ms"] for e in events
                                         if e["sent_ms"] is not None and e["due_ms"] is not None),
                queue_ms=distribution(e["timing_ms"]["queue"] for e in good),
                backend_ms=distribution(e["timing_ms"]["backend"] for e in good))


def audio_windows(events, clients, seconds, window, deadline_ms):
    """Group by scheduled capture end, never by the time a reply happened to arrive."""
    independent = bool(events) and events[0]["pair"] is None
    require(all((e["pair"] is None) == ("ordinal" in e) == independent for e in events),
            "inconsistent recording stream assignment")
    def count(rows):
        planned = {e["lane"] for e in rows}
        missed = {e["lane"] for e in rows if not e["on_time"]}
        behind = {e["lane"] for e in rows if not e["kept_pace"]}
        return dict(**metrics(rows), changed=sum(bool(e.get("changed")) for e in rows),
                    on_time=sum(e["on_time"] for e in rows), kept_pace=sum(e["kept_pace"] for e in rows),
                    captures_across_boundary=sum(e["capture_crossed_boundary"] for e in rows),
                    completed_after_window=sum(e["completed_after_window"] is True for e in rows),
                    planned_clients=len(planned), on_time_clients=len(planned-missed),
                    paced_clients=len(planned-behind),
                    successful_clients=len({e["lane"] for e in rows if e["error"] is None}))

    def grouped(rows):
        total = count(rows)
        listeners = [count([e for e in rows if e["side"] == side]) for side in (0, 1)]
        if independent:
            return dict(**total, listeners=listeners)
        pairs = Counter(e["pair"] for e in rows if e["on_time"])
        paced = Counter(e["pair"] for e in rows if e["kept_pace"])
        return dict(**total, listeners=listeners, pairs=len(rows)//2,
                    pairs_on_time=sum(n == 2 for n in pairs.values()),
                    pairs_kept_pace=sum(n == 2 for n in paced.values()))

    sent = sorted(e["sent_ms"] for e in events if e["sent_ms"] is not None)
    ended = sorted(e["end_ms"] for e in events if e["end_ms"] is not None)
    for e in events:
        e["on_time"] = (e["error"] is None and e["status"] == 200 and e.get("reused") is True
                        and e.get("changed") is False and e["sent_ms"] is not None and e["end_ms"] is not None
                        and e["due_ms"]-1e-6 <= e["sent_ms"] <= e["end_ms"] <= e["due_ms"]+deadline_ms)
        # A loose latency budget must not qualify a blocked lane which
        # cannot issue its next completed recording at the scheduled time.
        e["kept_pace"] = e["on_time"] and e["end_ms"] <= e["next_due_ms"]
        e["tail"] = e["due_ms"] > seconds*1000
        # Right-closed windows. One input sample is exactly 1/16 ms.
        index = int((e["due_ms"]*16-1)//(window*16000))
        e["window_index"] = None if e["tail"] else index
        e["capture_start_ms"] = e["due_ms"]-e["samples"]/16
        e["capture_crossed_boundary"] = e["capture_start_ms"] < index*window*1000
        e["completed_after_window"] = (e["end_ms"] > (index+1)*window*1000
                                       if not e["tail"] and e["end_ms"] is not None else None)
    windows, begin = [], 0
    for end in range(window*1000, seconds*1000+1, window*1000):
        stop = bisect_right(events, end, lo=begin, key=lambda e: e["due_ms"])
        part = grouped(events[begin:stop])
        issued = bisect_right(sent, end)
        complete = (part["kept_pace"] == part["planned"] if independent else
                    part["pairs"] == part["pairs_kept_pace"])
        part.update(begin_ms=end-window*1000, end_ms=end, unsent_at_end=stop-issued,
                    in_flight_at_end=issued-bisect_right(ended, end),
                    passed=part["paced_clients"] == clients and complete)
        windows.append(part)
        begin = stop
    tail = grouped(events[begin:])
    passed = sum(w["passed"] for w in windows)
    return dict(windows=windows, passed_windows=passed, total_windows=len(windows), tail=tail,
                first_missed_plan=next((dict(e) for e in events if not e["kept_pace"]), None),
                passed=passed == len(windows) and tail["kept_pace"] == tail["planned"])


def run(a):
    root, manifest, out = a.owner.resolve(strict=True), a.manifest.resolve(strict=True), a.output.resolve()
    require(not out.exists() and not out.is_relative_to(APP) and not out.is_relative_to(root),
            "choose a fresh output directory outside app and the service run")
    require(a.repeats >= 1 and math.isfinite(a.interval_ms) and a.interval_ms >= 0
            and 1 <= a.timeout <= 86400 and 1 <= a.stop_timeout <= 86400, "invalid schedule or timeout")
    key = a.expect_id
    require(SAFE_ID.fullmatch(key), "invalid registered model identifier")
    pin = getattr(a, "calibration_sha256", None)
    if pin is not None:
        require(a.stop and a.engine == "eager" and re.fullmatch(r"[a-f0-9]{64}", pin),
                "--calibration-sha256 needs a trusted lowercase SHA-256, eager and --stop")
    ready = owner(root, key, a.device, a.engine, pin)
    require_prefetch = getattr(a, "require_prefetch", False)
    if require_prefetch:
        require(a.stop and a.engine == "eager" and ready["execution_plan"]["eager_frontend"].endswith("prefetch")
                and a.clients > ready["batch_size"],
                "--require-prefetch needs an exclusive eager prefetch owner, --stop and more clients than batch width")
    if a.require_width is not None:
        require(a.stop and a.engine == "eager" and 1 <= a.require_width <= min(ready["batch_size"], a.clients),
                "--require-width needs --stop and a feasible eager width")
    languages = ready["languages"]
    manifest_pin = digest(manifest)
    signed = inputs(manifest, languages)
    rows, tasks = ingest(manifest, languages)
    require(len({r[1] for r in signed}) == len(signed) == len(tasks) == len(rows)
            and all(tuple(r[k] for k in ("index", "request_id", "language", "samples")) == s[:4]
                    for (r, _), s in zip(tasks, signed, strict=True)), "changed input order or duplicate ID")
    seconds = getattr(a, "audio_seconds", None)
    window = getattr(a, "window_seconds", None)
    deadline_ms = getattr(a, "deadline_ms", None)
    pattern, seed = arrival_args(a)
    if seconds is None:
        require(window is None and deadline_ms is None, "window and deadline require --audio-seconds")
        events = schedule(signed, a.clients, a.repeats, a.interval_ms)
    else:
        require(a.stop and a.reference and type(deadline_ms) is int and 0 < deadline_ms <= 86_400_000
                and a.interval_ms == 0 and a.repeats == 1,
                "--audio-seconds requires --stop, --reference and --deadline-ms, without repeats or fixed intervals")
        window = 30 if window is None else window
        events = audio_schedule(signed, a.clients, seconds, window, pattern, seed)
    baseline, ref_pin = (reference(a.reference.resolve(strict=True), ready, signed, pin)
                         if a.reference else (None, None))
    diagnostic = None
    require(getattr(a, "diagnose_batches", False) == ("batch_trace" in ready["execution_plan"]),
            "select --diagnose-batches on both owner and replay, or neither")
    if "batch_trace" in ready["execution_plan"]:
        tools = str(Path(__file__).resolve().parent)
        if tools not in sys.path:
            sys.path.insert(0, tools)
        import online_batch_trace as batches
        require(seconds is not None and a.engine == "eager" and pin is None and ref_pin is None
                and ready["execution_plan"]["batch_trace"] == batches.VERSION
                and len(events) <= batches.MAX_ROWS,
                "--diagnose-batches requires a plain eager audio replay with at most 131072 events")
        diagnostic = dict(session=secrets.token_hex(8), record=batches.position)
    capture = None
    if getattr(a, "quality_labels", None) is not None:
        require(seconds is not None and a.engine == "eager" and pin is None and ref_pin is None,
                "--quality-labels requires an uncalibrated eager recording replay")
        tools = str(Path(__file__).resolve().parent)
        if tools not in sys.path:
            sys.path.insert(0, tools)
        from online_quality import Capture
        try:
            capture = Capture(a.quality_labels, signed, baseline)
        except (OSError, TypeError, KeyError, ValueError, IndexError, OverflowError, RecursionError):
            raise ValueError("check private label coverage, languages and scoring tools") from None
    out.mkdir(parents=True, mode=0o700)
    plan = dict(schema=1, model_id=key, engine=a.engine, device=a.device, owner_pid=ready["pid"],
                driver="threads", tool_sha256=digest(Path(__file__)), build_sha256=digest(APP / "SHA256SUMS"),
                cache_key=ready["bound_model"]["cache_key"], validation_digest=identity(signed),
                clients=a.clients, repeats=a.repeats, interval_ms=a.interval_ms,
                reference=baseline is not None, stop=a.stop, require_width=a.require_width,
                reference_digest=identity(baseline) if baseline is not None else None,
                calibration_sha256=pin, reference_calibration_sha256=ref_pin,
                configured_width=ready.get("batch_size"), planned=len(events))
    if a.engine == "eager":
        plan.update(eager_frontend=ready["execution_plan"]["eager_frontend"], require_prefetch=require_prefetch,
                    queue_capacity=ready["queue_capacity"], queue_timeout_ms=ready["queue_timeout_ms"],
                    batch_wait_ms=ready["batch_wait_ms"])
        if "warmup" in ready:
            plan.update(warmup=ready["warmup"], startup_ms=(ready["ready_ns"]-ready["start_ns"])/1e6)
    if seconds is not None:
        plan.update(audio_seconds=seconds, window_seconds=window, deadline_ms=deadline_ms,
                    traffic="continuous_audio", repeats=None, reply_proof=REPLY_PROOF,
                    **arrival_binding(events, pattern, seed))
    if capture is not None:
        plan["quality_request"] = capture.request
    if diagnostic is not None:
        plan.update(batch_trace=batches.request(diagnostic["session"]), diagnostic_only=True,
                    batch_review_sha256=digest(Path(batches.__file__)))
    emit(out / "plan.json", plan)
    issues = []
    widths, accounting, calibrated = {}, "not_requested", None
    details = {}
    signatures = [None]*len(events)
    try:
        signatures = replay(ready, signed, tasks, events, a.clients, a.timeout,
                            **({"capture": capture} if capture is not None else {}),
                            **({"diagnostic": diagnostic} if diagnostic is not None else {}))
    except (ValueError, KeyError, TypeError, OverflowError, OSError, http.client.HTTPException,
            threading.BrokenBarrierError) as exc:
        issues.append("driver_" + type(exc).__name__)
    try:
        require(digest(manifest) == manifest_pin and inputs(manifest, languages) == signed, "input changed")
    except (ValueError, OSError, EOFError, wave.Error):
        issues.append("input_changed")
    try:
        require(identity(owner(root, key, a.device, a.engine, pin)) == identity(ready), "owner changed")
        for port in ready["ports"]:
            with closing(http.client.HTTPConnection(HOST, port, timeout=a.timeout)) as conn:
                health(conn, ready, a.timeout)
    except (ValueError, KeyError, TypeError, OSError, http.client.HTTPException):
        issues.append("owner_changed_or_unavailable")
        if a.stop:
            accounting = "unverified"
    else:
        if a.stop:
            try:
                widths, calibrated = drain(root, ready, events, a.stop_timeout, pin, details=details)
                details["drain"]["verified_ms"] = (time.monotonic_ns()-details["drain"]["stop_ns"])/1e6
                accounting = "matched"
            except CalibrationEvidenceError:
                issues.append("calibration_not_verified")
                accounting = "failed"
            except (ValueError, KeyError, TypeError, OSError):
                issues.append("drain_or_accounting_failed")
                accounting = "failed"
    changed, first = 0, {}
    for event, sig in zip(events, signatures, strict=True):
        if event["error"] is not None or sig is None:
            continue
        index = event["index"]
        expected = baseline[index] if baseline else first.setdefault(index, sig)
        event["changed"] = sig != expected
        changed += int(event["changed"])
    if a.require_width is not None and max(map(int, widths), default=0) < a.require_width:
        issues.append("required_width_not_observed")
    if require_prefetch and not details.get("frontend", {}).get("prepared_rows"):
        issues.append("required_prefetch_not_observed")
    if seconds is not None:
        paced = audio_windows(events, a.clients, seconds, window, deadline_ms)
        if not paced["passed"]:
            issues.append("audio_window_or_tail_failed")
    if diagnostic is not None:
        try:
            require(digest(Path(batches.__file__)) == plan["batch_review_sha256"], "batch reviewer changed")
            checked = batches.verify(root, plan, load(root / "exit.json"), events, diagnostic["epoch_ns"],
                                     details["drain"]["stop_ns"], reference=a.reference)
            details["batch_measurement"] = dict(state="verified", epoch_ns=diagnostic["epoch_ns"],
                                                report_sha256=identity(checked))
        except (ValueError, KeyError, TypeError, OSError, OverflowError, IndexError, RecursionError, AttributeError):
            details["batch_measurement"] = dict(state="invalid_evidence")
            issues.append("batch_diagnostics_unverified")
    total = metrics(events)
    elapsed = max((e["end_ms"] or 0) for e in events)/1000
    ok = not issues and not changed and total["failed"] == 0
    summary = dict(**plan, **details, ok=ok, issues=issues, accounting=accounting, physical_widths=widths,
                   calibration=calibrated,
                   changed=changed, total=total, elapsed_s=elapsed,
                   complete_audio_x=sum(e["samples"] for e in events)/16000/elapsed if ok and elapsed and diagnostic is None else None,
                   listeners=[metrics([e for e in events if e["side"] == side]) for side in (0, 1)])
    if seconds is not None:
        # Window-local timing is diagnostic if the lifetime accounting or
        # owner identity failed. Only the overall verdict can qualify a run.
        paced.update(timing_pass=paced["passed"], passed=ok)
        summary.update(audio_clock=paced, reply_sha256=reply_digest(events, signatures))
    with (out / "events.jsonl").open("xb") as stream:
        for event in events:
            stream.write(canonical(event) + b"\n")
    summary.update(trace_sha256=digest(out / "events.jsonl"), plan_sha256=digest(out / "plan.json"))
    if capture is not None:
        # A bad optional annotation must not erase the strict service evidence.
        try:
            summary["quality_result"] = capture.finish(out, a.reference, events, signatures)
        except (OSError, TypeError, KeyError, ValueError, IndexError, OverflowError, RecursionError):
            summary["quality_result"] = dict(state="invalid_evidence")
    emit(out / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--owner", type=Path, required=True, help="live registered run containing ready.json")
    parser.add_argument("--expect-id", required=True)
    parser.add_argument("--engine", choices=["eager", "direct"], required=True)
    parser.add_argument("--device", choices=["cpu", "910B3"], required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="compare each reply with offline outputs/000.jsonl")
    parser.add_argument("--diagnose-batches", action="store_true",
                        help="require measured batch order and timings from a dedicated diagnostic owner")
    parser.add_argument("--quality-labels", type=Path,
                        help="private client-side labels for optional post-drain counts on continuous eager traffic")
    parser.add_argument("--calibration-sha256", help="trusted single-window FC1 digest, requires eager and --stop")
    parser.add_argument("--clients", type=int, default=2, help="even count of persistent connections across both ports")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--interval-ms", type=float, default=0, help="delay between planned pairs, zero for closed loop")
    parser.add_argument("--audio-seconds", type=int, help="pace complete recordings per pair or per client")
    arrival_options(parser)
    parser.add_argument("--window-seconds", type=int, help="length of each audio window, default 30")
    parser.add_argument("--deadline-ms", type=int, help="per-recording deadline from scheduled capture end")
    parser.add_argument("--timeout", type=int, default=120, help="socket timeout in seconds")
    parser.add_argument("--stop", action="store_true", help="drain an exclusive owner and reconcile its lifetime counters")
    parser.add_argument("--require-prefetch", action="store_true", help="require a consumed CPU prefetch batch")
    parser.add_argument("--stop-timeout", type=int, default=180)
    parser.add_argument("--require-width", type=int, help="require an observed eager batch of at least this width")
    a = parser.parse_args(argv)
    os.umask(0o077)
    result = run(a)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    counts = result.get("quality_result", {}).get("state")
    if not result["ok"] or counts == "invalid_evidence":
        return 2
    return 3 if counts == "limited" else 0


if __name__ == "__main__":
    raise SystemExit(main())
