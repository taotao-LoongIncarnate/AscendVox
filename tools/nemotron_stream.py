"""Replay native Nemotron PCM on the local SDK or its loopback HTTP worker.

Record private chunk evidence. Paced latency uses ideal sample times rather
than the time a late client finally managed to submit its request.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
from dataclasses import asdict
import hashlib
from http.client import HTTPConnection
import json
import math
import os
from pathlib import Path
import resource
import sys
from threading import Barrier, Lock, Thread
from time import perf_counter_ns, sleep
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import parakeet_bench as bench
from tools.parakeet_bench import require, RATE
from serving.speech_http import Server, STREAMS
from serving.speech_queue import Limits

SCHEMA = "ascendvox.nemotron.pcm.v1"


def pcm(inputs, paths):
    for item, path in zip(inputs, paths, strict=True):
        with wave.open(path, "rb") as f:
            data = f.readframes(f.getnframes())
        require(len(data) == 2*item["samples"] and hashlib.sha256(data).hexdigest() == item["pcm_sha256"],
                "PCM changed")
        yield data


def packets(samples, chunk, first=None):
    """A distinct first packet can align later boundaries to the centered FFT."""
    if not samples:
        return []
    edge = min(chunk if first is None else first, samples)
    return [(0, edge)] + [(start, min(start+chunk, samples)) for start in range(edge, samples, chunk)]


def packet_plan(item, opts):
    return packets(item["samples"], opts["packet_samples"], opts.get("first_packet_samples"))


def first_row(item):
    return dict(request_id=item["request_id"], samples=item["samples"], chunks=[])


def record(row, reply, start, stop, sent, received, *, due=None):
    require(reply["offset"] == stop and reply["final"] is (stop == row["samples"]), "partial acknowledgement")
    row["chunks"].append(dict(pcm_start=start, pcm_stop=stop, text=reply["text"],
                              new_ids=list(reply["new_ids"]), new_frames=list(reply["new_frames"]),
                              encoded_frames=reply["encoded_frames"], final=reply["final"],
                              due_ns=due, sent_ns=sent, received_ns=received))


def sdk_wave(model, items, audio, opts):
    rows = [first_row(x) for x in items]
    work = [packet_plan(x, opts) for x in items]
    sessions = []
    begin = perf_counter_ns()
    try:
        for _ in items:
            sessions.append(model.open_stream(language=opts["language"]))
        for i in range(max(map(len, work))):
            ready = [b for b, boundaries in enumerate(work) if i < len(boundaries)]
            if i % 2:
                ready.reverse()
            entries = []
            for b in ready:
                start, end = work[b][i]
                entries.append((sessions[b], audio[b][2*start:2*end], end == items[b]["samples"]))
            sent = perf_counter_ns() - begin
            updates = model.stream_step(entries)
            received = perf_counter_ns() - begin
            for b, u in zip(ready, updates, strict=True):
                reply = dict(text=u.text, new_ids=u.new_ids, new_frames=u.new_frames,
                             encoded_frames=u.encoded_frames, offset=u.samples, final=u.final)
                record(rows[b], reply, *work[b][i], sent, received)
    except Exception as exc:
        for row in rows:
            if not row["chunks"] or not row["chunks"][-1]["final"]:
                row["error"] = type(exc).__name__
    finally:
        for session in sessions:
            session.close()
    return dict(wall_ns=perf_counter_ns()-begin, results=rows)


def call(address, path, body, headers, expected, method="POST", *, connection=None):
    conn = connection if connection is not None else HTTPConnection(*address, timeout=120)
    try:
        if connection is not None:
            headers = {**headers, "Connection": "keep-alive"}
        conn.request(method, path, body, headers)
        reply = conn.getresponse()
        payload = reply.read()
        if reply.status != expected:
            raise ValueError("http_" + str(reply.status))
        return bench.parse_json(payload)
    finally:
        if connection is None:
            conn.close()


def initial_offset(slot, opts):
    """Planned arrival within a single startup window, in nanoseconds."""
    return slot * opts.get("start_spread_ms", 0) * 1_000_000 // opts["streams"]


def http_wave(address, items, audio, opts):
    """Each slot has one in-flight packet. Only a new stream resets its audio clock."""
    refill = bool(opts.get("continuous_orders"))
    width = min(len(items), opts["streams"])
    start_time = []
    barrier = Barrier(width, action=lambda: start_time.append(perf_counter_ns()), timeout=60)
    available = iter(range(width, len(items)))
    lock = Lock()
    rows = [None] * len(items)

    def request(item, data, origin):
        row, route = first_row(item), None
        conn = HTTPConnection(*address, timeout=120) if opts.get("keep_alive") else None
        try:
            headers = {"X-Language": opts["language"]} if opts["language"] else {}
            reply = call(address, STREAMS, b"", headers, 201, connection=conn)
            route = STREAMS + "/" + reply["id"]
            if conn is not None:
                opened = conn.sock
                require(opened is not None, "stream socket closed on open")
                row["reused_packets"] = 0
            require(reply["offset"] == 0 and reply["sample_rate"] == RATE, "incompatible stream")
            row["opened_ns"] = perf_counter_ns()-origin
            for start, end in packet_plan(item, opts):
                due = end*10**9 // RATE if opts["paced"] else None
                if due is not None:
                    remaining = origin + due - perf_counter_ns()
                    if remaining > 0:
                        sleep(remaining/1e9)
                headers = {"Content-Type": "application/octet-stream", "X-Sample-Offset": str(start),
                           "X-Final": str(int(end == item["samples"]))}
                sent = perf_counter_ns()-origin
                if conn is not None:
                    require(conn.sock is opened, "stream socket changed")
                reply = call(address, route, data[2*start:2*end], headers, 200, connection=conn)
                record(row, reply, start, end, sent, perf_counter_ns()-origin, due=due)
                if conn is not None:
                    row["reused_packets"] += 1
        except Exception as exc:
            row["error"] = str(exc) if str(exc).startswith("http_") else type(exc).__name__
            if route:
                try:
                    call(address, route, None, {}, 200, "DELETE")
                except Exception:
                    pass
        finally:
            if conn is not None:
                conn.close()
        return row

    def client(slot):
        barrier.wait()
        zero = start_time[0]
        origin = zero + initial_offset(slot, opts)
        delay = origin - perf_counter_ns()
        if delay > 0:
            sleep(delay / 1e9)
        index = slot
        while index is not None:
            row = request(items[index], audio[index], origin)
            if refill:
                row.update(slot=slot, start_ns=origin-zero, released_ns=perf_counter_ns()-zero)
            rows[index] = row
            with lock:
                index = next(available, None)
                origin = perf_counter_ns()

    with ThreadPoolExecutor(width) as pool:
        list(pool.map(client, range(width)))
        elapsed = perf_counter_ns() - start_time[0]
    return dict(wall_ns=elapsed, results=rows)


@contextmanager
def transport(model, opts):
    if opts["transport"] == "sdk":
        yield lambda items, data: sdk_wave(model, items, data, opts), lambda: None
        return
    limits = Limits(batch_size=opts["batch_size"], queue_size=opts["queue"], streams=opts["streams"],
                    wait_ms=opts["wait_ms"], timeout=opts["timeout"], idle=300)
    with Server(model, port=0, limits=limits, connections=max(32, opts["streams"]+4)) as server:
        thread = Thread(target=server.serve_forever, args=(.05,))
        thread.start()
        try:
            yield lambda items, data: http_wave(server.server_address, items, data, opts), server.owner.metrics
        finally:
            server.shutdown()
            thread.join()


def quantiles(values):
    if not values:
        return None
    ordered = sorted(values)
    return dict(n=len(values), p50_ms=ordered[math.ceil(.5*len(values))-1]/1e6,
                p95_ms=ordered[math.ceil(.95*len(values))-1]/1e6,
                p99_ms=ordered[math.ceil(.99*len(values))-1]/1e6, max_ms=ordered[-1]/1e6)


def decisions(row):
    if "error" in row:
        return {"error": row["error"]}
    chunks = row["chunks"]
    return dict(text=chunks[-1]["text"], ids=[i for c in chunks for i in c["new_ids"]],
                frames=[i for c in chunks for i in c["new_frames"]], encoded_frames=chunks[-1]["encoded_frames"])


def continuous_exposure(rows, opts, wall, unique):
    """Time between open acknowledgement and last reply for completed streams."""
    width = opts["streams"]
    released, events, gaps = {}, {}, []
    segments = [[], [], []]
    prior_refill = 0
    changed = set()
    for i, row in enumerate(rows):
        slot, start, end = row["slot"], row["start_ns"], row["released_ns"]
        require(type(slot) is int and 0 <= slot < width
                and type(start) is int and type(end) is int and 0 <= start <= end <= wall,
                "invalid stream slot or lifetime")
        if i < width:
            require(slot == i and start == initial_offset(i, opts), "unexpected initial stream arrival")
        else:
            # A short initial clip can finish before other initial slots
            # are due. Only the lock-ordered refills must be monotonic.
            require(start >= max(released[slot], prior_refill), "overlapping or out-of-order stream refill")
            prior_refill = start
            gaps.append(start-released[slot])
        released[slot] = end
        opened = row.get("opened_ns")
        chunks = row["chunks"]
        if chunks or "error" not in row:
            require(type(opened) is int and 0 <= opened <= chunks[0]["sent_ns"]
                    and start + chunks[-1]["received_ns"] <= end, "inconsistent stream clock")
        elif opened is not None:
            require(type(opened) is int and 0 <= opened <= end-start, "inconsistent open time")
        if "error" not in row:
            a, b = start + opened, start + chunks[-1]["received_ns"]
            events[a] = events.get(a, 0) + 1
            events[b] = events.get(b, 0) - 1
        if i >= unique and decisions(row) != decisions(rows[i % unique]):
            changed.add(i % unique)
        for packet in chunks:
            # Segment by the original deadline. A delayed response stays
            # attributed to the media time at which the packet was due.
            due = start + packet["due_ns"]
            segments[min(2, 3*due//wall)].append(packet["received_ns"]-packet["due_ns"])
    active = peak = previous = total = full = 0
    for time, delta in sorted(events.items()):
        total += active * (time-previous)
        if active == width:
            full += time-previous
        active += delta
        peak = max(peak, active)
        previous = time
    require(active == 0 and peak <= width, "invalid active stream count")
    return dict(unique_inputs=unique, unstable_inputs=len(changed), refills=len(gaps), refill_gap=quantiles(gaps),
                peak_active=peak, mean_active=total/wall, full_width_ns=full,
                clock_lag_by_third=[quantiles(s) for s in segments])


def sdk_indices(inputs):
    from core.batching import order
    return order(range(len(inputs)), "duration", length=lambda i: inputs[i]["samples"], rank=None, limits=())


def summarize(inputs, waves, opts):
    """Rebuild order, PCM coverage, incremental tokens, tails and clocks."""
    wall = completed = completed_audio = 0
    rtts, first, finals, lag, first_media = [], [], [], [], []
    pairs = []
    if opts.get("sdk_order") == "duration":
        inputs = [inputs[i] for i in sdk_indices(inputs)]
    cycles = opts.get("continuous_orders", 0)
    if cycles:
        require(len(waves) == 1, "continuous traffic cannot contain wave barriers")
        require(len(inputs)*cycles > opts["streams"], "expected at least one replacement stream")
    for wi, wave_row in enumerate(waves):
        elapsed = wave_row["wall_ns"]
        require(type(elapsed) is int and elapsed > 0, "invalid wave time")
        group = inputs * cycles if cycles else inputs[wi*opts["streams"]:(wi+1)*opts["streams"]]
        require(group and len(group) == len(wave_row["results"]), "wrong wave width")
        wall += elapsed
        for item, row in zip(group, wave_row["results"], strict=True):
            require(item["request_id"] == row["request_id"] and row["samples"] == item["samples"],
                    "wrong request or sample count")
            expected = packet_plan(item, opts)
            chunks = row["chunks"]
            reused = row.get("reused_packets", 0)
            require(type(reused) is int and reused == (len(chunks) if opts.get("keep_alive") else 0),
                    "invalid persistent connection evidence")
            require(len(chunks) <= len(expected), "extra chunk")
            if "error" not in row:
                require(len(chunks) == len(expected), "missing final PCM")
            else:
                require(isinstance(row["error"], str) and row["error"], "missing failure reason")
            previous = frames = 0
            for c, (start, end) in zip(chunks, expected):
                require(c["pcm_start"] == start and c["pcm_stop"] == end
                        and c["final"] is (end == item["samples"]), "invalid packet order")
                sent, received = c["sent_ns"], c["received_ns"]
                due = end*10**9//RATE if opts["paced"] else None
                require(type(sent) is int and type(received) is int and previous <= sent <= received <= elapsed
                        and c["due_ns"] == due and (due is None or sent >= due), "invalid audio clock")
                require(isinstance(c["text"], str) and type(c["encoded_frames"]) is int
                        and c["encoded_frames"] >= frames and len(c["new_ids"]) == len(c["new_frames"])
                        and all(type(i) is int and 0 <= i < opts["blank"] for i in c["new_ids"])
                        and c["new_frames"] == sorted(c["new_frames"])
                        and all(type(f) is int and frames <= f < c["encoded_frames"] for f in c["new_frames"]),
                        "invalid incremental token evidence")
                previous, frames = received, c["encoded_frames"]
                rtts.append(received-sent)
                if due is not None:
                    lag.append(received-due)
            hyp = decisions(row)
            pairs.append((item, hyp))
            if "error" not in row:
                completed += 1
                completed_audio += item["samples"]
                token = next((c for c in chunks if c["text"].strip()), None)
                if token:
                    first_media.append(token["pcm_stop"]*10**9//RATE)
                    if opts["paced"]:
                        first.append(token["received_ns"])
                if opts["paced"]:
                    finals.append(chunks[-1]["received_ns"]-chunks[-1]["due_ns"])
    require(len(pairs) == len(inputs) * (cycles or 1), "dropped requests")
    result = dict(planned=len(pairs), completed=completed, wall_ns=wall,
                  completed_rtfx=completed_audio*10**9/(RATE*wall), quality=bench.quality(pairs),
                  packet_rtt=quantiles(rtts), first_nonempty_audio=quantiles(first_media),
                  first_nonempty_wall=quantiles(first), final_after_audio=quantiles(finals),
                  packet_clock_lag=quantiles(lag))
    if cycles:
        result["continuous"] = continuous_exposure(waves[0]["results"], opts, wall, len(inputs))
    return result


def configuration(model, language):
    net = model.network
    left, right = net.encoder.context
    require(net.kind == "rnnt" and model.sample_rate == RATE, "expected Nemotron RNNT at 16 kHz")
    return dict(left=left, right=right, language=language or "auto", prompt_id=net.language(language),
                sample_rate=RATE, hop=net.arch.frontend.hop, fft=net.arch.frontend.fft,
                subsampling=net.arch.encoder.factor, max_symbols=net.head.limit, blank_id=net.head.blank)


def validate_options(opts):
    streams = opts["streams"]
    tail = opts.get("tail_block_size", 0)
    require(type(tail) is int and 0 <= tail <= 64 and (not tail or (
        opts.get("profile") == "graph" and opts["replay_interval"] and tail != opts["block_size"]
        and opts["max_graphs"] >= 3)), "invalid decoder tail")
    require(type(opts.get("coalesce_stream", False)) is bool, "invalid coalesce_stream flag")
    require(type(opts.get("batch_subsample", False)) is bool, "invalid batch_subsample flag")
    require(type(opts.get("keep_alive", False)) is bool
            and (not opts.get("keep_alive") or opts["transport"] == "http"), "keep-alive requires HTTP")
    require(type(streams) is int and 1 <= streams <= 256, "expected 1 to 256 streams")
    require(opts["transport"] in ("http", "sdk") and type(opts["paced"]) is bool, "invalid transport")
    order = opts.get("sdk_order", "fifo")
    require(order == "fifo" or (order == "duration" and opts["transport"] == "sdk"),
            "duration scheduling requires offline SDK streams")
    cycles = opts.get("continuous_orders", 0)
    require(type(cycles) is int and 0 <= cycles <= 100 and (not cycles or opts["paced"]),
            "continuous orders require paced HTTP and 1 to 100 orders")
    spread = opts.get("start_spread_ms", 0)
    require(type(spread) is int and 0 <= spread <= 60000 and (not spread or cycles and streams > 1),
            "initial spread requires multiple paced continuous streams and 0 to 60000 ms")
    require(opts["transport"] == "http" or (not opts["paced"] and streams <= opts["batch_size"]),
            "pacing requires HTTP and the SDK submits one batch per packet tick")
    require(type(opts["packet_samples"]) is int and 0 < opts["packet_samples"] <= 2*RATE, "invalid packet")
    if "first_packet_samples" in opts:
        first = opts["first_packet_samples"]
        require(type(first) is int and 0 < first <= 2*RATE, "invalid first packet")
    Limits(batch_size=opts["batch_size"], queue_size=opts["queue"], streams=streams,
           wait_ms=opts["wait_ms"], timeout=opts["timeout"])


def elapsed_frames(samples, spec):
    """Valid centered mel frames, followed by one final causal subsampling drain."""
    length, factor = samples // spec["hop"], spec["subsampling"]
    require(type(factor) is int and factor in (2, 4, 8, 16), "unsupported causal stride")
    # The causal kernel uses two leading and one trailing zeros at every
    # stride, including the initial stage. Rounding up only once loses frames.
    for _ in range(factor.bit_length()-1):
        length = length // 2 + 1
    return length


def verify_envelope(doc):
    require(doc["report_sha256"] == bench.digest({k: v for k, v in doc.items() if k != "report_sha256"}),
            "changed report")
    inputs = doc["inputs"]
    require(inputs and doc["order_sha256"] == bench.digest(inputs), "changed order")
    for key in ("request_id", "pcm_sha256"):
        require(len(set(i[key] for i in inputs)) == len(inputs), "duplicate input")
    require(all(type(x["samples"]) is int and x["samples"] > 0 for x in inputs), "invalid samples")
    return inputs


def verify_warmup(opts, spec, receipt):
    width = opts["batch_size"]
    blocks = 1 + bool(opts.get("tail_block_size"))
    counts = receipt["counts"]
    require(opts["profile"] == "graph" and receipt["batch_size"] == width
            and type(receipt["wall_ns"]) is int and receipt["wall_ns"] > 0
            and receipt["chunk"] == spec["right"] + 1
            and receipt["samples"] == max(1, spec["right"]*spec["subsampling"])*spec["hop"]
            and receipt["slots"] == width*(1+blocks) <= opts["max_graphs"]
            and counts.get("stream_batches") == counts.get("stream_encoder_captures") == width
            and counts.get("stream_rows") == width*(width+1)//2
            and counts.get("new_encoder_frames") == receipt["chunk"] * counts["stream_rows"]
            and counts.get("decoder_captures") == width*blocks
            and counts.get("decoder_tail_warmups", 0) == (blocks-1)*width
            and not counts.get("graph_evictions"), "invalid stream warmup")


def verify(doc):
    inputs = verify_envelope(doc)
    opts, spec = doc["options"], doc["specification"]
    validate_options(opts)
    bench.check_startup_gc(opts, doc)
    warmed = opts.get("warm_streams", False)
    require(type(warmed) is bool and warmed == ("warmup" in doc), "inconsistent stream warmup")
    if warmed:
        verify_warmup(opts, spec, doc["warmup"])
    if "startup_gc" in doc:
        require(doc["load_ns"] >= doc["startup_gc"]["elapsed_ns"], "startup GC not included in load")
    require(doc["schema"] == SCHEMA and len(doc["runs"]) == opts["runs"] > 0, "invalid stream report")
    require(spec["blank_id"] == opts["blank"] and spec["sample_rate"] == RATE
            and spec["language"] == (opts["language"] or "auto"), "inconsistent model settings")
    for run in doc["runs"]:
        if opts.get("sdk_order") == "duration":
            require(run.get("indices") == sdk_indices(inputs) and all(type(i) is int for i in run["indices"]),
                    "incorrect duration indices")
        else:
            require("indices" not in run, "unexpected scheduling indices")
        stats = summarize(inputs, run["waves"], opts)
        require(stats == run["summary"], "inconsistent summary")
        wanted = 0
        for row in flatten(run):
            if "error" not in row:
                n = elapsed_frames(row["samples"], spec)
                require(row["chunks"][-1]["encoded_frames"] == n, "unflushed or duplicated encoder tail")
                wanted += n
        if stats["completed"] == stats["planned"]:
            counts = run["counts"]
            bench.check_encoder_fusions(opts, counts)
            require(not warmed or not any(counts.get(key) for key in
                    ("decoder_captures", "stream_encoder_captures", "graph_evictions")),
                    "traffic outside warmed stream shapes")
            if opts.get("tail_block_size"):
                first, tail = counts.get("decoder_first_blocks"), counts.get("decoder_tail_blocks")
                require(type(first) is int and first > 0 and type(tail) is int and tail >= 0
                        and first == counts.get("stream_batches")
                        and first + tail == counts.get("decoder_replays") == counts.get("decoder_borrowed_blocks")
                        and first*opts["block_size"] + tail*opts["tail_block_size"] == counts["decoder_joint_calls"],
                        "inconsistent stream block accounting")
            if "coalesce_stream" in opts:
                calls, held = counts.get("frontend_calls"), counts.get("deferred_packets", 0)
                require(type(calls) is int and type(held) is int and calls >= stats["completed"]
                        and held >= 0 and (opts["coalesce_stream"] or not held)
                        and calls + held == sum(len(r["chunks"]) for r in flatten(run)),
                        "inconsistent frontend calls")
            if "batch_subsample" in opts:
                batches, rows = counts.get("subsample_batches"), counts.get("subsample_rows")
                calls = counts.get("frontend_calls")
                require(type(batches) is int and type(rows) is int and type(calls) is int
                        and 0 < batches <= rows <= min(calls, batches * opts["batch_size"])
                        and stats["completed"] <= rows and (opts["batch_subsample"] or batches == rows),
                        "inconsistent subsampling counts")
            require(counts.get("new_encoder_frames") == wanted
                    and counts.get("new_mel_frames") == sum(x["samples"] // spec["hop"] for x in inputs)
                    * (opts.get("continuous_orders") or 1),
                    "wrong incremental frame counts")
            if opts.get("continuous_orders"):
                state = run["cumulative_service"]
                require(state["ready"] and state["streams"] == state["queued"] == state["active"] == 0,
                        "continuous run left unfinished service work")
    return doc


def flatten(run):
    """Restore manifest order for comparisons. Waves retain the physical order."""
    rows = [r for wave_row in run["waves"] for r in wave_row["results"]]
    if "indices" not in run:
        return rows
    indices = run["indices"]
    require(type(indices) is list and all(type(i) is int for i in indices)
            and sorted(indices) == list(range(len(rows))), "invalid scheduling permutation")
    ordered = [None] * len(rows)
    for index, row in zip(indices, rows, strict=True):
        ordered[index] = row
    return ordered


def verify_reference(doc):
    inputs = verify_envelope(doc)
    require(doc["schema"] == "ascendvox.nemotron.nemo-cache.v1" and doc["precomputed_features"] is True,
            "expected native NeMo cache-aware reference")
    spec = doc["specification"]
    require(set(doc["modes"]) == {"public", "drain"}, "missing native tail policy")
    for name, mode in doc["modes"].items():
        require(len(mode["results"]) == len(inputs), "reference results missing")
        for item, row in zip(inputs, mode["results"], strict=True):
            require(row["request_id"] == item["request_id"], "wrong reference order")
            if "error" in row:
                continue
            n = item["samples"]
            chunks = row["chunks"]
            require(row["samples"] == n and row["valid_mel"] == n//spec["hop"] and chunks
                    and row["processed_mel"] == chunks[-1]["mel_stop"]
                    and (name != "drain" or row["valid_mel"] == row["processed_mel"])
                    and row["skipped_valid_mel"] == max(0, row["valid_mel"] - row["processed_mel"])
                    and row["used_masked_mel"] == max(0, row["processed_mel"] - row["valid_mel"]),
                    "bad reference boundaries")
            require(all(row[k] == v for k, v in decisions(row).items())
                    and len(row["ids"]) == len(row["frames"]), "reference tokens do not match chunks")
            previous = 0
            for c in chunks:
                require(c["encoded_frames"] == previous+c["new_encoder_frames"]
                        and c["new_encoder_frames"] > 0 and len(c["new_ids"]) == len(c["new_frames"])
                        and all(type(i) is int and 0 <= i < spec["blank_id"] for i in c["new_ids"])
                        and c["new_frames"] == sorted(c["new_frames"])
                        and all(previous <= f < c["encoded_frames"] for f in c["new_frames"]),
                        "bad native incremental evidence")
                previous = c["encoded_frames"]
        require(mode["quality"] == bench.quality(zip(inputs, mode["results"], strict=True)),
                "wrong native quality summary")
        for k, field in (("skipped_valid_mel", "skipped_valid_mel"), ("masked_mel", "used_masked_mel")):
            require(mode[k] == sum(r.get(field, 0) for r in mode["results"]), "wrong native tail counts")
    return doc


def differences(base, current):
    """Count exact final agreements and common-prefix agreements at matching frame boundaries."""
    result = dict(planned=len(base), paired=0, text=0, ids=0, frames=0, encoded_frames=0,
                  all_equal=0, prefix_pairs=0, prefix_equal=0, compared_ids=0)
    for left, right in zip(base, current, strict=True):
        require(left["request_id"] == right["request_id"], "reordered stream")
        if "error" in left or "error" in right:
            continue
        result["paired"] += 1
        a, b = decisions(left), decisions(right)
        result["compared_ids"] += len(a["ids"])
        result["all_equal"] += int(a == b)
        for k in ("text", "ids", "frames", "encoded_frames"):
            result[k] += int(a[k] == b[k])
        # Multiple PCM packets can carry an unchanged hypothesis. Count each
        # shared positive encoder boundary at most once, excluding finalization.
        def partials(row):
            return {c["encoded_frames"]: c["text"] for c in row["chunks"]
                    if 0 < c["encoded_frames"] < row["chunks"][-1]["encoded_frames"]}

        p, q = partials(left), partials(right)
        for key in p.keys() & q.keys():
            result["prefix_pairs"] += 1
            result["prefix_equal"] += int(p[key] == q[key])
    return result


def compare(base, candidate):
    cand = verify(candidate)
    if base["schema"] == SCHEMA:
        verify(base)
        reference = flatten(base["runs"][0])[:len(base["inputs"])]
        first_quality = bench.quality([(i, decisions(r)) for i, r in zip(base["inputs"], reference, strict=True)])
        modes = {"first_order": dict(results=reference, quality=first_quality)}
    else:
        modes = verify_reference(base)["modes"]
    require(cand["model_sha256"] == base["model_sha256"] and cand["inputs"] == base["inputs"],
            "different weights or PCM order")
    require(all(base["specification"][k] == v for k, v in cand["specification"].items()),
            "different decoder, prompt or context")
    by_mode = {}
    for name, mode in modes.items():
        repeated = mode["results"] * (cand["options"].get("continuous_orders") or 1)
        by_mode[name] = dict(reference_quality=mode["quality"],
                             agreements=[differences(repeated, flatten(r)) for r in cand["runs"]])
    return dict(schema=SCHEMA+".comparison", reference=base["report_sha256"], candidate=cand["report_sha256"],
                candidate_quality=[r["summary"]["quality"] for r in cand["runs"]], modes=by_mode)


def exercise(model, opts, inputs, audio):
    runs = []
    indices = sdk_indices(inputs) if opts.get("sdk_order") == "duration" else None
    scheduled = [inputs[i] for i in indices] if indices is not None else inputs
    buffers = [audio[i] for i in indices] if indices is not None else audio
    with transport(model, opts) as (send, status):
        for _ in range(opts["runs"]):
            before = model.counts.copy()
            waves = []
            cycles = opts.get("continuous_orders", 0)
            if cycles:
                waves.append(send(inputs * cycles, audio * cycles))
            else:
                for start in range(0, len(inputs), opts["streams"]):
                    end = start + opts["streams"]
                    waves.append(send(scheduled[start:end], buffers[start:end]))
            summary = summarize(inputs, waves, opts)
            runs.append(dict(summary=summary, counts=dict(model.counts-before), waves=waves,
                             cumulative_service=status()))
            if indices is not None:
                runs[-1]["indices"] = indices
            print(f'order {len(runs)} completed {summary["completed"]}/{summary["planned"]}',
                  file=sys.stderr, flush=True)
    return runs


def run(args):
    opts = {k: getattr(args, k) for k in ("transport", "paced", "streams", "batch_size", "queue", "wait_ms",
                                          "timeout", "language", "runs", "threads", "deployment", "keep_alive")}
    opts["packet_samples"] = args.packet_ms*(RATE//1000)
    if args.first_packet_ms is not None:
        opts["first_packet_samples"] = args.first_packet_ms*(RATE//1000)
    if args.sdk_order != "fifo":
        opts["sdk_order"] = args.sdk_order
    if args.continuous_orders:
        opts["continuous_orders"] = args.continuous_orders
    if args.start_spread_ms:
        opts["start_spread_ms"] = args.start_spread_ms
    validate_options(opts)
    require(1 <= args.threads <= 128 and 1 <= args.runs <= 100, "invalid thread or run count")
    require(args.model.is_file(), "supply a trusted .nemo archive")
    source = bench.file_sha(Path(__file__))
    helper = bench.file_sha(Path(bench.__file__))
    sha = bench.file_sha(args.model)
    inputs, paths = bench.freeze(args.manifest)
    if args.continuous_orders:
        require(len(inputs)*args.continuous_orders > args.streams, "need at least one replacement stream")
    audio = list(pcm(inputs, paths))
    start = perf_counter_ns()
    import ascendvox
    import torch
    torch.set_num_threads(args.threads)
    backend, idx, environment = bench.accelerator(dict(device=args.device, precision=args.precision), torch)
    environment.update(python=sys.version.split()[0], torch=torch.__version__, threads=torch.get_num_threads(),
                       interop_threads=torch.get_num_interop_threads())
    if backend:
        environment["name"] = backend.get_device_name(idx)
        backend.reset_peak_memory_stats(idx)
    engine = {k: getattr(args, k) for k in ("expected_id", "device", "precision", "profile", "block_size",
                                            "context", "pack_gates", "fuse_gates", "fuse_input", "replay_interval",
                                            "kernel_dir", "expected_kernel_id", "max_graphs",
                                            "fuse_norm", "fusion_attention", "coalesce_stream",
                                            "batch_subsample", "tail_block_size")}
    with ascendvox.open_model("nemotron", args.model, task="transcribe", mode="stream",
                              max_batch=args.batch_size, **engine) as model, ExitStack() as stack:
        spec = configuration(model, args.language)
        opts.update(blank=spec["blank_id"], profile=model.profile, block_size=model.block_size,
                    tail_block_size=model.tail_block_size,
                    pack_gates=args.pack_gates, fuse_gates=args.fuse_gates, fuse_input=args.fuse_input,
                    fuse_norm=args.fuse_norm, fusion_attention=args.fusion_attention,
                    coalesce_stream=args.coalesce_stream, batch_subsample=args.batch_subsample,
                    replay_interval=model.replay_interval,
                    max_graphs=model.graphs.capacity)
        if backend:
            backend.synchronize(idx)
        startup = {}
        if args.warm_streams:
            opts["warm_streams"] = True
            startup["warmup"] = model.warm_streams(batch_size=args.batch_size)
            verify_warmup(opts, spec, startup["warmup"])
        if args.freeze_startup:
            from serving.worker_gc import freeze_startup
            opts["freeze_startup"] = True
            startup["startup_gc"] = stack.enter_context(freeze_startup())
        load_ns = perf_counter_ns()-start-startup.get("warmup", {}).get("wall_ns", 0)
        runs = exercise(model, opts, inputs, audio)
        if backend:
            backend.synchronize(idx)
            environment.update(peak_allocated=backend.max_memory_allocated(idx),
                               peak_reserved=backend.max_memory_reserved(idx))
        environment["maxrss_kib_linux"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        doc = dict(schema=SCHEMA, model_sha256=sha, model=asdict(model.ref), kernel_id=model.kernel_id,
                   environment=environment, load_ns=load_ns, options=opts, specification=spec,
                   tool_sha256=source, bench_sha256=helper, inputs=inputs, order_sha256=bench.digest(inputs),
                   runs=runs, **startup)
    require(bench.freeze(args.manifest) == (inputs, paths) and bench.file_sha(args.model) == sha
            and bench.file_sha(Path(__file__)) == source and bench.file_sha(Path(bench.__file__)) == helper,
            "changed inputs or benchmark implementation")
    doc["report_sha256"] = bench.digest(doc)
    return verify(doc)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = cli.add_subparsers(dest="action", required=True)
    a = sub.add_parser("run", allow_abbrev=False)
    a.add_argument("--model", type=Path, required=True)
    a.add_argument("--expected-id")
    a.add_argument("--manifest", type=Path, required=True)
    a.add_argument("--deployment", choices=("container", "host", "unknown"), required=True)
    a.add_argument("--device", default="cpu")
    a.add_argument("--precision", choices=("float32", "float16", "bfloat16"), default="float32")
    a.add_argument("--profile", choices=("packed", "eager", "graph"), default="packed")
    a.add_argument("--threads", type=int, default=4)
    a.add_argument("--freeze-startup", action="store_true",
                   help="freeze the dedicated process's startup heap and include its cost in load time")
    a.add_argument("--block-size", type=int, default=8)
    a.add_argument("--tail-block-size", type=int, default=0)
    a.add_argument("--max-graphs", type=int, default=8)
    a.add_argument("--warm-streams", action="store_true", help="report graph warmup before first live stream")
    a.add_argument("--kernel-dir", type=Path)
    a.add_argument("--expected-kernel-id")
    a.add_argument("--pack-gates", action="store_true")
    a.add_argument("--fuse-gates", action="store_true")
    a.add_argument("--fuse-input", action="store_true")
    a.add_argument("--fuse-norm", action="store_true")
    a.add_argument("--fusion-attention", action="store_true")
    a.add_argument("--coalesce-stream", action="store_true")
    a.add_argument("--batch-subsample", action="store_true")
    a.add_argument("--replay-interval", type=int, default=0)
    a.add_argument("--context", nargs=2, type=int)
    a.add_argument("--language", help="explicit prompt on a supported multilingual model")
    a.add_argument("--transport", choices=("sdk", "http"), default="sdk")
    a.add_argument("--sdk-order", choices=("fifo", "duration"), default="fifo",
                   help="offline SDK only, batch similar durations while retaining manifest identities")
    a.add_argument("--keep-alive", action="store_true", help="one HTTP connection per stream")
    a.add_argument("--packet-ms", type=int, default=80)
    a.add_argument("--first-packet-ms", type=int, help="send this much real PCM before the regular cadence")
    a.add_argument("--streams", type=int, default=4)
    a.add_argument("--batch-size", type=int, default=4)
    a.add_argument("--queue", type=int, default=64)
    a.add_argument("--wait-ms", type=float, default=3.)
    a.add_argument("--timeout", type=float, default=30.)
    a.add_argument("--runs", type=int, default=2)
    a.add_argument("--paced", action="store_true", help="use real audio deadlines with HTTP clients")
    a.add_argument("--continuous-orders", type=int, default=0,
                   help="paced HTTP only, refill each free slot immediately over N copies of the order")
    a.add_argument("--start-spread-ms", type=int, default=0,
                   help="spread the first wave evenly over [0, N) ms, default simultaneous arrivals")
    b = sub.add_parser("compare", allow_abbrev=False)
    b.add_argument("--baseline", required=True, type=Path)
    b.add_argument("--candidate", required=True, type=Path)
    for parser in (a, b):
        parser.add_argument("--output", required=True, type=Path, help="new private JSON file")
    args = cli.parse_args(argv)
    require(not args.output.exists() and not args.output.is_symlink(), "output already exists")
    if args.action == "run":
        require(args.device == "cpu" or (args.device.startswith(("npu:", "cuda:"))
                                        and args.device.split(":")[1].isdecimal()), "invalid device")
        result = run(args)
        rows = [r["summary"] for r in result["runs"]]
        failed = any(r["quality"]["failed"] for r in rows)
    else:
        result = compare(bench.load(args.baseline), bench.load(args.candidate))
        rows, failed = result["modes"], False
    with os.fdopen(os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as out:
        out.write(bench.encoded(result)+b"\n")
    print(json.dumps(rows, allow_nan=False))
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
