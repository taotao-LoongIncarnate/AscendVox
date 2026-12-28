"""Measure end-to-end full WAV transcriptions on an in-process loopback service.

The client never retries a rejected request. Paced arrivals have an absolute
schedule so that saturation cannot lower the apparent latency of late clients.
This exercises recording finalization. It does not measure streaming partials.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import sys
from threading import Lock, Thread
from time import perf_counter_ns, sleep

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serving.speech_http import RECORDINGS, Server
from serving.speech_queue import Limits
from tools import parakeet_bench as bench
from tools.nemotron_stream import call, quantiles, verify_envelope
from tools.parakeet_bench import RATE, require

SCHEMA = "ascendvox.parakeet.loopback.v1"
NS = 10**9


def multipart(item, path, model_id):
    raw = Path(path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == item["wav_sha256"], "recording changed")
    boundary = "av-" + item["wav_sha256"][:36]
    require(boundary.encode() not in raw, "ambiguous form boundary")
    headers = {"Content-Type": "multipart/form-data; boundary=" + boundary}
    fields = "".join(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'
                     for k, v in (("model", model_id), ("response_format", "verbose_json")))
    body = (fields + f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
            'filename="audio.wav"\r\nContent-Type: audio/wav\r\n\r\n').encode()
    return body+raw+f"\r\n--{boundary}--\r\n".encode(), headers


def launch(address, inputs, requests, *, clients, orders, rps, trace_gc=False, bounded_clients=False):
    import gc
    events = []
    scan = None

    def record(phase, details):
        nonlocal scan
        now = perf_counter_ns() - begin
        if phase == "start":
            scan = now
        elif scan is not None:
            if now - scan >= 5_000_000:
                events.append(dict(start_ns=scan, end_ns=now, generation=details["generation"],
                                   collected=details["collected"]))
            scan = None

    def client(index):
        b = index % len(inputs)
        due = index * NS // rps if rps else None
        if due is not None:
            wait = begin + due - perf_counter_ns()
            if wait > 0:
                sleep(wait / NS)
        body, headers = requests[b]
        sent = perf_counter_ns()-begin
        try:
            result = call(address, RECORDINGS, body, headers, 200)
        except Exception as exc:
            code = str(exc) if re.fullmatch(r"http_\d\d\d", str(exc)) else type(exc).__name__
            result = dict(error=code)
        return dict(index=index, request_id=inputs[b]["request_id"], due_ns=due, sent_ns=sent,
                    received_ns=perf_counter_ns()-begin, result=result)

    total = orders*len(inputs)
    slots = [None]*total if bounded_clients else None
    tickets, lock = iter(range(total)), Lock()

    def send_until_done():
        while True:
            with lock:
                index = next(tickets, None)
            if index is None:
                return
            slots[index] = client(index)

    with ThreadPoolExecutor(clients) as pool:
        begin = perf_counter_ns()
        if trace_gc:
            gc.callbacks.append(record)
        try:
            if bounded_clients:
                # Do not allocate a Future for every later arrival at t=0.
                # Ticket deadlines remain absolute even if every client stalls.
                workers = [pool.submit(send_until_done) for _ in range(min(total, clients))]
                for worker in workers:
                    worker.result()
                records = slots
            else:
                records = list(pool.map(client, range(total)))
        finally:
            if trace_gc:
                gc.callbacks.remove(record)
        wall = perf_counter_ns()-begin
    result = dict(records=records, wall_ns=wall)
    if trace_gc:
        result["gc_scans"] = events
    return result


def stats(pairs):
    rtt, lag, latency, ok = [], [], [], []
    failures = Counter()
    samples = 0
    for item, obs in pairs:
        rtt.append(obs["received_ns"] - obs["sent_ns"])
        if obs["due_ns"] is not None:
            lag.append(obs["sent_ns"] - obs["due_ns"])
        latency.append(rtt[-1] + (lag[-1] if lag else 0))
        if "error" in obs["result"]:
            failures[obs["result"]["error"]] += 1
        else:
            ok.append(latency[-1])
            samples += item["samples"]
    return dict(requests=len(latency), completed=len(ok), failed=sum(failures.values()), errors=dict(failures),
                completed_samples=samples, rtt=quantiles(rtt), client_lag=quantiles(lag),
                all_latency=quantiles(latency), success_latency=quantiles(ok))


def summarize(inputs, exposure, settings, owner, blank):
    wall, rows = exposure["wall_ns"], exposure["records"]
    require(type(wall) is int and wall > 0 and len(rows) == len(inputs)*settings["orders"], "wrong exposure")
    trace = settings.get("trace_gc", False)
    require(type(trace) is bool and trace == ("gc_scans" in exposure)
            and type(exposure.get("gc_scans", [])) is list, "inconsistent GC trace")
    prior = 0
    for event in exposure.get("gc_scans", ()):
        require(type(event) is dict and set(event) == {"generation", "start_ns", "end_ns", "collected"}
                and all(type(v) is int and v >= 0 for v in event.values()) and event["generation"] <= 2
                and prior <= event["start_ns"] <= event["end_ns"] - 5_000_000
                and event["end_ns"] <= wall, "invalid GC scan")
        prior = event["end_ns"]
    pairs, windows, quality, signatures = [], {}, [], []
    for index, obs in enumerate(rows):
        i = index % len(inputs)
        item = inputs[i]
        rps = settings["rps"]
        due = index * NS // rps if rps else None
        sent, received = obs["sent_ns"], obs["received_ns"]
        require(obs["index"] == index and obs["request_id"] == item["request_id"], "wrong request binding")
        require(obs["due_ns"] == due and type(sent) is int and type(received) is int
                and (due or 0) <= sent <= received <= wall, "invalid response clock")
        result = obs["result"]
        if "error" not in result:
            require(result["model"] == owner["model_id"] and result["profile"] == settings["profile"]
                    and result["duration"] == item["samples"]/RATE and result["stop"] == "end_of_audio"
                    and isinstance(result["text"], str), "unexpected recording response")
            tokens, frames = bench.integer_list(result["ids"]), bench.integer_list(result["frames"])
            require(len(tokens) == len(frames) and frames == sorted(frames) and all(0 <= t < blank for t in tokens)
                    and result["frame_seconds"] == settings["frame_seconds"], "invalid returned decisions")
        else:
            require(set(result) == {"error"} and isinstance(result["error"], str) and result["error"],
                    "invalid failure record")
        pairs.append((item, obs))
        windows.setdefault((sent if due is None else due)//(settings["window"]*NS), []).append((item, obs))
        if i == 0:
            signatures.append([])
        signatures[-1].append(bench.digest(result))
        if i == len(inputs)-1:
            quality.append(bench.quality((v, r["result"]) for v, r in pairs[-len(inputs):]))
    totals = stats(pairs)
    totals.update(wall_ns=wall, completed_rtfx=bench.throughput(totals["completed_samples"], wall),
                  completed_per_second=totals["completed"]*NS/wall,
                  unstable_clips=sum(len(set(col)) > 1 for col in zip(*signatures, strict=True)),
                  orders=quality, windows=[dict(start_s=k*settings["window"], **stats(windows[k]))
                                          for k in sorted(windows)])
    return totals


def check_layout(settings, layout):
    require(settings["profile"] == "graph" and type(layout) is dict
            and set(layout) == {"hop", "pad_to", "factor", "quantum"}
            and all(type(n) is int and n >= (k != "pad_to") for k, n in layout.items())
            and layout["quantum"] == settings["frame_bucket"]
            and layout["hop"] * layout["factor"] / RATE == settings["frame_seconds"],
            "incompatible recording layout")


def verify_grouping(settings, inputs, counts, orders, service=None, previous=None):
    from models.fastconformer.orders import recording_extent

    layout = settings.get("recording_layout")
    check_layout(settings, layout)
    padded = sum(recording_extent(i["samples"], **layout) for i in inputs)
    extra = 0
    if settings.get("fixed_width"):
        def delta(k):
            n = service.get(k, 0) - (previous or {}).get(k, 0)
            require(type(n) is int and n >= 0, "invalid padding counter")
            return n
        rows, extra = delta("padding_rows"), delta("padding_frames")
        batches = delta("recording_batches")
        require(batches == counts.get("encoder_batches") and batches <= len(inputs)*orders
                and settings["batch_size"] * batches == len(inputs)*orders + rows
                and extra % layout["quantum"] == 0 and rows*layout["quantum"] <= extra
                <= rows*max(recording_extent(i["samples"], **layout) for i in inputs),
                "invalid fixed-width accounting")
    expected = (padded * orders + extra) * layout["factor"]
    require(counts.get("physical_mel_frames") == expected, "unexpected cross-bucket padding")


def verify_warmup(settings, receipt):
    from itertools import islice
    from models.fastconformer.orders import recording_shapes

    require(type(receipt) is dict and settings["profile"] == "graph"
            and type(receipt["wall_ns"]) is int and receipt["wall_ns"] > 0
            and type(receipt["transducer"]) is bool, "invalid recording warmup")
    layout = receipt["layout"]
    check_layout(settings, layout)
    if settings.get("group_shapes"):
        require(settings.get("recording_layout") == layout, "different warmup and service layouts")
    shapes = recording_shapes(settings["recording_seconds"]*RATE, **layout)
    expected = list(map(list, islice(shapes, 129)))
    fixed = settings.get("fixed_width", False)
    require(receipt.get("fixed_width", False) is fixed, "different warmup and service widths")
    batches = len(expected) * (1 if fixed else settings["batch_size"])
    captures = receipt["counts"]
    require(expected and expected == receipt["shapes"] and 0 < receipt["slots"] <= settings["max_graphs"] <= 128
            and receipt["slots"] == batches * (1 + receipt["transducer"])
            and captures.get("encoder_batches") == captures.get("encoder_captures") == batches
            and captures.get("decoder_captures", 0) == batches * receipt["transducer"]
            and not captures.get("graph_evictions"), "incomplete recording warmup")


def verify(doc):
    inputs = verify_envelope(doc)
    require(doc["schema"] == SCHEMA, "unexpected loopback schema")
    require(type(doc["settings"].get("bounded_clients", False)) is bool, "invalid client mode")
    bench.check_startup_gc(doc["settings"], doc)
    warm = doc["settings"].get("warm_recordings", False)
    grouped = doc["settings"].get("group_shapes", False)
    fixed = doc["settings"].get("fixed_width", False)
    require(type(fixed) is bool and (grouped or not fixed), "unexpected fixed width")
    require(type(grouped) is bool and grouped == ("recording_layout" in doc["settings"]),
            "inconsistent grouping mode")
    require(type(warm) is bool and warm == ("warmup" in doc), "inconsistent recording warmup")
    if warm:
        verify_warmup(doc["settings"], doc["warmup"])
    previous = {}
    for k, n in (("cold", 1), ("measured", doc["settings"]["orders"])):
        exposure = doc[k]
        opts = {**doc["settings"], "orders": n}
        if k == "cold":
            opts["rps"] = 0
        require(exposure["summary"] == summarize(inputs, exposure, opts, doc["owner"], doc["blank"]),
                "unexpected exposure summary")
        if exposure["summary"]["completed"]:
            bench.check_encoder_fusions(opts, exposure["counts"])
        if grouped and not exposure["summary"]["failed"]:
            verify_grouping(opts, inputs, exposure["counts"], n, exposure["cumulative_service"]["counts"], previous)
        if grouped:
            previous = exposure["cumulative_service"]["counts"]
    return doc


def exercise(model, inputs, paths, settings):
    limits = Limits(batch_size=settings["batch_size"], queue_size=settings["queue_size"],
                    wait_ms=settings["wait_ms"], timeout=settings["timeout"],
                    recording_seconds=settings["recording_seconds"], group_shapes=settings.get("group_shapes", False),
                    fixed_width=settings.get("fixed_width", False))
    requests = [multipart(x, p, model.model_id) for x, p in zip(inputs, paths, strict=True)]
    owner = asdict(model.ref)
    observations = {}
    if settings.get("warm_recordings"):
        observations["warmup"] = model.warm_recordings(batch_size=limits.batch_size,
                                                       fixed_width=limits.fixed_width,
                                                       recording_seconds=limits.recording_seconds)
    with ExitStack() as stack:
        if settings.get("freeze_startup"):
            from serving.worker_gc import freeze_startup
            observations["startup_gc"] = stack.enter_context(freeze_startup())
        server = stack.enter_context(Server(model, port=0, limits=limits, connections=settings["connections"]))
        thread = Thread(target=server.serve_forever, args=(.04,))
        thread.start()
        try:
            for name in ("cold", "measured"):
                opts = dict(settings)
                if name == "cold":
                    opts.update(orders=1, rps=0)
                before = model.counts.copy()
                run = launch(server.server_address, inputs, requests, clients=opts["clients"],
                             orders=opts["orders"], rps=opts["rps"], trace_gc=opts.get("trace_gc", False),
                             bounded_clients=opts.get("bounded_clients", False))
                run.update(cumulative_service=server.owner.metrics(), counts=dict(model.counts-before))
                run["summary"] = summarize(inputs, run, opts, owner, model.vocab_size)
                observations[name] = run
        finally:
            server.shutdown()
            thread.join()
    return observations


def run(args):
    require(1 <= args.clients <= 256 and 1 <= args.orders <= 100 and 0 <= args.rps <= 10000
            and 1 <= args.window <= 3600 and 1 <= args.threads <= 128, "invalid exposure")
    require(re.fullmatch(r"cpu|npu:\d+", args.device), "expected cpu or indexed NPU")
    source = bench.file_sha(Path(__file__))
    inputs, paths = bench.freeze(args.manifest)
    for path in args.exclude:
        bench.disjoint(inputs, bench.freeze(path)[0])
    archive = bench.file_sha(args.model)
    start = perf_counter_ns()
    import torch
    import ascendvox
    torch.set_num_threads(args.threads)
    backend, idx, env = bench.accelerator(dict(device=args.device, precision=args.precision), torch)
    if backend:
        env.update(name=backend.get_device_name(idx))
        backend.reset_peak_memory_stats(idx)
    env.update(threads=torch.get_num_threads(), torch=torch.__version__, python=sys.version.split()[0])
    init = {k: getattr(args, k) for k in ("device", "precision", "profile", "frontend", "expected_id",
                                          "frame_bucket", "max_graphs", "block_size", "pack_gates", "fuse_gates",
                                          "replay_interval", "kernel_dir", "expected_kernel_id", "fuse_input",
                                          "fuse_norm", "fusion_attention")}
    settings = {k: getattr(args, k) for k in ("orders", "clients", "rps", "window", "queue_size", "batch_size",
                                              "recording_seconds", "connections", "timeout", "wait_ms",
                                              "deployment", "warm_recordings", "freeze_startup", "trace_gc",
                                              "bounded_clients", "group_shapes", "fixed_width")}
    with ascendvox.open_model("parakeet", args.model, task="transcribe", mode="batch",
                              max_batch=args.batch_size, **init) as model:
        require(model.sample_rate == RATE, "expected 16 kHz input")
        if backend:
            backend.synchronize(idx)
        load_ns = perf_counter_ns()-start
        settings.update({k: v for k, v in init.items() if k not in ("kernel_dir", "expected_kernel_id", "expected_id")})
        settings.update(frame_seconds=model.frame_seconds, kernel_id=model.kernel_id)
        if args.group_shapes:
            settings.update(recording_layout=model.recording_layout())
        runs = exercise(model, inputs, paths, settings)
        if backend:
            backend.synchronize(idx)
            env.update(peak_allocated=backend.max_memory_allocated(idx), peak_reserved=backend.max_memory_reserved(idx))
        env["maxrss_kib_linux"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report = dict(schema=SCHEMA, tool_sha256=source, model_sha256=archive, owner=asdict(model.ref),
                      environment=env, settings=settings, load_ns=load_ns, inputs=inputs, blank=model.vocab_size,
                      order_sha256=bench.digest(inputs), **runs)
    require(bench.file_sha(Path(__file__)) == source and bench.file_sha(args.model) == archive and
            bench.freeze(args.manifest) == (inputs, paths), "inputs changed while recording")
    report["report_sha256"] = bench.digest(report)
    return verify(report)


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    a.add_argument("--model", type=Path, required=True)
    a.add_argument("--expected-id")
    a.add_argument("--manifest", type=Path, required=True)
    a.add_argument("--exclude", type=Path, action="append", default=[])
    a.add_argument("--output", type=Path, required=True)
    a.add_argument("--deployment", choices=("host", "container", "unknown"), required=True)
    a.add_argument("--device", default="cpu")
    a.add_argument("--precision", choices=("float32", "float16", "bfloat16"), default="float32")
    a.add_argument("--profile", choices=("packed", "graph", "eager"), default="packed")
    a.add_argument("--frontend", choices=("stft", "dft"), default="stft")
    a.add_argument("--threads", type=int, default=4)
    a.add_argument("--block-size", type=int, default=8)
    a.add_argument("--frame-bucket", type=int, default=32)
    a.add_argument("--max-graphs", type=int, default=8)
    a.add_argument("--kernel-dir", type=Path)
    a.add_argument("--expected-kernel-id")
    a.add_argument("--pack-gates", action="store_true")
    a.add_argument("--fuse-gates", action="store_true")
    a.add_argument("--fuse-input", action="store_true")
    a.add_argument("--fuse-norm", action="store_true")
    a.add_argument("--fusion-attention", action="store_true")
    a.add_argument("--replay-interval", type=int, default=0)
    a.add_argument("--batch-size", type=int, default=4)
    a.add_argument("--recording-seconds", type=int, default=30)
    a.add_argument("--group-shapes", action="store_true", help="only group matching recording lengths")
    a.add_argument("--fixed-width", action="store_true", help="pad grouped recordings to full width")
    a.add_argument("--warm-recordings", action="store_true",
                   help="record graph startup separately before the first traffic order")
    a.add_argument("--freeze-startup", action="store_true",
                   help="freeze already loaded objects after warmup and report setup separately")
    a.add_argument("--trace-gc", action="store_true",
                   help="time cyclic GC pauses of at least 5 ms in each exposure")
    a.add_argument("--wait-ms", type=float, default=3)
    a.add_argument("--timeout", type=float, default=30)
    a.add_argument("--queue-size", type=int, default=64)
    a.add_argument("--connections", type=int, default=96)
    a.add_argument("--orders", type=int, default=2, help="measured orders after one reported cold order")
    a.add_argument("--window", type=int, default=5, help="seconds per offered request window")
    a.add_argument("--clients", type=int, default=8)
    a.add_argument("--bounded-clients", action="store_true",
                   help="reuse the specified number of clients without enqueueing all future calls at startup")
    a.add_argument("--rps", type=int, default=0, help="absolute arrivals/s or zero for closed loop")
    args = a.parse_args(argv)
    require(not args.output.exists() and not args.output.is_symlink(), "select a new private report")
    doc = run(args)
    with os.fdopen(os.open(args.output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as out:
        out.write(bench.encoded(doc)+b"\n")
    print(json.dumps({k: {key: val for key, val in doc[k]["summary"].items() if key not in ("windows", "orders")}
                      for k in ("cold", "measured")}, allow_nan=False))
    return int(any(doc[k]["summary"]["failed"] for k in ("cold", "measured")))


if __name__ == "__main__":
    sys.exit(main())
