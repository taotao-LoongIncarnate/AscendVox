"""Reproduce progressive file transcription. Reports contain private transcripts."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import resource
import sys
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import parakeet_bench as bench
from tools.parakeet_bench import RATE, require


def record(result, owner, blank):
    windows = []
    for s in result.segments:
        data = None if s.hypothesis is None else bench.decoded(s.hypothesis, owner, blank)
        windows.append(dict(start=s.start_sample, end=s.end_sample, boundary=s.boundary,
                            shared=s.overlap_samples, join=s.join, first=s.first_token, stop=s.stop_token,
                            review=s.needs_review, hypothesis=data))
    return dict(text=result.text, tokens=list(result.y_sequence), samples=list(result.token_samples),
                windows=windows, complete=result.complete, review=result.needs_review,
                processed_samples=result.processed_samples)


def check(item, result, owner, blank, stride, cap, overlap):
    """Verify an unbroken source clock and reconstruct the kept trace from native spans."""
    end = processed = 0
    ids, samples = [], []
    segments = result["windows"]
    for i, seg in enumerate(segments):
        start, shared = seg["start"], seg["shared"]
        require(type(shared) is int and type(start) is int and type(seg["end"]) is int
                and start >= 0 and start == end-shared and seg["end"] > end
                and 0 < seg["end"]-start <= cap and type(seg["review"]) is bool, "bad window coverage")
        if not i:
            require(seg["boundary"] == seg["join"] == "start" and shared == 0, "bad initial window")
        elif seg["boundary"] == "pause":
            require(seg["join"] == "pause" and shared == 0, "unexpected trimming at pause")
        else:
            require(seg["boundary"] == "window" and shared == overlap
                    and (seg["join"] in ("aligned", "midpoint") if shared else seg["join"] == "window")
                    and (seg["join"] == "aligned" or seg["review"]), "unchecked hard cut")
        end = seg["end"]
        h, first, stop = seg["hypothesis"], seg["first"], seg["stop"]
        require(type(first) is int and type(stop) is int, "invalid token indices")
        if h is None:
            require(first == stop == 0, "unexpected silence tokens")
            continue
        processed += end-start
        require(h["stop"] == "end_of_audio" and all(h["execution"][key] == owner[key]
                for key in ("family", "model_id", "precision", "device")), "unexpected active model")
        seq, frames = bench.integer_list(h["tokens"]), bench.integer_list(h["frames"] or [])
        next_shared = i+1 < len(segments) and segments[i+1]["shared"]
        require(len(seq) == len(frames) == len(bench.integer_list(h["durations"] or []))
                and (not seq or max(seq) < blank and max(frames)*stride <= end-start)
                and frames == sorted(frames) and 0 <= first <= stop <= len(seq)
                and (shared or first == 0) and (next_shared or stop == len(seq))
                and (h["text"].strip() or seg["review"]), "invalid retained tokens")
        ids.extend(seq[first:stop])
        samples.extend(start+t*stride for t in frames[first:stop])
    require(end == item["samples"] and processed == result["processed_samples"]
            and ids == result["tokens"] and samples == result["samples"] == sorted(samples)
            and result["complete"] is True and result["review"] == any(s["review"] for s in segments),
            "invalid merged trace or incomplete source coverage")


def summary(doc):
    info, route, runs = doc["settings"], doc["route"], doc["runs"]
    inputs = doc["inputs"]
    size, shared = (round(info[k]*RATE) for k in ("window_seconds", "overlap_seconds"))
    total = sum(x["samples"] for x in inputs)
    require(info["runs"] == len(runs) >= 2 and doc["order_sha256"] == bench.digest(inputs)
            and size >= RATE and 0 <= shared <= (size+2)//4 and type(doc["stride"]) is int and doc["stride"] > 0,
            "changed order or invalid window size")
    for run in runs:
        require(type(run["wall_ns"]) is int and run["wall_ns"] > 0, "invalid wall time")
        for item, row in zip(inputs, run["results"], strict=True):
            check(item, row, route["ref"], route["blank_id"], doc["stride"], size, shared)
    first = runs[0]["results"]
    def decision(row):
        return row["text"], row["tokens"], row["samples"]
    drift = sum(any(decision(x) != decision(group[0]) for x in group[1:])
                for group in zip(*(r["results"] for r in runs), strict=True))
    edges = [s for row in first for s in row["windows"]]
    hot = sum(r["wall_ns"] for r in runs[1:])
    return dict(quality=bench.quality(zip(inputs, first, strict=True)), seconds=total/RATE,
                processed_seconds=sum(r["processed_samples"] for r in first)/RATE, unstable=drift,
                windows=len(edges), empty_windows=sum(s["hypothesis"] is not None and
                                                       not s["hypothesis"]["text"].strip() for s in edges),
                review_windows=sum(s["review"] for s in edges),
                joins={k: sum(s["join"] == k for s in edges) for k in ("start", "pause", "aligned",
                                                                         "midpoint", "window")},
                first_rtfx=bench.throughput(total, runs[0]["wall_ns"]),
                hot_rtfx=bench.throughput(total*(len(runs)-1), hot),
                all_rtfx=bench.throughput(total*len(runs), hot+runs[0]["wall_ns"]))


def verify(doc):
    data = dict(doc)
    pin = data.pop("report_sha256")
    require(bench.digest(data) == pin and data["schema"] == "ascendvox.parakeet.windows.v1"
            and summary(data) == data["summary"], "invalid window report")
    return doc


def run(args):
    import torch
    torch.set_num_threads(args.threads)
    inputs, files = bench.freeze(args.manifest)
    model_id = bench.file_sha(args.model)
    tool = bench.file_sha(Path(__file__))
    spec = dict(model=str(args.model), device=args.device, precision=args.precision, profile=args.profile,
                family="parakeet", engine="ascendvox", head=args.head, threads=args.threads, runs=args.runs,
                batch_size=args.batch_size, whole_order=args.order, frontend=args.frontend,
                window_seconds=args.window_seconds, overlap_seconds=args.overlap_seconds,
                kernel_requested=args.kernel_dir is not None, kernel_dir=args.kernel_dir,
                expected_kernel_id=args.expected_kernel_id, pack_gates=args.pack_gates, fuse_gates=args.fuse_gates,
                replay_interval=args.replay_interval, options=dict(frame_bucket=args.frame_bucket,
                max_graphs=args.max_graphs, fuse_norm=args.fuse_norm, fusion_attention=args.fusion_attention))
    backend, idx, env = bench.accelerator(spec, torch)
    sync = (lambda: backend.synchronize(idx)) if backend else lambda: None
    env.update(torch=str(torch.__version__), python=sys.version.split()[0], deployment=args.deployment)
    if backend:
        env["name"] = backend.get_device_name(idx)
        backend.reset_peak_memory_stats(idx)
    runs = []
    with ExitStack() as stack:
        start = perf_counter_ns()
        model, opts, route, owner = bench.adapter(spec, stack, torch)
        sync()
        load = perf_counter_ns()-start
        stride = model.network.arch.frontend.hop * model.network.arch.encoder.factor
        for _ in range(args.runs):
            before = model.counts.copy()
            sync()
            start = perf_counter_ns()
            outputs = [model.transcribe_long(path, max_seconds=args.window_seconds,
                                             overlap_seconds=args.overlap_seconds,
                                             batch_size=args.batch_size, **opts) for path in files]
            sync()
            wall = perf_counter_ns()-start
            results = [record(r, owner, route["blank_id"]) for r in outputs]
            for row in results:
                require(model.network.codec.decode(row["tokens"]) == row["text"], "invalid token rendering")
            runs.append(dict(results=results, counts=dict(model.counts-before), wall_ns=wall))
        if backend:
            env.update(peak_reserved_bytes=backend.max_memory_reserved(idx),
                       peak_allocated_bytes=backend.max_memory_allocated(idx))
        env["maxrss_kib_linux"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    require(bench.freeze(args.manifest) == (inputs, files) and bench.file_sha(args.model) == model_id
            and bench.file_sha(Path(__file__)) == tool, "source changed during replay")
    settings = {k: v for k, v in spec.items() if k not in ("model", "kernel_dir")}
    doc = dict(schema="ascendvox.parakeet.windows.v1", tool_sha256=tool, model_sha256=model_id,
               inputs=inputs, order_sha256=bench.digest(inputs), settings=settings, environment=env,
               stride=stride, route=route, runs=runs, load_ns=load)
    doc["summary"] = summary(doc)
    doc["report_sha256"] = bench.digest(doc)
    return verify(doc)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("model", "manifest", "output"):
        cli.add_argument("--"+name, type=Path, required=True)
    cli.add_argument("--deployment", choices=("container", "host"), required=True)
    cli.add_argument("--head", choices=("tdt", "rnnt", "ctc", "aux_ctc"))
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--precision", choices=("float32", "float16"), default="float32")
    cli.add_argument("--profile", choices=("packed", "graph", "eager"), default="packed")
    cli.add_argument("--frontend", choices=("stft", "dft"), default="stft")
    cli.add_argument("--order", choices=("fifo", "duration", "throughput", "compact", "balanced"), default="fifo")
    cli.add_argument("--kernel-dir", type=Path)
    cli.add_argument("--expected-kernel-id")
    for flag in ("pack-gates", "fuse-gates", "fuse-norm", "fusion-attention"):
        cli.add_argument("--"+flag, action="store_true")
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--batch-size", type=int, default=4)
    cli.add_argument("--runs", type=int, default=2)
    cli.add_argument("--frame-bucket", type=int, default=32)
    cli.add_argument("--max-graphs", type=int, default=8)
    cli.add_argument("--replay-interval", type=int, default=0)
    cli.add_argument("--window-seconds", type=float, default=30.)
    cli.add_argument("--overlap-seconds", type=float, default=2.)
    args = cli.parse_args(argv)
    os.umask(0o077)
    if args.output.exists() or args.output.is_symlink() or args.output.resolve().is_relative_to(ROOT):
        cli.error("use a new private path outside the checkout")
    if not args.kernel_dir and args.expected_kernel_id is not None:
        cli.error("missing trusted kernel directory")
    if not 2 <= args.runs <= 100 or args.threads < 1:
        cli.error("use 2..100 orders and positive threads")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    doc = run(args)
    bench.write(args.output, doc)
    print(doc["summary"], doc["report_sha256"])
    return int(bool(doc["summary"]["quality"]["empty"]))


if __name__ == "__main__":
    raise SystemExit(main())
