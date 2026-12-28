"""Standalone FP16 and dynamic W8A8 transducer joint projection probe.

The NPU path times one graph containing K independent activation/projection calls.
It compares *both* direct and replayed outputs for all K positions and for two
different input sets. CPU mode tests arithmetic and layout only, never timing.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import gc
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import sys


def emit(kind, **values):
    print(json.dumps({"kind": kind, **values}, allow_nan=False, sort_keys=True), flush=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse_ints(raw):
    values = list(dict.fromkeys(int(k) for k in raw.split(",")))
    if not values or min(values) < 1 or max(values) > 1024:
        raise argparse.ArgumentTypeError("expected comma-separated integers between 1 and 1024")
    return values


def quant(torch, x):
    """Symmetric INT8 rows. The scale always stays FP32."""
    x = x.float()
    peak = x.abs().amax(1)
    scale = torch.where(peak > 0, peak / 127.0, 1.0)
    q = (x / scale[:, None]).round_().clamp_(-127, 127).to(torch.int8)
    return q, scale


def cpu_dynamic(torch, x, w, scale, bias):
    q, token = quant(torch, x)
    if q.size(1) * 127 * 127 < 1 << 24:
        # For these widths every possible integer dot product and intermediate
        # sum is representable exactly even in FP32. Use INT8 where available.
        try:
            total = torch._int_mm(q, w.t())
        except (AttributeError, NotImplementedError, RuntimeError):
            total = q.float() @ w.float().t()
    else:
        total = q.int() @ w.int().t()
    return (total.float() * scale * token[:, None]).half() + bias


def load(torch, args):
    from models.fastconformer.network import Architecture
    from models.fastconformer.source import load_source
    from models.parakeet.decoding import build_decoder

    bundle = load_source(args.model, expected_id=args.expected_id)
    kind, model_id = Architecture.read(bundle).heads[0], bundle.model_id
    require(kind in ("tdt", "rnnt"), "expected a TDT or RNN-T joint")
    with torch.device("meta"):
        dec = build_decoder(bundle.config, kind)
    dec.load_state_dict({k: bundle.state[k] for k in dec.state_dict()}, strict=True, assign=True)
    del bundle
    return dec.float(), model_id


def sample(torch, args, dec, model_id):
    """Return pre-activation values, sampled only from active FP32 CPU rows."""
    width = dec.joint.joint_net[-1].in_features
    g = torch.Generator().manual_seed(args.seed)
    count = max(args.rows) * args.unroll
    info = {"mode": "synthetic", "seed": args.seed}
    if args.encoded is None:
        data = torch.randn(count, width, generator=g)
    else:
        src = torch.load(args.encoded, weights_only=True, map_location="cpu")
        require(isinstance(src, dict) and src.get("model_id", model_id) == model_id, "encoded/model mismatch")
        x, n = src.get("x"), src.get("lengths")
        require(type(x) is torch.Tensor and x.is_floating_point() and type(n) is torch.Tensor
                and n.dtype in (torch.int32, torch.int64), "expected tensor x and integer lengths")
        x = x.float().contiguous()
        info.update(mode="active_rows_cpu_fp32", input_id_supplied="model_id" in src,
                    x_shape=list(x.shape), x_sha256=hashlib.sha256(x.numpy().tobytes()).hexdigest())
        collected = []

        def gather(head, enc, time, lengths, pred):
            active, pre = head._gather(enc, time, lengths, pred)
            collected.append(pre[active])
            return active, pre

        was_packed = dec.gates_packed
        dec.pack_gates()
        dec.gather_kernel = gather
        try:
            _, _, counters = dec(x, n, strategy="blocked", block_size=8)
        finally:
            dec.gather_kernel = None
            if not was_packed:
                dec.unpack_gates()
        require(counters["decoder_valid_steps"] > 0, "no valid joint input")
        pool = torch.cat(collected)
        require(len(pool) == counters["decoder_valid_steps"] and pool.shape[1] == width, "lost a valid frame")
        slots = torch.randperm(len(pool), generator=g)
        data = pool.index_select(0, slots[torch.arange(count) % len(pool)])
        info.update(valid=len(pool), distinct=min(count, len(pool)), sampled=count)
    data = data.half().contiguous()
    require(data.isfinite().all(), "non-finite FP16 joint input")
    info["input_sha256"] = hashlib.sha256(data.numpy().tobytes()).hexdigest()
    return data, info


def projection(torch, activation, op, device, output_size, variant, compact):
    """Place immutable tensors before capture. Dequantization precedes FP16 bias."""
    f = torch.nn.functional
    extra = output_size - op.out_features
    w = f.pad(op.weight.half(), (0, 0, 0, extra)) if extra else op.weight.half()
    bias = f.pad(op.bias.half(), (0, extra)) if extra else op.bias.half()
    require(w.isfinite().all() and bias.isfinite().all(), "non-finite FP16 weights")
    bias = bias.to(device)
    if variant == "fp16":
        w = w.to(device)
        def compute(x):
            return f.linear(x, w, bias)
    elif variant == "w8a8":
        q = torch.empty_like(w, dtype=torch.int8)
        s = torch.empty(len(w), dtype=torch.float32)
        for i in range(0, len(w), 256):
            rows = slice(i, i + 256)
            q[rows], s[rows] = quant(torch, w[rows])
        q, s = q.contiguous().to(device), s.contiguous().to(device)
        if device.type == "cpu":
            def compute(x):
                return cpu_dynamic(torch, x, q, s, bias)
        else:
            import torch_npu
            wt = q.t()
            def compute(x):
                a, token = torch_npu.npu_dynamic_quant(x, smooth_scales=None, dst_type=torch.int8)
                y = torch_npu.npu_quant_matmul(a, wt, s, pertoken_scale=token.reshape(-1),
                                               output_dtype=torch.float16)
                return y + bias
    else:
        raise ValueError("unknown projection")

    def call(pre):
        y = compute(activation(pre))
        # A stride-aware decision kernel could ignore padded lanes directly.
        # The current dense contract needs materialization for B > 1.
        if extra and compact:
            y = y[:, :op.out_features].contiguous()
        return y
    return call


def output_cpu(torch, items, columns):
    data = torch.cat([v.cpu() for v in items])
    require(data.dtype == torch.float16 and data.ndim == 2 and data.size(1) == columns,
            "unexpected joint output layout")
    require(data.isfinite().all(), "non-finite projection")
    return data


def timed(torch, fn, slots, device, stream, args, columns):
    """One capture. No input updates or host reads in the timed region."""
    npu = torch.npu
    # Each position has its own input and output storage. The projection is shared.
    alternative = (-slots.float().flip(0) * .75).half()
    alternative[0, 0].zero_()
    first = tuple(x.to(device) for x in slots)
    other = tuple(x.to(device) for x in alternative)
    chunks = tuple(x.clone() for x in first)
    direct = output_cpu(torch, [fn(x) for x in first], columns)
    alternate = output_cpu(torch, [fn(x) for x in other], columns)
    stream.synchronize()
    graph = npu.NPUGraph()
    try:
        with npu.graph(graph, stream=stream):
            out = tuple(fn(x) for x in chunks)
        for values, expected in ((first, direct), (other, alternate), (first, direct)):
            for target, value in zip(chunks, values, strict=True):
                target.copy_(value)
            graph.replay()
            stream.synchronize()
            require(torch.equal(output_cpu(torch, out, columns), expected), "direct/replay mismatch")
        for _ in range(args.warmup):
            graph.replay()
        stream.synchronize()
        a, b = (npu.Event(enable_timing=True) for _ in range(2))
        samples = []
        for _ in range(args.rounds):
            a.record(stream)
            for _ in range(args.repeat):
                graph.replay()
            b.record(stream)
            stream.synchronize()
            elapsed_us = a.elapsed_time(b) * 1000.0 / (args.repeat * args.unroll)
            require(math.isfinite(elapsed_us) and elapsed_us > 0, "invalid NPU event timing")
            samples.append(elapsed_us)
        require(torch.equal(output_cpu(torch, out, columns), direct), "output changed during timing")
        return direct, dict(median_us=median(samples), min_us=min(samples), max_us=max(samples),
                            samples_us=samples, capture_count=1, direct_replay_equal=True,
                            alternate_output_changed=not torch.equal(direct, alternate),
                            timed_replays=args.repeat * args.rounds,
                            timed_projections=args.unroll * args.repeat * args.rounds)
    finally:
        stream.synchronize()
        graph.reset()


def diff(a, b, blank):
    c = blank + 1
    delta = (a.float() - b.float()).abs()
    x, y = a[:, :c].argmax(1), b[:, :c].argmax(1)
    durations = 0 if a.size(1) == c else int(a[:, c:].argmax(1).ne(b[:, c:].argmax(1)).sum())
    return dict(rows=len(a), changed_elements=int(delta.ne(0).sum()), max_abs=float(delta.max()),
                mae=float(delta.mean()), labels=int(x.ne(y).sum()), blank=int(x.eq(blank).ne(y.eq(blank)).sum()),
                durations=durations)


def run(torch, args, device, dec, model_id):
    data, info = sample(torch, args, dec, model_id)
    op = dec.joint.joint_net[-1]
    activation = dec.joint.joint_net[0]
    c, k, blank = op.out_features, op.in_features, dec.blank
    require(c == blank + 1 + len(dec.durations) and op.bias is not None, "unexpected joint structure")
    require(k * 127 * 127 < 1 << 31, "potential INT32 dot product overflow")
    cols = list(dict.fromkeys([c] + [((c + d - 1) // d) * d for d in args.alignments]))
    require(max(args.rows) * max(cols) * args.unroll <= (1 << 26), "requested graph too large")
    native = device.type == "npu"
    env = {}
    if native:
        import torch_npu
        env = dict(npu=torch.npu.get_device_name(device.index), torch_npu=torch_npu.__version__)
    emit("setup", model_id=model_id, head=dec.kind, blank=blank, durations=dec.durations,
         activation=type(activation).__name__, torch=torch.__version__, device=str(device), graph=native,
         rows=args.rows, width=k, outputs=cols, unroll=args.unroll, seed=args.seed,
         rounds=args.rounds if native else 0, repeat=args.repeat if native else 0,
         warmup=args.warmup if native else 0, input=info, **env)
    errors = complete = 0
    for b in args.rows:
        slot = data[:b * args.unroll].view(args.unroll, b, k)
        reference = None
        # A failed nonaligned INT8 GEMM should not mask aligned measurements.
        for variant in (["fp16"] if args.no_quant else ["fp16", "w8a8"]):
            sizes = cols if variant == "fp16" else (cols[1:] + [c])
            for size in sizes:
                if variant == "w8a8" and size % 32 and args.quant_aligned_only:
                    emit("skip", rows=b, variant=variant, columns=size, reason="explicit quant-aligned-only")
                    continue
                for compact in ([False, True] if size > c else [False]):
                    layout = "native" if size == c else ("dense" if compact else "padded")
                    key = dict(rows=b, variant=variant, columns=size, logical=c, layout=layout)
                    try:
                        fn = projection(torch, activation, op, device, size, variant, compact)
                        actual_columns = c if compact else size
                        extra = {}
                        if native:
                            stream = torch.npu.Stream(device=device)
                            stream.wait_stream(torch.npu.current_stream())
                            with torch.npu.stream(stream):
                                out, extra = timed(torch, fn, slot, device, stream, args, actual_columns)
                        else:
                            out = output_cpu(torch, [fn(x) for x in slot], actual_columns)
                        if actual_columns != c:
                            require(not out[:, c:].count_nonzero(), "nonzero padding")
                        logical = out[:, :c].contiguous()
                        if reference is None:
                            require(variant == "fp16" and size == c, "missing FP16 reference")
                            reference = logical
                        emit("case", **key, vs_fp16=diff(logical, reference, blank), **extra)
                        complete += 1
                        del fn
                    except (ValueError, RuntimeError, AttributeError, TypeError) as exc:
                        errors += 1
                        emit("error", **key, exception=type(exc).__name__, detail=(str(exc).splitlines() or [""])[0][:450])
                        if reference is None or args.fail_fast:
                            raise
    emit("summary", completed=complete, failed=errors, graph=native)
    return int(bool(errors))


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--stage", type=Path, default=Path.cwd(), help="trusted AscendVox source/install root")
    p.add_argument("--model", type=Path, required=True, help="trusted NeMo checkpoint or HF directory")
    p.add_argument("--expected-id")
    p.add_argument("--encoded", type=Path, help="trusted local torch tensor dict with x, lengths, optional model_id")
    p.add_argument("--device", default="cpu")
    p.add_argument("--rows", type=parse_ints, default=[1, 8, 32])
    p.add_argument("--alignments", type=parse_ints, default=[32, 128])
    p.add_argument("--seed", type=int, default=177)
    p.add_argument("--unroll", type=int, default=8)
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--repeat", type=int, default=8)
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--no-quant", action="store_true")
    p.add_argument("--quant-aligned-only", action="store_true")
    p.add_argument("--fail-fast", action="store_true")
    args = p.parse_args()
    if not re.fullmatch("cpu|npu:[0-9]+", args.device):
        p.error("choose cpu or an explicit npu:N")
    if not (1 <= args.unroll <= 64 and 1 <= args.warmup <= 100 and 1 <= args.rounds <= 100
            and 1 <= args.repeat <= 1000):
        p.error("invalid timing configuration")
    sys.path.insert(0, str(args.stage.resolve(strict=True)))
    import torch
    from sdk.nvidia_speech import _base_format, _device
    torch.set_num_threads(1)
    device, _, _, _ = _device(args.device, "float16")
    with torch.inference_mode():
        dec, model_id = load(torch, args)
        gc.collect()
        with (_base_format(device) if device.type == "npu" else nullcontext()):
            return run(torch, args, device, dec, model_id)


if __name__ == "__main__":
    raise SystemExit(main())
