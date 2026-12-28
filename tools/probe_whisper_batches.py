"""Isolated registered Whisper test for cross-width and within-batch agreement.

Probe the actual eager owner without retaining audio, hypotheses, token IDs
or intermediate activations. Optional hooks synchronize the device. This
diagnostic cannot qualify a benchmark, latency or production capacity.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager, ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "app"), str(HERE)]
sys.dont_write_bytecode = True

import av_paths  # allow a source checkout and a staged installation
from models.whisper.shape import digest, emit, identity, require
from models.whisper import encoder_attention, fixed_decoder, greedy
from whisper_eval.plan import check_clips, inputs, new_dir, read_clip


def validate(rows, sizes):
    require(2 <= len(rows) <= 16 and len(set(rows)) == len(rows)
            and all(type(i) is int and i >= 0 for i in rows),
            "choose 2 to 16 distinct zero-based manifest rows")
    require(1 <= len(sizes) <= 8 and len(set(sizes)) == len(sizes)
            and all(type(w) is int and 2 <= w <= 32 for w in sizes),
            "choose 1 to 8 distinct batch widths from 2 to 32")


def schedule(rows, sizes):
    """Every clip starts and ends alone, changes position and is re-used after other clips."""
    validate(rows, sizes)
    for i in rows:
        yield "serial", (i,)
    for w in sizes:
        for i in rows:
            yield "copies", (i,) * w
        for k in range(len(rows)):
            yield "mixed", tuple(rows[(k + j) % len(rows)] for j in range(w))
        for i in reversed(rows):
            yield "repeat", (i,) * w
    for i in reversed(rows):
        yield "final", (i,)


class Agreement:
    """Compare exact payloads and intermediate row digests only in memory."""

    def __init__(self):
        self.base = {}
        self.previous = {}
        self.counts = Counter()
        self.buckets = {}

    def observe(self, kind, batch, outputs, traces):
        require(len(batch) == len(outputs) == len(traces) and batch, "missing or extra response")
        key = (kind, len(batch))
        if key not in self.buckets:
            self.buckets[key] = dict(width=len(batch), kind=kind, counts=Counter(), first={}, stages={})
        bucket = self.buckets[key]

        def bump(name, n=1):
            self.counts[name] += n
            bucket["counts"][name] += n

        def compare(where, ref, actual):
            trace0, r0 = ref
            trace, row = actual
            require(tuple(trace0) == tuple(trace), "incomplete or reordered trace")
            bump(where + "_pairs")
            bump(where + "_different", int(r0 != row))
            for name in ("text", "tokens", "eos"):
                bump(where + "_" + name, int(r0[name] != row[name]))
            if trace:
                changed = [name for name in trace if trace0[name] != trace[name]]
                first = changed[0] if changed else "after_encoder" if r0 != row else "equal"
                bucket["first"].setdefault(where, Counter())[first] += 1
                bucket["stages"].setdefault(where, Counter()).update(changed)
                bump(where + "_encoder_changed", int(bool(changed)))

        bump("batches")
        seen = {}
        for j, (i, result, trace) in enumerate(zip(batch, outputs, traces, strict=True)):
            require(set(result) == {"eos", "tokens", "text"} and type(result["eos"]) is bool
                    and type(result["text"]) is str and type(result["tokens"]) is list
                    and all(type(t) is int for t in result["tokens"]), "invalid response")
            bump("rows")
            bump("missing_eos", int(not result["eos"]))
            actual = trace, result
            if kind == "serial":
                require(len(batch) == 1 and i not in self.base, "duplicate reference")
                self.base[i] = actual
            else:
                compare("serial", self.base[i], actual)
            if i in seen:
                compare("within", seen[i], actual)
            else:
                seen[i] = actual
            lane = (i, len(batch), j)
            if kind == "copies":
                self.previous[lane] = actual
            elif kind == "repeat":
                compare("repeat", self.previous.pop(lane), actual)

    def report(self):
        c = self.counts
        require(len(self.base) >= 2 and not self.previous and c["serial_pairs"] == c["rows"] - len(self.base)
                and c["repeat_pairs"] and c["within_pairs"], "incomplete diagnostic")
        passed = not any(c[k] for k in ("missing_eos", "within_different", "repeat_different", "serial_different"))
        return dict(output_agreement=passed, totals=dict(c), groups=list(self.buckets.values()))


@contextmanager
def hooked(engine, width):
    """Collect one digest per physical row. Never pass a modified tensor to the model."""
    import numpy as np
    rows = [{} for _ in range(width)]

    def record(name, tensor):
        raw = tensor.detach().cpu().numpy()
        require(raw.ndim >= 2 and raw.shape[0] == width and np.isfinite(raw).all(),
                "unexpected shape or nonfinite activation")
        for dst, row in zip(rows, raw, strict=True):
            require(name not in dst, "stage repeated within one physical invocation")
            dst[name] = (row.shape, str(row.dtype), sha256(row.tobytes()).digest())

    def probe(name, before=False):
        def observe(module, args, output):
            value = args[0] if before else output
            record(name, value[0] if type(value) in (tuple, list) else value)
        return observe

    original = engine.run_encoder
    def encode(features):
        record("mel", features)
        result = original(features)
        record("hidden", result)
        return result

    enc = engine.enc
    blocks = enc.layers
    attn = blocks[0].self_attn
    with ExitStack() as stack:
        def watch(module, name, before=False):
            stack.callback(module.register_forward_hook(probe(name, before)).remove)
        watch(enc.conv1, "conv1")
        watch(enc.conv2, "conv2")
        watch(blocks[0].self_attn_layer_norm, "layer0.norm")
        for letter in "qkv":
            watch(getattr(attn, letter + "_proj"), "layer0." + letter)
        watch(attn.out_proj, "layer0.attention", True)
        watch(attn.out_proj, "layer0.projected")
        for i, layer in enumerate(blocks):
            watch(layer, "layer" + str(i))
        if "run_encoder" in vars(engine):
            stack.callback(setattr, engine, "run_encoder", vars(engine)["run_encoder"])
        else:
            stack.callback(delattr, engine, "run_encoder")
        engine.run_encoder = encode
        yield rows
        expected = {"mel", "conv1", "conv2", "layer0.norm", "layer0.attention", "layer0.projected", "hidden"}
        expected.update("layer" + str(i) for i in range(len(blocks)))
        qkv = {"layer0.q", "layer0.k", "layer0.v"}
        # Packed QKV bypasses all three projection modules.
        require(all(set(row) in (expected, expected | qkv) and tuple(row) == tuple(rows[0]) for row in rows),
                "missing diagnostic hook")


def run(args):
    from eager_backend import open_owner
    from model_runtime import activate
    validate(args.rows, args.batch_sizes)
    require(not (args.trace and args.encoder_attention in encoder_attention.GRAPH_MODES),
            "encoder graph replay bypasses hooks, omit --trace")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false", ASCENDVOX_EAGER_FRONTEND=args.frontend)
    # Check the manifest and PCM before loading a model. Never silently
    # shorten the requested schedule if a recording is unavailable.
    recorded = digest(args.manifest)
    indices = set(args.rows)
    clips = {i: read_clip(item) for i, item in enumerate(inputs(args.manifest)) if i in indices}
    require(set(clips) == indices and recorded == digest(args.manifest), "manifest changed or missing rows")
    from whisper_eval.operators import encoder_rows
    selected = [clips[i][0] for i in args.rows]
    encoder_rows(args.encoder_attention, args.decoder_mode, selected)
    dest = new_dir(args.output, args.registered)
    ctx = activate(args.registered, dest / "owner", args.device, "eager", args.expect_id)
    check_clips(selected, ctx.spec["prompts"], False)
    from models.whisper import short_window
    positions = short_window.selection(args,ctx.key)
    if args.encoder_attention == "short-graph":
        short_window.bind(ctx.plan,positions)
    encoder_attention.bind(ctx.plan, ctx.geom, args.encoder_attention)
    encoder_attention.configure_process(ctx.plan)
    ctx.configure_batch("offline", max(args.batch_sizes))
    fixed_decoder.bind(ctx.plan, args.decoder_mode)
    greedy.bind_interval(ctx.plan, args.eos_interval)
    ctx.prepare_inputs()
    agreement = Agreement()
    with open_owner(ctx, "offline") as owner:
        for kind, batch in schedule(args.rows, args.batch_sizes):
            requests = [(clips[i][1], clips[i][0]["language"]) for i in batch]
            if args.trace:
                with hooked(owner._engine, len(batch)) as traces:
                    results = owner.transcribe_batch(requests)
            else:
                traces = [{} for i in batch]
                results = owner.transcribe_batch(requests)
            agreement.observe(kind, batch, results, traces)
        owner._engine.sync()
        ctx.same(ctx.snap)
        require(owner.calls == agreement.counts["rows"] and recorded == digest(args.manifest),
                "mismatched invocation count or manifest")
        report = dict(schema="whisper-batch-probe-v1", model=ctx.key, cache_key=ctx.cache_key,
                      trial_sha256=digest(Path(__file__)), app_sha256=digest(av_paths.APP / "SHA256SUMS"),
                      stimuli_sha256=identity(selected), selected_count=len(selected), device=args.device,
                      widths=args.batch_sizes, trace=args.trace, encoder=args.encoder_attention,
                      decoder=args.decoder_mode, frontend=args.frontend, eos_interval=args.eos_interval,
                      short_window=ctx.plan.get("short_window"), **agreement.report())
    emit(dest / "agreement.json", report)
    print(json.dumps(dict(output_agreement=report["output_agreement"], totals=report["totals"])))
    return 0 if report["output_agreement"] else 2


def parse():
    from eager_backend import FRONTENDS
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("registered", "manifest", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--expect-id", required=True)
    p.add_argument("--device", choices=("cpu", "910B3"), required=True)
    p.add_argument("--rows", nargs="+", type=int, required=True, help="zero-based indices")
    p.add_argument("--batch-sizes", nargs="+", type=int, default=[2, 4])
    from models.whisper import short_window
    short_window.options(p)
    p.add_argument("--encoder-attention", choices=encoder_attention.MODES)
    p.add_argument("--decoder-mode", choices=fixed_decoder.MODES)
    p.add_argument("--frontend", choices=FRONTENDS, default="full")
    p.add_argument("--eos-interval", choices=greedy.INTERVALS, type=int, default=1)
    p.add_argument("--trace", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    os.umask(0o077)
    raise SystemExit(run(parse()))
