"""Registration-bound native engines. One model, one precision plan per process.

Do not cache the calibrated tensors on disk. Only the shared executable code,
which contains no weights, can survive owner replacement.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import time

from model_registry import verify
from model_runtime import Binding, ROOT
from model_shape import ABI, emit, execution_plan, identity, load, require
from performance_fit import FIT_ABI, fit
from core.graph import runtime_key

_current = None


def active():
    return _current


def reasons(card):
    direct = execution_plan(card)
    return [] if direct["engine"] == "direct" else direct["selection"]


def registration(folder, expected, run, calibration, profile, *, fallback=False):
    card, snap = verify(folder, expected)
    return Performance(card, snap, run, calibration, profile, fallback=fallback)


def verify_attention(engine, params):
    """Read back all C288 biases before the first request can be admitted."""
    import math
    from performance_fit import tensor_hash
    t, enc = engine.torch, engine._encoder_opt
    prior = t.tensor([math.log(x) for x in params["mass"].tolist()], dtype=t.float16, device="cpu")
    require(t.equal(enc.index8.detach().cpu(), params["positions"]) and
            set(enc.mass8)==set(range(1,17)), "wrong registered position set")
    def check(value, width, expected):
        require(value.dtype==prior.dtype and tuple(value.shape)==(width,20,1,288) and
                t.equal(value.detach().cpu(), expected.view(1,1,1,288).expand(width,20,1,288)),
                "wrong registered attention prior")
    # Encoder FA scales the bias as part of QK. Both decoder implementations
    # consume a bias in log units. Check all heads, not only the first row.
    check(engine._mass9, 1, prior)
    for width, op in enc.mass8.items():
        check(op.bias, width, prior*8)
    return dict(position_sha256=tensor_hash(params["positions"]),
                decoder_prior_sha256=tensor_hash(prior), encoder_widths=16)


class Performance:
    def __init__(self, card, snap, run, calibration, profile, *, fallback=False):
        from live812.calibration812 import load as inputs
        why = reasons(card)
        require(not why, "registered accelerated ABI unavailable (" + ", ".join(why)
                + "). Use the general registered engine without --calibration.")
        require(profile in ("short144", "fast"), "unknown native execution profile")
        require(calibration, "a registered fast engine requires --calibration")
        self.profile = profile
        self.route = ("W_flow,A" if fallback else "W_stage,D") if profile == "short144" else "DHI"
        self.base = Path(calibration).expanduser().resolve(strict=True)
        require(self.base.is_dir(), "calibration directory required")
        self.manifest = self.base / "manifest.jsonl"
        self.run = Path(run).expanduser().resolve()
        require(not self.run.exists() and not any(self.run.is_relative_to(p)
                for p in (ROOT, snap.parent, self.base)), "use a new run folder outside model, app and calibration")
        ctx = self.ctx = Binding(card, snap, self.run, "910B3", "direct")
        self.key = ctx.key
        self.sha = ctx.snapshot["weights_sha256"]
        self.langs = tuple(sorted(ctx.spec["prompts"]))
        require(self.langs and ctx.geom == ABI, "expected a merged Large-v3 model with language prompts")
        # Capture and validate bytes once per owner. A second registration can
        # reuse a path after its contents have been replaced or rotated.
        inputs.cache_clear()
        self.data = inputs(self.manifest, self.langs)
        inputs.cache_clear()
        self.denied = set(ctx.spec["suppress"])
        self.owner = None
        self.params = None
        self.result = None
        self.plan = dict(version=FIT_ABI, model_id=self.key, weights_sha256=self.sha,
                         tokenizer_sha256=card["files"]["tokenizer.json"],
                         masks=ctx.plan["masks"], prompt_digest=ctx.plan["prompt_digest"],
                         geometry=ctx.spec["geometry"], vocab=ctx.spec["vocab"],
                         calibration=self.data.digest, profile=profile, route=self.route,
                         frames=[288] if profile=="short144" else [672, 1056, 1500],
                         precision="fp16 + per-model calibration", disk_replay=False,
                         languages=list(self.langs))
        self.plan["graph_key"] = identity(self.plan)

    def data_for(self, path):
        require(Path(path).resolve(strict=True) == self.manifest.resolve(strict=True),
                "a different calibration manifest was supplied")
        return self.data

    def files_only(self):
        return dict(check="files_only", **self.plan, parity=8, warm=len(self.data.warm),
                    fc1=len(self.data.fc1), device_verified=False, calibrated=False)

    def prepare(self, libraries):
        # Use the same validated software ABI as direct. This mode has separate
        # native libraries and must not require or warm the X20 direct graphs.
        ctx = self.ctx
        ctx.plan = dict(self.plan, device="910B3", dtype="float16", engine=self.profile)
        ctx.prepare_inputs()
        ctx.runtime["libraries"] = libraries
        ctx.cache_key = runtime_key("whisper", self.plan, ctx.runtime)
        ctx.begin(self.run)

    @contextmanager
    def scope(self):
        global _current
        require(_current is None and self.owner is None, "start a clean worker for a new model")
        _current = self
        try:
            yield self
        finally:
            _current = None

    def initialize(self, engine, args, check_host):
        """Load with the verified complete local snapshot, never a family alias."""
        import torch
        import numpy as np
        from tokenizers import Tokenizer
        from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration
        ctx = self.ctx
        require(active() is self and self.owner is None and hasattr(ctx, "cache_key"),
                "missing or reused native owner")
        root, engine.snapshot = ctx.same(args.model_dir)
        require(args.card == "910B3" and args.dtype == "float16" and args.attention == "eager"
                and not args.fp32_norm and not getattr(args, "private_lock", None),
                "incorrect registered engine configuration")
        self.owner = engine
        engine.args, engine.torch, engine.np = args, torch, np
        torch.set_num_threads(args.threads)
        torch.manual_seed(0)
        engine.host = check_host(args.card)
        engine.device = engine.host["device"]
        engine.acc = getattr(torch, engine.device)
        engine.dtype = torch.float16
        engine.tok = Tokenizer.from_file(str(root/"tokenizer.json"))
        engine.vocab = engine.tok.get_vocab()
        engine.eos = engine.vocab["<|endoftext|>"]
        engine.gen = load(root/"generation_config.json")
        engine.lang_ids = list((engine.gen.get("lang_to_id") or {}).values())
        engine.fe = WhisperFeatureExtractor.from_pretrained(str(root), local_files_only=True)
        engine.graphs, engine.ct = {}, None
        engine.model = ctx.load_model(root, WhisperForConditionalGeneration, engine)
        engine.enc = engine.model.get_encoder()
        engine.sync()
        started = time.perf_counter()
        self.params, stats = fit(engine, ctx.spec, self.data, self.profile)
        engine.sync()
        # Calibration can leave large temporary eager-attention allocations.
        engine.acc.empty_cache()
        ctx.same(root)
        self.result = dict(model_id=self.key, weights_sha256=self.sha, profile=self.profile,
                           inputs=self.data.digest, graph_key=self.plan["graph_key"],
                           runtime_key=ctx.cache_key, elapsed_s=time.perf_counter()-started, **stats)
        self.result["calibration_key"] = identity([ctx.cache_key, stats])
        engine.registration = self
        emit(self.run/"performance-calibration.json", self.result)

    def values(self, engine, profile):
        from core.quantization import validate_calibration
        require(self is active() and self.owner is engine and engine.snapshot["model"] == self.key
                and engine.snapshot["weights_sha256"] == self.sha, "wrong native owner or calibrated tensors")
        return validate_calibration(self.owner, engine, self.profile, profile, self.result, self.params)

    def ready(self, engine, selected):
        params = self.values(engine, self.profile)
        if self.profile == "short144":
            selected = dict(selected, attention=verify_attention(engine, params))
        self.ctx.same(self.ctx.snap)
        signature = identity([self.result["calibration_key"], selected])
        info = dict(model_id=self.key, weights_sha256=self.sha, profile=self.profile,
                    graph_key=self.plan["graph_key"], cache_key=signature, route=self.route,
                    calibration_key=self.result["calibration_key"], calibration_inputs=self.data.digest,
                    selected=selected, native_ready=True)
        emit(self.run/"performance-ready.json", info)
        return info
