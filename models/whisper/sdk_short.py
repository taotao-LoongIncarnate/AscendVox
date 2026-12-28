"""One owner's optional short encoder and scored vector decoder for short transcribe calls."""
from __future__ import annotations

from contextlib import ExitStack
from copy import copy, deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import perf_counter_ns

from core.memory import check_reserve
from . import batches, encoder_attention, fixed_decoder, greedy, incremental, short_window, spectral
from .scored_decoder import Metrics, Session, _scored_type, current
from .search import TokenLimitError
from .shape import identity, require


@dataclass
class ShortMetrics(Metrics):
    position_method: str = ""
    profile_sha256: str | None = None
    plan_sha256: str = ""
    encoder: dict = field(default_factory=dict)
    dft_frames: int = 0
    vector_setup_ns: int = 0
    vector_reused: bool = False
    strict_errors: dict = field(default_factory=dict)
    full_completed: int = 0
    full_errors: int = 0


def build_plan(ctx, profile, pin, interval):
    """Derive a private inference plan. The registered full-window plan remains authoritative."""
    plan = deepcopy(ctx.plan)
    require(plan.get("sdk_npu_layout", {}).get("layout") == "nd"
            and plan.get("eager_frontend") == "sdk_windows" and plan["model_id"] == ctx.key,
            "load the registered NPU FP16 model with npu_layout='nd' in a fresh process")
    require((profile is None) == (pin is None), "supply both the short profile and its trusted SHA256")
    positions = (short_window.GRADED if profile is None else
                 short_window.load_profile(Path(profile), pin, ctx.key))
    short_window.bind(plan, positions)
    encoder_attention.bind(plan, ctx.geom, "short-graph")
    batches.bind_width(plan, 1, 1)
    greedy.bind_interval(plan, interval)
    plan.update(eager_frontend="npu-dft", encoder_attention=plan["encoder_trial"]["kernel"])
    spec = fixed_decoder.specification(plan, "vector-graph")
    # Scored.choose uses the existing SDK FP32 log-softmax, not the token-only argmax mask.
    spec.update(token_mask="sdk_index_fill_log_softmax", scores="sot_silence_and_eos_inclusive")
    plan["sdk_scored_decoder"] = spec
    plan["graph_key"] = identity({k: v for k,v in plan.items() if k != "graph_key"})
    return plan


class ShortSession(Session):
    kind = "short"
    frames = short_window.FRAMES

    def __init__(self, ctx, owner, mode, max_slots, check_every, strict, *, profile, pin):
        require(mode == "short-graph", "explicit short-graph mode required")
        super().__init__(ctx, owner, "graph", max_slots, check_every, strict)
        self.plan = build_plan(ctx, profile, pin, check_every)
        self.frames = self.plan["context"]["encoder"]
        self.target = self.prefix + self.plan["max_tokens"]
        self.engine.args.max_tokens = self.plan["max_tokens"]
        self.engine.args.kv_write = self.plan["sdk_scored_decoder"]["write"]
        self.scope = (*self.scope, self.plan["graph_key"])
        self.metrics = ShortMetrics(mode, ctx.key, position_method=self.plan["short_window"]["method"],
                                    profile_sha256=pin, plan_sha256=self.plan["graph_key"])
        self.resources = ExitStack()
        self.work = self.vector = self.packed = None

    def _open(self):
        from .vector_decoder import Vector
        spec = self.plan["sdk_scored_decoder"]
        size = spec["self_projection_bytes"]
        check_reserve(self.engine.acc, 1, size + spec["kv_bytes_per_row"] + (768 << 20))
        # Session.engine shares model, encoder and projection with the SDK owner.
        # Only the extractor, run_encoder callable and feature policy are local.
        spectral.install(self.engine, "npu-dft", short_dft=True)
        self.engine.eager_frontend = "npu-dft"
        local = copy(self.ctx)
        local.plan = self.plan
        # This model's gate serializes first use. Only the compiled operator
        # library survives. Position weights, packed tensors and graphs stay local.
        ops = getattr(self.owner, "_sdk_short_ops", None)
        if ops is not None and ops.cross_rows != self.frames:
            ops = None
        start = perf_counter_ns()
        self.vector = Vector(local, self.engine, ops=ops)
        self.metrics.vector_setup_ns = perf_counter_ns() - start
        self.metrics.vector_reused = ops is not None
        if ops is None:
            self.owner._sdk_short_ops = self.vector.ops
        self.packed = list(incremental.projections(self.engine, self.ctx.geom.d_model, size))
        self.work = self.resources.enter_context(
            encoder_attention.install(self.plan, self.engine, self.ctx.geom, scoped=True))

    def _create(self, hs):
        base = fixed_decoder.step_type(capture_prefix=True)
        # The vector prefix and every subsequent cross-attention step use the same log mass.
        step = self.vector.step_type(base, self.packed)
        return _scored_type(step)(self.engine, hs, self.prefix, self)

    def accept(self, hs, prompts, options, suppress, first, temperature, rules):
        if hs.shape[1] != self.frames:
            # Ordinary reconstruct-from-audio fallback, or an unrelated SDK decoding API.
            return False
        require(super().accept(hs, prompts, options, suppress, first, temperature, rules),
                "cannot decode compressed states with unweighted attention")
        return True

    def _reason(self, samples, spans, fixed_window, opts, width, initial, prefix, hints):
        if not fixed_window or opts.multilingual or opts.task != "transcribe":
            return "language_or_segmentation"
        if not short_window.MIN_SAMPLES <= samples <= short_window.MAX_SAMPLES:
            return "duration"
        if width != 1 or spans != [(0, samples)]:
            return "single_window"
        if opts.word_timestamps or opts.timestamp_mode != "window":
            return "timestamps"
        if opts.feature_padding != "waveform":
            return "feature_padding"
        if opts.temperatures != (0.,) or opts.beam_size != 1:
            return "sampling_or_beam"
        if opts.retry_no_repeat_ngram_size:
            return "repetition_policy"
        if initial or prefix or hints:
            return "prompt_context"
        return None

    def _attempt(self, model, data, opts, prompt, mask, first):
        from .transcription import _decode, _encode, _parts, _silent
        require(not self.active and not self.failed, "short graph unavailable after an execution failure")
        try:
            if self.work is None:
                self._open()
            self.work.start(1)
            states = _encode(self.engine, data)
            self.work.finish()
            self.metrics.encoder = self.work.evidence()
            self.metrics.dft_frames += self.engine.fe.last_frames
            budget = min(opts.max_new_tokens or self.plan["max_tokens"], self.plan["max_tokens"])
            result, = _decode(self.owner, states, [prompt], replace(opts, max_new_tokens=budget),
                              mask, first, None, [len(data)//2])
        except TokenLimitError:
            raise
        except BaseException:
            self.failed = True
            raise
        if _silent(result, opts):
            return []
        return _parts(self.owner, states, data, 0, opts.language, result, opts, None, 0, model=model)

    def generate(self, model, original, data, spans, fixed_window, opts, width,
                 mask, first, grid, initial, prefix, hints):
        from .transcription import _prompt
        with model._gate:
            owner = model._check()
            require(current(owner) is self, "consume short-graph segments within their original scope")
            reason = self._reason(len(data)//2, spans, fixed_window, opts, width, initial, prefix, hints)
            if reason is None:
                prompt = _prompt(owner, opts.language, opts, model.max_length, [], [], [], grid)
                reason = self._unsupported(owner, 1, [prompt], opts, mask, first, grid)
            if reason is None:
                try:
                    with owner.torch.inference_mode():
                        rows = self._attempt(model, data, opts, prompt, mask, first)
                except TokenLimitError:
                    reason = "missing_eos"
                    if self.strict:
                        self._record(reason)
                        raise
            if reason is not None:
                self._record(reason)
                require(not self.strict, "ineligible short-graph request: " + reason)
        if reason is None:
            yield from rows
            return
        # This iterator has never consumed a token or a compressed state.
        # Preserve the original, potentially larger, requested token budget.
        try:
            yield from original
        except Exception:
            self.metrics.full_errors += 1
            raise
        self.metrics.full_completed += 1

    def _record(self, reason):
        target = self.metrics.strict_errors if self.strict else self.metrics.fallbacks
        target[reason] = target.get(reason, 0) + 1

    def release(self):
        try:
            self.resources.close()
        finally:
            try:
                super().release()
            finally:
                # The dynamic step class closes over these objects. Drop device
                # tensors now, even when cyclic garbage collection is deferred.
                if self.packed is not None:
                    self.packed.clear()
                if self.vector is not None:
                    self.vector.prior = self.vector.bias = self.vector.ops = None
                self.work = self.vector = self.packed = None
