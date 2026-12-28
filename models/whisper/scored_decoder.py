"""Scoped SDK acceleration for deterministic Whisper windows, with real scores."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from dataclasses import dataclass, field
from math import isfinite
from threading import get_ident
from weakref import ref

from core.graph import Slots
from core.memory import check_reserve, verify_planes
from .shape import require

_active = ContextVar("ascendvox_scored_decoder", default=None)


def _local():
    reference = _active.get()
    session = reference() if reference is not None else None
    if session is not None and session.thread == get_ident() and session.owner is not None:
        return session
    return None


def current(owner):
    session = _local()
    return session if session is not None and session.owner is owner else None


def _signature(owner):
    """Graph pointers must stay bound to the same decoder, head, token policy and storage."""
    decoder = owner.model.model.decoder
    head = owner.model.proj_out
    modules = tuple((id(m), m.training) for root in (decoder, head) for m in root.modules())
    tensors = tuple((id(v), v.data_ptr(), v.dtype, v.device, tuple(v.shape), v.stride(),
                     None if v.is_inference() else v._version)
                    for root in (decoder, head) for values in (root.parameters(), root.buffers())
                    for v in values)
    return (modules, tensors, owner.eos, tuple(owner.suppress), tuple(owner.first),
            owner.vocab.get("<|startoftranscript|>"), owner.vocab.get("<|nospeech|>"),
            owner.vocab.get("<|nocaptions|>"), owner.device, owner.dtype)


@dataclass
class Metrics:
    """All counters refer to this context only. No audio, tokens or hypotheses are retained."""
    mode: str
    model_id: str
    calls: int = 0
    rows: int = 0
    missing_eos: int = 0
    fallbacks: dict = field(default_factory=dict)
    widths: dict = field(default_factory=dict)


def _scored_type(base=None):
    if base is None:
        from .fixed_decoder import step_type
        base = step_type()

    class Scored(base):
        """Share KV, token storage, poison prevention and capture with the registered backend."""
        def __init__(self, engine, hs, prefix, session):
            super().__init__(engine, hs, prefix, slot_owner=session)
            self.total = hs.new_zeros((self.b,), dtype=self.t.float32)
            vocab = engine.vocab
            self.silence_id = vocab.get("<|nospeech|>", vocab.get("<|nocaptions|>"))
            require(self.silence_id is not None, "no supported silence token")

        def capture_state(self):
            return super().capture_state() + (self.total,)

        def project(self, hidden):
            if hidden.shape[1] > 1:
                # This path admits prompts beginning with SOT only. Silence
                # uses the unsuppressed SOT position, before the text boundary.
                self.silence = self.proj(hidden[:, 0]).float().softmax(-1)[:, self.silence_id].clone()
            return super().project(hidden).float()

        def choose(self, scores, first=False):
            scores.index_fill_(1, self.suppress, -float("inf"))
            if first:
                self.total.zero_()
                scores.index_fill_(1, self.first, -float("inf"))
            # Match the reference order of FP32 operations. Finished rows do
            # not accumulate the padding steps between host checks.
            ranked = scores.log_softmax(-1) + self.total[:, None]
            values, ids = ranked.max(dim=-1)
            self.total.copy_(self.t.where(self.done, self.total, values))
            ids = self.t.where(self.done, self.eos, ids)
            self.done.logical_or_(ids == self.eos)
            self.input.copy_(ids[:, None])
            return ids

    return Scored


class Session:
    kind = "greedy"
    frames = 1500

    def __init__(self, ctx, owner, mode, max_slots, check_every, strict):
        from .greedy import INTERVALS
        require(mode in ("auto", "static", "graph"), f"unknown {self.kind} decoder mode")
        require(type(max_slots) is int and 1 <= max_slots <= 16, "max_slots must be 1..16")
        require(type(check_every) is int and check_every in INTERVALS and type(strict) is bool,
                "invalid EOS interval or fallback policy")
        if mode == "auto":
            mode = "static" if owner.device == "cpu" else "graph"
        require(owner.device in ("cpu", "npu") and (mode == "static" or owner.device == "npu"),
                "graph requires a 910B3 owner")
        require(ctx.plan["engine"] == "eager" and ctx.plan["dtype"] == "float16"
                and owner.dtype == owner.torch.float16 and not ctx.tuning
                and ctx.runtime["transformers"] == "4.57.6" and ctx.geom.head == 64
                and ctx.geom.max_source_positions == 1500 and ctx.plan["context"]["prompt"] in (2, 4),
                "fixed SDK decoding requires an uncalibrated FP16 Whisper owner with standard head and context")
        self.ctx, self.owner = ctx, owner
        self.thread, self.strict, self.capacity = get_ident(), strict, max_slots
        self.slots, self.bindings, self.failed = {}, Slots(), False
        self.active = False
        self.signature = _signature(owner)
        self.metrics = Metrics(mode, ctx.key)
        self.prefix = ctx.plan["context"]["prompt"]
        self.target = ctx.geom.max_target_positions
        self.scope = (ctx.cache_key, f"sdk-scored-{self.kind}-v1", mode, check_every, self.target, id(owner))
        # Never mutate the live owner's decoder arguments or install a global binding.
        self.engine = copy(owner)
        self.engine.args = args = copy(owner.args)
        args.max_tokens = self.target - self.prefix
        args.check_every = check_every
        args.decoder_mode = mode
        args.kv_write = "scatter"

    def _admit(self, b, options, temperature):
        return b, "sampling_or_beam" if temperature or options.beam_size != 1 else None

    def accept(self, hs, prompts, options, suppress, first, temperature, rules):
        require(not self.active, f"{self.kind} decoder cannot be reentered")
        o = self.owner
        require(not o.torch.is_autocast_enabled(o.device), f"disable autocast for fixed {self.kind} decoding")
        require(not self.failed and not o.model.training and self.ctx.cache_key == self.scope[0]
                and o.model is self.engine.model and o.snapshot["model"] == self.ctx.key
                and _signature(o) == self.signature,
                f"{self.kind} decoder failed or changed owner")
        b = len(prompts)
        width, reason = self._admit(b, options, temperature)
        if reason is None:
            reason = self._unsupported(o, width, prompts, options, suppress, first, rules)
        if reason is not None:
            self.metrics.fallbacks[reason] = self.metrics.fallbacks.get(reason, 0) + b
            require(not self.strict, f"ineligible {self.kind} request: " + reason)
            return False
        require(type(width) is int and 1 <= b <= width <= 16 and tuple(hs.shape)==(b, self.frames, self.ctx.geom.d_model)
                and hs.dtype == o.dtype and hs.device.type == o.device and o.torch.is_inference_mode_enabled()
                and type(options.max_new_tokens) is int and 1 <= options.max_new_tokens <= self.target-self.prefix,
                f"invalid {self.kind} state or context limit")
        return True

    def _unsupported(self, o, width, prompts, options, suppress, first, rules):
        if rules is not None:
            return "timestamp_tokens"
        if options.repetition_penalty != 1 or options.no_repeat_ngram_size:
            return "repetition_policy"
        if list(suppress) != o.suppress or list(first) != o.first:
            return "custom_masks"
        if not all(len(p)==self.prefix and p[0]==o.vocab["<|startoftranscript|>"]
                     and p.count(p[0])==1 for p in prompts):
            return "prompt_context"
        if width not in self.slots and len(self.slots) >= self.capacity:
            return "slot_limit"
        return None

    def claim_slot(self, slot):
        require(slot.engine is self.engine and slot.length == self.target
                and slot.p == self.prefix and slot.b not in self.slots, f"{self.kind} slot mismatch")
        slot.model_key = self.bindings.claim(self.scope, slot.cache)

    def _inputs(self, hs, prompts, options):
        return hs, prompts

    def _create(self, hs):
        return _scored_type()(self.engine, hs, self.prefix, self)

    def _run(self, slot, hs, prompts, options):
        from .search import Hypothesis
        # One last valid position lets EOS follow exactly max_new_tokens words.
        rows = slot.run(hs, prompts, max_steps=options.max_new_tokens+1)
        totals = slot.total.cpu().tolist()
        silence = slot.silence.cpu().tolist()
        require(all(map(isfinite, totals+silence)), "invalid or fully masked decoder scores")
        return [Hypothesis(tokens, score/(1+len(tokens)), prob, 0.) if eos else None
                for (tokens, eos), score, prob in zip(rows, totals, silence, strict=True)]

    def decode(self, hs, prompts, options, defer_incomplete):
        from .search import TokenLimitError
        rows, geom = len(prompts), self.ctx.geom
        require(not self.active, f"{self.kind} decoder cannot be reentered")
        self.active = True
        try:
            states, expanded = self._inputs(hs, prompts, options)
            width = len(expanded)
            if width not in self.slots:
                if self.engine.device == "npu":
                    kv = 4*width*geom.decoder_layers*geom.d_model*(self.frames+self.target)
                    check_reserve(self.engine.acc, width, kv+(512 << 20))
                self.slots[width] = self._create(states)
            slot = self.slots[width]
            self.bindings.verify(self.scope, slot.cache, slot.model_key)
            require(slot.kv_ptrs is None or slot.addresses()==slot.kv_ptrs, "scored KV storage moved")
            answers = self._run(slot, states, expanded, options)
            require(len(answers) == rows and slot.addresses()==slot.kv_ptrs, "wrong scored output or KV storage moved")
            require(_signature(self.owner) == self.signature, "decoder changed during inference")
            verify_planes([a for s in self.slots.values() for a in s.kv_ptrs], geom.kv_planes, len(self.slots))
        except BaseException:
            self.failed = True
            raise
        finally:
            self.active = False
        self.metrics.calls += 1
        self.metrics.rows += rows
        self.metrics.widths[str(width)] = dict(slot.stats)
        self.metrics.missing_eos += answers.count(None)
        if not defer_incomplete and None in answers:
            raise TokenLimitError(f"decoder row {answers.index(None)} reached the token limit before EOS")
        return answers

    def release(self):
        try:
            self.engine.sync()
        finally:
            self.slots.clear()
            self.bindings = self.owner = self.engine = self.ctx = None


@contextmanager
def acceleration(model, mode, max_slots, check_every, strict, *, factory=Session):
    """Only affect this model and synchronous execution context. Release all slots at exit."""
    with model._gate:
        require(_local() is None, "finish the active decoder scope first")
        session = factory(model._ctx, model._check(), mode, max_slots, check_every, strict)
        token = _active.set(ref(session))
    try:
        yield session.metrics
    finally:
        _active.reset(token)
        with model._gate:
            session.release()
