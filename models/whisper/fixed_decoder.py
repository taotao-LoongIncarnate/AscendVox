"""Shape-bound Whisper decoding. Reuse the verified prefill, KV and token step."""
from __future__ import annotations

from contextlib import contextmanager
from threading import get_ident
from time import perf_counter_ns

from core.memory import check_reserve, verify_planes
from .shape import identity, require

from . import cross_attention, incremental

MASK_MODES = ("mask-graph", "vector-graph")
PACKED_MODES = ("step-graph", *MASK_MODES)
TOKEN_MASK = "bool_masked_fill_argmax"
CROSS_MODES = ("cross-graph", *PACKED_MODES)
PREFIX_MODES = ("prefill-graph", *CROSS_MODES)
MODES = ("static", "graph", *PREFIX_MODES)


def _step_mode(spec):
    return "graph" if spec["mode"] in PREFIX_MODES else spec["mode"]


def specification(plan, mode):
    c = plan["context"]
    require(mode in MODES and plan["engine"] == "eager" and plan["dtype"] == "float16"
            and (plan["device"] == "910B3" or (mode == "static" and plan["device"] == "cpu")),
            "graph requires 910B3, static requires CPU or 910B3, both require plain FP16 eager")
    require(2 <= c["prompt"] <= 4 and 2 <= plan["max_tokens"] <= 256
            and c["prompt"] + plan["max_tokens"] <= c["target"]
            and c["encoder"] == (plan["short_window"].get("rows") if "short_window" in plan else 1500)
            and ("short_window" not in plan or mode == "vector-graph")
            and plan["cache"]["self"][-1] == 64,
            "unsupported decoder context or cache layout")
    cache = plan["cache"]
    row_bytes = 0
    for name, positions in (("self", c["prompt"] + plan["max_tokens"]), ("cross", c["encoder"])):
        layers, sides, width, heads, span, head = cache[name]
        require(layers == plan["graphs"]["decoder_layers"] and sides == 2
                and width == plan.get("batch_size",1) and span == positions and head == 64
                and heads * head == plan["graphs"]["encoder_output"][-1], "invalid decoder KV plan")
        row_bytes += 2 * layers * sides * heads * span * head
    extra = {}
    if mode in CROSS_MODES:
        extra["cross_kernel"] = cross_attention.KERNEL
    if mode in PACKED_MODES:
        hidden = plan["graphs"]["encoder_output"][-1]
        extra.update(self_kernel=incremental.KERNEL, self_mask=incremental.LAYOUT,
                     self_projection_bytes=6*hidden*(hidden+1)*plan["graphs"]["decoder_layers"])
    if mode == "vector-graph":
        from .vector_decoder import specification as vector_spec
        extra.update(vector_spec(plan))
    if mode in MASK_MODES:
        extra["token_mask"] = TOKEN_MASK
    return dict(mode=mode, write="index_copy" if mode=="vector-graph" else "scatter",
                kv_bytes_per_row=row_bytes, step_tokens=1,
                cross_update="each_prefill", self_reset="each_prefill", disk_replay=False, **extra)


def bind(plan, mode):
    if mode is None:
        require("short_window" not in plan, "short-graph requires vector-graph decoding")
        return
    plan["decoder_trial"] = specification(plan, mode)
    plan["kernels"]["decoder"] = "whisper_fixed_" + mode
    plan["cache"]["allocation"] = "fixed_per_physical_width"
    plan["graphs"].update(incremental_rows=list(range(1, plan.get("batch_size",1)+1)))
    plan["graph_key"] = identity({k:v for k,v in plan.items() if k!="graph_key"})


def claim(ctx, slot):
    plan = ctx.plan
    spec = plan["decoder_trial"]
    require(spec == specification(plan,spec["mode"]) and slot.engine.snapshot["model"] == ctx.key
            and slot.p == plan["context"]["prompt"] and slot.length == slot.p + plan["max_tokens"]
            and 1 <= slot.b <= plan["batch_size"] and slot.a.kv_write == spec["write"]
            and slot.a.decoder_mode == _step_mode(spec) and slot.engine.model.training is False
            and len(slot.cache.self_attention_cache.layers) == ctx.geom.decoder_layers
            and len(slot.cache.cross_attention_cache.layers) == ctx.geom.decoder_layers,
            "wrong fixed decoder owner or cache")
    slot.model_key = ctx._graph_owners.claim(ctx.cache_key, slot.cache)


def _check_planes(ctx, slot):
    ctx._graph_owners.verify(ctx.cache_key, slot.cache, slot.model_key)
    for kind, store in (("self",slot.cache.self_attention_cache),("cross",slot.cache.cross_attention_cache)):
        shape = [slot.b, *ctx.plan["cache"][kind][3:]]
        for layer in store.layers:
            for t in (layer.keys,layer.values):
                require(list(t.shape) == shape and t.dtype == slot.engine.dtype and t.device == slot.device,
                        "wrong fixed KV layout")
    require(slot.kv_ptrs == slot.addresses(), "fixed KV moved")


def step_type(capture_prefix=False, *, incremental_cross=False, packed=None, token_mask=False):
    # Reuse the shipped, pinned implementation. The existing direct graph family
    # still owns its own captures and is never selected through this interface.
    from _full157.decoder_opt import FixedStep

    class Step(FixedStep):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if token_mask:
                require(incremental_cross and packed is not None and self.device.type == "npu",
                        "token suppression mask requires a dedicated packed NPU graph")
                # Per owner and physical width. Frozen during graph capture. First-token
                # exclusions remain on the existing prefill path, never in this vector.
                self.token_mask = self.t.zeros((1, self.proj.weight.shape[0]),
                                               dtype=self.t.bool, device=self.device)
                self.token_mask.index_fill_(1, self.suppress, True)
                self.stats["mask_dispatches"] = 0

        def choose(self, scores, first=False):
            if first or not token_mask:
                return super().choose(scores, first)
            require(scores.shape == (self.b, self.token_mask.shape[1])
                    and scores.device == self.device, "unexpected score geometry for token suppression")
            scores.masked_fill_(self.token_mask, float("-inf"))
            nxt = self.t.where(self.done, self.eos, scores.argmax(dim=1))
            self.done.logical_or_(nxt == self.eos)
            self.input.copy_(nxt[:, None])
            self.stats["mask_dispatches"] += 1
            return nxt

        def prefill(self, hs, prompts):
            if not capture_prefix:
                return super().prefill(hs, prompts)
            ids = self.t.tensor(prompts, device="cpu", dtype=self.t.long)
            require(tuple(ids.shape)==(self.b,self.p) and self.device.type=="npu",
                    "invalid graph prefix shape or device")
            if not hasattr(self,"pg"):
                self._capture_prefix(hs, ids)
            else:
                require(self.prefix_ptrs == (self.penc.data_ptr(),self.pids.data_ptr())
                        and self.addresses()==self.kv_ptrs, "prefix or KV storage moved")
                self.penc.copy_(hs)
                self.pids.copy_(ids)
            self.phase = "prefill_replay"
            self.pg.replay()
            self.stats["prefill_calls"] += 1
            self.stats["prefix_replays"] += 1
            return self.pscores

        def _capture_prefix(self, hs, ids):
            """Capture tensor work only. Keep inputs and the side stream alive per width."""
            start = perf_counter_ns()
            acc = self.engine.acc
            self.penc = hs.clone(memory_format=self.t.contiguous_format)
            self.pids = ids.to(self.device)
            self.prefix_ptrs = self.penc.data_ptr(),self.pids.data_ptr()
            self.prefill_tensor(self.penc,self.pids)
            expected = self.input.cpu()
            self.pstream = acc.Stream()
            self.pstream.wait_stream(acc.current_stream())
            with acc.stream(self.pstream):
                for _ in range(2):
                    self.prefill_tensor(self.penc,self.pids)
            acc.current_stream().wait_stream(self.pstream)
            self.engine.sync()
            self.pg = acc.NPUGraph()
            self.phase = "prefill_capture"
            with acc.graph(self.pg,stream=self.pstream):
                self.pscores = self.prefill_tensor(self.penc,self.pids)
            self.engine.sync()
            # This validation is startup work. Poison both caches to detect
            # missing writes on this width, then replay once for validation.
            self.input.fill_(-1)
            self.done.fill_(True)
            self.pos.zero_()
            for sub in (self.cache.self_attention_cache,self.cache.cross_attention_cache):
                for layer in sub.layers:
                    layer.keys.fill_(float("nan"))
                    layer.values.fill_(float("nan"))
            self.pg.replay()
            self.engine.sync()
            finite = [self.t.isfinite(v).all()
                      for sub in (self.cache.self_attention_cache,self.cache.cross_attention_cache)
                      for layer in sub.layers for v in (layer.keys,layer.values)]
            require(self.t.equal(expected,self.input.cpu()) and self.pos.item()==self.p
                    and self.addresses()==self.kv_ptrs and bool(self.t.stack(finite).all().item()),
                    "captured prefill changed the first token, position or cache")
            self.stats.update(prefix_captures=1,prefix_checks=1,prefix_replays=0)
            self.stats["capture_ms"] += (perf_counter_ns()-start)/1e6

        def capture_state(self):
            return self.input,self.done,self.pos

        def capture(self):
            if packed is not None:
                require(incremental_cross, "packed step expects incremental cross attention")
                with cross_attention.capture(self), incremental.capture(self, packed):
                    self._capture_step()
            elif incremental_cross:
                with cross_attention.capture(self):
                    self._capture_step()
            else:
                self._capture_step()

        def _capture_step(self):
            """Capture one input-independent step. Never count warmup as a decoded token."""
            start = perf_counter_ns()
            acc = self.engine.acc
            require(self.device.type == "npu" and self.graph is None and self.kv_ptrs,
                    "capture requires prefilled 910B3 KV")
            self.phase = "capture"
            graph = acc.NPUGraph()
            self.stream = acc.Stream()
            state = self.capture_state()
            seed = [v.clone() for v in state]

            def restore():
                # Rehearsal writes only the current slot. The real step replaces
                # that slot before any attention read. No prefill row is touched.
                for tensor, value in zip(state,seed,strict=True):
                    tensor.copy_(value)

            self.stream.wait_stream(acc.current_stream())
            with acc.stream(self.stream):
                for _ in range(3):
                    restore()
                    self.step()
                restore()
            acc.current_stream().wait_stream(self.stream)
            self.engine.sync()
            with acc.graph(graph,stream=self.stream):
                self.step()
            self.engine.sync()
            restore()
            self.engine.sync()
            self.graph = graph
            self.stats["captures"] += 1
            self.stats["capture_ms"] += (perf_counter_ns()-start)/1e6

    return Step


class Bank:
    """One model, one thread, one live request batch. No sharing between widths."""
    def __init__(self, ctx, engine):
        self.ctx, self.engine = ctx, engine
        self.scope = ctx.cache_key
        self.thread = get_ident()
        self.spec = ctx.plan["decoder_trial"]
        self.slots = {}
        self.packed = None
        self.vector = None
        if self.spec["mode"] == "vector-graph":
            from .vector_decoder import Vector
            self.vector = Vector(ctx, engine)
        self.active = False
        self.failed = False
        self.warm = {}

    def __call__(self, hs, prompts):
        engine, plan = self.engine, self.ctx.plan
        b = len(prompts)
        prompt = plan["context"]["prompt"]
        require(not self.active and not self.failed and get_ident() == self.thread
                and self.scope == self.ctx.cache_key and engine.snapshot["model"] == self.ctx.key
                and engine.torch.is_inference_mode_enabled() and not engine.model.training
                and hs.device.type == engine.device and hs.dtype == engine.dtype
                and 1 <= b <= plan["batch_size"] and list(hs.shape) == [b,*plan["graphs"]["encoder_output"][1:]]
                and all(len(p)==prompt for p in prompts), "unexpected fixed decoder input or owner")
        self.active = True
        try:
            if b not in self.slots:
                if engine.device == "npu":
                    check_reserve(engine.acc,b,self.spec["kv_bytes_per_row"]*b+(512<<20))
                mode = self.spec["mode"]
                if mode in PACKED_MODES and self.packed is None:
                    size = self.spec["self_projection_bytes"]
                    check_reserve(engine.acc, b, size + self.spec["kv_bytes_per_row"]*b + (512 << 20))
                    self.packed = incremental.projections(engine, plan["graphs"]["encoder_output"][-1], size)
                step = step_type(mode in PREFIX_MODES, incremental_cross=mode in CROSS_MODES,
                                 packed=self.packed, token_mask=mode in MASK_MODES)
                if self.vector is not None:
                    step = self.vector.step_type(step, self.packed)
                self.slots[b] = step(engine,hs,prompt)
            slot = self.slots[b]
            self.ctx._graph_owners.verify(self.scope,slot.cache,slot.model_key)
            before = slot.stats["steps"]
            rows = slot.run(hs,prompts)
            steps = 1 + slot.stats["steps"] - before
            k = engine.args.check_every
            engine._eos_work = (k,steps,steps//k)
            _check_planes(self.ctx,slot)
            verify_planes([a for s in self.slots.values() for a in s.kv_ptrs],
                          self.ctx.geom.kv_planes,len(self.slots))
            return rows
        except BaseException:
            self.failed = True
            raise
        finally:
            self.active = False

    def mark_warm(self):
        require(not self.warm and not self.active and not self.failed, "invalid graph warmup state")
        self.warm = {b:dict(s.stats) for b,s in self.slots.items()}

    def evidence(self):
        fields = ("prefill_calls","steps","captures","replays")
        if self.spec["mode"] in PREFIX_MODES:
            fields += ("prefix_captures","prefix_replays","prefix_checks")
        if self.spec["mode"] in CROSS_MODES:
            fields += ("cross_dispatches",)
        if self.spec["mode"] in PACKED_MODES:
            fields += ("self_dispatches",)
        if self.spec["mode"] in MASK_MODES:
            fields += ("mask_dispatches",)
        if "short_repeat_guard" in self.ctx.plan:
            fields += ("repeat_checks","repeat_masks","repeat_rows")
        slots = {}
        for b,slot in sorted(self.slots.items()):
            init = self.warm.get(b,{})
            live = {k:slot.stats[k]-init.get(k,0) for k in fields}
            slots[str(b)] = dict(live=live,warmup={k:init.get(k,0) for k in fields},
                                 capture_ms=slot.stats["capture_ms"],kv_bytes=slot.stats["kv_bytes"])
        proof = dict(mode=self.spec["mode"],failed=self.failed,slots=slots)
        if self.spec["mode"] in CROSS_MODES:
            proof["cross_kernel"] = self.spec["cross_kernel"]
        if self.spec["mode"] in PACKED_MODES:
            proof.update(self_kernel=self.spec["self_kernel"], self_mask=self.spec["self_mask"],
                         self_projection_bytes=sum(p.nbytes for p in (self.packed or ())))
        if self.spec["mode"] in MASK_MODES:
            proof["token_mask"] = TOKEN_MASK
        return proof


def validate_work(plan, summary):
    spec = plan.get("decoder_trial")
    if spec is None:
        require("fixed_decoder" not in summary, "unplanned fixed decoder")
        return
    import math
    proof = summary.get("fixed_decoder")
    width = plan["batch_size"]
    require(spec == specification(plan,spec["mode"]) and isinstance(proof,dict)
            and proof.get("mode") == spec["mode"] and proof.get("failed") is False
            and ("cross_kernel" in proof) == (spec["mode"] in CROSS_MODES)
            and proof.get("cross_kernel") == spec.get("cross_kernel")
            and type(proof.get("slots")) is dict, "invalid fixed decoder receipt")
    for field in ("self_kernel", "self_mask", "self_projection_bytes", "token_mask"):
        require((field in proof) == (field in spec) and proof.get(field) == spec.get(field)
                and type(proof.get(field)) is type(spec.get(field)), "invalid decoder self attention metadata")
    expected = {str(k):v for k,v in summary["physical_widths"].items()}
    warm = summary.get("warmup",{}).get("physical_widths",{})
    require(set(proof["slots"]) == set(expected) | set(warm), "missing or unexpected decoder slots")
    steps = 0
    for key, item in proof["slots"].items():
        ms = item["capture_ms"]
        require(key in map(str,range(1,width+1)) and type(ms) in (float,int) and math.isfinite(ms) and ms >= 0
                and item["kv_bytes"] == spec["kv_bytes_per_row"]*int(key), "invalid decoder width or memory")
        captures = 0
        for phase, counts in (("warmup",warm),("live",expected)):
            row = item[phase]
            calls = counts.get(key,0)
            require(all(type(row[k]) is int and row[k]>=0 for k in ("prefill_calls","steps","captures","replays"))
                    and row["prefill_calls"] == calls
                    and calls <= row["steps"] <= calls*(plan["max_tokens"]-1)
                    and row["replays"] == (row["steps"] if _step_mode(spec)=="graph" else 0)
                    and row["captures"] == int(_step_mode(spec)=="graph" and calls>0 and not captures),
                    "fixed decoder execution differs from plan")
            fields = {"prefill_calls","steps","captures","replays"}
            if spec["mode"] in PREFIX_MODES:
                extra = {"prefix_captures","prefix_replays","prefix_checks"}
                fields |= extra
                require(all(type(row.get(k)) is int for k in extra)
                        and row["prefix_captures"]==row["prefix_checks"]==row["captures"]
                        and row["prefix_replays"]==calls, "wrong prefill graph receipt")
            if spec["mode"] in CROSS_MODES:
                fields.add("cross_dispatches")
                require(type(row.get("cross_dispatches")) is int
                        and row["cross_dispatches"] == 4*plan["graphs"]["decoder_layers"]*row["captures"],
                        "wrong incremental cross attention capture count")
            if spec["mode"] in PACKED_MODES:
                fields.add("self_dispatches")
                require(type(row.get("self_dispatches")) is int
                        and row["self_dispatches"] == 4*plan["graphs"]["decoder_layers"]*row["captures"],
                        "wrong incremental self attention capture count")
            if spec["mode"] in MASK_MODES:
                fields.add("mask_dispatches")
                require(type(row.get("mask_dispatches")) is int
                        and row["mask_dispatches"] == 4*row["captures"],
                        "wrong masked token selection capture count")
            if "short_repeat_guard" in plan:
                fields.update(("repeat_checks","repeat_masks","repeat_rows"))
                require(spec["mode"]=="vector-graph" and "short_window" in plan
                        and all(type(row.get(k)) is int for k in ("repeat_checks","repeat_masks","repeat_rows"))
                        and 0 <= row["repeat_checks"] <= row["steps"]//4
                        and 0 <= row["repeat_rows"] <= calls*int(key)
                        and row["repeat_rows"] <= row["repeat_masks"] <= row["repeat_checks"]*int(key),
                        "invalid repeated-suffix evidence")
            require(set(row)==fields, "unplanned decoder work")
            captures += row["captures"]
        require((ms>0) == bool(captures), "invalid decoder capture time")
        steps += item["live"]["steps"]
    work = summary["decoder_work"]
    require(steps == work["decoder_steps"]-work["batches"] and work["batches"] == sum(expected.values())
            and work["rows"] == summary["calls"] == sum(int(k)*n for k,n in expected.items()),
            "fixed decoder steps disagree with actual row and token counts")


@contextmanager
def install(ctx, engine):
    spec = ctx.plan.get("decoder_trial")
    if spec is None:
        yield None
        return
    args = engine.args
    require("decode" not in vars(engine) and not hasattr(args,"decoder_mode") and not hasattr(args,"kv_write")
            and not args.no_cache and args.record_eos_work and args.max_tokens == ctx.plan["max_tokens"]
            and spec == specification(ctx.plan,spec["mode"]) and ctx.runtime["transformers"] == "4.57.6",
            "unsupported fixed decoder setup")
    bank = Bank(ctx,engine)
    try:
        args.kv_write, args.decoder_mode = spec["write"],_step_mode(spec)
        engine.decode = bank
        yield bank
        engine.sync()
    finally:
        del engine.decode, args.kv_write, args.decoder_mode
