"""Single-token Whisper decoder using prefix-only Ascend C self attention."""
from __future__ import annotations

from contextlib import ExitStack

from kernels import vector_attention
from . import cross_attention, short_window
from .shape import require


def specification(plan):
    short = "short_window" in plan
    if short:
        short_window.check_short_window(plan)
    rows = plan["short_window"]["rows"] if short else 1500
    require(plan["cache"]["self"][-2] in range(16,273) and plan["cache"]["self"][3] in range(1,33)
            and plan["graphs"]["encoder_output"][1] == rows
            and (not short or plan.get("encoder_trial", {}).get("rows") == rows)
            and plan.get("encoder_trial", {}).get("format_request") == "allow_internal_format=False"
            and (plan["encoder_trial"]["mode"] == "short-graph") == short,
            "vector-graph needs ND encoder attention and matching physical cache rows")
    return dict(self_kernel=vector_attention.SELF, self_mask=vector_attention.MASK,
                cross_kernel=vector_attention.cross_kernel(rows) if short else cross_attention.KERNEL)


# Optional short-speech rescue for a contiguous repeated suffix. Apply the
# normal model scores to the remaining token IDs. Never mark a row done
# without a real EOS, and never ban a token in another request.
def repeating_next(seq):
    """Return the continuation of a repeated cycle, or None for ordinary speech."""
    if len(seq) >= 20:
        for period in range(1, min(8, len(seq)//4)+1):
            repetitions = max(4, (8+period-1)//period)
            if seq[-period*repetitions:] == seq[-period:]*repetitions:
                return seq[-period]
    return None


def guarded_run(slot, hs, prompts, *, guard=True, observe=None):
    require(slot.a.decoder_mode == "graph" and slot.a.check_every in (1,2,4,8,16),
            "repeat control requires a supported graph and EOS interval")
    slot.prefill(hs, prompts)
    start = slot.p - 1
    eos = slot.engine.eos
    count = 1
    touched = set()
    while True:
        if observe is not None and count == 8:
            # Exactly the populated [steps, width] slice. This replaces one existing host check.
            host = slot.tokens[start:start+count].cpu().tolist()
            rows = tuple(zip(*host))
            require(len(rows)==len(prompts), "wrong step snapshot width")
            if all(eos in row for row in rows):
                break
            observe(rows, prompts, eos)
        elif count % slot.a.check_every == 0 and bool(slot.done.all().item()):
            break
        if count >= slot.a.max_tokens:
            break
        if slot.graph is None:
            slot.capture()
        changes = []
        if guard and count >= 20 and count % 4 == 0:
            tokens = slot.tokens[start:start+count].T.contiguous().cpu().tolist()
            slot.stats["repeat_checks"] += 1
            for index,row in enumerate(tokens):
                if eos in row:
                    continue
                banned = repeating_next(row)
                if banned is not None:
                    # Any previously emitted ordinary token was allowed by the
                    # static suppression mask. EOS and special tokens are excluded.
                    require(banned != eos and 0 <= banned < slot.token_mask.shape[1], "bad repeat mask")
                    slot.token_mask[index, banned].fill_(True)
                    changes.append((index,banned))
                    touched.add(index)
            slot.stats["repeat_masks"] += len(changes)
        slot.phase = "replay"
        slot.graph.replay()
        slot.stats["replays"] += 1
        slot.stats["steps"] += 1
        count += 1
        for index,token in changes:
            # Same stream as graph replay. Restore before the next step or row.
            slot.token_mask[index, token].fill_(False)
    if guard:
        slot.stats["repeat_rows"] += len(touched)
    slot.phase = "readback"
    rows = slot.tokens[start:start+count].T.contiguous().cpu().tolist()
    return [(r[:r.index(eos)], True) if eos in r else (r, False) for r in rows]


class Vector:
    """The compiled module, graph inputs and per-layer packed projections share an owner."""

    def __init__(self, ctx, engine, *, ops=None):
        self.frames = ctx.plan["context"]["encoder"]
        cross_rows = self.frames if "short_window" in ctx.plan else short_window.FRAMES
        if ops is None:
            import torch_npu
            ops = vector_attention.VectorAttention(
                engine.torch, ctx.run, get_npu_format=torch_npu.get_npu_format, cross_rows=cross_rows)
        require(ops.cross_rows == cross_rows, "vector kernel and encoder width differ")
        self.ops = ops
        self.observe = None
        self.guard = "short_repeat_guard" in ctx.plan
        require(not self.guard or ("short_window" in ctx.plan
                and ctx.plan["short_repeat_guard"] == short_window.REPEAT_GUARD),
                "repetition control requires short acoustic geometry")
        self.prior = self.bias = None
        if "short_window" in ctx.plan:
            _, mass = short_window.short_tensors(engine.torch, ctx.plan)
            self.prior = mass.to(engine.device).view(1,1,1,-1)
            self.bias = self.prior.flatten().float().contiguous()

    def prefill_bias(self, module, args, kwargs):
        require(kwargs.get("attention_mask") is None
                and kwargs["key_value_states"].shape[1] == self.frames,
                "weighted prefix requires the compressed encoder")
        kwargs["attention_mask"] = self.prior
        return args, kwargs

    def step_type(self, base, packed):
        vector = self

        class VectorStep(base):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                if vector.guard:
                    self.token_mask = self.token_mask.expand(self.b,-1).clone().contiguous()
                    self.stats.update(repeat_checks=0, repeat_masks=0, repeat_rows=0)

            def run(self, hs, prompts, *, max_steps=None):
                if vector.guard or vector.observe is not None:
                    require(max_steps is None, "observed decoder requires the full token budget")
                    return guarded_run(self, hs, prompts, guard=vector.guard, observe=vector.observe)
                return super().run(hs, prompts, max_steps=max_steps)

            def _capture_prefix(self, hs, ids):
                # Only prefill executes HF cross attention. The single-token
                # kernel applies the same prior inside its own reduction.
                with ExitStack() as stack:
                    if vector.prior is not None:
                        for layer in self.decoder.layers:
                            hook = layer.encoder_attn.register_forward_pre_hook(vector.prefill_bias, with_kwargs=True)
                            stack.callback(hook.remove)
                    super()._capture_prefix(hs, ids)

            def capture(self):
                self.stats.update(self_dispatches=0, cross_dispatches=0)
                self._capture_step()
                require(self.stats["self_dispatches"] == self.stats["cross_dispatches"] == 4*len(packed),
                        "incomplete vector attention capture")

            def step(self):
                scores = vector.token(self, packed)
                nxt = self.choose(scores)
                self.tokens.index_copy_(0, self.pos, nxt[None])
                self.pos.add_(1)
                return scores

        return VectorStep

    def token(self, slot, packed):
        """Only warmup and capture call Python here. All addresses are static on replay."""
        import torch_npu as tn
        d, b = slot.decoder, slot.b
        h = d.layers[0].self_attn.num_heads
        dim = h * 64
        require(slot.input.shape == (b,1) and slot.kv_ptrs == slot.addresses()
                and slot.t.is_inference_mode_enabled() and not d.training,
                "vector step requires an unchanged, prefilled KV owner")

        def pair(z, value, norm):
            out = tn.npu_add_layer_norm(z, value, norm.weight, norm.bias, epsilon=norm.eps, additional_output=True)
            return out[3], out[0]

        z = d.embed_tokens.weight.index_select(0, slot.input.flatten()).view(b,1,dim)
        z = z + d.embed_positions.weight.index_select(0, slot.pos).view(1,1,dim)
        x = d.layers[0].self_attn_layer_norm(z)
        for i, (layer, proj) in enumerate(zip(d.layers, packed, strict=True)):
            sa, ca = layer.self_attn, layer.encoder_attn
            sk = slot.cache.self_attention_cache.layers[i]
            ck = slot.cache.cross_attention_cache.layers[i]
            require(sk.keys.shape == (b,h,slot.length,64) and ck.keys.shape == (b,h,self.frames,64)
                    and sa.scaling == ca.scaling == .125 and sa.num_heads == ca.num_heads == h
                    and slot.cache.is_updated[i], "invalid vector decoder geometry or uninitialized cross cache")
            a = self.ops.self_attention(proj.affine(sa, x), sk, slot.pos)
            slot.stats["self_dispatches"] += 1
            z, x = pair(z, sa.out_proj(a), layer.encoder_attn_layer_norm)
            q = ca.q_proj(x)
            if self.bias is not None:
                value = self.ops.cross_attention(q, ck, self.bias)
            else:
                value = tn.npu_incre_flash_attention(
                    (q*ca.scaling).view(b,h,1,64), ck.keys, ck.values, atten_mask=None,
                    num_heads=h, scale_value=1., input_layout="BNSD", inner_precise=0).view(b,1,dim)
            slot.stats["cross_dispatches"] += 1
            z, x = pair(z, ca.out_proj(value), layer.final_layer_norm)
            after = d.layers[i+1].self_attn_layer_norm if i+1 < len(d.layers) else d.layer_norm
            z, x = pair(z, layer.fc2(layer.activation_fn(layer.fc1(x))), after)
        return slot.project(x)
