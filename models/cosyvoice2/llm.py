"""A speech-only Qwen2-0.5B decoder with fixed, session-local grouped KV storage.

Reference semantics: FunAudioLLM/CosyVoice 06becc8 (Apache-2.0). This
implementation never materializes the Qwen text LM head or all hidden layers.
"""
from bisect import bisect_left
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from core.graph import Slots
from core.batching.streams import check_cancelled
from . import SpeechTokenLimit
from .layers import State
from .limits import QWEN_LAYERS, SPEECH_LIMIT

EOS = 6561
FILL = 6563


@dataclass(frozen=True)
class Geometry:
    layers: int = QWEN_LAYERS
    queries: int = 14
    kv: int = 2
    head: int = 64
    hidden: int = 4864
    vocab: int = 151936

    @property
    def dim(self):
        return self.queries * self.head


def sample(logits, history, generator, *, suppress_eos=False):
    """Sample a rank first. Only a tie at the drawn rank needs a vocabulary scan."""
    scores = logits.float().log_softmax(0)
    if suppress_eos:
        scores[EOS] = -torch.inf
    probabilities = scores.softmax(0)
    # Include the first rank crossing 0.8, up to 25. The 26th value
    # exposes any ties that extend past the last eligible rank.
    values, indices = probabilities.topk(26)
    ranked = values.tolist()
    if not math.isfinite(ranked[0]):
        raise RuntimeError("invalid speech logits")
    # The CPU cumulative sum preserves FP32 rounding at the cutoff. Search
    # the small sorted prefix without a tensor compare and reduction.
    count = 1 + bisect_left(values.cumsum(0).tolist(), .8, 0, 24)
    rank = int(values[:count].multinomial(1, replacement=True, generator=generator))
    value = ranked[rank]
    if value == ranked[-1]:
        # The tie may extend outside topk. Only this case needs a full scan.
        tied = (probabilities == value).nonzero().flatten()
        token = int(tied[rank - ranked.index(value)])
    else:
        ids = indices.tolist()
        if value == ranked[rank + 1] or (rank and value == ranked[rank - 1]):
            # Stable descending sort breaks an internal tie by vocabulary ID.
            first = ranked.index(value)
            token = sorted(ids[first:first + ranked.count(value)])[rank - first]
        else:
            token = ids[rank]
    if token in history[-10:]:
        scores[token] = -torch.inf
        token = int(scores.softmax(0).multinomial(1, replacement=True, generator=generator))
    return token


class Cache:
    """Single-use KV storage. Prefills can be left-padded, decoding never moves keys."""
    def __init__(self, owner, shape, capacity, pads, like, *, storage=None):
        if not 1 <= capacity <= 32768 or not pads or min(pads) < 0 or max(pads) >= capacity:
            raise ValueError("bad decode capacity or padding")
        self.capacity = capacity
        self.size = 0
        extent = (shape.layers, 2, len(pads), shape.kv, capacity, shape.head)
        if storage is None:
            storage = like.new_empty(extent)
        elif (storage.ndim != 6 or storage.shape[:4] != extent[:4] or storage.shape[-1] != shape.head
              or storage.shape[-2] < capacity or storage.dtype != like.dtype or storage.device != like.device):
            raise ValueError("incompatible KV allocation")
        self.storage = storage
        self.pads = torch.tensor(pads, device=like.device, dtype=torch.int32) if any(pads) else None
        self.slots = Slots()
        self.binding = self.slots.claim(owner, self.storage)

    def invalidate(self):
        """Release a borrowed graph view, including its registry's strong reference."""
        self.binding = self.storage = None
        self.slots = Slots()

    def prepare(self, owner, x, rotary):
        self.slots.verify(owner, self.storage, self.binding)
        offset = self.size
        end = offset + x.shape[1]
        if x.shape[0] != self.storage.shape[2] or end > self.capacity or end <= offset:
            raise ValueError("KV capacity exceeded or incompatible batch")
        mask = None
        if self.pads is None:
            cos, sin = (v[None, None, offset:end] for v in rotary)
        else:
            ids = torch.arange(offset, end, device=x.device, dtype=torch.int32)
            positions = (ids - self.pads[:, None]).clamp_min(0)
            cos, sin = (F.embedding(positions, v)[:, None] for v in rotary)
        if self.pads is not None or (offset and x.shape[1] > 1):
            keys = torch.arange(end, device=x.device, dtype=torch.int32)
            mask = keys[None, :] <= keys[offset:, None]
            if self.pads is not None:
                mask = mask & (keys >= self.pads[:, None, None])
                # Avoid a fully masked row for padding; no valid token reads these keys.
                if offset == 0:
                    mask = mask | torch.eye(end, dtype=torch.bool, device=x.device)
                mask = mask[:, None]
        return offset, end, cos, sin, mask


def _rotary(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


def _norm(x, weight, fused):
    if fused:
        import torch_npu
        return torch_npu.npu_rms_norm(x, weight, epsilon=1e-6)[0]
    y = x.float()
    return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * weight


class DecoderLayer(nn.Module):
    def __init__(self, state, index, shape, fused):
        super().__init__()
        self.shape, self.fused = shape, fused
        d, kv, hidden = shape.dim, shape.kv * shape.head, shape.hidden
        prefix = f"llm.model.model.layers.{index}"
        self.register_buffer("before", state.take(prefix + ".input_layernorm.weight", (d,)))
        self.register_buffer("after", state.take(prefix + ".post_attention_layernorm.weight", (d,)))
        self.qkv = state.packed(prefix + ".self_attn", d, [("q_proj", d), ("k_proj", kv), ("v_proj", kv)])
        self.out = state.linear(prefix + ".self_attn.o_proj", d, d, False)
        self.ff = state.packed(prefix + ".mlp", d, [("gate_proj", hidden), ("up_proj", hidden)], False)
        self.down = state.linear(prefix + ".mlp.down_proj", hidden, d, False)

    def forward(self, x, cache, args, *, blocked=None, prefill_mask=None):
        start, end, cos, sin, mask = args
        g = self.shape
        b, n, d = x.shape
        joined = self.qkv(_norm(x, self.before, self.fused))
        qk, v = joined.view(b, n, -1, g.head).transpose(1, 2).split((g.queries + g.kv, g.kv), dim=1)
        # Only the optional single-token NPU graph contracts BF16 operations.
        # Prefill and the normal path keep the original multiply/add rounding.
        if blocked is None:
            rotated = _rotary(qk, cos, sin)
        else:
            import torch_npu
            rotated = torch_npu.npu_rotary_mul(qk.contiguous(), cos, sin)
        q, k = rotated.split((g.queries, g.kv), dim=1)
        if isinstance(start, torch.Tensor):
            if x.device.type == "npu":
                import torch_npu
                torch_npu.scatter_update_(cache[0], start, k.contiguous(), -2)
                torch_npu.scatter_update_(cache[1], start, v.contiguous(), -2)
            else:
                index = start.long()[:, None, None, None].expand_as(k)
                cache[0].scatter_(2, index, k)
                cache[1].scatter_(2, index, v)
        else:
            cache[0, :, :, start:end] = k
            cache[1, :, :, start:end] = v
        keys, values = cache[:, :, :, :end].unbind(0)
        if blocked is not None:
            out = torch_npu.npu_fused_infer_attention_score(
                q.contiguous(), keys.contiguous(), values.contiguous(), input_layout="BNSD",
                num_heads=g.queries, num_key_value_heads=g.kv, atten_mask=blocked,
                scale=g.head ** -0.5)[0].reshape(b, 1, d)
        elif n == 1:
            # Collapse queries in each GQA group instead of expanding K and V seven times.
            queries = q.reshape(b, g.kv, g.queries // g.kv, g.head)
            scores = (queries @ keys.transpose(-2, -1)) * (g.head ** -0.5)
            if mask is not None:
                scores = scores.masked_fill(~mask, -torch.inf)
            attn = scores.float().softmax(-1).to(x.dtype) @ values
            out = attn.reshape(b, 1, d)
        else:
            k = keys.repeat_interleave(g.queries // g.kv, 1)
            v = values.repeat_interleave(g.queries // g.kv, 1)
            if prefill_mask is None:
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
            else:
                # Keep attention on the capturing stream, as in the Whisper
                # encoder. CANN uses True to exclude future key positions.
                import torch_npu
                y = torch_npu.npu_fusion_attention(
                    q.contiguous(), k.contiguous(), v.contiguous(), g.queries, "BNSD",
                    scale=g.head ** -0.5, keep_prob=1., atten_mask=prefill_mask,
                    gen_mask_parallel=False, sync=True)[0]
            out = y.transpose(1, 2).reshape(b, n, d)
        if blocked is None:
            x = x + self.out(out)
            normalized = _norm(x, self.after, self.fused)
        else:
            normalized, _, x = torch_npu.npu_add_rms_norm(x, self.out(out), self.after, epsilon=1e-6)
        pair = self.ff(normalized)
        if self.fused:
            import torch_npu
            y = torch_npu.npu_swiglu(pair, dim=-1)
        else:
            gate, value = pair.chunk(2, dim=-1)
            y = F.silu(gate) * value
        return x + self.down(y)


class Qwen(nn.Module):
    def __init__(self, tensors, *, fused=False, shape=Geometry()):
        super().__init__()
        self.owner = object()
        self.geometry = shape
        self.fused = fused
        d = shape.dim
        s = State(tensors)
        self.register_buffer("tasks", s.take("llm_embedding.weight", (2, d)))
        self.text = nn.Embedding.from_pretrained(s.take("llm.model.model.embed_tokens.weight", (shape.vocab, d)))
        # load_state has already verified that the unused text head is tied.
        s.take("llm.model.lm_head.weight", (shape.vocab, d))
        self.speech = nn.Embedding.from_pretrained(s.take("speech_embedding.weight", (EOS + 3, d)))
        self.layers = nn.ModuleList(DecoderLayer(s, i, shape, fused) for i in range(shape.layers))
        self.register_buffer("norm", s.take("llm.model.model.norm.weight", (d,)))
        self.head = s.linear("llm_decoder", d, EOS + 3)
        s.finish()
        inv = 1.0 / (1e6 ** (torch.arange(0, shape.head, 2).float() / shape.head))
        freqs = torch.outer(torch.arange(32768).float(), inv).repeat(1, 2)
        self.register_buffer("cos", freqs.cos())
        self.register_buffer("sin", freqs.sin())

    def cache(self, capacity, pads=(0,)):
        return Cache(self.owner, self.geometry, capacity, pads, self.tasks)

    def _states(self, inputs, cache, prefill_mask=None):
        args = cache.prepare(self.owner, inputs, (self.cos, self.sin))
        for layer, storage in zip(self.layers, cache.storage):
            inputs = (layer(inputs, storage, args) if prefill_mask is None else
                      layer(inputs, storage, args, prefill_mask=prefill_mask))
        cache.size = args[1]
        return inputs

    def forward(self, inputs, cache, *, prefill_mask=None):
        states = self._states(inputs, cache, prefill_mask)
        return self.head(_norm(states[:, -1], self.norm, self.fused))

    @torch.inference_mode()
    def forced_logits(self, text, speech):
        """Cross-lingual diagnostic. Predict every reference token and EOS in one causal pass."""
        data = self.prefix(text, (), speech).unsqueeze(0)
        states = self._states(data, self.cache(data.shape[1]))
        # The task embedding predicts token zero. The last token predicts EOS.
        return self.head(_norm(states[0, -1-len(speech):], self.norm, self.fused))

    def _ids(self, ids):
        return torch.tensor(ids, dtype=torch.int32, device=self.tasks.device)

    def prefix(self, text, prompt, speech):
        tokens = self.text(self._ids([*prompt, *text]))
        prefix = [self.tasks[:1], tokens, self.tasks[1:]]
        if speech:
            prefix.append(self.speech(self._ids(speech)))
        return torch.cat(prefix, 0)

    def prefixes(self, rows):
        if not rows or any(not r[0] for r in rows):
            raise ValueError("empty text batch")
        items = [self.prefix(*r[:3]) for r in rows]
        width = max(map(len, items))
        pads = [width - len(x) for x in items]
        return torch.stack([F.pad(x, (0, 0, pad, 0)) for x, pad in zip(items, pads)]), pads

    @staticmethod
    def advance(scores, history, rng, text_length):
        token = sample(scores, history, rng, suppress_eos=len(history) < 2 * text_length)
        if token >= EOS:
            if not history:
                raise RuntimeError("decoder returned no audio")
            return None
        if len(history) >= text_length * SPEECH_LIMIT:
            raise SpeechTokenLimit("speech token limit reached without EOS")
        history.append(token)
        return token

    @torch.inference_mode()
    def generate(self, rows, *, decoder=None):
        """Yield one token per active row; callers choose when to remove finished rows.

        Rows are (text_ids, prompt_ids, prompt_speech_ids, CPU generator).
        No padded row can borrow another speaker's KV or random stream.
        """
        check_cancelled()
        inputs, pads = self.prefixes(rows)
        capacity = inputs.shape[1] + max(len(row[0]) for row in rows) * SPEECH_LIMIT
        cache = (self.cache(capacity, pads) if decoder is None else decoder.start(self, capacity, pads))
        histories = [[] for _ in rows]
        active = set(range(len(rows)))
        while active:
            check_cancelled()
            if not cache.size or decoder is None:
                scores = self(inputs, cache)
            else:
                scores = decoder.step(self, inputs, cache)
            scores = scores.float().cpu()
            tokens = [None] * len(rows)
            failed = False
            for i in tuple(active):
                try:
                    tokens[i] = self.advance(scores[i], histories[i], rows[i][3], len(rows[i][0]))
                    if tokens[i] is None:
                        active.remove(i)
                except (ValueError, RuntimeError) as exc:
                    # A bad row must not discard its peers' valid audio.
                    active.remove(i)
                    tokens[i] = exc.with_traceback(None)
                    failed = True
            if active or failed:
                yield tokens
            if active:
                inputs = self.speech(self._ids([v if type(v) is int else 0 for v in tokens])).unsqueeze(1)

    @torch.inference_mode()
    def bistream(self, text, prompt, speech, rng, *, decoder=None):
        """Interleave five text / fifteen speech tokens, then close with the task id."""
        cache = None

        def decode(pieces):
            nonlocal cache
            inputs = torch.cat(pieces).unsqueeze(0)
            used = cache.size if cache is not None else 0
            need = used + inputs.shape[1]
            if need > 8192:
                raise ValueError("incremental language model context exhausted")
            if cache is None or need > cache.capacity:
                # Short prompts that use the whole-sentence path allocate
                # nothing here. Grow only at a real text or speech boundary.
                size = max(512, 1 << (need - 1).bit_length())
                fresh = self.cache(size)
                if used:
                    fresh.storage[..., :used, :].copy_(cache.storage[..., :used, :])
                    fresh.size = used
                cache = fresh
            if decoder is not None:
                if cache.size and inputs.shape[1] == 1:
                    return decoder.step(self, inputs, cache)[0]
                return decoder.prefill(self, inputs, cache)[0]
            return self(inputs, cache)[0].float().cpu()

        pending = list(prompt)
        history = []
        pieces = [self.tasks[:1]]
        remaining = list(speech)
        received = []
        budget = 15 - len(speech) % 15
        for token in text:
            pending.append(token)
            received.append(token)
            while remaining and len(pending) >= 5:
                pieces.extend((self.text(self._ids(pending[:5])), self.speech(self._ids(remaining[:15]))))
                del pending[:5], remaining[:15]
            if remaining:
                continue
            if not speech or history:
                if len(pending) < 5:
                    continue
                if history:
                    pieces = []
                pieces.append(self.text(self._ids(pending[:5])))
                del pending[:5]
            # Force the learned fill boundary after the current speech quota.
            for step in range(budget + 1):
                check_cancelled()
                scores = decode(pieces)
                value = FILL if step == budget else sample(scores, history, rng, suppress_eos=True)
                history.append(value)
                if value == FILL:
                    # Upstream retains the input which predicted FILL. A new
                    # text group replaces it. If the stream ends, that input
                    # is replayed before the text tail and task embedding.
                    break
                if value >= EOS:
                    raise RuntimeError("unexpected control in streaming decoder")
                yield value
                pieces = [self.speech.weight[value:value + 1]]
            budget = 15
        if not received:
            raise ValueError("empty text stream")
        if remaining:
            # A short sentence may finish before the prompt has been consumed.
            # No speech has escaped to the caller, so run the ordinary prefix.
            for row in self.generate([(received, prompt, speech, rng)], decoder=decoder):
                if isinstance(row[0], Exception):
                    raise row[0]
                yield row[0]
            return
        if pending:
            pieces.append(self.text(self._ids(pending)))
        pieces.append(self.tasks[1:])
        for _ in range(len(received) * SPEECH_LIMIT):
            check_cancelled()
            scores = decode(pieces)
            value = sample(scores, history, rng)
            if value == EOS:
                return
            if value > EOS:
                raise RuntimeError("unexpected final control in streaming decoder")
            history.append(value)
            yield value
            pieces = [self.speech.weight[value:value + 1]]
        raise RuntimeError("stream did not terminate")
