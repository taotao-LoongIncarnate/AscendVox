"""Batch Canary 2 AED inference with request-local projected keys and values."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .prompt import Prompt


@dataclass(frozen=True)
class Decoded:
    ids: tuple[int, ...]
    stop: str
    decisions: int
    frames: tuple = ()
    durations: tuple = ()

    @property
    def ended(self):
        return self.stop == "eos"


class _Attention(nn.Module):
    def __init__(self, spec):
        super().__init__()
        size = spec.hidden_size
        self.heads = spec.num_heads
        self.width = size // self.heads
        self.scale = self.width ** 0.25
        self.query_net = nn.Linear(size, size)
        self.key_net = nn.Linear(size, size)
        self.value_net = nn.Linear(size, size)
        self.out_projection = nn.Linear(size, size)
        self.packed = None

    def pack(self, *, include_query):
        from models.fastconformer.encoder import pack_linears

        nets = (self.key_net, self.value_net)
        self.packed = pack_linears((self.query_net, *nets) if include_query else nets)
        self.key_net = self.value_net = None
        if include_query:
            self.query_net = None

    def split(self, x):
        return x.view(x.size(0), x.size(1), self.heads, self.width).transpose(1, 2)

    def project(self, x, sdpa):
        query = None
        if self.packed is None:
            key, value = self.key_net(x), self.value_net(x)
        elif self.query_net is None:
            query, key, value = self.packed(x).chunk(3, dim=-1)
        else:
            key, value = self.packed(x).chunk(2, dim=-1)
            # Cross K/V live for the entire request. A V view would retain
            # the packed K as well as the scaled K. Even a one-frame view
            # can already be contiguous, so force V to own its storage.
            if not sdpa:
                return None, (self.split(key).contiguous() / self.scale,
                              self.split(value).clone(memory_format=torch.contiguous_format))
        key = self.split(key)
        return query, ((key if sdpa else key / self.scale), self.split(value))

    def forward(self, x, kv, mask, sdpa, query=None):
        key, value = kv
        query = self.split(self.query_net(x) if query is None else query)
        if sdpa:
            result = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
        else:
            # NeMo scales Q and K separately before multiplication, including in fp16.
            scores = torch.matmul(query / self.scale, key.transpose(-1, -2))
            if mask is not None:
                scores = scores + mask
            result = torch.matmul(scores.softmax(-1), value)
        return self.out_projection(result.transpose(1, 2).reshape_as(x))


class _Block(nn.Module):
    def __init__(self, spec):
        super().__init__()
        size = spec.hidden_size
        self.layer_norm_1 = nn.LayerNorm(size)
        self.first_sub_layer = _Attention(spec)
        self.layer_norm_2 = nn.LayerNorm(size)
        self.second_sub_layer = _Attention(spec)
        self.layer_norm_3 = nn.LayerNorm(size)
        self.third_sub_layer = nn.Module()
        self.third_sub_layer.dense_in = nn.Linear(size, spec.inner_size)
        self.third_sub_layer.dense_out = nn.Linear(spec.inner_size, size)

    def forward(self, x, step, cache, memory, causal, padding, sdpa):
        norm = self.layer_norm_1(x)
        end = step + x.shape[1]
        query, projected = self.first_sub_layer.project(norm, sdpa)
        for target, source in zip(cache, projected):
            target[:, :, step:end].copy_(source)
        prefix = tuple(kv[:, :, :end] for kv in cache)
        x = x + self.first_sub_layer(norm, prefix, causal, sdpa, query)
        x = x + self.second_sub_layer(self.layer_norm_2(x), memory, padding, sdpa)
        ff = self.third_sub_layer
        return x + ff.dense_out(F.relu(ff.dense_in(self.layer_norm_3(x))))


def _check_tied(module, state, prefix, *unused):
    # A regular strict load still silently overwrites the first occurrence of a tied weight.
    embed = state.get(prefix + "transf_decoder._embedding.token_embedding.weight")
    head = state.get(prefix + "log_softmax.mlp.layer0.weight")
    if embed is not None and head is not None:
        if (embed.dtype != head.dtype or embed.shape != head.shape or not (embed.is_set_to(head)
                or torch.equal(embed.contiguous().view(torch.uint8), head.contiguous().view(torch.uint8)))):
            raise ValueError("Canary output and embedding weights disagree")


def _retie(module, incompatible_keys):
    # assign=True on a meta-built model can install distinct Parameters.
    module.log_softmax.mlp.layer0.weight = module.transf_decoder._embedding.token_embedding.weight


class Decoder(nn.Module):
    """Use native NeMo parameter paths. No KV storage survives a call."""

    def __init__(self, spec, *, codec=None):
        super().__init__()
        self.spec = spec
        if codec is not None and codec.spec != spec:
            raise ValueError("Canary tokenizer and decoder configurations disagree")
        self.tokenizer = codec.tokenizer if codec is not None else None
        size = spec.hidden_size
        self.encoder_decoder_proj = (nn.Identity() if spec.encoder_size == size
                                     else nn.Linear(spec.encoder_size, size))
        self.transf_decoder = nn.Module()
        emb = self.transf_decoder._embedding = nn.Module()
        emb.token_embedding = nn.Embedding(spec.vocab_size, size)
        emb.position_embedding = nn.Module()
        # The source checkpoint supplies the positional table, including its scale.
        emb.position_embedding.register_buffer("pos_enc", torch.zeros(spec.max_sequence_length, size))
        emb.layer_norm = nn.LayerNorm(size)
        stack = self.transf_decoder._decoder = nn.Module()
        stack.layers = nn.ModuleList(_Block(spec) for _ in range(spec.num_layers))
        stack.final_layer_norm = nn.LayerNorm(size)
        self.log_softmax = nn.Module()
        self.log_softmax.mlp = nn.Module()
        self.log_softmax.mlp.layer0 = nn.Linear(size, spec.vocab_size)
        _retie(self, None)
        self.register_load_state_dict_pre_hook(_check_tied)
        self.register_load_state_dict_post_hook(_retie)
        self.packed = False

    @torch.no_grad()
    def pack_projections(self):
        """Pack self Q/K/V and cross K/V once, after strict checkpoint validation."""
        if self.packed:
            return
        if self.packed is None or any(p.is_meta for p in self.parameters()):
            raise ValueError("pack a fully materialized Canary model")
        # A partially packed model must never run under an eager receipt.
        self.packed = None
        for layer in self.transf_decoder._decoder.layers:
            layer.first_sub_layer.pack(include_query=True)
            layer.second_sub_layer.pack(include_query=False)
        self.packed = True

    def _apply(self, fn, recurse=True):
        # Device conversion may replace Parameters. Move the vocabulary matrix
        # once, then restore both references, including after a failed transfer.
        self.log_softmax.mlp.layer0.weight = None
        try:
            return super()._apply(fn, recurse=recurse)
        finally:
            _retie(self, None)

    def _budget(self, frames, prefix, max_new_tokens):
        spec = self.spec
        limit = spec.max_sequence_length
        if spec.max_generation_delta >= 0:
            limit = min(limit, frames + spec.max_generation_delta)
        # NeMo beam emits an initial candidate before entering its generation loop.
        decisions = limit - prefix + int(spec.search == "beam")
        if max_new_tokens is not None:
            if type(max_new_tokens) is not int or max_new_tokens < 1:
                raise ValueError("expected a positive integer max_new_tokens")
            decisions = min(decisions, max_new_tokens)
        if decisions < 1:
            raise ValueError("Canary prompt leaves no generation budget")
        return decisions

    def _inputs(self, encoded, lengths, prompts):
        if (not isinstance(encoded, torch.Tensor) or encoded.ndim != 3 or encoded.size(-1) != self.spec.encoder_size
                or not encoded.size(0) or len(prompts) != encoded.size(0)):
            raise ValueError("expected one Canary prompt per [batch, frames, channels] row")
        weight = self.transf_decoder._embedding.token_embedding.weight
        if encoded.dtype != weight.dtype or encoded.device != weight.device:
            raise ValueError("Canary features and decoder must have the same precision and device")
        lengths = torch.as_tensor(lengths, device=encoded.device)
        if (lengths.shape != (len(prompts),) or lengths.dtype not in (torch.int32, torch.int64)
                or bool(((lengths < 1) | (lengths > encoded.size(1))).any())):
            raise ValueError("invalid Canary encoded lengths")
        if any(not isinstance(p, Prompt) for p in prompts):
            raise ValueError("build Canary prompts with the checkpoint's PromptCodec")
        first = prompts[0]
        if self.tokenizer is not None and self.tokenizer != first.tokenizer:
            raise ValueError("Canary prompt belongs to another tokenizer")
        for prompt in prompts:
            if ((prompt.tokenizer, prompt.eos, prompt.pad, prompt.vocab_size)
                    != (first.tokenizer, first.eos, first.pad, first.vocab_size)
                    or (prompt.vocab_size + 7) // 8 * 8 != self.spec.vocab_size
                    or not prompt.ids or len(prompt.ids) != len(first.ids)
                    or prompt.pad == prompt.eos or prompt.pad in prompt.ids or prompt.eos in prompt.ids
                    or any(type(v) is not int or v < 0 or v >= prompt.vocab_size
                           for v in (*prompt.ids, prompt.eos, prompt.pad))):
                raise ValueError("incompatible Canary prompt IDs or mixed prompt lengths")
        ids = torch.tensor([p.ids for p in prompts], dtype=torch.long, device=encoded.device)
        valid = torch.arange(encoded.size(1), device=encoded.device)[None, :] < lengths[:, None]
        return ids, (~valid)[:, None, None, :].to(encoded.dtype) * -10000.0

    @torch.inference_mode()
    def forward(self, encoded, lengths, *, prompts, strategy="auto", max_new_tokens=None, poll_interval=None):
        """Decode a batch. Check completion together, preserving each row's actual stop."""
        if strategy not in ("auto", "eager", "sdpa", "packed"):
            raise ValueError("unknown Canary attention strategy")
        if self.packed != (strategy == "packed"):
            raise ValueError("Canary decoder strategy does not match packed projections")
        ids, padding = self._inputs(encoded, lengths, prompts)
        if poll_interval is None:
            poll_interval = 4 if encoded.device.type == "npu" else 1
        if type(poll_interval) is not int or poll_interval < 1:
            raise ValueError("expected a positive integer poll_interval")
        sdpa = strategy == "sdpa"
        control = prompts[0]
        batch, prefix = ids.shape
        decisions = self._budget(encoded.size(1), prefix, max_new_tokens)
        spec = self.spec
        beam = spec.search == "beam"
        emb = self.transf_decoder._embedding
        stack = self.transf_decoder._decoder
        # Unused encoder tails may come from a reused workspace. An additive
        # attention mask alone cannot keep a NaN there out of a matmul.
        encoded = self.encoder_decoder_proj(encoded.masked_fill((padding[:, 0, 0] < 0).unsqueeze(2), 0))
        memory = [layer.second_sub_layer.project(encoded, sdpa)[1] for layer in stack.layers]
        shape = (batch, spec.num_heads, prefix + decisions - 1, spec.hidden_size // spec.num_heads)
        caches = [(encoded.new_empty(shape), encoded.new_empty(shape)) for _ in stack.layers]
        causal = encoded.new_full((prefix, prefix), -10000.0).triu(1)
        done = torch.zeros(batch, dtype=torch.bool, device=encoded.device)
        chosen = []
        offset = polls = 0
        for step in range(decisions):
            pos = emb.position_embedding.pos_enc[offset:offset + ids.size(1)]
            x = emb.layer_norm(emb.token_embedding(ids) + pos)
            for layer, cache, kv in zip(stack.layers, caches, memory):
                x = layer(x, offset, cache, kv, causal, padding, sdpa)
            offset += ids.size(1)
            logits = self.log_softmax.mlp.layer0(stack.final_layer_norm(x[:, -1]))
            if beam:
                score, token = logits.log_softmax(-1).topk(1, dim=-1)
                score, token = score[:, 0], token[:, 0]
            else:
                score, token = logits.max(dim=-1)
            token = torch.where(done, control.pad, token)
            chosen.append(token.masked_fill(~done & ~score.isfinite(), -1))
            ids = token[:, None]
            # For one query every cached position is in the past. NeMo's one-column
            # additive mask for PAD is broadcast across all cached keys.
            causal = (ids == control.pad)[:, None, None, :].to(encoded.dtype) * -10000.0
            if beam and step == 0:
                continue
            stop = token == control.eos
            if beam:
                stop |= token == control.pad
            done |= stop
            if (step + 1) % poll_interval == 0 and step + 1 < decisions:
                polls += 1
                if bool(done.all()):
                    break
        rows = [_finish(row, control, beam) for row in torch.stack(chosen, dim=1).tolist()]
        counts = {
            "canary_steps": len(chosen), "canary_polls": polls,
            "canary_extra_row_steps": batch * len(chosen) - sum(row.decisions for row in rows),
            "canary_cross_kv": spec.num_layers, "canary_self_kv": spec.num_layers * len(chosen),
            "canary_sdpa" if sdpa else "canary_eager": 2 * spec.num_layers * len(chosen),
            "canary_eos": sum(row.ended for row in rows),
            "canary_pad": sum(row.stop == "pad" for row in rows),
            "canary_length": sum(row.stop == "length" for row in rows),
        }
        if self.packed:
            counts.update(canary_packed_qkv=spec.num_layers * len(chosen), canary_packed_kv=spec.num_layers,
                          canary_cross_kv_head_major=spec.num_layers)
        return rows, None, counts


def _finish(row, control, beam):
    stop = "length"
    for decisions, token in enumerate(row, 1):
        if not 0 <= token < control.vocab_size:
            raise ValueError("nonfinite Canary score or padded vocabulary prediction")
        if beam and decisions == 1:
            continue
        if token == control.eos or (beam and token == control.pad):
            stop = "eos" if token == control.eos else "pad"
            break
    ids = row[:decisions]
    # NeMo strips only a trailing run, retaining any interior control IDs for inspection.
    while ids and ids[-1] in (control.eos, control.pad):
        ids.pop()
    return Decoded(tuple(ids), stop, decisions)
