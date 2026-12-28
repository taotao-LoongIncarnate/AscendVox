"""FastConformer inference with relative attention and explicit stream caches.

The unspecialized module tree follows the public NeMo state_dict names.
Packing and folding happen *after* complete shape/key verification.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class EncoderSpec:
    features: int
    channels: int
    factor: int
    width: int
    heads: int
    layers: int
    expansion: int
    kernel: int
    bias: bool
    scale: bool
    causal: bool
    layer_norm: bool
    contexts: tuple[tuple[int, int], ...]
    unified_offline: bool = False
    global_first: bool = False

    @classmethod
    def read(cls, cfg):
        e = cfg["encoder"]
        local = e["self_attention_model"] == "rel_pos_local_attn"
        if (not e.get("_target_", "").endswith(".ConformerEncoder") or e["subsampling"] != "dw_striding"
                or e["self_attention_model"] not in ("rel_pos", "rel_pos_local_attn") or not e.get("untie_biases", True)
                or e.get("feat_out", -1) not in (-1, e["d_model"]) or e.get("reduction") is not None
                or any(e.get(k) is not None for k in ("feed_forward", "conv", "norm", "self_attn"))
                or e.get("conv_norm_type", "batch_norm") not in ("batch_norm", "layer_norm")):
            raise ValueError("expected a standard dw_striding relative-position FastConformer")
        dims = [e[k] for k in ("feat_in", "subsampling_conv_channels", "subsampling_factor", "d_model",
                               "n_heads", "n_layers", "ff_expansion_factor", "conv_kernel_size")]
        if any(type(n) is not int or not 0 < n <= 32768 for n in dims):
            raise ValueError("invalid encoder dimension")
        freq, channels, factor, width, heads, layers, expansion, kernel = dims
        if (width % heads or width % 2 or factor not in (2, 4, 8, 16) or kernel % 2 != 1
                or kernel < 3 or layers > 256):
            raise ValueError("unsupported head, convolution or subsampling geometry")
        contexts = e.get("att_context_size", [-1, -1])
        causal = e.get("causal_downsampling", False)
        flags = [e.get("use_bias", True), e.get("xscaling", True), causal]
        if any(type(b) is not bool for b in flags):
            raise ValueError("invalid encoder flags")
        unified = e.get("att_context_style") == "chunked_limited_with_rc"
        global_first = False
        if local:
            count, spacing = e.get("global_tokens", 0), e.get("global_tokens_spacing", 1)
            if (causal or unified or type(count) is not int or count not in (0, 1)
                    or type(spacing) is not int or spacing < 1 or e.get("global_attn_separate", False) is not False
                    or not isinstance(contexts, list) or len(contexts) != 2
                    or type(contexts[0]) is not int or contexts[0] <= 0 or contexts[0] != contexts[1]):
                raise ValueError("local attention needs a symmetric window and at most one shared global token")
            global_first = count == 1
        if causal:
            if (e.get("att_context_style") != "chunked_limited" or e.get("conv_context_size") != "causal"
                    or not contexts):
                raise ValueError("causal encoders require a chunked attention schedule")
            if type(contexts[0]) is int:
                contexts = [contexts]
            for left, right in contexts:
                if (type(left) is not int or type(right) is not int or left < 0 or right < 0
                        or left % (right + 1)):
                    raise ValueError("stream context must contain whole, bounded chunks")
        else:
            if (not isinstance(contexts, list) or len(contexts) != 2
                    or any(type(value) is not int or value < -1 for value in contexts)
                    or e.get("conv_context_size") not in (None, [kernel // 2] * 2)):
                raise ValueError("expected offline attention bounds and symmetric convolution")
            if unified:
                # NeMo selects the all-visible (-1, -1, -1) mode for offline
                # evaluation. The training chunk choices are not stream caches.
                chunks = e.get("att_chunk_context_size")
                if (contexts != [-1, -1] or e.get("conv_context_style") not in ("regular", "dcc")
                        or not isinstance(chunks, list) or len(chunks) != 3
                        or any(not isinstance(options, list) or not options or
                               any(type(n) is not int or n < int(i == 1) for n in options)
                               for i, options in enumerate(chunks))):
                    raise ValueError("unsupported unified offline context")
            elif (e.get("att_context_style", "regular") != "regular"
                  or e.get("conv_context_style", "regular") != "regular"
                  or e.get("att_chunk_context_size") is not None):
                raise ValueError("unsupported offline attention or convolution style")
            contexts = [contexts]
        return cls(*dims, *flags, e.get("conv_norm_type") == "layer_norm", tuple(map(tuple, contexts)),
                   unified, global_first)

    def reduced(self, length):
        for _ in range(self.factor.bit_length() - 1):
            length = length // 2 + 1 if self.causal else (length + 1) // 2
        return length


class Subsampling(nn.Module):
    """Stride with a valid-frame mask after every reduction, including partial rows."""
    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        c = spec.channels
        layers = []
        for step in range(spec.factor.bit_length() - 1):
            channels = c if step else 1
            layers.append(nn.Conv2d(channels, c, 3, stride=2, padding=0 if spec.causal else 1, groups=channels))
            if step:
                layers.append(nn.Conv2d(c, c, 1))
            layers.append(nn.ReLU())
        self.conv = nn.Sequential(*layers)
        self.out = nn.Linear(c * spec.reduced(spec.features), spec.width)

    def forward(self, x, lengths):
        x = x[:, None]
        valid = torch.arange(x.size(2), device=x.device)[None, :] < lengths[:, None]
        x = x.masked_fill(~valid[:, None, :, None], 0.)
        for layer in self.conv:
            if isinstance(layer, nn.Conv2d) and layer.stride[0] == 2:
                if self.spec.causal:
                    x = F.pad(x, (2, 1, 2, 1))
                    lengths = lengths // 2 + 1
                else:
                    lengths = (lengths + 1) // 2
                x = layer(x)
                valid = torch.arange(x.size(2), device=x.device)[None, :] < lengths[:, None]
            else:
                x = layer(x)
            if isinstance(layer, nn.Conv2d):
                x = x.masked_fill(~valid[:, None, :, None], 0.)
        return self.out(x.transpose(1, 2).flatten(2)), lengths


class FeedForward(nn.Module):
    def __init__(self, spec):
        super().__init__()
        d, inner = spec.width, spec.width * spec.expansion
        self.linear1 = nn.Linear(d, inner, bias=spec.bias)
        self.linear2 = nn.Linear(inner, d, bias=spec.bias)

    def forward(self, x):
        return self.linear2(F.silu(self.linear1(x)))


def _pointwise(x, layer):
    return F.linear(x, layer.weight.squeeze(-1), layer.bias)


class Convolution(nn.Module):
    def __init__(self, spec):
        super().__init__()
        d = spec.width
        self.spec = spec
        self.pointwise_conv1 = nn.Conv1d(d, 2 * d, 1, bias=spec.bias)
        self.depthwise_conv = nn.Conv1d(d, d, spec.kernel, groups=d, bias=spec.bias,
                                        padding=0 if spec.causal else spec.kernel // 2)
        self.batch_norm = nn.LayerNorm(d) if spec.layer_norm else nn.BatchNorm1d(d)
        self.pointwise_conv2 = nn.Conv1d(d, d, 1, bias=spec.bias)
        self.temporal = None
        self.register_buffer("packed_taps", None, persistent=False)

    def bind(self, operator):
        if self.spec.causal:
            if not isinstance(self.batch_norm, nn.LayerNorm) or not operator.supports_causal(self.spec):
                raise ValueError("a causal temporal kernel requires a supported LayerNorm convolution")
            self.packed_taps = operator.pack(self.depthwise_conv, causal=True)
        else:
            if not isinstance(self.batch_norm, nn.Identity):
                raise ValueError("a temporal kernel requires a folded, symmetric convolution")
            self.packed_taps = operator.pack(self.depthwise_conv)
        self.temporal = operator

    def fold(self):
        if isinstance(self.batch_norm, nn.BatchNorm1d):
            self.depthwise_conv = nn.utils.fusion.fuse_conv_bn_eval(self.depthwise_conv, self.batch_norm)
            self.batch_norm = nn.Identity()

    def forward(self, x, valid, history):
        x = F.glu(_pointwise(x, self.pointwise_conv1), dim=-1)
        x = x.masked_fill(~valid.unsqueeze(-1), 0.)
        if self.temporal is not None:
            if self.spec.causal:
                x, history = self.temporal.apply_causal(x, self.packed_taps, history)
                x = F.silu(self.batch_norm(x))
            else:
                x = self.temporal.apply(x, self.packed_taps)
            return _pointwise(x, self.pointwise_conv2), history
        x = x.transpose(1, 2)
        if self.spec.causal:
            n = self.spec.kernel - 1
            if history is None:
                x = F.pad(x, (n, 0))
            else:
                x = torch.cat((history, x), dim=2)
                history = x[:, :, -n:].contiguous()
        x = self.depthwise_conv(x)
        if self.spec.layer_norm:
            x = self.batch_norm(x.transpose(1, 2))
        else:
            x = self.batch_norm(x).transpose(1, 2)
        return _pointwise(F.silu(x), self.pointwise_conv2), history


def position_table(length, width, device, dtype):
    """Row length-1-(i-j) is the embedding for relative distance i-j."""
    f = torch.arange(0, width, 2, device=device, dtype=torch.float32)
    freq = torch.exp(f * (-math.log(10000.) / width))
    distance = torch.arange(length - 1, -length, -1, device=device, dtype=torch.float32)
    phase = distance[:, None] * freq[None, :]
    return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1).to(dtype)


def relative_diagonals(scores, keys):
    """Read-only relative scores. Row i begins at column queries - 1 - i."""
    batch, heads, queries, span = scores.shape
    if span == keys + queries - 1 and queries > 0 and keys > 0 and scores.is_contiguous():
        if queries == 1:
            return scores
        # Step one column back at each row boundary. The view touches only
        # columns [0, span) in each row and inherits the source's storage offset.
        return scores.as_strided((batch, heads, queries, keys),
                                 (*scores.stride()[:2], span - 1, 1),
                                 scores.storage_offset() + queries - 1)
    padded = F.pad(scores, (1, 0)).flatten(2)
    return padded[:, :, queries:].reshape(batch, heads, queries, span)[:, :, :, :keys]


def pack_linears(layers):
    """Join verified affine projections with a common input, in caller order."""
    layers = tuple(layers)
    if not layers or not all(isinstance(layer, nn.Linear) for layer in layers):
        raise ValueError("expected a nonempty sequence of linear projections")
    d = layers[0].in_features
    bias = layers[0].bias is not None
    weight = layers[0].weight
    if any(layer.in_features != d or (layer.bias is not None) != bias
           or layer.weight.dtype != weight.dtype or layer.weight.device != weight.device
           for layer in layers):
        raise ValueError("incompatible projection layouts")
    with torch.device("meta"):
        merged = nn.Linear(d, sum(layer.out_features for layer in layers), bias=bias)
    merged.weight = nn.Parameter(torch.cat([layer.weight for layer in layers]), requires_grad=False)
    if bias:
        merged.bias = nn.Parameter(torch.cat([layer.bias for layer in layers]), requires_grad=False)
    return merged.eval()


class RelativeAttention(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.attend = None
        self.chunked = spec.causal
        self.global_first = spec.global_first
        self.heads = spec.heads
        self.size = spec.width // spec.heads
        self.linear_pos = nn.Linear(spec.width, spec.width, bias=False)
        self.pos_bias_u = nn.Parameter(torch.empty(self.heads, self.size))
        self.pos_bias_v = nn.Parameter(torch.empty(self.heads, self.size))
        for part in ("q", "k", "v", "out"):
            setattr(self, "linear_" + part, nn.Linear(spec.width, spec.width, bias=spec.bias))
        self.qkv = None

    def pack(self):
        if self.qkv is not None:
            return
        self.qkv = pack_linears((self.linear_q, self.linear_k, self.linear_v))
        del self.linear_q, self.linear_k, self.linear_v

    def project_positions(self, positions):
        return self.linear_pos(positions).view(-1, self.heads, self.size).permute(1, 2, 0).contiguous()

    def forward(self, x, valid, pos, *, projected, tile, context, past=None, past_valid=None):
        batch, steps, width = x.shape
        if self.qkv is None:
            qkv = self.linear_q(x), self.linear_k(x), self.linear_v(x)
        else:
            qkv = self.qkv(x).chunk(3, dim=-1)
        q, k, v = [t.view(batch, steps, self.heads, self.size).transpose(1, 2) for t in qkv]
        if past is not None:
            k = torch.cat((past[0], k), dim=-2)
            v = torch.cat((past[1], v), dim=-2)
            visible = torch.cat((past_valid, valid), dim=-1)
            keep = past_valid.shape[1]
            past = (k[:, :, steps:steps + keep].contiguous(), v[:, :, steps:steps + keep].contiguous())
        else:
            visible = valid
        keys = k.size(-2)
        p = pos if projected else self.project_positions(pos)
        result = []
        left, right = context
        windowed = not self.chunked and (left >= 0 or right >= 0)
        if windowed:
            index = torch.arange(keys, device=x.device)
        for start in range(0, steps, tile):
            end = min(steps, start + tile)
            block = q[:, :, start:end]
            query = block + self.pos_bias_u[:, None, :]
            # A regular window is relative to each query, unlike a causal
            # chunk shared by a group of queries. Take the union of visible
            # keys for this tile, then mask the two triangular fringes.
            first = max(0, start - left) if windowed and left >= 0 else 0
            last = min(keys, end + right) if windowed and right >= 0 else keys
            kt = k[:, :, first:last] if windowed else k
            vt = v[:, :, first:last] if windowed else v
            # The first column still refers to absolute key 'first'.
            rel = p[:, :, steps - end + first:steps - start + last - 1]
            bias = (block + self.pos_bias_v[:, None, :]) @ rel
            relative = relative_diagonals(bias, last - first)
            mask = visible[:, None, None, first:last]
            if windowed:
                offsets = index[start:end, None] - index[None, first:last]
                if left >= 0:
                    mask = mask & (offsets <= left)
                if right >= 0:
                    mask = mask & (offsets >= -right)
            elif right >= 0 and past is None:
                chunks = torch.arange(keys, device=x.device) // (right + 1)
                delta = chunks[start:end, None] - chunks[None, :]
                mask = mask & ((delta >= 0) & (delta <= left // (right + 1)))
            if self.global_first:
                # NeMo prepends a distinct, content-only global score even
                # when frame 0 also occurs inside the relative window. A zero
                # key lets the additive term carry this unbiased score through
                # the same fused softmax as the local keys.
                global_score = block @ k[:, :, :1].transpose(-2, -1)
                relative = torch.cat((global_score, relative), dim=-1)
                kt = torch.cat((torch.zeros_like(k[:, :, :1]), kt), dim=-2)
                vt = torch.cat((v[:, :, :1], vt), dim=-2)
                first_valid = visible[:, None, None, :1].expand(-1, 1, end - start, -1)
                mask = torch.cat((first_valid, mask), dim=-1)
            if self.attend is None:
                score = (query @ kt.transpose(-2, -1) + relative) / math.sqrt(self.size)
                prob = F.softmax(score.masked_fill(~mask, -10000.), dim=-1)
                out = prob @ vt
            else:
                out = self.attend(query, kt, vt, relative, mask)
            if self.global_first and start == 0:
                # The global query attends to all valid keys exactly once.
                score = (q[:, :, :1] / math.sqrt(self.size)) @ k.transpose(-2, -1)
                probs = F.softmax(score.masked_fill(~visible[:, None, None, :], torch.finfo(score.dtype).min), -1)
                global_out = probs @ v
                out = global_out if end == 1 else torch.cat((global_out, out[:, :, 1:]), dim=2)
            result.append(out.masked_fill(~valid[:, None, start:end, None], 0.))
        y = result[0] if len(result) == 1 else torch.cat(result, dim=2)
        return self.linear_out(y.transpose(1, 2).reshape(batch, steps, width)), past


def _branch_norm(norm, x):
    """Keep the first scaled residual wide, narrow only normalized inputs."""
    if x.dtype == torch.float32 and norm.weight.dtype == torch.float16:
        return F.layer_norm(x, norm.normalized_shape, norm.weight.float(),
                            norm.bias.float(), norm.eps).half()
    return norm(x)


class Block(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.add_norm = None
        self.norm_feed_forward1 = nn.LayerNorm(spec.width)
        self.feed_forward1 = FeedForward(spec)
        self.norm_self_att = nn.LayerNorm(spec.width)
        self.self_attn = RelativeAttention(spec)
        self.norm_conv = nn.LayerNorm(spec.width)
        self.conv = Convolution(spec)
        self.norm_feed_forward2 = nn.LayerNorm(spec.width)
        self.feed_forward2 = FeedForward(spec)
        self.norm_out = nn.LayerNorm(spec.width)

    def _residual(self, x, update, norm):
        if self.add_norm is not None:
            return self.add_norm(x, update, norm)
        x = x + update
        return x, _branch_norm(norm, x)

    def forward(self, x, valid, pos, *, projected, tile, context, past=None, past_valid=None):
        update = self.feed_forward1(_branch_norm(self.norm_feed_forward1, x))
        x, branch = self._residual(x, 0.5 * update, self.norm_self_att)
        update, kv = self.self_attn(branch, valid, pos, projected=projected, tile=tile, context=context,
                                    past=past[:2] if past else None, past_valid=past_valid)
        x, branch = self._residual(x, update, self.norm_conv)
        update, history = self.conv(branch, valid, past[2] if past else None)
        x, branch = self._residual(x, update, self.norm_feed_forward2)
        _, output = self._residual(x, 0.5 * self.feed_forward2(branch), self.norm_out)
        return output, (*kv, history) if kv is not None else None


class FastConformer(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        self.pre_encode = Subsampling(spec)
        self.layers = nn.ModuleList(Block(spec) for _ in range(spec.layers))
        self.context = spec.contexts[0]
        self.tile = 256
        self.packed = False

    def optimize(self):
        """Pack projections and absorb the fixed BatchNorm affine into depthwise weights."""
        for block in self.layers:
            block.self_attn.pack()
            block.conv.fold()
        self.packed = True

    def bind_fusions(self, *, add_norm=None, attend=None):
        for index, block in enumerate(self.layers):
            # xscaling requires an FP32 residual for the entire first block.
            block.add_norm = None if index == 0 and self.spec.scale else add_norm
            block.self_attn.attend = attend

    def positions(self, length, *, project):
        weight = self.pre_encode.out.weight
        pos = position_table(length, self.spec.width, weight.device, weight.dtype)
        if not project:
            return pos
        return tuple(block.self_attn.project_positions(pos) for block in self.layers)

    def blocks(self, x, lengths, positions, *, cache=None):
        if self.spec.scale:
            # A finite subsampled feature can exceed FP16 once multiplied
            # by sqrt(d_model). Keep the residual wide until the first
            # block's output LayerNorm. QKV, convolutions and caches stay
            # in the requested precision throughout.
            if x.dtype == torch.float16:
                x = x.float()
            x = x * math.sqrt(self.spec.width)
        valid = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
        projected = isinstance(positions, tuple)
        next_cache = []
        for i, block in enumerate(self.layers):
            x, state = block(x, valid, positions[i] if projected else positions, projected=projected,
                             tile=self.tile, context=self.context, past=cache[i+1] if cache else None,
                             past_valid=cache[0] if cache else None)
            if cache:
                next_cache.append(state)
        if cache:
            next_valid = torch.cat((cache[0], valid), dim=1)[:, x.shape[1]:].contiguous()
            return x, (next_valid, *next_cache)
        return x, None

    def forward(self, x, lengths, positions=None):
        x, lengths = self.pre_encode(x, lengths)
        if positions is None:
            positions = self.positions(x.shape[1], project=False)
        x, _ = self.blocks(x, lengths, positions)
        return x, lengths
