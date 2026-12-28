"""CosyVoice 2 25 Hz tokens -> 50 Hz mel spectra (inference only).

The graph follows FunAudioLLM/CosyVoice 06becc8 and Matcha-TTS dd9105b.
The encoder sees the true length. The prompt participates in both the
encoder and the ODE solve and is removed only at the output.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from core.batching.streams import check_cancelled
from .layers import State
from .limits import MULTISTEP_WEIGHTS, flow_nodes


def chunk_mask(size, chunk, device):
    """True is visible. The whole current chunk, but no future chunk, is visible."""
    if not chunk or size <= chunk:
        return None
    groups = torch.arange(size, device=device, dtype=torch.int32) // chunk
    return groups[:, None] >= groups[None, :]


def positions(length, like):
    # Relative positions in ESPnet order from +(L-1) through -(L-1).
    freq = torch.exp(torch.arange(0, 512, 2, dtype=torch.float32) * (-math.log(10000.) / 512))
    angles = torch.arange(length - 1, -length, -1, dtype=torch.float32)[:, None] * freq
    return torch.stack((angles.sin(), angles.cos()), -1).flatten(1).to(like)


def relative_shift(values):
    b, h, n, k = values.shape
    padded = F.pad(values, (1, 0)).reshape(b, h, k + 1, n)
    return padded[:, :, 1:].reshape(b, h, n, k)[..., :n]


class EncoderBlock(nn.Module):
    def __init__(self, state, name):
        super().__init__()
        att = name + ".self_attn"
        self.norm = state.norm(name + ".norm_mha", 512, 1e-12)
        self.qkv = state.packed(att, 512, [(f"linear_{k}", 512) for k in "qkv"])
        self.pos = state.linear(att + ".linear_pos", 512, 512, False)
        self.out = state.linear(att + ".linear_out", 512, 512)
        for b in ("u", "v"):
            self.register_buffer(b, state.take(att + ".pos_bias_" + b, (8, 64)))
        self.ff = nn.Sequential(
            state.norm(name + ".norm_ff", 512, 1e-12),
            state.linear(name + ".feed_forward.w_1", 512, 2048),
            nn.SiLU(),
            state.linear(name + ".feed_forward.w_2", 2048, 512),
        )

    def forward(self, x, pos, mask):
        b, n, _ = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, n, 3, 8, 64).unbind(2)
        p = self.pos(pos).reshape(2 * n - 1, 8, 64).permute(1, 2, 0)
        scores = (q + self.u).transpose(1, 2) @ k.permute(0, 2, 3, 1)
        scores = scores + relative_shift((q + self.v).transpose(1, 2) @ p)
        if mask is not None:
            scores.masked_fill_(~mask, -torch.inf)
        y = (scores * 0.125).softmax(-1) @ v.transpose(1, 2)
        x = x + self.out(y.transpose(1, 2).reshape(b, n, 512))
        return x + self.ff(x)


class TokenEncoder(nn.Module):
    def __init__(self, state):
        super().__init__()
        self.embed = nn.Embedding.from_pretrained(state.take("input_embedding.weight", (6561, 512)))
        # All relative-position tables are centred slices of the same sequence.
        # Build the common lengths once on the host and move them with this model.
        self.register_buffer("relative", positions(2048, self.embed.weight), persistent=False)
        self.look = state.conv("encoder.pre_lookahead_layer.conv1", 512, 512, 4)
        self.causal = state.conv("encoder.pre_lookahead_layer.conv2", 512, 512, 3)
        self.up = state.conv("encoder.up_layer.conv", 512, 512, 5)
        self.pre = nn.ModuleList()
        self.stacks = nn.ModuleList()
        for group, count in (("encoder.", 6), ("encoder.up_", 4)):
            self.pre.append(nn.Sequential(state.linear(group + "embed.out.0", 512, 512),
                                          state.norm(group + "embed.out.1", 512)))
            self.stacks.append(nn.ModuleList(EncoderBlock(state, f"{group}encoders.{i}") for i in range(count)))
        self.out = nn.Sequential(state.norm("encoder.after_norm", 512), state.linear("encoder_proj", 512, 80))

    def _positions(self, x):
        n = x.shape[1]
        centre = self.relative.shape[0] // 2
        if n <= centre + 1:
            return self.relative[centre + 1 - n:centre + n]
        return positions(n, x)

    def forward(self, tokens, lookahead, chunk, *, valid=None, masks=None):
        x = self.pre[0](self.embed(tokens)) * math.sqrt(512)
        # Padding must be zero after projecting embeddings. A zero token ID
        # has a learned embedding and the input projection has its own bias.
        if valid is not None:
            x = x.masked_fill(~valid, 0.)
        # A non-final chunk supplies three additional, uncommitted token embeddings.
        z = x.transpose(1, 2)
        z = self.look(z if lookahead else F.pad(z, (0, 3)))
        z = self.causal(F.pad(F.leaky_relu(z), (2, 0)))
        x = x[:, :z.shape[-1]] + z.transpose(1, 2)
        for index, layers in enumerate(self.stacks):
            if index:
                z = (F.interpolate(x.transpose(1, 2), scale_factor=2, mode="nearest") if masks is None
                     else x.transpose(1, 2).repeat_interleave(2, 2))
                x = self.pre[1](self.up(F.pad(z, (4, 0))).transpose(1, 2)) * math.sqrt(512)
            pos = self._positions(x)
            mask = (chunk_mask(x.shape[1], chunk * (index + 1), x.device)
                    if masks is None else masks[index])
            for layer in layers:
                x = layer(x, pos, mask)
        return self.out(x).transpose(1, 2).contiguous(), mask


def _causal_conv(layer, x, history, frames_first):
    if frames_first:
        return layer.frames_first(x)
    return layer(F.pad(x, (2, 0)) if history is None else history.pad(x))


class CausalBlock(nn.Module):
    def __init__(self, state, name, dim):
        super().__init__()
        self.conv = state.conv(name + ".block.0", dim, 256, 3)
        self.norm = state.norm(name + ".block.2", 256)

    def forward(self, x, history=None, *, frames_first=False):
        y = _causal_conv(self.conv, x, history, frames_first)
        if frames_first:
            return F.mish(self.norm(y))
        return F.mish(self.norm(y.transpose(1, 2))).transpose(1, 2)


class FlowAttention(nn.Module):
    def __init__(self, state, name):
        super().__init__()
        self.attention = None
        self.packed_attention = None
        self.norm = state.norm(name + ".norm1", 256)
        self.qkv = state.packed(name + ".attn1", 256, [(f"to_{k}", 512) for k in "qkv"], False)
        self.out = state.linear(name + ".attn1.to_out.0", 512, 256)
        self.ff = nn.Sequential(
            state.norm(name + ".norm3", 256),
            state.linear(name + ".ff.net.0.proj", 256, 1024),
            nn.GELU(),
            state.linear(name + ".ff.net.2", 1024, 256),
        )

    def forward(self, x, mask, history=None):
        b, n, _ = x.shape
        normalized = self.norm(x)
        if history is None:
            packed = self.qkv(normalized)
            if self.packed_attention is not None:
                q, k, v = packed.chunk(3, dim=-1)
            else:
                q, k, v = packed.reshape(b, n, 3, 8, 64).transpose(1, 3).unbind(2)
        else:
            q, k, v = history.project(self.qkv, normalized)
            if self.packed_attention is None:
                q, k, v = (z.reshape(b, -1, 8, 64).transpose(1, 2) for z in (q, k, v))
        if self.packed_attention is not None:
            y = self.packed_attention(q, k, v, mask)
        else:
            if self.attention is None:
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            else:
                y = self.attention(q, k, v, mask)
            y = y.transpose(1, 2).reshape(b, n, 512)
        x = x + self.out(y)
        return x + self.ff(x)


class FlowBlock(nn.Module):
    """One time-conditioned residual block followed by four transformers."""
    def __init__(self, state, name, dim):
        super().__init__()
        self.first = CausalBlock(state, name + ".0.block1", dim)
        self.second = CausalBlock(state, name + ".0.block2", 256)
        self.time = state.linear(name + ".0.mlp.1", 1024, 256)
        self.shortcut = state.conv(name + ".0.res_conv", dim, 256, 1)
        self.layers = nn.ModuleList(FlowAttention(state, f"{name}.1.{i}") for i in range(4))

    def forward(self, x, time, mask, history=None, *, frames_first=False):
        h = self.first(x, history, frames_first=frames_first) + time
        residual = self.shortcut.frames_first(x) if frames_first else self.shortcut(x)
        h = residual + self.second(h, history, frames_first=frames_first)
        if not frames_first:
            h = h.transpose(1, 2).contiguous()
        for layer in self.layers:
            h = layer(h, mask, history)
        return h if frames_first else h.transpose(1, 2).contiguous()


class Estimator(nn.Module):
    def __init__(self, state):
        super().__init__()
        self.frames_first = False
        path = "decoder.estimator."
        self.time_mlp = nn.Sequential(state.linear(path + "time_mlp.linear_1", 320, 1024),
                                      nn.SiLU(), state.linear(path + "time_mlp.linear_2", 1024, 1024),
                                      nn.Mish())
        self.down = FlowBlock(state, path + "down_blocks.0", 320)
        self.down_conv = state.conv(path + "down_blocks.0.2", 256, 256, 3)
        self.middle = nn.ModuleList(FlowBlock(state, f"{path}mid_blocks.{i}", 256) for i in range(12))
        self.up = FlowBlock(state, path + "up_blocks.0", 512)
        self.up_conv = state.conv(path + "up_blocks.0.2", 256, 256, 3)
        self.final = nn.Sequential(CausalBlock(state, path + "final_block", 256),
                                   state.conv(path + "final_proj", 256, 80, 1))

    def times(self, steps):
        freq = torch.exp(torch.arange(160, dtype=torch.float32) * (-math.log(10000.) / 159))
        phase = (1000 * steps[:, None]) * freq
        base = self.time_mlp(torch.cat((phase.sin(), phase.cos()), dim=1).to(self.time_mlp[0].weight))
        return torch.stack([m.time(base) for m in (self.down, *self.middle, self.up)], dim=1).unsqueeze(-1)

    def forward(self, x, condition, times, mask, *, history=None):
        # The prompt cache keeps convolution histories in [B,C,T]. Normal
        # graph solves can keep [B,T,C] across all 14 attention groups.
        frames_first = self.frames_first and history is None
        inputs = torch.cat((x, condition), 1)
        if frames_first:
            inputs = inputs.transpose(1, 2).contiguous()
            times = times.transpose(1, 2)
        h = self.down(inputs, times[0], mask, history, frames_first=frames_first)
        y = _causal_conv(self.down_conv, h, history, frames_first)
        for i, block in enumerate(self.middle, 1):
            y = block(y, times[i], mask, history, frames_first=frames_first)
        joined = torch.cat((y, h), 2 if frames_first else 1)
        y = self.up(joined, times[-1], mask, history, frames_first=frames_first)
        y = _causal_conv(self.up_conv, y, history, frames_first)
        if frames_first:
            y = self.final[0](y, frames_first=True)
            # This projection, unlike the shortcuts, originally received
            # the transposed output of Mish. Preserve its fused bias.
            return self.final[1](y.transpose(1, 2))
        return self.final(y) if history is None else self.final[1](self.final[0](y, history))


def multistep_update(x, output, coefficients, previous):
    """Use the previous guided velocity at the same frames, within this solve only."""
    positive, negative = output.chunk(2)
    velocity = 1.7 * positive - .7 * negative
    step, guide, residual = coefficients
    return (x + step * velocity + guide * (positive - negative)
            + residual * (velocity - previous)), velocity


class Flow(nn.Module):
    """Prepare each condition independently, then solve paired CFG trajectories."""
    def __init__(self, tensors, *, chunk_size=25, steps=10, schedule="cosine"):
        super().__init__()
        nodes = flow_nodes(steps, schedule)
        if not 1 <= chunk_size <= 256:
            raise ValueError("invalid flow schedule")
        s = State(tensors)
        self.encoder = TokenEncoder(s)
        self.speaker = s.linear("spk_embed_affine_layer", 192, 80)
        self.estimator = Estimator(s)
        s.finish()
        self.chunk_size = chunk_size
        # CosyVoice 2 reuses this fixed 300 s noise field on every prefix.
        self.register_buffer("noise", torch.randn(1, 80, 15000, generator=torch.Generator().manual_seed(0)))
        grid = (1 - torch.cos(torch.linspace(0, 1, steps + 1) * 0.5 * torch.pi)
                if nodes is None else torch.tensor(nodes, dtype=torch.float32))
        self.register_buffer("times", self.estimator.times(grid[:-1]))
        self.multistep = schedule == "multistep"
        self.deltas = MULTISTEP_WEIGHTS if self.multistep else grid.diff().tolist()
        self.first_unguided = schedule in ("fsu", "fsu-mid")
        self.midpoint = schedule == "fsu-mid"
        if self.midpoint:
            # Evaluate at the half step, then take a full step from the original noise.
            self.deltas[-1] = 1.

    def validate_prefix(self, tokens, prompt, mel, *, final):
        total = prompt.shape[1] + tokens.shape[1]
        if (mel.shape[1] != 2 * prompt.shape[1] or tokens.shape[1] <= (0 if final else 3)
                or 2 * total > self.noise.shape[-1]):
            raise ValueError("invalid flow prefix or prompt alignment")

    def prepare(self, tokens, prompt, mel, speaker, *, final):
        self.validate_prefix(tokens, prompt, mel, final=final)
        mu, mask = self.encoder(torch.cat((prompt, tokens), 1), not final, 0 if final else self.chunk_size)
        return self.conditions(mu, mask, mel, speaker)

    def conditions(self, mu, mask, mel, speaker):
        emb = self.speaker(F.normalize(speaker, dim=1)).unsqueeze(-1).expand_as(mu)
        cond = F.pad(mel.transpose(1, 2), (0, mu.shape[-1] - mel.shape[1]))
        context = torch.cat((mu, emb, cond), 1)
        context = torch.cat((context, torch.zeros_like(context)))
        x = self.noise[:, :, :mu.shape[-1]].expand_as(mu)
        return x, context, mask

    def solve(self, x, context, mask, *, prefix=None, frames=0):
        if prefix is not None:
            from .flow_prefix import History
            if mask is None or not 0 < frames < x.shape[-1]:
                raise ValueError("only non-final, chunked flow can reuse a prompt")
            x, context, mask = x[..., frames:], context[..., frames:], mask[..., frames:, :]
        origin = x
        previous = 0.
        for index, (t, dt) in enumerate(zip(self.times, self.deltas)):
            check_cancelled()
            single = self.first_unguided and index == 0
            inputs = x if single else torch.cat((x, x))
            ctx = context[:1] if single else context
            if prefix is None:
                output = self.estimator(inputs, ctx, t, mask)
            else:
                cache = prefix[index, :1] if single else prefix[index]
                output = self.estimator(inputs, ctx, t, mask, history=History(frames, cache))
            if single:
                x = x + dt * output
            elif getattr(self, "multistep", False):
                x, previous = multistep_update(x, output, dt, previous)
            else:
                positive, negative = output.chunk(2)
                x = (origin if self.midpoint else x) + dt * (1.7 * positive - 0.7 * negative)
        return x

    def forward(self, tokens, prompt, mel, speaker, *, final, graph=None):
        row = self.prepare(tokens, prompt, mel, speaker, final=final)
        x = graph.solve(self, *row) if graph is not None else self.solve(*row)
        return x[:, :, mel.shape[1]:].float()
