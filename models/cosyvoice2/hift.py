"""24 kHz HiFT inference with folded weight norm and a real-valued FFT path.

Architecture: FunAudioLLM/CosyVoice 06becc8 (Apache-2.0). Only the
non-causal CosyVoice 2 vocoder is supported. One mel frame is 480 samples.
"""
from concurrent.futures import Future
import math

import torch
from torch import nn
from torch.nn import functional as F

from .layers import State
from .limits import OVERLAP

HOP = 480


def _folded(state, key, layer):
    """Fold normalized convolution weights on CPU, once, before device transfer."""
    shape = tuple(layer.weight.shape)
    g = state.take(key + ".parametrizations.weight.original0", (shape[0], 1, 1))
    v = state.take(key + ".parametrizations.weight.original1", shape)
    w = torch._weight_norm(v.float(), g.float(), dim=0)
    if not torch.isfinite(w).all():
        raise ValueError("invalid vocoder weight normalization")
    layer.load_state_dict({"weight": w, "bias": state.take(key + ".bias", tuple(layer.bias.shape)).float()},
                          strict=True, assign=True)
    return layer.requires_grad_(False)


def _conv(state, key, dim, out, size, dilation=1):
    return _folded(state, key, nn.Conv1d(dim, out, size, padding=(size // 2) * dilation,
                                         dilation=dilation, device="meta"))


class Snake(nn.Module):
    def __init__(self, state, key, dim):
        super().__init__()
        alpha = state.take(key + ".alpha", (dim,)).float().view(1, -1, 1)
        self.register_buffer("alpha", alpha)
        self.register_buffer("scale", 1 / (alpha + 1e-9))

    def forward(self, x):
        return x + self.scale * torch.sin(x * self.alpha).square()


class Residual(nn.Module):
    def __init__(self, state, key, dim, size):
        super().__init__()
        self.blocks = nn.ModuleList(
            nn.Sequential(Snake(state, f"{key}.activations1.{i}", dim),
                          _conv(state, f"{key}.convs1.{i}", dim, dim, size, dilation),
                          Snake(state, f"{key}.activations2.{i}", dim),
                          _conv(state, f"{key}.convs2.{i}", dim, dim, size))
            for i, dilation in enumerate((1, 3, 5))
        )

    def forward(self, x):
        for block in self.blocks:
            x = x + block(x)
        return x


class Fourier16(nn.Module):
    """A length-16 real DFT filterbank avoids complex tensors on Ascend."""
    def __init__(self):
        super().__init__()
        t = torch.arange(16, dtype=torch.float64)
        angle = (2 * math.pi / 16) * t[:9, None] * t
        window = torch.hann_window(16, periodic=True, dtype=torch.float64)
        basis = torch.cat((angle.cos(), -angle.sin())) * window
        scale = torch.full((9,), 2. / 16)
        scale[0] = scale[-1] = 1. / 16
        self.register_buffer("analysis", basis[:, None].float())
        self.register_buffer("synthesis", (basis * scale.repeat(2)[:, None])[:, None].float())
        self.register_buffer("envelope", window.square().float().view(1, 1, 16))

    def forward(self, x):
        return F.conv1d(F.pad(x, (8, 8), mode="reflect"), self.analysis, stride=4)

    def overlap_gain(self, columns):
        ones = self.envelope.new_ones((1, 1, columns))
        return F.conv_transpose1d(ones, self.envelope, stride=4)

    def inverse(self, spectrum, gain=None):
        signal = F.conv_transpose1d(spectrum, self.synthesis, stride=4)
        if gain is None:
            gain = self.overlap_gain(spectrum.shape[-1])
        return signal[:, 0, 8:-8] / gain[:, 0, 8:-8]


class Upsample(nn.Module):
    def __init__(self, state, index, stride, kernel, down, source_kernel):
        super().__init__()
        dim = 256 >> index
        layer = nn.ConvTranspose1d(2 * dim, dim, kernel, stride, padding=(kernel - stride) // 2, device="meta")
        self.up = _folded(state, f"ups.{index}", layer)
        self.last = index == 2
        self.source = nn.Sequential(
            state.conv(f"source_downs.{index}", 18, dim, 2 * down if down > 1 else 1,
                       stride=down, padding=down // 2),
            Residual(state, f"source_resblocks.{index}", dim, source_kernel),
        )
        self.branches = nn.ModuleList(Residual(state, f"resblocks.{index * 3 + j}", dim, k)
                                      for j, k in enumerate((3, 7, 11)))

    def forward(self, x, spectrum):
        x = self.up(F.leaky_relu(x, 0.1))
        if self.last:
            x = F.pad(x, (1, 0), mode="reflect")
        x = x + self.source(spectrum)
        a, b, c = self.branches
        return (a(x) + b(x) + c(x)) / 3


def _phase_sum(cycles):
    """Accumulate cycles independently per harmonic without a cross-core reduction."""
    if cycles.device.type != "npu":
        return cycles.cumsum(1)
    return _last_axis_phase(cycles)


def _last_axis_phase(cycles):
    # A strided time-axis scan on 910B can vary with core ordering. Scan
    # contiguous time rows instead. For long clips keep the coarse sum
    # exact in FP32 and integrate the small residuals in parallel.
    x = cycles.transpose(1, 2).contiguous()
    length = x.shape[-1]
    if length <= 128:
        total = x.cumsum(-1)
    else:
        # Every cycle is in [0, 1), so at most 2^24 integer units accumulate.
        scale = 1 << (24 - (length - 1).bit_length())
        coarse = (x * scale).round() / scale
        high, low = torch.cat((coarse, x - coarse), 1).cumsum(-1).chunk(2, 1)
        total = high + low
    return total.transpose(1, 2)


class HiFT(nn.Module):
    def __init__(self, tensors):
        super().__init__()
        s = State(tensors)
        self.pitch = nn.Sequential(*[
            nn.Sequential(_conv(s, f"f0_predictor.condnet.{2 * i}", 512 if i else 80, 512, 3), nn.ELU())
            for i in range(5)
        ])
        self.f0 = s.linear("f0_predictor.classifier", 512, 1)
        self.harmonics = s.linear("m_source.l_linear", 9, 1)
        self.register_buffer("multiples", torch.arange(1, 10, dtype=torch.float32))
        self.fourier = Fourier16()
        self.pre = _conv(s, "conv_pre", 80, 512, 7)
        self.ups = nn.ModuleList(
            Upsample(s, i, *spec) for i, spec in enumerate(((8, 16, 15, 7), (5, 11, 3, 7), (3, 7, 1, 11)))
        )
        self.post = _conv(s, "conv_post", 64, 18, 7)
        s.finish()

    @staticmethod
    def _noise(rows, samples, rng):
        if isinstance(rng, Future):
            noise = rng.result()
            if noise.shape != (rows, samples, 9):
                raise RuntimeError("HiFT excitation and mel lengths disagree")
            return noise
        # Preserve the unused reference draws and its transposed noise layout.
        torch.rand(rows, 9, generator=rng)
        noise = torch.empty(rows, 9, samples).transpose(1, 2).normal_(generator=rng)
        torch.randn(rows, samples, 1, generator=rng)
        return noise

    def source(self, mel, rng):
        noise = self._draw(len(mel), mel.shape[-1] * HOP, rng)
        return self._excite(mel, noise.to(mel.device))

    def _draw(self, rows, samples, rng):
        if isinstance(rng, (tuple, list)):
            if len(rng) != rows:
                raise ValueError("one generator is required per row")
            return torch.cat([self._noise(1, samples, r) for r in rng])
        return self._noise(rows, samples, rng)

    def _excite(self, mel, noise):
        pitch = self.f0(self.pitch(mel).transpose(1, 2)).abs().float()
        # The reference first repeats each F0 480 times, perturbs sample zero,
        # then linearly samples at 239.5 + 480*k. Both neighbours equal F0[k].
        # Preserve the corresponding per-request RNG draws without expanding F0.
        cycles = (pitch * self.multiples / 24000).remainder(1)
        phase = _phase_sum(cycles) * 2 * math.pi * HOP
        phase = F.interpolate(phase.transpose(1, 2), scale_factor=HOP,
                              mode="linear", align_corners=False).transpose(1, 2)
        uv = (pitch > 10).float().repeat_interleave(HOP, 1)
        excitation = phase.sin() * 0.1 * uv + noise * (uv * 0.003 + (1 - uv) * 0.1 / 3)
        return self.harmonics(excitation.to(mel.dtype)).tanh().transpose(1, 2)

    def forward(self, mel, rng, previous=None):
        source = self.source(mel, rng)
        if isinstance(previous, (tuple, list)):
            if len(previous) != len(source):
                raise ValueError("one history is required per row")
            for i, item in enumerate(previous):
                if item is not None:
                    source[i:i+1, :, :item.shape[-1]] = item
        elif previous is not None:
            source[:, :, :previous.shape[-1]] = previous
        return self._render(mel, source)

    def _render(self, mel, source, gain=None):
        spectrum = self.fourier(source)
        x = self.pre(mel)
        for layer in self.ups:
            x = layer(x, spectrum)
        mag, phase = self.post(F.leaky_relu(x)).float().chunk(2, dim=1)
        mag = mag.exp().clamp_max(100)
        phase = phase.sin()
        spectrum = torch.cat((mag * phase.cos(), mag * phase.sin()), 1)
        audio = self.fourier.inverse(spectrum, gain)
        return audio.clamp(-0.99, 0.99), source


class HiFTGraph:
    """Exact-size replay with independent noise and overlap per request.

    The engine holds the vocoder lock until it has consumed audio and cloned
    the tail. No borrowed graph buffer escapes that critical section.
    """
    def __init__(self, vocoder, width, frames):
        self.vocoder = vocoder
        alloc = vocoder.multiples.new_zeros
        self.mel = alloc((width, 80, frames))
        self.noise = alloc((width, frames * HOP, 9))
        self.tail = alloc((width, 1, OVERLAP * HOP))
        self.has_tail = alloc((width, 1, 1), dtype=torch.bool)
        self.graph = self.output = self.gain = None

    def _step(self):
        source = self.vocoder._excite(self.mel, self.noise)
        start = source[:, :, :self.tail.shape[-1]]
        start.copy_(torch.where(self.has_tail, self.tail, start))
        return self.vocoder._render(self.mel, source, self.gain)

    @torch.inference_mode()
    def capture(self, stream):
        from .decode_graph import CAPTURE
        with CAPTURE, torch.npu.stream(stream):
            # A centered 16-point transform produces one column per four
            # samples plus the last center. All rows share the same window.
            self.gain = self.vocoder.fourier.overlap_gain(self.noise.shape[1] // 4 + 1)
            self._step()
            stream.synchronize()
            self.graph = torch.npu.NPUGraph()
            with torch.npu.graph(self.graph, stream=stream):
                self.output = self._step()
            stream.synchronize()

    def __call__(self, mel, rng, previous):
        self.mel.copy_(mel)
        self.noise.copy_(self.vocoder._draw(len(mel), self.noise.shape[1], rng))
        if not isinstance(previous, (list, tuple)):
            previous = (previous,)
        self.has_tail.copy_(torch.tensor([p is not None for p in previous])[:, None, None])
        for i, tail in enumerate(previous):
            if tail is not None:
                self.tail[i].copy_(tail[0])
        if self.graph is None:
            return self._step()
        self.graph.replay()
        return self.output

    def close(self):
        if self.graph is not None:
            self.graph.reset()
        self.graph = self.output = self.gain = None
