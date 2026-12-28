"""Deterministic, checkpoint-owned FP32 features on the host.

The NeMo window and Mel filterbank are buffers in the export. Loading both
also preserves fine-tuned preprocessing without a librosa dependency.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import wave

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class FeatureSpec:
    rate: int
    window: int
    hop: int
    fft: int
    features: int
    preemph: float | None
    normalize: str
    guard: float
    guard_type: str
    power: float
    pad_to: int

    @classmethod
    def read(cls, cfg):
        p = cfg["preprocessor"]
        rate = p["sample_rate"]
        if (not p.get("_target_", "").endswith(".AudioToMelSpectrogramPreprocessor")
                or p.get("exact_pad") or p.get("snip_edges") or p.get("frame_splicing", 1) != 1
                or p.get("pad_value", 0) != 0 or not p.get("log", True) or p.get("log_base") is not None
                or p.get("log_zero_guard_type", "add") not in ("add", "clamp")):
            raise ValueError("unsupported Mel preprocessing configuration")
        norm = p.get("normalize", "per_feature")
        if norm not in ("per_feature", "all_features", None, "NA", "None", False, ""):
            raise ValueError("unsupported feature normalization")
        guard = p.get("log_zero_guard_value", 2 ** -24)
        if guard in ("tiny", "eps"):
            guard = getattr(torch.finfo(torch.float32), guard)
        window = p.get("n_window_size") or int(rate * p["window_size"])
        hop = p.get("n_window_stride") or int(rate * p["window_stride"])
        fft = p.get("n_fft") or 1 << (window - 1).bit_length()
        width = p["features"]
        pad = p.get("pad_to", 0)
        if (any(type(v) is not int or v <= 0 for v in (rate, window, hop, fft, width))
                or window > fft or fft % 2 or width != cfg["encoder"]["feat_in"]
                or rate != cfg.get("sample_rate", rate) or type(pad) is not int or not 0 <= pad <= 4096
                or not 0 < guard < 1 or not 0 < p.get("mag_power", 2) <= 8):
            raise ValueError("invalid feature dimensions or scaling")
        return cls(rate, window, hop, fft, width, p.get("preemph", .97), norm, guard,
                   p.get("log_zero_guard_type", "add"), p.get("mag_power", 2), pad)


def waveform(audio, sample_rate):
    """Read a mono PCM16 WAV or a one-dimensional floating array at model rate."""
    if isinstance(audio, (str, Path)):
        try:
            with wave.open(str(audio), "rb") as f:
                if (f.getnchannels(), f.getsampwidth(), f.getframerate(), f.getcomptype()) != (
                        1, 2, sample_rate, "NONE"):
                    raise ValueError(f"expected mono PCM16 WAV at {sample_rate} Hz")
                frames = f.getnframes()
                raw = f.readframes(frames)
                if len(raw) != frames * 2 or not frames:
                    raise ValueError("empty or truncated WAV")
                x = torch.frombuffer(bytearray(raw), dtype=torch.int16).float().mul_(1 / 32768)
        except (wave.Error, EOFError) as exc:
            raise ValueError("invalid PCM WAV") from exc
    else:
        x = torch.as_tensor(audio)
        if not x.is_floating_point() or x.ndim != 1 or not x.numel():
            raise ValueError("expected a nonempty mono floating array")
        x = x.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if not x.isfinite().all():
            raise ValueError("non-finite audio")
    return x


class Frontend(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        self.register_buffer("window", torch.empty(spec.window))
        self.register_buffer("fb", torch.empty(1, spec.features, spec.fft // 2 + 1))

    def energy(self, signal, *, center):
        s = self.spec
        z = torch.stft(signal, s.fft, s.hop, s.window, self.window, center=center,
                       pad_mode="constant", return_complex=True)
        mags = torch.view_as_real(z).square().sum(-1).sqrt().pow(s.power)
        mel = self.fb @ mags
        return torch.log(mel + s.guard if s.guard_type == "add" else mel.clamp_min(s.guard))

    def forward(self, rows):
        s = self.spec
        sizes = torch.tensor([x.numel() for x in rows], dtype=torch.long)
        lengths = sizes // s.hop
        if not rows or int(lengths.min()) < 1:
            raise ValueError(f"audio must contain at least {s.hop} samples")
        x = nn.utils.rnn.pad_sequence(rows, batch_first=True)
        if s.preemph is not None:
            x = torch.cat((x[:, :1], x[:, 1:] - s.preemph * x[:, :-1]), dim=1)
            x.masked_fill_(torch.arange(x.shape[1])[None, :] >= sizes[:, None], 0.)
        mel = self.energy(x, center=True)
        mel = normalize(mel, lengths, s)
        if s.pad_to:
            mel = F.pad(mel, (0, -mel.size(-1) % s.pad_to))
        if not mel.isfinite().all():
            raise ValueError("non-finite Mel features")
        return mel.transpose(1, 2).contiguous(), lengths


def normalize(mel, lengths, s):
    valid = torch.arange(mel.size(2), device=mel.device, dtype=lengths.dtype)[None, None, :] < lengths[:, None, None]
    if s.normalize == "per_feature":
        # Center on an observed value first to make constant inputs exact.
        origin = mel[:, :, :1]
        n = lengths[:, None, None]
        mu = origin + (mel - origin).masked_fill(~valid, 0.).sum(-1, keepdim=True) / n
        delta = (mel - mu).masked_fill(~valid, 0.)
        std = (delta.square().sum(-1, keepdim=True) / (n - 1).clamp_min(1)).sqrt()
        mel = delta / (std + 1e-5)
    elif s.normalize == "all_features":
        for i, n in enumerate(lengths.tolist()):
            row = mel[i, :, :n]
            mel[i] = (mel[i] - row.mean()) / (row.std() + 1e-5)
    return mel.masked_fill(~valid, 0.)


class MatrixFrontend:
    """Aligned, real FP32 DFT for offline capture. Weights come from this export."""
    def __init__(self, frontend, device):
        import numpy as np
        from kernels.spectral import tables

        s = self.spec = frontend.spec
        self.device = device
        if s.normalize == "all_features":
            raise ValueError("matrix frontend requires per-feature or disabled normalization")
        self.kernel, self.filters = tables(torch, np, frontend.window, s.fft, frontend.fb[0].T, device)
        self.left = s.fft//2 - (s.fft-s.window)//2

    def prepare(self, rows, multiple):
        """Freeze the same physical frame count as centered STFT and bucket padding."""
        s = self.spec
        if torch.is_autocast_enabled(self.device.type):
            raise ValueError("matrix frontend requires FP32 without autocast")
        if self.device.type == "npu" and torch.npu.matmul.allow_hf32 is not False:
            raise ValueError("matrix frontend requires FP32 matmul with HF32 disabled")
        sizes = [x.numel() for x in rows]
        if not sizes or min(sizes) < s.hop:
            raise ValueError(f"audio must contain at least {s.hop} samples")
        frames = max(sizes)//s.hop + 1
        if s.pad_to:
            frames += -frames % s.pad_to
        frames += -frames % multiple
        if frames*s.hop >= 2**31:
            raise ValueError("recording exceeds the FP32 frontend index range")
        # Copy straight into the final shape. No intermediate STFT or Mel
        # tensors are materialized on the host.
        x = torch.zeros((len(rows), frames*s.hop), dtype=torch.float32)
        for dst, row in zip(x, rows, strict=True):
            dst[:row.numel()].copy_(row)
        return x, torch.tensor(sizes, dtype=torch.int32)

    def __call__(self, signal, sizes):
        from kernels.spectral import project

        s = self.spec
        if s.preemph is not None:
            first = signal[:, :1]
            rest = signal[:, 1:] - s.preemph * signal[:, :-1]
            signal = torch.cat((first, rest), dim=1)
            pos = torch.arange(signal.shape[1], device=signal.device, dtype=sizes.dtype)
            signal = signal.masked_fill(pos[None, :] >= sizes[:, None], 0.)
        x = F.pad(signal, (self.left, s.window-self.left-1))
        windows = x.unfold(1, s.window, s.hop)
        # Limit workspace for long recordings while keeping frame phase exact.
        parts = [project(w, self.kernel, self.filters, s.power)
                 for w in windows.split(max(1, 32768//len(x)), dim=1)]
        energy = (parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)).transpose(1, 2)
        mel = torch.log(energy + s.guard if s.guard_type == "add" else energy.clamp_min(s.guard))
        lengths = sizes // s.hop
        return normalize(mel, lengths, s).transpose(1, 2).contiguous(), lengths.to(torch.long)


class FeatureStream:
    """Compute each centered STFT frame once, including final zero padding."""
    def __init__(self, frontend):
        s = frontend.spec
        if s.normalize in ("per_feature", "all_features") or s.hop > s.fft // 2:
            raise ValueError("streaming requires local features with a bounded analysis window")
        self.frontend = frontend
        self.samples = self.frames = 0
        self.previous = None
        self.tail = torch.zeros(s.fft // 2)
        self.closed = False

    def push(self, x, *, final=False):
        if self.closed:
            raise RuntimeError("feature stream ended")
        s = self.frontend.spec
        if x.numel():
            self.samples += x.numel()
            last = x[-1:].clone()
            if s.preemph is not None:
                prev = self.previous if self.previous is not None else x.new_zeros(1)
                x = x - s.preemph * torch.cat((prev, x[:-1]))
            self.previous = last
            self.tail = torch.cat((self.tail, x))
        if final:
            self.closed = True
            self.tail = F.pad(self.tail, (0, s.fft // 2))
        n = min((len(self.tail) - s.fft) // s.hop + 1, self.samples // s.hop - self.frames)
        if n <= 0:
            return self.tail.new_empty(1, 0, s.features)
        end = (n - 1) * s.hop + s.fft
        block = self.frontend.energy(self.tail[:end][None, :], center=False)
        self.tail = self.tail[n * s.hop:].clone()
        self.frames += n
        return block.transpose(1, 2).contiguous()
