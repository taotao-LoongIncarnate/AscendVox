"""Opt-in local feature paths for the registered full-window Whisper owner."""
from __future__ import annotations

from threading import get_ident
from types import SimpleNamespace

from core.memory import check_reserve
from kernels import spectral as dft
from .shape import require
from .short_window import DFT_FRAMES, check_samples


MODES = ("compact-stft", "npu-dft")


def fourier_tables(torch, np, mel, device):
    """400 real samples, 201 one-sided bins. Pad the projection to two 208-wide tiles."""
    return dft.tables(torch, np, torch.hann_window(400, device="cpu"), 400, mel, device)


def project(wave, kernel, filters):
    """Real DFT equivalent to a centered complex FFT followed by squared magnitude."""
    # Reflect at the actual zero-padded window boundaries. As with HF, omit the last frame.
    frames = wave.new_empty((len(wave), wave.size(1)+400))
    frames[:, 200:-200].copy_(wave)
    frames[:, :200].copy_(wave[:, 1:201].flip((1,)))
    frames[:, -200:].copy_(wave[:, -201:-1].flip((1,)))
    unfolded = frames.unfold(-1, 400, 160)[:, :-1]
    projected = dft.project(unfolded, kernel, filters)
    return projected.transpose(1, 2)


def normalize(energy, torch):
    """One dynamic range per recording, including silence and short tails."""
    energy.clamp_min_(1e-10).log10_()
    peak = energy.amax((1, 2), keepdim=True)
    return torch.maximum(energy, peak - 8.).add_(4.).mul_(.25)


class Spectral:
    """A single owner's validated tables. Never cache recordings, results or device workspaces."""
    def __init__(self, engine, reference, mode, frames, *, short_dft=False):
        t, np = engine.torch, engine.np
        require(mode in MODES and t.get_default_dtype() == t.float32
                and (mode != "npu-dft" or engine.device == "npu"),
                "unsupported Whisper feature policy or device")
        require(not short_dft or mode == "npu-dft", "short DFT requires npu-dft")
        self.short_dft = short_dft
        self.t, self.np = t, np
        self.mode, self.frames, self.reference = mode, frames, reference
        self.owner = get_ident()
        self.bins = reference.feature_size
        self.completed = self.last_frames = 0
        mel = t.from_numpy(np.ascontiguousarray(reference.mel_filters)).float()
        require(self.bins in (80, 128) and tuple(mel.shape) == (201, self.bins)
                and bool(t.isfinite(mel).all()) and bool((mel >= 0).all()), "invalid Whisper Mel filters")
        if mode == "compact-stft":
            self.device = t.device("cpu")
            self.weight = mel.T
            self.window = t.hann_window(400, device="cpu")
        else:
            require(engine.acc.matmul.allow_hf32 is False, "disable HF32 for FP32 DFT")
            self.device = t.device("npu", engine.acc.current_device())
            self.kernel, self.weight = fourier_tables(t, np, mel, self.device)
            self.acc = engine.acc
            self.checked = 0

    def __getattr__(self, name):
        # The original extractor remains the source of model-specific parameters.
        return getattr(object.__getattribute__(self, "reference"), name)

    def __call__(self, waves, **kwargs):
        t, np = self.t, self.np
        require(get_ident() == self.owner and t.is_inference_mode_enabled()
                and not t.is_autocast_enabled(self.device.type)
                and kwargs == dict(sampling_rate=16000, return_tensors="pt", padding="max_length", truncation=False)
                and 1 <= len(waves) <= 32 and all(isinstance(w, np.ndarray) and w.ndim == 1
                and w.dtype == np.float32 and 0 < len(w) <= 480000 for w in waves),
                "unexpected Whisper feature input, precision or owner")
        compact = self.mode == "compact-stft"
        if self.short_dft:
            for wave in waves:
                check_samples(len(wave))
            k = DFT_FRAMES
        else:
            k = self.frames(max(map(len, waves))) if compact else 3000
        shape = (len(waves), self.bins, 3000)
        padded = np.zeros((len(waves), k*160), dtype=np.float32)
        for dst, wave in zip(padded, waves, strict=True):
            dst[:len(wave)] = wave
        wave = t.from_numpy(padded)
        if compact:
            spectra = t.stft(wave, 400, 160, window=self.window, return_complex=True)
            energy = self.weight @ spectra[..., :-1].abs().square()
        else:
            require(self.acc.matmul.allow_hf32 is False and self.acc.current_device() == self.device.index,
                    "NPU feature device or precision changed")
            if len(waves) > self.checked:
                check_reserve(self.acc, len(waves), (256 + 48 * len(waves)) << 20)
                self.checked = len(waves)
            energy = project(wave.to(self.device), self.kernel, self.weight)
        result = normalize(energy, t)
        if k != 3000:
            result = t.cat([result, result[:, :, -1:].expand(-1, -1, 3000-k)], 2)
        require(result.device == self.device and result.dtype == t.float32 and tuple(result.shape) == shape,
                "feature placement, precision or shape changed")
        self.completed += 1
        self.last_frames = k
        return SimpleNamespace(input_features=result, computed_frames=k)


def install(engine, mode, *, short_dft=False):
    """Validate the original registered HF extractor before changing its call path."""
    from _full157.whisper_backend import CompactWhisper
    reference = engine.fe
    compact = CompactWhisper(reference, engine.torch)
    engine.fe = Spectral(engine, reference, mode, compact.frames, short_dft=short_dft)
