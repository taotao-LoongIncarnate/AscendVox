"""Whisper 16 kHz B1 CPU front-end. Replace only engine.fe with Front165(engine.fe)."""
from types import SimpleNamespace


class Front165:
    """The fullserve157 B1 call contract. No audio or per-request state is retained."""

    def __init__(self, fe):
        import numpy as np
        import torch

        expected = dict(sampling_rate=16000, n_fft=400, hop_length=160, n_samples=480000,
                        nb_max_frames=3000, feature_size=128, chunk_length=30, padding_value=0,
                        padding_side="right", return_attention_mask=False, dither=0)
        if any(getattr(fe, k, None) != v for k, v in expected.items()) or fe.mel_filters.shape != (201, 128):
            raise ValueError("expected undithered 128-bin Whisper with right padding")
        if torch.get_default_dtype() != torch.float32:
            raise ValueError("requires FP32 defaults")
        self.t, self.np = torch, np
        self.win = torch.hann_window(400, device="cpu", dtype=torch.float32)
        self.filters = torch.from_numpy(fe.mel_filters).to("cpu", torch.float32, copy=True).T

    def __call__(self, raw_speech, *, sampling_rate, return_tensors, padding, truncation):
        if (sampling_rate != 16000 or return_tensors != "pt" or padding != "max_length" or
                truncation is not False or len(raw_speech) != 1):
            raise ValueError("requires the full-window B1 call")
        x = raw_speech[0]
        if not (isinstance(x, self.np.ndarray) and x.dtype == self.np.float32 and
                x.ndim == 1 and 1 <= x.size <= 480000):
            raise ValueError("expected one normalized float32 waveform of 1..480000 samples")
        t = self.t
        # Frame j starts at 160*j-200. If k<3000, padding covers at least
        # 200 samples, including every reflection used by the retained frames.
        k = min(3000, (x.size+200+159)//160)
        # 3000 columns are retained in the baseline. Keep groups of four FFTs
        # complete, with the same one discarded frame, even for a short utterance.
        k = ((k + 3) // 4) * 4
        wave = t.zeros((1, k*160), dtype=t.float32, device="cpu")
        wave[0, :x.size].copy_(t.from_numpy(x))
        spectrum = t.stft(wave, 400, 160, window=self.win, center=True,
                          pad_mode="reflect", return_complex=True)[..., :-1]
        power = spectrum.abs().square_()
        if k < 3000:
            # Keep the baseline projection layout including its unused final frame.
            full = t.empty((1, 3001, 201), device="cpu", dtype=t.float32).transpose(1, 2)[..., :-1]
            full[..., :k].copy_(power)
            full[..., k:].zero_()
            power = full
        mel = self.filters @ power
        mel.clamp_min_(1.e-10).log10_()
        t.maximum(mel, mel.amax()-8.0, out=mel)
        mel.add_(4.).div_(4.)
        return SimpleNamespace(input_features=mel)
