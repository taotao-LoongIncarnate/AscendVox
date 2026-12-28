"""Optional Whisper log-Mel padding on the faster-whisper frame clock."""
from __future__ import annotations

import numpy as np

from audio.decode import RATE, pad_or_trim
from .shape import require


class MelWindows:
    """Represent one recording, never the model or a reusable device tensor.

    Continuous recordings share an STFT grid and a log-compression floor.
    Independently selected VAD and clip spans each have their own edges.
    """
    def __init__(self, fe, pcm, continuous):
        require((fe.sampling_rate, fe.hop_length, fe.n_fft, fe.nb_max_frames) ==
                (RATE, 160, 400, 3000) and getattr(fe, "dither", 0.) == 0.,
                "expected the registered Whisper STFT and no dither")
        self.hop = fe.hop_length
        self.width = fe.nb_max_frames
        self.window = np.hanning(fe.n_fft + 1)[:-1].astype(np.float32)
        self.filters = np.ascontiguousarray(fe.mel_filters.T, dtype=np.float32)
        require(self.filters.shape in ((80, 201), (128, 201)) and np.isfinite(self.filters).all(),
                "invalid registered mel filter bank")
        self.pcm = pcm
        self.continuous = continuous
        self._full = self._peak = None

    def _blocks(self, pcm, first, stop, padding=160):
        """Yield log-power blocks on one global STFT grid without full PCM copies."""
        floating = isinstance(pcm, np.ndarray)
        samples = pcm if floating else np.frombuffer(pcm, dtype="<i2")
        # The reference appends one hop of zeros, then reflects around both
        # ends. A local reflect pad at a 30 s cut would invent a discontinuity.
        last = len(samples) + padding - 1
        width = len(self.window)
        for i in range(first, stop, 1024):
            end = min(i + 1024, stop)
            a, b = i * self.hop - width // 2, (end - 1) * self.hop + width // 2
            if a >= 0 and b <= len(samples):
                view = samples[a:b]
            else:
                view = np.zeros(b - a, dtype=samples.dtype)
                left, right = max(a, 0), min(b, len(samples))
                if left < right:
                    view[left-a:right-a] = samples[left:right]
                # Reflect only the margins, including sub-window inputs.
                for lower, upper in ((a, min(0, b)), (max(a, last + 1), b)):
                    if lower < upper:
                        idx = np.arange(lower, upper)
                        src = idx % (2 * last)
                        src = np.minimum(src, 2 * last - src)
                        valid = src < len(samples)
                        view[idx[valid] - a] = samples[src[valid]]
            signal = view if floating else view.astype(np.float32) / 32768
            frames = np.lib.stride_tricks.sliding_window_view(signal, width)[::self.hop]
            require(len(frames) == end - i, "incomplete feature frame grid")
            spectrum = np.fft.rfft(frames * self.window, axis=1).astype(np.complex64)
            mel = self.filters @ np.square(np.abs(spectrum)).T
            np.maximum(mel, 1e-10, out=mel)
            np.log10(mel, out=mel)
            yield i - first, mel

    def _slice(self, pcm, first, stop, peak=None, padding=160):
        mel = np.empty((len(self.filters), stop - first), np.float32)
        for i, block in self._blocks(pcm, first, stop, padding):
            mel[:, i:i + block.shape[1]] = block
        if mel.size:
            np.maximum(mel, (mel.max() if peak is None else peak) - 8., out=mel)
            mel += 4.
            mel *= .25
        return mel

    def features(self, pcm):
        """Retain one guard frame for language detection and peak estimation."""
        return self._slice(pcm, 0, len(pcm) // (2 * self.hop) + 1)

    def row(self, start, end, *, detect=False):
        """Extract a bounded encoder input. Bounds are original sample offsets."""
        require(0 <= start < end <= len(self.pcm) // 2, "invalid feature interval")
        if self.continuous:
            lo, hi = start // self.hop, end // self.hop
            hi += int(detect and 2 * end == len(self.pcm))
            hi = min(hi, lo + self.width)
            total = len(self.pcm) // (2 * self.hop) + 1
            if total <= 2 * self.width + 1:
                if self._full is None:
                    self._full = self.features(self.pcm)
                value = self._full[:, lo:hi]
            else:
                # The dB floor depends on the peak over the complete recording.
                # Scan once, then recompute only the requested rows. Cache a
                # scalar instead of 80/128 channels for every 10 ms of audio.
                if self._peak is None:
                    self._peak = max(block.max() for _, block in self._blocks(self.pcm, 0, total))
                value = self._slice(self.pcm, lo, hi, self._peak)
        else:
            local = self.features(memoryview(self.pcm)[2*start:2*end])
            value = local if detect else local[:, :-1]
        return pad_or_trim(value, self.width)


class FeatureExtractor:
    """Public unpadded log-Mel extractor, independent of the model's decoding mode."""
    def __init__(self, feature_size=80, sampling_rate=RATE, hop_length=160, chunk_length=30, n_fft=400):
        require(feature_size in (80, 128) and
                (sampling_rate, hop_length, n_fft) == (RATE, 160, 400), "unsupported Whisper STFT")
        from transformers import WhisperFeatureExtractor
        self._configure(WhisperFeatureExtractor(feature_size=feature_size), chunk_length)

    @classmethod
    def from_registered(cls, fe):
        obj = cls.__new__(cls)
        obj._configure(fe, 30)
        return obj

    def _configure(self, fe, chunk_length):
        self._windows = MelWindows(fe, b"", False)
        # Keep the public filter table separate from model state.
        self.mel_filters = self._windows.filters = self._windows.filters.copy()
        self.sampling_rate, self.hop_length, self.n_fft = fe.sampling_rate, fe.hop_length, fe.n_fft
        self.time_per_frame = self.hop_length / self.sampling_rate
        self._duration(chunk_length)

    def _duration(self, seconds):
        require(type(seconds) in (int, float) and 1 / RATE <= seconds <= 30, "invalid chunk_length")
        self.chunk_length = seconds
        self.n_samples = int(seconds * self.sampling_rate)
        self.nb_max_frames = self.n_samples // self.hop_length

    def __call__(self, waveform, padding=160, chunk_length=None):
        """Return all frames. The default includes one trailing guard frame."""
        require(type(padding) is int and 0 <= padding <= 30 * RATE, "invalid feature padding")
        x = np.asarray(waveform)
        require(x.ndim == 1 and x.dtype.kind == "f" and
                np.isfinite(x).all(), "expected finite floating point mono audio")
        x = x.astype(np.float32, copy=False)
        require(np.isfinite(x).all(), "input outside float32 range")
        if chunk_length is not None:
            self._duration(chunk_length)
        frames = (len(x) + padding) // self.hop_length
        return self._windows._slice(x, 0, frames, padding=padding)
