"""Local, pinned Silero v6. Only the immutable ORT session is shared.

The 16 kHz frame contract and endpoint rules target faster-whisper 1.2.1.
No model or optional runtime is imported until this detector is selected.
"""
from __future__ import annotations

from copy import copy
from functools import lru_cache
from hashlib import sha256
from importlib import metadata, util
from pathlib import Path
import os
import stat

import numpy as np

SHA256 = "4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2"
SIZE = 1245151
VERSION = "1.32.0"
PROVIDER = "CPUExecutionProvider"
FRAME = 512
CONTEXT = 64
BLOCK = 10000


def load_model(path):
    """Authenticate every request before loading or reusing the in-memory model."""
    if not isinstance(path, (str, os.PathLike)) or "://" in str(path):
        raise ValueError("Silero requires a local ONNX file")
    file = Path(path).expanduser()
    try:
        if file.is_symlink() or not file.is_file():
            raise ValueError("Silero requires a regular local file without a terminal symlink")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(os.open(file, flags), "rb") as f:
            info = os.fstat(f.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size != SIZE:
                raise ValueError("unexpected Silero v6 file type or size")
            model = f.read(SIZE + 1)
    except OSError as exc:
        raise ValueError("cannot read the local Silero model") from exc
    if len(model) != SIZE or sha256(model).hexdigest() != SHA256:
        raise ValueError("Silero v6 SHA256 mismatch")
    return _session(model)


@lru_cache(maxsize=1)
def _session(model):
    try:
        dist = metadata.distribution("onnxruntime")
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError(f"Silero requires the optional CPU package onnxruntime=={VERSION}") from exc
    spec = util.find_spec("onnxruntime")
    expected = Path(dist.locate_file("onnxruntime/__init__.py"))
    if (dist.version != VERSION or not spec or not spec.origin or not expected.is_file()
            or expected.resolve() != Path(spec.origin).resolve()):
        raise RuntimeError(f"expected an isolated onnxruntime=={VERSION} installation")
    import onnxruntime as ort
    if ort.__version__ != VERSION or PROVIDER not in ort.get_available_providers():
        raise RuntimeError(f"Silero requires onnxruntime=={VERSION} with {PROVIDER}")
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = opts.intra_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.log_severity_level = 4
    session = ort.InferenceSession(model, sess_options=opts, providers=[PROVIDER])
    session.disable_fallback()
    if (session.get_providers() != [PROVIDER]
            or [x.name for x in session.get_inputs()] != ["input", "h", "c"]
            or [x.name for x in session.get_outputs()] != ["speech_probs", "hn", "cn"]):
        raise RuntimeError("unexpected Silero graph or execution provider")
    return session


class Detector:
    """Recurrent and endpoint state private to one recording on its sample clock."""

    def __init__(self, options):
        self.high = options.threshold
        self.low = (max(self.high - .15, .01) if options.neg_threshold is None else options.neg_threshold)
        self.minimum = 16 * options.min_speech_duration_ms
        self.silence = 16 * options.min_silence_duration_ms
        self.pad = 16 * options.speech_pad_ms
        self.limit = 16000 * options.max_speech_duration_s - FRAME - 2 * self.pad
        if self.limit < 0:
            raise ValueError("Silero window must allow one 512-sample frame and both speech margins")
        self.session = load_model(options.silero_model)
        self.reset()

    def reset(self, offset=0):
        self.h = np.zeros((1, 1, 128), dtype=np.float32)
        self.c = np.zeros_like(self.h)
        self.context = np.zeros(CONTEXT, dtype=np.float32)
        self.position = offset
        self.origin = offset
        self.start = self.pause = self.split = self.resume = None
        self.previous = self.waiting = None

    def _probabilities(self, samples, final):
        count, tail = divmod(len(samples), FRAME)
        if not final and tail:
            raise ValueError("Silero needs complete frames before flush")
        count += int(final)
        if not 1 <= count <= BLOCK:
            raise ValueError("invalid Silero block size")
        block = np.zeros((count, FRAME), dtype=np.float32)
        block.reshape(-1)[:len(samples)] = samples
        if samples.dtype.kind == "i":
            block *= 1 / 32768
        if final:
            # 1.2.1 adds a final frame even at an exact boundary. Its previous-
            # context rotation clears the last 64 samples of that padded frame.
            block[-1, -CONTEXT:] = 0
        x = np.empty((count, FRAME + CONTEXT), dtype=np.float32)
        x[:, CONTEXT:] = block
        x[0, :CONTEXT] = self.context
        x[1:, :CONTEXT] = block[:-1, -CONTEXT:]
        probabilities, h, c = self.session.run(None, {"input": x, "h": self.h, "c": self.c})
        if (any(not isinstance(a, np.ndarray) or a.dtype != np.float32 or a.shape != shape
                or not np.isfinite(a).all()
                for a, shape in ((probabilities, (count,)), (h, (1, 1, 128)), (c, (1, 1, 128))))
                or probabilities.min() < 0 or probabilities.max() > 1):
            raise RuntimeError("invalid Silero probabilities or recurrent state")
        self.h, self.c = h, c
        self.context = block[-1, -CONTEXT:].copy()
        return probabilities

    def _left(self, start):
        if self.previous is None:
            return max(self.origin, start - self.pad)
        return start - min(self.pad, (start - self.previous) // 2)

    @property
    def keep_from(self):
        """Oldest sample still needed for the next accepted interval."""
        if self.waiting is not None:
            return self.waiting[0]
        return self._left(self.start if self.start is not None else self.position)

    def _emit(self, out, next_start=None, end=None):
        left, right = self.waiting
        if next_start is None:
            finish = min(end, right + self.pad)
        else:
            finish = right + min(self.pad, (next_start - right) // 2)
        out.append((left, finish))
        self.waiting = None

    def _finish(self, out, end, *, forced=False):
        if forced or end - self.start > self.minimum:
            if self.waiting is not None:
                self._emit(out, next_start=self.start)
            self.waiting = (self._left(self.start), end)
            self.previous = end
        self.start = self.pause = self.split = self.resume = None

    def _step(self, out, score):
        pos = self.position
        self.position += FRAME
        if score >= self.high:
            if self.start is None:
                self.start = pos
                return
            if self.pause is not None:
                if self.split is not None and (self.resume is None or self.resume < self.split):
                    self.resume = pos
                self.pause = None
        if self.start is None:
            return
        if pos - self.start > self.limit:
            # Prefer the most recent qualifying silence over a hard cut.
            if self.split is None:
                self._finish(out, pos, forced=True)
                return
            restart = self.resume if self.resume is not None and self.resume >= self.split else None
            self._finish(out, self.split, forced=True)
            self.start = restart
        if self.start is not None and score < self.low:
            if self.pause is None:
                self.pause = pos
            elapsed = pos - self.pause
            if elapsed > 98 * 16:
                self.split = self.pause
            if elapsed >= self.silence:
                self._finish(out, self.pause)

    def advance(self, samples, *, final=False, preview=False):
        if preview:
            # All arrays held here are replaced, never updated in place.
            return copy(self).advance(samples, final=True)
        stop = self.position + len(samples)
        out = []
        for score in self._probabilities(samples, final):
            self._step(out, score)
        if final:
            if self.start is not None:
                self._finish(out, stop)
            if self.waiting is not None:
                self._emit(out, end=stop)
            self.position = stop
        elif self.waiting is not None:
            # Padding can be published once the next turn is guaranteed to
            # survive minimum-duration filtering, or the two margins are disjoint.
            candidate = self.position if self.start is None else self.start
            shortest = self.position if self.pause is None else self.pause
            if candidate - self.previous >= 2 * self.pad or shortest - candidate > self.minimum:
                self._emit(out, next_start=candidate)
        return out


def detect(samples, options):
    model = Detector(options)
    n = BLOCK * FRAME
    out = []
    while len(samples) >= n:
        out.extend(model.advance(samples[:n]))
        samples = samples[n:]
    out.extend(model.advance(samples, final=True))
    return out
