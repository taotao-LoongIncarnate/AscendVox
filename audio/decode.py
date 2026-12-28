"""Decode local audio. Inference consumes mono 16 kHz PCM, never URLs."""
from __future__ import annotations

from contextlib import closing, nullcontext
import io
from itertools import islice
import os
from pathlib import Path
import wave

import numpy as np

from .subtitles import format_timestamp

RATE = 16000


def _normalise_array(data):
    a = np.asarray(data)
    if a.ndim != 1:
        raise ValueError("use a mono array sampled at 16000 Hz")
    if a.dtype.kind == "i" and a.dtype.itemsize == 2:
        return a.astype(np.float32) / 32768
    if a.dtype.kind != "f" or not np.isfinite(a).all():
        raise ValueError("expected finite floating point audio or signed int16")
    if a.size and (a.min() < -1.0001 or a.max() > 1.0001):
        raise ValueError("normalize float PCM to [-1,1]")
    return np.ascontiguousarray(a, dtype=np.float32)


def _wave(fp, rate, stereo):
    """Preserve samples bit for bit for same-rate PCM16 with no remix."""
    channels = 2 if stereo else 1
    with wave.open(fp, "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (rate, channels, 2):
            raise ValueError("requires resampling")
        n = w.getnframes()
        raw = w.readframes(n)
        if len(raw) != 2 * n * channels:
            raise EOFError("short WAV payload")
        return _channels(np.frombuffer(raw, dtype="<i2"), stereo)


def _channels(samples, stereo):
    values = samples.astype(np.float32) / 32768
    return (values[::2], values[1::2]) if stereo else values


def _source(audio):
    if isinstance(audio, (bytes, bytearray, memoryview)):
        return io.BytesIO(audio)
    if hasattr(audio, "read"):
        data = audio.read()
        if not isinstance(data, bytes):
            raise ValueError("provide a binary audio stream")
        return io.BytesIO(data)
    if not isinstance(audio, (str, os.PathLike)) or "://" in os.fspath(audio):
        raise ValueError("provide a local audio file")
    p = Path(audio).expanduser().resolve(strict=True)
    if not p.is_file():
        raise ValueError("regular audio file required")
    return p


def _soundfile(fp, rate, stereo):
    """Fallback on hosts outside the image which only have libsndfile."""
    try:
        import soundfile as sf
    except ImportError as e:
        raise RuntimeError("install PyAV for compressed or multichannel input") from e
    x, sr = sf.read(fp, dtype="float32", always_2d=True)
    if sr != rate:
        try:
            import scipy.signal as signal
            from math import gcd
        except ImportError as e:
            raise RuntimeError("install PyAV or SciPy to resample") from e
        scale = gcd(int(sr), rate)
        x = signal.resample_poly(x, rate // scale, int(sr) // scale, axis=0)
    if stereo:
        if x.shape[1] > 2:
            raise RuntimeError("install PyAV to remix surround sound to stereo")
        return tuple(_normalise_array(x[:, i].clip(-1, 1)) for i in (0, -1))
    return _normalise_array(x.mean(1).clip(-1, 1))


def decode_audio(input_file, sampling_rate=RATE, split_stereo=False):
    """Decode local files, encoded bytes or streams to float32.

    split_stereo returns (left, right). Bare arrays lack sample-rate metadata
    and must already be 16 kHz mono, as required by WhisperModel.transcribe.
    """
    if type(sampling_rate) is not int or not 1 <= sampling_rate <= 384000:
        raise ValueError("invalid sampling_rate")
    if type(split_stereo) is not bool:
        raise ValueError("split_stereo must be boolean")
    if isinstance(input_file, np.ndarray):
        if sampling_rate != RATE or split_stereo:
            raise ValueError("arrays must already be 16 kHz mono")
        return _normalise_array(input_file)
    src = _source(input_file)
    fp = src.open("rb") if isinstance(src, Path) else src
    with fp:
        try:
            return _wave(fp, sampling_rate, split_stereo)
        except (wave.Error, ValueError):
            fp.seek(0)
        try:
            import av
        except ImportError:
            return _soundfile(fp, sampling_rate, split_stereo)
        raw = io.BytesIO()
        for frame in _resampled(av, fp, sampling_rate, split_stereo):
            raw.write(frame)
        return _channels(np.frombuffer(raw.getbuffer(), dtype="<i2"), split_stereo)


def _resampled(av, fp, rate, stereo):
    # Custom IO only. Disallow network and nested playlist protocols.
    options = {"protocol_whitelist": "pipe,fd",
               "format_whitelist": "wav,flac,ogg,mp3,matroska,webm,mov,mp4,m4a,3gp,3g2,mj2,aac,aiff,asf,amr,opus,au"}
    # Legacy recording tags need not be UTF-8. Only relax metadata decoding.
    with av.open(fp, mode="r", options=options, metadata_errors="ignore") as source:
        if not source.streams.audio:
            raise ValueError("no audio stream")
        resampler = av.AudioResampler(format="s16", layout="stereo" if stereo else "mono", rate=rate)
        for frame in source.decode(audio=0):
            frame.pts = None
            for converted in resampler.resample(frame):
                yield converted.to_ndarray()
        for converted in resampler.resample(None):
            yield converted.to_ndarray()


def iter_audio(input_file, chunk_samples=RATE):
    """Yield bounded 16 kHz mono float32 arrays, including the last partial chunk.

    Files are read progressively. For live PCM16LE bytes feed a model stream
    directly. Binary file-like inputs retain ownership of their handles.
    """
    if type(chunk_samples) is not int or not 1 <= chunk_samples <= 30 * RATE:
        raise ValueError("chunk_samples must cover at most 30 seconds")
    if isinstance(input_file, np.ndarray):
        if input_file.ndim != 1:
            raise ValueError("expected 16 kHz mono audio")
        for i in range(0, len(input_file), chunk_samples):
            yield _normalise_array(input_file[i:i + chunk_samples])
        return
    if hasattr(input_file, "read"):
        if not getattr(input_file, "seekable", lambda: False)():
            raise ValueError("use a seekable file or pass live PCM chunks to transcribe_stream")
        opened = nullcontext(input_file)
    else:
        src = _source(input_file)
        opened = src.open("rb") if isinstance(src, Path) else src
    with opened as fp:
        start = fp.tell()
        try:
            wav = wave.open(fp, "rb")
        except wave.Error:
            wav = None
        if wav is not None:
            with wav:
                if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (RATE, 1, 2):
                    remaining = wav.getnframes()
                    while remaining:
                        size = min(remaining, chunk_samples)
                        raw = wav.readframes(size)
                        if len(raw) != 2 * size:
                            raise EOFError("short WAV payload")
                        yield _channels(np.frombuffer(raw, dtype="<i2"), False)
                        remaining -= size
                    return
        fp.seek(start)
        try:
            import av
        except ImportError as e:
            raise RuntimeError("install PyAV for progressive decoding of this format") from e
        pending = bytearray()
        for frame in _resampled(av, fp, RATE, False):
            data = memoryview(frame).cast("B")
            while data:
                n = min(2 * chunk_samples - len(pending), len(data))
                pending.extend(data[:n])
                data = data[n:]
                if len(pending) == 2 * chunk_samples:
                    yield _channels(np.frombuffer(pending, dtype="<i2"), False)
                    pending.clear()
        if pending:
            yield _channels(np.frombuffer(pending, dtype="<i2"), False)


def pcm16(audio):
    if isinstance(audio, np.ndarray) and audio.ndim == 1 and audio.dtype.kind == "i" and audio.dtype.itemsize == 2:
        return audio.astype("<i2", copy=False).tobytes()
    samples = decode_audio(audio)
    return np.rint(samples * 32768).clip(-32768,32767).astype("<i2").tobytes()


def detection_prefix(audio, windows):
    """Read at most N complete Whisper windows for direct language detection."""
    samples = 30 * RATE * windows
    if isinstance(audio, np.ndarray):
        if audio.ndim != 1:
            raise ValueError("expected 16 kHz mono audio")
        return pcm16(audio[:samples])
    if hasattr(audio, "read") and not getattr(audio, "seekable", lambda: False)():
        # Preserve the non-seekable input accepted by the one-shot decoder.
        return pcm16(audio)[:2 * samples]
    if hasattr(audio, "read"):
        start = audio.tell()
    try:
        with closing(iter_audio(audio, chunk_samples=30 * RATE)) as chunks:
            return b"".join(pcm16(chunk) for chunk in islice(chunks, windows))
    except RuntimeError as exc:
        if not isinstance(exc.__cause__, ImportError):
            raise
        # Outside the release, libsndfile may be the only available decoder.
        if hasattr(audio, "read"):
            audio.seek(start)
        return pcm16(audio)[:2 * samples]


def pad_or_trim(array, length=3000, *, axis=-1):
    """Right-pad or truncate the requested feature axis, preserving dtype."""
    data = np.asarray(array)
    if type(length) is not int or length < 0:
        raise ValueError("length must be a nonnegative integer")
    if type(axis) is not int or not -data.ndim <= axis < data.ndim:
        raise ValueError("invalid padding axis")
    width = length - data.shape[axis]
    if width == 0:
        return data
    if width > 0:
        padding = [(0, 0)] * data.ndim
        padding[axis] = (0, width)
        return np.pad(data, padding)
    slices = [slice(None)] * data.ndim
    slices[axis] = slice(length)
    return data[tuple(slices)]
