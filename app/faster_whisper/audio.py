"""File decoder for the local Ascend compatibility API. No URL inputs."""
from __future__ import annotations

import io
import os
from pathlib import Path
import wave
import numpy as np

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


def _wave(fp):
    with wave.open(fp, "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (RATE,1,2):
            raise ValueError("requires resampling")
        n = w.getnframes()
        raw = w.readframes(n)
        if len(raw) != 2*n:
            raise EOFError("short WAV payload")
        return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768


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


def decode_audio(input_file, sampling_rate=RATE, split_stereo=False):
    """Decode a local file, encoded bytes, binary stream or 16 kHz mono ndarray."""
    if sampling_rate != RATE or split_stereo:
        raise ValueError("this build outputs 16000 Hz mono only")
    if isinstance(input_file, np.ndarray):
        return _normalise_array(input_file)
    src = _source(input_file)
    fp = src.open("rb") if isinstance(src, Path) else src
    with fp:
        try:
            return _wave(fp)
        except (wave.Error, ValueError):
            fp.seek(0)
        try:
            import av
        except ImportError:
            # Lossless local fallback for hosts running outside the image.
            try:
                import soundfile as sf
            except ImportError as e:
                raise RuntimeError("install PyAV for compressed or multichannel input") from e
            x, sr = sf.read(fp, dtype="float32", always_2d=True)
            if sr != RATE:
                try:
                    import scipy.signal as signal
                    from math import gcd
                except ImportError as e:
                    raise RuntimeError("install PyAV or SciPy to resample") from e
                scale = gcd(int(sr), RATE)
                x = signal.resample_poly(x, RATE//scale, int(sr)//scale, axis=0)
            return _normalise_array(x.mean(1).clip(-1,1))
        # Force custom IO. Disallow network and nested playlist protocols in FFmpeg.
        frames = []
        with av.open(fp, mode="r", options={"protocol_whitelist":"pipe,fd",
                     "format_whitelist":"wav,flac,ogg,mp3,matroska,webm,mov,mp4,m4a,3gp,3g2,mj2,aac,aiff,asf,amr,opus,au"}) as source:
            if not source.streams.audio:
                raise ValueError("no audio stream")
            resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)
            for frame in source.decode(audio=0):
                frame.pts = None
                frames.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(frame))
            frames.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(None))
        if not frames:
            return np.empty(0, dtype=np.float32)
        return np.concatenate(frames).astype(np.float32) / 32768


def pcm16(audio):
    samples = decode_audio(audio)
    return np.rint(samples * 32768).clip(-32768,32767).astype("<i2").tobytes()
