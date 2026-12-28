"""Convert ordered mono 8 kHz phone payloads to 16 kHz PCM16LE without a container."""

from array import array
import math
import operator
import sys


def _pcma(b):
    b ^= 0x55
    segment = (b >> 4) & 7
    level = (b & 15) << 4
    value = (level + 264) << (segment - 1) if segment else level + 8
    return value if b & 128 else -value


def _pcmu(b):
    b ^= 0xff
    value = ((((b & 15) << 3) + 132) << ((b >> 4) & 7)) - 132
    return -value if b & 128 else value


_DECODERS = {key: tuple(fn(b) for b in range(256)) for key, fn in (("pcma", _pcma), ("pcmu", _pcmu))}
# Odd phase of a centered 129-tap Blackman halfband interpolator. Q20 constants
# keep packet boundaries, host libm and endianness out of the decoded signal.
_HALF = (666885, -220544, 130247, -90844, 68442, -53803, 43381, -35527,
         29370, -24405, 20323, -16922, 14061, -11643, 9594, -7858,
         6389, -5151, 4113, -3247, 2531, -1944, 1468, -1085,
         782, -545, 363, -228, 130, -63, 22, -2)
_KERNEL = _HALF[::-1] + _HALF


def _dot(a, b):
    return sum(map(operator.mul, a, b))


_dot = getattr(math, "sumprod", _dot)


def _scalar(data, codec, history):
    if codec == "s16le":
        pcm = array("h", data)
        if sys.byteorder == "big":
            pcm.byteswap()
        return history + pcm.tolist()
    return history + list(map(_DECODERS[codec].__getitem__, data))


def _interpolate(signal, count):
    out = array("h", [0]) * (2 * count)
    clipped = 0
    for i in range(count):
        out[2*i] = signal[31+i]
        value = _dot(_KERNEL, signal[i:i+64])
        value = (value + (1 << 19) - (value < 0)) >> 20
        if value < -32768 or value > 32767:
            value = max(-32768, min(32767, value))
            clipped += 1
        out[2*i+1] = value
    if sys.byteorder == "big":
        out.byteswap()
    return out.tobytes(), clipped


class PhoneDecoder:
    """One continuous 8 kHz source. Caller handles transport, packet ordering and loss.

    feed() emits raw PCM16LE as soon as 32 samples of right context are available.
    Pass final=True once, even for an empty last packet, to emit the retained tail.
    Input and output counters use 8 kHz and 16 kHz respectively. Single writer.
    """

    def __init__(self, codec, *, backend="auto"):
        if codec not in ("pcma", "pcmu", "s16le"):
            raise ValueError("use pcma, pcmu or s16le at 8000 Hz")
        if backend not in ("auto", "python", "numpy"):
            raise ValueError("use auto, python or numpy")
        self.codec = codec
        self._width = 2 if codec == "s16le" else 1
        self.samples_in = self.samples_out = self.clipped = 0
        self.closed = False
        self._np = None
        if backend != "python":
            try:
                import numpy as np
            except ImportError:
                if backend == "numpy":
                    raise
            else:
                self._np = np
        if self._np is None:
            self.backend = "python"
            self._history = [0] * 31
        else:
            self.backend = "numpy"
            self._history = np.zeros(31, dtype=np.int16)
            self._zeros = np.zeros(32, dtype=np.int16)
            if self._width == 1:
                self._lookup = np.asarray(_DECODERS[codec], dtype=np.int16)
            # Exact integer products and sums well below 2**53, including saturation cases.
            self._kernel = np.asarray(_KERNEL, dtype=np.float64)

    def _vector(self, data, final):
        np = self._np
        decoded = (np.frombuffer(data, dtype="<i2") if self._width == 2
                   else self._lookup[np.frombuffer(data, dtype=np.uint8)])
        signal = np.concatenate((self._history, decoded, self._zeros) if final else (self._history, decoded))
        count = max(0, len(signal) - 63)
        if not count:
            return b"", 0, signal
        accum = np.correlate(signal, self._kernel, "valid").astype(np.int64)
        odd = (accum + (1 << 19) - (accum < 0)) >> 20
        clipped = int(np.count_nonzero((odd < -32768) | (odd > 32767)))
        out = np.empty(2*count, dtype="<i2")
        out[::2] = signal[31:31+count]
        out[1::2] = np.clip(odd, -32768, 32767)
        return out.tobytes(), clipped, signal[count:].copy()

    def feed(self, payload, *, start_sample=None, final=False):
        """Accept at most one second. A supplied start_sample must equal samples_in."""
        if self.closed:
            raise ValueError("phone decoder is closed")
        if type(final) is not bool or not isinstance(payload, bytes) or len(payload) % self._width:
            raise ValueError("use complete phone samples in bytes and a boolean final")
        count = len(payload) // self._width
        if count > 8000 or (not count and not final):
            raise ValueError("send 1 to 8000 samples or an empty final")
        if start_sample is not None and (type(start_sample) is not int or start_sample != self.samples_in):
            raise ValueError("unexpected 8000 Hz start_sample")
        if self._np is None:
            signal = _scalar(payload, self.codec, self._history)
            if final:
                signal += [0] * 32
            valid = max(0, len(signal) - 63)
            result, clipped = _interpolate(signal, valid)
            history = signal[valid:]
        else:
            result, clipped, history = self._vector(payload, final)
        self._history = None if final else history
        self.closed = final
        self.samples_in += count
        self.samples_out += len(result) // 2
        self.clipped += clipped
        return result
