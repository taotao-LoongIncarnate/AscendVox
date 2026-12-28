"""Streaming 24 kHz mono PCM16LE to 8 kHz telephony audio, standard library only."""
from array import array
import math
import struct
import sys


CODECS = ("mulaw", "alaw", "pcm_s16le")


def _mulaw(sample):
    # G.711 mu-law uses signed 14-bit input and a bias of 33 in that domain.
    magnitude = abs(sample >> 2) + 33
    if magnitude > 8191:
        magnitude = 8191
    exponent = magnitude.bit_length() - 6
    mantissa = (magnitude >> (exponent + 1)) & 15
    return ((exponent << 4) | mantissa) ^ (0x7f if sample < 0 else 0xff)


def _alaw(sample):
    # A-law uses the one's complement of negative inputs before truncation.
    magnitude = (~sample if sample < 0 else sample) >> 3
    exponent = magnitude.bit_length() - 5 if magnitude >= 32 else 0
    mantissa = (magnitude >> (exponent or 1)) & 15
    return ((exponent << 4) | mantissa) ^ (0x55 if sample < 0 else 0xd5)


_RADIUS = 60
_SHIFT = 24
_PAD = bytes(2 * _RADIUS)
_BLOCK = 480  # work bound in output frames, never a minimum packet size


def _taps():
    """Blackman-windowed 4 kHz low pass. Keep exact zeros and unity DC gain in Q24."""
    half = []
    for i in range(1, _RADIUS + 1):
        angle = math.pi * i / _RADIUS
        window = 0.42 + 0.5 * math.cos(angle) + 0.08 * math.cos(2 * angle)
        half.append(window * math.sin(math.pi * i / 3) / (math.pi * i) if i % 3 else 0.)
    unit = (1 << _SHIFT) / (1 / 3 + 2 * sum(half))
    half = [round(unit * c) for c in half]
    return half[::-1] + [(1 << _SHIFT) - 2 * sum(half)] + half


# Every third tap is zero except the center. Convolve the two remaining
# phases in native bigint arithmetic: one coefficient per base-2**64 digit.
# Each input is biased by 32768. The FIR's absolute gain is below 3, so
# every partial sum is below 2**42 in magnitude. Bias *all* digits to avoid
# carries or borrows between them, cancel the input bias and round once.
_TAPS = _taps()
_CENTER = _TAPS[_RADIUS]
_PHASES = tuple(sum(tap << (64 * i) for i, tap in enumerate(_TAPS[p::3][::-1])) for p in (1, 2))
_EDGE = 2 * _RADIUS // 3 - 1
_DIGITS = _BLOCK + 2 * _EDGE
_BIAS = (1 << 63) - (32768 << _SHIFT) + (1 << (_SHIFT - 1))
_OFFSETS = _BIAS * (((1 << (64 * _DIGITS)) - 1) // ((1 << 64) - 1))
_FLIP = bytes(n ^ 128 for n in range(256))


def _phase(pcm, start):
    low = pcm[start::6]
    digits = bytearray(8 * len(low))
    digits[::8] = low
    digits[1::8] = pcm[start + 1::6].translate(_FLIP)
    return int.from_bytes(digits, "little")


def _decimate(pcm, frames):
    """Emit output centers at input indices 0, 3, 6, ... using both context wings."""
    for pos in range(0, frames, _BLOCK):
        n = min(_BLOCK, frames - pos)
        start = 6 * pos
        end = start + 6 * (n - 1) + 2 * len(_TAPS)
        region = pcm[start:end]
        centers = region[2 * _RADIUS:2 * _RADIUS + 6 * n]
        sums = _phase(region, 2) * _PHASES[0] + _phase(region, 4) * _PHASES[1]
        sums += (_phase(centers, 0) * _CENTER) << (64 * _EDGE)
        offsets = _OFFSETS >> (64 * (_BLOCK - n))
        words = (sums + offsets).to_bytes(8 * (n + 2 * _EDGE), "little")
        for digit in struct.unpack_from(f"<{n}Q", words, 8 * _EDGE):
            sample = (digit - (1 << 63)) >> _SHIFT
            yield -32768 if sample < -32768 else 32767 if sample > 32767 else sample


class TelephonyEncoder:
    """One encoder per utterance. Feed arbitrary byte fragments, then finish once."""
    sample_rate = 8000

    def __init__(self, codec):
        if codec not in CODECS:
            raise ValueError("unsupported telephony codec")
        self.codec = codec
        self.sample_width = 2 if codec == "pcm_s16le" else 1
        self._history = _PAD

    def feed(self, data: bytes) -> bytes:
        """Output complete frames as soon as 60 future input samples are available."""
        if self._history is None:
            raise ValueError("telephony stream finished")
        pcm = self._history + data
        available = len(pcm) // 2 - 2 * _RADIUS
        if available <= 0:
            self._history = pcm
            return b""
        frames = (available + 2) // 3
        self._history = pcm[6 * frames:]
        samples = _decimate(pcm, frames)
        if self.codec == "mulaw":
            return bytes(map(_mulaw, samples))
        if self.codec == "alaw":
            return bytes(map(_alaw, samples))
        output = array("h", samples)
        if sys.byteorder != "little":
            output.byteswap()
        return output.tobytes()

    def finish(self) -> bytes:
        """Zero-extend the right edge, yielding ceil(total input frames / 3) in total."""
        if self._history is None:
            raise ValueError("telephony stream finished")
        try:
            if len(self._history) % 2:
                raise ValueError("incomplete PCM16 sample")
            return self.feed(_PAD)
        finally:
            self._history = None
