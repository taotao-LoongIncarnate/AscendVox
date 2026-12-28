"""Compose approved spoken clips locally. No DTMF tones or network access."""
from array import array
from collections.abc import Mapping
import re
import sys
import wave

from .telephony import CODECS, TelephonyEncoder


_KEYS = "0123456789*#+"
_SEQUENCE = re.compile(r"\+?[0-9*#]+(?:[ -][0-9*#]+)*")


def _prepare(pcm):
    if not isinstance(pcm, bytes) or len(pcm) % 2 or not 0 < len(pcm) <= 5 * 48000:
        raise ValueError("expected 24 kHz PCM16LE recordings, up to five seconds")
    samples = array("h", pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    # Retain 20 ms outside the first and last active 10 ms windows. Taper
    # only the edges and leave more zero context than the FIR's 60 samples.
    onset = end = None
    for pos in range(0, len(samples), 240):
        window = samples[pos:pos+240]
        if sum(x*x for x in window) >= 128**2 * len(window):
            if onset is None:
                onset = pos
            end = pos + len(window)
    if onset is None:
        raise ValueError("no audible signal in recording")
    clip = samples[max(0, onset-480):end+480]
    ramp = min(96, len(clip)//2)
    for i in range(ramp):
        clip[i] = round(clip[i] * i / ramp)
        clip[-i-1] = round(clip[-i-1] * i / ramp)
    if sys.byteorder != "little":
        clip.byteswap()
    # Align the decimator phase for byte-identical whole-phrase encoding.
    return bytes(192) + clip.tobytes() + bytes(192 + 2 * (-len(clip) % 3))


class _ClipAudio:
    def __init__(self, clips, codec):
        self._clips = clips
        self.codec = codec
        self.sample_rate = 24000 if codec is None else 8000
        self.sample_width = 1 if codec in ("mulaw", "alaw") else 2

    def __iter__(self):
        return iter(self._clips)


class _ClipBank:
    @classmethod
    def from_wavs(cls, paths, **options):
        """Load a mapping from labels to approved 24 kHz mono WAV files."""
        clips = {}
        for key, path in paths.items():
            with wave.open(str(path), "rb") as source:
                frames = source.getnframes()
                if source.getparams()[:3] != (1, 2, 24000) or frames > 5 * 24000:
                    raise ValueError("expected 24 kHz mono PCM16 WAV, up to five seconds")
                data = source.readframes(frames)
                if len(data) != 2 * frames:
                    raise ValueError("truncated recording")
                clips[key] = data
        return cls(clips, **options)

    def __init__(self, clips, codec, gap_ms, group_gap_ms):
        if codec not in CODECS:
            raise ValueError("expected mulaw, alaw or pcm_s16le")
        if (type(gap_ms) is not int or type(group_gap_ms) is not int
                or not 0 <= gap_ms <= group_gap_ms <= 5000):
            raise ValueError("expected 0 <= gap_ms <= group_gap_ms <= 5000")
        self._codec = codec
        self._pcm = {key: _prepare(data) for key, data in clips.items()}
        self._encoded = {}
        for key, data in self._pcm.items():
            encoder = TelephonyEncoder(codec)
            self._encoded[key] = encoder.feed(data) + encoder.finish()
        silence = {"mulaw": b"\xff", "alaw": b"\xd5", "pcm_s16le": b"\0\0"}[codec]
        for key, ms in (("", gap_ms), (" ", group_gap_ms)):
            self._pcm[key] = bytes(48 * ms)
            self._encoded[key] = silence * (8 * ms)

    @property
    def codec(self):
        return self._codec

    @staticmethod
    def _compose(groups, table, codec):
        chunks = []
        for group in groups:
            if chunks:
                chunks.append(table[" "])
            for i, key in enumerate(group):
                if i:
                    chunks.append(table[""])
                chunks.append(table[key])
        return _ClipAudio(tuple(chunks), codec)


class SpokenKeypad(_ClipBank):
    """A reusable, in-memory bank of spoken digits and optional *, # and +.

    Supply approved mono PCM16LE bytes at 24 kHz. Prepare one bank per
    speaker and codec. No sequence is sent to the synthesis service.
    """

    def __init__(self, clips, *, codec="mulaw", gap_ms=80, group_gap_ms=220):
        if not isinstance(clips, Mapping) or not clips or not set(clips) <= set(_KEYS):
            raise ValueError("expected a mapping of keypad symbols to recordings")
        super().__init__(clips, codec, gap_ms, group_gap_ms)

    def _read(self, sequence, table, codec):
        # Validate the entire sequence before making the first clip available.
        if (not isinstance(sequence, str) or not _SEQUENCE.fullmatch(sequence)
                or set(sequence).difference(" -", table)):
            raise ValueError("invalid sequence or missing key recording")
        return self._compose(sequence.replace("-", " ").split(" "), table, codec)

    def pcm(self, sequence):
        """Return iterable 24 kHz mono PCM16LE for local playback or a WAV."""
        return self._read(sequence, self._pcm, None)

    def telephony(self, sequence):
        """Return iterable encoded 8 kHz audio suitable for telephony_frames."""
        return self._read(sequence, self._encoded, self._codec)


# Spoken amounts use integer minor units throughout. Optional recordings for
# an entire group (for example "205") preserve the speaker's phrasing.
_CURRENCY = {
    "NGN": (("naira", "naira"), ("kobo", "kobo")),
    "GHS": (("cedi", "cedis"), ("pesewa", "pesewas")),
}
_SCALES = ((1_000_000, "million"), (1000, "thousand"))
_BASIC = tuple(map(str, (*range(20), *range(20, 100, 10)))) + ("and", "hundred", "thousand", "million")


class SpokenAmount(_ClipBank):
    """Read a naira or cedi amount locally using approved English recordings.

    Bind one currency and one voice to each bank. Input is always a count of
    kobo or pesewas. No conversion from floating-point prices takes place.
    """

    @staticmethod
    def vocabulary(currency):
        """Return the clip labels sufficient for all supported amounts."""
        if not isinstance(currency, str) or currency not in _CURRENCY:
            raise ValueError("expected NGN or GHS")
        major, minor = _CURRENCY[currency]
        return _BASIC + tuple(dict.fromkeys(major + minor))

    def __init__(self, clips, *, currency, codec="mulaw", gap_ms=20, group_gap_ms=100):
        required = self.vocabulary(currency)
        if not isinstance(clips, Mapping) or not clips or any(
                k not in required and (not isinstance(k, str) or not re.fullmatch("[1-9][0-9]{1,2}", k))
                for k in clips):
            raise ValueError("expected amount labels for the selected currency")
        self._currency = currency
        super().__init__(clips, codec, gap_ms, group_gap_ms)

    @property
    def currency(self):
        return self._currency

    def _group(self, number):
        # At most three digits. Prefer a complete group, then its components.
        if str(number) in self._pcm or number < 20:
            return (str(number),)
        if number < 100:
            tens, ones = divmod(number, 10)
            return (str(10 * tens),) + ((str(ones),) if ones else ())
        hundreds, rest = divmod(number, 100)
        return (str(hundreds), "hundred") + (("and",) + self._group(rest) if rest else ())

    def plan(self, *, minor_units):
        """Return tuples of local clip keys separated by a group pause."""
        if type(minor_units) is not int or not 0 <= minor_units < 100_000_000_000:
            raise ValueError("expected a nonnegative integer below 100 billion minor units")
        whole, remainder = divmod(minor_units, 100)
        major, minor = _CURRENCY[self.currency]
        groups = []
        if whole or not remainder:
            n = whole
            for scale, word in _SCALES:
                value, n = divmod(n, scale)
                if value:
                    groups.append(self._group(value) + (word,))
            if n or not groups:
                join = ("and",) if groups and n < 100 else ()
                groups.append(join + self._group(n))
            groups[-1] += (major[0 if whole == 1 else 1],)
        if remainder:
            join = ("and",) if whole else ()
            groups.append(join + self._group(remainder) + (minor[0 if remainder == 1 else 1],))
        if any(key not in self._pcm for group in groups for key in group):
            raise ValueError("missing amount recording")
        return tuple(groups)

    def pcm(self, *, minor_units):
        """Return 24 kHz mono PCM16LE blocks."""
        return self._compose(self.plan(minor_units=minor_units), self._pcm, None)

    def telephony(self, *, minor_units):
        """Return 8 kHz blocks suitable for telephony_frames."""
        return self._compose(self.plan(minor_units=minor_units), self._encoded, self.codec)
