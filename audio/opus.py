"""Streaming 24 kHz mono PCM16LE to Ogg Opus with the kit's libsndfile."""
import io
import sys


class OpusUnavailable(RuntimeError):
    """The local libsndfile does not expose the required Opus encoder."""


def _compact(data):
    """Remove libsndfile's editable tag padding before sending the first page.

    The live stream never edits metadata. Only rewrite an uncontinued, empty
    OpusTags packet followed by zero padding, and keep the vendor string.
    """
    if data[:4] != b"OggS" or data[26:36] != b"\x01\x13OpusHead":
        return data
    head, rest = data[:47], data[47:]
    if len(rest) < 27 or rest[:6] != b"OggS\0\0":
        return data
    n = rest[26]
    start = 27 + n
    end = start + sum(rest[27:start])
    body = rest[start:end]
    if (not n or len(data) < 47 + end or rest[start-1] == 255
            or len(body) < 16 or not body.startswith(b"OpusTags")):
        return data
    used = 16 + int.from_bytes(body[8:12], "little")
    if used >= min(255, len(body)) or any(body[used-4:]):
        return data
    # RFC 3533 uses the non-reflected CRC with zero initial/final values.
    page = bytearray(rest[:22] + bytes(4) + bytes((1, used)) + body[:used])
    crc = 0
    for byte in page:
        crc ^= byte << 24
        for _ in range(8):
            crc = ((crc << 1) ^ (0x04C11DB7 if crc & 0x80000000 else 0)) & 0xffffffff
    page[22:26] = crc.to_bytes(4, "little")
    return head + page + rest[end:]


class OpusEncoder:
    """One encoder per response. Only finish() publishes the end-of-stream page."""
    codec = "opus"
    sample_rate = 24000

    def __init__(self):
        self._out = io.BytesIO()
        self._writer = None
        self._carry = b""
        self._first = True
        try:
            import soundfile as sf
            # libsndfile 1.2.2 maps compression to (1 - level) * 250 + 6 kbit/s.
            self._writer = sf.SoundFile(self._out, "w", samplerate=self.sample_rate, channels=1,
                                        format="OGG", subtype="OPUS", compression_level=.944)
            # SFC_SET_OGG_PAGE_LATENCY. The default can retain 1 s of live audio.
            latency = sf._ffi.new("double *", 80.)
            sf._snd.sf_command(self._writer._file, 0x1303, latency, sf._ffi.sizeof("double"))
        except (ImportError, OSError, AttributeError, TypeError, ValueError, RuntimeError):
            self.close()
            raise OpusUnavailable("Ogg Opus requires soundfile with Opus encoding") from None

    def _drain(self):
        data = self._out.getvalue()
        self._out.seek(0)
        self._out.truncate()
        if self._first and data:
            self._first = False
            return _compact(data)
        return data

    def feed(self, data):
        if self._writer is None:
            raise ValueError("Opus stream finished")
        pcm = self._carry + data
        size = len(pcm) & ~1
        self._carry = pcm[size:]
        if not size:
            return b""
        pcm = pcm[:size]
        if sys.byteorder != "little":
            from array import array
            samples = array("h", pcm)
            samples.byteswap()
            pcm = samples.tobytes()
        self._writer.buffer_write(pcm, "int16")
        return self._drain()

    def blocks(self, data):
        """Publish the first two 80 ms pages before encoding a long synthesis chunk."""
        # libsndfile keeps one 20 ms Opus frame pending. Two decoded pages
        # also cover a 120 ms initial buffer after the Opus pre-skip.
        offset = 0
        while offset < len(data):
            step = (180 if self._first else 320) * 48
            block = self.feed(data[offset:offset + step])
            if block:
                yield block
            offset += step

    def close(self):
        if self._writer is not None:
            writer, self._writer = self._writer, None
            writer.close()

    def finish(self):
        if self._writer is None or self._carry:
            raise ValueError("incomplete or closed Opus input")
        self.close()
        return self._drain()
