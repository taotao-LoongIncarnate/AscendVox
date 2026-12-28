"""Frame already encoded 8 kHz mono audio for a telephony gateway."""

_SILENCE = {"mulaw": b"\xff", "alaw": b"\xd5", "pcm_s16le": b"\x00\x00"}


def telephony_frames(chunks, *, codec=None, frame_ms=20, pad_final=True):
    """Yield fixed-duration bytes. Only a normal end can release a partial frame.

    A telephony stream supplies its own codec. For plain iterables of bytes,
    specify codec explicitly. Set pad_final=False to keep a short last frame.
    The caller owns the input stream and controls playback timing.
    """
    source_codec = getattr(chunks, "codec", codec)
    if codec is None:
        codec = source_codec
    if not isinstance(codec, str) or codec not in _SILENCE:
        raise ValueError("expected mulaw, alaw or pcm_s16le")
    if codec != source_codec or getattr(chunks, "sample_rate", 8000) != 8000:
        raise ValueError("expected matching 8 kHz telephony stream")
    if type(frame_ms) is not int or not 1 <= frame_ms <= 120 or type(pad_final) is not bool:
        raise ValueError("expected 1..120 whole milliseconds and a boolean pad_final")

    silence = _SILENCE[codec]
    size = 8 * frame_ms * len(silence)
    tail = b""
    for chunk in chunks:
        if not isinstance(chunk, bytes):
            raise TypeError("expected audio bytes")
        data = tail + chunk
        end = len(data) - len(data) % size
        for i in range(0, end, size):
            yield data[i:i+size]
        tail = data[end:]

    # Do not flush on cancellation, transport failure or a truncated PCM sample.
    if len(tail) % len(silence):
        raise ValueError("incomplete PCM16 sample")
    if tail:
        if pad_final:
            tail += silence * ((size - len(tail)) // len(silence))
        yield tail
