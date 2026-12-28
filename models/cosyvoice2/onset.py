"""Optional first-utterance gate on stitched, finite, mono 24 kHz CPU audio."""
from time import perf_counter

_FRAME = 480                         # non-overlapping 20 ms windows
_PREROLL = 8                         # keep 160 ms before even weak activity
_STREAM_RESERVE = 20                 # 400 ms before the next render
_DUPLEX_RESERVE = 48                 # 960 ms for the live-text concurrency preset
_MIN_QUIET = 12                      # preserve short pauses
_CONFIRM = 10                        # at most 200 ms after the first candidate
_MAX_MS = 2000
_LAST = _MAX_MS // 20 + _PREROLL     # latest candidate (window index)
_LIMIT = (_LAST + _CONFIRM) * _FRAME
_WEAK = _FRAME * 32768**2 * 10**(-60 / 10)
_PEAK = 32768 * 10**(-48 / 20)
_STRONG = _FRAME * 32768**2 * 10**(-45 / 10)


def validate_trim(trim_leading_ms):
    if type(trim_leading_ms) is not int or not 0 <= trim_leading_ms <= _MAX_MS:
        raise ValueError("trim_leading_ms must be an integer in 0..2000")
    return trim_leading_ms


def _levels(audio):
    """Use SDK PCM16 rounding for detection only, with wide sums of squares."""
    import numpy as np
    frames = audio.detach().numpy().reshape(-1, _FRAME)
    pcm = np.rint(frames.clip(-1, 1) * 32768).clip(-32768, 32767).astype(np.int64)
    return zip((pcm * pcm).sum(axis=1), np.abs(pcm).max(axis=1))


def _head(source, max_ms, trace, stream, reserve):
    # Copy only a bounded prefix, even if input arrives a sample at a time.
    start = perf_counter()
    prefix = candidate = None
    held = cut = 0
    strong = False
    for packet in source:
        audio = packet["tts_speech"]
        if prefix is None:
            prefix = audio.new_empty((1, _LIMIT))
        size = min(audio.shape[1], _LIMIT - held)
        prefix[:, held:held + size].copy_(audio[:, :size])
        end = (held + size) // _FRAME * _FRAME
        begin = held // _FRAME * _FRAME
        if begin == end:
            held += size
            continue
        for i, (power, peak) in enumerate(_levels(prefix[:, begin:end]), begin // _FRAME):
            observed = (i + 1) * _FRAME
            if candidate is None:
                if power < _WEAK and peak < _PEAK:
                    if i == _LAST:
                        reason = "limit"
                        break
                    continue
                if i < _MIN_QUIET:
                    reason = "early"
                    break
                candidate = i
            if strong and power >= _STRONG:
                cut = min(max_ms * 24, (candidate - _PREROLL) * _FRAME)
                reason = "confirmed"
                if stream:
                    # Keep enough of the audio already returned by the renderer
                    # to cover its next step. Never wait for another chunk here.
                    available = held + audio.shape[1]
                    budget = max(0, available // _FRAME - reserve) * _FRAME
                    if cut > budget:
                        cut, reason = budget, "playback_reserve"
                break
            if i + 1 - candidate == _CONFIRM:
                reason = "uncertain"
                break
            strong = power >= _STRONG
        else:
            held += size
            continue
        break
    else:
        packet = None
        reason, observed = "eof", held

    if trace is not None:
        trace(dict(event="onset", seconds=perf_counter() - start, max_ms=max_ms,
                   observed_samples=observed, removed_samples=cut, reason=reason))
    # Earlier pieces may be coalesced. Pass through the deciding piece and
    # everything after it without copying or quantizing the original signal.
    if held > cut:
        # Do not expose spare, uninitialized storage through a public Tensor view.
        yield {"tts_speech": prefix[:, cut:held].clone()}
    if packet is not None:
        if cut > held:
            yield {"tts_speech": packet["tts_speech"][:, cut - held:]}
        else:
            yield packet


def trim_leading(chunks, max_ms=0, *, trace=None, stream=False, duplex=False):
    """Decide once per synthesis, never per chunk or text segment. Own the input iterator."""
    source = iter(chunks)
    try:
        if validate_trim(max_ms):
            yield from _head(source, max_ms, trace, stream, _DUPLEX_RESERVE if duplex else _STREAM_RESERVE)
        for packet in source:
            yield packet
    finally:
        close = getattr(source, "close", None)
        if close is not None:
            close()
