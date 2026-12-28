"""Pause-aware windows over a bounded reader, on the original 16 kHz sample clock."""


def _quiet_cut(x, limit, rate):
    """Use the existing acoustic VAD only to propose cuts. Never trim its gaps."""
    import numpy as np
    from audio.decode import pcm16
    from audio.vad import segments

    first = limit - min(6 * rate, limit // 3)
    tail = x[first:limit]
    speech = segments(pcm16(tail), vad_parameters=dict(
        min_silence_duration_ms=180, speech_pad_ms=0, window_size_samples=320))
    # A missed speech island on its own is insufficient evidence of a pause.
    ceiling = max((2 / 32768) ** 2, .015 * float(np.mean(x[:limit] ** 2)))
    right = len(tail)
    for start, end in reversed([(0, 0), *speech]):
        if right - end >= round(.18 * rate) and float(np.mean(tail[end:right] ** 2)) <= ceiling:
            # Stay inside the quiet interval, with some context on both sides.
            return first + right - min((right - end) // 2, round(.15 * rate))
        right = start
    return None


def split_windows(audio, cap, overlap):
    """Yield every original sample at least once, bounding lookahead and tail size."""
    import numpy as np
    from audio.decode import RATE, iter_audio

    if hasattr(audio, "detach") and hasattr(audio, "cpu"):
        audio = audio.detach().float().cpu().numpy()
    reserve = min(cap // 4, max(RATE, overlap))
    reader = iter(iter_audio(audio, chunk_samples=min(RATE, reserve)))
    offset = shared = 0
    reason = "start"
    pending = []
    size = 0
    while True:
        while size < cap + reserve:
            block = next(reader, None)
            if block is None:
                break
            pending.append(block)
            size += len(block)
        if not size:
            raise ValueError("expected nonempty audio")
        data = np.concatenate(pending)
        if size <= cap:
            yield offset, data, reason, shared
            return
        limit = min(cap, size - reserve)
        quiet = _quiet_cut(data, limit, RATE)
        end = quiet if quiet is not None else limit
        yield offset, data[:end], reason, shared
        reason = "pause" if quiet is not None else "window"
        shared = 0 if quiet is not None else overlap
        advance = end - shared
        offset += advance
        size -= advance
        pending = [data[advance:]]
