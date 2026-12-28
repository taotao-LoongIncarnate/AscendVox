"""Local voice activity detection with half-open spans on the original 16 kHz timeline."""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from numbers import Integral, Real
from pathlib import Path

import numpy as np

__all__ = ["VadOptions", "SileroVadOptions", "segments", "clip_ranges", "SpeechTimestampsMap", "collect_chunks", "StreamSegmenter"]
_RATE = 16000
_WINDOW = 30 * _RATE


def _samples(pcm):
    if not isinstance(pcm, (bytes, bytearray, memoryview)):
        raise TypeError("expected mono PCM16LE bytes")
    view = memoryview(pcm)
    if not view.c_contiguous or view.nbytes % 2:
        raise ValueError("incomplete or non-contiguous PCM16LE")
    return np.frombuffer(view, dtype="<i2")


def _number(value, name, *, infinite=False):
    if (isinstance(value, bool) or not isinstance(value, Real) or value < 0
            or not (math.isfinite(value) or (infinite and value == math.inf))):
        raise ValueError(f"invalid {name}")
    return float(value)


def _sample_cap(seconds, rate):
    """Largest sample count whose clock position fits this duration.

    An integer round trip through seconds may put a product just below
    or above its grid point. Compare on the original clock as the final test.
    """
    count = int(seconds * rate)
    if count / rate > seconds:
        return count - 1
    return count + int((count + 1) / rate <= seconds)


@dataclass(frozen=True)
class VadOptions:
    """Thresholds apply to this module's acoustic score, not a neural posterior."""
    threshold: float = 0.5
    neg_threshold: float | None = None
    min_speech_duration_ms: int = 0
    max_speech_duration_s: float = math.inf
    min_silence_duration_ms: int = 2000
    speech_pad_ms: int = 400
    min_silence_at_max_speech: int = 98
    use_max_poss_sil_at_max_speech: bool = True
    window_size_samples: int = 512


@dataclass(frozen=True)
class SileroVadOptions(VadOptions):
    """Explicit local Silero v6. The model path is never included in transcript metadata."""
    use_max_poss_sil_at_max_speech: bool = False
    silero_model: str | Path = field(kw_only=True, repr=False)


@dataclass(frozen=True, kw_only=True)
class _SileroVadInfo(VadOptions):
    """Read-only detection receipt. Like VadOptions it supports field access."""
    backend: str
    model_sha256: str
    onnxruntime: str
    provider: str


def selected_silero(values):
    if isinstance(values, Mapping):
        return "silero_model" in values or values.get("backend") == "silero_v6"
    if is_dataclass(values):
        return isinstance(values, _SileroVadInfo) or any(f.name == "silero_model" for f in fields(values))
    return "silero_model" in getattr(values, "_fields", ())


def vad_receipt(options):
    if not isinstance(options, SileroVadOptions):
        return options
    from .silero import SHA256, PROVIDER, VERSION
    values = {f.name: getattr(options, f.name) for f in fields(VadOptions)}
    return _SileroVadInfo(**values, backend="silero_v6", model_sha256=SHA256,
                          onnxruntime=VERSION, provider=PROVIDER)


def _options(values):
    if values is None:
        opts = VadOptions()
    elif isinstance(values, _SileroVadInfo):
        raise ValueError("Silero requires the original vad_parameters including silero_model")
    elif isinstance(values, VadOptions):
        opts = values
    else:
        if isinstance(values, Mapping):
            args = dict(values)
        elif is_dataclass(values) and not isinstance(values, type):
            args = asdict(values)
        elif hasattr(values, "_asdict"):
            args = values._asdict()
        else:
            raise TypeError("vad_parameters must be a mapping or VAD options")
        alias = "min_silence_at_max_speech_ms"
        if alias in args:
            if "min_silence_at_max_speech" in args:
                raise ValueError("ambiguous minimum silence at forced cut")
            args["min_silence_at_max_speech"] = args.pop(alias)
        kind = SileroVadOptions if "silero_model" in args else VadOptions
        if set(args) - {f.name for f in fields(kind)}:
            raise ValueError("unknown vad_parameters field")
        opts = kind(**args)
    high = _number(opts.threshold, "threshold")
    low = (min(high, max(0.01, high - 0.15)) if opts.neg_threshold is None
           else _number(opts.neg_threshold, "neg_threshold"))
    if not 0 < high <= 1 or low > high:
        raise ValueError("expected 0 <= neg_threshold <= threshold <= 1 and threshold > 0")
    for name in ("min_speech_duration_ms", "min_silence_duration_ms",
                 "speech_pad_ms", "min_silence_at_max_speech"):
        _number(getattr(opts, name), name)
    if not _number(opts.max_speech_duration_s, "max_speech_duration_s", infinite=True):
        raise ValueError("max_speech_duration_s must be positive")
    if type(opts.use_max_poss_sil_at_max_speech) is not bool:
        raise ValueError("invalid silence selection flag")
    w = opts.window_size_samples
    if not isinstance(w, Integral) or isinstance(w, bool) or not 160 <= w <= 2048:
        raise ValueError("window_size_samples must be an integer in [160, 2048]")
    if isinstance(opts, SileroVadOptions):
        if (w != 512 or opts.min_silence_at_max_speech != 98 or opts.use_max_poss_sil_at_max_speech
                or any(type(getattr(opts, k)) is not int for k in
                       ("min_speech_duration_ms", "min_silence_duration_ms", "speech_pad_ms",
                        "min_silence_at_max_speech"))):
            raise ValueError("Silero requires integer milliseconds, 512 samples and the last 98 ms pause rule")
        opts = replace(opts, threshold=high, neg_threshold=None if opts.neg_threshold is None else low,
                       max_speech_duration_s=float(opts.max_speech_duration_s), window_size_samples=int(w))
    return opts, high, low


def _frame_statistics(pcm, window):
    """Per-frame AC level and spectral evidence independent of nearby frames.

    Keep PCM in ADC units. No gain change, filtering or rounding is applied to
    the user's samples. Bound FFT temporaries even for long recordings.
    """
    count = (len(pcm) + window - 1) // window
    rms = np.zeros(count, dtype=np.float32)
    quality = np.zeros_like(rms)
    taper = np.hanning(window).astype(np.float32)
    freq = np.fft.rfftfreq(window, 1 / _RATE)
    speech = (freq >= 100) & (freq <= 4200)
    for offset in range(0, count, 256):
        end = min(offset + 256, count)
        data = pcm[offset * window:end * window]
        if len(data) % window:
            data = np.pad(data, (0, -len(data) % window), mode="edge")
        x = data.reshape(-1, window).astype(np.float32)
        x -= x.mean(axis=1, keepdims=True)
        # Ignore DC plateaux and individual discontinuities including clicks.
        moving = np.count_nonzero(np.diff(x, axis=1), axis=1) >= max(5, window // 64)
        rms[offset:end] = np.sqrt(np.mean(x*x, axis=1)) * moving
        power = np.abs(np.fft.rfft(x * taper, axis=1)) ** 2
        band = power[:, speech]
        share = band.sum(axis=1) / (power.sum(axis=1) + 1e-9)
        band = band + 1e-9
        flatness = np.exp(np.log(band).mean(axis=1)) / band.mean(axis=1)
        # White noise is flat, DC, hum and high frequency interference have
        # little energy in the speech band. Weak but voiced frames may survive.
        concentration = np.clip((share - 0.46) / 0.44, 0, 1)
        shape = np.clip((0.54 - flatness) / 0.47, 0, 1)
        quality[offset:end] = (0.55 * shape + 0.45 * concentration) * np.clip(share / 0.36, 0, 1)
    return rms, quality


def _activity_scores(rms, quality, window):
    count = len(rms)
    # A local floor provides positive evidence for onsets, never a global
    # loudness cutoff that could remove the quiet speaker in a later turn.
    hop = max(1, round(2 * _RATE / window))
    centers = np.arange(0, count + hop, hop)
    floor = np.array([np.percentile(rms[max(0, k-hop):min(count, k+hop)], 15)
                      for k in centers])
    noise = np.interp(np.arange(count), centers, floor)
    boost = np.clip((rms / np.maximum(1.0, noise) - 1) * 0.5, 0, 1)
    # Quantised speech can retain harmonics below one ADC count RMS.
    # Give that spectral evidence room without amplifying the input.
    level = np.clip((rms - 0.15) / 0.9, 0, 1)
    return np.clip(level * (0.085 + 0.78 * quality + 0.15 * boost), 0, 1)


def _activity(pcm, window):
    return _activity_scores(*_frame_statistics(pcm, window), window)


def _islands(scores, size, hop, high, low):
    # Entry and exit use different thresholds. Exact silence always exits.
    start = None
    for i, score in enumerate(scores):
        if start is None:
            if score >= high:
                start = i * hop
        elif score == 0 or score < low:
            yield start, i * hop
            start = None
    if start is not None:
        yield start, size


def sustained_activity(pcm16, minimum):
    """Require three 32 ms frames of continuous evidence reaching minimum.

    This is a guard for optional extra decoding. It never moves a boundary,
    edits PCM, or rules out words already recognized by the model.
    """
    samples = _samples(pcm16)
    if len(samples) < max(3 * 512, minimum):
        return False
    scores = _activity(samples, 512)
    # A final phoneme followed by many seconds of silence is not a long
    # acoustic tail. Count the last supported sample instead of the padding.
    return any(b >= minimum and b - a >= 3 * 512
               for a, b in _islands(scores, len(samples), 512, .5, .35))


def _turns(islands, cap, opts, continued_before=0):
    """Apply minimum duration to whole turns, before window splitting."""
    ms = _RATE // 1000
    gap = opts.min_silence_duration_ms * ms
    minimum = opts.min_speech_duration_ms * ms
    # Silence spanning a whole window must be skipped even when the caller
    # requested a window shorter than the usual minimum pause for a cut.
    cut_gap = min(cap, opts.min_silence_at_max_speech * ms)
    turns = []
    for left, right in islands:
        if not turns or left - turns[-1][1] >= gap:
            turns.append([left, right, []])
        else:
            prev = turns[-1]
            if left - prev[1] >= cut_gap:
                prev[2].append((prev[1], left))
            prev[1] = right
    return [t for i, t in enumerate(turns)
            if t[1] - t[0] >= minimum or i == 0 and t[0] < continued_before]


def _ranges(turns, size, cap, opts):
    """Distribute padding between accepted turns, then split long turns."""
    pad = int(opts.speech_pad_ms * (_RATE // 1000))
    for i, (left, right, pauses) in enumerate(turns):
        # Never double-count silence in overlapping margins.
        lower = (turns[i-1][1] + left) // 2 if i else 0
        upper = (right + turns[i+1][0]) // 2 if i + 1 < len(turns) else size
        # Fit padding to a short turn rather than creating a silence-only tail.
        room = cap - (right-left)
        if room >= 0:
            before = min(pad, left-lower, room // 2)
            after = min(pad, upper-right, room-before)
            before = min(pad, left-lower, room-after)
        else:
            before = min(pad, left-lower, cap // 4)
            after = min(pad, upper-right, cap // 4)
        pos = left - before
        p = 0
        while right - pos > cap:
            limit = pos + cap
            best = None
            while p < len(pauses) and pauses[p][0] <= limit:
                a, b = pauses[p]
                p += 1
                if a <= pos:
                    continue
                if (best is None or not opts.use_max_poss_sil_at_max_speech
                        or b - a >= best[1] - best[0]):
                    best = a, b
            if best is None:
                stop = resume = limit
            else:
                a, b = best
                stop = min(limit, a+pad, (a+b)//2)
                # Large margins and tiny chunk limits must not create chunks
                # entirely inside the preceding silence.
                resume = max(stop, b-min(pad, cap//4))
                # Only consume gaps before the selected cut. Later ones are
                # candidates for the next window too.
                while p and pauses[p-1][0] > a:
                    p -= 1
            yield pos, stop
            pos = resume
        if pos < right:
            yield pos, min(right+after, pos+cap)


def segments(pcm16: bytes, vad_filter=True, vad_parameters=None, max_seconds=30):
    """Return original [start, end) SAMPLE pairs, each at most 30 seconds.

    vad_filter=False retains the entire input, including digital silence.
    Enabled VAD trims quiet gaps, pads on the original clock and prefers pauses
    to hard cuts at the maximum. No time compression or audio concatenation.
    """
    x = _samples(pcm16)
    if type(vad_filter) is not bool:
        raise TypeError("vad_filter must be boolean")
    if not vad_filter and selected_silero(vad_parameters):
        raise ValueError("Silero requires enabled VAD")
    duration = min(30.0, _number(max_seconds, "max_seconds", infinite=True))
    if vad_filter:
        opts, high, low = _options(vad_parameters)
        duration = min(duration, opts.max_speech_duration_s)
    cap = _sample_cap(duration, _RATE)
    if cap <= 0:
        raise ValueError("maximum duration shorter than one sample")
    if vad_filter and isinstance(opts, SileroVadOptions):
        from .silero import detect
        return detect(x, replace(opts, max_speech_duration_s=duration))
    if not len(x):
        return []
    if not vad_filter:
        return [(a, min(a + cap, len(x))) for a in range(0, len(x), cap)]
    if x.min() == x.max():
        return []
    hop = int(opts.window_size_samples)
    evidence = _activity(x, hop)
    turns = _turns(_islands(evidence, len(x), hop, high, low), cap, opts)
    return list(_ranges(turns, len(x), cap, opts))


def clip_ranges(values, total, max_seconds=30):
    """Parse faster-whisper second-based clips into original sample spans.

    Both start,end,start,... and batched lists of {start, end} use seconds.
    None denotes the default region, where the caller may apply VAD. Long
    clips have no discarded tail. Overlap is rejected to avoid double billing.
    """
    if values is None or isinstance(values, str) and values.strip() in ("", "0"):
        return None
    if isinstance(values, str):
        points = [float(item) for item in values.split(",")]
    elif isinstance(values, (list, tuple)):
        if not values:
            return None
        if isinstance(values[0], Mapping):
            points = []
            for clip in values:
                if not isinstance(clip, Mapping) or set(clip) != {"start", "end"}:
                    raise ValueError("clip_timestamps requires start and end in seconds")
                points.extend((clip["start"], clip["end"]))
        else:
            points = list(values)
    else:
        raise ValueError("expected clip_timestamps in seconds")
    cap = _sample_cap(min(30.0, _number(max_seconds, "max_seconds")), _RATE)
    if not cap:
        raise ValueError("maximum duration shorter than one sample")
    boundaries = [round(min(_number(value, "clip_timestamps"), total / _RATE) * _RATE)
                  for value in points]
    if len(boundaries) % 2:
        boundaries.append(total)
    prev, result = 0, []
    for start, end in zip(boundaries[::2], boundaries[1::2], strict=True):
        end = min(end, total)
        if not prev <= start < end:
            raise ValueError("clips must be ordered, non-overlapping and contain audio")
        result.extend((a, min(a + cap, end)) for a in range(start, end, cap))
        prev = end
    return result


def _speech_pairs(chunks, rate, length=None):
    """Validate VAD intervals, whose units are samples (unlike clip_ranges)."""
    if type(rate) is not int or rate < 1:
        raise ValueError("invalid sampling rate")
    prev = 0
    for chunk in chunks:
        if not isinstance(chunk, Mapping):
            raise ValueError("expected VAD sample boundaries")
        start, end = chunk.get("start"), chunk.get("end")
        if (any(not isinstance(x, Integral) or isinstance(x, bool) for x in (start, end))
                or not prev <= start < end or length is not None and end > length):
            raise ValueError("invalid or overlapping VAD sample boundaries")
        prev = end
        yield int(start), int(end)


def collect_chunks(audio, chunks, sampling_rate=_RATE, max_duration=math.inf):
    """Group clips into bounded contiguous arrays on a speech-only clock.

    This compatibility helper is separate from segments(), which keeps the
    original clock and never compresses gaps for inference.
    """
    x = np.asarray(audio)
    if x.ndim != 1:
        raise ValueError("expected mono audio")
    spans = list(_speech_pairs(chunks, sampling_rate, len(x)))
    limit = _number(max_duration, "max_duration", infinite=True)
    cap = max(len(x), 1) if limit >= max(len(x), 1) / sampling_rate else _sample_cap(limit, sampling_rate)
    if cap < 1:
        raise ValueError("maximum duration shorter than one sample")
    arrays, metadata = [], []
    offset, count, group = 0, 0, []

    def flush():
        arrays.append(np.concatenate([x[a:b] for a, b in group]) if group else x[:0])
        metadata.append(dict(offset=offset / sampling_rate, duration=count / sampling_rate,
                             segments=[dict(start=a, end=b) for a, b in group]))

    for start, end in spans:
        for left in range(start, end, cap):
            right = min(end, left + cap)
            if count and count + right - left > cap:
                flush()
                offset += count
                count, group = 0, []
            group.append((left, right))
            count += right - left
    flush()
    return arrays, metadata


class SpeechTimestampsMap:
    """Map the output of collect_chunks back to the supplied recording."""
    def __init__(self, chunks, sampling_rate, time_precision=2):
        if type(time_precision) is not int or time_precision < 0:
            raise ValueError("invalid time precision")
        self.sampling_rate = sampling_rate
        self.time_precision = time_precision
        self.chunk_end_sample = []
        self.total_silence_before = []
        self._offsets = []
        speech = 0
        for start, end in _speech_pairs(chunks, sampling_rate):
            self._offsets.append(start - speech)
            self.total_silence_before.append((start - speech) / sampling_rate)
            speech += end - start
            self.chunk_end_sample.append(speech)

    def get_chunk_index(self, time, is_end=False):
        from bisect import bisect_left, bisect_right
        if not self.chunk_end_sample:
            raise ValueError("no speech intervals to map")
        sample = round(_number(time, "timestamp") * self.sampling_rate)
        # At a splice a start belongs to the following clip, an end to the prior clip.
        search = bisect_left if is_end else bisect_right
        return min(search(self.chunk_end_sample, sample), len(self.chunk_end_sample) - 1)

    def get_original_time(self, time, chunk_index=None, is_end=False):
        time = _number(time, "timestamp")
        index = self.get_chunk_index(time, is_end) if chunk_index is None else chunk_index
        if type(index) is not int or not 0 <= index < len(self.chunk_end_sample):
            raise ValueError("invalid speech interval")
        return round(time + self.total_silence_before[index], self.time_precision)

    def get_original_samples(self, start, end, *, word=False):
        """Map a seconds interval to original half-open samples without rounding to centiseconds.

        A word belongs to the contiguous retained audio around its midpoint.
        Limit both edges to that range to avoid extending into removed audio.
        A text-only segment can span many chunks and keeps its outer bounds.
        """
        from bisect import bisect_left, bisect_right
        start, end = _number(start, "start"), _number(end, "end")
        ends = self.chunk_end_sample
        if not ends or start > end or type(word) is not bool:
            raise ValueError("expected an ordered interval and a nonempty speech map")
        a, b = round(start * self.sampling_rate), round(end * self.sampling_rate)
        if a > ends[-1]:
            raise ValueError("interval starts after the end of retained audio")
        b = min(b, ends[-1])  # Decoders may round the final edge up.
        last = len(ends) - 1
        if word:
            # Integer division avoids rounding a half-sample just before
            # a splice onto the next clip. An exact tie belongs to the right.
            i = min(last, bisect_right(ends, (a+b)//2))
            # A long turn can have adjacent bookkeeping chunks with no
            # deleted samples. Equal source offsets form one continuous run.
            offset = self._offsets[i]
            first = bisect_left(self._offsets, offset, 0, i+1)
            final = bisect_right(self._offsets, offset, i) - 1
            lo = ends[first-1] if first else 0
            return max(a, lo) + offset, min(b, ends[final]) + offset
        left = min(last, bisect_right(ends, a))
        right = left if a == b else bisect_left(ends, b)
        return a + self._offsets[left], b + self._offsets[right]


def _quiet_cut(data, start, lookback, options):
    """Return a safe trailing pause or the original hard cut, in samples.

    Look for a low AC level relative to both shoulders. A low speech score
    alone can instead be a high-energy consonant. Never erase a repeated
    word based on text: the caller keeps the uncommitted PCM for the next
    window. Each frame is ten milliseconds at the fixed SDK sample rate.
    """
    hop = 160
    size = len(data) // 2
    minimum = round(16 * options.min_speech_duration_ms) if options else 0
    pause = round(16 * options.min_silence_at_max_speech) if options else _RATE // 10
    # Make progress even when the user requests a large lookback. Avoid
    # creating a very short trailing turn when EOF is about to arrive.
    earliest = max((size+1)//2, size-lookback, start+max(hop, minimum))
    latest = size - max(_RATE//4, minimum)
    if earliest >= latest or pause >= size:
        return size
    shift = max(0, earliest//hop - 100) * hop
    pcm = _samples(data)[shift:size//hop*hop]
    level = np.std(pcm.reshape(-1, hop).astype(np.float32), axis=1)
    reference = np.percentile(level, 80)
    if not reference:
        return size
    quiet = level <= reference / 8
    edges = np.flatnonzero(np.diff(np.r_[False, quiet, False])).reshape(-1, 2)
    grid = int(options.window_size_samples) if options else hop
    for a, b in reversed(edges):
        if a == 0 or b == len(level) or (b-a)*hop < pause:
            continue
        lo, hi = shift + int(a)*hop, shift + int(b)*hop
        middle = (lo+hi)//2
        if not earliest <= middle <= latest:
            continue
        left = np.percentile(level[max(0, a-100):a], 80)
        right = np.percentile(level[b:b+100], 80)
        inside = np.percentile(level[a:b], 90)
        if inside*8 > min(left, right) or inside*2 >= level[-5:].mean():
            continue
        # Preserve the acoustic detector's frame grid when it fits the pause.
        aligned = round(middle / grid) * grid
        if lo < aligned < hi and earliest <= aligned <= latest:
            return aligned
        return middle
    return size


class StreamSegmenter:
    """Bounded PCM16LE buffer with a caller-chunk-independent endpoint clock.

    push() yields (absolute sample offset, PCM) exactly once per completed
    interval. Call preview() only for provisional results. The input is never
    concatenated across selected intervals.
    """
    def __init__(self, max_seconds, vad_filter, vad_parameters=None, *, pause_lookback_ms=0, early_pause=False):
        seconds = _number(max_seconds, "max_seconds")
        if not 1 / _RATE <= seconds <= 30:
            raise ValueError("expected a window between one sample and 30 seconds")
        if type(vad_filter) is not bool or not vad_filter and vad_parameters is not None:
            raise ValueError("vad_parameters require vad_filter=True")
        self.options = None
        if vad_filter:
            self.options, self.high, self.low = _options(vad_parameters)
            seconds = min(seconds, self.options.max_speech_duration_s)
        self.cap = _sample_cap(seconds, _RATE)
        if not self.cap:
            raise ValueError("maximum duration shorter than one sample")
        if type(pause_lookback_ms) is not int or not 0 <= pause_lookback_ms <= 30000:
            raise ValueError("pause_lookback_ms must be an integer in [0, 30000]")
        self.lookback = pause_lookback_ms * 16
        if type(early_pause) is not bool or early_pause and not self.lookback:
            raise ValueError("early_pause is boolean and requires pause_lookback_ms")
        self.probe = self.buffer_limit = self.cap
        self.early = early_pause
        if self.early:
            # A valid split needs a full tail of new evidence. Probe on a
            # sample clock, never on caller packet boundaries.
            self.search = max((self.cap+1)//2, self.cap - self.lookback)
            minimum = round(16 * self.options.min_speech_duration_ms) if self.options else 0
            self.after = self.search + max(_RATE//4, minimum)
            if not self.options:
                self.probe = min(self.cap, _RATE//10)
        self._silero = None
        if isinstance(self.options, SileroVadOptions):
            if self.lookback:
                raise ValueError("Silero uses its own pause rule, omit pause_lookback_ms")
            from .silero import Detector, FRAME
            self.options = replace(self.options, max_speech_duration_s=seconds)
            self._silero = Detector(self.options)
            self.probe = min(4, self.cap // FRAME) * FRAME
            # A short intervening turn may still be discarded, so the last
            # padded span can remain undecided for up to one more turn.
            self.buffer_limit = 2 * self.cap + self.probe
        elif self.options:
            ms = _RATE // 1000
            # Offline VAD can inspect a longer turn before splitting. This
            # bounded detector would silently reject every active window.
            if self.options.min_speech_duration_ms > self.cap / ms:
                raise ValueError("min_speech_duration_ms exceeds the acoustic streaming window")
            window = int(self.options.window_size_samples)
            silence = round(self.options.min_silence_duration_ms * ms)
            padding = round(self.options.speech_pad_ms * ms)
            self.hold = max(window, silence - padding)
            self.min_gap = max(window, round(self.options.min_silence_at_max_speech * ms))
            # Only a qualifying pause at the hard limit can use this space.
            self.buffer_limit += min(padding, self.cap // 4, _RATE // 2)
            self.keep = 2 * window + padding + round(self.options.min_speech_duration_ms * ms)
            self.probe = min(self.cap, max(_RATE // 10, min(_RATE // 2, silence)))
            self.window = window
        self.reset()

    def reset(self):
        if self._silero is not None:
            self._silero.reset()
        self._pcm = bytearray()
        self._stats = None
        self._cached = 0
        self._pad_until = 0
        self._continued_before = self._voice_end = 0
        self.offset = 0
        self.next_probe = self._next_probe()

    def _next_probe(self):
        next_sample = self.pending + self.probe
        if self.early and self.options is None:
            next_sample = max(next_sample, (self.after//self.probe + 1)*self.probe)
        return min(self.cap, next_sample)

    @property
    def pending(self):
        return len(self._pcm) // 2

    @property
    def samples(self):
        return self.offset + self.pending

    def _scores(self, pcm):
        full, tail = divmod(len(pcm), self.window)
        count = full + int(tail != 0)
        if self._stats is None:
            limit = (self.buffer_limit + self.window - 1) // self.window
            self._stats = np.empty((2, limit), dtype=np.float32)
        if count > self._cached:
            raw = pcm[self._cached * self.window:]
            self._stats[:, self._cached:count] = _frame_statistics(raw, self.window)
        # A partial frame is padded for this probe only. Re-evaluate it as
        # samples arrive. The noise floor and hysteresis always see this entire
        # window, including future evidence unavailable at the previous probe.
        self._cached = full
        return _activity_scores(*self._stats[:, :count], self.window)

    def _silero_spans(self, *, final, preview=False):
        cursor = self._silero.position - self.offset
        if not 0 <= cursor <= self.pending:
            raise RuntimeError("invalid Silero buffer position")
        remaining = _samples(self._pcm)[cursor:]
        spans = self._silero.advance(remaining, final=final, preview=preview)
        previous = self.offset
        for a, b in spans:
            if not previous <= a < b <= self.samples or b - a > self.cap:
                raise RuntimeError("invalid Silero streaming interval")
            previous = b
        return [(a-self.offset, b-self.offset) for a, b in spans]

    def _spans(self):
        if self._silero is not None:
            return self._silero_spans(final=True, preview=True)
        self._pad_until = self._voice_end = 0
        if self.options is None:
            return [(0, self.pending)] if self.pending else []
        pcm = _samples(self._pcm)
        if not len(pcm) or pcm.min() == pcm.max():
            return []
        evidence = _islands(self._scores(pcm), len(pcm), self.window, self.high, self.low)
        at_limit = self.pending == self.cap and self.buffer_limit > self.cap
        if at_limit:
            evidence = list(evidence)
        turns = _turns(evidence, self.cap, self.options, self._continued_before-self.offset)
        if turns:
            self._voice_end = turns[-1][1]
        spans = list(_ranges(turns, len(pcm), self.cap, self.options))
        # A long utterance ending just before the limit can lose all its
        # right margin. Estimate how many more *real* samples would complete
        # balanced padding. Never add silence to the input or stall a speaker
        # still talking. Recheck VAD on receipt, including any resumed speech.
        if (at_limit and len(spans) == 1 and spans[0][1] == self.cap
                and self.pending - evidence[-1][1] >= self.min_gap):
            planned = list(_ranges(turns, self.buffer_limit, self.cap, self.options))
            if len(planned) == 1:
                self._pad_until = planned[0][1]
        return spans

    def _trim_statistics(self, samples):
        if samples == self.pending or samples % self.window:
            # Any grid shift invalidates all remaining frame statistics.
            self._stats = None
            self._cached = 0
            return
        drop = samples // self.window
        self._cached = max(0, self._cached - drop)
        if self._cached:
            self._stats[:, :self._cached] = self._stats[:, drop:drop+self._cached].copy()

    def _copy(self, spans):
        return [(self.offset + a, bytes(self._pcm[2*a:2*b])) for a, b in spans]

    def preview(self, *, select=None):
        """Return tentative PCM, or None if a sample-range selector declines it.

        The selector sees absolute half-open sample intervals. This keeps a
        frequent endpoint check from copying an entire pending window.
        """
        spans = self._spans()
        if select is not None and not select(tuple((self.offset+a, self.offset+b) for a, b in spans)):
            return None
        return self._copy(spans)

    def _complete(self, final=False):
        if self._silero is not None:
            spans = self._silero_spans(final=final)
            cut = self.pending if final else self._silero.keep_from - self.offset
            if not (spans[-1][1] if spans else 0) <= cut <= self.pending:
                raise RuntimeError("invalid Silero release boundary")
            result = self._copy(spans)
            del self._pcm[:2*cut]
            self.offset += cut
            if final:
                self._silero.reset(self.offset)
            self.next_probe = self.pending + self.probe
            if self.next_probe > self.buffer_limit:
                raise RuntimeError("Silero pending audio exceeded its bounded window")
            return result
        spans = self._spans()
        cut = self.pending
        if not final and self._pad_until > self.pending:
            self.next_probe = self._pad_until
            return []
        early = False
        if (self.early and not final and self.after < self.pending < self.cap
                and len(spans) == 1 and spans[0][1] == self.pending
                and (not self.options or self._voice_end == self.pending)):
            cut = _quiet_cut(self._pcm, spans[0][0], self.pending-self.search, self.options)
            early = cut < self.pending
        if early:
            spans = [(spans[0][0], cut)]
        elif not self.options and not final and self.pending < self.cap:
            spans, cut = [], 0
        elif not final and self.pending > self.cap:
            # Keep the next turn if it began during the bounded lookahead.
            if len(spans) > 1 and spans[-1][0] > self.pending - self.cap:
                cut = spans.pop()[0]
        elif not final and self.options:
            active = bool(spans) and self.pending - spans[-1][1] < self.hold
            ready = spans[:-1] if active else spans
            if ready:
                # End padding rarely lands on a detector-frame boundary.
                # Consume only known silence up to the next boundary, so the
                # next turn uses the original acoustic grid when possible.
                end = ready[-1][1]
                aligned = end + (-(self.offset + end)) % self.window
                limit = spans[-1][0] if active else self.pending
                cut = aligned if aligned <= limit else end
            else:
                # Reclaim leading silence even while the first turn is active.
                # It must not displace the end of a near-30-second utterance.
                spare = spans[0][0] if active else max(0, self.pending - self.keep)
                cut = max(0, spare - (self.offset + spare) % self.window)
            if not cut and self.pending == self.cap:
                cut = self.pending  # Continuous speech has exhausted its window.
            else:
                spans = ready
        if spans or final:
            self._continued_before = 0
        if early or (not final and cut == self.pending == self.cap and len(spans) == 1 and spans[0][1] == self.cap):
            if not early and self.lookback:
                start = spans[0][0]
                cut = _quiet_cut(self._pcm, start, self.lookback, self.options)
                spans = [(start, cut)]
            if self.options and self.options.min_speech_duration_ms:
                # The retained suffix is part of a turn already accepted.
                # A hard cut can only carry directly contiguous activity.
                if self._voice_end > cut:
                    self._continued_before = self.offset + self._voice_end
                elif self._voice_end == cut == self.cap:
                    self._continued_before = self.offset + cut + 1
        result = self._copy(spans)
        self._pad_until = 0
        if cut and self._stats is not None:
            self._trim_statistics(cut)
        del self._pcm[:2*cut]
        self.offset += cut
        self.next_probe = self._next_probe()
        return result

    def push(self, pcm, *, final=False):
        _samples(pcm)  # Validate complete, contiguous little-endian samples.
        if type(final) is not bool:
            raise ValueError("final must be boolean")
        view = memoryview(pcm).cast("B")
        while view:
            take = min(len(view), 2 * (self.next_probe - self.pending))
            self._pcm.extend(view[:take])
            view = view[take:]
            if self.pending == self.next_probe:
                if self.lookback and self.pending == self.cap and not view:
                    # At exact EOF the full window still fits. Wait for the
                    # next nonempty feed or flush without buffering extra PCM.
                    break
                yield from self._complete()
        if final and (self.pending or self._silero is not None):
            yield from self._complete(final=True)
