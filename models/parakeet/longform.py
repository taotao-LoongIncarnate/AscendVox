"""Bounded Parakeet inference. Join token spans on the original PCM clock."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace
from itertools import islice
import math

from audio.windows import split_windows


@dataclass(frozen=True)
class Segment:
    start_sample: int
    end_sample: int
    boundary: str
    overlap_samples: int
    join: str
    first_token: int
    stop_token: int
    needs_review: bool
    hypothesis: object | None

    @property
    def stop(self):
        return self.hypothesis.stop if self.hypothesis is not None else "silence"


@dataclass(frozen=True)
class LongResult:
    text: str
    y_sequence: tuple[int, ...]
    token_samples: tuple[int, ...]
    segments: tuple[Segment, ...]
    sample_rate: int

    @property
    def samples(self):
        return self.segments[-1].end_sample

    @property
    def processed_samples(self):
        return sum(s.end_sample - s.start_sample for s in self.segments if s.hypothesis is not None)

    @property
    def complete(self):
        return all(s.stop in ("end_of_audio", "silence") for s in self.segments)

    @property
    def needs_review(self):
        return any(s.needs_review for s in self.segments)


def _tokens(segment, stride):
    if segment.hypothesis is None:
        return (), ()
    h = segment.hypothesis
    ticks = tuple(segment.start_sample + t * stride for t in h.timestamp)
    if (len(ticks) != len(h.y_sequence)
            or any(a > b for a, b in zip(ticks, ticks[1:]))
            or ticks and (ticks[0] < segment.start_sample or ticks[-1] > segment.end_sample)):
        raise ValueError("invalid Parakeet emission clock")
    return h.y_sequence, ticks


def _splice(left, right, stride):
    """Return exclusive left and inclusive right indices, plus how they were chosen."""
    ids, times = _tokens(left, stride)
    other, clock = _tokens(right, stride)
    start, end = right.start_sample, left.end_sample
    mid = (start + end) // 2
    # Greedy emissions can move a few frames between two acoustic contexts.
    # Never match solely on text. Both neighbors must align inside the overlap.
    tolerance = min(3 * stride, (end-start) // 4)
    best = None
    stop = bisect_left(clock, end)
    for i in range(bisect_left(times, start, lo=left.first_token), len(ids)-1):
        if ids[i] == ids[i+1] or times[i+1] >= end:
            continue
        lo = bisect_left(clock, times[i]-tolerance, hi=stop)
        hi = min(stop-1, bisect_right(clock, times[i]+tolerance, hi=stop))
        for j in range(lo, hi):
            if (ids[i:i+2] != other[j:j+2] or times[i] > clock[j+1]
                    or abs(times[i+1]-clock[j+1]) > tolerance):
                continue
            score = (abs(times[i]+clock[j+1]-2*mid),
                     abs(times[i]-clock[j])+abs(times[i+1]-clock[j+1]), i+1, j+1)
            if best is None or score < best:
                best = score
    if best is not None:
        return best[2], best[3], "aligned"
    # Own each half of the overlap once, including all simultaneous emissions
    # on the right at the boundary. Mark this seam for callers to inspect.
    return bisect_left(times, mid, lo=left.first_token), bisect_left(clock, mid), "midpoint"


def transcribe_long(model, audio, *, max_seconds=30., overlap_seconds=None, batch_size=None, order=None):
    """Read a local recording progressively, decode bounded windows and preserve raw traces."""
    from audio.decode import RATE

    if model.ref.family != "parakeet" or model.sample_rate != RATE or model.closed:
        raise ValueError("expected an open 16 kHz Parakeet model")
    if type(max_seconds) not in (float, int) or not math.isfinite(max_seconds):
        raise ValueError("expected finite window durations")
    if overlap_seconds is None:
        overlap_seconds = min(2., max_seconds / 4)
    if type(overlap_seconds) not in (float, int) or not math.isfinite(overlap_seconds):
        raise ValueError("expected finite window durations")
    if max_seconds < 1 or not 0 <= overlap_seconds <= max_seconds/4:
        raise ValueError("use a window of at least one second and at most a quarter-window overlap")
    cap, overlap = round(max_seconds * RATE), round(overlap_seconds * RATE)
    if batch_size is None:
        batch_size = model.default_batch
    if type(batch_size) is not int or not 1 <= batch_size <= model.max_batch:
        raise ValueError("invalid long-form batch size")
    if order not in (None, "fifo", "duration", "throughput", "compact", "balanced"):
        raise ValueError("invalid long-form order")
    if order in ("compact", "balanced") and model.profile != "graph":
        raise ValueError("compact and balanced orders require an explicit Parakeet graph profile")
    stride = model.network.arch.encoder.factor * model.network.arch.frontend.hop
    windows = split_windows(audio, cap, overlap)
    segments = []
    while group := list(islice(windows, batch_size)):
        active = [i for i, (_, x, _, _) in enumerate(group) if x.any()]
        results = {}
        if active:
            hypotheses = model.transcribe([group[i][1] for i in active], batch_size=batch_size,
                                           order=order, return_hypotheses=True)
            results = dict(zip(active, hypotheses, strict=True))
        for i, (start, x, reason, shared) in enumerate(group):
            h = results.get(i)
            if h is not None and h.execution.model_id != model.ref.model_id:
                raise ValueError("foreign Parakeet long-form hypothesis")
            review = h is not None and (h.stop != "end_of_audio" or not h.text.strip())
            item = Segment(start, start+len(x), reason, shared, reason, 0,
                           len(h.y_sequence) if h is not None else 0, review, h)
            if shared:
                left, right, kind = _splice(segments[-1], item, stride)
                segments[-1] = replace(segments[-1], stop_token=left)
                item = replace(item, first_token=right, join=kind,
                               needs_review=review or kind != "aligned")
            elif reason == "window":
                item = replace(item, needs_review=True)
            segments.append(item)
    ids, ticks = [], []
    for segment in segments:
        sequence, clock = _tokens(segment, stride)
        kept = slice(segment.first_token, segment.stop_token)
        ids.extend(sequence[kept])
        ticks.extend(clock[kept])
    if any(a > b for a, b in zip(ticks, ticks[1:])):
        raise RuntimeError("nonmonotone long-form join")
    # Decode once. Splitting and rejoining text would lose word starts,
    # byte fallback sequences, punctuation rules and scripts without spaces.
    return LongResult(model.network.codec.decode(ids), tuple(ids), tuple(ticks), tuple(segments), RATE)
