"""Client timing for mono PCM. All input timestamps use one monotonic ns clock."""
from array import array
from collections import Counter
from dataclasses import dataclass
from operator import mul
import sys

SECOND = 1_000_000_000
MS = 1_000_000
WINDOW_MS = 20
DEFAULT_SIGNAL_DBFS = -45


class Playback:
    """Play continuously as soon as the buffer fills. Track starvation in exact sample ticks."""

    def __init__(self, rate, buffer_ms):
        if type(rate) is not int or rate <= 0 or type(buffer_ms) is not int or buffer_ms < 0:
            raise ValueError("invalid playback parameters")
        self.rate = rate
        self.threshold = max(1, (rate * buffer_ms + 999) // 1000)
        self.frames = self.stalls = self.stall_ticks = self.max_stall = 0
        self.first = self.last = self.ready = None
        self.max_gap = 0

    def receive(self, now, frames):
        if type(frames) is not int or frames < 1 or type(now) is not int:
            raise ValueError("expected complete frames and integer timestamp")
        if self.last is None:
            self.first = now
        elif now < self.last:
            raise ValueError("non-monotonic arrival")
        else:
            self.max_gap = max(self.max_gap, now - self.last)
        self.last = now
        if self.ready is not None:
            # Compare the new arrival with the instant all *previous* samples run out.
            deficit = (now - self.ready) * self.rate - self.frames * SECOND - self.stall_ticks
            if deficit > 0:
                self.stalls += 1
                self.stall_ticks += deficit
                self.max_stall = max(self.max_stall, deficit)
        self.frames += frames
        if self.ready is None and self.frames >= self.threshold:
            self.ready = now

    def finish(self, due, sent, end):
        if self.first is None or not due <= sent <= self.first <= self.last <= end:
            raise ValueError("empty or invalid stream")
        # A complete short clip can start at EOF, even below the prebuffer threshold.
        ready = end if self.ready is None else self.ready
        return Trial(due, sent, end, metrics={
            "audio_s": self.frames / self.rate,
            "first_pcm_ms": (self.first - due) / MS,
            "ttfa_ms": (ready - due) / MS,
            "max_gap_ms": self.max_gap / MS,
            "stall_ms": self.stall_ticks / (self.rate * MS),
            "max_stall_ms": self.max_stall / (self.rate * MS),
            "stalls": self.stalls,
            "eof_tail_ms": (end - self.last) / MS,
            "complete_ms": (end - due) / MS,
            "rtf": (end - due) * self.rate / (self.frames * SECOND),
        })


class PCMPlayback(Playback):
    """Track the first and last above-threshold RMS windows of mono PCM16LE.

    The playback time of a window's first sample depends on starvation *before*
    that sample. Detection can happen later, once the rest of the window arrives.
    """

    def __init__(self, rate, buffer_ms, signal_dbfs=DEFAULT_SIGNAL_DBFS):
        super().__init__(rate, buffer_ms)
        if (rate * WINDOW_MS % 1000 or type(signal_dbfs) not in (float, int)
                or not -120 <= signal_dbfs <= 0):
            raise ValueError("expected whole sample windows and signal_dbfs in [-120, 0]")
        self.power = 32768**2 * 10**(signal_dbfs / 10)
        self._size = 2 * (rate * WINDOW_MS // 1000)
        self._window = bytearray()
        self._start_stalls = self._scanned = self._last_signal_end = 0
        self._onset = self._last_packet = None

    @property
    def incomplete(self):
        return bool(len(self._window) % 2)

    def _measure(self, now):
        samples = array("h", self._window)
        if sys.byteorder != "little":
            samples.byteswap()
        if sum(map(mul, samples, samples)) >= len(samples) * self.power:
            if self._onset is None:
                self._onset = (self._scanned, self._start_stalls, now)
            self._last_signal_end = self._scanned + len(samples)
        self._scanned += len(samples)
        self._window.clear()

    def receive(self, now, packet):
        if not isinstance(packet, (bytes, bytearray)) or not packet:
            raise ValueError("expected nonempty PCM16LE bytes")
        if type(now) is not int or (self._last_packet is not None and now < self._last_packet):
            raise ValueError("expected monotonic packet timestamp")
        self._last_packet = now
        frames = (len(packet) + self.incomplete) // 2
        if frames:
            super().receive(now, frames)
        offset = 0
        while offset < len(packet):
            # A split first sample counts only when its high byte arrives.
            if len(self._window) < 2:
                self._start_stalls = self.stall_ticks
            size = min(self._size - len(self._window), len(packet) - offset)
            self._window.extend(packet[offset:offset + size])
            offset += size
            if len(self._window) == self._size:
                self._measure(now)

    def finish(self, due, sent, end):
        if self.incomplete:
            raise ValueError("partial PCM16 sample")
        trial = super().finish(due, sent, end)
        if self._window:
            self._measure(end)  # short final window, no zero padding
        offset = play = detect = None
        trimmed = 0
        if self._onset is not None:
            first, stalls, seen = self._onset
            ready = end if self.ready is None else self.ready
            offset = first * 1000 / self.rate
            play = ((ready - due) * self.rate + first * SECOND + stalls) / (self.rate * MS)
            detect = (seen - due) / MS
            trimmed = (self._last_signal_end - first) / self.rate
        return Trial(due, sent, end, metrics=dict(
            trial.metrics, first_signal_offset_ms=offset, first_signal_play_ms=play,
            first_signal_detect_ms=detect, trimmed_audio_s=trimmed))


@dataclass(frozen=True)
class Trial:
    due: int
    sent: int
    end: int
    metrics: dict | None = None
    error: str = ""

    def __post_init__(self):
        if not self.due <= self.sent <= self.end or bool(self.metrics) == bool(self.error):
            raise ValueError("invalid trial")


def ranks(values):
    """Nearest rank. No returned audio means no latency percentile."""
    x = sorted(values)
    return {f"p{p}": x[(len(x)*p - 1)//100] if x else None for p in (50, 95, 99, 100)}


def scores(trials, max_ttfa_ms=None, max_stall_ms=None):
    """Latency distribution over completions, deadline attainment over *all* attempts."""
    ok = [r.metrics for r in trials if r.metrics]
    qualified = [m for m in ok if (max_ttfa_ms is None or m["ttfa_ms"] <= max_ttfa_ms)
                 and (max_stall_ms is None or m["stall_ms"] <= max_stall_ms)]
    result = {
        "scheduled": len(trials),
        "completed": len(ok),
        "errors": dict(Counter(r.error for r in trials if r.error)),
        "qualified": len(qualified),
        "qualified_audio_s": sum(m["audio_s"] for m in qualified),
        "audio_s": sum(m["audio_s"] for m in ok),
        "stalled_streams": sum(m["stalls"] > 0 for m in ok),
        "stalls": sum(m["stalls"] for m in ok),
        "client_queue_ms": ranks((r.sent - r.due) / MS for r in trials),
        **{key: ranks(m[key] for m in ok) for key in (
            "first_pcm_ms", "ttfa_ms", "max_gap_ms", "stall_ms",
            "max_stall_ms", "eof_tail_ms", "complete_ms", "rtf")},
    }
    # Frame-count-only callers of Playback have no RMS evidence.
    if all("trimmed_audio_s" in m for m in ok):
        signal = [m for m in ok if m["first_signal_offset_ms"] is not None]
        quiet = len(ok) - len(signal)
        result.update(low_energy_streams=quiet, low_energy_rate=quiet / len(ok) if ok else None,
                      trimmed_audio_s=sum(m["trimmed_audio_s"] for m in signal))
        for key in ("first_signal_offset_ms", "first_signal_detect_ms", "first_signal_play_ms"):
            result[key] = ranks(m[key] for m in signal)
    return result


def summary(trials, start, *, schedule_end=None, window_s=30, hourly_cost=None,
            max_ttfa_ms=None, max_stall_ms=None):
    """A throughput denominator includes late submissions, failures, and final drain."""
    if not trials or min(t.due for t in trials) < start or window_s <= 0:
        raise ValueError("invalid measurement window")
    end = max(t.end for t in trials)
    if schedule_end is not None and schedule_end < max(t.due for t in trials):
        raise ValueError("incomplete schedule")
    wall = (max(end, schedule_end or end) - start) / SECOND
    if wall <= 0:
        raise ValueError("clock too coarse")
    out = scores(trials, max_ttfa_ms, max_stall_ms)
    bins = {}
    for trial in trials:
        bins.setdefault((trial.due - start) // (window_s * SECOND), []).append(trial)
    windows = []
    for slot, group in sorted(bins.items()):
        block = scores(group, max_ttfa_ms, max_stall_ms)
        windows.append({"start_s": slot*window_s, "scheduled": len(group),
                        "completed": block["completed"], "qualified": block["qualified"],
                        "ttfa_p95_ms": block["ttfa_ms"]["p95"],
                        "stall_max_ms": block["stall_ms"]["p100"]})
        if "trimmed_audio_s" in out:
            windows[-1].update(first_signal_play_p95_ms=block["first_signal_play_ms"]["p95"],
                               low_energy_streams=block["low_energy_streams"])
    speed = out["audio_s"] / wall
    if "trimmed_audio_s" in out:
        out["trimmed_audio_s_per_s"] = out["trimmed_audio_s"] / wall
    # Thread capacity is only a limit. Count overlapping client requests, excluding queue time.
    events = sorted((at, delta) for t in trials if t.sent < t.end
                    for at, delta in ((t.sent, 1), (t.end, -1)))
    active = peak = 0
    for _, delta in events:
        active += delta
        peak = max(peak, active)
    return dict(out, wall_s=wall, windows=windows, audio_s_per_s=speed,
                peak_in_flight=peak,
                mean_in_flight=sum(t.end - t.sent for t in trials) / (SECOND * wall),
                qualified_audio_s_per_s=out["qualified_audio_s"] / wall,
                requests_per_s=out["completed"] / wall,
                drain_s=None if schedule_end is None else max(0, end - schedule_end) / SECOND,
                cost_per_audio_hour=None if not speed or hourly_cost is None else hourly_cost/speed)
