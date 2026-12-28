"""Evidence for uninterrupted offline SDK calls over multiple Whisper windows."""
from __future__ import annotations

import csv
import math
import wave

from evaluation.wer import distance as distance
from .plan import RATE, identity, require

HOP = RATE // 100
WINDOW = 30 * RATE
SEGMENT_TIMES = dict(clock="monotonic_ns", start="before_file_read", stop="iterator_yield")


def read_wave(path):
    # The registered single-window ingestion contract deliberately caps input
    # at 480000 samples. Only the explicit SDK long-form profile uses this reader.
    with wave.open(str(path), "rb") as src:
        require((src.getnchannels(), src.getsampwidth(), src.getframerate(), src.getcomptype())
                == (1, 2, RATE, "NONE"), "need mono PCM16 WAV at 16 kHz")
        n = src.getnframes()
        require(1 <= n <= path.stat().st_size // 2, "invalid WAV frame count")
        pcm = src.readframes(n + 1)
    require(len(pcm) == 2 * n, "truncated audio or partial sample")
    return n, pcm


def count(samples):
    # The original front end emits only complete 10 ms content frames.
    return (samples // HOP * HOP + WINDOW - 1) // WINDOW


def profile(plan):
    require(plan["workload"]["kind"] == "offline" and "language_detection" not in plan
            and plan["ascend_padding"] == "faster_whisper",
            "--long-form requires an offline fixed-language SDK plan with --ascend-padding faster_whisper")
    sizes = [c["samples"] for c in plan["clips"]]
    require(min(sizes) >= HOP and max(map(count, sizes)) > 1,
            "use at least one multi-window recording and at least 10 ms for every input")
    return dict(window_samples=WINDOW, hop_samples=HOP, text_join="verbatim",
                planned_windows=sum(map(count, sizes)) * plan["workload"]["orders"],
                trailing_samples_below_hop=sum(n % HOP for n in sizes) * plan["workload"]["orders"])


def bounds(samples, index, provider):
    start = index * WINDOW
    # Both decode the same complete hops. The upstream API rounds the final
    # clock down to the hop. AscendVox reports the actual recording end.
    require(provider in ("ascendvox", "faster-whisper"), "long-form needs an SDK provider")
    stop = samples if provider == "ascendvox" else samples // HOP * HOP
    return index + 1, start // HOP, start, min(start + WINDOW, stop)


def sample_index(t):
    require(type(t) in (float, int) and math.isfinite(t), "invalid segment time")
    value = t * RATE
    require(abs(value - round(value)) < 1e-4, "segment time between samples")
    return round(value)


def collect(values, samples, provider, cap, vocab, denied):
    if len(values) != count(samples):
        seeks = {s.seek for s in values if type(getattr(s, "seek", None)) is int}
        missing = [i for i in range(count(samples)) if i * WINDOW // HOP not in seeks]
        return dict(error="incomplete_windows", observed_windows=len(values), missing_windows=missing)
    pieces, tokens, spans = [], [], []
    for i, seg in enumerate(values):
        if type(seg.id) is not int or type(seg.seek) is not int:
            return dict(error="window_clock", failed_window=i)
        begin, end = sample_index(seg.start), sample_index(seg.end)
        if (seg.id, seg.seek, begin, end) != bounds(samples, i, provider):
            return dict(error="window_clock", failed_window=i)
        text, ids = seg.text, list(seg.tokens)
        if not isinstance(text, str) or not text.strip():
            return dict(error="empty_window", failed_window=i)
        if not ids or not all(type(t) is int and 0 <= t < vocab and t not in denied for t in ids):
            return dict(error="invalid_tokens", failed_window=i)
        if len(ids) >= cap:
            return dict(error="possible_truncation", failed_window=i)
        spans.append(dict(id=seg.id, seek=seg.seek, start_sample=begin, end_sample=end,
                          characters=len(text), tokens=len(ids), sha256=identity([text, ids])))
        pieces.append(text)
        tokens.extend(ids)
    return dict(error=None, text="".join(pieces), tokens=tokens, windows=spans)


def parts(row, samples, provider, cap):
    """Independently reconstruct each segment using the two cumulative cursors."""
    text, tokens, spans = (row[k] for k in ("text", "tokens", "windows"))
    require(isinstance(spans, list) and len(spans) == count(samples), "missing or surplus windows")
    a = b = 0
    for i, span in enumerate(spans):
        clock = tuple(span[k] for k in ("id", "seek", "start_sample", "end_sample"))
        require(all(type(x) is int for x in clock) and clock == bounds(samples, i, provider),
                "window ID, seek or clock changed")
        n, m = span["characters"], span["tokens"]
        require(type(n) is type(m) is int and n > 0 and 0 < m < cap, "empty or possibly truncated window")
        segment, ids = text[a:a+n], tokens[b:b+m]
        require(len(segment) == n and segment.strip() and len(ids) == m and span["sha256"] == identity([segment, ids]),
                "window digest or lengths changed")
        yield segment, ids
        a += n
        b += m
    require((a, b) == (len(text), len(tokens)), "unaccounted text or tokens after last window")


def arrivals(row, samples):
    """Retain partial iterator timing on disk. Give only complete files delivery credit."""
    start, span, total = (row[k] for k in ("api_offset_ns", "api_ns", "elapsed_ns"))
    times = row["segment_ns"]
    require(isinstance(times, list), "missing SDK segment timestamps")
    if start is None:
        require(row["error"] and not times and span is None, "segments before API entry")
        return None
    require(type(start) is type(span) is type(total) is int and start >= 0 and span > 0
            and start + span <= total and all(type(t) is int and start <= t <= start + span for t in times)
            and all(y >= x for x, y in zip(times, times[1:])), "segment timestamps outside API clock")
    if row["error"] is not None:
        return None
    require(len(times) == count(samples), "every successful window needs a segment timestamp")
    return times


def timing(files):
    from .display import p95

    def summary(values):
        return dict(n=len(values), p95_ms=p95(values) / 1e6 if values else None,
                    max_ms=max(values) / 1e6 if values else None)

    good = [times for times in files if times]
    return dict(planned_files=len(files), complete_files=len(good), failed_files=len(files)-len(good),
                first=summary([t[0] for t in good]), last=summary([t[-1] for t in good]),
                gaps=summary([y-x for times in good for x, y in zip(times, times[1:])]))


def paired(path, plan, a, b):
    """Record window agreement by position without putting text or tokens in the CSV."""
    settings = plan["long_form"]
    total = paired = text = tokens = 0
    with path.open("x", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        header = ["order", "index", "window", "start_sample", "baseline_complete", "candidate_complete",
                  "different_text", "different_tokens"]
        timed = "segment_times" in plan
        if timed:
            require(all(len(s.arrivals) == len(s.windows) for s in (a, b)), "missing segment clocks")
            header.extend(("baseline_yield_ns", "candidate_yield_ns"))
        writer.writerow(header)
        for k, (left, right) in enumerate(zip(a.windows, b.windows, strict=True)):
            order, index = divmod(k, len(plan["clips"]))
            for j in range(count(plan["clips"][index]["samples"])):
                total += 1
                dt = di = None
                if left and right:
                    paired += 1
                    dt, di = (int(x != y) for x, y in zip(left[j], right[j], strict=True))
                    text += dt
                    tokens += di
                row = [order, index, j, j * WINDOW, int(bool(left)), int(bool(right)), dt, di]
                if timed:
                    row.extend(s.arrivals[k][j] if s.arrivals[k] else None for s in (a, b))
                writer.writerow(row)
    require(total == settings["planned_windows"], "incomplete window evidence")
    result = dict(settings, paired_windows=paired, unpaired_windows=total - paired,
                  different_text=text, different_tokens=tokens)
    if timed:
        result["segment_times"] = dict(SEGMENT_TIMES, baseline=timing(a.arrivals), candidate=timing(b.arrivals))
    return result
