"""Plain-text subtitle cues on the original audio clock."""
from __future__ import annotations

from collections.abc import Mapping
from html import escape
from unicodedata import category

import math
from numbers import Real


def format_timestamp(seconds, always_include_hours=False, decimal_marker="."):
    """Format a non-negative time for a transcript or subtitle cue."""
    if (not isinstance(seconds, Real) or isinstance(seconds, bool)
            or not math.isfinite(seconds) or seconds < 0):
        raise ValueError("expected a finite non-negative time")
    if type(always_include_hours) is not bool or not isinstance(decimal_marker, str):
        raise TypeError("invalid time format")
    minutes, milliseconds = divmod(round(seconds * 1000.), 60000)
    hours, minutes = divmod(minutes, 60)
    seconds, fraction = divmod(milliseconds, 1000)
    clock = f"{minutes:02}:{seconds:02}{decimal_marker}{fraction:03}"
    return f"{hours:02}:" + clock if hours or always_include_hours else clock


def _text(value):
    if not isinstance(value, str):
        raise TypeError("subtitle cue text must be a string")
    # Captions are text. Preserve visible characters, flatten line breaks
    # and escape markup, including the timing delimiter in an utterance.
    cleaned = "".join(" " if category(char) == "Cc" else char for char in value)
    plain = " ".join(cleaned.split())
    if not plain:
        raise ValueError("empty subtitle cue")
    return escape(plain, quote=False)


def iter_subtitles(segments, kind):
    """Yield the optional header, then one complete cue per committed segment.

    The output iterator owns the input iterator. Closing the output also
    closes the upstream iterator if supported, including on timing errors.
    """
    if kind not in ("srt", "vtt"):
        raise ValueError("choose srt or vtt")
    marker = "," if kind == "srt" else "."
    previous = 0.
    rows = iter(segments)
    try:
        if kind == "vtt":
            yield "WEBVTT\n\n"
        for i, segment in enumerate(rows, 1):
            if isinstance(segment, Mapping):
                start, end, text = segment["start"], segment["end"], segment["text"]
            else:
                start, end, text = segment.start, segment.end, segment.text
            left = format_timestamp(start, True, marker)
            right = format_timestamp(end, True, marker)
            if start < previous or start >= end or left == right:
                raise ValueError(f"cue {i} needs ordered, non-overlapping times separated at millisecond precision")
            yield f"{i}\n{left} --> {right}\n{_text(text)}\n\n"
            previous = end
    finally:
        close = getattr(rows, "close", None)
        if close is not None:
            close()


def render_subtitles(segments, kind):
    """Write-ready text for a complete SRT or WebVTT file."""
    return "".join(iter_subtitles(segments, kind))
