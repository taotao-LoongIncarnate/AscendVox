"""Opt-in, bounded-window Canary transcription on the original 16 kHz clock."""

from dataclasses import dataclass
from itertools import islice
import math
import unicodedata


def _windows(audio, cap, overlap):
    # Route discovery imports Canary before the worker's audio package is active.
    from audio.windows import split_windows
    return split_windows(audio, cap, overlap)


@dataclass(frozen=True)
class LongSegment:
    start_sample: int
    end_sample: int
    boundary: str
    overlap_samples: int
    removed_words: int
    stop: str
    needs_review: bool
    text: str
    hypothesis: object | None


@dataclass(frozen=True)
class LongResult:
    text: str
    segments: tuple[LongSegment, ...]
    sample_rate: int

    @property
    def samples(self):
        return self.segments[-1].end_sample

    @property
    def processed_samples(self):
        return sum(s.end_sample - s.start_sample for s in self.segments if s.hypothesis is not None)

    @property
    def complete(self):
        return all(s.stop in ("eos", "silence") for s in self.segments)

    @property
    def needs_review(self):
        return any(s.needs_review for s in self.segments)


def _words(text):
    """Track original offsets even when NFC case-folding changes the length."""
    start = None
    for index, char in enumerate(text + " "):
        if unicodedata.category(char)[0] in "LMN":
            if start is None:
                start = index
        elif (char in "'’-‐‑" and start is not None and index + 1 < len(text)
              and unicodedata.category(text[index + 1])[0] in "LMN"):
            continue
        elif start is not None:
            value = unicodedata.normalize("NFC", text[start:index]).casefold()
            yield value.replace("’", "'"), start, index
            start = None


def _splice(left, right, seconds):
    """Drop only an unambiguous multiword suffix/prefix within the overlap."""
    limit = math.ceil(6 * seconds) + 1
    tail = list(_words(left))[-2 * limit:]
    head = list(islice(_words(right), 2 * limit))
    a = [w for w, _, _ in tail]
    b = [w for w, _, _ in head]
    for count in range(min(limit, len(a), len(b)), 1, -1):
        matched = b[:count]
        if a[-count:] != matched:
            continue
        # Preserve legitimate repetitions and whole repeated utterances. Keep the
        # source hypotheses intact for callers reviewing uncertain boundaries.
        if (len(set(matched)) < 2 or count == len(b) or count == len(a)
                or a[-2 * count:-count] == matched or b[count:2 * count] == matched):
            break
        # Preserve punctuation following the matched words if the previous
        # window did not supply terminal punctuation of its own.
        offset = head[count][1] if left[tail[-1][2]:].strip() else head[count - 1][2]
        return right[offset:].lstrip(), count
    return right, 0


def _join(segments):
    if len(segments) == 1:
        return segments[0].text
    parts = []
    for segment in segments:
        value = segment.text.strip()
        if value:
            if parts and value[0] not in ",.:;!?…)]}":
                parts.append(" ")
            parts.append(value)
    return "".join(parts)


def transcribe_long(model, audio, *, source_lang=None, target_lang=None, pnc=None,
                    max_seconds=30.0, overlap_seconds=1.2, batch_size=4, max_new_tokens=None):
    """Split one recording by pauses, using conservative text overlap at hard cuts.

    Segment bounds describe the actual waveform passed to the encoder. There is
    no token alignment. Every source hypothesis and stop reason remains available.
    """
    from audio.decode import RATE

    if model.ref.family != "canary" or model.sample_rate != RATE or model.closed:
        raise ValueError("expected an open 16 kHz Canary model")
    if any(type(v) not in (float, int) or not math.isfinite(v) for v in (max_seconds, overlap_seconds)):
        raise ValueError("expected finite Canary window durations")
    cap, overlap = round(max_seconds * RATE), round(overlap_seconds * RATE)
    if max_seconds < 1 or overlap_seconds < 0 or not 0 <= overlap <= cap // 4:
        raise ValueError("use a window of at least one second and at most a quarter-window overlap")
    if type(batch_size) is not int or not 1 <= batch_size <= model.max_batch:
        raise ValueError("invalid long-form batch size")
    if max_new_tokens is not None and (type(max_new_tokens) is not int or max_new_tokens < 1):
        raise ValueError("invalid long-form generation limit")
    prompt = model.network.codec.prompt(source_lang, target_lang, pnc)
    windows = _windows(audio, cap, overlap)
    segments = []
    while group := list(islice(windows, batch_size)):
        active = [i for i, (_, x, _, _) in enumerate(group) if x.any()]
        outputs = {}
        if active:
            predictions = model.transcribe(
                [group[i][1] for i in active], batch_size=batch_size, source_lang=source_lang,
                target_lang=target_lang, pnc=pnc, max_new_tokens=max_new_tokens, return_hypotheses=True)
            outputs = dict(zip(active, predictions, strict=True))
        for i, (start, x, reason, shared) in enumerate(group):
            hyp = outputs.get(i)
            if hyp is not None and hyp.execution.model_id != model.ref.model_id:
                raise ValueError("foreign Canary long-form hypothesis")
            stop = "silence" if hyp is None else hyp.stop
            value = "" if hyp is None else hyp.text
            removed = 0
            # EOS may carry no words even for a nonzero speech window.
            review = stop not in ("eos", "silence") or (hyp is not None and not value.strip())
            if reason == "window" and hyp is not None:
                previous = segments[-1]
                # Translations can reorder phrases. A matching edge does not
                # locate the overlap, even if the checkpoint defaulted the pair.
                if shared and not prompt.is_translation and previous.stop == stop == "eos":
                    value, removed = _splice(previous.hypothesis.text, value, shared / RATE)
                review |= removed == 0
            segments.append(LongSegment(start, start + len(x), reason, shared, removed, stop, review, value, hyp))
    return LongResult(_join(segments), tuple(segments), RATE)
