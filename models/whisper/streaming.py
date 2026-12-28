"""Per-session eager Whisper windows. No KV or provisional text crosses sessions."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import threading
from typing import NamedTuple

import numpy as np

from audio.decode import RATE, pcm16
from audio.vad import StreamSegmenter, _samples, sustained_activity
from .alignment import absolute_time
from .search import TokenLimitError
from .shape import require
from .timestamps import TimestampGrid
from .transcription import Segment, _silent, _text_tokens


class _RetryThresholds(NamedTuple):
    no_speech_threshold: float
    log_prob_threshold: float | None


@dataclass(frozen=True)
class StreamUpdate:
    """Append committed segments once. Replace the entire provisional preview.

    tail_retries lists (preceding segment ID, first sample, exclusive end)
    for optional extra decodes of unassigned audio in this update.
    With a retry guard, tail_checks lists (preceding segment ID, no-speech
    probability, average log probability) for each retry. Empty candidates have two None values.
    """
    committed: tuple[Segment, ...]
    preview: tuple[Segment, ...]
    samples: int
    final: bool
    tail_retries: tuple[tuple[int, int, int], ...] = ()
    tail_checks: tuple[tuple[int, float | None, float | None], ...] = ()


@dataclass(frozen=True)
class StreamLabel:
    """Optional display label for one committed segment, based on a whole detection window."""
    segment_id: int
    evidence: tuple[int, int]  # absolute half-open sample interval at 16 kHz
    detected_language: str
    detected_probability: float
    segment_language: str | None
    language: str | None
    score: float | None
    status: str


@dataclass(frozen=True, kw_only=True)
class LabeledStreamUpdate(StreamUpdate):
    """LanguagePair.stream only. Labels follow committed order, never previews."""
    labels: tuple[StreamLabel, ...]


def _absolute(row, offset, number):
    words = None if row.words is None else [
        replace(w, start=absolute_time(offset, w.start), end=absolute_time(offset, w.end)) for w in row.words
    ]
    return replace(row, id=number, seek=offset // 160 + row.seek,
                   start=absolute_time(offset, row.start), end=absolute_time(offset, row.end), words=words)


class WhisperStream:
    """Feed new mono 16 kHz PCM16LE chunks or normalized arrays in capture order.

    A preview may change. Only a confirmed audio interval can promote its
    candidate and influence later prompts. flush() finalizes the tail and close() discards it.
    For ordered transport, enable require_offsets and pass the first sample
    index on each feed and the exact expected sample count on flush.
    Set retry_tail_ms to opt into raw word alignment and at most one extra
    decode per confirmed window when speech persists past its last word.
    """
    def __init__(self, model, *, chunk_length=30., vad_filter=True, vad_parameters=None,
                 preview_interval=None, condition_on_previous_text=False,
                 language_lock_threshold=None, max_feed_samples=None, require_offsets=False,
                 max_preview_tokens=None, pause_lookback_ms=0, first_preview_interval=None,
                 endpoint_preview_delay=None, early_pause=False, retry_tail_ms=0,
                 retry_no_speech_threshold=None, **options):
        require(type(condition_on_previous_text) is bool, "invalid context flag")
        require(max_feed_samples is None or type(max_feed_samples) is int and 1 <= max_feed_samples <= 30 * RATE,
                "max_feed_samples must be an integer between 1 and 480000")
        require(type(require_offsets) is bool, "require_offsets must be boolean")
        require(max_preview_tokens is None or preview_interval is not None
                and type(max_preview_tokens) is int and 1 <= max_preview_tokens <= model.max_length,
                "max_preview_tokens requires previews and a positive integer within model context")
        self._preview_budget = max_preview_tokens
        self._feed_limit = max_feed_samples
        self._require_offsets = require_offsets
        self._buffer = StreamSegmenter(chunk_length, vad_filter, vad_parameters,
                                       pause_lookback_ms=pause_lookback_ms, early_pause=early_pause)
        require(type(retry_tail_ms) is int and (retry_tail_ms == 0 or
                96 <= retry_tail_ms and retry_tail_ms * (RATE // 1000) < self._buffer.cap),
                "retry_tail_ms must be zero or at least 96 ms and shorter than one window")
        self._retry_tail = retry_tail_ms * (RATE // 1000)
        require(retry_no_speech_threshold is None or (self._retry_tail and
                type(retry_no_speech_threshold) in (float, int) and 0 <= retry_no_speech_threshold <= 1),
                "retry_no_speech_threshold requires retry_tail_ms and a probability in [0,1]")
        if self._retry_tail:
            require(options.setdefault("timestamp_mode", "alignment") == "alignment"
                    and options.setdefault("word_timestamps", True) is True
                    and options.setdefault("without_timestamps", True) is True,
                    "retry_tail_ms requires aligned words without timestamp tokens")
        require(preview_interval is None or type(preview_interval) in (int, float)
                and math.isfinite(preview_interval) and 1 <= preview_interval * RATE <= self._buffer.cap,
                "preview_interval must be a positive duration within one window")
        require(options.pop("clip_timestamps", None) in (None, "0"), "clips require a complete recording")
        batch_size = options.pop("batch_size", 1)
        require(type(batch_size) is int and batch_size == 1, "live windows decode one at a time")
        require(options.pop("repeat_initial_prompt", False) is False, "stream prompts apply to the first utterance")
        detection = options.pop("language_detection_segments", 1)
        require(type(detection) is int and detection == 1,
                "stream language detection uses one completed window")
        require(language_lock_threshold is None or
                type(language_lock_threshold) in (int, float) and 0 <= language_lock_threshold <= 1,
                "language_lock_threshold must be in [0,1] or None")
        self._model = model
        self._model_id = model.model_id
        self._language_pair = None
        self._gate = threading.Lock()
        self._interval = None if preview_interval is None else round(preview_interval * RATE)
        self._condition = condition_on_previous_text
        for label, value in (("first_preview_interval", first_preview_interval),
                             ("endpoint_preview_delay", endpoint_preview_delay)):
            require(value is None or (self._interval and type(value) in (int, float)
                    and math.isfinite(value) and 1 <= value * RATE <= self._buffer.cap),
                    f"{label} requires previews and a positive duration within one window")
        require(first_preview_interval is None or first_preview_interval <= preview_interval,
                "first_preview_interval cannot exceed preview_interval")
        self._first_interval = round(first_preview_interval * RATE) if first_preview_interval else None
        self._endpoint_delay = round(endpoint_preview_delay * RATE) if endpoint_preview_delay else None
        # Validate the same public route even when every input is silent.
        _, info = model.transcribe(np.empty(0, dtype=np.int16), **options)
        self._retry_thresholds = (None if retry_no_speech_threshold is None else
                                  _RetryThresholds(float(retry_no_speech_threshold),
                                                   info.transcription_options.log_prob_threshold))
        if self._endpoint_delay:
            # A short beam can finish a different hypothesis, and changing
            # the output limit may also change the prompt budget.
            require(vad_filter and info.transcription_options.temperatures == (0.,),
                    "endpoint_preview_delay requires VAD and a single temperature of zero")
            require(self._preview_budget is None or self._preview_budget == options.get("max_new_tokens"),
                    "omit max_preview_tokens or match max_new_tokens for endpoint reuse")
        if self._preview_budget is not None:
            limit = options.get("max_new_tokens")
            require(limit is None or self._preview_budget <= limit,
                    "max_preview_tokens cannot exceed max_new_tokens")
            # Apply the real prompt/timestamp rules to the provisional budget.
            checked = info.transcription_options
            preview = dict(options, max_new_tokens=self._preview_budget,
                           temperature=checked.temperatures, suppress_tokens=checked.suppress_tokens)
            model.transcribe(np.empty(0, dtype=np.int16), **preview)
        self._threshold = language_lock_threshold
        if self._threshold is not None and (options.get("language") is not None or
                info.transcription_options.multilingual or len(model.supported_languages) == 1):
            self._threshold = None
        self._initial = info.transcription_options.initial_prompt
        if self._condition and isinstance(self._initial, str):
            self._initial = _text_tokens(model._check(), model._ctx.spec, self._initial, "initial_prompt")
        self._options = dict(options)
        self._options.pop("initial_prompt", None)
        self._options["temperature"] = info.transcription_options.temperatures
        self._options["suppress_tokens"] = info.transcription_options.suppress_tokens
        self._prefix = self._options.pop("prefix", None)
        timing = getattr(info.transcription_options, "timestamp_mode", options.get("timestamp_mode"))
        self._clock = TimestampGrid(model._check()) if timing == "tokens" else None
        self.reset()

    def _check(self):
        require(not self._closed, "stream closed, reset before reuse")
        require(self._model.model_id == self._model_id, "stream model identity changed")
        self._model._check()

    def reset(self):
        """Explicitly begin another recording on the same verified model."""
        with self._gate:
            self._model._check()
            require(self._model.model_id == self._model_id, "stream model identity changed")
            self._closed = False
            self._buffer.reset()
            self._count = self._last_preview = 0
            self._preview_rounds = self._preview_exhaustions = 0
            self._endpoint_previews = self._endpoint_reuses = 0
            self._first_pending = True
            self._probe_after = 0
            self._attempted_endpoint = self._candidate = None
            self._history, self._prefix_active = self._initial, self._prefix
            self._language = self._options.get("language")
            self._preview = ()

    def close(self):
        """Cancel without decoding pending samples. The model remains available."""
        with self._gate:
            self._discard()

    def _discard(self):
        self._closed = True
        self._buffer.reset()
        self._preview, self._history = (), None
        self._attempted_endpoint = self._candidate = None

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *_):
        self.close()

    def _decode(self, offset, raw, commit, prior_rows=0, *, endpoint=None, tail_checks=None, labels=None):
        if commit:
            saved, self._candidate = self._candidate, None
            self._attempted_endpoint = None
            # Within one append-only session the same absolute interval is
            # the same PCM. Any intervening commit or reset clears the slot.
            if saved is not None and saved[0] == (offset, offset + len(raw)//2):
                self._endpoint_reuses += 1
                return self._confirm(saved[1], saved[2], False, offset, raw, labels)
        pcm = np.frombuffer(raw, dtype="<i2")
        # Even completely silent waveforms produce a language posterior in
        # Whisper. Never use a constant signal to start a guarded session.
        if self._threshold is not None and (not len(pcm) or pcm.min() == pcm.max()):
            return []
        params = dict(self._options, language=self._language, initial_prompt=self._history,
                      prefix=self._prefix_active, condition_on_previous_text=False)
        if not commit and self._preview_budget is not None:
            params["max_new_tokens"] = self._preview_budget
        segments, info = self._model.transcribe(pcm, **params)
        uncertain = (self._threshold is not None and self._language is None and
                     info.language_probability < self._threshold)
        if uncertain and not commit:
            # Generation is lazy. Wait for more samples before spending a
            # decoder pass on a preview in a language we cannot yet trust.
            return []
        rows = [_absolute(row, offset, self._count + prior_rows + i)
                for i, row in enumerate(segments, 1)]
        if tail_checks is not None and self._retry_thresholds and rows:
            # Apply the usual Whisper silence rule to this extra candidate
            # only, before it can advance history, numbering or language.
            require(len(rows) == 1 and rows[0].start == offset/RATE
                    and rows[0].end == (offset + len(pcm))/RATE, "invalid retry candidate")
            candidate = rows[0]
            probability, score = float(candidate.no_speech_prob), float(candidate.avg_logprob)
            require(0 <= probability <= 1 and math.isfinite(score), "invalid retry scores")
            tail_checks.append((self._count, probability, score))
            if _silent(candidate, self._retry_thresholds):
                return []
        if commit:
            return self._confirm(rows, info, uncertain, offset, raw, labels)
        if endpoint is not None:
            self._candidate = endpoint, rows, info
            self._endpoint_previews += 1
            # Segment is frozen but the public tokens and words are lists.
            # Never let mutations of provisional output enter final history.
            return [replace(row, tokens=list(row.tokens),
                            words=None if row.words is None else list(row.words)) for row in rows]
        return rows

    def _confirm(self, rows, info, uncertain, offset, raw, labels):
        self._prefix_active = None
        previous = self._history if isinstance(self._history, list) else []
        self._history = None
        if rows:
            if labels is not None:
                labels.extend(self._language_pair._stream_labels(rows, info, offset, raw))
            self._count += len(rows)
            opts = info.transcription_options
            if not opts.multilingual and not uncertain:
                self._language = info.language
            if not uncertain and self._condition and rows[-1].temperature <= opts.prompt_reset_on_temperature:
                ids = [token for row in rows for token in row.tokens]
                if self._clock:
                    ids = self._clock.text(ids)
                self._history = (previous + ids)[-(self._model.max_length // 2 - 1):]
        return rows

    def _commit(self, offset, raw, retries, checks, labels):
        rows = self._decode(offset, raw, True, labels=labels)
        if not self._retry_tail or not rows or (self._threshold is not None and self._language is None):
            return rows
        # The outer segmenter owns the entire window. A second pass can
        # only append after the last aligned word of its single hypothesis.
        end = offset + len(raw) // 2
        require(len(rows) == 1 and rows[0].words and rows[0].start == offset/RATE
                and rows[0].end == end/RATE, "tail retry needs one aligned window")
        first = rows[0]
        split = round(first.words[-1].end * RATE)
        if split <= offset or end - split < self._retry_tail:
            return rows
        tail = memoryview(raw).cast("B")[2*(split-offset):]
        if not sustained_activity(tail, self._retry_tail):
            return rows
        # Never retry a retry. A preview contains the first pass only,
        # including when its exact interval was promoted to this commit.
        retries.append((first.id, split, end))
        history = self._history
        previous_checks = len(checks)
        more = self._decode(split, tail, True, tail_checks=checks, labels=labels)
        if self._retry_thresholds and len(checks) == previous_checks:
            require(not more, "missing retry scores")
            checks.append((first.id, None, None))
        if not more:
            self._history = history
            return rows
        require(len(more) == 1 and more[0].start == split/RATE and more[0].end == end/RATE,
                "tail retry changed the interval")
        return [replace(first, end=split/RATE), more[0]]

    @property
    def retry_thresholds(self):
        """Extra-only (no_speech_threshold, log_prob_threshold), or None."""
        return self._retry_thresholds

    @property
    def endpoint_previews(self):
        """Complete provisional decodes held for possible reuse since reset."""
        return self._endpoint_previews

    @property
    def endpoint_reuses(self):
        """Final windows that matched their provisional decode since reset."""
        return self._endpoint_reuses

    @property
    def pending_endpoint(self):
        """Half-open absolute sample range eligible for reuse, or None."""
        return self._candidate[0] if self._candidate is not None else None

    @property
    def preview_rounds(self):
        """Fresh provisional evaluations since reset, including empty ones."""
        return self._preview_rounds

    @property
    def preview_exhaustions(self):
        """Provisional rounds discarded for lack of EOS before the token limit."""
        return self._preview_exhaustions

    @property
    def pending_samples(self):
        """Current PCM retained for segmentation, including any silence."""
        return self._buffer.pending

    @property
    def pending_limit_samples(self):
        """Upper bound on retained PCM. Caller input and model state are separate."""
        return self._buffer.buffer_limit

    def _committed(self, chunk):
        """Do not decode an entire large caller buffer before the first yield."""
        require(not self._require_offsets, "use stream().feed with explicit offsets")
        limit = min(RATE, self._buffer.cap, self._feed_limit or RATE)
        if isinstance(chunk, np.ndarray):
            require(chunk.ndim == 1, "use a mono array sampled at 16000 Hz")
            view = chunk
        else:
            _samples(chunk)
            view = memoryview(chunk).cast("B")
            limit *= 2
        for start in range(0, max(1, len(view)), limit):
            yield from self.feed(view[start:start+limit]).committed

    def _preview_if_due(self, samples):
        first = self._first_interval if self._first_pending else None
        due = first is None and samples - self._last_preview >= self._interval
        if not due and not (first or self._endpoint_delay):
            return
        if samples < self._probe_after and (not due or self._attempted_endpoint is not None):
            return
        endpoint = None
        if first or self._endpoint_delay:
            # Keep small caller packets from forcing a VAD pass per sample.
            self._probe_after = samples + min(RATE//10, self._interval)

            def select(spans):
                nonlocal endpoint
                if self._attempted_endpoint is not None:
                    if spans == (self._attempted_endpoint,):
                        return False
                    self._candidate = self._attempted_endpoint = None
                if self._endpoint_delay and len(spans) == 1 and samples-spans[0][1] >= self._endpoint_delay:
                    self._attempted_endpoint = endpoint = spans[0]
                return due or endpoint is not None or (first and spans and spans[0][1]-spans[0][0] >= first)

            spans = self._buffer.preview(select=select)
            if spans is None:
                return
        else:
            spans = self._buffer.preview()
        self._first_pending = False
        self._last_preview = samples
        preview = []
        try:
            for offset, raw in spans:
                preview.extend(self._decode(offset, raw, False, len(preview), endpoint=endpoint))
        except TokenLimitError:
            # An extra decode on the first syllables or a tentative pause
            # can run out of context. Preserve strict historical behavior
            # for plain periodic previews with no explicit token budget.
            if self._preview_budget is None and not (self._first_interval or self._endpoint_delay):
                raise
            # Never publish a partial round. Keep the previous display
            # unless a confirmed row already cleared it during this call.
            self._preview_exhaustions += 1
        else:
            self._preview = tuple(preview)
        self._preview_rounds += 1

    def feed(self, chunk, *, final=False, start_sample=None, allow_preview=True):
        """Accept new samples. An offset mismatch or size error consumes nothing.

        Set allow_preview=False to defer provisional computation for this call
        while catching up. Confirmed output always takes priority. A previous
        preview remains visible until replaced or cleared by confirmation.
        """
        require(type(final) is bool, "final must be boolean")
        require(type(allow_preview) is bool, "allow_preview must be boolean")
        if not self._gate.acquire(blocking=False):
            raise RuntimeError("concurrent feed on one stream")
        try:
            try:
                self._check()
            except Exception:
                self._discard()
                raise
            if self._require_offsets or start_sample is not None:
                require(type(start_sample) is int and start_sample == self._buffer.samples,
                        "expected start_sample at the next unconsumed sample")
            # Check the caller-owned packet before allocating a PCM conversion.
            if isinstance(chunk, np.ndarray):
                require(chunk.ndim == 1, "use a mono array sampled at 16000 Hz")
                count = len(chunk)
            else:
                count = len(_samples(chunk))
            require(self._feed_limit is None or count <= self._feed_limit, "packet exceeds max_feed_samples")
            data = pcm16(chunk) if isinstance(chunk, np.ndarray) else chunk
            try:
                committed, retries, checks = [], [], []
                labels = [] if self._language_pair is not None else None
                for offset, raw in self._buffer.push(data, final=final):
                    committed.extend(self._commit(offset, raw, retries, checks, labels))
                    self._preview = ()
                    self._last_preview = self._buffer.offset
                    self._first_pending = True
                    self._probe_after = 0
                samples = self._buffer.samples
                if self._attempted_endpoint is not None and self._attempted_endpoint[0] < self._buffer.offset:
                    self._candidate = self._attempted_endpoint = None
                if final:
                    self._discard()
                elif allow_preview and self._interval:
                    self._preview_if_due(samples)
                if labels is not None:
                    return LabeledStreamUpdate(tuple(committed), self._preview, samples, final,
                                               tuple(retries), tuple(checks), labels=tuple(labels))
                return StreamUpdate(tuple(committed), self._preview, samples, final, tuple(retries), tuple(checks))
            except Exception:
                # A failed decode may already have consumed a window. Never let a
                # retry append audio twice or reuse its half-committed context.
                self._discard()
                raise
        finally:
            self._gate.release()

    def flush(self, *, end_sample=None):
        """Commit the tail. end_sample is the exclusive recording length at 16 kHz."""
        return self.feed(b"", final=True, start_sample=end_sample)
