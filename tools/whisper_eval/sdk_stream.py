"""Sample-accurate, text-free evidence for a single, uninterrupted SDK stream."""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import math
import re
import time

from evaluation.wer import words
from models.whisper.search import TokenLimitError
from evaluation.word_timestamps import align
from .display import Prefix, Revisions, p95, percent
from .long_form import distance, sample_index
from .plan import HASH, LANG, RATE, identity, require

NS = 1_000_000_000 // RATE
MS = 1_000_000
UNITS = ("words", "chars")
LEGACY = "whisper-sdk-stream-v1"
SCHEMA = "whisper-sdk-stream-v2"
EDITS = ("correct", "deletions", "insertions", "substitutions")
MAX_AUDIO = 3600 * RATE
RETRY_LOG_PROB_THRESHOLD = -1.


def integer(value, low=0, high=2**63 - 1):
    return type(value) is int and low <= value <= high


@dataclass(frozen=True)
class Settings:
    clock: str
    device: str
    compute_type: str
    metric: str
    vad: str
    packet_ms: int = 100
    preview_ms: int = 1000
    window_ms: int = 30000
    gap_ms: int = 1500
    min_silence_ms: int = 600
    speech_pad_ms: int = 180
    queue_limit_ms: int = 5000
    preview_queue_ms: int | None = None
    max_preview_tokens: int | None = None
    beam_size: int = 1
    max_first_ms: int | None = None
    max_stable_ms: int | None = None
    max_final_ms: int | None = None
    max_error_percent: float | None = None
    pause_lookback_ms: int = 0
    min_speech_ms: int = 0
    first_preview_ms: int = 0
    endpoint_preview_ms: int = 0
    max_new_tokens: int | None = None
    early_pause: bool = False
    retry_tail_ms: int = 0
    retry_no_speech_threshold: float | None = None

    def __post_init__(self):
        require(self.clock in ("projected", "realtime") and self.metric in ("wer", "cer")
                and self.vad in ("off", "acoustic", "silero"), "invalid replay mode")
        require(self.device in ("cpu", "910B3") and self.compute_type in ("float16", "float32")
                and (self.device == "cpu" or self.compute_type == "float16"), "invalid device or precision")
        require(integer(self.packet_ms, 20, 1000) and integer(self.window_ms, 500, 30000)
                and integer(self.preview_ms, 0, self.window_ms)
                and (not self.preview_ms or self.preview_ms >= self.packet_ms)
                and integer(self.gap_ms, 0, 10000) and integer(self.min_silence_ms, 0, 10000)
                and integer(self.speech_pad_ms, 0, 5000) and integer(self.queue_limit_ms, 1, 120000)
                and integer(self.beam_size, 1, 16), "invalid packet, window, VAD or queue limit")
        require(self.preview_queue_ms is None or self.preview_ms > 0
                and integer(self.preview_queue_ms, 0, self.queue_limit_ms), "invalid preview queue limit")
        require(self.max_preview_tokens is None or self.preview_ms > 0
                and integer(self.max_preview_tokens, 1, 4096), "invalid preview token budget")
        require(self.vad != "silero" or self.window_ms >= 32 + 2 * self.speech_pad_ms,
                "window too short for Silero frame and margins")
        require(integer(self.pause_lookback_ms, 0, 30000) and not (self.pause_lookback_ms and self.vad == "silero"),
                "pause lookback requires acoustic or disabled VAD")
        require(type(self.early_pause) is bool and (not self.early_pause or self.pause_lookback_ms),
                "early pause requires a lookback")
        require(integer(self.retry_tail_ms) and (not self.retry_tail_ms or
                96 <= self.retry_tail_ms < self.window_ms), "invalid minimum tail for a retry")
        cutoff = self.retry_no_speech_threshold
        require(cutoff is None or (self.retry_tail_ms and type(cutoff) in (int, float) and 0 <= cutoff <= 1),
                "retry confidence guard requires a tail retry and a probability")
        require(integer(self.min_speech_ms, 0, 30000) and not (self.min_speech_ms and self.vad == "off"),
                "a minimum speech duration requires VAD")
        require(self.vad != "acoustic" or self.min_speech_ms <= self.window_ms,
                "minimum speech duration exceeds the acoustic streaming window")
        require(integer(self.first_preview_ms, 0, self.preview_ms),
                "first preview delay must fit the normal preview interval")
        require(self.max_new_tokens is None or integer(self.max_new_tokens, 1, 4096)
                and (self.max_preview_tokens is None or self.max_preview_tokens <= self.max_new_tokens),
                "invalid final token budget")
        require(integer(self.endpoint_preview_ms, 0, self.window_ms)
                and (not self.endpoint_preview_ms or self.vad != "off" and self.preview_ms > 0
                     and (self.max_preview_tokens is None or self.max_preview_tokens == self.max_new_tokens)),
                "endpoint previews require VAD, previews and matching decode budgets")
        for x in (self.max_first_ms, self.max_stable_ms, self.max_final_ms):
            require(x is None or integer(x, 0, 3_600_000), "invalid delay limit")
        x = self.max_error_percent
        require(x is None or type(x) in (float, int) and 0 <= x <= 100, "invalid error limit")

    @property
    def packet(self):
        return self.packet_ms * 16

    def options(self, language, silero_model):
        require((self.vad == "silero") == (silero_model is not None), "Silero needs a local model")
        vad = None
        if self.vad != "off":
            vad = dict(min_silence_duration_ms=self.min_silence_ms, speech_pad_ms=self.speech_pad_ms)
            if self.min_speech_ms:
                vad["min_speech_duration_ms"] = self.min_speech_ms
            if silero_model is not None:
                vad["silero_model"] = silero_model
        guard = {} if self.retry_no_speech_threshold is None else dict(
            retry_no_speech_threshold=self.retry_no_speech_threshold, log_prob_threshold=RETRY_LOG_PROB_THRESHOLD)
        return dict(language=language, chunk_length=self.window_ms / 1000,
                    preview_interval=self.preview_ms / 1000 or None, beam_size=self.beam_size,
                    temperature=0., without_timestamps=True, word_timestamps=True,
                    feature_padding="faster_whisper", condition_on_previous_text=False,
                    vad_filter=vad is not None, vad_parameters=vad,
                    max_feed_samples=self.packet, require_offsets=True, max_preview_tokens=self.max_preview_tokens,
                    pause_lookback_ms=self.pause_lookback_ms, early_pause=self.early_pause,
                    first_preview_interval=self.first_preview_ms / 1000 or None,
                    endpoint_preview_delay=self.endpoint_preview_ms / 1000 or None,
                    max_new_tokens=self.max_new_tokens, retry_tail_ms=self.retry_tail_ms, **guard)


def bounds(settings, clips):
    require(type(clips) is list and 1 <= len(clips) <= 512, "invalid clip count")
    starts, ends = [], []
    for n, w, c in clips:
        require(integer(n, 1, 120 * RATE) and integer(w, 1, 10000)
                and integer(c, w, 20000), "invalid reference units or duration")
        start = ends[-1] + 16 * settings.gap_ms if ends else 0
        starts.append(start)
        ends.append(start + n)
    require(ends[-1] <= MAX_AUDIO, "recording exceeds one hour")
    return starts, ends


def plan_for(settings, clips, language, model_id, pcm, labels):
    bounds(settings, clips)
    require(LANG.fullmatch(language) and re.fullmatch("wsp-[0-9a-f]{64}", model_id)
            and HASH.fullmatch(pcm) and HASH.fullmatch(labels), "invalid model, input or label binding")
    config = asdict(settings)
    # Preserve the original plan binding when these options are disabled.
    for name in ("pause_lookback_ms", "min_speech_ms", "first_preview_ms", "endpoint_preview_ms",
                 "max_new_tokens", "early_pause", "retry_tail_ms"):
        if not config[name]:
            del config[name]
    decoding = dict(temperature=0., word_timestamps=True, without_timestamps=True,
                    feature_padding="faster_whisper", condition_on_previous_text=False)
    if settings.retry_no_speech_threshold is None:
        del config["retry_no_speech_threshold"]
    else:
        decoding["retry_log_prob_threshold"] = RETRY_LOG_PROB_THRESHOLD
    return dict(schema=SCHEMA, settings=config, clips=clips, language=language,
                model_id=model_id, pcm_sha256=pcm, references_sha256=labels, decoding=decoding)


def _too_large(ref, hyp):
    # Bound both the per-clip edit matrices and the continuous bit-vector calculation.
    return (max(sum(ref), sum(hyp)) > 100000 or
            any((n + 1) * (m + 1) > 8000000 for n, m in zip(ref, hyp, strict=True)))


def _prefix(sequence, other):
    for i, (a, b) in enumerate(zip(sequence, other)):
        if a != b:
            return i
    return min(len(sequence), len(other))


def _overlap(a, b, cap):
    """An adjacent repetition candidate can be genuine speech."""
    return next((n for n in range(min(len(a), len(b), cap), 0, -1) if a[-n:] == b[:n]), 0)


class Observer:
    """Keep words only in memory. Persist aggregate segment and display lengths."""
    def __init__(self, starts, ends):
        self.starts, self.ends = starts, ends
        self.fixed = [[] for _ in starts]
        self.previous = {}
        self.first = {}
        self.provisional = set()
        self.count = self.right = 0
        self.last = ()

    def _groups(self, row):
        require(row.words is not None and "".join(w.word for w in row.words) == row.text,
                "incomplete word evidence")
        pos = sample_index(row.start)
        end = sample_index(row.end)
        blocks = {}
        for w in row.words:
            left, right = sample_index(w.start), sample_index(w.end)
            require(pos <= left <= right <= end, "non-monotonic word times")
            pos = right
            mid = (left + right) // 2
            i = bisect_right(self.starts, mid) - 1
            units = words(w.word)
            if units:
                block = blocks.setdefault(i, [left, right, [], 0])
                block[1] = right
                block[2].extend(units)
                if mid >= self.ends[i]:
                    block[3] += len(units)
        return blocks

    def record(self, update, samples, final):
        require(update.samples == samples and update.final is final and not (final and update.preview),
                "wrong stream clock or terminal preview")
        commits, preview, changed = [], defaultdict(list), set()
        count, right = self.count, self.right
        for fixed, rows in ((True, update.committed), (False, update.preview)):
            for row in rows:
                count += 1
                a, b = sample_index(row.start), sample_index(row.end)
                require(type(row.id) is int and row.id == count and right <= a <= b <= samples,
                        "invalid segment clock or numbering")
                right = b
                blocks = self._groups(row)
                if not fixed:
                    for i, (_, _, units, _) in blocks.items():
                        preview[i].extend(units)
                    continue
                parts, text = [], []
                for i, (left, stop, units, gap) in blocks.items():
                    self.fixed[i].extend(units)
                    changed.add(i)
                    text.extend(units)
                    parts.append([i, left, stop, len(units), sum(map(len, units)), gap])
                text = tuple(text)
                repeat = [_overlap(self.last, text, 8), _overlap("".join(self.last), "".join(text), 24)]
                commits.append([count, a, b, repeat, parts])
                self.count, self.right, self.last = count, right, text

        views = []
        for i in sorted(self.provisional | changed | preview.keys()):
            seq = tuple(self.fixed[i]) + tuple(preview.get(i, ()))
            old = self.previous.get(i, ())
            if old == seq and i not in changed:
                continue
            initial = self.first.setdefault(i, seq) if seq else self.first.get(i, ())
            views.append([i, [len(seq), _prefix(seq, old), _prefix(seq, initial)],
                          [len("".join(seq)), _prefix("".join(seq), "".join(old)),
                           _prefix("".join(seq), "".join(initial))]])
            self.previous[i] = seq
        self.provisional = set(preview)
        return commits, views

    def quality(self, labels):
        lengths = lambda rows: [sum(map(len, row)) for row in rows]
        if _too_large(lengths(labels), lengths(self.fixed)):
            return {"error": "alignment_limit"}
        counts = []
        for ref, hyp in zip(labels, self.fixed, strict=True):
            item = []
            for left, right in ((ref, hyp), ("".join(ref), "".join(hyp))):
                _, ambiguous, edits = align(left, right)
                item.append([*(edits[key] for key in EDITS), ambiguous])
            counts.append(item)
        # Remove timing attribution entirely for a second, continuous comparison.
        ref = [s for row in labels for s in row]
        hyp = [s for row in self.fixed for s in row]
        return dict(clips=counts, continuous=[distance(ref, hyp), distance("".join(ref), "".join(hyp))])


def replay(settings, clips, stream, pcm, labels, sync, *, now=time.monotonic_ns, wait=time.sleep):
    """Time only synchronous SDK calls. Replay waits are outside service cost."""
    starts, ends = bounds(settings, clips)
    require(len(pcm) == 2 * ends[-1], "wrong input length")
    observer = Observer(starts, ends)
    previous = finish = rounds = exhausted = reuses = candidates = 0
    events = []
    source = memoryview(pcm)
    origin = now()
    while True:
        final = previous == ends[-1]
        end = min(previous + settings.packet, ends[-1])
        due = NS * end
        part = source[2*previous:2*end]
        if settings.clock == "realtime":
            while (remaining := due - (now() - origin)) > 0:
                wait(remaining / 1e9)
        t = now()
        start = t - origin if settings.clock == "realtime" else max(due, finish)
        event = dict(samples=end, flush=final, start_ns=start, service_ns=0,
                     commits=[], views=[], pending=None, fresh=False, exhausted=False, error=None)
        if settings.endpoint_preview_ms:
            event.update(endpoint=None, reused=False)
        if settings.retry_tail_ms:
            event["tail_retries"] = []
        if settings.retry_no_speech_threshold is not None:
            event["tail_checks"] = []
        events.append(event)
        if start - due > settings.queue_limit_ms * MS:
            event["error"] = "queue_limit"
            break
        try:
            allow = settings.preview_queue_ms is None or start - due <= settings.preview_queue_ms * MS
            update = (stream.flush(end_sample=end) if final
                      else stream.feed(part, start_sample=previous, allow_preview=allow))
            sync()
        except Exception as exc:
            event["service_ns"] = now() - t
            event["error"] = "token_limit" if isinstance(exc, TokenLimitError) else "inference"
            break
        event["service_ns"] = now() - t
        finish = start + event["service_ns"]
        try:
            commits, views = observer.record(update, end, final)
            pending = stream.pending_samples
            require(integer(stream.preview_rounds, rounds, rounds + 1), "invalid preview clock")
            fresh = stream.preview_rounds > rounds
            rounds = stream.preview_rounds
            require(integer(stream.preview_exhaustions, exhausted, exhausted + int(fresh)), "invalid preview budget")
            over = stream.preview_exhaustions > exhausted
            exhausted = stream.preview_exhaustions
            require(integer(pending, 0, min(stream.pending_limit_samples, end))
                    and (not final or pending == 0), "invalid pending PCM")
            extra = {}
            if settings.endpoint_preview_ms:
                endpoint = stream.pending_endpoint
                expected = candidates + int(fresh and endpoint is not None)
                require(integer(stream.endpoint_reuses, reuses, reuses+1)
                        and integer(stream.endpoint_previews, expected, expected), "invalid endpoint counters")
                extra.update(endpoint=list(endpoint) if endpoint else None, reused=stream.endpoint_reuses > reuses)
                reuses, candidates = stream.endpoint_reuses, expected
            if settings.retry_tail_ms:
                if settings.retry_no_speech_threshold is not None:
                    require(stream.retry_thresholds == (settings.retry_no_speech_threshold,
                                                        RETRY_LOG_PROB_THRESHOLD), "wrong retry guard")
                    extra["tail_checks"] = [list(item) for item in update.tail_checks]
                extra["tail_retries"] = [list(item) for item in update.tail_retries]
        except Exception:
            event["error"] = "invalid_update"
            break
        event.update(commits=commits, views=views, pending=pending, fresh=fresh, exhausted=over, **extra)
        if final:
            break
        previous = end
    if events[-1]["error"]:
        return events, None
    return events, observer.quality(labels)


class TailReview:
    """Validate non-recursive retries within one confirmed parent window."""

    def __init__(self, config):
        self.minimum = config.retry_tail_ms * 16
        self.cap = config.window_ms * 16
        self.attempts = self.additions = self.samples = 0
        self.threshold = config.retry_no_speech_threshold
        self.checked = self.filtered = 0

    def decisions(self, items, count):
        """Recompute the guard independently from its two public scores."""
        require(type(items) is list and len(items) == count, "missing or extra retry checks")
        previous, result = 0, {}
        for item in items:
            require(type(item) is list and len(item) == 3, "invalid retry check")
            index, probability, score = item
            require(integer(index, previous+1), "out of order retry check")
            previous = index
            if probability is None and score is None:
                result[index] = None
                continue
            require(type(probability) in (int, float) and 0 <= probability <= 1 and
                    type(score) in (int, float) and math.isfinite(score), "invalid retry scores")
            result[index] = probability > self.threshold and score <= RETRY_LOG_PROB_THRESHOLD
            self.checked += 1
        return result

    def observe(self, event):
        rows, attempts = event["commits"], event["tail_retries"]
        require(type(attempts) is list and len(attempts) <= len(rows), "invalid tail retries")
        checks = {} if self.threshold is None else self.decisions(event["tail_checks"], len(attempts))
        cursor = 0
        for item in attempts:
            require(type(item) is list and len(item) == 3 and all(integer(v) for v in item),
                    "invalid retry interval")
            index, split, end = item
            pos = index - rows[0][0]
            require(cursor <= pos < len(rows), "tail retry repeated or missing its parent")
            _, start, stop, _, parts = rows[pos]
            require(start < split <= end - self.minimum and end - start <= self.cap
                    and (not parts or parts[-1][2] <= split), "tail retry overlaps aligned words or exceeds window")
            cursor = pos + 1
            if stop != end:
                require(stop == split and cursor < len(rows) and rows[cursor][1:3] == [split, end],
                        "tail retry does not partition the window")
                require(self.threshold is None or checks.pop(index, None) is False,
                        "missing or failed check for appended tail")
                cursor += 1
                self.additions += 1
            elif index in checks:
                decision = checks.pop(index)
                require(decision is not False, "accepted tail is missing")
                self.filtered += int(decision is True)
            self.attempts += 1
            self.samples += end - split
        require(not checks, "retry check without an attempt")


class EndpointReview:
    """Track the single pending candidate and endpoints actually released."""

    def __init__(self, config):
        self.cap = 16 * config.window_ms
        self.delay = 16 * config.endpoint_preview_ms
        self.pending = None
        self.created = self.reused = 0

    def observe(self, event):
        previous, current = self.pending, event["endpoint"]
        released = event["samples"] - event["pending"]
        if event["reused"]:
            require(previous and previous[1] <= released, "endpoint not confirmed")
            if event["commits"]:
                # A silent hypothesis has no rows. The first visible row
                # may instead belong to another window in this packet.
                index, a, b = event["commits"][0][:3]
                retries = event.get("tail_retries")
                if retries and retries[0][0] == index:
                    # TailReview already proved that both aligned pieces
                    # belong to the same original promoted interval.
                    b = retries[0][2]
                require([a, b] == previous or a >= previous[1], "endpoint range changed")
            self.reused += 1
        if current is not None:
            require(type(current) is list and len(current) == 2
                    and integer(current[0], released)
                    and integer(current[1], current[0]+1, event["samples"]-self.delay)
                    and current[1]-current[0] <= self.cap and not event["exhausted"]
                    and event["fresh"] == (current != previous), "invalid provisional endpoint")
            self.created += event["fresh"]
        self.pending = current


def distribution(values):
    ordered = sorted(x for x in values if x is not None)
    n = len(ordered)
    return dict(n=n, p50=ordered[(n - 1) // 2] if n else None, p95=p95(ordered),
                min=ordered[0] if n else None, max=ordered[-1] if n else None)


class Review:
    """Reconstruct delivery and quality exclusively from non-lexical evidence."""
    def __init__(self, plan):
        self.cfg = Settings(**plan["settings"])
        self.clips = plan["clips"]
        expected = plan_for(self.cfg, self.clips, plan["language"], plan["model_id"],
                            plan["pcm_sha256"], plan["references_sha256"])
        if plan["schema"] == LEGACY:
            require(self.cfg.retry_no_speech_threshold is None, "legacy plans lack retry confidence evidence")
            expected["schema"] = LEGACY
        require(plan == expected, "invalid plan")
        self.starts, self.ends = bounds(self.cfg, self.clips)
        self.first, self.last = {}, {}
        self.left, self.right = {}, {}
        self.visible, self.segment_counts = {}, Counter()
        self.prefix = {name: [Prefix() for _ in self.clips] for name in UNITS}
        self.fixed = [[0, 0] for _ in self.clips]
        self.replaceable = Counter()
        self.previewed = set()
        self.count = self.edge = 0
        self.last_clip = -1
        self.prev = [0, 0]
        self.repeats = [0, 0]
        self.repeat_edges = [0, 0]
        self.merged = self.gap = self.empty = 0

    def commits(self, rows, samples, finish):
        changed = {}
        for index, a, b, repeat, parts in rows:
            require(integer(index) and index == self.count + 1 and integer(a, self.edge, samples)
                    and integer(b, a, samples), "incorrect committed segment clock")
            self.count, self.edge = index, b
            self.merged += len(parts) > 1
            self.empty += not parts
            previous, cursor = -1, a
            width = [0, 0]
            for i, left, stop, nw, nc, gap in parts:
                require(integer(i, max(self.last_clip, previous+1), len(self.clips)-1) and integer(left, cursor, b)
                        and integer(stop, max(left, self.starts[i]), b)
                        and (i+1 == len(self.clips) or left < self.starts[i+1])
                        and integer(nw, 1) and integer(nc, nw) and integer(gap, 0, nw)
                        and (not gap or stop >= self.ends[i]), "invalid word group")
                self.last_clip = previous = i
                cursor = stop
                changed.setdefault(i, self.fixed[i].copy())
                self.first.setdefault(i, finish)
                self.last[i] = finish
                self.left.setdefault(i, left)
                self.right[i] = stop
                self.segment_counts[i] += 1
                self.gap += gap
                for k, size in enumerate((nw, nc)):
                    self.fixed[i][k] += size
                    width[k] += size
            for k, (cap, n) in enumerate(zip((8, 24), repeat, strict=True)):
                require(integer(n, 0, min(self.prev[k], width[k], cap)), "impossible adjacent repetition")
                self.repeats[k] += n
                self.repeat_edges[k] += bool(n)
            self.prev = width
        return changed

    def observe(self, event, finish):
        changed = self.commits(event["commits"], event["samples"], finish)
        previous = -1
        for i, word, char in event["views"]:
            require(integer(i, previous+1, len(self.clips)-1) and self.starts[i] <= event["samples"]
                    and len(word) == len(char) == 3 and all(integer(x) for x in word+char)
                    and all(a <= b for a, b in zip(word, char)) and bool(word[0]) == bool(char[0]),
                    "invalid prefix counts")
            previous = i
            elapsed = (finish - self.starts[i] * NS) / MS
            if word[0]:
                self.visible.setdefault(i, elapsed)
            before = changed.pop(i, self.fixed[i])
            if word[0] > self.fixed[i][0]:
                self.previewed.add(i)
            for k, (name, triple) in enumerate(zip(UNITS, (word, char))):
                require(triple[1] >= before[k] and triple[0] >= self.fixed[i][k],
                        "committed prefix was removed")
                require((event["fresh"] and not event["exhausted"]) or triple[0] == self.fixed[i][k],
                        "preview changed without a completed evaluation")
                state = self.prefix[name][i]
                self.replaceable[name] += state.last - before[k]
                state.observe(triple, elapsed, bool(self.fixed[i][k]))
        require(not changed, "missing committed display update")

    def quality(self, scores):
        require(type(scores) is dict and scores.keys() == {"clips", "continuous"}
                and len(scores["clips"]) == len(self.clips) and len(scores["continuous"]) == 2,
                "incomplete lexical counts")
        result = {}
        for k, name in enumerate(UNITS):
            metrics = Counter()
            for i, row in enumerate(scores["clips"]):
                require(len(row) == 2 and len(row[k]) == 5 and all(integer(n) for n in row[k]),
                        "invalid lexical counts")
                c, d, ins, sub, ambiguous = row[k]
                n, m = self.clips[i][k+1], self.fixed[i][k]
                require(self.prefix[name][i].last == m and c + d + sub == n
                        and c + ins + sub == m and d + ins + sub <= max(n, m)
                        and ambiguous <= n, "inconsistent lexical counts or stale preview")
                metrics.update(dict(zip((*EDITS, "ambiguous"), row[k])))
                metrics.update(reference=n, hypothesis=m, errors=d + ins + sub)
            continuous = scores["continuous"][k]
            lower = abs(metrics["reference"] - metrics["hypothesis"])
            require(integer(continuous, lower, metrics["errors"]), "impossible continuous error")
            result[name] = dict(metrics, error_percent=100 * metrics["errors"] / metrics["reference"],
                                continuous_errors=continuous,
                                continuous_error_percent=100 * continuous / metrics["reference"],
                                boundary_excess_errors=metrics["errors"] - continuous)
        require(scores["continuous"][0] or not scores["continuous"][1], "incompatible character error")
        return result

    def finish_stats(self):
        stats, stable = {}, {}
        for name in UNITS:
            changes = Revisions()
            for state in self.prefix[name]:
                changes.finish(state)
            # The standard display summary conditions on an initial preview.
            # A long clip can first show a commit and later revise a suffix.
            # Exclude irrevocable prefixes from the all-display denominator.
            stats[name] = changes.summary()
            shown = self.replaceable[name]
            erased = sum(x.removed for x in self.prefix[name])
            require(0 <= erased <= shown, "impossible replaceable suffix lengths")
            stats[name]["all_displays"] = dict(
                preview_turns=len(self.previewed),
                any_revision_turns=sum(x.removed > 0 for x in self.prefix[name]),
                replaceable_units=shown, erased_units=erased,
                erased_percent=percent(erased, shown))
            stable[name] = [x.stable_ms for x in self.prefix[name]]
        first = [(self.first[i] - a * NS) / MS if i in self.first else None for i, a in enumerate(self.starts)]
        last = [(self.last[i] - b * NS) / MS if i in self.last else None for i, b in enumerate(self.ends)]
        visible = [self.visible.get(i) for i in range(len(first))]
        arrivals = dict(first_visible=visible, stable_word=stable["words"], stable_char=stable["chars"],
                        first_commit=first, last_commit_from_end=last)
        gaps = [(self.left[i] - self.starts[i]) / 16 for i in self.first]
        tails = [(self.right[i] - self.ends[i]) / 16 for i in self.first]
        boundaries = dict(start_offset_ms=distribution(gaps), end_offset_ms=distribution(tails),
                          early_last_commits=sum(t is not None and t < 0 for t in last),
                          clips_across_segments=sum(n > 1 for n in self.segment_counts.values()),
                          merged_segments=self.merged, empty_segments=self.empty, words_in_gaps=self.gap,
                          repeat_candidates={name: dict(boundaries=self.repeat_edges[k], units=self.repeats[k])
                                             for k, name in enumerate(UNITS)})
        return dict(per_clip_ms=arrivals, latency_ms={k: distribution(v) for k, v in arrivals.items()},
                    revisions=stats, boundaries=boundaries)


def legacy_totals(events):
    """The two historical CPython sums of nonnegative float milliseconds."""
    total = correction = 0.
    for event in events:
        if event["error"] == "queue_limit":
            continue
        x = event["service_ns"] / MS
        y = total + x
        correction += ((total - y) + x) if total >= x else ((x - y) + total)
        total = y
    return total, total + correction


def review(plan, events, scores):
    run = Review(plan)
    cfg = run.cfg
    fields = {"samples", "flush", "start_ns", "service_ns", "commits", "views",
              "pending", "fresh", "exhausted", "error"}
    endpoints = EndpointReview(cfg) if cfg.endpoint_preview_ms else None
    if endpoints:
        fields.update(("endpoint", "reused"))
    tails = TailReview(cfg) if cfg.retry_tail_ms else None
    if tails:
        fields.add("tail_retries")
        if tails.threshold is not None:
            fields.add("tail_checks")
    total = run.ends[-1]
    packets = (total + cfg.packet - 1) // cfg.packet
    cap = cfg.window_ms * 16
    pending_limit = cap
    if cfg.vad == "silero":
        pending_limit = 2 * cap + min(4, cap // 512) * 512
    elif cfg.vad == "acoustic":
        pending_limit += min(cfg.speech_pad_ms * 16, cap // 4, RATE // 2)
    service, queue, pending, lag, queued = [], [], [], [], []
    groups = defaultdict(list)
    total_service_ns = finish = accepted = deferred = fresh = exhausted = 0
    problem = None
    require(type(events) is list and 0 < len(events) <= packets + 1, "unplanned count of API calls")
    for j, event in enumerate(events):
        expected = min((j+1) * cfg.packet, total)
        due = NS * expected
        start, cost, problem = (event[k] for k in ("start_ns", "service_ns", "error"))
        require(event.keys() == fields and event["flush"] is (j == packets)
                and integer(event["samples"]) and event["samples"] == expected
                and integer(start, max(finish, due)) and integer(cost)
                and (cfg.clock == "realtime" or start == max(finish, due)), "impossible packet clock")
        require((start - due > cfg.queue_limit_ms * MS) == (problem == "queue_limit"),
                "wrong queue cutoff")
        skip = cfg.preview_queue_ms is not None and start - due > cfg.preview_queue_ms * MS
        require(type(event["fresh"]) is bool and (not event["fresh"] or
                cfg.preview_ms and not skip and j < packets and problem is None), "impossible preview")
        require(type(event["exhausted"]) is bool and (not event["exhausted"] or
                event["fresh"] and (cfg.max_preview_tokens is not None or cfg.first_preview_ms
                                    or cfg.endpoint_preview_ms)), "impossible preview exhaustion")
        if endpoints:
            require(type(event["reused"]) is bool
                    and (problem is None or event["endpoint"] is None and not event["reused"]),
                    "invalid endpoint evidence")
        queue.append((start - due) / MS)
        ready = packets if start >= total * NS else start // (cfg.packet * NS)
        queued.append(max(0, ready - j - 1))
        finish = start + cost
        if problem != "queue_limit":
            total_service_ns += cost
            service.append(cost / MS)
        if problem is not None:
            require(problem in ("queue_limit", "inference", "token_limit", "invalid_update") and j == len(events)-1
                    and event["commits"] == event["views"] == [] and event["pending"] is None
                    and (not tails or event["tail_retries"] == [])
                    and event.get("tail_checks", []) == []
                    and (problem != "queue_limit" or not cost), "invalid failed packet")
            break
        require(integer(event["pending"], 0, min(expected, pending_limit))
                and (not event["flush"] or event["pending"] == 0), "invalid pending samples")
        if cfg.vad == "off" and not event["flush"]:
            if cfg.pause_lookback_ms:
                available = expected - accepted + (events[j-1]["pending"] if j else 0)
                consumed = available - event["pending"]
                # A cut preserves at least half the window and can only
                # retreat into the planned search range. A single packet
                # may trigger multiple cuts when it exceeds a short window.
                low = max((cap+1)//2, cap - cfg.pause_lookback_ms * 16)
                high = cap - RATE//4
                multiple = available > (2*low + RATE//4 if cfg.early_pause else cap+low)
                possible = consumed % cap == 0 or (low < high and (
                    low <= consumed <= high or multiple and consumed >= 2*low))
                if available <= cap:
                    require(not consumed or cfg.early_pause and low < high and low <= consumed <= high
                            and event["pending"] >= RATE//4 and available > low+RATE//4,
                            "invalid early pause boundary")
                else:
                    require(event["pending"] > 0 and possible, "invalid pause boundary")
            else:
                require(event["pending"] == expected % cap, "invalid pending samples")
        kind = ("flush" if event["flush"] else "both" if event["fresh"] and event["commits"]
                else "preview" if event["fresh"] else "commit" if event["commits"] else "packet")
        groups[kind].append(cost / MS)
        deferred += skip and j < packets
        fresh += event["fresh"]
        exhausted += event["exhausted"]
        lag.append((finish - due) / MS)
        pending.append(event["pending"] / 16)
        accepted = expected
        run.observe(event, finish)
        if tails:
            tails.observe(event)
        if endpoints:
            endpoints.observe(event)
        require(run.edge <= accepted - event["pending"], "retained audio includes committed segment")
    result = dict(clock=cfg.clock, input_samples=total, planned_calls=packets+1, accepted_samples=accepted,
                  source_samples=sum(n for n, _, _ in run.clips),
                  successful_calls=len(lag), error=problem, segments=run.count,
                  service_by_call_ms={k:distribution(v) for k, v in groups.items()},
                  preview_rounds=fresh, preview_exhaustions=exhausted, packets_with_previews_disabled=deferred,
                  clips=len(run.clips), clips_with_commits=len(run.first),
                  queue_ms=distribution(queue), service_ms=distribution(service), pending_ms=distribution(pending),
                  reply_lag_ms=distribution(lag), max_waiting_packets=max(queued),
                  cumulative_service_ms=total_service_ns / MS, terminal_ms=finish / MS, quality=None,
                  within_requested_limits=False)
    if endpoints:
        result.update(endpoint_previews=endpoints.created, endpoint_reuses=endpoints.reused)
    if tails:
        result.update(tail_retries=tails.attempts, tail_additions=tails.additions,
                      retried_samples=tails.samples)
        if tails.threshold is not None:
            result.update(tail_checked=tails.checked, tail_filtered=tails.filtered)
    if problem:
        require(scores is None, "partial stream cannot receive quality credit")
        return result
    require(len(events) == packets+1, "missing flush")
    result.update(run.finish_stats(), drain_ms=(finish-total*NS)/MS)
    if _too_large([r[2] for r in run.clips], [r[1] for r in run.fixed]):
        require(scores == {"error": "alignment_limit"}, "unbounded lexical accounting")
        result["error"] = "alignment_limit"
        return result
    result["quality"] = run.quality(scores)
    unit, stable = ("words", "stable_word") if cfg.metric == "wer" else ("chars", "stable_char")
    checks = ((cfg.max_first_ms, "first_visible"), (cfg.max_stable_ms, stable),
              (cfg.max_final_ms, "last_commit_from_end"))
    result["within_requested_limits"] = (
        len(run.first) == len(run.clips)
        and all(limit is None or result["latency_ms"][name]["p95"] <= limit for limit, name in checks)
        and (cfg.max_error_percent is None or result["quality"][unit]["error_percent"] <= cfg.max_error_percent))
    return result
