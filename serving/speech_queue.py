"""One inference owner with bounded admission for recordings and PCM streams."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from math import isfinite
import secrets
from threading import Condition, Event, Thread
from time import monotonic

from core.scheduler import take_ready
from core.runtime import Unsupported
from serving.admission import admit


class RequestError(Exception):
    def __init__(self, status, reason):
        super().__init__(reason)
        self.status, self.reason = status, reason


@dataclass(frozen=True)
class Limits:
    batch_size: int = 8
    queue_size: int = 64
    wait_ms: float = 3
    timeout: float = 30
    streams: int = 64
    idle: float = 60
    recording_seconds: int = 30
    stream_seconds: int = 3600
    group_shapes: bool = False
    fixed_width: bool = False

    def __post_init__(self):
        if type(self.group_shapes) is not bool:
            raise ValueError("invalid shape grouping mode")
        if type(self.fixed_width) is not bool or (self.fixed_width and not self.group_shapes):
            raise ValueError("fixed width requires shape grouping")
        for value, limit in ((self.batch_size, 512), (self.queue_size, 4096), (self.streams, 4096),
                             (self.recording_seconds, 600), (self.stream_seconds, 86400)):
            if type(value) is not int or not 1 <= value <= limit:
                raise ValueError("invalid service capacity")
        for x in (self.timeout, self.idle, self.wait_ms):
            if type(x) not in (int, float) or not isfinite(x):
                raise ValueError("invalid service delay")
        if not 0 <= self.wait_ms <= 1000 or not 0 < self.timeout <= 3600 or not 0 < self.idle <= 3600:
            raise ValueError("invalid service deadlines")


@dataclass
class Job:
    id: str
    data: object
    options: dict
    start: float
    deadline: float
    stream: object = None
    final: bool = False
    done: Event = field(default_factory=Event)
    result: object = None
    failure: RequestError | None = None
    abandoned: bool = False
    bucket: int | None = None


@dataclass
class Stream:
    key: str
    session: object
    updated: float
    offset: int = 0
    busy: bool = False


class Batcher:
    """The worker alone advances model state. Callers never hold the engine lock."""

    def __init__(self, model, limits=Limits()):
        if model.max_batch < limits.batch_size:
            raise ValueError("service batch exceeds model capacity")
        if limits.group_shapes and (model.ref.family != "parakeet" or model.profile != "graph"):
            raise ValueError("shape grouping requires a Parakeet graph session")
        self.model, self.cfg = model, limits
        self.gate = Condition()
        self.queue, self.active, self.streams = deque(), {}, {}
        self.stop, self.stats = Event(), Counter()
        self.draining, self.status = False, "ready"
        self.worker = Thread(target=self._run, name="speech-inference", daemon=True)
        self.worker.start()

    def metrics(self):
        with self.gate:
            return dict(ready=self.status == "ready", queued=len(self.queue), active=len(self.active),
                        streams=len(self.streams), counts=dict(self.stats))

    def _reap(self):
        now = monotonic()
        stale = [s for s in self.streams.values() if not s.busy and now-s.updated >= self.cfg.idle]
        for s in stale:
            self.streams.pop(s.key)
            self.stats["expired_streams"] += 1
        return stale

    def open_stream(self, language=None):
        if self.model.ref.family != "nemotron":
            raise RequestError(400, "native_streaming_unavailable")
        with self.gate:
            if self.draining:
                raise RequestError(503, "not_ready")
            if len(self.streams) >= self.cfg.streams:
                raise RequestError(429, "stream_capacity")
        try:
            session = self.model.open_stream(language=language)
        except (ValueError, Unsupported) as exc:
            raise RequestError(400, "invalid_stream_options") from exc
        key = secrets.token_urlsafe(24)
        with self.gate:
            if not self.draining and len(self.streams) < self.cfg.streams and key not in self.streams:
                self.streams[key] = Stream(key, session, monotonic())
                self.stats["opened_streams"] += 1
                return key
        session.close()
        raise RequestError(429, "stream_capacity")

    def _get(self, key):
        s = self.streams.get(key)
        if s is None or (not s.busy and monotonic() - s.updated >= self.cfg.idle):
            raise RequestError(404, "unknown_stream")
        if s.busy:
            raise RequestError(409, "in_progress")
        return s

    def cancel(self, key):
        with self.gate:
            s = self._get(key)
            self.streams.pop(key)
            self.stats["cancelled_streams"] += 1
        s.session.close()

    def _wait(self, job):
        if not job.done.wait(max(0., job.deadline-monotonic())):
            with self.gate:
                if not job.done.is_set():
                    job.abandoned = True
                    self.stats["abandoned"] += 1
                    raise RequestError(504, "deadline_exceeded")
        if job.failure is not None:
            raise job.failure
        return job.result

    def transcribe(self, data, **options):
        try:
            self.model.validate_transcription(**options)
            hash(tuple(sorted(options.items())))
        except (TypeError, ValueError, Unsupported) as exc:
            raise RequestError(400, "invalid_transcription_options") from exc
        now = monotonic()
        job = Job(secrets.token_hex(16), data, options, now, now+self.cfg.timeout)
        if self.cfg.group_shapes:
            job.bucket = self.model.recording_extent(len(data))
        with self.gate:
            admit(self, job, RequestError, clock=monotonic)
        return self._wait(job)

    def push(self, key, offset, pcm, *, final):
        rate = self.model.sample_rate
        if (type(offset) is not int or offset < 0 or type(final) is not bool or not isinstance(pcm, bytes)
                or len(pcm) % 2 or not (pcm or final) or len(pcm) > 2*rate*2):
            raise RequestError(400, "invalid_pcm_or_offset")
        now = monotonic()
        with self.gate:
            s = self._get(key)
            if s.offset != offset:
                raise RequestError(409, "unexpected_sample_offset")
            end = offset + len(pcm)//2
            if end > self.cfg.stream_seconds*rate:
                raise RequestError(413, "stream_too_long")
            if final and end < self.model.minimum_samples:
                raise RequestError(400, "audio_too_short")
            job = Job(key, pcm, {}, now, now+self.cfg.timeout, s, final)
            admit(self, job, RequestError, clock=monotonic)
            s.busy = True
        return self._wait(job)

    def _finish(self, job, result=None, error=None):
        with self.gate:
            if job.done.is_set():
                return
            if job.abandoned or monotonic() >= job.deadline:
                error = RequestError(504, "deadline_exceeded")
            if job.stream is not None:
                state = job.stream
                if error is not None or job.final:
                    self.streams.pop(state.key, None)
                    state.session.close()
                else:
                    state.busy = False
                    state.updated = monotonic()
                    state.offset += len(job.data)//2
            self.active.pop(job.id, None)
            job.result, job.failure = result if error is None else None, error
            self.stats["completed" if error is None else "failed"] += 1
            job.done.set()

    def _work(self, jobs):
        try:
            padding = 0
            if jobs[0].stream is not None:
                results = self.model.stream_step((j.stream.session, j.data, j.final) for j in jobs)
                counter = "stream_batches"
            else:
                rows = [j.data for j in jobs]
                if self.cfg.fixed_width and len(rows) < self.cfg.batch_size:
                    import numpy as np
                    padding = self.cfg.batch_size - len(rows)
                    # One hop of synthetic silence cannot enlarge a real row's bucket.
                    rows.extend([np.zeros(self.model.minimum_samples, dtype=np.float32)] * padding)
                results = self.model.transcribe(rows, batch_size=len(rows), return_hypotheses=True,
                                                **jobs[0].options)
                if len(results) != len(rows):
                    raise RuntimeError("invalid recording result count")
                results = results[:len(jobs)]
                counter = "recording_batches"
            if len(results) != len(jobs):
                raise RuntimeError("invalid result count")
            with self.gate:
                self.stats[counter] += 1
                if padding:
                    self.stats["padding_rows"] += padding
                    self.stats["padding_frames"] += padding * jobs[0].bucket
                self.stats["max_width"] = max(self.stats["max_width"], len(jobs))
            for job, result in zip(jobs, results, strict=True):
                self._finish(job, result)
        except Exception:
            for job in jobs:
                self._finish(job, error=RequestError(500, "inference_failed"))

    def _take(self):
        """Always serve the oldest live request. Never wait again for its shape."""
        def expire(job):
            self._finish(job, error=RequestError(504, "deadline_exceeded"))

        with self.gate:
            width = self.cfg.batch_size
            batch = take_ready(self.queue, self.gate, self.stop, width, self.cfg.wait_ms / 1000,
                               monotonic, expire)
            if not self.cfg.group_shapes or not batch:
                return batch
            bucket = batch[0].bucket
            selected = [job for job in batch if job.bucket == bucket]
            if len(selected) == len(batch):
                return batch
            skipped = [job for job in batch if job.bucket != bucket]
            while self.queue and len(selected) < width:
                job = self.queue.popleft()
                if job.abandoned or monotonic() >= job.deadline:
                    expire(job)
                elif job.bucket == bucket:
                    selected.append(job)
                else:
                    skipped.append(job)
            self.queue.extendleft(reversed(skipped))
            return selected

    def _run(self):
        try:
            while not self.stop.is_set():
                with self.gate:
                    stale = self._reap()
                for state in stale:
                    state.session.close()
                jobs = self._take()
                groups = {}
                for job in jobs:
                    key = (job.stream is not None, tuple(sorted(job.options.items())))
                    groups.setdefault(key, []).append(job)
                for group in groups.values():
                    valid = []
                    for job in group:
                        if job.abandoned or monotonic() >= job.deadline:
                            self._finish(job, error=RequestError(504, "deadline_exceeded"))
                        elif self.stop.is_set():
                            self._finish(job, error=RequestError(503, "not_ready"))
                        else:
                            valid.append(job)
                    if valid:
                        self._work(valid)
        finally:
            with self.gate:
                self.status, self.draining = "closed", True
                self.queue.clear()
                for job in tuple(self.active.values()):
                    self._finish(job, error=RequestError(503, "not_ready"))
                pending = tuple(self.streams.values())
                self.streams.clear()
            for state in pending:
                state.session.close()

    def close(self):
        with self.gate:
            self.draining = True
            self.status = "closing" if self.status == "ready" else self.status
            self.stop.set()
            self.gate.notify_all()
        self.worker.join()
