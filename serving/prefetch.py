"""A single speculative CPU batch that never owns a queue row or touches a model."""
from concurrent.futures import Future
from dataclasses import dataclass, field
from itertools import islice
from queue import Full, Queue
import math
import threading
import time


@dataclass(repr=False)
class _Prepared:
    features: object
    duration: int


def _release_stale(ready):
    # May run on the CPU worker. Never acquire the queue lock, keep PCM
    # references or consume an exception the model owner must still report.
    if not ready.cancelled() and ready.exception() is None:
        ready.result().features = None


@dataclass(repr=False)
class _Ticket:
    jobs: tuple
    expires: float
    ready: Future = field(default_factory=Future)
    stale: bool = False

    def discard(self):
        self.stale = True
        self.jobs = ()
        self.ready.add_done_callback(_release_stale)

    def wait(self):
        hit = self.ready.done()
        start = time.monotonic_ns()
        result = self.ready.result(timeout=max(0., self.expires - time.monotonic()))
        return result.features, result.duration, hit, 0 if hit else time.monotonic_ns() - start


def _compute(prepare, mailbox, halt):
    # The worker receives only an independent CPU extractor, PCM bytes and a
    # private future. No HTTP futures, owner, accelerator or model parameters.
    while not halt.is_set():
        item = mailbox.get()
        if item is None or halt.is_set():
            return
        pcm, ready = item
        start = time.monotonic_ns()
        try:
            value = prepare(pcm)
        except BaseException as exc:
            ready.set_exception(exc)
            return
        ready.set_result(_Prepared(value, time.monotonic_ns() - start))
        del value, item, pcm, ready


class Lookahead:
    """Called under the admission lock, except for waiting on an assigned ticket."""

    def __init__(self, prepare, width, counts, *, timeout=30.):
        if (not callable(prepare) or type(width) is not int or width < 1
                or not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("a CPU extractor and finite timeout are required")
        self.width = width
        self.active = False
        self.counts = counts
        self.timeout = timeout
        self.ticket = None
        self.mailbox = Queue(maxsize=1)
        self.halt = threading.Event()
        self.thread = threading.Thread(target=_compute, args=(prepare, self.mailbox, self.halt),
                                       name="whisper-cpu-features", daemon=True)

    def start(self):
        self.thread.start()
        self.counts["prefetch_enabled"] = 1

    def offer(self, queue):
        # Snapshot only an already full FIFO prefix. Leave every deadline,
        # capacity check and admission decision on the original owner.
        if not self.active or self.ticket is not None or self.halt.is_set() or len(queue) < self.width:
            return
        jobs = tuple(islice(queue, self.width))
        self.ticket = _Ticket(jobs, time.monotonic() + self.timeout)
        self.mailbox.put_nowait((tuple(job.pcm for job in jobs), self.ticket.ready))
        self.counts["prefetch_started"] += 1

    def expire(self, job):
        # A submitted prefix can expire while the owner is busy. Never
        # invalidate an already assigned ticket because a later row expired.
        if self.ticket is not None and not self.ticket.stale and self.ticket.jobs[0] is job:
            self.ticket.discard()

    def claim(self, jobs):
        item = self.ticket
        if item is not None and not item.stale:
            if len(jobs) == self.width and all(a is b for a, b in zip(jobs, item.jobs, strict=True)):
                return item
            # One or more rows expired before assignment. Do not wait for
            # obsolete CPU work or apply it to a replacement with the same ID.
            item.discard()
        return None

    def consume(self, item, duration, hit, wait):
        if item is not self.ticket or item.stale:
            raise RuntimeError("CPU feature ticket changed before consumption")
        self.ticket = None
        self.counts["prefetch_used"] += 1
        self.counts["prefetch_ready" if hit else "prefetch_waited"] += 1
        self.counts["prefetch_compute_ns"] += duration
        self.counts["prefetch_wait_ns"] += wait

    def reap(self):
        item = self.ticket
        if item is None or not item.stale:
            return
        if item.ready.done():
            self.ticket = None
            self.counts["prefetch_discarded"] += 1
            duration = item.ready.result().duration
            self.counts["prefetch_discard_ns"] += duration
        elif time.monotonic() >= item.expires:
            raise TimeoutError("stale CPU feature computation did not finish")

    def close(self):
        self.halt.set()
        try:
            self.mailbox.put_nowait(None)
        except Full:
            pass  # A late-starting worker will observe halt before taking work.
        if self.thread.ident is None:
            return
        item = self.ticket
        timeout = self.timeout
        if item is not None and not item.ready.done():
            timeout = max(0., item.expires - time.monotonic())
        self.thread.join(timeout)
        if self.thread.is_alive():
            self.counts["prefetch_close_timeout"] += 1
            raise TimeoutError("CPU feature worker did not stop")
        self.counts["prefetch_joined"] = 1
        if item is not None:
            self.ticket = None
            self.counts["prefetch_discarded"] += 1
            if item.ready.done():
                duration = item.ready.result().duration
                self.counts["prefetch_discard_ns"] += duration
            else:
                item.ready.cancel()


def check_counts(counts, enabled, width, prepared):
    """Reconcile physical model use separately from speculative CPU work."""
    metrics = {k[9:]: v for k, v in counts.items() if k.startswith("prefetch_")}
    allowed = {"enabled", "joined", "started", "used", "ready", "waited", "discarded",
               "compute_ns", "wait_ns", "discard_ns"}
    if (type(width) is not int or width < 1 or type(prepared) is not int or prepared < 0
            or set(metrics) - allowed or any(type(v) is not int or v < 0 for v in metrics.values())):
        raise ValueError("invalid CPU prefetch counters")
    if not enabled:
        if metrics or prepared:
            raise ValueError("unexpected CPU prefetch")
        return
    started, used = metrics.get("started", 0), metrics.get("used", 0)
    if (metrics.get("enabled") != 1 or metrics.get("joined") != 1
            or started != used + metrics.get("discarded", 0) or started > counts.get("batches", 0)
            or used != metrics.get("ready", 0) + metrics.get("waited", 0)
            or used > counts.get("batch_" + str(width), 0) or prepared != used * width
            or (used and not {"compute_ns", "wait_ns"} <= metrics.keys())
            or (not used and metrics.get("compute_ns", 0))
            or (not metrics.get("waited", 0) and metrics.get("wait_ns", 0))
            or (not metrics.get("discarded", 0) and metrics.get("discard_ns", 0))):
        raise ValueError("inconsistent CPU prefetch accounting")
