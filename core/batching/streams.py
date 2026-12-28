"""Short-lived, single-owner microbatches for bounded incremental outputs."""
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import islice
from queue import Empty, Full, Queue
from threading import Condition, Event, Thread, current_thread
from time import monotonic

from core.scheduler import take_ready

_REQUEST = ContextVar("stream_request", default=(None, float("inf")))


@contextmanager
def cancellation(cancel_event, deadline):
    """Bind a caller's disconnect signal and monotonic deadline to streams it consumes."""
    token = _REQUEST.set((cancel_event, deadline))
    try:
        yield
    finally:
        _REQUEST.reset(token)


def check_cancelled():
    """Check the caller's request between expensive operations on its own thread."""
    cancel, deadline = _REQUEST.get()
    if (cancel is not None and cancel.is_set()) or monotonic() >= deadline:
        raise TimeoutError("stream cancelled or expired")


def _failure(exc, shared=False):
    # Do not re-raise one exception (and its cross-request traceback) in multiple consumers.
    if isinstance(exc, Exception) and not isinstance(exc, (StopIteration, StopAsyncIteration)):
        try:
            return type(exc)("batch producer failed") if shared else type(exc)(*exc.args)
        except Exception:
            pass
    return RuntimeError("stream producer failed")


class _BatchCancellation:
    """The producer may stop only once all of its consumers have detached."""
    def __init__(self, stop, rows):
        self.stop, self.rows = stop, rows

    def is_set(self):
        if self.stop.is_set():
            return True
        now = monotonic()
        return all(row.done.is_set() or row.cancelled() or now >= row.expires for row in self.rows)


class _Row:
    def __init__(self, item, timeout, limit, solo):
        self.item = item
        self.solo = solo
        self.start = monotonic()
        self.cancel, self.expires = _REQUEST.get()
        self.deadline = min(self.start + timeout, self.expires)
        self.output = Queue(maxsize=limit + 1)  # reserve a terminal event
        self.done = Event()
        self.claimed = False

    def cancelled(self):
        return self.cancel is not None and self.cancel.is_set()

    def claim(self):
        self.claimed = True
        if self.cancelled() or monotonic() >= self.expires:
            self.finish(TimeoutError("stream cancelled or expired"))
        return not self.done.is_set()

    def finish(self, error=None):
        if not self.done.is_set():
            self.done.set()
            self.output.put_nowait((None, error))

    def emit(self, token):
        if not self.done.is_set():
            if self.cancelled() or monotonic() >= self.expires:
                self.finish(TimeoutError("stream cancelled or expired"))
            elif self.output.qsize() >= self.output.maxsize - 1:
                self.finish(Full("stream consumer lagging"))
            else:
                self.output.put_nowait((token, None))

    def accept(self, token):
        if token is None:
            self.finish()
        elif isinstance(token, BaseException):
            self.finish(_failure(token))
        else:
            self.emit(token)


class StreamBatcher:
    """Consume aligned steps. None ends a row and an Exception fails only that row.

    Slow clients cannot block their batch mates. A closed consumer detaches,
    and the producer generator is closed when all consumers detach.
    """
    def __init__(self, produce, width, wait=0.002, *, queue_limit=128, output_limit=2048, timeout=120):
        if (not callable(produce) or any(type(n) is not int or n < 1 for n in (width, queue_limit, output_limit))
                or type(wait) not in (int, float) or not 0 <= wait <= 1
                or type(timeout) not in (int, float) or not 0 < timeout <= 3600):
            raise ValueError("invalid batching limits")
        self.produce, self.width, self.wait = produce, width, wait if width > 1 else 0
        self.queue_limit, self.output_limit, self.timeout = queue_limit, output_limit, timeout
        self.pending = deque()
        self.gate = Condition()
        self.stop = Event()
        self.worker = None

    def stream(self, item, *, solo=False):
        """Submit an item. A solo row occupies its own batch in FIFO order."""
        if type(solo) is not bool:
            raise ValueError("expected a boolean solo flag")
        row = _Row(item, self.timeout, self.output_limit, solo)
        with self.gate:
            if self.stop.is_set():
                raise RuntimeError("batcher closed")
            if row.cancelled() or monotonic() >= row.expires:
                raise TimeoutError("stream cancelled or expired")
            if len(self.pending) >= self.queue_limit:
                raise Full("batch queue full")
            self.pending.append(row)
            if self.worker is None:
                self.worker = Thread(target=self._work, name="batch-owner", daemon=True)
                try:
                    self.worker.start()
                except BaseException:
                    self.worker = None
                    self.pending.pop()
                    raise
            self.gate.notify()
        try:
            while True:
                now = monotonic()
                if self.stop.is_set() and not row.done.is_set():
                    raise RuntimeError("batcher closed")
                if row.cancelled() or now >= row.expires:
                    raise TimeoutError("stream cancelled or expired")
                # A busy producer may not call take_ready until well after this row expires.
                deadline = row.expires if row.claimed or row.done.is_set() else row.deadline
                if now >= deadline:
                    with self.gate:
                        if row in self.pending:
                            self.pending.remove(row)
                            raise TimeoutError("batch queue expired")
                    continue
                try:
                    token, error = row.output.get(timeout=min(.05, deadline - now))
                except Empty:
                    continue
                if row.cancelled() or monotonic() >= row.expires:
                    raise TimeoutError("stream cancelled or expired")
                if error is not None:
                    raise error
                if token is None:
                    return
                yield token
        finally:
            row.done.set()
            with self.gate:
                if row in self.pending:
                    self.pending.remove(row)

    def _execute(self, rows):
        try:
            source = self.produce([r.item for r in rows])
            try:
                for step in source:
                    if self.stop.is_set():
                        raise RuntimeError("batcher closed")
                    # Validate an entire step before committing any token or terminal marker.
                    values = tuple(islice(step, len(rows) + 1))
                    if len(values) != len(rows):
                        raise RuntimeError("invalid batch step width")
                    for row, token in zip(rows, values):
                        row.accept(token)
                    if all(r.done.is_set() for r in rows):
                        break
            finally:
                close = getattr(source, "close", None)
                if close is not None:
                    close()
            if self.stop.is_set():
                raise RuntimeError("batcher closed")
        except BaseException as exc:
            for row in rows:
                row.finish(_failure(exc, shared=len(rows) > 1))
        else:
            for row in rows:
                row.finish()

    @staticmethod
    def _finish_wait(queue, cutoff):
        # Waiting for a fuller batch must not by itself consume an entire
        # request deadline. A solo row also closes the preceding FIFO batch.
        return any(r.deadline <= cutoff or r.solo for r in queue)

    def _ready(self, width, busy=False):
        # Called under the same admission lock for both scheduling policies.
        if self.pending[0].solo:
            if busy:
                return []
            width = 1
        rows = take_ready(self.pending, self.gate, self.stop, width, 0 if busy or width == 1 else self.wait,
                          monotonic, lambda r: r.finish(TimeoutError("batch queue expired")),
                          finish_wait=self._finish_wait)
        # The previous head may have expired while waiting. Keep deferred rows
        # in order, with their original deadlines and admission slots.
        if rows and rows[0].solo and not busy:
            count = 1
        else:
            count = next((i for i, r in enumerate(rows) if r.solo), len(rows))
        self.pending.extendleft(reversed(rows[count:]))
        return [r for r in rows[:count] if r.claim()]

    def _work(self):
        while True:
            with self.gate:
                if not self.pending or self.stop.is_set():
                    self.worker = None
                    return
                rows = self._ready(self.width)
            if rows:
                with cancellation(_BatchCancellation(self.stop, rows), float("inf")):
                    self._execute(rows)
                del rows

    def close(self):
        with self.gate:
            self.stop.set()
            while self.pending:
                self.pending.popleft().finish(RuntimeError("batcher closed"))
            self.gate.notify_all()
            worker = self.worker
        if worker is not None and worker is not current_thread():
            worker.join()


class ContinuousBatcher(StreamBatcher):
    """Fill free lanes between steps, without moving a running consumer.

    produce() opens a context manager for one uninterrupted run. Its step
    callable takes the active lane IDs and a mapping of newly admitted items
    by ID. A new item always replaces the old state, even when there is no
    intervening empty step. Each active lane must have exactly one result.
    """
    def _claim(self, live):
        # Hold the admission lock. Only an idle batcher waits to gather work.
        if not self.pending or self.stop.is_set() or len(live) == self.width or any(r.solo for r in live.values()):
            return {}
        ready = self._ready(self.width - len(live), busy=bool(live))
        free = (i for i in range(self.width) if i not in live)
        return {next(free): row for row in ready}

    def _drive(self, live):
        try:
            with cancellation(_BatchCancellation(self.stop, live.values()), float("inf")), self.produce() as step:
                admitted = {i: row.item for i, row in live.items()}
                while live:
                    # Opening the producer may have waited on a device lock.
                    # Do not prefill a row that detached during that wait.
                    for i, row in tuple(live.items()):
                        if row.done.is_set() or row.cancelled() or monotonic() >= row.expires:
                            row.finish(TimeoutError("stream cancelled or expired"))
                            admitted.pop(i, None)
                            del live[i]
                    if not live:
                        break
                    check_cancelled()
                    lanes = tuple(sorted(live))
                    values = step(lanes, admitted)
                    if self.stop.is_set():
                        raise RuntimeError("batcher closed")
                    if (type(values) is not dict or values.keys() != live.keys()
                            or any(type(k) is not int for k in values)):
                        raise RuntimeError("invalid continuous batch step")
                    for i in lanes:
                        live[i].accept(values[i])
                        if live[i].done.is_set():
                            del live[i]
                    del values, admitted
                    if not live:
                        break
                    with self.gate:
                        new = self._claim(live)
                    admitted = {i: row.item for i, row in new.items()}
                    live.update(new)
                    del new
        except BaseException as exc:
            for row in live.values():
                # A previous occupant may still appear in an exception raised
                # by a shared session, even if only one consumer remains.
                row.finish(_failure(exc, shared=True))
        else:
            # Protect the consumer if a producer suppresses a step exception.
            for row in live.values():
                row.finish(RuntimeError("continuous producer stopped"))

    def _work(self):
        while True:
            with self.gate:
                if not self.pending or self.stop.is_set():
                    self.worker = None
                    return
                live = self._claim({})
            if live:
                self._drive(live)
            del live
