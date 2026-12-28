"""Bounded admission for applications that keep a single model in memory."""
from contextlib import closing, contextmanager
from math import isfinite
from threading import Condition, TIMEOUT_MAX

from .registry import Unavailable


class Busy(Unavailable):
    """The caller can retry after the current owner releases an admission slot."""


@contextmanager
def outputs(call, owner, inputs, task, options):
    stream = call(owner, inputs, task=task, **options)
    if not callable(getattr(stream, "close", None)):
        raise Unavailable("a streaming endpoint must implement close()")
    with closing(stream):
        yield stream


class Worker:
    """One bound task. Model code retains control of batching and device execution."""

    def __init__(self, owner, endpoint, task, capacity):
        self._owner = owner
        self._endpoint = endpoint
        self._task = task
        self._capacity = capacity
        self._gate = Condition()
        self._accepting = True
        self._active = self._admitted = self._rejected = 0

    def status(self):
        """Return counters only. An admission does not imply a successful response."""
        with self._gate:
            return dict(accepting=self._accepting, capacity=self._capacity, active=self._active,
                        admitted=self._admitted, rejected=self._rejected)

    def drain(self, timeout=0):
        """Permanently stop admission and wait up to timeout seconds for active calls.

        Zero is a nonblocking check. None waits for all consumers. Finish your
        own streams before waiting for them on the same thread.
        """
        if timeout is not None and (type(timeout) not in (int, float)
                                    or not 0 <= timeout <= TIMEOUT_MAX or not isfinite(timeout)):
            raise ValueError("invalid drain timeout")
        with self._gate:
            self._accepting = False
            return self._gate.wait_for(lambda: self._active == 0, timeout)

    @contextmanager
    def _claim(self, options):
        with self._gate:
            if not self._accepting:
                self._rejected += 1
                raise Unavailable("worker is draining")
            if self._active >= self._capacity:
                self._rejected += 1
                raise Busy("worker capacity reached")
            self._active += 1
            self._admitted += 1
        try:
            if self._endpoint.validate:
                self._endpoint.validate(task=self._task, **options)
            yield self._owner
        finally:
            with self._gate:
                self._active -= 1
                if not self._active:
                    self._gate.notify_all()

    def run(self, inputs, **options):
        """Execute a complete single or model-native batch request."""
        if self._endpoint.streaming is not None:
            raise Unavailable("use stream() on a streaming worker")
        with self._claim(options) as owner:
            return self._endpoint.call(owner, inputs, task=self._task, **options)

    @contextmanager
    def stream(self, inputs, **options):
        """Hold the slot until the producer has closed, even after a consumer error."""
        if self._endpoint.streaming is None:
            raise Unavailable("use run() on a non-streaming worker")
        with self._claim(options) as owner:
            with outputs(self._endpoint.call, owner, inputs, self._task, options) as stream:
                yield stream

    def _finish(self):
        self.drain(None)
        self._owner = None
