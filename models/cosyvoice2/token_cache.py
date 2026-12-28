"""Coalesce repeated, speaker-independent speech-token decoding within one offline job."""
from collections import OrderedDict
from concurrent.futures import Future
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock

_ACTIVE = ContextVar("cv2_offline_tokens", default=None)


class OfflineTokens:
    """Keep completed token IDs and outstanding decodes private to this job."""

    def __init__(self, capacity=128):
        self.capacity = capacity
        self._rows = OrderedDict()
        self._lock = Lock()
        self.decodes = self.hits = self.saved = 0

    @contextmanager
    def activate(self):
        token = _ACTIVE.set(self)
        try:
            yield
        finally:
            _ACTIVE.reset(token)

    def collect(self, key, source):
        with self._lock:
            future = self._rows.get(key)
            leader = future is None
            if leader:
                future = self._rows[key] = Future()
                if len(self._rows) > self.capacity:
                    self._rows.popitem(last=False)
                self.decodes += 1
            else:
                self._rows.move_to_end(key)
        if leader:
            try:
                result = tuple(source)
                if not result:
                    raise RuntimeError("decoder produced no final speech")
            except BaseException:
                # Never turn a failed or cancelled computation into a cached
                # answer. A waiter can still try its own untouched decoder.
                with self._lock:
                    if self._rows.get(key) is future:
                        del self._rows[key]
                future.set_result(None)
                raise
            future.set_result(result)
        else:
            result = future.result()
            with self._lock:
                if result is None:
                    self.decodes += 1
                    return source
                self.hits += 1
                self.saved += len(result)
        return iter(result)

    def stats(self):
        return dict(decodes=self.decodes, reused=self.hits, reused_tokens=self.saved)


def offline_ids(owner, row, text, source):
    """No recordings, speaker features or prompts enter the token pool."""
    pool = _ACTIVE.get()
    if (pool is None or not isinstance(text, list) or row.source
            or row.mode not in ("cross_lingual", "sft", "instruct2")):
        return source
    return pool.collect((owner, row.mode, row.seed, row.instruction, tuple(text)), source)
