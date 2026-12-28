"""Bounded, single-reader HTTP text sessions for streaming synthesis."""
from collections import deque
import re
import secrets
from threading import Condition
from time import monotonic

from models.cosyvoice2.requests import decode_request, validate_request

PATH = "/v1/tts/stream"
HEADER = "X-Stream-ID"
MAX_FRAGMENTS = 256
MAX_CHARS = 4096


class RequestError(Exception):
    def __init__(self, status, code):
        self.status, self.code = status, code


def _decode(data):
    try:
        return decode_request(data)
    except ValueError:
        raise RequestError(400, "invalid_request") from None


def _fragment(data):
    fields = _decode(data)
    if not isinstance(fields, dict) or set(fields) != {"seq", "text", "final"}:
        raise RequestError(400, "invalid_fragment")
    seq, text, final = fields["seq"], fields["text"], fields["final"]
    if (type(seq) is not int or seq < 1 or type(final) is not bool
            or not isinstance(text, str) or not (text or final) or "\0" in text):
        raise RequestError(400, "invalid_fragment")
    try:
        text.encode("utf-8")
    except UnicodeError:
        raise RequestError(400, "invalid_fragment") from None
    return seq, text, final


class _Input:
    """Only the synth worker iterates. Never wait on the admission condition."""
    def __init__(self, key, args, io_timeout):
        self.key = key
        self.args = args
        self.job = None
        first = args.pop("text")
        self.parts = deque([first])
        self.chars = len(first)
        self.seq = 1
        self.final = self.exhausted = self.aborted = False
        self.gate = Condition()
        self.idle = io_timeout
        self.expires = monotonic() + io_timeout

    def append(self, seq, text, final, limit):
        with self.gate:
            if self.aborted:
                raise RequestError(404, "unknown_stream")
            if self.final or seq != self.seq:
                raise RequestError(409, "stream_sequence")
            if self.chars + len(text) > limit or (text and self.seq >= MAX_FRAGMENTS):
                raise RequestError(413, "text_too_long")
            if text:
                self.parts.append(text)
                self.chars += len(text)
            self.seq += 1
            self.final = final
            self.gate.notify()

    def abort(self):
        with self.gate:
            self.aborted = True
            self.parts.clear()
            self.gate.notify_all()

    def __iter__(self):
        while True:
            with self.gate:
                # Count only time actually waiting for text. A slow model should
                # neither reset its total deadline nor incur an input idle timeout.
                if not self.gate.wait_for(lambda: self.parts or self.final or self.aborted, self.idle):
                    self.aborted = True
                if self.aborted:
                    raise TimeoutError("text stream closed")
                if not self.parts:
                    self.exhausted = True
                    return
                text = self.parts.popleft()
            yield text


class Streams:
    """Registry shares the server's reentrant gate. Never put stream IDs in URLs."""
    def __init__(self, server, concurrency):
        self.server = server
        self.limit = min(server.max_chars, MAX_CHARS)
        self.slots = max(1, concurrency - 1)
        self.entries = {}

    def _ready(self):
        if self.server.draining:
            raise RequestError(503, "not_ready")

    def control_slots(self):
        """Count claimed sessions under the admission lock. Keep the total cap finite."""
        return min(self.slots, sum(entry.job is not None for entry in self.entries.values()))

    def sweep(self):
        """Caller holds the server gate. Appends do not extend a pending claim."""
        now = monotonic()
        for key, entry in list(self.entries.items()):
            if entry.job is None and now >= entry.expires:
                del self.entries[key]

    def _get(self, headers):
        self._ready()
        keys = headers.get_all(HEADER, [])
        if len(keys) != 1 or not re.fullmatch(r"[0-9a-f]{64}", keys[0]):
            raise RequestError(400, "invalid_stream_id")
        self.sweep()
        entry = self.entries.get(keys[0])
        if entry is None:
            raise RequestError(404, "unknown_stream")
        return entry

    def create(self, headers, data):
        row = _decode(data)
        if not isinstance(row, dict) or row.get("stream", True) is not True or HEADER in headers:
            raise RequestError(400, "invalid_request")
        try:
            args = validate_request({**row, "stream": True}, self.server.voices, max_chars=self.limit)
        except ValueError as exc:
            if str(exc) in ("text_too_long", "instruct_too_long"):
                raise RequestError(413, "text_too_long") from None
            raise RequestError(400, "invalid_request") from None
        with self.server.gate:
            self._ready()
            self.sweep()
            if len(self.entries) >= self.server.cfg.queue_size:
                raise RequestError(429, "stream_limit")
            key = secrets.token_hex(32)
            if key in self.entries:
                raise RequestError(503, "not_ready")
            self.entries[key] = _Input(key, args, self.server.io_timeout)
            return key

    def append(self, headers, data):
        fragment = _fragment(data)
        with self.server.gate:
            entry = self._get(headers)
            if entry.job is not None and (entry.job.id not in self.server.active
                                          or monotonic() >= entry.job.deadline):
                raise RequestError(404, "unknown_stream")
            entry.append(*fragment, self.limit)

    def claim(self, headers):
        with self.server.gate:
            entry = self._get(headers)
            if entry.job is not None:
                raise RequestError(409, "stream_claimed")
            # Retain a slot for ordinary synthesis in multi-worker services.
            # Cancelled, non-interruptible calls still consume their slot.
            if sum(isinstance(j.args.get("text"), _Input) for j in self.server.active.values()) >= self.slots:
                raise RequestError(429, "stream_limit")
            entry.job = self.server.submit({**entry.args, "text": entry})
            return entry.job

    def delete(self, headers):
        with self.server.gate:
            entry = self._get(headers)
            if entry.job is None:
                del self.entries[entry.key]
            else:
                self.server.cancel(entry.job)

    def release(self, job):
        """Called under the server gate on reader exit, timeout, or deletion."""
        entry = job.args.get("text")
        if isinstance(entry, _Input):
            if self.entries.get(entry.key) is entry:
                del self.entries[entry.key]
            entry.job = None
            entry.abort()

    @staticmethod
    def incomplete(job):
        entry = job.args.get("text")
        return isinstance(entry, _Input) and not entry.exhausted

    def drain(self):
        """Unsealed sessions cannot finish once the append endpoint shuts down."""
        for entry in list(self.entries.values()):
            if entry.job is None:
                del self.entries[entry.key]
            elif not entry.final:
                self.server.cancel(entry.job)
