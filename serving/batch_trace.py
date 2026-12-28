"""Opt-in, bounded physical batch accounting for an exclusive loopback replay."""
from __future__ import annotations

from collections import Counter
import hashlib
import os
import re
import struct

from models.whisper.shape import canonical, identity, require
from .eager import Owner

VERSION = "replay_batches_v1"
MAX_ROWS = 131072
NAME = "batches.jsonl"
STAGES = ("features_ms", "transfer_ms", "encoder_ms", "decoder_ms", "output_ms", "batch_ms")
_REQUEST = re.compile(r"replay-([0-9a-f]{16})-(0|[1-9][0-9]{0,5})")
_HEADER = struct.Struct("<IQQ6d")
_ROW = struct.Struct("<IQHH")


def bind(plan):
    require(plan["engine"] == "eager", "batch diagnosis requires a dedicated eager owner")
    plan["batch_trace"] = VERSION
    plan["graph_key"] = identity({k: v for k, v in plan.items() if k != "graph_key"})


class _Stages(Counter):
    """The model already submits one numeric stage dictionary per successful batch."""

    def update(self, items=None, **kw):
        super().update(items, **kw)
        self.last = items


class TracedOwner(Owner):
    """Observe the existing dispatcher. Collection failure never cancels a job or prevents shutdown."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self._records = bytearray(MAX_ROWS * (_HEADER.size + _ROW.size))
        self._offset = self._rows = self._batches = 0
        self._session = self._invalid = None

    def work(self, backend):
        if not isinstance(getattr(backend, "stage_ms", None), Counter) or backend.stage_ms:
            self._invalid = "missing_stage_counter"
        else:
            self._stages = backend.stage_ms = _Stages()
        super().work(backend)

    def _prepare_trace(self, jobs):
        self._pending = []
        self._position = 0
        self._stages.last = None
        for job in jobs:
            match = _REQUEST.fullmatch(job.id)
            require(match is not None, "not a replay request")
            session, slot = match.groups()
            if self._session is None:
                self._session = session
            require(session == self._session and int(slot) < MAX_ROWS, "unexpected replay slot")
            self._pending.append((int(slot), job.start))

    def _finish(self, job, assigned, ended, code, reason, value=None):
        # Only the device thread finishes a model row. Expirations can race
        # from HTTP threads but never get a physical position.
        if code in (200, 422) and not self._invalid:
            try:
                if not self._position:
                    times = tuple(float(self._stages.last[k]) for k in STAGES)
                    self._proof = identity([self._batches, assigned, ended, times, self._pending])
                    _HEADER.pack_into(self._records, self._offset, len(self._pending), assigned, ended, *times)
                    self._offset += _HEADER.size
                slot, stamp = self._pending[self._position]
                require(stamp == job.start, "unexpected job order")
                _ROW.pack_into(self._records, self._offset, slot, stamp, code, len(value["tokens"]))
                self._offset += _ROW.size
                value["batch_position"] = [self._batches, self._position, len(self._pending), self._proof]
                self._position += 1
            except Exception:
                self._invalid = "invalid_measurement"
        super()._finish(job, assigned, ended, code, reason, value)

    def _run_batch(self, backend, jobs, assigned, ticket=None):
        if self._rows + len(jobs) > MAX_ROWS:
            self._invalid = "row_limit"
        if not self._invalid:
            try:
                self._prepare_trace(jobs)
            except Exception:
                self._invalid = "unexpected_traffic"
        super()._run_batch(backend, jobs, assigned, ticket)
        if not self._invalid and self._position != len(jobs):
            self._invalid = "incomplete_batch"
        self._rows += len(jobs)
        self._batches += 1

    def _lines(self):
        offset = 0
        for number in range(self._batches):
            width, assigned, ended, *times = _HEADER.unpack_from(self._records, offset)
            offset += _HEADER.size
            rows = []
            for _ in range(width):
                rows.append(_ROW.unpack_from(self._records, offset))
                offset += _ROW.size
            yield canonical(dict(number=number, assigned_ns=assigned, ended_ns=ended,
                                 stage_ms=dict(zip(STAGES, times, strict=True)), rows=rows)) + b"\n"
        require(offset == self._offset, "unconsumed batch measurements")

    def receipt(self, directory):
        """Write once, after the listeners drain. Never retain request IDs, audio, text or token values."""
        if self._invalid or not self._rows:
            return dict(version=VERSION, state=self._invalid or "empty")
        try:
            digest = hashlib.sha256()
            with os.fdopen(os.open(directory / NAME, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as out:
                for line in self._lines():
                    out.write(line)
                    digest.update(line)
            return dict(version=VERSION, state="complete", sha256=digest.hexdigest(), session_sha256=identity(self._session),
                        batches=self._batches, rows=self._rows, max_rows=MAX_ROWS)
        except Exception:
            return dict(version=VERSION, state="write_failed")
