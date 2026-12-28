"""Merge individual requests for one local AscendVox Resident process.

    with OrderPool("/data/tuned", max_batch=64, wait_ms=20) as pool:
        jobs = [pool.submit(file, "en") for file in recordings]
        for job in jobs:
            print(job.result()["text"])

CLI input is one JSON object per line. For example,
{"path":"call.raw","codec":"pcma","language":"en","request_id":"a"}
Each result includes its input line. EOF drains the session.
Use --warmup for a separately accounted first order before accepting traffic.
"""
import argparse
from collections import deque
from concurrent.futures import Future
import csv
import json
import math
from pathlib import Path
from queue import Full
import re
import runpy
import sys
from tempfile import TemporaryDirectory
import threading
import time
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
Resident = runpy.run_path(str(HERE / "resident_client.py"))["Resident"]
selection = runpy.run_path(str(HERE / "resident_batch.py"))["selection"]


class _Request(NamedTuple):
    start: float
    future: Future
    key: str
    row: dict
    group: object = None


def _results(receipt, batch, route):
    """Reconcile the whole verified order before releasing any row."""
    expected = {job.row["request_id"]: (i, job.row) for i, job in enumerate(batch)}
    partial = receipt["state"] == "incomplete"
    pinned_order = partial or batch[0].group is not None
    failed = empty = 0
    rows = {}
    with Path(receipt["output"]).open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["request_id"]
            index, source = expected.pop(key, (None, None))
            if (source is None or row["language"] != source["language"]
                    or (source["pcm_sha256"] and row["pcm_sha256"] != source["pcm_sha256"])
                    or (pinned_order and (not source["pcm_sha256"] or row["index"] != index))):
                raise RuntimeError("unexpected resident output identity")
            if row["ok"] is row["eos"] is True and row["error"] is None:
                if not row["text"].strip():
                    empty += 1
                    row["transcription_error"] = "empty_transcript"
            elif row["ok"] is row["eos"] is False and row["error"] == "no_eos":
                failed += 1
                row["transcription_error"] = "no_eos"
            else:
                raise RuntimeError("unexpected or incomplete resident output row")
            if "transcription_error" in row:
                row.update(text="", tokens=[])  # Retain the raw decode only in the original output.
            rows[key] = row
    if expected or receipt["count"] != len(batch):
        raise RuntimeError("incomplete resident order")
    # Eager counts failed no-EOS rows separately from blank successful decodes.
    # DHI reports projection calls instead, except for its verified B1 tail.
    if partial:
        if route == "dhi":
            measured = (receipt.get("fc1_calls",0) > 0 if len(batch) >= 10
                        else receipt.get("tail") == "b1" and receipt.get("fc1_calls") == 0)
        else:
            measured = receipt.get("no_eos") == failed
        if (not (failed or empty) or not measured
                or receipt.get("failed") != failed or receipt.get("empty") != empty):
            raise RuntimeError("inconsistent incomplete order")
    elif failed or empty or receipt.get("failed") or receipt.get("empty") or receipt.get("no_eos"):
        raise RuntimeError("incomplete resident order")
    return rows


class OrderPool:
    """One owner thread and a bounded queue shared by local callers.

    submit() returns a concurrent.futures.Future. For asyncio, wrap that future
    with asyncio.wrap_future(). A slow done callback delays the next order.
    Use the context manager or call close() to drain all accepted requests.
    The local API pins each input and uses isolate_failures to report individual
    transcription_error values. Other callers default to strict whole orders.
    """
    def __init__(self, tuning_dir, *, max_batch=None, wait_ms=20, capacity=1024, warmup=None,
                 language=None, idle_seconds=300, out=None, max_wer_rise_pp=None,
                 tail="auto", dhi_teacher=None, launcher=None, isolate_failures=False):
        source = Path(tuning_dir).expanduser().resolve(strict=True)
        plan = selection(source, max_wer_rise_pp)
        self.route = plan.winner["route"]
        self.prompts = tuple(plan.prompts)
        self.language = language or (self.prompts[0] if len(self.prompts) == 1 else None)
        if self.language and self.language not in self.prompts:
            raise ValueError("use a registered language")
        if max_batch is None:
            max_batch = 200 if self.route == "dhi" else plan.winner["batch_size"]
        if (type(max_batch) is not int or type(capacity) is not int or not 1 <= max_batch <= capacity
                or not math.isfinite(wait_ms) or wait_ms < 0 or type(idle_seconds) is not int or idle_seconds <= 0):
            raise ValueError("expected 1 <= max_batch <= capacity, nonnegative wait_ms and positive idle_seconds")
        options = ["--idle-seconds", str(idle_seconds), "--tail", tail]
        if dhi_teacher is not None:
            options += ["--dhi-teacher", str(dhi_teacher)]
        if language:
            options += ["--language", language]
        if out:
            options += ["--out", str(Path(out).expanduser().absolute())]
        if max_wer_rise_pp is not None:
            options += ["--max-wer-rise-pp", str(max_wer_rise_pp)]
        self.client = Resident(source, options=options, launcher=launcher)
        self.max_batch, self.wait, self.capacity = max_batch, wait_ms / 1000, capacity
        self._cv = threading.Condition()
        self.batch_stats = dict(orders=0, rows=0, failed_rows=0, largest=0, last=0, b1_only_orders=0, fc1_calls=0,
                                padding_rows=0, probe_rows=0, completed_audio_s=0, active_s=0, active_x=None,
                                last_audio_s=0, last_active_s=0, last_active_x=None, last_wait_s=None)
        self._queue = deque()
        self._ticket = 0
        self._closing = False
        self._error = None
        self._started = Future()
        self._worker = threading.Thread(target=self._run, args=(warmup, isolate_failures),
                                        name="AscendVox-order-pool", daemon=True)
        self._worker.start()
        self.warmup = self._started.result()

    def submit(self, path, language=None, *, request_id=None, codec="wav", pcm_sha256=None, block=False):
        """Submit one file. Repeated files and repeated caller IDs are distinct.

        Full queues raise queue.Full unless block=True. Keep the file unchanged
        until the Future completes. pcm_sha256 pins decoded 16 kHz mono PCM16.
        """
        row = self._prepare(path, language, request_id, codec, pcm_sha256)
        return self._enqueue([row], block)[0]

    def submit_order(self, rows, *, block=False, merge=False):
        """Admit all pinned rows together. By default, keep one indivisible batch.

        File tails can opt into ordinary FIFO batching and cancellation with merge=True.
        """
        if (not 1 <= len(rows) <= self.max_batch or any(r["language"] not in self.prompts for r in rows)
                or len({r["request_id"] for r in rows}) != len(rows)
                or not all(r["request_id"] and r["pcm_sha256"] for r in rows)):
            raise ValueError("expected registered languages, distinct IDs and PCM digests")
        jobs = [self._prepare(r["path"], r["language"], r["request_id"], "wav", r["pcm_sha256"])
                for r in rows]
        return self._enqueue(jobs, block, None if merge else object())

    def _prepare(self, path, language, request_id, codec, pcm_sha256):
        source = Path(path).expanduser().resolve(strict=True)
        lang = self.language if language is None else language
        if not source.is_file() or codec not in ("wav", "pcma", "pcmu", "s16le", "pcm16k"):
            raise ValueError("expected a local WAV or supported raw audio file")
        if codec == "wav" and source.suffix.lower() != ".wav":
            raise ValueError("specify the codec for raw audio")
        if lang not in self.prompts:
            raise ValueError("use a registered language")
        if request_id is not None and (not isinstance(request_id, str) or not request_id):
            raise ValueError("request_id must be a nonempty string")
        if pcm_sha256 is not None and not re.fullmatch("[a-fA-F0-9]{64}", pcm_sha256):
            raise ValueError("invalid PCM digest")
        return dict(request_id=request_id, path=str(source), language=lang, codec=codec,
                    pcm_sha256=(pcm_sha256 or "").lower())

    def _enqueue(self, rows, block, group=None):
        with self._cv:
            while len(self._queue) + len(rows) > self.capacity and not self._closing:
                if not block:
                    raise Full("order pool queue is full")
                self._cv.wait()
            if self._error:
                raise RuntimeError("resident session failed") from self._error
            if self._closing:
                raise RuntimeError("order pool is closed")
            futures = []
            start = time.monotonic()
            for row in rows:
                self._ticket += 1
                request_id = row["request_id"]
                key = row["request_id"] = f"pool-{self._ticket}"
                job = _Request(start, Future(), request_id or key, row, group)
                if group:
                    job.future.set_running_or_notify_cancel()
                self._queue.append(job)
                futures.append(job.future)
            size = len(self._queue)
            if group or size == len(rows) or size - len(rows) < self.max_batch <= size:
                self._cv.notify_all()
            return futures

    def _take(self):
        with self._cv:
            while True:
                while not self._queue and not self._closing:
                    self._cv.wait()
                if not self._queue:
                    return []
                deadline = self._queue[0].start + self.wait
                # A complete order seals the preceding ordinary batch. Serve both FIFO.
                while (not self._closing and len(self._queue) < self.max_batch
                       and not any(job.group for job in self._queue)):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._cv.wait(remaining)
                batch, group = [], self._queue[0].group
                while self._queue and self._queue[0].group is group and len(batch) < self.max_batch:
                    job = self._queue.popleft()
                    if group or job.future.set_running_or_notify_cancel():
                        batch.append(job)
                self._cv.notify_all()
                if batch:
                    return batch

    def _run(self, warmup, isolate_failures):
        batch = []
        try:
            with self.client as client, TemporaryDirectory(prefix="av-orders-") as work:
                self._started.set_result(client.submit(warmup) if warmup is not None else None)
                path = Path(work) / "order.csv"
                completed_samples = 0
                while batch := self._take():
                    started = time.monotonic()
                    if client.proc and client.proc.poll() is not None:
                        raise RuntimeError("resident exited or reached idle timeout. Start a new OrderPool")
                    with path.open("w", encoding="utf-8", newline="") as dest:
                        writer = csv.DictWriter(dest, fieldnames=batch[0].row)
                        writer.writeheader()
                        writer.writerows(job.row for job in batch)
                    receipt = client.submit(path, allow_incomplete=True) if isolate_failures else client.submit(path)
                    rows = _results(receipt, batch, self.route)
                    finished = time.monotonic()
                    # Only the worker updates this snapshot. Warmup is accounted for separately.
                    n = len(batch)
                    prev = self.batch_stats
                    # Charge the full time for a partial order, credit only successful audio.
                    samples = sum(r["samples"] for r in rows.values() if "transcription_error" not in r)
                    completed_samples += samples
                    elapsed = finished - started
                    active = prev["active_s"] + elapsed
                    self.batch_stats = dict(
                        orders=prev["orders"] + 1, rows=prev["rows"] + n, largest=max(prev["largest"],n),
                        completed_audio_s=completed_samples/16000, active_s=active,
                        active_x=completed_samples/16000/active if active else None,
                        last_audio_s=samples/16000, last_active_s=elapsed,
                        last_active_x=samples/16000/elapsed if elapsed else None,
                        last_wait_s=started-batch[0].start,
                        failed_rows=prev["failed_rows"]+sum("transcription_error" in x for x in rows.values()),
                        last=n, b1_only_orders=prev["b1_only_orders"] + (receipt.get("tail") == "b1"),
                        **{k:prev[k] + receipt.get(k,0) for k in ("fc1_calls","padding_rows","probe_rows")})
                    for job in batch:
                        key = job.row["request_id"]
                        job.future.set_result(dict(rows[key], request_id=job.key, resident_request_id=key,
                                                   order_index=receipt["index"], order_count=len(batch),
                                                   submit_to_result_s=finished - job.start))
        except BaseException as exc:
            with self._cv:
                self._closing, self._error = True, exc
                while self._queue:
                    job = self._queue.popleft()
                    if job.group or job.future.set_running_or_notify_cancel():
                        batch.append(job)
                self._cv.notify_all()
            if not self._started.done():
                self._started.set_exception(exc)
            for job in batch:
                if not job.future.done():
                    job.future.set_exception(RuntimeError(str(exc)))

    def close(self):
        """Stop accepting submissions, dispatch the tail and wait for the final receipt."""
        with self._cv:
            self._closing = True
            self._cv.notify_all()
        if threading.current_thread() is not self._worker:
            self._worker.join()
        if self._error:
            raise self._error
        return self.client.exit

    def __enter__(self):
        return self

    def __exit__(self, kind, exc, tb):
        try:
            self.close()
        except Exception:
            if kind is None:
                raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tuning_dir")
    parser.add_argument("--max-batch", type=int, help="order cap, defaults to selected width or 200 for DHI")
    parser.add_argument("--wait-ms", type=float, default=20, help="fill deadline from the oldest queued row (20)")
    parser.add_argument("--capacity", type=int, default=1024, help="pending rows before input blocks (1024)")
    parser.add_argument("--warmup", help="submit a separate real first order and emit its receipt")
    parser.add_argument("--language")
    parser.add_argument("--idle-seconds", type=int, default=300, help="resident child idle timeout (300)")
    parser.add_argument("--out")
    parser.add_argument("--max-wer-rise-pp", type=float)
    parser.add_argument("--tail", choices=("auto", "exact", "reuse"), default="auto")
    parser.add_argument("--dhi-teacher", type=int, choices=(2, 4, 10, 20))
    parser.add_argument("--launcher", type=Path, help="local AscendVox start.sh")
    args = parser.parse_args(argv)
    lock = threading.Lock()
    failed = False

    def emit(event, **data):
        with lock:
            print(json.dumps(dict(event=event, **data), ensure_ascii=False, allow_nan=False), flush=True)

    def error(line, key, exc):
        nonlocal failed
        failed = True
        emit("result", line=line, request_id=key, ok=False, error=str(exc))

    def deliver(future, line, key):
        try:
            result = future.result()
        except Exception as exc:
            error(line, key, exc)
        else:
            emit("result", line=line, **result)

    try:
        with OrderPool(**vars(args)) as pool:
            if pool.warmup is not None:
                emit("warmup", receipt=pool.warmup)
            for number, raw in enumerate(sys.stdin.buffer, 1):
                key = None
                try:
                    row = json.loads(raw)
                    if not isinstance(row, dict):
                        raise ValueError("expected a JSON object")
                    if isinstance(row.get("request_id"), str):
                        key = row["request_id"]
                    future = pool.submit(**row, block=True)
                except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
                    error(number, key, exc)
                    continue
                future.add_done_callback(lambda f, n=number, k=key: deliver(f, n, k))
        emit("exit", receipt=pool.client.exit, exit_code=int(failed), batches=pool.batch_stats)
        return int(failed)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        emit("exit", exit_code=2, error=str(exc))
        return 2


if __name__ == "__main__":
    sys.exit(main())
