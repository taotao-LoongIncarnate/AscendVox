"""Shared JSONL order reading, worker dispatch and receipts for local and HTTP synthesis."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import sys
from threading import Lock

MAX_ROW_BYTES = 65536


def _lines(source):
    """Read at most one request plus CRLF. Discard any excess without losing row numbers."""
    while data := source.readline(MAX_ROW_BYTES + 2):
        end = data.endswith(b"\n")
        payload = data[:-1].removesuffix(b"\r") if end else data
        if len(payload) <= MAX_ROW_BYTES:
            yield payload
            continue
        while data and not data.endswith(b"\n"):
            data = source.readline(MAX_ROW_BYTES)
        yield None


def read_order(path, parse, first=0):
    rows, tasks = [], []
    if not Path(path).is_file():
        raise ValueError("expected_regular_order_file")
    with Path(path).open("rb") as source:
        for i, line in enumerate(_lines(source)):
            row = dict(index=first+i, file=None, frames=0, ok=False, error="not_submitted",
                       attempts=0, eos_failures=0)
            rows.append(row)
            if line is None:
                row["error"] = "body_too_large"
                continue
            try:
                args = parse(line)
                if args["stream"]:
                    raise ValueError("offline_requires_nonstreaming")
            except ValueError as exc:
                row["error"] = str(exc)  # The caller's parser only raises fixed error codes.
            else:
                tasks.append((row, args))
    if not rows:
        raise ValueError("empty_order")
    return rows, tasks


def dispatch(tasks, workers, submit):
    jobs = iter(tasks)
    lock = Lock()

    def worker():
        while True:
            with lock:
                job = next(jobs, None)
            if job is None:
                return
            row, args = job
            submit(row, args)

    count = min(workers, len(tasks))
    if count <= 1:
        worker()
    else:
        with ThreadPoolExecutor(max_workers=count, thread_name_prefix="tts") as pool:
            futures = [pool.submit(worker) for _ in range(count)]
            for future in futures:
                future.result()


def receipt(rows, workers, rate, preflight, wall, price_per_hour, *, schema, eos_retries=0, **extra):
    audio = sum(r["frames"] for r in rows) / rate
    completed = sum(r["ok"] for r in rows)
    speed = audio / wall if wall else None
    cost = price_per_hour / speed if speed and price_per_hour is not None else None
    return dict(schema=schema, rows=rows, scheduled=len(rows), completed=completed,
                failed=len(rows)-completed, errors=dict(Counter(r["error"] for r in rows if not r["ok"])),
                eos_retries=eos_retries, attempts=sum(r["attempts"] for r in rows),
                eos_failures=sum(r["eos_failures"] for r in rows),
                recovered=sum(r["ok"] and r["eos_failures"] > 0 for r in rows),
                workers=workers, sample_rate=rate, preflight_s=preflight,
                wall_s=wall, audio_s=audio, audio_s_per_s=speed,
                requests_per_s=completed/wall if wall else None, price_per_hour=price_per_hour,
                cost_per_audio_hour=cost if cost is not None and math.isfinite(cost) else None,
                quality_approved=False, **extra)


def batch_summary(out, report, elapsed, ranges=(), *, template=None, client=False):
    # Preserve the SDK schema for the benchmark tools. Account separately for
    # setup, optimization and teardown that a one-shot caller also pays for.
    audio, price = report["audio_s"], report.get("price_per_hour")
    rate = audio / elapsed if elapsed > 0 else 0
    cost = price / rate if rate and price is not None else None
    summary = dict(schema="cv2-batch-client-v1" if client else "cv2-batch-launch-v1",
                   elapsed_s=elapsed, order_s=report["wall_s"],
                   audio_s=audio, price_per_hour=price, audio_s_per_s=rate,
                   cost_per_audio_hour=cost if cost is not None and cost <= sys.float_info.max else None)
    if ranges:
        if sum(b["rows"] for b in ranges) != report["scheduled"]:
            raise ValueError("Batch row count changed.")
        summary["batches"] = []
        for batch in ranges:
            start = batch["first_index"]
            rows = report["rows"][start:start + batch["rows"]]
            completed = sum(r["ok"] for r in rows)
            summary["batches"].append(dict(batch, completed=completed, failed=len(rows)-completed,
                                           audio_s=sum(r["frames"] for r in rows) / report["sample_rate"]))
    with (out / "summary.json").open("x", encoding="utf-8") as f:
        print(json.dumps(summary, allow_nan=False), file=f)
    if template:
        render_html(out, report, summary, template)


def render_html(out, report, summary, template):
    template = Path(template).read_text("utf-8")
    data = json.dumps(dict(summary=summary, order=report), allow_nan=False).replace("<", "\\u003c")
    with (out / "index.html").open("x", encoding="utf-8") as f:
        f.write(template.replace("/*__ORDER__*/null", data))
