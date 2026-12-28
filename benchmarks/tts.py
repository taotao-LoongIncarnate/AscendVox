"""Measure CosyVoice2 HTTP streaming or offline output. Run as python -m benchmarks.tts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
import hashlib
import http.client as http
import ipaddress
import json
import math
from pathlib import Path
import threading
from time import perf_counter_ns, sleep
from urllib.parse import urlsplit

from evaluation.tts import DEFAULT_SIGNAL_DBFS, SECOND, WINDOW_MS, PCMPlayback, Trial, summary
from models.cosyvoice2.requests import decode_request
from offline.tts import output_directory, staged_wav

RATE = 24000
SCHEMA = "tts-http-v2"


def endpoint(url):
    p = urlsplit(url)
    if not p.hostname or p.username is not None or p.query or p.fragment or p.scheme not in ("http", "https"):
        raise ValueError("provide an HTTP(S) endpoint without credentials, query or fragment")
    host = p.hostname
    if p.scheme == "http":
        if host == "localhost":
            host = "127.0.0.1"
        try:
            local = ipaddress.ip_address(host).is_loopback
        except ValueError:
            local = False
        if not local:
            raise ValueError("HTTPS required outside loopback")
    return http.HTTPSConnection if p.scheme == "https" else http.HTTPConnection, host, p.port, p.path or "/v1/tts"


def corpus(path):
    bodies = []
    modes = set()
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            row = decode_request(line)
            if (not isinstance(row, dict) or type(row.get("stream")) is not bool
                    or not isinstance(row.get("text"), str) or not row["text"].strip()):
                raise ValueError(f"expected text and explicit boolean stream on line {i}")
            modes.add(row["stream"])
            bodies.append(json.dumps(row, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode())
    if len(modes) != 1:
        raise ValueError("use a nonempty workload with one streaming mode per run")
    return bodies, modes.pop()


class BadResponse(Exception):
    """Only local constant codes and HTTP status numbers may appear in the report."""


class _StreamResponse(http.HTTPResponse):
    def _read_and_discard_trailer(self):
        # CPython normally accepts EOF just after "0\r\n". Require the final blank line too.
        for _ in range(101):
            line = self.fp.readline(65537)
            if line == b"\r\n":
                return
            if len(line) > 65536 or not line.endswith(b"\r\n"):
                break
        raise http.IncompleteRead(b"")


def request(body, *, target, headers, timeout, buffer_ms, due=None, capture=None, max_audio_s=3600,
            signal_dbfs=DEFAULT_SIGNAL_DBFS):
    conn, host, port, path = target
    playback = PCMPlayback(RATE, buffer_ms, signal_dbfs)
    data = bytearray() if capture is not None else None
    sent = perf_counter_ns()
    due = sent if due is None else due
    try:
        with closing(conn(host, port, timeout=timeout)) as client:
            client.response_class = _StreamResponse
            client.request("POST", path, body, headers)
            with client.getresponse() as response:
                if response.status != 200:
                    raise BadResponse(f"http_{response.status}")
                if (response.headers.get_content_type() != "audio/pcm"
                        or response.getheader("X-Sample-Rate") != str(RATE)
                        or response.getheader("Content-Encoding", "identity") != "identity"
                        or not response.chunked or response.getheader("Content-Length") is not None):
                    raise BadResponse("invalid_headers")
                while True:
                    # read(n) may wait for subsequent HTTP chunks and hide actual TTFA.
                    packet = response.read1(65536)
                    now = perf_counter_ns()
                    if now - sent > timeout * SECOND:
                        raise TimeoutError
                    if not packet:
                        break
                    playback.receive(now, packet)
                    if playback.frames > RATE * max_audio_s:
                        raise BadResponse("audio_too_long")
                    if data is not None:
                        data.extend(packet)
                if playback.incomplete or not playback.frames:
                    raise BadResponse("invalid_pcm")
    except (BadResponse, OSError, http.HTTPException, ValueError) as exc:
        reason = str(exc) if isinstance(exc, BadResponse) else type(exc).__name__
        return Trial(due, sent, perf_counter_ns(), error=reason)
    if data is not None:
        with staged_wav(*capture, RATE) as (_, wav):
            wav.writeframes(data)
    return playback.finish(due, sent, now)


def measure(bodies, count, workers, rps, capture_dir, *, request_fn=None, **kwargs):
    """Open loop with scheduled deadlines, or closed loop with one outstanding call per lane."""
    send = request if request_fn is None else request_fn
    jobs = iter(range(count))
    results = [None] * count
    lock = threading.Lock()
    start = perf_counter_ns()

    def lane():
        while True:
            with lock:
                i = next(jobs, None)
            if i is None:
                return
            due = None
            if rps is not None:
                due = start + int(i * SECOND / rps)
                while (delay := due - perf_counter_ns()) > 0:
                    sleep(delay / SECOND)
            capture = (capture_dir, i) if capture_dir is not None else None
            results[i] = send(bodies[i % len(bodies)], due=due, capture=capture, **kwargs)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        lanes = [pool.submit(lane) for _ in range(min(workers, count))]
        for task in lanes:
            task.result()
    end = None if rps is None else start + int(count * SECOND / rps)
    return results, start, end


def comparable(conditions, base):
    if isinstance(base, dict) and base.get("schema") == "tts-http-v1":
        raise ValueError("tts-http-v1 lacks online RMS measurement. Rerun the baseline with tts-http-v2")
    if (not (conditions["fixture_id"] or "").strip() or not isinstance(base, dict)
            or conditions != base.get("conditions") or base.get("schema") != SCHEMA):
        raise ValueError("A/B requires the same explicit fixture ID and test conditions")
    try:
        r = base["results"]
        low, count = r["low_energy_streams"], r["completed"]
        first = r["first_signal_play_ms"]["p95"]
        if 0 < count == r["scheduled"] == conditions["inputs"] * conditions["repeat"] and all(
            math.isfinite(x) and x > 0 for x in (r["audio_s_per_s"], r["audio_s"], r["requests_per_s"])
        ):
            if (type(low) is int and 0 <= low <= count and r["low_energy_rate"] == low / count
                    and 0 <= r["trimmed_audio_s_per_s"] <= r["audio_s_per_s"]
                    and (r["trimmed_audio_s_per_s"] == 0) == (low == count)
                    and (first is None if low == count else math.isfinite(first) and first >= 0)
                    and all(math.isfinite(x) and x >= 0 for x in (r["ttfa_ms"]["p95"], r["stall_ms"]["p99"]))):
                return
    except (TypeError, KeyError, OverflowError):
        pass
    raise ValueError("invalid or incomplete baseline")


def compare(report, base):
    """Check the workload, but never infer equal model quality from timing alone."""
    comparable(report["conditions"], base)
    a, b = base["results"], report["results"]
    if b["completed"] != b["scheduled"]:
        return {"unavailable": "candidate_incomplete"}
    return {
        "audio_s_per_s_ratio": b["audio_s_per_s"] / a["audio_s_per_s"],
        "trimmed_audio_s_per_s_ratio": (b["trimmed_audio_s_per_s"] / a["trimmed_audio_s_per_s"]
                                        if a["trimmed_audio_s_per_s"] else None),
        "low_energy_delta_pp": 100 * (b["low_energy_rate"] - a["low_energy_rate"]),
        # Avoid comparing percentiles from potentially different request subsets.
        "first_signal_play_p95_delta_ms": (
            None if a["low_energy_streams"] or b["low_energy_streams"]
            else b["first_signal_play_ms"]["p95"] - a["first_signal_play_ms"]["p95"]),
        "requests_per_s_ratio": b["requests_per_s"] / a["requests_per_s"],
        "audio_duration_ratio": b["audio_s"] / a["audio_s"],
        "ttfa_p95_delta_ms": b["ttfa_ms"]["p95"] - a["ttfa_ms"]["p95"],
        "stall_p99_delta_ms": b["stall_ms"]["p99"] - a["stall_ms"]["p99"],
    }


def run(opts):
    for name, value in vars(opts).items():
        if name == "signal_dbfs":
            if not -120 <= value <= 0:
                raise ValueError("signal_dbfs must be in [-120, 0]")
            continue
        if type(value) in (int, float):
            positive = name in {"rps", "concurrency", "timeout", "repeat", "window_s", "max_audio_s"}
            if not math.isfinite(value) or value < 0 or (positive and not value):
                raise ValueError("invalid " + name)
    target = endpoint(opts.url)
    headers = {"Content-Type": "application/json", "Connection": "close"}
    if opts.token_file:
        with opts.token_file.open("rb") as file:
            raw = file.read(4097)
        token = raw.strip()
        if len(raw) > 4096 or not token or any(b < 33 or b > 126 for b in token):
            raise ValueError("invalid bearer token")
        headers["Authorization"] = "Bearer " + token.decode("ascii")
    bodies, stream = corpus(opts.workload)
    conditions = {
        "workload_sha256": hashlib.sha256(b"\n".join(bodies)).hexdigest(),
        "inputs": len(bodies), "unique_inputs": len(set(bodies)), "stream": stream, "rate": RATE,
        "capture": bool(opts.audio_dir), "signal_window_ms": WINDOW_MS, "signal_dbfs": opts.signal_dbfs,
        **{k: getattr(opts, k) for k in ("fixture_id", "concurrency", "rps", "repeat", "warmup",
                                       "timeout", "buffer_ms", "window_s", "max_audio_s",
                                       "max_ttfa_ms", "max_stall_ms")},
    }
    if opts.compare:
        base = json.loads(opts.compare.read_bytes())
        comparable(conditions, base)
    kwargs = dict(target=target, headers=headers, timeout=opts.timeout,
                  buffer_ms=opts.buffer_ms, max_audio_s=opts.max_audio_s, signal_dbfs=opts.signal_dbfs)
    output = output_directory(opts.audio_dir) if opts.audio_dir else nullcontext()
    with output as directory:
        for i in range(opts.warmup):
            warmup = request(bodies[i % len(bodies)], **kwargs)
            if warmup.error:
                raise ValueError("warmup failed: " + warmup.error)
        trials, start, end = measure(bodies, len(bodies) * opts.repeat, opts.concurrency,
                                     opts.rps, directory, **kwargs)
    result = summary(trials, start, schedule_end=end, window_s=opts.window_s,
                     hourly_cost=opts.hourly_cost, max_ttfa_ms=opts.max_ttfa_ms,
                     max_stall_ms=opts.max_stall_ms)
    report = {"schema": SCHEMA, "conditions": conditions, "hourly_cost": opts.hourly_cost,
              "deployment": opts.deployment, "results": result, "quality_approved": False}
    if opts.compare:
        report["comparison"] = compare(report, base)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("workload", type=Path, help="JSONL with text and explicit stream on every line")
    p.add_argument("--url", required=True, help="full /v1/tts URL, HTTPS outside loopback")
    p.add_argument("--token-file", type=Path)
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--rps", type=float, help="fixed arrivals per second, otherwise closed loop")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--timeout", type=float, default=120, help="socket and response time limit in s")
    p.add_argument("--max-audio-s", type=int, default=3600, help="duration limit per response")
    p.add_argument("--warmup", type=int, default=0, help="serial untimed requests")
    p.add_argument("--buffer-ms", type=int, default=80, help="initial PCM playback buffer")
    p.add_argument("--signal-dbfs", type=float, default=DEFAULT_SIGNAL_DBFS,
                   help="20 ms RMS threshold in dBFS (-120..0, default -45), for diagnostics only")
    p.add_argument("--window-s", type=int, default=30)
    p.add_argument("--max-ttfa-ms", type=float)
    p.add_argument("--max-stall-ms", type=float, help="total permitted starvation per request")
    p.add_argument("--hourly-cost", type=float, help="whole deployment cost per hour")
    p.add_argument("--audio-dir", type=Path, help="new private directory for quality evaluation")
    p.add_argument("--fixture-id", help="shared ID of verified model, prompts and sampling conditions")
    p.add_argument("--deployment", help="public label for the measured device, model and stack")
    p.add_argument("--compare", type=Path, help="equivalent baseline JSON report")
    opts = p.parse_args(argv)
    try:
        report = run(opts)
    except (OSError, UnicodeError) as exc:
        p.error(type(exc).__name__)
    except ValueError as exc:
        p.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(report["results"]["qualified"] != report["results"]["scheduled"])


if __name__ == "__main__":
    raise SystemExit(main())
