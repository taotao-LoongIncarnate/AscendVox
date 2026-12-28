"""Screen a running loopback TTS service, or reassess a saved capacity summary."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from threading import Event
from time import perf_counter_ns, sleep

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks import tts
from core.graph import fingerprint
from evaluation.tts import MS, SECOND, PCMPlayback, Trial, ranks, summary
from models.cosyvoice2.requests import decode_request, validate_request
from models.cosyvoice2.tuning import read_regular
from tools import cv2_duplex_client as duplex


SCHEMA = "cv2-capacity-v1"
MAX_TRIALS = 32768
MAX_PER_STAGE = 8192
MIN_WINDOWS = 3
MIN_PER_WINDOW = 20
# default, minimum, maximum. Reassessment can tighten the sample floors.
POLICY = {
    "max_ttfa_ms": (1500., 0., 3600000.),
    "max_signal_ms": (2000., 0., 3600000.),
    "max_stall_ms": (0., 0., 3600000.),
    "max_queue_ms": (100., 0., 3600000.),
    "max_queue_growth_ms": (50., 0., 3600000.),
    "max_drain_s": (15., 0., 3600.),
    "max_drain_ratio": (.1, 0., 1.),
    "min_occupancy": (.9, .5, 1.),
    "min_count": (100, 100, MAX_PER_STAGE),
    "min_duration_s": (90, 60, 86400),
}
DEFAULTS = {k: v[0] for k, v in POLICY.items()}
PERCENTILES = ("first_pcm_ms", "ttfa_ms", "first_signal_play_ms", "complete_ms",
               "client_queue_ms", "stall_ms", "max_stall_ms")
TOTALS = ("scheduled", "completed", "low_energy_streams", "stalled_streams", "stalls",
          "audio_s", "trimmed_audio_s", "wall_s", "drain_s", "mean_in_flight", "peak_in_flight")
WINDOW = ("start_s", "scheduled", "completed", "low_energy_streams", "ttfa_p95_ms",
          "first_signal_play_p95_ms", "stall_max_ms")
ERRORS = {"http_429", "http_4xx", "http_5xx", "http_other", "timeout", "invalid_response", "transport"}


class CapacityError(ValueError):
    """Only constant diagnostics may be displayed."""


def require(ok, message="invalid capacity evidence"):
    if not ok:
        raise CapacityError(message)


def number(value, low=0, high=1e12):
    return type(value) in (float, int) and low <= value <= high


def integer(value, low, high):
    return type(value) is int and low <= value <= high


def keys(row, names):
    require(isinstance(row, dict) and row.keys() == set(names))


def validate_policy(policy, price):
    keys(policy, POLICY)
    for name, (default, low, high) in POLICY.items():
        check = integer if type(default) is int else number
        require(check(policy[name], low, high), "invalid gate or sample floor")
    require(price is None or number(price, 0, 1e9), "invalid deployment cost")


def local_target(url):
    # No DNS, redirects, credentials, inherited proxies or custom URL paths.
    require(isinstance(url, str) and re.fullmatch(
        r"http://(?:127\.0\.0\.1|localhost|\[::1\]):[1-9][0-9]{0,4}/v1/tts", url),
        "expected an explicit loopback port and /v1/tts")
    return tts.endpoint(url)


def workload(path):
    raw = read_regular(path, 4 << 20)
    rows = raw.removesuffix(b"\n").split(b"\n", 2048)
    require(1 <= len(rows) <= 2048, "expected 1..2048 requests")
    bodies = []
    for raw_line in rows:
        line = raw_line.removesuffix(b"\r")
        require(len(line) <= 65536, "request exceeds 65536 bytes")
        item = decode_request(line)
        require(isinstance(item, dict) and item.get("stream") is True and type(item.get("seed")) is int,
                "each request needs stream=true and an explicit integer seed")
        check = item
        if isinstance(parts := item.get("text"), list):
            require(2 <= len(parts) <= 256 and all(isinstance(p, str) and p for p in parts) and parts[0].strip(),
                    "use 2..256 nonempty text fragments, starting with speech")
            require(integer(item.get("interval_ms"), 0, 60000), "give the text arrival interval in milliseconds")
            check = dict(item, text="".join(parts))
            del check["interval_ms"]
        validate_request(check, (item.get("voice"),))
        bodies.append(json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                                 allow_nan=False).encode())
    return bodies


def schedule(plan):
    for index in range(plan["rounds"]):
        down = index % 2
        for level in reversed(plan["levels"]) if down else plan["levels"]:
            yield index + 1, "down" if down else "up", level


def validate_plan(plan):
    keys(plan, ("fixture_sha256", "workload_sha256", "inputs", "unique_inputs", "levels", "workers",
                "repeat", "rounds", "timeout", "warmup", "window_s", "buffer_ms", "max_audio_s",
                "signal_dbfs"))
    for name in ("fixture_sha256", "workload_sha256"):
        require(isinstance(plan[name], str) and re.fullmatch("[a-f0-9]{64}", plan[name]))
    for name, low, high in (
            ("inputs", 1, 2048), ("unique_inputs", 1, plan["inputs"]), ("repeat", 1, MAX_PER_STAGE),
            ("rounds", 1, 8), ("warmup", 1, 64), ("window_s", 1, 3600), ("buffer_ms", 0, 5000),
            ("max_audio_s", 1, 600)):
        require(integer(plan[name], low, high), "invalid measurement size or timing")
    require(number(plan["signal_dbfs"], -120, 0) and number(plan["timeout"], .05, 300),
            "invalid timeout or signal threshold")
    workers, levels = plan["workers"], plan["levels"]
    require(isinstance(levels, list) and 1 <= len(levels) <= 8, "expected 1..8 levels")
    if workers is not None:
        require(integer(workers, 1, 32) and all(number(v, .01, 1000) for v in levels),
                "expected 1..32 open-loop workers and 0.01..1000 requests/s")
    else:
        require(all(integer(v, 1, 32) for v in levels), "expected closed-loop widths in 1..32")
    require(levels == sorted(set(levels)), "levels must increase strictly")
    count = plan["inputs"] * plan["repeat"]
    require(count <= MAX_PER_STAGE and count * len(levels) * plan["rounds"] <= MAX_TRIALS,
            "measurement exceeds 8192 requests per stage or 32768 in total")
    if workers is not None:
        require(sum(count / level for _, _, level in schedule(plan)) <= 86400,
                "open-loop schedule exceeds 24 hours")
    else:
        require(levels[-1] <= count, "closed-loop width exceeds requests per stage")


def error_group(code):
    if re.fullmatch("http_[0-9]{3}", code):
        if code == "http_429":
            return code
        return "http_" + code[5] + "xx" if code[5] in "45" else "http_other"
    if code == "TimeoutError":
        return "timeout"
    if code in ("invalid_headers", "invalid_pcm", "audio_too_long", "IncompleteRead"):
        return "invalid_response"
    return "transport"


def summarize(plan, trials, start, end):
    # Statistics are computed before the next stage. Store no utterances, PCM,
    # absolute timestamps, URLs or raw exception strings, even on a failed run.
    stats = summary(trials, start, schedule_end=end, window_s=plan["window_s"])
    out = {key: stats[key] for key in TOTALS + PERCENTILES}
    out["errors"] = dict(Counter(error_group(t.error) for t in trials if t.error))
    last = end if end is not None else max(t.due for t in trials)
    out["arrival_span_s"] = (last - start) / SECOND
    queues = defaultdict(list)
    width = plan["window_s"]
    for trial in trials:
        slot = (trial.due - start) // (width * SECOND)
        queues[slot * width].append((trial.sent - trial.due) / MS)
    out["windows"] = [
        dict({k: w[k] for k in WINDOW}, queue_p95_ms=ranks(queues[w["start_s"]])["p95"])
        for w in stats["windows"]
    ]
    return out


def _live_request(url, row, authorization, timeout, buffer_ms, max_audio_s, signal_dbfs, due):
    """Start playback while the subsequent fragments are still being sent."""
    parts = row["text"]
    options = {k: row[k] for k in ("voice", "seed", "mode", "instruct_text", "text_language") if k in row}
    player = PCMPlayback(tts.RATE, buffer_ms, signal_dbfs)
    stop = Event()
    sent = perf_counter_ns()
    due = sent if due is None else due
    try:
        session = duplex.Session(url, parts[0], timeout=timeout, **options)
        # All transports share the credential snapshot taken before warmup.
        # Keep per-stream IDs in the session's own header dictionary.
        if authorization is not None:
            session._headers["Authorization"] = authorization
        with session:
            def feed():
                # Schedule relative to the first submit, without accumulating
                # an extra round trip for every part.
                for index, part in enumerate(parts[1:], 1):
                    remaining = sent + index * row["interval_ms"] * MS - perf_counter_ns()
                    if stop.wait(max(0, remaining) / SECOND):
                        return
                    session.send(part, final=index == len(parts) - 1)

            with ThreadPoolExecutor(max_workers=1) as writer:
                future = writer.submit(feed)
                try:
                    with closing(session.audio()) as packets:
                        for packet in packets:
                            player.receive(perf_counter_ns(), packet)
                            if player.frames > tts.RATE * max_audio_s:
                                raise duplex.DuplexError("audio_too_long")
                    end = perf_counter_ns()
                    future.result()
                finally:
                    stop.set()
        if player.incomplete or not player.frames:
            raise duplex.DuplexError("invalid_pcm")
    except (duplex.DuplexError, OSError, ValueError) as exc:
        error = str(exc) if isinstance(exc, duplex.DuplexError) else type(exc).__name__
        if error in ("timeout", "deadline_exceeded"):
            error = "TimeoutError"
        return Trial(due, sent, perf_counter_ns(), error=error)
    return player.finish(due, sent, end)


def collect(plan, bodies, target, *, token_file=None):
    validate_plan(plan)
    headers = {"Content-Type": "application/json", "Connection": "close"}
    live = {}
    for body in set(bodies):
        item = json.loads(body)
        if isinstance(item.get("text"), list):
            live[body] = item
    if live or token_file is not None:
        # Direct callers can also pass a target tuple. Require the same
        # canonical loopback transport, port and path as the CLI before I/O.
        require(isinstance(target, tuple) and len(target) == 4, "invalid local target")
        host = "[::1]" if target[1] == "::1" else target[1]
        require(target == local_target(f"http://{host}:{target[2]}/v1/tts"), "invalid local target")
        url = f"http://{host}:{target[2]}{duplex.PATH}"
    if token_file is not None:
        try:
            require(Path(token_file).is_file(), "invalid token file")
            headers["Authorization"] = duplex._token(token_file)
        except (duplex.DuplexError, OSError, TypeError, ValueError):
            raise CapacityError("invalid token file") from None
    args = dict(target=target, headers=headers,
                **{k: plan[k] for k in ("timeout", "buffer_ms", "max_audio_s", "signal_dbfs")})

    def send(body, *, due=None, capture=None, **options):
        if body in live:
            return _live_request(url, live[body], headers.get("Authorization"), plan["timeout"],
                                 plan["buffer_ms"], plan["max_audio_s"], plan["signal_dbfs"], due)
        return tts.request(body, due=due, capture=capture, **options)

    for i in range(plan["warmup"]):
        warm = send(bodies[i % len(bodies)], **args)
        require(warm.error not in ("http_401", "http_403"), "warmup authentication failed")
        require(not warm.error and warm.metrics["first_signal_play_ms"] is not None,
                "warmup did not return complete above-threshold PCM")
    runs = []
    for _, _, level in schedule(plan):
        workers = plan["workers"] or level
        rps = level if plan["workers"] is not None else None
        trials, start, end = tts.measure(bodies, len(bodies) * plan["repeat"], workers, rps, None, request_fn=send, **args)
        runs.append(summarize(plan, trials, start, end))
        if runs[-1]["completed"] == runs[-1]["low_energy_streams"]:
            break  # Stop a broken service test instead of scheduling a higher load.
        # A fast final response can precede the end of its nominal arrival period.
        if end is not None and (remaining := end - perf_counter_ns()) > 0:
            sleep(remaining / SECOND)
    return runs


def _counts(row, limit):
    scheduled, done = row["scheduled"], row["completed"]
    require(integer(scheduled, 1, limit) and integer(done, 0, scheduled)
            and integer(row["low_energy_streams"], 0, done))
    return done, done - row["low_energy_streams"]


def audit_run(plan, level, row):
    """Reject missing, contradictory or non-finite evidence before ranking."""
    keys(row, TOTALS + PERCENTILES + ("errors", "arrival_span_s", "windows"))
    count = plan["inputs"] * plan["repeat"]
    done, audible = _counts(row, count)
    errors = row["errors"]
    require(row["scheduled"] == count and isinstance(errors, dict) and errors.keys() <= ERRORS
            and all(integer(v, 1, count) for v in errors.values()) and sum(errors.values()) == count - done)
    wall, span = row["wall_s"], row["arrival_span_s"]
    require(number(wall, 1e-9) and number(span, 0, wall)
            and integer(row["peak_in_flight"], 0, plan["workers"] or level)
            and number(row["mean_in_flight"], 0, row["peak_in_flight"] + 1e-8)
            and integer(row["stalled_streams"], 0, done)
            and integer(row["stalls"], row["stalled_streams"], done * plan["max_audio_s"] * tts.RATE)
            and bool(row["stalls"]) == bool(row["stalled_streams"]))
    audio, trimmed = row["audio_s"], row["trimmed_audio_s"]
    require(number(audio, max(0., done / tts.RATE - 1e-9), done * plan["max_audio_s"] + 1e-6)
            and number(trimmed, max(0., audible / tts.RATE - 1e-9), audio + 1e-6)
            and bool(audio) == bool(done) and bool(trimmed) == bool(audible))
    for key in PERCENTILES:
        value = row[key]
        keys(value, ("p50", "p95", "p99", "p100"))
        present = count if key == "client_queue_ms" else audible if key == "first_signal_play_ms" else done
        previous = 0
        for p in ("p50", "p95", "p99", "p100"):
            x = value[p]
            require(number(x, previous) if present else x is None)
            previous = x
    if done:
        require(bool(row["stall_ms"]["p100"]) == bool(row["stalls"])
                and row["complete_ms"]["p100"] <= wall * 1000 + 1e-6)
        if audible:
            require(row["first_signal_play_ms"]["p100"] <= (wall + plan["max_audio_s"]) * 1000 + 1e-6)
        for p in ("p50", "p95", "p99", "p100"):
            require(row["first_pcm_ms"][p] <= row["ttfa_ms"][p] <= row["complete_ms"][p]
                    and row["max_stall_ms"][p] <= row["stall_ms"][p] <= row["complete_ms"][p] + 1e-6
                    and (audible < done or row["ttfa_ms"][p] <= row["first_signal_play_ms"][p] + 1e-6))
    require(row["client_queue_ms"]["p100"] <= wall * 1000 + 1e-6)
    width = plan["window_s"]
    slots = {}
    windows = row["windows"]
    require(isinstance(windows, list) and 1 <= len(windows) <= count)
    previous = -1
    for w in windows:
        keys(w, WINDOW + ("queue_p95_ms",))
        n, signal = _counts(w, count)
        at = w["start_s"]
        require(integer(at, 0, span) and at % width == 0 and at > previous
                and number(w["queue_p95_ms"], 0, row["client_queue_ms"]["p100"]))
        for k, source, population in (("ttfa_p95_ms", "ttfa_ms", n),
                                      ("first_signal_play_p95_ms", "first_signal_play_ms", signal),
                                      ("stall_max_ms", "stall_ms", n)):
            require(number(w[k], 0, row[source]["p100"]) if population else w[k] is None)
        if signal and signal == n:
            require(w["ttfa_p95_ms"] <= w["first_signal_play_p95_ms"] + 1e-6)
        slots[at], previous = w["scheduled"], at
    for key in ("scheduled", "completed", "low_energy_streams"):
        require(sum(w[key] for w in windows) == row[key])
    if done:
        require(row["stall_ms"]["p100"] == max(w["stall_max_ms"] for w in windows if w["completed"]))
    if plan["workers"] is not None:
        expected = Counter(int(i * SECOND / level) // (width * SECOND) * width for i in range(count))
        require(slots == expected and span == int(count * SECOND / level) / SECOND
                and number(row["drain_s"]) and abs(wall - span - row["drain_s"]) < 1e-6)
    else:
        require(row["drain_s"] is None and row["client_queue_ms"]["p100"] == 0
                and previous <= span < previous + width)


def audit(plan, rows):
    validate_plan(plan)
    stages = list(schedule(plan))
    require(isinstance(rows, list) and 1 <= len(rows) <= len(stages))
    finished = False
    for (_, _, level), row in zip(stages, rows):
        require(not finished)
        audit_run(plan, level, row)
        finished = row["completed"] == row["low_energy_streams"]
    require(len(rows) == len(stages) or finished, "incomplete schedule without a failed stage")


def stage_verdict(plan, policy, level, row):
    """Require all arrival windows to pass, including the last partial window."""
    failed, short = [], []
    if row["scheduled"] != row["completed"]:
        failed.append("request_errors")
    if row["low_energy_streams"]:
        failed.append("low_energy")
    for label, key, window_key, rank in (
            ("ttfa", "ttfa_ms", "ttfa_p95_ms", "p95"),
            ("signal", "first_signal_play_ms", "first_signal_play_p95_ms", "p95"),
            ("stall", "stall_ms", "stall_max_ms", "p100"),
            ("queue", "client_queue_ms", "queue_p95_ms", "p95")):
        limit = policy["max_" + label + "_ms"]
        if any(value is not None and value > limit
               for value in [row[key][rank], *(w[window_key] for w in row["windows"])]):
            failed.append(label)
    span = row["arrival_span_s"]
    full = [w for w in row["windows"] if w["start_s"] + plan["window_s"] <= span]
    if row["completed"] - row["low_energy_streams"] < policy["min_count"]:
        short.append("signal_count")
    if span < policy["min_duration_s"]:
        short.append("arrival_span")
    if (len(full) < MIN_WINDOWS or len(full) != int(span // plan["window_s"])
            or any(w["completed"] - w["low_energy_streams"] < MIN_PER_WINDOW for w in full)):
        short.append("window_coverage")
    growth = None
    if plan["workers"] is not None:
        if len(full) >= 2:
            growth = full[-1]["queue_p95_ms"] - full[0]["queue_p95_ms"]
            if growth > policy["max_queue_growth_ms"]:
                failed.append("queue_growth")
        if row["drain_s"] > policy["max_drain_s"] or row["drain_s"] > span * policy["max_drain_ratio"]:
            failed.append("drain")
    else:
        if row["peak_in_flight"] < level or row["mean_in_flight"] < level * policy["min_occupancy"]:
            short.append("unreached_concurrency")
        if row["trimmed_audio_s"] < level * row["wall_s"]:
            failed.append("below_realtime")
    return dict(failed=failed, insufficient=short, full_windows=len(full), queue_growth_ms=growth)


def summarize_level(plan, level, rows, policy, price):
    failed, short = set(), set()
    passes = []
    column, width = plan["levels"].index(level), len(plan["levels"])
    for i, row in enumerate(rows):
        result = stage_verdict(plan, policy, level, row)
        failed.update(result["failed"])
        short.update(result["insufficient"])
        stage = i * width + (width - column - 1 if i % 2 else column)
        passes.append(dict(round=i + 1, direction="down" if i % 2 else "up",
                           measurement_index=stage, **result))
    if len(rows) != plan["rounds"] or len(rows) < 2 or len(rows) % 2:
        short.add("unpaired_rounds")
    state = "rejected" if failed else "insufficient" if short else "candidate"
    verdict = dict(level=level, status=state, failed=sorted(failed), insufficient=sorted(short), passes=passes)
    if not rows:
        return verdict

    def total(key):
        return sum(r[key] for r in rows)

    def worst(key, p="p95"):
        return max((r[key][p] for r in rows if r[key][p] is not None), default=None)

    wall = total("wall_s")
    raw, trimmed = total("audio_s") / wall, total("trimmed_audio_s") / wall
    return dict(verdict, scheduled=total("scheduled"), completed=total("completed"),
                low_energy_streams=total("low_energy_streams"), stalled_streams=total("stalled_streams"),
                wall_s=wall, audio_s=total("audio_s"), trimmed_audio_s=total("trimmed_audio_s"),
                worst_ttfa_p95_ms=worst("ttfa_ms"),
                worst_signal_p95_ms=worst("first_signal_play_ms"), stall_max_ms=worst("stall_ms", "p100"),
                worst_queue_p95_ms=worst("client_queue_ms"),
                drain_max_s=max(r["drain_s"] for r in rows) if plan["workers"] is not None else None,
                peak_in_flight=max(r["peak_in_flight"] for r in rows),
                min_mean_in_flight=min(r["mean_in_flight"] for r in rows),
                requests_per_s=total("completed") / wall, audio_s_per_s=raw, trimmed_audio_s_per_s=trimmed,
                cost_per_audio_hour=price / raw if price is not None and raw else None,
                cost_per_trimmed_hour=price / trimmed if price is not None and trimmed else None)


def assess(plan, rows, policy, price):
    validate_policy(policy, price)
    audit(plan, rows)
    grouped = defaultdict(list)
    for (_, _, level), row in zip(schedule(plan), rows):
        grouped[level].append(row)
    levels = [summarize_level(plan, level, grouped[level], policy, price) for level in plan["levels"]]
    candidate = None
    for item in levels:
        if item["status"] != "candidate":
            break
        candidate = item["level"]
    return dict(mode="open_rps" if plan["workers"] is not None else "closed_concurrency",
                highest_contiguous_candidate=candidate, levels=levels,
                stopped_early=len(rows) < len(levels) * plan["rounds"])


def read_report(path):
    raw = decode_request(read_regular(path, 16 << 20))
    keys(raw, ("schema", "conditions", "measurements", "policy", "hourly_cost", "digest",
               "assessment", "comparison", "quality_approved", "stable_capacity_claimed"))
    require(raw["schema"] == SCHEMA and raw["quality_approved"] is False
            and raw["stable_capacity_claimed"] is False, "unsupported capacity report")
    # Never copy or trust a cached ranking, including when its original limits were looser.
    payload = {k: raw[k] for k in ("schema", "conditions", "measurements", "policy", "hourly_cost")}
    require(raw["digest"] == fingerprint(payload), "capacity evidence digest mismatch")
    validate_policy(payload["policy"], payload["hourly_cost"])
    audit(payload["conditions"], payload["measurements"])
    return payload


def compare(plan, measurements, assessment, base, policy):
    reference = assess(plan, base["measurements"], policy, base["hourly_cost"])
    deltas = []
    for old, new in zip(reference["levels"], assessment["levels"], strict=True):
        row = dict(level=new["level"], baseline=old["status"], candidate=new["status"])
        if old["status"] == new["status"] == "candidate":
            row["paired"] = []
            for item in new["passes"]:
                index = item["measurement_index"]
                a, b = base["measurements"][index], measurements[index]
                row["paired"].append(dict(
                    round=item["round"], direction=item["direction"],
                    ttfa_p95_delta_ms=b["ttfa_ms"]["p95"] - a["ttfa_ms"]["p95"],
                    signal_p95_delta_ms=b["first_signal_play_ms"]["p95"] - a["first_signal_play_ms"]["p95"],
                    trimmed_throughput_ratio=(b["trimmed_audio_s"] / b["wall_s"]) /
                                             (a["trimmed_audio_s"] / a["wall_s"])))
            row["audio_duration_ratio"] = new["audio_s"] / old["audio_s"]
            for k in ("worst_ttfa_p95_ms", "worst_signal_p95_ms", "stall_max_ms"):
                row[k + "_delta"] = new[k] - old[k]
            for k in ("requests_per_s", "audio_s_per_s", "trimmed_audio_s_per_s", "cost_per_trimmed_hour"):
                row[k + "_ratio"] = new[k] / old[k] if old[k] and new[k] is not None else None
        deltas.append(row)
    return dict(baseline_digest=fingerprint(base), levels=deltas)


def _plan(opts, bodies):
    require(0 < len(opts.fixture_id.strip()) <= 256, "provide a public fixture identifier")
    is_open = opts.rates is not None
    require(is_open == (opts.workers is not None), "--workers is required only with --rates")
    raw = opts.rates if is_open else opts.concurrency
    require(len(raw) <= 256, "invalid level list")
    levels = [(float if is_open else int)(s) for s in raw.split(",")]
    return dict(fixture_sha256=sha256(opts.fixture_id.strip().encode()).hexdigest(),
                workload_sha256=sha256(b"\n".join(bodies)).hexdigest(), inputs=len(bodies),
                unique_inputs=len(set(bodies)), levels=levels, workers=opts.workers,
                **{k: getattr(opts, k) for k in ("repeat", "rounds", "timeout", "warmup", "window_s",
                                                 "buffer_ms", "max_audio_s", "signal_dbfs")})


def run(opts):
    base = read_report(opts.compare) if opts.compare is not None else None
    if opts.command == "run":
        target = local_target(opts.url)
        bodies = workload(opts.workload)
        plan = _plan(opts, bodies)
        validate_plan(plan)
        policy, price = dict(DEFAULTS), None
    else:
        saved = read_report(opts.report)
        plan, rows = saved["conditions"], saved["measurements"]
        policy, price = saved["policy"].copy(), saved["hourly_cost"]
    if base is not None:
        require(plan == base["conditions"], "A/B requires identical fixtures, workload and schedules")
    policy.update({k: getattr(opts, k) for k in POLICY if getattr(opts, k) is not None})
    if opts.hourly_cost is not None:
        price = opts.hourly_cost
    validate_policy(policy, price)
    if opts.command == "run":
        rows = collect(plan, bodies, target, token_file=getattr(opts, "token_file", None))
    result = assess(plan, rows, policy, price)
    if base is not None:
        require(base["measurements"] != rows, "A/B requires independent measurements")
    payload = dict(schema=SCHEMA, conditions=plan, measurements=rows, policy=policy, hourly_cost=price)
    return dict(payload, digest=fingerprint(payload), assessment=result, quality_approved=False,
                stable_capacity_claimed=False, comparison=compare(plan, rows, result, base, policy) if base else None)


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse otherwise includes raw argument values on invalid numbers or unknown options.
        self.exit(2, "capacity: invalid arguments, see --help\n")


def main(argv=None):
    parser = _Parser(description=__doc__, allow_abbrev=False)
    modes = parser.add_subparsers(dest="command", required=True)
    live = modes.add_parser("run", help="use an existing authorized loopback server", allow_abbrev=False)
    live.add_argument("workload", type=Path,
                      help="streaming JSONL. Use text fragments and interval_ms for live input.")
    live.add_argument("--url", required=True)
    live.add_argument("--token-file", type=Path, help="local file for authenticated loopback requests")
    live.add_argument("--fixture-id", required=True, help="public identity of fixed prompts and model conditions")
    levels = live.add_mutually_exclusive_group(required=True)
    levels.add_argument("--rates", help="ascending comma-separated open-loop requests/s")
    levels.add_argument("--concurrency", help="ascending comma-separated closed-loop widths")
    live.add_argument("--workers", type=int, help="fixed open-loop worker limit")
    live.add_argument("--rounds", type=int, default=2, help="alternating upward and downward passes")
    live.add_argument("--repeat", type=int, default=1, help="complete corpus repetitions per level and pass")
    live.add_argument("--warmup", type=int, default=1, help="untimed serial requests before the first pass")
    live.add_argument("--timeout", type=float, default=120.)
    live.add_argument("--window-s", type=int, default=30)
    live.add_argument("--max-audio-s", type=int, default=120)
    live.add_argument("--buffer-ms", type=int, default=80)
    live.add_argument("--signal-dbfs", type=float, default=tts.DEFAULT_SIGNAL_DBFS)
    replay = modes.add_parser("replay", help="reassess a stored capacity report offline", allow_abbrev=False)
    replay.add_argument("report", type=Path)
    for sub in (live, replay):
        sub.add_argument("--compare", type=Path, help="separately measured capacity report")
        sub.add_argument("--hourly-cost", type=float, help="whole deployment hourly cost")
        for key, (default, low, high) in POLICY.items():
            sub.add_argument("--" + key.replace("_", "-"), type=type(default),
                             help=f"range {low}..{high}, initial default {default}")
    try:
        report = run(parser.parse_args(argv))
        print(json.dumps(report, separators=(",", ":"), allow_nan=False))
    except CapacityError as exc:
        print(f"capacity: {exc}", file=sys.stderr)
        return 2
    except (ValueError, TypeError, OSError, KeyError, OverflowError, RecursionError, RuntimeError):
        print("capacity: invalid input or measurement unavailable", file=sys.stderr)
        return 2
    return 0 if all(row["status"] == "candidate" for row in report["assessment"]["levels"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
