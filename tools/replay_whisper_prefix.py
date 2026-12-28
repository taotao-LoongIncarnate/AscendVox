"""One independent, verified eager HTTP stream per active speaker on loopback.

Experimental prefix workload, never a release or short144 acceptance gate.
Uses the matching delivery tree's replay client and historical sample clock.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass, fields
import gc
from hashlib import sha256
import http.client
import json
import os
from pathlib import Path
import secrets
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import replay_online as client
from model_shape import canonical, decode, digest, emit, identity, load, require
from benchmarks.replay import cuts, schedule, RATE
from evaluation.wer import words, quality

NS = 10**9
TICK = NS // RATE
SCHEMA = "eager-prefix-experiment-1"
PHASE = "setup"
LAB_PORTS = (288, 320, 384, 448, 512)


@dataclass(slots=True)
class Event:
    due_ns: int
    side: int
    lane: int
    owner: int
    turn: int
    index: int
    samples: int
    first: bool
    final: bool
    next_ns: int
    sent_ns: int | None = None
    wire_ns: int | None = None
    end_ns: int | None = None
    status: int | None = None
    error: str | None = "not_sent"
    reused: bool = False
    nonempty: bool | None = None
    serial_equal: bool | None = None
    queue_ms: float | None = None
    backend_ms: float | None = None
    server_ms: float | None = None


def topology(lanes, owners, seconds, *, connections_per_port=64):
    require(type(connections_per_port) is int and
            (connections_per_port == 64 or connections_per_port in (128, 192, 256, *LAB_PORTS) and owners == 2),
            "extended connections per port require two owners")
    require(all(type(n) is int for n in (owners, lanes, seconds))
            and owners in (1, 2) and lanes > 0 and lanes % (2*owners) == 0 and
              lanes <= 2*connections_per_port*owners,
            f"split --lanes evenly over two ports per --owner, at most {connections_per_port} per port and two owners")
    require(30 <= seconds <= 1800 and seconds % 30 == 0, "use --seconds in multiples of 30, from 30 to 1800")


def plan(lengths, lanes, owners, seconds, seed, *, connections_per_port=64):
    topology(lanes, owners, seconds, connections_per_port=connections_per_port)
    require(type(seed) is int and lengths and all(type(n) is int and 2*RATE <= n <= 4*RATE for n in lengths),
            "expected an integer seed and 2-4 s clips")
    result = []
    next_cut = {}
    for k, n in enumerate(lengths):
        points = list(cuts(n))
        for j, u in enumerate(points):
            next_cut[k, u] = points[j + 1] - u if u != n else RATE
    # Split each original side evenly across owners, without drawing a
    # different deck or changing the recording phase of any speaker.
    for due, side, lane, turn, k, n, first, final in schedule(lengths, lanes, seconds, seed):
        due_ns = round(due*RATE)*TICK
        result.append(Event(due_ns, side, 2*lane + side, lane % owners, turn, k, n,
                            first, final, due_ns + next_cut[k, n]*TICK))
    require(len({e.lane for e in result}) == lanes, "inactive lane")
    return result


def inputs(manifest, languages):
    rows, tasks = client.ingest(manifest, languages)
    require(0 < len(rows) == len(tasks), "incomplete manifest")
    payload = {}
    signed = []
    seen, ids = set(), set()
    for row, path in tasks:
        n = row["samples"]
        require(path.suffix.lower() == ".wav" and 2*RATE <= n <= 4*RATE, "expected short WAV")
        pcm = client.read_request(row, path)
        target = tuple(row[k] for k in ("index", "request_id", "language", "samples", "pcm_sha256"))
        k, uid, lang, _, pin = target
        require(k == len(signed) and uid not in ids and pin not in seen, "duplicate input")
        ids.add(uid)
        seen.add(pin)
        signed.append(target)
        for count in cuts(n):
            prefix = pcm[:2*count]
            payload[k, count] = prefix, (k, uid, lang, count, sha256(prefix).hexdigest())
    return signed, payload


def references(root, ready, signed, labels):
    state = load(root/"summary.json")
    ref = state["execution_plan"]
    require(state["engine"] == ref["engine"] == "eager" and ref.get("batch_size", 1) == 1
              and state.get("plain_eager") is True and len(state["orders"]) == 1
              and state["orders"][0]["policy"] == "serial", "need plain single serial order")
    pins, _ = client.reference(root, ready, signed)
    native = {}
    with (root/"outputs/000.jsonl").open("rb") as src:
        for i, (line, target) in enumerate(zip(src, signed, strict=True)):
            body = decode(line)
            client.check_output(body, target)
            require(identity([body["tokens"], body["text"]]) == pins[i], "reference changed")
            native[i] = body["text"], tuple(body["tokens"])
    gold = {}
    label_pin = None
    if labels:
        checksum = sha256()
        with labels.open("rb") as src:
            for line in src:
                checksum.update(line)
                row = decode(line)
                uid, seq = row["request_id"], words(row["reference"])
                require(seq and uid not in gold, "invalid labels")
                gold[uid] = seq
        require(set(gold) == {x[1] for x in signed}, "labels must cover exactly these clips")
        label_pin = checksum.hexdigest()
    return pins, native, gold, label_pin, ref


def bind(paths, model):
    raw = load(paths[0]/"ready.json")
    # check_deployment rechecks this value when the final receipt arrives.
    os.environ["ASCENDVOX_EAGER_FRONTEND"] = raw["execution_plan"]["eager_frontend"]
    ready = [client.owner(p, model, "910B3", "eager") for p in paths]
    require(len({o["pid"] for o in ready}) == len(paths) and
              len({p for o in ready for p in o["ports"]}) == 2*len(paths) and
              len({o["execution_plan"]["graph_key"] for o in ready}) == 1 and
              len({o["bound_model"]["probe_sha256"] for o in ready}) == 1,
              "need distinct owners, ports and a shared verified plan")
    return ready


def decode_success(raw, ready, rid, target, ms):
    # Historical previews may return EOS with no visible text. A bound
    # empty final is an explicit failure but does not poison the lane.
    value = decode(raw)
    text, tokens = value["text"], value["tokens"]
    if not isinstance(text, str) or text.strip():
        client.check_reply(value, ready, rid, target[2], target[-1])
    else:
        require(value["request_id"] == rid and value["language"] == target[2]
                  and value["pcm_sha256"] == target[-1] and value["mode"] == ready["mode"]
                  and value["ok"] is True and value["eos"] is True and value["error"] is None
                  and type(tokens) is list and len(tokens) <= ready["execution_plan"]["max_tokens"]
                  and all(type(t) is int and 0 <= t < ready["bound_model"]["projection"] for t in tokens),
                  "unbound empty preview")
    return value, client.response_timing(value, ms)


def replay(events, ready, lanes, payload, timeout, driver, answers, *, shard=None, side=None, epoch=None):
    """One in-flight request per lane. Retain every due event after a broken connection."""
    nonce = secrets.token_hex(10)
    ports = {p: o for o in ready for p in o["ports"]}
    jobs = [[] for _ in range(lanes)]
    failed = set()
    for i, event in enumerate(events):
        if shard is None or event.owner == shard and (side is None or event.side == side):
            jobs[event.lane].append(i)

    def work(lane):
        for i in jobs[lane]:
            if lane in failed:
                break
            yield events[i].due_ns / NS, i

    def verify(conn):
        client.health(conn, ports[conn.port], timeout)
        if conn.sock is not None:
            conn.sock.settimeout(timeout)
        conn.auto_open = False

    def prepare(i):
        e = events[i]
        owner = ready[e.owner]
        audio, target = payload[e.index, e.samples]
        rid = f"prefix-{nonce}-{i}"
        headers = {"Content-Type": "application/octet-stream", "X-Request-Id": rid, "X-Language": target[2]}
        if e.first and owner.get("execution_plan", {}).get("preview_boost_ms"):
            headers["X-First-Preview"] = "1"

        def complete(start, sent, raw, error, reused):
            wire = time.monotonic() - start
            e.sent_ns, e.wire_ns, e.reused = round(sent*NS), round(wire*NS), reused
            e.status = 200 if not error else int(error[5:]) if error.startswith("http_") else None
            e.error = error
            ms = (wire - sent)*1000
            valid = False
            try:
                if e.status == 200:
                    value, timing = decode_success(raw, owner, rid, target, ms)
                    e.nonempty = bool(value["text"].strip())
                    if e.final and not e.nonempty:
                        e.error = "empty_final"
                    elif e.final:
                        answers[i] = value["text"], tuple(value["tokens"])
                    valid = True
                elif e.status is not None:
                    timing = client.verify_failure(raw, owner, rid, target, e.status, ms)
                    valid = True
                if valid:
                    e.queue_ms, e.backend_ms, e.server_ms = (timing[k] for k in ("queue", "backend", "server"))
            except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
                e.error = "invalid_reply"
            # The historical clock includes identity validation. Keep HTTP
            # completion separately and never shift subsequent audio deadlines.
            e.end_ns = round((time.monotonic() - start)*NS)
            if not reused or not valid:
                e.error = e.error or "connection_lost"
                failed.add(e.lane)
                return False
            return True

        return audio, headers, complete

    service = [(ready[(l//2)%len(ready)]["ports"][l%2], work(l)) for l in range(lanes)
               if shard is None or (l//2)%len(ready) == shard and (side is None or l%2 == side)]
    old = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        opts = {"epoch": epoch} if epoch is not None else {}
        client.drive(service, verify, prepare, time.monotonic, driver, **opts)
    finally:
        if old:
            gc.enable()


def quality_report(signed, native, pins, gold, events, answers):
    counts = defaultdict(Counter)
    for e, value in zip(events, answers, strict=True):
        if not e.error and e.final:
            e.serial_equal = value == native[e.index]
            counts[e.index][value] += 1
    pool = [(row[1], row[2], row[3], None) for row in signed]
    groups = quality(pool, counts, native, gold)
    overall = quality([(uid, "all", n, None) for uid, _, n, _ in pool], counts, native, gold)["all"]
    require(sum(not e.serial_equal for e in events if not e.error and e.final)
              == overall.get("different_from_native", 0), "serial disagreement count differs")
    # Aggregate after timing, without saving client speech, text or token IDs.
    for stat in (overall, *groups.values()):
        stat.update({"different_words":0, "different_text":0, "different_tokens":0})
    for k, (_, lang, _, _) in enumerate(pool):
        expected, token_ids = native[k]
        for (text, tokens), n in counts[k].items():
            if (text, tokens) != native[k]:
                for stat in (groups[lang], overall):
                    stat["different_text"] += n * (text != expected)
                    stat["different_tokens"] += n * (tokens != token_ids)
                    stat["different_words"] += n * (words(text) != words(expected))
    return dict(overall=overall, by_prompt_language=groups, labels=bool(gold),
                serial_sha256=identity(pins))


def profile(seq, limit=None):
    return _profile_sorted(sorted(seq), limit)


def _profile_sorted(rows, limit):
    n = len(rows)

    def p(percent):
        return rows[(percent*n + 99)//100 - 1] if n else None

    out = dict(n=n, p50_ms=p(50), p95_ms=p(95), p99_ms=p(99), max_ms=p(100))
    if limit is not None:
        out.update(limit_ms=limit, over=n - bisect_right(rows, limit))
    return out


def summarize(events, seconds, owners):
    # Compute elementary metrics once at the smallest grouping. Combine raw
    # samples, never percentiles, for overlapping window and listener views.
    counters = ("requests", "reused", "no_reply", "rejected", "behind", "initial", "no_final",
                "finals", "missing", "expired", "blank", "mismatch", "equal")
    columns = ("first", "seen", "final", "lag", "first_wire", "final_wire", "intermediate", "audit", "network",
               "queue", "backend", "server")

    def bucket():
        return dict(dict.fromkeys(counters, 0), **{k: [] for k in columns}, http={}, failures={})

    # Rebuild first-occurrence order for HTTP status and failure dictionaries.
    def record(counts, key, rank):
        if key in counts:
            counts[key][1] += 1
        else:
            counts[key] = [rank, 1]

    visible, observed = {}, set()
    leaves = defaultdict(bucket)
    initial = []
    keep_stage_order = False
    samples = serial_samples = 0
    end = seconds*NS
    for i, e in enumerate(events):
        due, sent, status = e.due_ns, e.sent_ns, e.status
        g = leaves[due//(30*NS), e.side, e.owner]
        g["requests"] += 1
        g["reused"] += e.reused
        if status is None:
            g["no_reply"] += 1
        else:
            record(g["http"], str(status), i)
            g["rejected"] += status == 504
        if sent is not None:
            g["lag"].append((sent - due)/1e6)
            g["behind"] += sent >= e.next_ns
        end = max(end, e.end_ns or 0)
        key = e.lane, e.turn
        if e.first:
            initial.append((g, key, due))
            g["initial"] += 1
        if e.final:
            observed.add(key)
            g["finals"] += 1
            g["missing"] += status is None
        if e.error:
            record(g["failures"], e.error, i)
            continue
        if e.nonempty:
            visible.setdefault(key, e.end_ns)
        latency = e.end_ns - due
        if e.first:
            g["first"].append(latency/1e6)
            g["first_wire"].append((e.wire_ns - due)/1e6)
        if e.final:
            g["final"].append(latency/1e6)
            g["final_wire"].append((e.wire_ns - due)/1e6)
            g["mismatch"] += e.serial_equal is False
            if latency <= 200_000_000:
                samples += e.samples
                if e.serial_equal:
                    serial_samples += e.samples
                g["equal"] += e.serial_equal is True
        else:
            if not e.first:
                g["intermediate"].append(latency/1e6)
            g["expired"] += e.end_ns >= e.next_ns
            g["blank"] += not e.nonempty
        g["audit"].append((e.end_ns - e.wire_ns)/1e6)
        g["network"].append(max(0, (e.wire_ns - sent)/1e6 - e.server_ms))
        g["queue"].append(e.queue_ms)
        g["backend"].append(e.backend_ms)
        g["server"].append(e.server_ms)
        if not keep_stage_order:
            keep_stage_order = (type(e.queue_ms) is not float or type(e.backend_ms) is not float or
                                type(e.server_ms) is not float or not (e.queue_ms and e.backend_ms and e.server_ms))

    # A stable sort of mixed 1 and 1.0 or signed zero can choose different JSON
    # representations for a tie. Keep input order on those stage clocks.
    stages = defaultdict(list)
    if keep_stage_order:
        for e in events:
            if not e.error:
                stages[()].append(e)
                stages[(e.side,)].append(e)
                stages[e.owner, e.side].append(e)

    # Final replies and the first visible text can land in a later window.
    for g, key, due in initial:
        g["no_final"] += key not in observed
        if key in visible:
            g["seen"].append((visible[key] - due)/1e6)
    del initial, visible, observed

    blocks, sides, ports = defaultdict(list), defaultdict(list), defaultdict(list)
    for (w, side, owner), g in leaves.items():
        blocks[w, side].append(g)
        sides[side].append(g)
        ports[owner, side].append(g)
        for name in columns:
            if keep_stage_order and name in ("queue", "backend", "server"):
                continue
            g[name].sort()

    def describe(groups, full=None):
        c = {name: sum(g[name] for g in groups) for name in counters}

        def metric(name, limit=None):
            if len(groups) == 1:
                return _profile_sorted(groups[0][name], limit)
            combined = []
            for group in groups:
                combined.extend(group[name])
            combined.sort()
            return _profile_sorted(combined, limit)

        def counts(name):
            result, first_rank = {}, {}
            for group in groups:
                for key, (rank, n) in group[name].items():
                    result[key] = result.get(key, 0) + n
                    first_rank[key] = min(rank, first_rank.get(key, rank))
            return {k: result[k] for k in sorted(result, key=first_rank.get)}

        a, b, seen = metric("first", 120), metric("final", 200), metric("seen", 120)
        valid = sum(len(g["audit"]) for g in groups)
        passed = bool(c["requests"] == valid == c["reused"] and a["n"] and b["n"]
                      and a["p95_ms"] <= 120 and b["p95_ms"] <= 200)
        lag = metric("lag")
        m = dict(requests=c["requests"], valid=valid, failed=c["requests"] - valid, reused=c["reused"],
                 no_http_reply=c["no_reply"], not_sent=c["requests"] - lag["n"], queue_expired=c["rejected"],
                 http=counts("http"), failures=counts("failures"),
                 first_planned=c["initial"], first=a, first_nonempty=seen,
                 first_without_observed_text=c["initial"] - seen["n"],
                 first_without_scheduled_final=c["no_final"],
                 intermediate_planned=c["requests"] - c["initial"] - c["finals"],
                 final_planned=c["finals"], final=b, final_missing_http=c["missing"],
                 final_failed=c["finals"] - b["n"], on_time_finals=b["n"] - b["over"],
                 expired_previews=c["expired"], sent_after_next_due=c["behind"], empty_previews=c["blank"],
                 serial_mismatch=c["mismatch"], on_time_serial_finals=c["equal"],
                 send_lag=lag, timing_pass=passed)
        if full is not None:
            def stage(name):
                if keep_stage_order:
                    return profile(getattr(e, name + "_ms") for e in stages[full])
                return metric(name)

            m.update(first_wire=metric("first_wire", 120), final_wire=metric("final_wire", 200),
                     intermediate=metric("intermediate"), queue=stage("queue"), backend=stage("backend"),
                     server=stage("server"), audit=metric("audit"), network_and_client=metric("network"))
        return m

    windows, port_windows = [], []
    for w in range(seconds//30):
        for side in (0, 1):
            windows.append(dict(start_s=w*30, side=side, **describe(blocks[w, side])))
            if owners > 1:
                for owner in range(owners):
                    group = leaves.get((w, side, owner))
                    port_windows.append(dict(start_s=w*30, side=side, owner=owner, **describe([group] if group else [])))
    span = end / NS
    joint = sum(x["timing_pass"] and y["timing_pass"] for x, y in zip(windows[::2], windows[1::2]))
    return dict(total=describe(list(leaves.values()), ()), span_seconds=span, extra_drain_seconds=span - seconds,
                eligible_audio_seconds_per_s=samples/RATE/span,
                eligible_serial_audio_seconds_per_s=serial_samples/RATE/span,
                sides=[dict(side=k, **describe(v, (k,))) for k, v in sorted(sides.items())],
                physical=[dict(owner=k[0], side=k[1], **describe(v, k)) for k, v in sorted(ports.items())],
                windows=windows, physical_windows=port_windows,
                side_pass=sum(w["timing_pass"] for w in windows), side_total=len(windows),
                paired_pass=joint, paired_total=seconds//30,
                physical_pass=sum(w["timing_pass"] for w in (port_windows or windows)),
                physical_total=len(port_windows or windows),
                all_side_windows_pass=joint == seconds//30)


def attest(owner, timeout):
    for port in owner["ports"]:
        with closing(http.client.HTTPConnection(client.HOST, port, timeout=timeout)) as conn:
            client.health(conn, owner, timeout)


EARLY_COUNTS = ("early_batches", "early_candidates", "early_checks", "early_found",
                "early_sent", "early_verified", "early_lead_ns")


def early_mode(engine):
    if "early_eos" not in engine:
        return None
    mode = engine["early_eos"]
    require(mode in ("shadow", "dispatch") and engine.get("eager_frontend") == "npu-dft"
            and engine.get("encoder_trial") == "short-graph" and engine.get("decoder_trial") == "vector-graph"
            and type(engine.get("batch_size")) is int and 2 <= engine["batch_size"] <= 20
            and type(engine.get("eos_interval")) is int and engine["eos_interval"] in (2, 4),
            "unexpected early EOS plan")
    return mode


def check_early_counts(mode, width, counts, widths, events, owner):
    """Bound the owner's mixed-batch callbacks using independently recorded HTTP clocks."""
    require(type(counts) is dict and set(counts) == set(EARLY_COUNTS)
            and all(type(v) is int and v >= 0 for v in counts.values()), "invalid early EOS counts")
    batches, candidates, checks, found, sent, verified, lead = (counts[k] for k in EARLY_COUNTS)
    largest = max(map(int, widths), default=1)
    singles = widths.get("1", 0)
    multi = sum(widths.values()) - singles
    multi_rows = sum(int(w)*n for w, n in widths.items()) - singles
    # Only verified success events have independently checked stage clocks.
    # 422 can occupy a decoder row. Lost connections and admission errors cannot
    # supply evidence of a queue wait or a successful early response.
    slow = visible = unknown = unknown_ok = end = 0
    for e in events:
        if e.owner != owner or e.status not in (200, 422):
            continue
        end = max(end, e.end_ns)
        if e.error is not None:
            unknown += 1
            unknown_ok += e.status == 200
        elif e.queue_ms >= 40:
            slow += 1
            visible += e.nonempty
    # A callback only runs when at least one physical row still needs decoding.
    # The lead is summed over rows, so it can exceed elapsed wall time.
    require(largest <= width and checks <= batches <= multi
            and max(batches, slow - singles) <= candidates <= min(multi_rows, batches * largest, slow + unknown)
            and found == verified <= min(candidates - (batches - checks), checks * (largest - 1), visible + unknown_ok)
            and sent == (verified if mode == "dispatch" else 0)
            and lead <= end * min(verified, largest - 1), "early EOS counts disagree with replies or widths")


def early_receipt(root, ready, widths, events, owner):
    """Pin the exact drained file and retain only non-sensitive counters."""
    path = root / "exit.json"
    require(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= 32 << 20,
            "missing early EOS exit")
    raw = path.read_bytes()
    final = decode(raw)
    require(final["stopped_cleanly"] is True and final["failure"] is None
            and all(identity(final[k]) == identity(ready[k]) for k in ("pid", "ready_ns", "execution_plan"))
            and identity(final["physical_widths"]) == identity(widths), "different early EOS owner")
    plan = ready["execution_plan"]
    counts = {k: final["counts"].get(k, 0) for k in EARLY_COUNTS}
    check_early_counts(plan["early_eos"], plan["batch_size"], counts, widths, events, owner)
    return dict(mode=plan["early_eos"], ready_sha256=identity(ready),
                exit_sha256=sha256(raw).hexdigest(), counts=counts)


def drain(root, ready, events, owner, timeout):
    # Never signal a PID. A fresh matching local health check plus the
    # exact unchanged owner receipt are required before writing STOP.
    info = {"verified": False}
    try:
        check = client.owner(root, ready["model"], "910B3", "eager")
        require(identity(ready) == identity(check), "owner changed")
        attest(check, timeout)
        counts = (dict(status=e.status, side=e.side) for e in events if e.owner == owner)
        details = {}
        widths, _ = client.drain(root, ready, counts, timeout, details=details)
        record = dict(widths=widths, peak_queue=details["peak_queue"], exit_ms=details["drain"]["owner_exit_ms"])
        if "wide_listener_limit" in ready:
            stop_info = load(root/"exit.json")
            require(stop_info["wide_listener_limit"] == ready["wide_listener_limit"],
                    "listener limit changed during service")
            if ready["wide_listener_limit"] - 4 in LAB_PORTS:
                require(stop_info["listener_transport"] == ready["listener_transport"] == "asyncio-http-v1",
                        "listener transport changed during service")
                record["peak_connections"] = stop_info["peak_connections"]
                record["exit_sha256"] = digest(root / "exit.json")
        if "preview_boost_ms" in ready["execution_plan"]:
            counts = load(root / "exit.json")["counts"]
            record["preview"] = {k: counts.get(k, 0) for k in ("first_previews", "first_promotions")}
        if "early_eos" in ready["execution_plan"]:
            record["early_eos"] = early_receipt(root, ready, widths, events, owner)
        info.update(verified=True, **record)
    except Exception as exc:
        info.update(problem=diagnose(exc))
    return info


def diagnose(exc):
    tb = exc.__traceback__
    tags = []
    while tb:
        tags.append([tb.tb_frame.f_code.co_name, tb.tb_lineno])
        tb = tb.tb_next
    return dict(phase=PHASE, kind=type(exc).__name__, locations=tags[-5:])


def report_file(out, events):
    names = [v.name for v in fields(Event)]
    h = sha256()
    with (out/"events.jsonl").open("xb") as dst:
        for event in events:
            # Compact anonymous rows. Column names live in summary.json.
            b = canonical([getattr(event, k) for k in names]) + b"\n"
            h.update(b)
            dst.write(b)
    return dict(columns=names, sha256=h.hexdigest(), count=len(events))


def check_descriptors(lanes):
    # Linux. Every lane owns a distinct persistent socket, also under asyncio.
    # Exclude the transient directory FD. Reserve eight for event-loop and control IO.
    import resource
    soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft != resource.RLIM_INFINITY:
        used = len(os.listdir("/proc/self/fd")) - 1
        require(soft >= used + lanes + 8,
                f"insufficient client file descriptors for {lanes} lanes: {used} open, soft limit {soft}")


def lane_report(events, owner, side):
    """The sending process records each lane before returning its events to the coordinator."""
    rows = {}
    for e in events:
        if e.owner != owner or e.side != side:
            continue
        if e.lane not in rows:
            rows[e.lane] = dict(lane=e.lane, planned=0, sent=0, replied=0, failed=0, first=0, final=0,
                                first_due_ns=e.due_ns, first_sent_ns=e.sent_ns, last_end_ns=None)
        row = rows[e.lane]
        row["planned"] += 1
        row["sent"] += e.sent_ns is not None
        row["replied"] += e.status is not None
        row["failed"] += e.error is not None
        row["first"] += e.first
        row["final"] += e.final
        if e.end_ns is not None:
            row["last_end_ns"] = e.end_ns
    return [rows[lane] for lane in sorted(rows)]


def dual_replay(events, ready, lanes, payload, timeout, driver, answers):
    """One client per owner, or per physical listener in the extended Direct lab."""
    import multiprocessing as mp
    import threading
    require(len(ready) == 2 and threading.active_count() == 1 and sys.platform == "linux",
            "dual replay expects the standalone Linux CLI and two owners")
    ctx = mp.get_context("fork")
    by_port = driver == "quad-asyncio"
    clients = 4 if by_port else 2
    mode = "asyncio-port" if by_port else driver.removeprefix("dual-")
    n = lanes // clients
    fields_out = tuple(k.name for k in fields(Event))[10:]
    def index_of(e):
        return 2 * e.owner + e.side if by_port else e.owner
    counts = Counter(index_of(e) for e in events)
    require(set(counts) == set(range(clients)), "inactive replay client")
    stamps = {}
    pipes = [ctx.Pipe() for _ in range(clients - 1)]

    def read(pipe):
        require(pipe.poll(100), "dual client coordination timed out")
        return decode(pipe.recv_bytes())

    def epoch(index):
        # Release all physical listeners together only after every socket passed health.
        # The original transport adds 0.5 s to this common instant, once.
        verified = time.monotonic_ns()
        if index:
            peer = pipes[index-1][1]
            peer.send_bytes(canonical(verified))
            now = read(peer)
        else:
            others = [read(p) for p, _ in pipes]
            now = time.monotonic_ns()
            require(all(0 < other <= now for other in others), "invalid peer verification time")
            for p, _ in pipes:
                p.send_bytes(canonical(now))
        release = time.monotonic_ns()
        require(0 < verified <= now <= release < now + NS // 2, "lost synchronized launch")
        stamps.update(verified_ns=verified, epoch_ns=now, received_ns=release,
                      owner=index//2 if by_port else index, lanes=n, events=counts[index])
        if by_port:
            stamps.update(side=index%2, pid=os.getpid())
        return now / NS

    def drive(index):
        check_descriptors(n)
        owner, side = divmod(index, 2) if by_port else (index, None)
        replay(events, ready, lanes, payload, timeout, mode, answers,
               shard=owner, side=side, epoch=lambda: epoch(index))
        if by_port:
            stamps["completed_ns"] = time.monotonic_ns()
            stamps["lane_counts"] = lane_report(events, owner, side)

    def worker(index):
        peer = pipes[index-1][1]
        for p, other in pipes:
            p.close()
            if other is not peer:
                other.close()
        try:
            drive(index)
            peer.send_bytes(canonical(stamps))
            # Predictions cross private pipes only after ALL clients stop their clocks.
            require(read(peer) == "collect", "expected peer drain signal")
            chunk = []
            for i, event in enumerate(events):
                if index_of(event) == index:
                    chunk.append((i, tuple(getattr(event, k) for k in fields_out), answers[i]))
                    if len(chunk) == 512:
                        peer.send_bytes(canonical(chunk))
                        chunk.clear()
            if chunk:
                peer.send_bytes(canonical(chunk))
            peer.send_bytes(b"[]")
        finally:
            peer.close()

    children = []
    try:
        for i in range(1, clients):
            child = ctx.Process(target=worker, args=(i,))
            child.start()
            children.append(child)
        for _, peer in pipes:
            peer.close()
        drive(0)
        clocks = [stamps] + [read(p) for p, _ in pipes]
        require(all(stamps["epoch_ns"] == c["epoch_ns"] for c in clocks), "different audio epochs")
        for lead, _ in pipes:
            lead.send_bytes(canonical("collect"))
        for index, (lead, _) in enumerate(pipes, 1):
            planned = (i for i, e in enumerate(events) if index_of(e) == index)
            while rows := read(lead):
                for i, values, response in rows:
                    require(i == next(planned, None), "wrong peer event order")
                    for key, value in zip(fields_out, values, strict=True):
                        setattr(events[i], key, value)
                    if response is not None:
                        answers[i] = response[0], tuple(response[1])
            require(next(planned, None) is None, "incomplete peer trace")
        for child in children:
            child.join(30)
            require(child.exitcode == 0, "peer client failed")
        return clocks
    finally:
        for p, peer in pipes:
            p.close()
            peer.close()
        for child in children:
            if child.is_alive():
                child.terminate()
            child.join()
            child.close()


def run(a):
    global PHASE
    PHASE = "build"
    require(a.root.resolve(strict=True) == ROOT and client.APP == ROOT / "app",
            "run the replay tool from the same build as the owners")
    PHASE = "owners"
    paths = [p.resolve(strict=True) for p in a.owner]
    quad = a.driver == "quad-asyncio"
    require(quad == (getattr(a, "connections_per_port", 64) in LAB_PORTS),
            "extended Direct lab connections require the four-port client")
    require(not quad or a.stop, "the four-port client requires dedicated owners and --stop")
    dual = quad or a.driver in ("dual-threads", "dual-asyncio")
    if dual:
        require(len(paths) == 2 and a.connections_per_port > 128,
                "two-process replay is an explicit extended short-window experiment")
        check_descriptors(a.lanes // (4 if quad else 2))
    elif getattr(a, "connections_per_port", 64) > 128:
        check_descriptors(a.lanes)
    ready = bind(paths, a.expect_id)
    PHASE = "manifest"
    signed, payload = inputs(a.manifest, ready[0]["languages"])
    lengths = [row[3] for row in signed]
    PHASE = "reference"
    pins, native, gold, label_pin, ref = references(a.reference, ready[0], signed, a.labels)
    ref_build = load(a.reference/"metadata.json")["runtime"]["code_sha256"]
    PHASE = "schedule"
    limit = getattr(a, "connections_per_port", 64)
    require(all(o.get("wide_listener_limit") == (limit + 4 if limit > 64 else None)
                and (not quad or o.get("listener_transport") == "asyncio-http-v1")
                and (limit == 64 or "short_window" in o["execution_plan"]) for o in ready),
            "listener limit does not match the short-window owners")
    events = plan(lengths, a.lanes, len(ready), a.seconds, a.seed, connections_per_port=limit)
    settings = ready[0]["execution_plan"]
    require(all(o["execution_plan"].get("preview_boost_ms") == settings.get("preview_boost_ms")
                for o in ready), "different preview policies")
    header = dict(schema=SCHEMA, experimental=True, seed=a.seed, lanes=a.lanes, seconds=a.seconds, driver=a.driver,
                  rate=RATE, samples=lengths, owners=len(ready), per_port=a.lanes//(2*len(ready)),
                  model_sha256=identity(a.expect_id), input_sha256=identity(signed), labels_sha256=label_pin,
                  ready_sha256=[identity(item) for item in ready], runtime_sha256=digest(client.APP/"SHA256SUMS"),
                  client_sha256=digest(__file__), protocol_sha256=digest(client.__file__),
                  eager_plan_sha256=settings["graph_key"], reference_plan_sha256=ref["graph_key"],
                  reference_frontend=ref["eager_frontend"], reference_device=ref["device"],
                  reference_runtime_sha256=ref_build,
                  engine={k: settings[k] for k in ("eager_frontend", "batch_size", "encoder_attention",
                          "eos_interval", "batch_wait_ms", "queue_capacity", "max_tokens", "early_eos",
                          "preview_boost_ms") if k in settings})
    for part in ("encoder_trial", "decoder_trial"):
        if part in settings:
            header["engine"][part] = settings[part]["mode"]
    if limit > 64:
        header["wide_listener_limit"] = ready[0]["wide_listener_limit"]
    if limit > 128:
        header["connections_per_port"] = limit
    if quad:
        header["listener_transport"] = ready[0]["listener_transport"]
    early_mode(header["engine"])
    PHASE = "output"
    require(not any(a.output.resolve().is_relative_to(p.resolve()) for p in (ROOT, a.reference, *paths)),
            "choose an external new replay directory")
    a.output.mkdir(mode=0o700)
    emit(a.output/"plan.json", header)
    PHASE = "health"
    for o in ready:
        attest(o, a.timeout)
    print(json.dumps(dict(phase="start", lanes=a.lanes, owners=len(ready), events=len(events), seconds=a.seconds)),
          flush=True)
    PHASE = "drive"
    shutdown = []
    failure = None
    answers = [None]*len(events)
    clocks = None
    try:
        if dual:
            clocks = dual_replay(events, ready, a.lanes, payload, a.timeout, a.driver, answers)
        else:
            replay(events, ready, a.lanes, payload, a.timeout, a.driver, answers)
    except Exception as exc:
        failure = diagnose(exc)
    finally:
        if a.stop:
            PHASE = "dedicated-drain"
            shutdown = [drain(p, o, events, j, a.timeout) for j, (p, o) in enumerate(zip(paths, ready))]
            emit(a.output/"shutdown.json", shutdown)
    PHASE = "quality"
    scores = quality_report(signed, native, pins, gold, events, answers)
    del answers
    PHASE = "report"
    table = report_file(a.output, events)
    stats = summarize(events, a.seconds, len(ready))
    clean = a.stop and all(e["verified"] for e in shutdown)
    stats.update(plan=header, trace=table, quality=scores, driver_failure=failure, shutdown=shutdown,
                 dedicated_counts_verified=clean)
    if dual:
        stats["client_processes"] = clocks
    emit(a.output/"summary.json", stats)
    total = stats["total"]
    print(json.dumps(dict(phase="finish", counts_verified=clean, driver_failure=failure, failed=total["failed"],
                          no_http_reply=total["no_http_reply"], first=total["first"],
                          first_nonempty=total["first_nonempty"], final=total["final"],
                          expired_previews=total["expired_previews"], serial_mismatch=total["serial_mismatch"],
                          eligible_x=stats["eligible_audio_seconds_per_s"], paired_pass=stats["paired_pass"],
                          paired_total=stats["paired_total"], span_s=stats["span_seconds"])), flush=True)
    if failure or (a.stop and not clean):
        return 2
    return int(bool(total["failed"]))


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--root", type=Path, default=ROOT, help="verify the directory containing this app/ and tools/")
    p.add_argument("--manifest", type=Path, required=True, help="CLI JSONL of unique 2-4 s mono PCM16 WAVs")
    p.add_argument("--reference", type=Path, required=True, help="completed eager offline run with one serial order and batch size 1")
    p.add_argument("--output", type=Path, required=True, help="new private replay directory outside this tree")
    p.add_argument("--owner", action="append", type=Path, required=True, help="dedicated eager run directory, specify twice for 144 or 240 lanes")
    p.add_argument("--expect-id", required=True)
    p.add_argument("--labels", type=Path, help="optional request_id/reference JSONL for per-clip WER")
    p.add_argument("--lanes", type=int, default=144, help="active streams, equally split over all ports")
    p.add_argument("--connections-per-port", type=int, choices=(64, 128, 192, 256, *LAB_PORTS), default=64,
                   help="extended limits require two short-window owners. Above 256 use quad-asyncio")
    p.add_argument("--seconds", type=int, default=30, help="audio horizon in multiples of 30, at most 1800")
    p.add_argument("--seed", type=int, default=1217)
    p.add_argument("--timeout", type=int, default=60, choices=range(31, 301), metavar="31..300",
                   help="owner health, threaded socket and drain timeout in seconds")
    p.add_argument("--driver", choices=("threads", "asyncio", "dual-threads", "dual-asyncio", "quad-asyncio"), default="threads")
    p.add_argument("--stop", action="store_true", help="drain only these dedicated fresh owners after replay")
    args = p.parse_args()
    try:
        topology(args.lanes, len(args.owner), args.seconds, connections_per_port=args.connections_per_port)
    except ValueError as exc:
        p.error(str(exc))
    try:
        return run(args)
    except Exception as exc:
        print(json.dumps(diagnose(exc)), file=sys.stderr)
        return 2


if __name__ == "__main__":
    os.umask(0o077)
    raise SystemExit(main())
