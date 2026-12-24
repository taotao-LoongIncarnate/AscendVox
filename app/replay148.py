"""Replay scheduled PCM requests on persistent local HTTP/1.1 connections. Python 3.11+."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path, PureWindowsPath
import queue
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
if not (HERE / "client147.py").is_file():
    sys.path.insert(0, str(HERE / "kit" / "app"))
import client147 as c

require = c.require
clock = time.perf_counter_ns
NS = 1_000_000
INDEX = "responses.jsonl.manifest.jsonl"
REPLIES = "responses.jsonl"
RUN = "run.json"
SUMMARY = "summary.json"
FIELDS = {"request_id", "language", "at_ms", "connection", "side", "first", "final"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, rows):
    with path.open("xb") as f:
        for row in rows:
            f.write(c.line(row))


def load_rows(path):
    with path.open("r", encoding="utf8") as f:
        return [c.object_from_json(s) for s in f]


def group(plan):
    """Every connection has one owner. Equal deadlines retain manifest order."""
    streams = defaultdict(list)
    seen = set()
    for i, row in enumerate(plan):
        require(set(row) == FIELDS | {"pcm_sha256", "pcm_bytes"}, f"bad plan row {i+1}")
        rid, conn = row["request_id"], row["connection"]
        require(all(type(x) is str and c.ID.fullmatch(x) for x in (rid, conn))
                and rid not in seen, f"invalid connection or duplicate ID at row {i+1}")
        seen.add(rid)
        require(type(row["language"]) is str and c.LANG.fullmatch(row["language"]), "language")
        require(type(row["side"]) is int and row["side"] in (0, 1), "side must be 0 or 1")
        require(c.timing_value(row["at_ms"]) and row["at_ms"] / 1000 < threading.TIMEOUT_MAX, "at_ms")
        require(type(row["first"]) is bool and type(row["final"]) is bool, "first/final must be booleans")
        require(type(row["pcm_bytes"]) is int and row["pcm_bytes"] > 0 and row["pcm_bytes"] % 2 == 0, "pcm_bytes")
        c.check_digest(row["pcm_sha256"], row["pcm_sha256"])
        indices = streams[conn]
        prev = plan[indices[-1]] if indices else None
        require(prev is None or (prev["side"] == row["side"] and prev["at_ms"] <= row["at_ms"]),
                f"lane changed or out of order on {conn}")
        require(row["first"] == (prev is None or prev["final"]), f"bad trigger sequence on {conn}")
        indices.append(i)
    require(streams and all(plan[v[-1]]["final"] for v in streams.values()), "empty or unfinished plan")
    return streams


def read_plan(path):
    # Read and pin content before touching sockets. A file changed later cannot change the traffic.
    path = Path(path).resolve(strict=True)
    raw = path.read_bytes()
    plan, audio, cache = [], [], {}
    for n, line in enumerate(raw.decode("utf8").splitlines(), 1):
        row = c.object_from_json(line)
        name = row.pop("path", None)
        expected = row.pop("pcm_sha256", None)
        require(set(row) == FIELDS, f"unknown/missing field or label at line {n}")
        require(type(name) is str and name and not PureWindowsPath(name).anchor and
                not Path(name).anchor, f"relative audio path required at line {n}")
        src = (path.parent / name).resolve(strict=True)
        require(src.is_relative_to(path.parent) and src.is_file(), f"audio outside manifest tree at line {n}")
        if src not in cache:
            body = c.pcm(src)
            cache[src] = body, sha(body)
        body, actual = cache[src]
        if expected is not None:
            c.check_digest(expected, actual)
        plan.append(dict(row, pcm_sha256=actual, pcm_bytes=len(body)))
        audio.append(body)
    group(plan)
    return plan, audio, sha(raw)


def due(row):
    return round(row["at_ms"] * NS)


def identify(row):
    return {k: row[k] for k in ("request_id", "pcm_sha256", "language")}


def health(conn, mode, side, dual):
    t = clock()
    info = dict(ok=False, status=None, detail=None, elapsed_ms=None)
    try:
        conn.connect()
        data = conn.exchange("GET", "/healthz", headers={"Connection": "keep-alive"})
        require(conn.status == 200 and conn.active(), "health or keep-alive failed")
        obj = c.object_from_json(data.decode("utf8"))
        require(obj.get("ready") is True and obj.get("ok", True) is True and obj.get("mode") == mode,
                "unexpected health, readiness or mode")
        if "lane" in obj:
            require(type(obj["lane"]) is int and obj["lane"] in (0, 1) and
                    (not dual or obj["lane"] == side), "wrong ingress")
        info.update(ok=True, lane=obj.get("lane"), pid=obj.get("pid"))
    except c.FAILURES as exc:
        info["detail"] = f"{type(exc).__name__} {exc}"
    info.update(status=getattr(conn, "status", None), elapsed_ms=(clock() - t) / NS)
    return info


def post(conn, entry, body, mode, zero):
    item = identify(entry)
    headers = {"Content-Type": "application/octet-stream", "Content-Length": str(len(body)),
               "X-Request-Id": item["request_id"], "X-Language": item["language"], "Connection": "keep-alive"}
    target = zero + due(entry)
    while (left := target - clock()) > 0:
        time.sleep(left / 1e9)
    start = clock() - zero
    end = None
    err = detail = None
    try:
        raw = conn.exchange("POST", "/v1/transcribe", body, headers)
        end = clock() - zero  # Before JSON decoding, token checks or any file I/O.
        reply = c.response(raw, conn.status, item, mode)
        require("replay148" not in reply, "reserved key")
        reply.update(http_status=conn.status, client_ms=conn.elapsed)
    except c.FAILURES as exc:
        err = ("client_protocol_failed" if end is not None else
               "client_timeout" if isinstance(exc, TimeoutError) else "client_transport_failed")
        detail = f"{type(exc).__name__} {exc}"
        reply = c.failed(item, mode, err, conn.status, conn.elapsed)
    reply["replay148"] = dict(start_ns=start, body_ns=end, released_ns=clock()-zero,
                              keep_alive=conn.active(), client_error=err, detail=detail)
    return reply


def drive(plan, audio, cfg):
    streams = group(plan)
    rows = [None] * len(plan)
    ready = queue.Queue()
    start = threading.Event()
    ports = cfg["ports"]
    mode = cfg["mode"]
    zero = None

    def worker(name, indices):
        side = plan[indices[0]]["side"]
        conn = None
        registered = False
        try:
            conn = c.Connection("127.0.0.1", port=ports[side], timeout=cfg["timeout_s"])
            info = health(conn, mode, side, ports[0] != ports[1])
            ready.put((name, info))
            registered = True
            start.wait()
            if zero is None:
                return
            reason = None if info["ok"] else "client_health_failed"
            for i in indices:
                if reason:
                    result = c.failed(identify(plan[i]), mode, reason)
                    result["replay148"] = dict(start_ns=None, body_ns=None, released_ns=None,
                                               keep_alive=False, client_error=reason, detail=None)
                else:
                    result = post(conn, plan[i], audio[i], mode, zero)
                    trace = result["replay148"]
                    if trace["client_error"] or not trace["keep_alive"]:
                        reason = "client_not_sent"
                rows[i] = result
        finally:
            if not registered:
                ready.put((name, None))
            if conn is not None:
                conn.close()

    workers = [threading.Thread(target=worker, args=(name, v), name=name) for name, v in streams.items()]
    launched = []
    try:
        for w in workers:
            w.start()
            launched.append(w)
        cfg["health"] = dict(ready.get() for _ in workers)
        require(all(x is not None for x in cfg["health"].values()), "health worker error")
        cfg["release_wall_ns"] = time.time_ns()
        zero = clock() + cfg["lead_ms"] * NS
        cfg["zero_perf_ns"] = zero
    finally:
        start.set()
        for w in launched:
            w.join()
    require(all(r is not None for r in rows), "incomplete client worker")
    for indices in streams.values():
        prev = 0
        for i in indices:
            trace = rows[i]["replay148"]
            trace.update(intervals(plan[i], trace, prev, cfg["window_ms"]))
            if trace["released_ns"] is not None:
                prev = trace["released_ns"]
    return rows


def intervals(plan, trace, prev, window_ms):
    target = due(plan)
    start, end = trace["start_ns"], trace["body_ns"]
    return dict(connection=plan["connection"], side=plan["side"], first=plan["first"], final=plan["final"],
                window=target//(window_ms*NS), planned_ns=target,
                connection_queue_ns=max(prev-target, 0) if start is not None else None,
                dispatch_late_ns=start-max(prev, target) if start is not None else None,
                wire_ns=end-start if end is not None else None,
                planned_to_body_ns=end-target if end is not None else None)


def p95(values, denominator=None):
    """Nearest rank. Missing values occupy the slow end when a denominator is supplied."""
    times = sorted(t for t in values if t is not None)
    n = len(times) if denominator is None else denominator
    rank = (95 * n + 99) // 100
    return dict(n=len(times), p95_ms=times[rank - 1] if 0 < rank <= len(times) else None)


def stats(g):
    n = len(g)
    ok = sum(r["ok"] for r in g)
    good = p95((r["planned_to_body"] for r in g if r["ok"]), n)
    nonempty = p95((r["planned_to_body"] for r in g if r["ok"] and r["text"].strip()), n)
    fields = ("connection_queue", "dispatch_late", "wire", "planned_to_body", "queue", "backend", "server")
    return dict(n=n, ok=ok, failures=n-ok, blank_success=ok-nonempty["n"],
                attempted=sum(r["attempt"] for r in g), not_sent=sum(not r["attempt"] for r in g),
                incomplete=sum(r["attempt"] and r["wire"] is None for r in g),
                peer_closed=sum(r["closed"] for r in g),
                timed_out=sum(r["timeout"] for r in g),
                status=dict(Counter(str(r["http_status"]) for r in g if r["http_status"] is not None)),
                errors=dict(Counter(r["error"] for r in g if not r["ok"])),
                p95_ms=good["p95_ms"], p95_infinite=bool(n and good["p95_ms"] is None),
                nonempty_p95_ms=nonempty["p95_ms"], nonempty_p95_infinite=bool(n and nonempty["p95_ms"] is None),
                observed={k: p95(r[k] for r in g) for k in fields})


def summarize(cfg, plan, rows):
    streams = group(plan)
    require(len(rows) == len(plan) and set(cfg["health"]) == set(streams), "coverage")
    table = [None] * len(rows)
    rc = 0
    for name, indices in streams.items():
        info = cfg["health"][name]
        require(type(info["ok"]) is bool, "health record")
        reason = None if info["ok"] else "client_health_failed"
        prev = 0
        for i in indices:
            row, req = rows[i], plan[i]
            item = identify(req)
            res = dict(row)
            trace = res.pop("replay148")
            code, elapsed = res.pop("http_status"), res.pop("client_ms")
            start, end, free = (trace[k] for k in ("start_ns", "body_ns", "released_ns"))
            active, err = trace["keep_alive"], trace["client_error"]
            require(type(active) is bool and c.timing_value(elapsed), "invalid client trace")
            require(code is None or (type(code) is int and 100 <= code <= 599), "status")
            target = due(req)
            wait = late = None
            if reason:
                require(err == reason and not active and start is end is free is code is None and
                        elapsed == 0, "invalid unsent record")
            else:
                require(type(start) is type(free) is int and free >= start >= max(prev, target), "FIFO clock")
                require(end is None or (type(end) is int and free >= end >= start), "body clock")
                require(elapsed <= ((end if end is not None else free) - start)/NS, "client clock")
                wait = max(prev - target, 0) / NS
                late = (start - max(prev, target)) / NS
                if err is not None:
                    require((err == "client_protocol_failed" and end is not None) or
                            (err in ("client_timeout", "client_transport_failed") and end is None),
                            "invalid attempt")
                if err or not active:
                    reason = "client_not_sent"
            expected = intervals(req, trace, prev, cfg["window_ms"])
            require(all(trace[k] == value for k, value in expected.items()), "interval or plan mismatch")
            if free is not None:
                prev = free
            if err:
                require(row == dict(c.failed(item, cfg["mode"], err, code, elapsed), replay148=trace),
                        "invalid client failure")
                rc = c.CLIENT_FAILURE
            else:
                require(code is not None and end is not None and res.get("pcm_sha256") == item["pcm_sha256"],
                        "missing body or digest")
                c.response(c.line(res), code, item, cfg["mode"])
                if not row["ok"]:
                    rc = max(rc, c.SERVER_FAILURE)
            table[i] = dict(ok=row["ok"], text=row["text"], error=row["error"], http_status=code,
                            attempt=start is not None, closed=start is not None and not active,
                            timeout=err == "client_timeout" or code in (408, 504),
                            connection_queue=wait, dispatch_late=late, wire=(end-start)/NS if end is not None else None,
                            planned_to_body=(end-target)/NS if end is not None else None,
                            **{k: row["timing_ms"][k] for k in c.TIMES})

    windows = defaultdict(list)
    for row, req in zip(table, plan):
        win = due(req) // (cfg["window_ms"] * NS)
        for side in (req["side"], "all"):
            for w in (win, "all"):
                windows[(side, w, "all")].append(row)
                for trigger in ("first", "final"):
                    if req[trigger]:
                        windows[(side, w, trigger)].append(row)
    ids = sorted({due(p)//(cfg["window_ms"]*NS) for p in plan})
    groups = [dict(side=s, window=w, trigger=t, **stats(windows[s, w, t]))
              for s in ("all", 0, 1) for w in ["all", *ids] for t in ("all", "first", "final")]
    return dict(rc=rc, window_ms=cfg["window_ms"], mode=cfg["mode"], ports=cfg["ports"],
                connections=len(streams), groups=groups)


def audit(out, manifest=None, create=False):
    out = Path(out)
    meta, = load_rows(out/RUN)
    plan, replies = load_rows(out/INDEX), load_rows(out/REPLIES)
    if manifest:
        original, _, digest = read_plan(manifest)
        require(original == plan and digest == meta["manifest_sha256"], "manifest mismatch")
    result = summarize(meta, plan, replies)
    result["sha256"] = {k: sha((out / k).read_bytes()) for k in (RUN, INDEX, REPLIES)}
    if create:
        dump(out/SUMMARY, [result])
    require(c.line(result) == (out/SUMMARY).read_bytes(), "summary or evidence mismatch")
    return result


def run(manifest, out, port, mode, port1=None, timeout=120., window_ms=30000, lead_ms=100):
    ports = [port, port if port1 is None else port1]
    require(all(type(p) is int and 1 <= p <= 65535 for p in ports), "port")
    require(type(mode) is str and c.ID.fullmatch(mode), "mode")
    require(c.timing_value(timeout) and 0 < timeout < threading.TIMEOUT_MAX, "timeout")
    require(type(window_ms) is int and window_ms > 0 and type(lead_ms) is int and
            0 <= lead_ms < threading.TIMEOUT_MAX * 1000, "window or lead")
    plan, audio, digest = read_plan(manifest)
    out = Path(out)
    out.mkdir()
    dump(out/INDEX, plan)
    cfg = dict(ports=ports, mode=mode, lead_ms=lead_ms, timeout_s=timeout,
               window_ms=window_ms, manifest_sha256=digest, python=sys.version,
               driver_sha256=sha(Path(__file__).read_bytes()), client_sha256=sha(Path(c.__file__).read_bytes()))
    rows = drive(plan, audio, cfg)
    dump(out/RUN, [cfg])
    dump(out/REPLIES, rows)
    return audit(out, create=True)


def demo(out):
    out = Path(out)
    out.mkdir()
    rows = []
    for n, at in enumerate((0, 20, 50)):
        for side in (0, 1):
            rid = f"s{side}.{n}"
            body = (bytes((1 + side, 0, 255-side, 255)) * (800 * (n+1)))
            (out / (rid+".pcm")).write_bytes(body)
            rows.append(dict(request_id=rid, connection=f"conn{side}", at_ms=at, side=side,
                             first=n == 0, final=n == 2, language="en", path=rid+".pcm", pcm_sha256=sha(body)))
    dump(out/"plan.jsonl", rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    subs = ap.add_subparsers(required=True, dest="action")
    for action in ("demo", "audit", "run"):
        sub = subs.add_parser(action)
        sub.add_argument("--out", required=True, type=Path)
        if action != "demo":
            sub.add_argument("--manifest", type=Path, required=action == "run")
        if action == "run":
            sub.add_argument("--port", type=int, required=True)
            sub.add_argument("--port1", type=int)
            sub.add_argument("--mode", required=True)
            sub.add_argument("--window-ms", type=int, default=30000)
            sub.add_argument("--timeout", type=float, default=120.0)
            sub.add_argument("--lead-ms", type=int, default=100)
    args = vars(ap.parse_args(argv))
    action = args.pop("action")
    try:
        if action == "demo":
            demo(**args)
            return 0
        result = run(**args) if action == "run" else audit(**args)
        print(json.dumps(dict(rc=result["rc"], mode=result["mode"], total=result["groups"][0],
                              summary=sha(c.line(result))), allow_nan=False))
        return result["rc"]
    except c.FAILURES + (KeyError, TypeError, RuntimeError, MemoryError) as exc:
        print("replay148", type(exc).__name__, str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
