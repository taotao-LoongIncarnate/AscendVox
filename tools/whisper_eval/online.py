"""Loopback-only Python model service driven by the registered replay client.

Each arm has its own interpreter. Keep the service process separate so that
the GIL and decoder cannot accidentally serialize the arrival generator.
"""
from contextlib import ExitStack, closing
from hashlib import sha256
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import sys
import threading
import time
from types import SimpleNamespace

from benchmarks.replay import cuts
from models.whisper.shape import canonical, decode, digest, emit, identity, load, require
from .plan import inputs, read_clip, resolve_events


class Server(ThreadingHTTPServer):
    request_queue_size = 512
    daemon_threads = False
    allow_reuse_address = False


def serve(infer, request, output):
    origin = infer.plan["origin"]
    owner = dict(model_id=origin["model_id"], run_id=request["run_id"], plan_id=request["plan_id"])
    lock = threading.Lock()
    active = finished = 0

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True
        timeout = 35

        def log_message(self, *args):
            pass

        def reply(self, status, data):
            raw = canonical(data)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path != "/readyz":
                self.send_error(404)
                return
            with lock:
                status = dict(owner, active=active, completed=finished)
            self.reply(200, status)

        def do_POST(self):
            nonlocal active, finished
            h = self.headers
            try:
                size = int(h["Content-Length"])
                lang, interim = h["X-Language"], h["X-Interim"]
                rid = h["X-Request-Id"]
                require(self.path == "/v1/transcribe" and h["X-Model-Id"] == owner["model_id"]
                        and h["Content-Type"] == "application/octet-stream" and not h.get("Transfer-Encoding")
                        and lang in origin["prompts"] and interim in ("0", "1") and rid and len(rid) < 128
                        and 0 < size <= 128000 and not size % 2, "unexpected request")
                raw = self.rfile.read(size)
                require(len(raw) == size, "short request")
            except (TypeError, ValueError, OSError):
                self.close_connection = True
                self.reply(400, {})
                return
            with lock:
                active += 1
            try:
                result = infer(raw, lang)
                if interim == "1" and result["error"] == "empty":
                    result = dict(error=None, text="", tokens=[])
            except Exception as exc:
                result = dict(error=type(exc).__name__)
            finally:
                with lock:
                    active -= 1
                    finished += 1
            self.reply(200 if result["error"] is None else 422, dict(
                owner, request_id=rid, language=lang, final=interim == "0", port=self.server.server_port,
                pcm_sha256=sha256(raw).hexdigest(), **result))

    with ExitStack() as stack:
        ports = []
        for _ in range(2):
            server = stack.enter_context(Server(("127.0.0.1", 0), Handler))
            ports.append(server.server_port)
            thread = threading.Thread(target=server.serve_forever, args=(.05,), daemon=True)
            thread.start()
            stack.callback(thread.join)
            stack.callback(server.shutdown)
        ready = time.monotonic_ns()
        emit(output / "listener.tmp", dict(owner, ports=ports))
        (output / "listener.tmp").rename(output / "listener.json")
        sys.stdin.buffer.read(1)  # EOF after replay, including on parent exit.
    return dict(ready_ns=ready, active=active, completed=finished)


def verify_owner(conn, bound, ports):
    conn.request("GET", "/readyz")
    response = conn.getresponse()
    info = decode(response.read(4096))
    require(response.status == 200 and info["active"] == 0 and
            all(info[k] == v for k, v in bound.owner.items()), "different service or not drained")
    return info["completed"]


def verify_reply(msg, rid, port, lang, h, final, draft, bound):
    ids = msg["tokens"]
    require(all(msg[k] == v for k, v in bound.owner.items())
            and msg["request_id"] == rid and msg["port"] == port and msg["language"] == lang
            and msg["pcm_sha256"] == h and msg["final"] is final and msg["error"] is None and not draft
            and isinstance(msg["text"], str) and isinstance(ids, list) and len(ids) < 256
            and all(type(i) is int and 0 <= i < bound.vocab and i not in bound.denied for i in ids)
            and (not final or (msg["text"].strip() and ids)), "invalid Python service response")
    return ids


def drive(plan, request, manifest, process, deadline, output):
    import performance_check as pc

    events = resolve_events(plan)
    pool = []
    for expected, item in zip(plan["clips"], inputs(manifest), strict=True):
        row, pcm = read_clip(item)
        require(row == expected, "different online manifest")
        payload = {}
        for n in cuts(row["samples"]):
            prefix = pcm[:2*n]
            payload[n] = (prefix, sha256(prefix).hexdigest())
        pool.append((row["request_id"], row["language"], row["samples"], payload))
    marker = output / "listener.json"
    while not marker.exists():
        require(time.monotonic() < deadline and process.poll() is None, "worker failed to start")
        time.sleep(.05)
    owner = load(marker)
    ports = owner.pop("ports")
    origin = plan["origin"]
    require(owner == dict(model_id=origin["model_id"], run_id=request["run_id"], plan_id=plan["plan_id"])
            and len(ports) == len(set(ports)) == 2, "wrong listener")
    bound = SimpleNamespace(key=origin["model_id"], owner=owner, vocab=origin["vocab"],
                            denied=set(origin["suppress"]) | {origin["eos"]})
    w = plan["workload"]
    from inspect import signature
    kwargs = {}
    controls = signature(pc.replay).parameters
    require("verify_owner" in controls, "update the registered replay client before using SDK replay")
    if "driver" in controls:
        kwargs["driver"] = w["driver"]
    else:
        require(w["driver"] == "threads", "replay client lacks the requested driver")
    rows = pc.replay(events, pool, bound, ports, w["lanes"], 0, verify_owner=verify_owner,
                     verify_reply=verify_reply, drafts=False, **kwargs)
    check = "ok"
    try:
        for port in ports:
            with closing(HTTPConnection("127.0.0.1", port, timeout=30)) as conn:
                if verify_owner(conn, bound, ports) != len(events):
                    check = "count_changed"
    except (OSError, ValueError, TypeError, KeyError) as exc:
        check = "failed_" + type(exc).__name__
    trace = pc.write_events(output / "events.jsonl", events, rows, pool, {})
    # Only the scoring process sees the references. Persist local hypotheses
    # after the timed run so that a reviewer can score them independently.
    with (output / "finals.jsonl").open("xb") as stream:
        for i, (event, row) in enumerate(zip(events, rows, strict=True)):
            if event[-1] and not row[2]:
                stream.write(canonical(dict(i=i, text=row[3][0], tokens=row[3][1])) + b"\n")
    result = pc.metrics(events, rows, pool, w["seconds"], {}, {})
    result.update(w, **owner, inputs_sha256=identity([(lang, n, p[n][1]) for _, lang, n, p in pool]),
                  trace_sha256=trace, finals_sha256=digest(output / "finals.jsonl"),
                  owner_check=check, simulation=False, device_verified=False)
    result["timing_pass"] = result["timing_pass"] and check == "ok"
    emit(output / "replay.json", result)
