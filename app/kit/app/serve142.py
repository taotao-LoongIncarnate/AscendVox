"""Loopback-only ASR adapter. The model, all calls and teardown share the main thread."""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import importlib
import json
import os
from pathlib import Path
import queue
import re
import signal
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

now = time.monotonic_ns
ID = re.compile(r"[A-Za-z0-9._-]{1,96}")
LANG = re.compile("[a-z]{2,3}")
LIMIT = 30 * 16000 * 2

def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf8")

def check(ok, why):
    if not ok:
        raise ValueError(why)

def save(path, data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("xb") as f:
        f.write(encode(data) + b"\n")
    # Each run has an exclusive directory. Readers see the complete record.
    tmp.rename(path)

def config(path):
    root = path.resolve().parent
    cfg = json.loads(path.read_bytes())
    check(type(cfg) is dict and set(cfg) <= {
        "mode", "backend", "backend_sha256", "options", "languages", "max_samples",
        "queue_capacity", "max_connections", "queue_timeout_ms", "idle_timeout_s"
    }, "unknown config field")
    check(type(cfg.get("mode")) is str and ID.fullmatch(cfg["mode"]), "mode")
    langs = cfg.get("languages")
    check(type(langs) is list and langs and all(type(x) is str and LANG.fullmatch(x) for x in langs)
          and len(langs) == len(set(langs)), "languages")
    check(type(cfg.get("options")) is dict, "options")
    if cfg["mode"] in ("B0", "F0", "reference"):
        check(cfg["options"].get("mode") == cfg["mode"], "backend mode mismatch")
    for name, default, high in (("queue_capacity", 8, 1024), ("max_connections", 64, 1024),
                                 ("max_samples", LIMIT//2, LIMIT//2), ("idle_timeout_s", 120, 3600),
                                 ("queue_timeout_ms", 30000, 3600000)):
        value = cfg.setdefault(name, default)
        check(type(value) is int and 1 <= value <= high, name)
    path = (root / cfg["backend"]).resolve(strict=True)
    check(path.is_file() and path.suffix == ".py" and path.stem.isidentifier(), "adapter")
    check(hashlib.sha256(path.read_bytes()).hexdigest() == cfg["backend_sha256"], "adapter digest")
    cfg["backend"] = str(path)
    return cfg

def load(cfg):
    src = Path(cfg["backend"])
    check(src.stem not in sys.modules, "module already loaded")
    sys.path.insert(0, str(src.parent))
    module = importlib.import_module(src.stem)
    check(Path(module.__file__).resolve() == src, "wrong adapter")
    return module.build(dict(cfg["options"]))

def timing(entered, submitted=None, assigned=None, ended=None):
    end = now()
    return dict(queue=((assigned or end)-submitted)/1e6 if submitted else 0.0,
                backend=(ended-assigned)/1e6 if ended and assigned else 0.0,
                server=(end-entered)/1e6)

def checked(result):
    check(type(result) is dict, "wrong result")
    text, tokens, eos = (result[k] for k in ("text","tokens","eos"))
    check(type(text) is str and type(eos) is bool and type(tokens) is list and
          len(tokens) <= 256 and all(type(t) is int and t >= 0 for t in tokens), "bad tokens")
    text.encode("utf8")
    check(not result.get("fallback") and not result.get("error"), "fallback")
    return {"text": text, "tokens": list(tokens), "eos": eos}

class Owner:
    def __init__(self, cfg):
        self.cfg = cfg
        self.lock = threading.Lock()
        self.events = collections.Counter()
        self.tasks = queue.Queue(maxsize=cfg["queue_capacity"])
        self.failed = None
        self.accepting = False
        self.requested = False

    def stats(self):
        with self.lock:
            return dict(self.events)

    def submit(self, pcm, lang, rid):
        with self.lock:
            if not self.accepting or self.requested:
                return 503, "not_ready"
            t = now()
            f = concurrent.futures.Future()
            try:
                self.tasks.put_nowait((t, pcm, lang, f, rid))
            except queue.Full:
                self.events["rejected_full"] += 1
                return 429, "queue_full"
            self.events["accepted"] += 1
        return 0, f

    def work(self, backend, stop_file):
        self.stamps = []
        while True:
            if self.requested or stop_file.is_file():
                with self.lock:
                    self.accepting = False
                if self.tasks.empty():
                    return
            try:
                submitted, pcm, lang, f, rid = self.tasks.get(timeout=0.05)
            except queue.Empty:
                continue
            start = now()
            if self.failed:
                code, reason, value = 503, "owner_failed", {}
            elif start - submitted > self.cfg["queue_timeout_ms"] * 1_000_000:
                code, reason, value = 504, "queue_timeout", {}
            else:
                try:
                    value = checked(backend.transcribe(pcm, lang))
                    code, reason = (200, None) if value["eos"] else (422, "no_eos")
                except Exception as exc:
                    import traceback; traceback.print_exc()
                    # State after a model or contract failure is not reusable.
                    self.failed = type(exc).__name__
                    self.requested = True
                    code, reason, value = 500, "backend_failure", {}
            end = now()
            with self.lock:
                self.events[str(code)] += 1
            if code in (200,422) and getattr(self,"retain_stamps",True):
                self.stamps.append([rid, submitted, start, *backend._engine.host_stages184, end])
            f.set_result((code, reason, value, submitted, start, end))
            self.tasks.task_done()
            del pcm, value, f

class HTTP(ThreadingHTTPServer):
    daemon_threads = False
    block_on_close = True
    request_queue_size = 128
    allow_reuse_address = False

    def __init__(self, owner, port):
        self.owner = owner
        self.slots = threading.BoundedSemaphore(owner.cfg["max_connections"])
        self.clients = {}
        self.clients_lock = threading.Lock()
        self.closing = False
        super().__init__(("127.0.0.1", port), Handler)

    def process_request(self, sock, peer):
        if not self.slots.acquire(blocking=False):
            sock.settimeout(1)
            try:
                sock.sendall(b"HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\nContent-Length: 0\r\n\r\n")
            except OSError:
                pass
            self.shutdown_request(sock)
            with self.owner.lock:
                self.owner.events["connection_limit"] += 1
            return
        # ThreadingMixIn registers threads before start(). A launch failure
        # then leaves an unjoinable thread in its close list. Keep a single
        # socket/handler registry and publish only successfully started pairs.
        try:
            with self.clients_lock:
                worker = None
                try:
                    worker = threading.Thread(target=self.process_request_thread,
                                              args=(sock, peer), daemon=False)
                    self.clients[sock] = worker
                    worker.start()
                except BaseException:
                    if worker is None or worker.ident is None:
                        self.clients.pop(sock, None)
                        self.slots.release()
                    raise
        except BaseException:
            with self.owner.lock:
                self.owner.events["worker_start_failed"] += 1
            raise

    def process_request_thread(self, sock, peer):
        # A start interrupted before assigning an ident can still enter here
        # later. The caller already closed its socket and returned the slot.
        with self.clients_lock:
            if self.clients.get(sock) is not threading.current_thread():
                return
        try:
            super().process_request_thread(sock, peer)
        finally:
            with self.clients_lock:
                self.slots.release()
                del self.clients[sock]

    def server_close(self):
        super().server_close()
        with self.clients_lock:
            handlers = tuple(self.clients.values())
        for worker in handlers:
            worker.join()

    def drain(self):
        self.closing = True
        self.shutdown()
        # Stop idle keep-alive reads without preventing accepted replies from flushing.
        with self.clients_lock:
            for sock in list(self.clients):
                try:
                    sock.shutdown(socket.SHUT_RD)
                except OSError:
                    pass
        self.server_close()

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "ASR"
    sys_version = ""

    def setup(self):
        self.request.settimeout(self.server.owner.cfg["idle_timeout_s"])
        self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        super().setup()

    def log_message(self, *args):
        pass

    def handle_expect_100(self):
        self.send_error(417)
        return False

    def respond(self, status, data, close=False):
        raw = encode(data)
        self.close_connection |= close or self.server.closing
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)
        except OSError:
            self.close_connection = True
            with self.server.owner.lock:
                self.server.owner.events["write_failed"] += 1

    def do_GET(self):
        if self.path != "/healthz" or self.headers.get_all("Content-Length") not in (None, ["0"]) or "Transfer-Encoding" in self.headers:
            return self.respond(400, {"error":"bad_request"}, True)
        o = self.server.owner
        ready = o.accepting and not o.requested
        self.respond(200 if ready else 503, {"ready":ready, "mode":o.cfg["mode"], "pid":os.getpid(), "lane":o.lane,
            "languages":o.cfg["languages"], "max_samples":o.cfg["max_samples"]})

    def do_POST(self):
        entered = now()
        o = self.server.owner
        req = self.headers.get("X-Request-Id", "")
        lang = self.headers.get("X-Language", "")
        out = dict(request_id=req if ID.fullmatch(req) else "", language=lang if LANG.fullmatch(lang) else "",
                   ok=False, text="", tokens=[], eos=False, mode=o.cfg["mode"])
        def reject(code, why):
            self.respond(code, dict(out,error=why,timing_ms=timing(entered)), True)
            sizes = self.headers.get_all("Content-Length", [])
            if len(sizes) != 1 or "Transfer-Encoding" in self.headers or "Expect" in self.headers:
                return
            size = sizes[0]
            if why == "incomplete_body" or not re.fullmatch(r"[0-9]{1,9}", size):
                return
            self.discard_body(min(int(size), 4 * o.cfg["max_samples"]))
        early=self.path=='/v1/transcribe/first' and getattr(o,'first642',False)
        if early and self.request_version!='HTTP/1.1':
            return reject(400,'requires_http_1_1')
        if not early and self.path != "/v1/transcribe":
            return reject(404, "unknown_route")
        if any(len(self.headers.get_all(k, [])) != 1 for k in
               ("Content-Length","Content-Type","X-Request-Id","X-Language")) or any(
               h in self.headers for h in ("Transfer-Encoding","Content-Encoding","Expect")):
            return reject(400,"bad_framing")
        marker = self.headers.get_all("X-First-Preview")
        if marker is not None and (marker != ["1"] or early or not getattr(o, "preview_boost_ms", 0)):
            return reject(400, "invalid_first_preview")
        expected = self.headers.get_all("X-Model-Id")
        if expected is not None:
            if len(expected) != 1 or not ID.fullmatch(expected[0]):
                return reject(400, "bad_model_id")
            model = o.cfg.get("options", {}).get("model")
            if expected[0] != model:
                return reject(409, "model_identity_mismatch")
            out["model_id"] = model
        if not out["request_id"] or lang not in o.cfg["languages"]:
            return reject(400, "bad_identity_or_language")
        if self.headers["Content-Type"].lower() != "application/octet-stream":
            return reject(415,"pcm16_required")
        size = self.headers["Content-Length"]
        if not re.fullmatch(r"[1-9][0-9]{0,8}", size) or int(size) % 2:
            return reject(400,"bad_pcm_size")
        if int(size)>o.cfg["max_samples"]*2:
            return reject(413, "audio_too_long")
        return self.post_body(int(size),lang,req,marker,early,entered,out,reject)

    def discard_body(self, left):
        limit = now() + 500_000_000
        try:
            while left > 0:
                remaining = (limit - now()) / 1e9
                if remaining <= 0:
                    break
                self.connection.settimeout(remaining)
                part = self.rfile.read1(min(left, 65536))
                if not part:
                    break
                left -= len(part)
        except OSError:
            pass

    def post_body(self, size, lang, req, marker, early, entered, out, reject):
        o = self.server.owner
        pcm = self.rfile.read(size)
        if len(pcm)!=size:
            return reject(400,"incomplete_body")
        out["pcm_sha256"] = hashlib.sha256(pcm).hexdigest()
        if marker:
            code, result = o.submit(pcm, lang, req, first_preview=True)
        else:
            code, result = o.submit(pcm, lang, req, True) if early else o.submit(pcm, lang, req)
        if code:
            return self.respond(code, dict(out,error=result,timing_ms=timing(entered)))
        if early:return result.write(self,out,entered,sys.modules[__name__])
        return self.post_result(result,out,entered)

    def post_result(self, result, out, entered):
        code, reason, value, sub, start, end = result.result()
        out.update(value, ok=code==200, error=reason, timing_ms=timing(entered,sub,start,end))
        self.respond(code, out)

def serve(path, run, port):
    began = now()
    path, run = path.resolve(), run.resolve()
    cfg = config(path)
    run.mkdir(exist_ok=False)
    o = Owner(cfg)
    signal.signal(signal.SIGTERM, lambda *_: setattr(o,"requested",True))
    signal.signal(signal.SIGINT, lambda *_: setattr(o,"requested",True))
    backend = http = listener = None
    meta = dict(pid=os.getpid(), mode=cfg["mode"], backend_sha256=cfg["backend_sha256"],
                config_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    try:
        backend = load(cfg)
        advertised = getattr(backend,"metadata",{})
        check(isinstance(advertised,dict),"metadata type")
        if "mode" in advertised:
            check(advertised["mode"]==cfg["mode"], "declared backend mode mismatch")
        if "languages" in advertised:
            check(set(cfg["languages"])<=set(advertised["languages"]), "unsupported language in config")
        if "max_samples" in advertised:
            check(cfg["max_samples"]<=advertised["max_samples"], "invalid sample limit")
        http = HTTP(o, port)
        o.accepting = True
        listener = threading.Thread(target=http.serve_forever, args=(0.05,), name="loopback")
        save(run/"ready.json", dict(meta, port=http.server_port, ready_ms=(now()-began)/1e6,
                                    metadata=advertised))
        listener.start()
        o.work(backend, run/"STOP")
    except BaseException as exc:
        o.failed = type(exc).__name__
        raise
    finally:
        o.accepting = False
        if http is not None:
            if listener is not None and listener.is_alive():
                http.drain()
                listener.join()
            else:
                http.server_close()
        try:
            if backend is not None:
                backend.close()
                Path("stamps184.json").write_text(json.dumps(getattr(o,"stamps",[])))
        except BaseException as exc:
            o.failed = type(exc).__name__
            raise
        finally:
            save(run/"exit.json", dict(meta, failure=o.failed, counts=o.stats(), elapsed_ms=(now()-began)/1e6))
    return 1 if o.failed else 0

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    raise SystemExit(serve(args.config, args.run, args.port))

