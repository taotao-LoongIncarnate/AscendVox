"""Saturate a private pair of eager HTTP listeners against a paused CPU fixture.

No model, device, service address or external corpus. Each request has
synthetic PCM. Timings describe the mock and the host's scheduling only.
"""
import argparse
from collections import Counter
from contextlib import ExitStack, closing
import hashlib
import http.client
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time

import replay_online as replay
from model_shape import decode, identity, require
from serving.eager import Owner

sys.path.insert(0, str(replay.APP / "kit/app"))
import serve142 as web


def resources():
    try:
        rss = int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        return dict(rss_bytes=rss, open_fds=len(os.listdir("/proc/self/fd")))
    except (OSError, IndexError, ValueError):
        return {}


class Backend:
    """Only the first row in each round blocks. Other rows echo their input."""

    def __init__(self, guard, prefetch):
        self.guard = guard
        self.eager_frontend = "prefetch" if prefetch else "full"
        self.entered = threading.Event()
        self.release = threading.Event()
        self.calls = self.prepared_rows = 0
        self.widths = Counter()
        self.decoded = []

    def arm(self):
        self.entered.clear()
        self.release.clear()
        self.decoded.clear()

    @staticmethod
    def make_cpu_preparer():
        return tuple

    def transcribe_prepared(self, rows, pcm):
        require(all(row is source for (row, _), source in zip(rows, pcm, strict=True)),
                "stale CPU work reached a replacement")
        self.prepared_rows += len(rows)
        return self.transcribe_batch(rows)

    def transcribe(self, pcm, lang):
        return self.transcribe_batch([(pcm, lang)])[0]

    def transcribe_batch(self, rows):
        tokens = [pcm[0] for pcm, _ in rows]
        if 1 in tokens:
            require(tokens == [1], "blocking row must run alone")
            self.entered.set()
            require(self.release.wait(3*self.guard), "controller did not release mock")
        self.decoded.extend(tokens)
        self.calls += len(rows)
        self.widths[len(rows)] += 1
        return [dict(text=str(token), tokens=[token], eos=token != 99) for token in tokens]


class Client:
    def __init__(self, listener, side, guard, ready, report):
        self.conn = http.client.HTTPConnection(*listener.server_address, timeout=guard)
        self.side, self.ready, self.report = side, ready, report
        self.sock = self.pending = None

    def close(self):
        self.conn.close()

    def read(self, status):
        response = self.conn.getresponse()
        raw = response.read()
        require(response.status == status and not response.will_close and self.conn.sock is not None,
                f"expected reusable HTTP {status}, received {response.status}")
        if self.sock is None:
            self.sock = self.conn.sock
        require(self.conn.sock is self.sock, "client reconnected")
        return raw

    def health(self, active=True):
        self.conn.request("GET", "/healthz")
        body = decode(self.read(200 if active else 503))
        require(body["mode"] == "eager" and body["pid"] == os.getpid() and body["ready"] is active,
                "different owner or health")

    def send(self, rid, token):
        require(self.pending is None, "overlapping requests on one connection")
        pcm = bytes((token, 0)) * 32
        target = (0, rid, "en", len(pcm)//2, hashlib.sha256(pcm).hexdigest())
        self.pending = (rid, token, target, time.monotonic_ns())
        self.conn.request("POST", "/v1/transcribe", pcm,
                          {"X-Request-Id": rid, "X-Language": "en", "Content-Type": "application/octet-stream"})
        self.report["sent"] += 1

    def receive(self, status):
        rid, token, target, start = self.pending
        raw = self.read(status)
        elapsed = (time.monotonic_ns() - start) / 1e6
        if status == 200:
            key, timing = replay.verify_reply(raw, self.ready, rid, target, elapsed)
            require(key == identity([[token], str(token)]), "mismatched reply")
        else:
            timing = replay.verify_failure(raw, self.ready, rid, target, status, elapsed)
            if status == 422:
                body = decode(raw)
                require(body["tokens"] == [99] and body["text"] == "99", "wrong non-EOS row")
        self.report["listeners"][self.side][str(status)] += 1
        self.pending = None
        return timing

    def check(self, rid, token, status):
        self.send(rid, token)
        return self.receive(status)


def snapshot(owner, expected, guard):
    with owner.gate:
        require(owner.gate.wait_for(lambda: len(owner.queue) == expected, guard),
                "load generator did not fill the queue in time")
        return [row.pcm[0] for row in owner.queue]


def cycle(index, owner, model, clients, report):
    anchor, rows, probes = clients[index % 2], clients[2:-2], clients[-2:]
    model.arm()
    anchor.send("busy", 1)
    require(model.entered.wait(model.guard), "mock did not start")
    for i, c in enumerate(rows):
        c.send(f"q-{i}", i+2)
    snapshot(owner, len(rows), model.guard)
    # Duplicate IDs and full capacity must be distinguished on both ports.
    probes[1-index % 2].check("busy", 98, 409)
    probes[index % 2].check(f"q-{1-index % 2}", 98, 409)
    for probe in probes:
        probe.check("full", 98, 429)
    latencies = [c.receive(504)["queue"] for c in rows]
    with owner.gate:
        require(not owner.queue and list(owner.active) == ["busy"] and not model.release.is_set(),
                "expired rows retained, or assigned model row lost")
    # Reuse each expired ID on the opposite port with different bytes.
    for i, c in enumerate(rows):
        c.send(f"q-{i ^ 1}", i+40)
    fifo = snapshot(owner, len(rows), model.guard)
    start = time.monotonic_ns()
    model.release.set()
    anchor.receive(200)
    for c in rows:
        c.receive(200)
    probes[index % 2].check("no-eos", 99, 422)
    for i, probe in enumerate(probes):
        probe.check("healthy", 90+i, 200)
    recovered = (time.monotonic_ns()-start)/1e6
    require(model.decoded == [1, *fifo, 99, 90, 91] and owner.clean(),
            "FIFO order, recovery or accounting failed")
    require(all(c.sock is c.conn.sock for c in clients), "connection changed")
    report["completed_cycles"] = index + 1
    return max(latencies) - owner.cfg["queue_timeout_ms"], recovered


def stop(owner, model, clients):
    model.arm()
    clients[0].send("busy", 1)
    require(model.entered.wait(model.guard), "final row did not start")
    for i in (0, 1):
        clients[i+2].send(f"drain-{i}", 80+i)
    fifo = snapshot(owner, 2, model.guard)
    start = time.monotonic_ns()
    owner.stop_file.touch(exist_ok=False)
    for probe in clients[-2:]:
        probe.health(False)
        probe.check("closed", 98, 503)
    model.release.set()
    for i in (0, 2, 3):
        clients[i].receive(200)
    require(model.decoded == [1, *fifo], "STOP lost accepted work")
    return start


def serve(owner, model, listeners, status, report):
    with ExitStack() as stack:
        for _ in range(2):
            listener = web.HTTP(owner, 0)
            stack.callback(listener.server_close)
            thread = threading.Thread(target=listener.serve_forever, args=(.02,))
            thread.start()
            stack.callback(thread.join)
            stack.callback(listener.drain)
            listeners.append(listener)
        stack.callback(owner.close)
        if status.prefetch:
            owner.start_prefetch(model)
        owner.accepting = True
        worker = threading.Thread(target=owner.work, args=(model,))
        worker.start()
        try:
            ready = dict(mode="eager", queue_timeout_ms=status.queue_timeout_ms,
                         execution_plan=dict(max_tokens=1), bound_model=dict(projection=256))
            clients = []
            for i in range(owner.cfg["queue_capacity"] + 4):
                side = i % 2
                client = stack.enter_context(closing(Client(listeners[side], side, model.guard, ready, report)))
                client.health()
                clients.append(client)
            resources_at_start = report["loaded"] = resources()
            report["sampled_peak"] = dict(resources_at_start)
            delays, recovery = [], []
            for i in range(status.cycles):
                extra, elapsed = cycle(i, owner, model, clients, report)
                delays.append(extra)
                recovery.append(elapsed)
                for listener in listeners:
                    with listener.clients_lock:
                        require(len(listener.clients) == len(clients)//2, "live handler count changed")
                sample = report["last"] = resources()
                for key, value in sample.items():
                    report["sampled_peak"][key] = max(value, report["sampled_peak"].get(key, 0))
                if status.progress and (i+1) % status.progress == 0:
                    print(json.dumps(dict(completed=i+1, **sample)), file=sys.stderr, flush=True)
            report.update(max_queue_overshoot_ms=max(delays), worst_expiry_lag_ms=replay.distribution(delays),
                          recovery_ms=replay.distribution(recovery))
            start = stop(owner, model, clients)
        finally:
            owner.request_stop()
            model.release.set()
            worker.join(model.guard)
            require(not worker.is_alive(), "owner did not stop")
    report["stop_to_close_ms"] = (time.monotonic_ns()-start)/1e6


def run(args, report):
    require(1 <= args.cycles <= 10000 and 1 <= args.batch_size <= replay.MAX_ONLINE
            and 100 <= args.queue_timeout_ms <= 30000 and args.progress >= 0, "invalid run controls")
    with tempfile.TemporaryDirectory() as tmp:
        owner = Owner(web, ["en"], Path(tmp)/"STOP", batch_size=args.batch_size)
        n = owner.cfg["queue_capacity"]
        require(n == 20, "fixture expects a 20-row queue")
        # Only this private fixture uses a shortened queue interval.
        production = owner.cfg["queue_timeout_ms"]
        owner.cfg["queue_timeout_ms"] = args.queue_timeout_ms
        model = Backend(args.queue_timeout_ms / 1000 + 10, args.prefetch)
        expected = {"200": 23*args.cycles + 3, "409": 2*args.cycles, "422": args.cycles,
                    "429": 2*args.cycles, "504": n*args.cycles, "503": 2}
        report.update(planned=sum(expected.values()), expected=expected, sent=0, completed_cycles=0,
                      production_queue_timeout_ms=production, queue_capacity=n, clients=n+4,
                      listeners=[Counter(), Counter()], before=resources())
        listeners = []
        try:
            serve(owner, model, listeners, args, report)
        finally:
            report.update(counts=owner.stats(), physical_widths=dict(model.widths), after=resources())
        owner.verify_backend(model)
        if report["before"] and report["after"]:
            require(report["before"]["open_fds"] == report["after"]["open_fds"], "open descriptor leak")
        for listener in listeners:
            for _ in range(owner.cfg["max_connections"]):
                require(listener.slots.acquire(blocking=False), "unreleased connection slot")
            require(not listener.slots.acquire(blocking=False), "connection slot returned twice")
            for _ in range(owner.cfg["max_connections"]):
                listener.slots.release()
        counts = owner.stats()
        require(owner.clean() and all(not listener.clients for listener in listeners)
                and report["planned"] == report["sent"] and sum(report["listeners"], Counter()) == expected
                and all(set(part) >= {"200", "409", "429", "503", "504"} for part in report["listeners"])
                and counts.get("peak_queue") == n and counts.get("rejected_full") == expected["429"]
                and counts.get("duplicate_active_id") == expected["409"]
                and all(counts.get(str(code)) == expected[str(code)] for code in (200, 422, 504))
                and counts.get("accepted") == 44*args.cycles + 3 and not counts.get("write_failed")
                and not counts.get("connection_limit") and not counts.get("worker_start_failed")
                and (not args.prefetch or counts.get("prefetch_discarded") == args.cycles),
                "lost responses or inconsistent terminal counters")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--cycles", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--queue-timeout-ms", type=int, default=1000, help="fixture only, 100..30000")
    parser.add_argument("--prefetch", action="store_true")
    parser.add_argument("--progress", type=int, default=0, help="emit a resource sample every N cycles to stderr")
    args = parser.parse_args(argv)
    report = dict(ok=False, mode="synthetic_cpu_loopback", **vars(args))
    started = time.monotonic_ns()
    try:
        report["sources"] = {k: replay.digest(Path(sys.modules[k].__file__)) for k in
                             ("serving.eager", "serving.prefetch", "serve142", "replay_online")}
        report["sources"]["tool"] = replay.digest(Path(__file__))
        run(args, report)
    except Exception as exc:
        report.update(failure=type(exc).__name__, reason=str(exc))
    else:
        report["ok"] = True
    report["elapsed_s"] = (time.monotonic_ns()-started) / 1e9
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
