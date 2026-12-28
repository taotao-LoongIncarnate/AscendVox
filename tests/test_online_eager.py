"""Deterministic eager batching and real loopback lifecycle. No model or NPU."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, redirect_stdout
import hashlib
import http.client
import io
import json
from pathlib import Path
import signal
import socket
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    index = sys.argv.index("--stage")
    ROOT = Path(sys.argv[index + 1]).resolve(strict=True)
    del sys.argv[index:index+2]
APP = ROOT / "app"
sys.path[:0] = [str(APP if (APP / "core").is_dir() else ROOT), str(APP), str(APP / "kit/app")]
import serve142 as web
from eager_backend import One
from serving.eager import Owner, online

# Guards against a deadlocked test. Queue expiry uses explicit nanosecond clocks.
WATCHDOG = 5


def request(i):
    return bytes([i, 0]) * (1 + i), "fr" if i % 2 else "en"


def result(pcm, lang):
    return dict(tokens=[pcm[0]], eos=pcm[0] != 7, text=f"{lang} {pcm[0]}")


class Backend:
    def __init__(self):
        self.calls = 0
        self.singles = []
        self.batches = []
        self.threads = []

    def transcribe(self, pcm, lang):
        self.singles.append((pcm, lang))
        self.threads.append(threading.get_ident())
        self.calls += 1
        return result(pcm, lang)

    def transcribe_batch(self, requests):
        self.batches.append(requests)
        self.threads.append(threading.get_ident())
        self.calls += len(requests)
        return [result(*r) for r in requests]


class TestEager(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name)
        self.ctx = SimpleNamespace(run=self.run_dir, key="unit", plan={"languages": ["en", "fr"]},
                                   evidence=lambda: {"execution_plan": {"path": "eager"}})
        self.stop = self.run_dir / "STOP"
        self.backend = Backend()

    def owner(self, width=1, api=web):
        server = Owner(api, self.ctx.plan["languages"], self.stop, batch_size=width)
        server.accepting = True
        return server

    def submit(self, server, i):
        status, future = server.submit(*request(i), str(i))
        self.assertEqual(status, 0)
        return future

    def exit_report(self):
        return json.loads((self.run_dir / "exit.json").read_bytes())

    def test_http_start_failure_releases_the_only_slot_before_another_connection(self):
        owner = self.owner()
        owner.cfg["max_connections"] = 1
        with web.HTTP(owner, 0) as listener:
            listener.timeout = WATCHDOG
            errors = []
            listener.handle_error = lambda *_: errors.append(sys.exception())
            for failure in (RuntimeError("can't start new thread"), KeyboardInterrupt(), SystemExit()):
                with self.subTest(error=type(failure).__name__), \
                        socket.create_connection(listener.server_address, timeout=WATCHDOG) as sock, \
                        patch.object(threading.Thread, "start", side_effect=failure):
                    if isinstance(failure, Exception):
                        listener.handle_request()
                        self.assertIs(errors.pop(), failure)
                    else:
                        with self.assertRaises(type(failure)) as raised:
                            listener.handle_request()
                        self.assertIs(raised.exception, failure)
                    self.assertEqual(sock.recv(1), b"")
                    self.assertFalse(listener.clients)
                    self.assertTrue(listener.slots.acquire(False))
                    listener.slots.release()
            with closing(http.client.HTTPConnection(*listener.server_address, timeout=WATCHDOG)) as client:
                client.request("GET", "/healthz", headers={"Connection": "close"})
                listener.handle_request()
                with client.getresponse() as response:
                    self.assertEqual(response.status, 200)
                    self.assertTrue(json.loads(response.read())["ready"])
        self.assertFalse(listener.clients)
        self.assertEqual(owner.stats(), {"worker_start_failed": 3})

    def test_http_constructor_failure_is_visible_and_close_is_safe(self):
        owner = self.owner()
        owner.cfg["max_connections"] = 1
        failure = RuntimeError("thread construction")
        with web.HTTP(owner, 0) as listener:
            with socket.create_connection(listener.server_address, timeout=WATCHDOG):
                sock, peer = listener.get_request()
                with closing(sock), patch.object(threading, "Thread", side_effect=failure):
                    with self.assertRaises(RuntimeError) as raised:
                        listener.process_request(sock, peer)
                    self.assertIs(raised.exception, failure)
            self.assertFalse(listener.clients)
            self.assertTrue(listener.slots.acquire(False))
            listener.slots.release()
        self.assertEqual(owner.stats(), {"worker_start_failed": 1})

    def test_http_close_after_last_handler_failed_to_start(self):
        owner = self.owner()
        with web.HTTP(owner, 0) as listener:
            listener.timeout = WATCHDOG
            listener.handle_error = lambda *_: None
            with socket.create_connection(listener.server_address, timeout=WATCHDOG), \
                    patch.object(threading.Thread, "start", side_effect=RuntimeError()):
                listener.handle_request()
        self.assertFalse(listener.clients)
        self.assertEqual(owner.stats(), {"worker_start_failed": 1})

    def test_http_interrupted_after_start_keeps_slot_until_handler_finishes(self):
        owner = self.owner()
        owner.cfg["max_connections"] = 1
        release = threading.Event()
        started = threading.Thread.start
        failure = KeyboardInterrupt()

        def interrupt(worker):
            started(worker)
            raise failure

        with web.HTTP(owner, 0) as listener:
            listener.finish_request = lambda *_: release.wait(WATCHDOG)
            with socket.create_connection(listener.server_address, timeout=WATCHDOG):
                sock, peer = listener.get_request()
                try:
                    with patch.object(threading.Thread, "start", interrupt), self.assertRaises(KeyboardInterrupt) as raised:
                        listener.process_request(sock, peer)
                    self.assertIs(raised.exception, failure)
                    self.assertIn(sock, listener.clients)
                    self.assertFalse(listener.slots.acquire(False))
                finally:
                    release.set()
        self.assertFalse(listener.clients)
        self.assertTrue(listener.slots.acquire(False))
        self.assertFalse(listener.slots.acquire(False))
        listener.slots.release()
        self.assertEqual(owner.stats(), {"worker_start_failed": 1})

    def test_http_late_thread_cannot_use_a_reclaimed_socket_or_return_its_slot(self):
        owner = self.owner()
        owner.cfg["max_connections"] = 1
        deferred, handled, errors = [], [], []

        def interrupt(worker):
            deferred.append(worker)
            raise KeyboardInterrupt()

        with web.HTTP(owner, 0) as listener:
            listener.timeout = WATCHDOG
            listener.finish_request = lambda *_: handled.append(True)
            with socket.create_connection(listener.server_address, timeout=WATCHDOG), \
                    patch.object(threading.Thread, "start", interrupt), self.assertRaises(KeyboardInterrupt):
                listener.handle_request()
            self.assertTrue(listener.slots.acquire(False))
            listener.slots.release()
            with patch.object(threading, "excepthook", errors.append):
                deferred[0].start()
                deferred[0].join(WATCHDOG)
            self.assertFalse(deferred[0].is_alive())
            self.assertFalse(handled)
            self.assertFalse(errors)
            self.assertFalse(listener.clients)
        self.assertEqual(owner.stats(), {"worker_start_failed": 1})

    def test_width_default_and_unresolved_plan(self):
        for width in [0, 21, -1, 1.0, False, True, "auto", None]:
            with self.assertRaises(ValueError):
                self.owner(width)
        server = self.owner()
        pending = [self.submit(server, i) for i in range(3)]
        server.request_stop()
        server.work(self.backend)
        self.assertTrue(server.clean())
        self.assertEqual([f.result(0)[0] for f in pending], [200, 200, 200])
        self.assertEqual(self.backend.singles, [request(i) for i in range(3)])
        self.assertEqual(self.backend.batches, [])
        self.assertEqual(server.stats()["batch_1"], 3)

    def test_legacy_response_contract_at_width_one(self):
        server = self.owner()
        baseline = web.Owner(server.cfg)
        baseline.retain_stamps = False
        baseline.accepting = True
        responses = []
        for worker in (baseline, server):
            pending = [self.submit(worker, i) for i in [5, 7, 2]]
            self.stop.touch()
            if worker is baseline:
                worker.work(Backend(), self.stop)
            else:
                worker.work(self.backend)
            self.stop.unlink()
            responses.append([f.result(0)[:3] for f in pending])
        self.assertEqual(responses[0], responses[1])

    def test_fill_drain_interleaved_languages_mixed_eos_and_tail(self):
        server = self.owner(2)
        order = [9, 2, 7, 4, 1]
        pending = [self.submit(server, i) for i in order]
        self.assertFalse(pending[0].cancel())
        self.stop.touch()
        self.assertEqual(server.submit(*request(3), "other"), (503, "not_ready"))
        server.work(self.backend)
        self.assertTrue(server.clean())
        self.assertEqual(self.backend.batches,
                         [[request(i) for i in order[k:k+2]] for k in range(0, len(order), 2)])
        self.assertEqual(self.backend.singles, [])
        for i, future in zip(order, pending):
            status, reason, value, start, assigned, ended = future.result(0)
            self.assertEqual(status, 422 if i == 7 else 200)
            self.assertEqual(reason, "no_eos" if i == 7 else None)
            self.assertEqual(value, result(*request(i)))
            self.assertLessEqual(start, assigned)
            self.assertLessEqual(assigned, ended)
        self.assertEqual(server.stats(), dict(accepted=5, peak_queue=5, batches=3, batch_1=1,
                                              batch_2=2, backend_rows=5, **{"200": 4, "422": 1}))

    def test_capacity_and_duplicate_across_active_lifetime(self):
        server = self.owner(20)
        pending = [self.submit(server, i) for i in range(20)]
        self.assertEqual(server.submit(*request(1), "0"), (409, "duplicate_active_id"))
        self.assertEqual(server.submit(*request(1), "new"), (429, "queue_full"))
        server.request_stop()
        server.work(self.backend)
        self.assertEqual(server.stats()["batch_20"], 1)
        self.assertEqual(server.stats()["rejected_full"], 1)
        self.assertEqual(server.stats()["duplicate_active_id"], 1)
        self.assertTrue(all(f.done() for f in pending))
        self.assertTrue(server.clean())

    def test_wider_waiting_queue_remains_bounded_without_enlarging_device_batches(self):
        for bad in (True, 19, 65, 32.0, "32", None):
            with self.subTest(capacity=bad), self.assertRaises(ValueError):
                Owner(web, ["en"], self.stop, queue_capacity=bad)
        with self.assertRaises(ValueError):
            Owner(web, ["en"], self.stop, batch_size=21, queue_capacity=64)
        server = Owner(web, self.ctx.plan["languages"], self.stop, batch_size=8, queue_capacity=33)
        server.accepting = True
        pending = [self.submit(server, i) for i in range(33)]
        self.assertEqual(server.submit(*request(1), "1"), (409, "duplicate_active_id"))
        self.assertEqual(server.submit(*request(1), "new"), (429, "queue_full"))
        server.request_stop()
        server.work(self.backend)
        self.assertEqual([item for batch in self.backend.batches for item in batch],
                         [request(i) for i in range(33)])
        self.assertEqual([len(batch) for batch in self.backend.batches], [8, 8, 8, 8, 1])
        self.assertEqual(server.stats()["peak_queue"], 33)
        self.assertEqual([f.result(0)[0] for f in pending], [422 if i == 7 else 200 for i in range(33)])
        self.assertTrue(server.clean())

    def test_coalescing_budget_uses_first_arrival_in_ns_and_honors_drain(self):
        now = [500_000_000_000_003]
        api = SimpleNamespace(now=lambda: now[0], checked=web.checked)
        server = Owner(api, ["en","fr"], self.stop, batch_size=4, wait_ms=3)
        server.accepting = True
        rows = [self.submit(server, 1)]
        now[0] += 750_000
        waits = []

        def wake(seconds):
            waits.append(seconds)
            if len(waits) == 1:
                now[0] += 1_000_000
                rows.append(self.submit(server, 2))
            else:
                now[0] += 1_250_000
                server.request_stop()

        with patch.object(server.gate, "wait", side_effect=wake):
            server.work(self.backend)
        self.assertEqual(waits, [.00225, .00125])
        self.assertEqual(self.backend.batches, [[request(1), request(2)]])
        self.assertEqual([f.result(0)[4] for f in rows], [now[0]]*2)
        stats = server.stats()
        self.assertEqual((stats["fill_attempts"],stats["fill_waits"],stats["fill_ns"]),(1,2,2_250_000))
        self.assertTrue(server.clean())

    def test_fill_assignment_never_reuses_expired_request_or_waits_during_stop(self):
        now = [0]
        api = SimpleNamespace(now=lambda: now[0], checked=web.checked)
        for bad in (True, 1., -1, 21):
            with self.assertRaises(ValueError):
                Owner(api, ["en"], self.stop, batch_size=4, wait_ms=bad)
        server = Owner(api, ["en","fr"], self.stop, batch_size=2, wait_ms=5)
        server.accepting = True
        rows = [self.submit(server, 1)]
        def arrive(seconds):
            self.assertEqual(seconds,.005)
            now[0] = 30_000_000_000
            rows.append(self.submit(server, 2))
            server.request_stop()
        with patch.object(server.gate, "wait", side_effect=arrive) as wait:
            server.work(self.backend)
            self.assertEqual(wait.call_count,1)
        self.assertEqual([f.result(0)[0] for f in rows],[504,200])
        self.assertEqual(self.backend.batches, [[request(2)]])
        self.assertTrue(server.clean())

    def test_wait_ends_as_soon_as_full_and_old_head_never_gets_a_second_budget(self):
        now = [0]
        api = SimpleNamespace(now=lambda: now[0], checked=web.checked)
        server = Owner(api, ["en","fr"], self.stop, batch_size=2, wait_ms=4)
        server.accepting = True
        self.submit(server, 1)
        def fill(seconds):
            self.assertEqual(seconds,.004)
            now[0] += 100
            self.submit(server,2)
            self.submit(server,3)
        def run(batch):
            self.backend.batches.append(batch)
            now[0] += 10_000_000
            if len(self.backend.batches)==2:
                server.request_stop()
            return [result(*item) for item in batch]
        with patch.object(server.gate,"wait",side_effect=fill) as wait, \
                patch.object(self.backend,"transcribe_batch",side_effect=run):
            server.work(self.backend)
            self.assertEqual(wait.call_count,1)
        self.assertEqual(self.backend.batches,[[request(1),request(2)],[request(3)]])
        self.assertEqual(server.stats()["fill_ns"],100)
        self.assertTrue(server.clean())

    def test_deadline_at_assignment_not_decode_completion(self):
        ns = [10]
        api = SimpleNamespace(now=lambda: ns[0], checked=web.checked)
        server = self.owner(2, api)
        first = self.submit(server, 1)
        ns[0] += 20
        later = [self.submit(server, i) for i in [2, 3, 4]]
        ns[0] = 30_000_000_010

        def slow(requests):
            ns[0] += 60_000_000_000
            return [result(*r) for r in requests]

        server.request_stop()
        with patch.object(self.backend, "transcribe_batch", side_effect=slow) as batch:
            server.work(self.backend)
        batch.assert_called_once_with([request(2), request(3)])
        self.assertEqual(first.result(0), (504, "queue_timeout", {}, 10, 30_000_000_010, 30_000_000_010))
        self.assertEqual([f.result(0)[0] for f in later], [200, 200, 504])
        self.assertEqual(later[0].result(0)[4:], (30_000_000_010, 90_000_000_010))
        self.assertEqual(server.stats()["504"], 2)
        self.assertTrue(server.clean())

    def test_preview_priority_is_bounded_protects_deferred_and_preserves_expiry(self):
        now = [0]
        api = SimpleNamespace(now=lambda: now[0], checked=web.checked)
        server = self.owner(2, api)
        self.assertEqual(server.submit(*request(0), "a", first_preview=True)[0], 400)
        server.preview_boost_ms = 24
        # Row 0 expires, row 1 ties with row 3, row 2 loses one slot to row
        # 3 and must be claimed next even though 4 and 5 also have priority.
        pending = []
        for i, stamp in enumerate([0, 3, 9, 27, 28, 29]):
            now[0] = stamp * 1_000_000
            code, future = server.submit(*request(i), str(i), first_preview=i >= 3)
            self.assertEqual(code, 0)
            pending.append(future)
        now[0] = 30_000_000_000
        server.request_stop()
        server.work(self.backend)
        self.assertEqual(self.backend.batches, [[request(j) for j in batch] for batch in ((1,3),(2,4),(5,))])
        self.assertEqual([f.result(0)[0] for f in pending], [504,200,200,200,200,200])
        self.assertEqual([f.result(0)[2]["tokens"] for f in pending[1:]], [[i] for i in range(1,6)])
        self.assertEqual(server.stats()["first_previews"], 3)
        self.assertEqual(server.stats()["first_promotions"], 1)
        self.assertTrue(server.clean())

    def test_preview_header_is_explicit_and_never_inferred_from_audio(self):
        server = self.owner(2)
        listener = web.HTTP(server, 0)
        def post(*markers):
            with closing(http.client.HTTPConnection("127.0.0.1", listener.server_port, timeout=WATCHDOG)) as conn:
                conn.putrequest("POST", "/v1/transcribe")
                conn.putheader("Content-Type", "application/octet-stream")
                conn.putheader("Content-Length", "2")
                conn.putheader("X-Language", "en")
                conn.putheader("X-Request-Id", "p")
                for marker in markers:
                    conn.putheader("X-First-Preview", marker)
                conn.endheaders(b"\x01\x00")
                with conn.getresponse() as reply:
                    reply.read()
                    return reply.status
        with ThreadPoolExecutor(2) as pool:
            serve = pool.submit(listener.serve_forever, .01)
            worker = pool.submit(server.work, self.backend)
            try:
                self.assertEqual(post("1"), 400)
                server.preview_boost_ms = 24
                self.assertEqual(post("1", "1"), 400)
                self.assertEqual(post("true"), 400)
                self.assertEqual(post(), 200)
                self.assertEqual(post("1"), 200)
            finally:
                listener.shutdown()
                listener.server_close()
                server.request_stop()
            serve.result(WATCHDOG)
            worker.result(WATCHDOG)
        self.assertEqual(server.stats()["accepted"], 2)
        self.assertEqual(server.stats()["first_previews"], 1)
        self.assertTrue(server.clean())

    def test_all_widths_and_every_expired_prefix_of_a_full_queue(self):
        # One nanosecond separates consecutive submissions. Sweep the clock
        # across all 21 possible expiration boundaries at each batch size.
        now = [0]
        api = SimpleNamespace(now=lambda: now[0], checked=web.checked)
        for width in range(1, 21):
            for stale in range(21):
                with self.subTest(width=width, stale=stale):
                    server = self.owner(width, api)
                    backend = Backend()
                    pending = []
                    for i in range(20):
                        now[0] = 1 + i
                        pending.append(self.submit(server, i))
                    now[0] = 30_000_000_000 + stale
                    server.request_stop()
                    server.work(backend)
                    expected = [504 if i < stale else 422 if i == 7 else 200 for i in range(20)]
                    self.assertEqual([f.result(0)[0] for f in pending], expected)
                    actual = backend.singles + [r for batch in backend.batches for r in batch]
                    self.assertEqual(actual, [request(i) for i in range(stale, 20)])
                    stats = server.stats()
                    self.assertTrue(server.clean())
                    self.assertEqual(stats.get("backend_rows", 0), 20 - stale)
                    self.assertEqual(stats.get("batches", 0), (20 - stale + width - 1) // width)
                    self.assertEqual(sum(n * stats.get(f"batch_{n}", 0)
                                         for n in range(1, width + 1)), 20 - stale)

    def test_observed_eos_uses_queue_age_preserves_verification_and_settles_each_row_once(self):
        for mode,fail in (("shadow",False),("dispatch",False),("dispatch",True)):
            with self.subTest(mode=mode,fail=fail):
                now=[2_000_000_000]
                server=self.owner(2,SimpleNamespace(now=lambda:now[0],checked=web.checked))
                server.early=mode
                first=self.submit(server,0)
                now[0]+=1
                last=self.submit(server,1)
                now[0]+=39_999_999
                backend=Backend()
                appended=[]
                def submit(rows,eligible,consume):
                    self.assertEqual(eligible,(0,))
                    values=backend.transcribe_batch(rows)
                    consume({0:values[0]})
                    self.assertEqual(first.done(),mode=="dispatch")
                    self.assertFalse(last.done())
                    if mode=="dispatch":
                        first.result()[2]["tokens"].append(9)
                        if fail:
                            appended.append(self.submit(server,0))
                            values[0]=result(*request(2))
                    now[0]+=10_000_000
                    server.request_stop()
                    return values
                backend.observed_batch=submit
                server.work(backend)
                server.verify_backend(backend)
                self.assertEqual(first.result()[0],200)
                self.assertEqual(last.result()[0],500 if fail else 200)
                self.assertEqual(server.stats().get("early_sent",0),int(mode=="dispatch"))
                self.assertEqual(server.stats().get("early_verified",0),int(not fail))
                self.assertEqual(server.clean(),not fail)
                self.assertEqual([r.result()[0] for r in appended],[503] if fail else [])
                self.assertFalse(server.queue or server.active)
                if not fail:
                    self.assertEqual(last.result()[5]-first.result()[5],10_000_000 if mode=="dispatch" else 0)

    def test_no_partial_publish_or_implicit_retry_after_backend_failure(self):
        good = result(*request(1))
        for bad in ([], [good], [good] * 3, [good, dict(good, fallback=True)],
                    [good, dict(good, tokens=[False])], [good, None], RuntimeError("sensitive")):
            with self.subTest(kind=type(bad).__name__):
                server = self.owner(2)
                pending = [self.submit(server, i) for i in range(4)]

                def broken(_):
                    if isinstance(bad, Exception):
                        raise bad
                    return bad

                with patch.object(self.backend, "transcribe_batch", side_effect=broken) as batch:
                    server.work(self.backend)
                self.assertEqual(batch.call_count, 1)
                self.assertFalse(server.clean())
                self.assertIn(server.failed, {"ValueError", "RuntimeError"})
                self.assertFalse(server.active or server.queue)
                self.assertEqual([f.result(0)[:3] for f in pending],
                                 [(500, "backend_failure", {})] * 2 + [(503, "owner_failed", {})] * 2)
                self.assertEqual(server.submit(*request(2), "0"), (503, "not_ready"))

    def test_interrupted_backend_releases_waiters_before_propagating(self):
        server = self.owner()
        pending = [self.submit(server, i) for i in range(2)]
        with patch.object(self.backend, "transcribe", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                server.work(self.backend)
        self.assertFalse(server.clean())
        self.assertFalse(server.active or server.queue)
        self.assertEqual([f.result(0)[0] for f in pending], [500, 503])

    @staticmethod
    def exchange(port, i=None):
        with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=WATCHDOG)) as conn:
            if i is None:
                conn.request("GET", "/healthz")
            else:
                pcm, lang = request(i)
                conn.request("POST", "/v1/transcribe", pcm, headers={
                    "Content-Type": "application/octet-stream",
                    "X-Language": lang, "X-Request-Id": str(i)})
            response = conn.getresponse()
            return response.status, json.loads(response.read())

    def test_model_pin_checks_precede_admission_on_both_ports(self):
        ready = threading.Event()
        write = web.save
        self.ctx.key = model = "lv3-" + "a"*64
        self.ctx.plan.update(model_id=model, languages=["en", "ha", "ig", "pcm", "yo"])

        def save(path, record):
            write(path, record)
            if path.name == "ready.json":
                ready.set()

        def send(port, language, *pins):
            with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=WATCHDOG)) as conn:
                conn.putrequest("POST", "/v1/transcribe")
                conn.putheader("Content-Type", "application/octet-stream")
                conn.putheader("Content-Length", "2")
                conn.putheader("X-Language", language)
                conn.putheader("X-Request-Id", language)
                for pin in pins:
                    conn.putheader("X-Model-Id", pin)
                conn.endheaders(b"\x01\x00")
                with conn.getresponse() as reply:
                    return reply.status, json.loads(reply.read())

        with patch.object(web, "save", save), redirect_stdout(io.StringIO()), ThreadPoolExecutor(1) as pool:
            worker = pool.submit(online, web, self.ctx, self.backend, [0, 0], web.now())
            try:
                self.assertTrue(ready.wait(WATCHDOG))
                a, b = json.loads((self.run_dir / "ready.json").read_bytes())["ports"]
                code, body = send(a, "pcm", "lv3-" + "b"*64)
                self.assertEqual((code, body["error"]), (409, "model_identity_mismatch"))
                # A different registration can also have a different language set.
                self.assertEqual(send(b, "fr", "wsp-" + "b"*64)[0], 409)
                self.assertEqual(send(b, "fr", model)[0], 400)
                self.assertEqual(send(b, "ig", model, model)[0], 400)
                self.assertEqual(send(a, "pcm", "")[0], 400)
                self.assertEqual(self.backend.calls, 0)
                code, body = send(b, "pcm", model)
                self.assertEqual((code, body["language"], body["model_id"]), (200, "pcm", model))
                code, body = send(a, "ig")
                self.assertEqual((code, body["language"]), (200, "ig"))
                self.assertNotIn("model_id", body)
                self.assertEqual([lang for _, lang in self.backend.singles], ["pcm", "ig"])
            finally:
                self.stop.touch()
            self.assertEqual(worker.result(WATCHDOG), 0)

    def test_live_dual_port_stop_while_busy_drains_accepted_work(self):
        ready = threading.Event()
        entered = threading.Event()
        release = threading.Event()
        submitted = {i: threading.Event() for i in (1, 7, 8)}
        original_batch = self.backend.transcribe_batch
        original_submit = Owner.submit
        original_save = web.save
        owner_threads = []
        self.ctx.plan.update(batch_size=4, max_tokens=8)
        self.ctx.spec = dict(prompts={"en": [40], "fr": [41]}, suppress=[], vocab=100)

        def batch(requests):
            if not entered.is_set():
                entered.set()
                if not release.wait(WATCHDOG):
                    raise AssertionError("batch never released")
            return original_batch(requests)

        def infer(inputs):
            rows = batch([(q.pcm, q.lang) for q in inputs])
            for row, query in zip(rows, inputs, strict=True):
                row.update(prompt=self.ctx.spec["prompts"][query.lang], auto_language=False)
            return rows, dict(batch_size=len(rows), decoder_ms=1.25)

        def submit(server, pcm, lang, rid):
            outcome = original_submit(server, pcm, lang, rid)
            if outcome[0] == 0:
                submitted[int(rid)].set()
            return outcome

        def save(path, obj):
            original_save(path, obj)
            if path.name == "ready.json":
                owner_threads.append(threading.get_ident())
                ready.set()

        one = One(self.ctx, SimpleNamespace(infer=infer, eos=99))
        with patch.object(Owner, "submit", submit), \
                patch.object(web, "save", save), redirect_stdout(io.StringIO()), ThreadPoolExecutor(4) as pool:
            worker = pool.submit(online, web, self.ctx, one, [0, 0], web.now(), batch_size=4)
            try:
                self.assertTrue(ready.wait(WATCHDOG))
                meta = json.loads((self.run_dir / "ready.json").read_bytes())
                a, b = meta["ports"]
                self.assertNotEqual(a, b)
                self.assertEqual((meta["batch_size"], meta["batch_wait_ms"]), (4, 0))
                self.assertEqual((meta["queue_capacity"], meta["queue_timeout_ms"]), (20, 30000))
                self.assertFalse(meta["first_word642"])
                for port in (a, b):
                    code, health = self.exchange(port)
                    self.assertEqual((code, health["lane"], health["ready"]), (200, "shared", True))
                first = pool.submit(self.exchange, a, 1)
                self.assertTrue(entered.wait(WATCHDOG))
                self.assertEqual(self.exchange(b, 1)[0], 409)
                second = pool.submit(self.exchange, b, 7)
                self.assertTrue(submitted[7].wait(WATCHDOG))
                third = pool.submit(self.exchange, a, 8)
                self.assertTrue(submitted[8].wait(WATCHDOG))
                self.stop.touch()
                self.assertEqual(self.exchange(a)[0], 503)
                self.assertEqual(self.exchange(b, 9)[0], 503)
            finally:
                self.stop.touch()
                release.set()
            for f, i in zip([first, second, third], [1, 7, 8]):
                code, response = f.result(WATCHDOG)
                self.assertEqual(code, 422 if i == 7 else 200)
                self.assertEqual(response["request_id"], str(i))
                self.assertEqual(response["language"], request(i)[1])
                self.assertEqual(response["pcm_sha256"], hashlib.sha256(request(i)[0]).hexdigest())
                self.assertEqual(response["ok"], i != 7)
                self.assertEqual(response["error"], "no_eos" if i == 7 else None)
                self.assertEqual(set(response["timing_ms"]), {"server", "queue", "backend"})
                for key, expected in result(*request(i)).items():
                    self.assertEqual(response[key], expected)
            self.assertEqual(worker.result(WATCHDOG), 0)
        self.assertEqual(self.backend.threads, owner_threads * 2)
        self.assertEqual(self.backend.batches, [[request(1)], [request(7), request(8)]])
        report = self.exit_report()
        self.assertTrue(report["stopped_cleanly"])
        self.assertIsNone(report["failure"])
        self.assertEqual(report["calls"], 3)
        self.assertEqual(report["physical_widths"], {"1": 1, "2": 1})
        self.assertEqual(report["stage_ms"], {"decoder_ms": 2.5})
        self.assertLessEqual(report["start_ns"], report["ready_ns"])
        self.assertLessEqual(report["ready_ns"], report["exit_ns"])
        self.assertEqual(report["counts"], dict(accepted=3, peak_queue=2, duplicate_active_id=1,
                                               batches=2, batch_1=1, batch_2=1, backend_rows=3,
                                               **{"200": 2, "422": 1}))

    def test_backend_receipts_must_match_successes_and_physical_batches(self):
        for calls, widths in [(2, {1: 2}), (1, {2: 1})]:
            server = self.owner(2)
            backend = Backend()
            for i in range(2):
                self.submit(server, i)
            server.request_stop()
            server.work(backend)
            self.assertTrue(server.clean())
            server.verify_backend(SimpleNamespace(calls=calls, widths=widths))
            self.assertFalse(server.clean())
            self.assertEqual(server.failed, "BackendAccountingMismatch")

    def test_failed_ready_write_releases_accepted_request_before_join(self):
        submitted = threading.Event()
        original_submit = Owner.submit
        original_save = web.save
        clients = []

        def submit(server, *args):
            outcome = original_submit(server, *args)
            submitted.set()
            return outcome

        def save(path, obj):
            if path.name == "ready.json":
                clients.append(pool.submit(self.exchange, obj["ports"][0], 3))
                self.assertTrue(submitted.wait(WATCHDOG))
                raise OSError("ready write failed")
            original_save(path, obj)

        with patch.object(Owner, "submit", submit), patch.object(web, "save", save), \
                ThreadPoolExecutor(1) as pool, self.assertRaises(OSError):
            online(web, self.ctx, self.backend, [0, 0], web.now())
        self.assertEqual(clients[0].result(0)[0], 503)
        self.assertEqual(self.backend.calls, 0)
        report = self.exit_report()
        self.assertFalse(report["stopped_cleanly"])
        self.assertEqual(report["failure"], "OSError")
        self.assertEqual(report["counts"]["503"], 1)

    def test_warmup_precedes_listener_creation_and_failure_blocks_readiness(self):
        from serving.warmup import POLICY
        self.ctx.plan.update(online_warmup=POLICY, engine="eager")
        self.ctx.evidence=lambda:dict(execution_plan=self.ctx.plan)
        previous=signal.getsignal(signal.SIGTERM)
        def fail(stop, now):
            self.assertFalse(stop())
            self.assertFalse((self.run_dir/"ready.json").exists())
            raise RuntimeError("warmup failed")
        self.backend.warmup=fail
        with patch.object(web,"HTTP",side_effect=AssertionError("premature bind")), self.assertRaisesRegex(
                RuntimeError,"warmup failed"):
            online(web,self.ctx,self.backend,[0,0],web.now())
        self.assertEqual(previous,signal.getsignal(signal.SIGTERM))
        self.assertFalse((self.run_dir/"ready.json").exists())
        self.assertFalse(self.exit_report()["stopped_cleanly"])
        self.assertEqual(self.exit_report()["calls"],0)

    def test_warm_heap_lifetime_and_preexisting_gc_state(self):
        from contextlib import ExitStack
        from serving.eager import _freeze_for_service
        import gc
        for enabled, frozen, state in ((True, 0, "frozen"), (True, 234, "already_frozen"),
                                       (False, 0, "already_disabled")):
            order = []
            meta = {}
            with patch.object(gc, "isenabled", return_value=enabled), \
                 patch.object(gc, "get_freeze_count", side_effect=[frozen, 4321]), \
                 patch.object(gc, "collect", side_effect=lambda gen: order.append(gen) or 3), \
                 patch.object(gc, "freeze", side_effect=lambda: order.append("freeze")), \
                 patch.object(gc, "unfreeze", side_effect=lambda: order.append("unfreeze")):
                with self.assertRaisesRegex(RuntimeError, "owner failed"), ExitStack() as stack:
                    _freeze_for_service(stack, meta)
                    stack.callback(order.append, "close")
                    self.assertEqual(meta["startup_gc"]["state"], state)
                    if state == "frozen":
                        self.assertEqual(meta["startup_gc"]["objects"], 4321)
                        self.assertEqual(meta["startup_gc"]["collected"], 3)
                    raise RuntimeError("owner failed")
                want = [2, "freeze", "close", "unfreeze"] if state == "frozen" else ["close"]
                self.assertEqual(order, want)
        with ThreadPoolExecutor(1) as pool, ExitStack() as stack:
            pool.submit(_freeze_for_service, stack, meta).result()
            self.assertEqual(meta["startup_gc"], {"state": "non_main_thread"})

    def test_explicit_batch_request_rejects_missing_backend_before_bind(self):
        with patch.object(web, "HTTP") as bind:
            with self.assertRaises(TypeError):
                online(web, self.ctx, SimpleNamespace(calls=0), [0, 0], web.now(), batch_size=2)
        bind.assert_not_called()
        self.assertFalse((self.run_dir / "ready.json").exists())
        self.assertEqual(self.exit_report()["failure"], "TypeError")

    def test_sigterm_requests_clean_stop_and_restores_handler(self):
        previous = signal.getsignal(signal.SIGTERM)
        original_save = web.save

        def save(path, obj):
            original_save(path, obj)
            if path.name == "ready.json":
                signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)

        with patch.object(web, "save", save), redirect_stdout(io.StringIO()):
            self.assertEqual(online(web, self.ctx, self.backend, [0, 0], web.now()), 0)
        self.assertIs(signal.getsignal(signal.SIGTERM), previous)
        self.assertFalse(self.stop.exists())
        self.assertTrue(self.exit_report()["stopped_cleanly"])

    def test_partial_bind_failure_closes_first_socket_and_restores_signals(self):
        previous = [signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)]
        bound = []
        original = web.HTTP

        def bind(server, port):
            sock = original(server, port)
            bound.append(sock)
            return sock

        with closing(socket.socket()) as occupied, patch.object(web, "HTTP", bind):
            occupied.bind(("127.0.0.1", 0))
            with self.assertRaises(OSError):
                online(web, self.ctx, self.backend, [0, occupied.getsockname()[1]], web.now())
        self.assertEqual(len(bound), 1)
        self.assertEqual(bound[0].fileno(), -1)
        self.assertFalse((self.run_dir / "ready.json").exists())
        report = self.exit_report()
        self.assertFalse(report["stopped_cleanly"])
        self.assertEqual(report["failure"], "OSError")
        self.assertEqual([signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)], previous)


if __name__ == "__main__":
    unittest.main()
