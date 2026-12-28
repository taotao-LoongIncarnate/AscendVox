"""Queue expiry during live decode and repeatable dual-port overload recovery."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import subprocess
import weakref
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    arg = sys.argv.index("--stage")
    ROOT = Path(sys.argv[arg + 1]).resolve(strict=True)
    del sys.argv[arg:arg+2]
APP = ROOT / "app"
sys.path[:0] = [str(APP if (APP / "core").is_dir() else ROOT), str(APP), str(APP / "kit/app"),
                str(ROOT / "tools")]
import serve142 as web
from serving.eager import Owner

GUARD = 5


class QueueDeadline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.stop = Path(tmp.name) / "STOP"

    def server(self, api=web):
        server = Owner(api, ["en"], self.stop)
        server.accepting = True
        self.addCleanup(server.close)
        return server

    def add(self, server, number):
        status, reply = server.submit(bytes((number, 0)), "en", str(number))
        self.assertEqual(status, 0)
        return reply

    def test_reclaim_expired_ids_and_capacity_before_duplicate_and_full_checks(self):
        for stale in range(1, 21):
            with self.subTest(stale=stale):
                clock = [0]
                server = self.server(SimpleNamespace(now=lambda: clock[0]))
                replies = []
                for index in range(20):
                    clock[0] += 1
                    replies.append(self.add(server, index))
                clock[0] = 30_000_000_000 + stale
                self.assertEqual(server.submit(b"\x01\0", "en", "0")[0], 0)
                self.assertEqual(server.stats()["504"], stale)
                for i, reply in enumerate(replies):
                    if i < stale:
                        self.assertEqual(reply.result(0), (504, "queue_timeout", {}, i+1, clock[0], clock[0]))
                    else:
                        self.assertFalse(reply.done())
                self.assertEqual([job.id for job in server.queue], [str(i) for i in range(stale, 20)] + ["0"])
                for index in range(1, stale):
                    self.add(server, index)
                self.assertEqual(server.submit(b"\x01\0", "en", "new")[0], 429)
                self.assertEqual(server.submit(b"\x01\0", "en", "0")[0], 409)
                self.assertEqual(len(server.active), 20)
                self.assertEqual(server.stats()["peak_queue"], 20)
                server.close()

    def test_new_id_claims_expired_capacity_on_an_idle_listener(self):
        now = [1]
        server = self.server(SimpleNamespace(now=lambda: now[0]))
        replies = [self.add(server, i) for i in range(20)]
        now[0] += 30_000_000_000
        self.add(server, 77)
        self.assertEqual([f.result(0)[0] for f in replies], [504] * 20)
        self.assertEqual(list(server.active), ["77"])
        self.assertEqual(server.stats().get("rejected_full", 0), 0)

    def test_http_wait_returns_while_model_is_busy_but_assigned_job_remains_active(self):
        server = self.server()
        server.cfg["queue_timeout_ms"] = 50
        entered, release = threading.Event(), threading.Event()
        decoded = []

        def decode(pcm, lang):
            if not decoded:
                entered.set()
                if not release.wait(2*GUARD):
                    raise AssertionError("no model release")
            decoded.append(pcm[0])
            return dict(text=lang, tokens=[pcm[0]], eos=True)

        with ThreadPoolExecutor(3) as pool:
            first = self.add(server, 1)
            work = pool.submit(server.work, SimpleNamespace(transcribe=decode))
            try:
                self.assertTrue(entered.wait(GUARD))
                stale = self.add(server, 2)
                # No waiter may reap this row before the local nonblocking
                # read. Under load the first waiter could otherwise expire it.
                with self.assertRaises(TimeoutError):
                    stale.result(0)
                assigned = pool.submit(first.result)
                failed = pool.submit(stale.result).result(GUARD)
                self.assertEqual(failed[:3], (504, "queue_timeout", {}))
                self.assertGreaterEqual(failed[4]-failed[3], 50_000_000)
                self.assertEqual(failed[4], failed[5])
                self.assertFalse(assigned.done())
                self.assertFalse(server.queue)
                self.assertEqual(list(server.active), ["1"])
                self.assertEqual(server.submit(b"\0\0", "en", "1")[0], 409)
                server.cfg["queue_timeout_ms"] = 30000
                replacement = self.add(server, 2)
            finally:
                server.request_stop()
                release.set()
            work.result(GUARD)
            self.assertEqual(assigned.result(GUARD)[0], 200)
            self.assertEqual(replacement.result(0)[0], 200)
            self.assertEqual(stale.result()[0], 504)
        self.assertEqual(decoded, [1, 2])
        self.assertEqual(server.stats()["accepted"], 3)
        self.assertTrue(server.clean())


    def test_stale_pcm_and_features_released_before_decode_returns(self):
        class Features:
            pass

        for speculative in (False, True):
            with self.subTest(still_preparing=speculative):
                clock = [1]
                server = self.server(SimpleNamespace(now=lambda: clock[0], checked=web.checked))
                server.accepting = False
                busy, release, started, extracted, freed = [threading.Event() for _ in range(5)]
                refs = []

                def prepare(pcm):
                    feature = Features()
                    feature.pcm = pcm
                    refs.append(weakref.ref(feature, lambda *_: freed.set()))
                    started.set()
                    if not extracted.wait(2*GUARD):
                        raise AssertionError("CPU release timed out")
                    return feature

                def decode(pcm, lang):
                    if not busy.is_set():
                        busy.set()
                        if not release.wait(3*GUARD):
                            raise AssertionError("model release timed out")
                    return dict(text=lang, tokens=[pcm[0]], eos=True)

                model = SimpleNamespace(make_cpu_preparer=lambda: prepare, transcribe=decode,
                                        transcribe_prepared=lambda *_: self.fail("stale input delivered"),
                                        eager_frontend="prefetch", calls=2, prepared_rows=0)
                server.start_prefetch(model)
                server.accepting = True
                first = self.add(server, 1)
                with ThreadPoolExecutor(1) as pool:
                    worker = pool.submit(server.work, model)
                    try:
                        self.assertTrue(busy.wait(GUARD))
                        stale = self.add(server, 2)
                        self.assertTrue(started.wait(GUARD))
                        ticket = server.ahead.ticket
                        if not speculative:
                            extracted.set()
                            ticket.ready.result(GUARD)
                        clock[0] += 30_000_000_000
                        next_row = self.add(server, 2)
                        self.assertEqual(stale.result(0)[0], 504)
                        self.assertFalse(first.done())
                        self.assertEqual(ticket.jobs, ())
                        extracted.set()
                        self.assertTrue(freed.wait(GUARD))
                        self.assertIsNone(refs[0]())
                        self.assertIsNone(ticket.ready.result(GUARD).features)
                    finally:
                        server.request_stop()
                        extracted.set()
                        release.set()
                    worker.result(GUARD)
                self.assertEqual([first.result(0)[0], next_row.result(0)[0]], [200, 200])
                server.close()
                server.verify_backend(model)
                self.assertTrue(server.clean(), server.failed)
                self.assertEqual(server.stats()["prefetch_discarded"], 1)


class TransportRecovery(unittest.TestCase):
    def launch(self, *args, code=0):
        result = subprocess.run([sys.executable, "-B", "-S", "-W", "error::ResourceWarning",
                                 str(ROOT/"tools/check_online_recovery.py"), *args],
                                capture_output=True, timeout=45)
        self.assertEqual(result.returncode, code, (result.stdout[-1000:], result.stderr[-500:]))
        self.assertEqual(result.stderr, b"")
        return json.loads(result.stdout)

    def test_real_tcp_saturation_id_reuse_and_shutdown(self):
        for width, options in ((1, ()), (20, ("--prefetch",))):
            with self.subTest(width=width):
                report = self.launch("--batch-size", str(width), "--cycles", "1",
                                     "--queue-timeout-ms", "1000", *options)
                self.assertTrue(report["ok"])
                self.assertEqual((report["planned"], report["sent"], report["completed_cycles"]), (53, 53, 1))
                self.assertEqual(report["counts"]["accepted"], 47)
                for counts in report["listeners"]:
                    self.assertEqual([counts[k] for k in ("409", "429", "503", "504")], [1, 1, 1, 10])
                self.assertIn(str(width), report["physical_widths"])
                self.assertEqual(report["counts"].get("prefetch_discarded", 0), bool(options))
                self.assertEqual(report["after"].get("open_fds"), report["before"].get("open_fds"))

    def test_reject_invalid_controls_before_starting_listeners(self):
        for flag, arg in [("--cycles", "0"), ("--queue-timeout-ms", "0"), ("--batch-size", "21")]:
            report = self.launch(flag, arg, code=2)
            self.assertFalse(report["ok"])
            self.assertNotIn("sent", report)


if __name__ == "__main__":
    unittest.main()
