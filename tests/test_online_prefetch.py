"""Bound CPU lookahead without a second admission queue, using explicit clocks."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import test_online_replay_general as fixture
from online_owner_fixture import make_owner, Sim
from serving.eager import Owner
from serving.prefetch import check_counts

GUARD = 10


def wait(event):
    if not event.wait(GUARD):
        raise AssertionError("worker failed to reach barrier")


class Model:
    eager_frontend = "prefetch"

    def __init__(self):
        self.calls = self.prepared_rows = 0
        self.widths = Counter()
        self.batches, self.cpus, self.owners = [], [], []
        self.process = lambda pcm: None
        self.forward = lambda requests: None

    def make_cpu_preparer(self):
        def prepare(pcm):
            self.cpus.append(threading.get_ident())
            self.process(pcm)
            return pcm
        return prepare

    def transcribe(self, pcm, lang):
        return self.transcribe_batch([(pcm, lang)])[0]

    def transcribe_prepared(self, requests, features):
        if not all(row is pcm for (row, _), pcm in zip(requests, features, strict=True)):
            raise AssertionError("stale PCM reached model")
        self.prepared_rows += len(requests)
        return self.transcribe_batch(requests)

    def transcribe_batch(self, requests):
        self.owners.append(threading.get_ident())
        self.forward(requests)
        self.widths[len(requests)] += 1
        self.calls += len(requests)
        self.batches.append([pcm[0] for pcm, _ in requests])
        return [dict(tokens=[pcm[0]], text=lang, eos=True) for pcm, lang in requests]


class Pipeline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.stop = Path(tmp.name) / "STOP"
        self.model = Model()

    def owner(self, width=1, web=fixture.web):
        server = Owner(web, ["en", "fr"], self.stop, batch_size=width)
        self.addCleanup(server.close)
        server.start_prefetch(self.model)
        server.accepting = True
        return server

    def submit(self, server, number, pcm=None):
        code, future = server.submit(pcm or bytes((number, 0)), "en" if number % 2 else "fr", str(number))
        self.assertEqual(code, 0)
        return future

    def finish(self, server):
        worker = server.ahead.thread
        server.request_stop()
        server.work(self.model)
        server.close()
        server.verify_backend(self.model)
        self.assertFalse(worker.is_alive())
        self.assertTrue(server.clean(), server.failed)

    def test_complete_prefix_cpu_overlap_and_fifo_tail(self):
        server = self.owner(2)
        replies = [self.submit(server, i) for i in range(1, 6)]
        def forward(requests):
            if self.model.calls == 0:
                server.ahead.ticket.ready.result(GUARD)
                self.assertEqual(len(server.queue), 3)
                self.assertEqual(len(server.active), 5)
        self.model.forward = forward
        self.finish(server)
        self.assertEqual(self.model.batches, [[1, 2], [3, 4], [5]])
        self.assertEqual(self.model.prepared_rows, 2)
        self.assertEqual(server.events["prefetch_started"], 1)
        self.assertEqual(server.events["prefetch_ready"], 1)
        self.assertEqual(server.events["prefetch_wait_ns"], 0)
        self.assertEqual(set(self.model.owners), {threading.get_ident()})
        self.assertEqual(len(self.model.cpus), 1)
        self.assertNotIn(self.model.cpus[0], self.model.owners)
        self.assertEqual([f.result()[2]["tokens"] for f in replies], [[i] for i in range(1, 6)])

    def test_arrival_during_forward_capacity_duplicates_and_stop(self):
        server = self.owner(2)
        running, release, extracting, ready, claimed = [threading.Event() for _ in range(5)]

        def forward(requests):
            running.set()
            wait(release)

        def prepare(pcm):
            extracting.set()
            wait(ready)

        self.model.forward, self.model.process = forward, prepare
        replies = [self.submit(server, 1)]
        with ThreadPoolExecutor(1) as pool:
            task = pool.submit(server.work, self.model)
            try:
                wait(running)
                replies.append(self.submit(server, 2))
                self.assertIsNone(server.ahead.ticket)
                replies.append(self.submit(server, 3))
                wait(extracting)
                held = server.ahead.ticket
                result = held.ready.result

                def observed(timeout):
                    claimed.set()
                    return result(timeout)

                with patch.object(held.ready, "result", observed):
                    release.set()
                    wait(claimed)
                    self.assertEqual(server.submit(b"\x02\0", "fr", "2")[0], 409)
                    replies.extend(self.submit(server, i) for i in range(4, 24))
                    self.assertEqual(server.submit(b"\x18\0", "fr", "24")[0], 429)
                    self.assertEqual(server.events["prefetch_started"], 1)
                    self.assertEqual(len(server.queue), 20)
                    server.request_stop()
                    self.assertEqual(server.submit(b"\x19\0", "en", "25")[0], 503)
                    ready.set()
                    task.result(GUARD)
            finally:
                server.request_stop()
                ready.set()
                release.set()
        server.close()
        server.verify_backend(self.model)
        self.assertTrue(server.clean(), server.failed)
        self.assertTrue(all(f.result(0)[0] == 200 for f in replies))
        self.assertGreaterEqual(server.events["prefetch_waited"], 1)
        self.assertEqual(self.model.prepared_rows, 22)
        self.assertEqual(server.events["prefetch_used"], 11)
        self.assertEqual([n for group in self.model.batches for n in group], list(range(1, 24)))

    def test_expired_prefix_never_reused_for_identical_bytes(self):
        clock = [100]
        web = SimpleNamespace(now=lambda: clock[0], checked=fixture.web.checked)
        server = self.owner(web=web)
        pcm = bytes((44, 0))
        replies = [self.submit(server, 1), self.submit(server, 2, pcm)]

        def forward(requests):
            if self.model.calls == 0:
                server.ahead.ticket.ready.result(GUARD)
                clock[0] += 30_000_000_000
                replies.append(self.submit(server, 3, pcm))
                server.request_stop()

        self.model.forward = forward
        server.work(self.model)
        server.close()
        server.verify_backend(self.model)
        self.assertEqual([r.result(0)[0] for r in replies], [200, 504, 200])
        self.assertEqual(self.model.batches, [[1], [44]])
        self.assertEqual(server.events["prefetch_discarded"], 1)
        self.assertEqual(self.model.prepared_rows, 0)
        self.assertTrue(server.clean(), server.failed)

    def test_cpu_failures_resolve_current_and_queued_jobs_without_retry(self):
        for failure in (ValueError("bad extractor"), SystemExit(2), KeyboardInterrupt()):
            with self.subTest(kind=type(failure).__name__):
                self.model = Model()
                def fail(pcm):
                    raise failure
                self.model.process = fail
                server = self.owner()
                worker = server.ahead.thread
                replies = [self.submit(server, i) for i in range(1, 4)]
                server.request_stop()
                if isinstance(failure, Exception):
                    server.work(self.model)
                else:
                    with self.assertRaises(type(failure)) as caught:
                        server.work(self.model)
                    self.assertIs(caught.exception, failure)
                self.assertEqual([r.result(0)[0] for r in replies], [200, 500, 503])
                self.assertEqual(self.model.calls, 1)
                self.assertEqual(server.failed, type(failure).__name__)
                self.assertFalse(worker.is_alive())
                self.assertFalse(server.clean())
                self.assertFalse(server.active or server.queue)

    def test_stale_cpu_work_does_not_block_replacement_assignment(self):
        clock = [100]
        web = SimpleNamespace(now=lambda: clock[0], checked=fixture.web.checked)
        server = self.owner(web=web)
        entered, release = threading.Event(), threading.Event()
        replies = [self.submit(server, 1), self.submit(server, 2)]

        def prepare(pcm):
            entered.set()
            wait(release)

        def forward(requests):
            if not self.model.calls:
                wait(entered)
                clock[0] += 30_000_000_000
                replies.append(self.submit(server, 3))
                server.request_stop()
            else:
                release.set()

        self.model.process, self.model.forward = prepare, forward
        try:
            server.work(self.model)
        finally:
            release.set()
            server.close()
        server.verify_backend(self.model)
        self.assertEqual([r.result(0)[0] for r in replies], [200, 504, 200])
        self.assertEqual(self.model.batches, [[1], [3]])
        self.assertEqual(self.model.prepared_rows, 0)
        self.assertEqual(server.events["prefetch_discarded"], 1)
        self.assertTrue(server.clean(), server.failed)

    def test_cpu_stall_blocks_reuse_and_reports_timeout(self):
        server = self.owner()
        entered, release = threading.Event(), threading.Event()
        worker = server.ahead.thread
        server.ahead.timeout = .04
        def prepare(pcm):
            entered.set()
            wait(release)
        self.model.process = prepare
        self.model.forward = lambda requests: wait(entered)
        replies = [self.submit(server, i) for i in range(1, 4)]
        server.request_stop()
        before = time.monotonic()
        try:
            server.work(self.model)
            self.assertLess(time.monotonic()-before, GUARD/2)
            self.assertEqual([r.result(0)[0] for r in replies], [200, 500, 503])
            self.assertTrue(worker.is_alive())
            self.assertEqual(server.failed, "TimeoutError")
            self.assertEqual(server.events["prefetch_close_timeout"], 1)
            self.assertFalse(server.clean())
            self.assertEqual(server.submit(b"\x11\0", "en", "4")[0], 503)
            with self.assertRaises(RuntimeError):
                server.start_prefetch(self.model)
        finally:
            release.set()
            worker.join(GUARD)
        self.assertFalse(worker.is_alive())
        self.assertEqual(self.model.calls, 1)

    def test_start_interruption_before_or_after_thread_launch(self):
        start = threading.Thread.start
        for launch in (False, True):
            with self.subTest(launched=launch):
                server = Owner(fixture.web, ["en"], self.stop)
                def interrupted(thread):
                    if launch:
                        start(thread)
                    raise KeyboardInterrupt()
                with patch.object(threading.Thread, "start", interrupted), self.assertRaises(KeyboardInterrupt):
                    server.start_prefetch(self.model)
                worker = server.ahead.thread
                server.close()
                self.assertFalse(worker.is_alive())
                self.assertEqual(self.model.cpus, [])

    def test_independent_count_checks(self):
        counts = dict(prefetch_enabled=1, prefetch_joined=1, prefetch_started=2, prefetch_used=1,
                      prefetch_ready=1, prefetch_discarded=1, prefetch_compute_ns=190,
                      prefetch_discard_ns=100, prefetch_wait_ns=0, batches=2, batch_2=1)
        check_counts(counts, True, 2, 2)
        for changes in (dict(prefetch_enabled=True), dict(prefetch_joined=0), dict(prefetch_used=2),
                        dict(prefetch_ready=2), dict(prefetch_started=1), dict(prefetch_wait_ns=4),
                        dict(prefetch_close_timeout=1), dict(batch_2=0), dict(prefetch_discard_ns=-1)):
            with self.subTest(override=changes), self.assertRaises(ValueError):
                check_counts(dict(counts, **changes), True, 2, 2)
        with self.assertRaises(ValueError):
            check_counts(counts, False, 2, 2)
        with self.assertRaises(ValueError):
            check_counts(counts, True, 2, 1)
        for name in ("prefetch_compute_ns", "prefetch_wait_ns"):
            with self.subTest(missing=name), self.assertRaises(ValueError):
                check_counts({k: v for k, v in counts.items() if k != name}, True, 2, 2)


class Live(unittest.TestCase):
    def setUp(self):
        self.case = fixture.Replay()
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)

    @contextmanager
    def ready(self, width):
        case = self.case
        prepared = threading.Event()

        def make_cpu_preparer(sim):
            def extract(pcm):
                prepared.set()
                return pcm
            return extract

        def infer_prepared(sim, requests, pcm):
            self.assertTrue(all(i.pcm is raw for i, raw in zip(requests, pcm, strict=True)))
            return sim.infer(requests)

        with patch.dict(os.environ, ASCENDVOX_EAGER_FRONTEND="prefetch"), \
                patch.object(Sim, "eager_frontend", "prefetch", create=True), \
                patch.object(Sim, "make_cpu_preparer", make_cpu_preparer, create=True), \
                patch.object(Sim, "infer_prepared", infer_prepared, create=True):
            case.ctx, case.one, case.sim = make_owner(case.root / "ahead", "online", width)
            case.opts["owner"] = case.ctx.run
            with case.live():
                yield prepared

    def test_actual_dual_port_use_reconciled_independently(self):
        case = self.case
        reference = case.reference()
        with self.ready(1) as event:
            case.sim.transform = lambda requests, rows: wait(event)
            result = case.replay(reference=reference, require_prefetch=True)
        self.assertTrue(result["ok"])
        self.assertEqual(result["accounting"], "matched")
        used = result["prefetch"]["used"]
        self.assertGreaterEqual(used, 1)
        self.assertEqual(used, result["frontend"]["prepared_rows"])
        self.assertEqual(result["prefetch"]["joined"], 1)
        self.assertEqual(result["frontend"]["computed_frames"], 18000)

    def test_requested_prefetch_cannot_pass_with_configuration_only(self):
        lock = threading.Lock()
        submit = Owner.submit

        def serial(server, *args):
            with lock:
                code, response = submit(server, *args)
                if code == 0:
                    response.result(GUARD)
                return code, response

        with self.ready(1), patch.object(Owner, "submit", serial):
            result = self.case.replay(require_prefetch=True)
        self.assertFalse(result["ok"])
        self.assertEqual(result["total"]["successful"], 6)
        self.assertEqual(result["issues"], ["required_prefetch_not_observed"])
        self.assertIsNone(result["complete_audio_x"])

    def test_infeasible_or_shared_prefetch_check_never_sends_pcm(self):
        with self.ready(2):
            for options in (dict(stop=False, clients=4), dict(clients=2)):
                with self.subTest(options=options), self.assertRaisesRegex(ValueError, "require-prefetch"):
                    self.case.replay(require_prefetch=True, **options)
        self.assertEqual(self.case.one.calls, 0)


if __name__ == "__main__":
    unittest.main()
