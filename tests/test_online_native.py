"""Failure injection into the full-window direct broker without torch or a device."""
from contextlib import closing, contextmanager, nullcontext, redirect_stderr
import http.client
import io
import json
from pathlib import Path
import queue
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    index = sys.argv.index("--stage")
    ROOT = Path(sys.argv[index+1]).resolve(strict=True)
    del sys.argv[index:index+2]
APP = ROOT / "app"
sys.path[:0] = [str(APP if (APP / "core").is_dir() else ROOT), str(APP), str(APP / "kit/app")]
import ahead649
import offline752
from router191 import Broker
import serve142 as web
import serve275
from serve275 import Tally, drain, finish_workers

WATCHDOG = 5
PCM = b"\x00\x00" * 16


class Front:
    queued = None

    def bind(self, seq, pcm, prep):
        if (seq, pcm) != (prep.seq, prep.pcm):
            raise RuntimeError("wrong prefetch")
        self.queued = prep


class Backend:
    def __init__(self, fault=None, eos=True):
        self._engine = SimpleNamespace(fe=Front(), host_stages184=())
        self.fault = fault
        self.eos = eos
        self.calls = 0

    def transcribe(self, pcm, lang):
        self.calls += 1
        if self.fault is not None:
            raise self.fault
        return dict(text="synthetic", tokens=[23], eos=self.eos)


class Native(unittest.TestCase):
    def setUp(self):
        self.stop = threading.Event()
        cfg = dict(queue_timeout_ms=30000, queue_capacity=20, max_connections=16, idle_timeout_s=10,
                   mode="DEXQ", languages=["en"], max_samples=480000)
        self.owners = [web.Owner(cfg), web.Owner(cfg)]
        for i, owner in enumerate(self.owners):
            owner.lane = i
            owner.accepting = True
        self.broker = Broker(self.owners)

    def submit(self, rid="one", *, lane=0, early=False):
        code, future = self.owners[lane].submit(PCM, "en", rid, early)
        self.assertEqual(code, 0)
        return future

    def prepared(self, *ids):
        self.broker.idle.clear()
        self.broker.prep.enabled = True
        with patch.object(ahead649.Job, "run", lambda job: job.set_result("features")):
            return [self.submit(rid) for rid in ids]

    def test_system_exit_settles_inflight_and_retires_queued_work(self):
        primary = SystemExit("worker stopped")
        first, next_one = self.submit(), self.submit("next")
        self.broker.slots[0].put(None)
        with self.assertRaises(SystemExit) as caught:
            self.broker.work(0, Backend(primary), web, self.stop)
        self.assertIs(caught.exception, primary)
        self.assertTrue(self.stop.is_set())
        self.assertEqual(self.broker.failed, "SystemExit")
        self.assertEqual(first.result(0)[:3], (500, "backend_failure", {}))
        self.assertFalse(self.broker.taken)
        self.assertFalse(drain(self.broker, .1))
        self.broker.retire()
        self.assertEqual(next_one.result(0)[:3], (503, "owner_failed", {}))
        self.assertEqual(self.owners[0].stats(), {"accepted": 2, "500": 1, "503": 1})
        self.assertEqual(self.owners[1].submit(PCM, "en", "later"), (503, "not_ready"))

    def test_first_word_channel_also_receives_its_terminal_marker(self):
        first = self.submit(early=True)
        self.broker.slots[0].put(None)
        with self.assertRaises(KeyboardInterrupt):
            self.broker.work(0, Backend(KeyboardInterrupt()), web, self.stop)
        self.assertTrue(first.done())
        self.assertEqual(first.result(0)[0], 500)
        self.assertIsNone(first.channel.get_nowait())
        self.assertTrue(first.channel.empty())

    def test_aborted_retirement_callback_cannot_strand_a_first_word_reader(self):
        self.broker.idle.clear()
        first = self.submit(early=True)
        fault = KeyboardInterrupt()

        def interrupted(_):
            raise fault

        first.add_done_callback(interrupted)
        with self.assertRaises(KeyboardInterrupt) as caught:
            self.broker.retire()
        self.assertIs(caught.exception, fault)
        self.assertEqual(first.result(0)[0], 503)
        self.assertFalse(first.channel.empty())
        self.assertIsNone(first.channel.get_nowait())

    def test_idle_worker_does_not_keep_the_previous_stream_reader_alive(self):
        waiting = threading.Event()

        class Slot(queue.SimpleQueue):
            reads = 0

            def get(self):
                self.reads += 1
                if self.reads == 2:
                    waiting.set()
                return super().get()

        self.broker.slots[0] = Slot()
        first = self.submit(early=True)
        old = weakref.ref(first)
        worker = threading.Thread(target=self.broker.work, args=(0, Backend(), web, self.stop))
        worker.start()
        try:
            self.assertTrue(waiting.wait(WATCHDOG))
            self.assertEqual(first.result(0)[0], 200)
            del first
            self.assertIsNone(old())
        finally:
            self.broker.retire()
            worker.join(WATCHDOG)
            self.assertFalse(worker.is_alive())

    def test_bad_backend_stamps_cannot_leave_the_http_handler_blocked(self):
        backend = Backend()
        backend._engine.host_stages184 = None
        first = self.submit()
        self.broker.slots[0].put(None)
        with self.assertRaises(TypeError):
            self.broker.work(0, backend, web, self.stop)
        self.assertTrue(first.done())
        self.assertEqual(first.result(0)[:3], (500, "backend_failure", {}))
        self.assertEqual(self.broker.failed, "TypeError")
        self.assertFalse(self.broker.taken)

    def test_pending_prefetch_and_connection_context_released_without_holding_lock(self):
        first, second = self.prepared("first", "second")
        jobs = [f.ahead649 for f in (first, second)]
        self.assertFalse(self.broker.prep.capacity.acquire(False))
        callback_locks = []

        def callback(_):
            acquired = self.broker.lock.acquire(False)
            if acquired:
                self.broker.lock.release()
            callback_locks.append(acquired)

        for future in (first, second):
            future.stream753 = object()
            future.add_done_callback(callback)
        self.broker.retire()
        self.broker.retire()
        self.assertEqual(callback_locks, [True, True])
        for job, future in zip(jobs, (first, second)):
            self.assertTrue(job.consumed)
            self.assertFalse(hasattr(future, "ahead649") or hasattr(future, "stream753"))
            self.assertEqual(future.result(0)[0], 503)
            self.assertTrue(self.broker.prep.capacity.acquire(False))
        self.assertFalse(self.broker.prep.capacity.acquire(False))
        self.assertEqual(self.owners[0].stats(), {"accepted": 2, "503": 2})

    def test_cleanup_fault_cannot_hide_the_worker_interrupt(self):
        first, = self.prepared("one")
        job = first.ahead649
        self.broker.idle.add(0)
        with self.broker.lock:
            self.broker.dispatch()
        self.broker.slots[0].put(None)
        primary = KeyboardInterrupt()
        backend = Backend(primary)
        release = job.finish

        def broken():
            release()
            raise RuntimeError("synthetic cleanup fault")

        with patch.object(job, "finish", broken), self.assertRaises(KeyboardInterrupt) as caught:
            self.broker.work(0, backend, web, self.stop)
        self.assertIs(caught.exception, primary)
        self.assertTrue(job.consumed)
        self.assertIsNone(backend._engine.fe.queued)
        self.assertFalse(hasattr(first, "ahead649"))
        self.assertEqual(first.result(0)[0], 500)
        self.assertTrue(any("RuntimeError" in note for note in primary.__notes__))

    def test_retire_cleanup_failure_still_releases_other_replies(self):
        first, second = self.prepared("first", "second")
        failure = RuntimeError("cleanup")
        with patch.object(first.ahead649, "finish", side_effect=failure), self.assertRaises(RuntimeError) as caught:
            self.broker.retire()
        self.assertIs(caught.exception, failure)
        self.assertEqual(first.result(0)[0], 503)
        self.assertEqual(second.result(0)[0], 503)
        self.assertFalse(hasattr(first, "ahead649") or hasattr(second, "ahead649"))
        self.assertEqual(self.owners[0].stats(), {"accepted": 2, "503": 2})

    def test_failed_slot_does_not_settle_another_workers_running_call(self):
        entered, release = threading.Event(), threading.Event()

        class Held(Backend):
            def transcribe(self, pcm, lang):
                entered.set()
                if not release.wait(WATCHDOG):
                    raise AssertionError("worker was not released")
                return super().transcribe(pcm, lang)

        self.broker.policy = "pair"
        self.broker.history, self.broker.events = Tally(), Tally()
        broken = self.submit("failed", lane=0)
        running = self.submit("running", lane=1)
        queued = self.submit("queued", lane=0)
        worker = threading.Thread(target=self.broker.work, args=(1, Held(), web, self.stop))
        worker.start()
        try:
            self.assertTrue(entered.wait(WATCHDOG))
            with self.assertRaises(KeyboardInterrupt):
                self.broker.work(0, Backend(KeyboardInterrupt()), web, self.stop)
            self.broker.retire()
            self.assertEqual(broken.result(0)[0], 500)
            self.assertEqual(queued.result(0)[0], 503)
            self.assertFalse(running.done())
            self.assertEqual(list(self.broker.taken), [1])
        finally:
            release.set()
            self.broker.retire()
            worker.join(WATCHDOG)
        self.assertFalse(worker.is_alive())
        self.assertEqual(running.result(0)[0], 200)
        self.assertEqual(self.owners[0].stats(), {"accepted": 2, "500": 1, "503": 1})
        self.assertEqual(self.owners[1].stats(), {"accepted": 1, "200": 1})
        self.assertFalse(self.broker.taken)

    def test_retire_during_a_queued_feature_transform(self):
        entered, release = threading.Event(), threading.Event()
        self.broker.idle.clear()
        self.broker.prep.enabled = True
        started, done = [], []

        def transform(job):
            started.append(job)
            entered.set()
            if not release.wait(WATCHDOG):
                raise AssertionError("transform was not released")
            job.set_result("features")

        with patch.object(ahead649.Job, "run", transform):
            worker = threading.Thread(target=lambda: done.append(self.submit()))
            worker.start()
            try:
                self.assertTrue(entered.wait(WATCHDOG))
                self.broker.retire()
            finally:
                release.set()
                worker.join(WATCHDOG)
        self.assertFalse(worker.is_alive())
        self.assertTrue(started[0].consumed)
        self.assertEqual(done[0].result(0)[0], 503)
        self.assertFalse(hasattr(done[0], "ahead649"))

    def test_expired_prefetch_returns_credit_without_inference(self):
        with patch("router191.now", return_value=1):
            future, = self.prepared("deadline")
        prep = future.ahead649
        self.broker.idle.add(0)
        backend = Backend()
        with patch("router191.now", return_value=30_000_000_002):
            with self.broker.lock:
                self.broker.dispatch()
            self.broker.slots[0].put(None)
            self.broker.work(0, backend, web, self.stop)
        self.assertEqual(future.result(0)[:3], (504, "queue_timeout", {}))
        self.assertTrue(prep.consumed)
        self.assertEqual(backend.calls, 0)
        self.assertFalse(self.broker.taken)

    def test_reservation_error_does_not_admit_an_unreturnable_promise(self):
        self.broker.idle.clear()
        with patch.object(self.broker.prep, "reserve", side_effect=MemoryError), self.assertRaises(MemoryError):
            self.submit()
        self.assertFalse(any(self.broker.queues))
        self.assertFalse(self.owners[0].events["accepted"])

    def test_callback_interrupt_keeps_completed_result_and_fails_redispatched_row(self):
        first, second = self.submit(), self.submit("next")
        primary = KeyboardInterrupt()

        def interrupted(_):
            raise primary

        first.add_done_callback(interrupted)
        with self.assertRaises(KeyboardInterrupt) as caught:
            self.broker.work(0, Backend(), web, self.stop)
        self.assertIs(caught.exception, primary)
        self.broker.retire()
        self.assertEqual(first.result(0)[0], 200)
        self.assertTrue(second.done())
        self.assertEqual(second.result(0)[0], 503)
        self.assertFalse(self.broker.taken)
        self.assertEqual(self.owners[0].stats(), {"accepted": 2, "200": 1, "503": 1})

    def test_success_no_eos_and_ordinary_backend_failure_keep_the_protocol(self):
        for fault, eos, status in [(None, True, 200), (None, False, 422), (ValueError(), True, 500)]:
            with self.subTest(status=status):
                self.setUp()
                first = self.submit()
                self.broker.slots[0].put(None)
                with redirect_stderr(io.StringIO()):
                    self.broker.work(0, Backend(fault, eos), web, self.stop)
                code, _, value, submitted, start, end = first.result(0)
                self.assertEqual(code, status)
                self.assertEqual(bool(value), code != 500)
                self.assertLessEqual(submitted, start)
                self.assertLessEqual(start, end)
                self.assertEqual(self.stop.is_set(), code == 500)
                self.assertEqual(self.owners[0].stats(), {"accepted": 1, str(status): 1})
                self.assertFalse(self.broker.taken)

    def test_real_http_failure_drains_without_waiting_for_a_dead_worker(self):
        owner = self.owners[0]
        listener = web.HTTP(owner, 0)
        server = threading.Thread(target=listener.serve_forever, args=(.02,))
        server.start()
        accepted = threading.Event()
        original = owner.submit
        pending = []

        def capture(*args):
            code, promise = original(*args)
            pending.append(promise)
            accepted.set()
            return code, promise

        owner.submit = capture
        try:
            with closing(http.client.HTTPConnection("127.0.0.1", listener.server_port, timeout=WATCHDOG)) as conn:
                conn.request("POST", "/v1/transcribe", PCM, headers={"Content-Type": "application/octet-stream",
                             "X-Language": "en", "X-Request-Id": "test"})
                self.assertTrue(accepted.wait(WATCHDOG))
                with self.assertRaises(SystemExit):
                    self.broker.work(0, Backend(SystemExit()), web, self.stop)
                self.assertTrue(pending[0].done())
                response = conn.getresponse()
                self.assertEqual(response.status, 500)
                self.assertEqual(json.loads(response.read())["error"], "backend_failure")
        finally:
            # A failed assertion against the old implementation must not hang cleanup.
            for future in pending:
                if not future.done():
                    t = web.now()
                    future.set_result((500, "test_rescue", {}, t, t, t))
            self.assertFalse(finish_workers(self.broker, [], sockets=[listener], listeners=[server],
                                            timeout=WATCHDOG))
            self.assertFalse(server.is_alive())

    def test_five_direct_workers_drain_two_prefetches_and_both_ports(self):
        self.broker.policy = "fifth"
        self.broker.events, self.broker.history = Tally(), Tally()
        self.broker.prep.enabled = True
        with patch.object(ahead649.Job, "run", lambda job: job.set_result("feature")):
            jobs = [self.submit(f"row{i}", lane=i%2, early=i%3 == 0) for i in range(25)]
        self.assertEqual(self.broker.prep.count, 2)
        models = [Backend() for _ in range(5)]
        workers = [threading.Thread(target=self.broker.work, args=(i, model, web, self.stop))
                   for i, model in enumerate(models)]
        for worker in workers:
            worker.start()
        self.assertTrue(finish_workers(self.broker, workers, timeout=WATCHDOG))
        self.assertTrue(all(not worker.is_alive() for worker in workers))
        self.assertEqual(sum(model.calls for model in models), 25)
        self.assertTrue(all(f.result(0)[0] == 200 for f in jobs))
        self.assertEqual(self.broker.history.n, 25)
        self.assertEqual([o.events["200"] for o in self.owners], [13, 12])
        self.assertFalse(self.broker.taken or any(self.broker.queues))
        self.assertTrue(all(not hasattr(f, "ahead649") for f in jobs))

    def test_cleanup_steps_are_independent_and_keep_the_first_failure(self):
        events = []
        first = KeyboardInterrupt()

        def effect(label, error=None):
            def operation(**kwargs):
                events.append(label)
                if "timeout" in kwargs:
                    self.assertGreater(kwargs["timeout"], 0)
                if error is not None:
                    raise error
            return operation

        thread = SimpleNamespace(join=effect("worker", RuntimeError()), is_alive=lambda: False)
        listener = SimpleNamespace(join=effect("listener"), is_alive=lambda: False)
        live = SimpleNamespace(drain=effect("drain", ValueError()))
        unstarted = SimpleNamespace(server_close=effect("unstarted"))
        with patch.object(self.broker, "retire", effect("retire", first)), \
                patch("serve275.gc.unfreeze", effect("unfreeze", TypeError())), \
                self.assertRaises(KeyboardInterrupt) as caught:
            finish_workers(self.broker, [thread], sockets=[live, unstarted],
                           listeners=[listener], frozen=True, timeout=WATCHDOG)
        self.assertIs(caught.exception, first)
        self.assertEqual(events, ["retire", "worker", "drain", "unstarted", "listener", "unfreeze"])
        notes = " ".join(first.__notes__)
        for cause in ("RuntimeError", "ValueError", "TypeError"):
            self.assertIn(cause, notes)

    def test_owner_exception_survives_drain_and_retire_failures(self):
        first = SystemExit()
        with patch("serve275.drain", side_effect=ValueError), \
                patch.object(self.broker, "retire", side_effect=RuntimeError), \
                patch("serve275.gc.unfreeze") as unfreeze, self.assertRaises(SystemExit) as caught:
            try:
                raise first
            finally:
                finish_workers(self.broker, [], frozen=True, timeout=WATCHDOG)
        self.assertIs(caught.exception, first)
        unfreeze.assert_called_once_with()
        self.assertIn("ValueError", " ".join(first.__notes__))
        self.assertIn("RuntimeError", " ".join(first.__notes__))

    def test_blocked_retirement_or_worker_has_a_finite_wait_budget(self):
        entered, release, finished = threading.Event(), threading.Event(), threading.Event()

        def blocked():
            entered.set()
            try:
                release.wait(WATCHDOG)
            finally:
                finished.set()

        joins = []
        thread = SimpleNamespace(join=lambda timeout: joins.append(timeout), is_alive=lambda: True)
        try:
            with patch.object(self.broker, "retire", blocked), patch("serve275.gc.unfreeze") as unfreeze, \
                    self.assertRaises(TimeoutError) as caught:
                finish_workers(self.broker, [thread], frozen=True, timeout=.03)
            self.assertTrue(entered.is_set())
            self.assertFalse(finished.is_set())
            self.assertEqual(len(joins), 1)
            self.assertGreater(joins[0], 0)
            self.assertLessEqual(joins[0], .03)
            self.assertIn("retirement", str(caught.exception))
            unfreeze.assert_called_once_with()
        finally:
            release.set()
            self.assertTrue(finished.wait(WATCHDOG))

    def test_busy_admission_lock_does_not_make_drain_wait_forever(self):
        result = []
        worker = threading.Thread(target=lambda: result.append(drain(self.broker, .01)))
        with self.broker.lock:
            worker.start()
            worker.join(WATCHDOG)
            self.assertFalse(worker.is_alive())
        self.assertEqual(result, [False])

    def test_online_and_offline_wrappers_propagate_original_worker_exits(self):
        original = serve275.joint
        for mode, fault in [("online", SystemExit()), ("offline", KeyboardInterrupt())]:
            def fail():
                raise fault

            lane = SimpleNamespace(backend=SimpleNamespace(_slot=SimpleNamespace()), serve=fail)

            def launch(run):
                serve275.joint(web, self.owners[0].cfg, run, lambda: nullcontext(([lane], {})),
                               [0, 0], 5, "241", threading.Event(), prime=True)

            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp, \
                    redirect_stderr(io.StringIO()), patch("stream753.install"):
                root = Path(tmp)
                with self.assertRaises(type(fault)) as caught:
                    if mode == "online":
                        launch(root)
                    else:
                        order = root / "input.jsonl"
                        order.touch()
                        with patch.dict(sys.modules, torch=SimpleNamespace()), \
                                patch("serve275.main", side_effect=lambda options: launch(options.run)):
                            offline752.run_orders([(order, "serial")], "fixture", root / "fixture", root)
                self.assertIs(caught.exception, fault)
                self.assertIs(serve275.joint, original)
                receipt = root / ("exit.json" if mode == "online" else "summary.json")
                report = json.loads(receipt.read_bytes())
                self.assertFalse(report["stopped_cleanly"])
                self.assertEqual(report["errors"], [type(fault).__name__])
                self.assertEqual(report["failure_type"], type(fault).__name__)
                self.assertEqual(report["model_cleanup"], "closed")

    def test_timed_out_worker_keeps_its_model_and_blocks_reuse_even_after_it_returns(self):
        self._verify_live_model_retention(interrupt_start=False)

    def test_interruption_after_thread_start_cannot_lose_the_running_worker(self):
        self._verify_live_model_retention(interrupt_start=True)

    def _verify_live_model_retention(self, interrupt_start):
        # Exercise the real joint startup, teardown and exit.json writer. The
        # sole fake lane holds a reference to model data until the test releases it.
        entered, release = threading.Event(), threading.Event()
        starts, closes, workers = [], [], []
        primary = RuntimeError("setup failed with an active worker")

        def blocked(*_):
            workers.append(threading.current_thread())
            entered.set()
            if not release.wait(WATCHDOG):
                raise AssertionError("owner was not released")

        def fail(*_):
            self.assertTrue(entered.wait(WATCHDOG))
            raise primary

        original_start = threading.Thread.start

        def start(thread):
            original_start(thread)
            if interrupt_start and thread.name == "worker0":
                fail()

        @contextmanager
        def load():
            starts.append(threading.get_ident())
            live = SimpleNamespace(metadata=self.owners[0].cfg, _engine=SimpleNamespace())
            lane = SimpleNamespace(backend=SimpleNamespace(_slot=SimpleNamespace()),
                                   serve=lambda: nullcontext(live))
            try:
                yield [lane], {}
            finally:
                closes.append((threading.get_ident(), any(w.is_alive() for w in workers)))

        def bounded(*args, **kwargs):
            return finish_workers(*args, timeout=.03, **kwargs)

        with tempfile.TemporaryDirectory() as tmp, patch.object(serve275, "_retained_owner", None), \
                patch.object(threading.Thread, "start", start), \
                patch.object(Broker, "work", blocked), patch.object(Broker, "switch", fail), \
                patch("serve275.finish_workers", bounded), patch("profile616.setup_worker"), \
                patch("profile616.active", return_value=False), patch("stream762.stats", return_value={}), \
                patch("stream753.install", return_value=SimpleNamespace(read=lambda: {})):
            root = Path(tmp)
            try:
                with self.assertRaises(RuntimeError) as caught:
                    serve275.joint(web, self.owners[0].cfg, root, load, [0, 0], 5, "241", threading.Event())
                self.assertIs(caught.exception, primary)
                self.assertEqual(starts, [threading.get_ident()])
                self.assertEqual(closes, [])
                self.assertTrue(workers[0].is_alive())
                self.assertIsNotNone(serve275._retained_owner)
                report = json.loads((root / "exit.json").read_bytes())
                self.assertFalse(report["stopped_cleanly"])
                self.assertTrue(report["restart_required"])
                self.assertEqual(report["model_cleanup"], "retained")
                self.assertEqual(report["live_workers"], 1)
                self.assertEqual(report["failure_type"], "RuntimeError")
                self.assertIn("TimeoutError", " ".join(primary.__notes__))
                with self.assertRaisesRegex(RuntimeError, "restart"), serve275.DirectOwner(load, [], {}):
                    self.fail("second load should not execute")
            finally:
                release.set()
                for worker in workers:
                    worker.join(WATCHDOG)
            self.assertTrue(all(not w.is_alive() for w in workers))
            self.assertEqual(closes, [])
            with self.assertRaisesRegex(RuntimeError, "restart"), serve275.DirectOwner(load, [], {}):
                self.fail("the late return must not authorize reuse")
            self.assertEqual(len(starts), 1)
            # Test-only disposal of the synthetic owner, after its worker has exited.
            serve275._retained_owner.__exit__(None, None, None)
            self.assertEqual(closes, [(threading.get_ident(), False)])

    def test_join_alone_is_not_proof_that_the_lane_has_finished(self):
        report, finished = {}, threading.Event()
        worker = SimpleNamespace(ident=1, is_alive=lambda: False)
        with patch.object(serve275, "_retained_owner", None), self.assertRaises(TimeoutError):
            with serve275.DirectOwner(nullcontext, [worker], report, [finished]):
                pass
        self.assertEqual(report["model_cleanup"], "retained")
        self.assertTrue(report["restart_required"])

    def test_unstarted_listener_is_closed_without_waiting_for_serve_forever(self):
        calls = []
        unstarted = threading.Thread(target=lambda: None)
        socket = SimpleNamespace(drain=lambda: self.fail("shutdown would wait forever"),
                                 server_close=lambda: calls.append("closed"))
        self.assertTrue(finish_workers(self.broker, [unstarted], sockets=[socket], listeners=[unstarted]))
        self.assertEqual(calls, ["closed"])

    def test_normal_owner_closes_on_loading_thread_and_is_not_retained(self):
        phases = []
        @contextmanager
        def load():
            phases.append(("enter", threading.get_ident()))
            try:
                yield
            finally:
                phases.append(("exit", threading.get_ident()))

        for _ in range(2):
            report = {}
            with serve275.DirectOwner(load, [], report):
                pass
            self.assertEqual(report, {"model_cleanup": "closed"})
        self.assertEqual(phases, [("enter", threading.get_ident()), ("exit", threading.get_ident())] * 2)
        self.assertIsNone(serve275._retained_owner)

    def test_model_and_report_write_exceptions_cannot_mask_the_first_error(self):
        primary = KeyboardInterrupt()
        report = {}

        @contextmanager
        def broken():
            try:
                yield
            finally:
                raise RuntimeError("model close")

        def fail_write(*_):
            raise OSError("disk")

        with patch.object(serve275, "_retained_owner", None), self.assertRaises(KeyboardInterrupt) as caught:
            try:
                with serve275.DirectOwner(broken, [], report):
                    raise primary
            finally:
                serve275.save_exit(fail_write, None, report)
        self.assertIs(caught.exception, primary)
        self.assertEqual(report["model_cleanup"], "failed")
        self.assertTrue(report["restart_required"])
        self.assertEqual(report["failure_type"], "KeyboardInterrupt")
        self.assertIn("RuntimeError", " ".join(primary.__notes__))
        self.assertIn("OSError", " ".join(primary.__notes__))
        with self.assertRaises(OSError):
            serve275.save_exit(fail_write, None, {})


if __name__ == "__main__":
    unittest.main()
