"""Deterministic races at the two-listener admission boundary. Private socket pair, no model or NPU."""
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext, redirect_stdout
import io
import json
import os
from pathlib import Path
import queue
import socket
import sys
import tempfile
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    index = sys.argv.index("--stage")
    ROOT = Path(sys.argv[index + 1]).resolve(strict=True)
    del sys.argv[index:index+2]
APP = ROOT / "app"
LIVE = APP / "live812"
sys.path[:0] = [str(APP if (APP / "core").is_dir() else ROOT), str(APP),
                str(LIVE), str(LIVE / "c288/engine/b2_serve")]
import local_http as server
import runtime18
import transport812
from core.scheduler import take_ready
from runtime18 import Queue18

# Wall-clock timeouts here guard only against broken synchronization in a test.
# All judgement of service deadlines uses the explicit clock below.
WATCHDOG = 5


class ReplyDrain(unittest.TestCase):
    def test_stop_wakes_input_without_closing_the_accepted_write(self):
        replies = transport812.Replies()
        reading, writing, release = [threading.Event() for _ in range(3)]
        service, peer = socket.socketpair()
        with service, peer, ThreadPoolExecutor(2) as pool:
            service.settimeout(2*WATCHDOG)
            peer.settimeout(WATCHDOG)

            def exchange():
                with replies.connection(service) as live, replies.writing() as active:
                    self.assertTrue(live and active)
                    reading.set()
                    self.assertEqual(service.recv(1), b"")
                    writing.set()
                    self.assertTrue(release.wait(2*WATCHDOG))
                    service.sendall(b"accepted")

            handler = pool.submit(exchange)
            try:
                self.assertTrue(reading.wait(WATCHDOG))
                drain = pool.submit(replies.drain)
                self.assertTrue(writing.wait(WATCHDOG))
                self.assertFalse(drain.done())
                with replies.writing() as late:
                    self.assertFalse(late)
                self.assertEqual(replies.count, 1)
            finally:
                peer.shutdown(socket.SHUT_WR)
                release.set()
            handler.result(WATCHDOG)
            drain.result(WATCHDOG)
            self.assertEqual(peer.recv(8), b"accepted")
            self.assertFalse(replies.clients or replies.count)


class ListenerLaunch(unittest.TestCase):
    """Drive the real HTTP handoff with one connection credit and a fake socket."""
    def setUp(self):
        self.listener = server.LocalServer.__new__(server.LocalServer)
        self.listener.capacity = threading.BoundedSemaphore(1)
        self.listener.ctrl = NS(replies=transport812.Replies())
        self.started, self.closed, self.errors = [], [], []
        self.listener.finish_request = lambda sock, _: self.started.append(sock)
        self.listener.shutdown_request = self.closed.append
        self.enterContext(patch.object(threading, "excepthook", self.errors.append))

    def tearDown(self):
        self.assertFalse(self.errors)
        self.assertFalse(self.listener.ctrl.replies.clients)
        self.assertTrue(self.listener.capacity.acquire(False))
        self.assertFalse(self.listener.capacity.acquire(False))
        self.listener.capacity.release()

    def test_constructor_failure_returns_credit(self):
        failure = RuntimeError("thread construction")
        with patch.object(threading, "Thread", side_effect=failure), self.assertRaises(RuntimeError) as raised:
            self.listener.process_request(object(), None)
        self.assertIs(raised.exception, failure)
        self.assertFalse(self.started or self.closed)

    def test_interrupt_before_bootstrap_cannot_start_a_stale_handler(self):
        self.interrupted(False, KeyboardInterrupt())

    def test_interrupt_after_bootstrap_cannot_release_credit_twice(self):
        self.interrupted(True, SystemExit())

    def interrupted(self, started, failure):
        start = threading.Thread.start
        workers = []

        def interrupt(worker):
            workers.append(worker)
            if started:
                start(worker)
            raise failure

        with patch.object(threading.Thread, "start", interrupt), self.assertRaises(type(failure)) as raised:
            self.listener.process_request(object(), None)
        self.assertIs(raised.exception, failure)
        if not started:
            workers[0].start()
        workers[0].join(WATCHDOG)
        self.assertFalse(workers[0].is_alive())
        # BaseServer owns shutdown after a failed launch. The abandoned
        # handler must never read, close, or account for that socket.
        self.assertFalse(self.started or self.closed)

    def test_successful_start_is_tracked_before_delayed_handler_runs(self):
        interrupted = threading.Event()

        class Socket:
            def shutdown(self, direction):
                if direction == socket.SHUT_RD:
                    interrupted.set()

        request, workers = Socket(), []
        with patch.object(threading.Thread, "start", lambda worker: workers.append(worker)):
            self.listener.process_request(request, None)
        replies = self.listener.ctrl.replies
        with ThreadPoolExecutor(1) as pool:
            draining = pool.submit(replies.drain)
            try:
                self.assertTrue(interrupted.wait(WATCHDOG))
                self.assertEqual(replies.clients, {request})
                self.assertFalse(draining.done())
                self.assertFalse(self.listener.capacity.acquire(False))
            finally:
                workers[0].start()
                workers[0].join(WATCHDOG)
            draining.result(WATCHDOG)
        self.assertFalse(self.started or workers[0].is_alive())
        self.assertEqual(self.closed, [request])

    def test_closed_listener_does_not_hand_off_a_socket_or_lose_its_slot(self):
        self.listener.ctrl.replies.drain()
        request = object()
        with patch.object(threading.Thread, "start", side_effect=AssertionError("late worker")):
            self.listener.process_request(request, None)
        self.assertFalse(self.started)
        self.assertEqual(self.closed, [request])

    def test_started_handler_holds_credit_through_response(self):
        entered, release, workers, busy = threading.Event(), threading.Event(), [], []
        first, second = object(), NS(sendall=busy.append)

        def finish(sock, addr):
            workers.append(threading.current_thread())
            entered.set()
            release.wait(WATCHDOG)

        self.listener.finish_request = finish
        self.listener.process_request(first, None)
        try:
            self.assertTrue(entered.wait(WATCHDOG))
            self.assertTrue(workers[0].daemon)
            self.assertEqual(self.listener.ctrl.replies.clients, {first})
            self.listener.process_request(second, None)
            self.assertTrue(busy[0].startswith(b"HTTP/1.0 503 Busy"))
            self.assertEqual(self.closed, [second])
        finally:
            release.set()
            if workers:
                workers[0].join(WATCHDOG)
        self.assertEqual(self.closed, [second, first])


class ControlledReady(threading.Event):
    """The test can make wait() time out while the owner keeps a device row."""
    def __init__(self):
        super().__init__()
        self.waiting = threading.Event()
        self.release = threading.Event()
        self.completions = 0
        self.timed_out = False

    def wait(self, timeout=None):
        self.budget = timeout
        self.waiting.set()
        if not self.release.wait(WATCHDOG):
            raise AssertionError("test did not settle the request")
        return not self.timed_out and self.is_set()

    def expire(self):
        self.timed_out = True
        self.release.set()

    def set(self):
        self.completions += 1
        super().set()
        self.release.set()


class Admission(unittest.TestCase):
    def setUp(self):
        self.now = 100.
        self.enterContext(patch.object(server, "now", lambda: self.now))
        self.ctrl = server.Controller(NS(queue_size=2, batch_size=2, wait_ms=0))
        self.ctrl.status = "ready"
        self.calls = []

    def tearDown(self):
        pending = self.ctrl.health()
        self.ctrl.close("stopping")
        for _, thread in self.calls:
            thread.join(WATCHDOG)
            self.assertFalse(thread.is_alive())
        self.assertEqual((pending["outstanding"], pending["queue"]), (0, 0))
        self.assertEqual(self.ctrl.stats["admitted"],
                         sum(self.ctrl.stats["http_" + str(s)] for s in (200, 422, 503, 504)))

    def job(self, rid, lifetime=1.):
        return server.Job(rid, "en", b"\x01\x00", self.now, self.now + lifetime,
                          ready=ControlledReady(), over18="fast")

    def submit(self, job):
        responses = queue.Queue()

        def run():
            try:
                responses.put(self.ctrl.submit(job))
            except BaseException as exc:
                responses.put(exc)

        thread = threading.Thread(target=run, daemon=True)
        self.calls.append((responses, thread))
        thread.start()
        self.assertTrue(job.ready.waiting.wait(WATCHDOG))
        return responses

    def expect_error(self, job, status, reason):
        with self.assertRaises(server.RequestError) as ctx:
            self.ctrl.submit(job)
        self.assertEqual((ctx.exception.status, ctx.exception.code), (status, reason))
        self.assertEqual(job.ready.completions, 0)

    def test_queued_timeout_frees_capacity_and_id(self):
        first, other = self.job("q"), self.job("other", 3.)
        waiting = self.submit(first)
        reply = self.submit(other)
        self.expect_error(self.job("q"), 409, "duplicate_active_id")
        self.expect_error(self.job("extra"), 429, "queue_full")
        self.now += 1.
        first.ready.expire()
        self.assertEqual(waiting.get(timeout=WATCHDOG).status, 504)
        self.assertEqual(first.response[0], 504)
        self.assertEqual(first.ready.completions, 1)
        self.assertEqual(list(self.ctrl.queue), [other])
        replacement = self.job("q")
        latest = self.submit(replacement)
        self.assertEqual(self.ctrl.take(), [other, replacement])
        self.ctrl.finish(other, 200)
        self.ctrl.finish(replacement, 200)
        self.assertEqual([out.get(timeout=WATCHDOG)[0] for out in (reply, latest)], [200, 200])
        self.assertEqual(self.ctrl.stats["queue_full"], 1)
        self.assertEqual(self.ctrl.stats["http_timeouts"], 1)

    def test_inference_timeout_retains_ownership_until_completion(self):
        job = self.job("inflight")
        response = self.submit(job)
        self.assertEqual(self.ctrl.take(), [job])
        self.assertEqual(job.ready.budget, 1.)
        self.now = job.deadline
        job.ready.expire()
        self.assertEqual(response.get(timeout=WATCHDOG).status, 504)
        self.assertIsNone(job.response)
        self.expect_error(self.job(job.id), 409, "duplicate_active_id")
        # A success assembled before the deadline can race with publication.
        self.ctrl.finish(job, 200, text="must not escape")
        self.assertEqual(job.response[0], 504)
        self.assertNotIn("text", job.response[1])
        self.assertEqual(job.ready.completions, 1)
        self.assertEqual(self.ctrl.stats["http_200"], 0)
        self.assertEqual(self.ctrl.stats["http_504"], 1)

    def test_worker_expiry_includes_equality_and_preserves_fifo(self):
        jobs = [self.job("expired"), self.job("ok", 2.)]
        expired, ok = map(self.submit, jobs)
        self.now += 1.
        self.assertEqual(self.ctrl.take(), jobs[1:])
        self.ctrl.finish(jobs[1], 200)
        self.assertEqual([out.get(timeout=WATCHDOG)[0] for out in (expired, ok)], [504, 200])
        self.assertEqual([j.ready.completions for j in jobs], [1, 1])
        self.assertEqual(self.ctrl.stats["http_timeouts"], 0)

    def test_expiry_even_if_the_waiter_has_not_run(self):
        job = self.job("boundary")
        reply = self.submit(job)
        self.ctrl.take()
        self.now = job.deadline
        self.ctrl.finish(job, 200)
        self.assertEqual(reply.get(timeout=WATCHDOG)[0], 504)
        self.assertEqual(job.ready.completions, 1)

    def test_refuse_expired_arrival_before_queueing(self):
        job = self.job("expired", 0.)
        self.expect_error(job, 504, "deadline_exceeded")
        self.assertEqual(self.ctrl.stats["expired_before_admission"], 1)
        self.assertFalse(job.ready.waiting.is_set())

    def test_retry_does_not_lose_owner_to_stale_callback(self):
        old, new = self.job("same"), self.job("same")
        previous = self.submit(old)
        self.assertEqual(self.ctrl.take(), [old])
        self.ctrl.finish(old, 200)
        self.assertEqual(previous.get(timeout=WATCHDOG)[0], 200)
        reply = self.submit(new)
        self.assertEqual(self.ctrl.take(), [new])
        with self.assertRaisesRegex(RuntimeError, "ownership"):
            self.ctrl.finish(old, 200)
        self.assertIs(self.ctrl.active.get(new.id), new)
        self.ctrl.finish(new, 200)
        self.assertEqual(reply.get(timeout=WATCHDOG)[0], 200)
        self.assertEqual([old.ready.completions, new.ready.completions], [1, 1])
        with self.assertRaisesRegex(RuntimeError, "reuse"):
            self.ctrl.submit(old)

    def test_drain_admits_no_new_requests_and_preserves_existing(self):
        busy, waiting = self.job("running"), self.job("queued")
        a = self.submit(busy)
        self.ctrl.take()
        b = self.submit(waiting)
        self.ctrl.request_drain()
        self.assertEqual(self.ctrl.health()["state"], "draining")
        self.expect_error(self.job("blocked"), 503, "not_ready")
        self.ctrl.finish(busy, 200)
        self.assertEqual(self.ctrl.take(), [waiting])
        self.ctrl.finish(waiting, 200)
        self.assertEqual([out.get(timeout=WATCHDOG)[0] for out in (a, b)], [200, 200])
        self.ctrl.close("stopping")
        self.assertEqual(self.ctrl.health()["state"], "stopping")
        self.expect_error(self.job("blocked"), 503, "not_ready")

    def test_engine_failure_settles_waiters_once(self):
        busy, waiting = self.job("a"), self.job("b")
        a = self.submit(busy)
        self.ctrl.take()
        b = self.submit(waiting)
        self.ctrl.close("engine_failed")
        self.ctrl.close("engine_failed")
        for job, reply in ((busy, a), (waiting, b)):
            self.assertEqual(reply.get(timeout=WATCHDOG)[0], 503)
            self.assertEqual(job.ready.completions, 1)
        self.assertEqual(self.ctrl.health()["state"], "engine_failed")

    def test_auxiliary_prefetch_preserves_timeout_and_drain(self):
        jobs = [self.job("a"), self.job("b", 2.)]
        a, b = map(self.submit, jobs)
        staged = []
        front = NS(ready=lambda items: True, ctrl=NS(switch793="W"),
                   prime=lambda items, full, source: staged.extend(items))
        # Run the production FIFO reservation path. The auxiliary stream itself
        # is the only stub. A pending row must stay live even when HTTP expires.
        pipe = Queue18.__new__(Queue18)
        pipe.__dict__.update(c=self.ctrl, pending=None, front=front, mode="fast",
                             meta=self.ctrl.stats, step=1, minimum=2, maximum=16,
                             allow_one=True, arm783="stage", full=True, delay=0.)
        with patch("runtime18.now", lambda: self.now):
            pipe.offer(1, 4, 1)
            self.assertEqual(staged, jobs)
            self.assertFalse(self.ctrl.queue)
            self.now += 1.
            jobs[0].ready.expire()
            self.assertEqual(a.get(timeout=WATCHDOG).status, 504)
            self.ctrl.request_drain()
            self.assertEqual(self.ctrl.health()["outstanding"], 2)
            claimed, _, detail = pipe.take()
            self.assertTrue(detail["dual"])
            self.assertEqual(claimed, jobs)
            for job in claimed:
                self.ctrl.finish(job, 200)
        self.assertEqual(b.get(timeout=WATCHDOG)[0], 200)
        self.assertEqual([j.response[0] for j in jobs], [504, 200])
        self.assertEqual([j.ready.completions for j in jobs], [1, 1])


class FakeEngine:
    """Model and graph handles only. Controller.run, Shapes, admission and FIFO are real."""
    original = False
    _wide22 = (1, 2, 4, 8, 16)

    def __init__(self, memory, fail_warm):
        self.fail_warm = fail_warm
        self.syncs, self.scrubbed, self.reserved = 0, [], []
        self.audio11, self.slots = [], {}
        self.acc = NS(memory_allocated=memory)
        self.args = NS(decoder_mode="graph",decoder_slots=16,buckets=(12,10,8,6,5,4,3,2,1))
        self.host = dict(cube19=dict(mask=0,captures=16,
                         wide22=dict(captures={w:1 for w in self._wide22})))
        self._encoder_opt = NS(enable_live8=lambda _: {},qk9={},graphs={},checked8=set(),
            cfg=dict(graph=True,graph_limit=16),meta=dict(live8=dict(method22="fake"),sha256="fake"))

    def sync(self):
        self.syncs += 1

    def infer(self,items):
        def slot(width):
            graph = object()
            return NS(b=width,graph=graph,graph10=graph,graph19=object(),a=self.args,children={},
                      addresses=lambda: (width,),kv_ptrs=(width,),stats=dict(frames=288,prefill_checks=133))
        width = len(items)
        key = server.Shapes.key(width)
        if key not in self.slots:
            root = self.slots[key] = slot(width)
            root.children = {w:slot(w) for w in self.args.buckets if w<width}
            self._encoder_opt.graphs["pair",width,288,1280] = object()
            self._encoder_opt.checked8.add(width)
            if self.fail_warm and width==3:
                raise RuntimeError("failed graph capture")
        return [dict(language_token="<|en|>",auto_language=False) for _ in items], {}


class Owner(unittest.TestCase):
    @contextmanager
    def run_owner(self, *, fail_warm=False, fail_probe=False, fail_second=False):
        cfg = NS(batch_size=16,queue_size=128,warm_shapes=range(1,17),max_shapes=16,
                 warmup_batches=1,wait_ms=0,tail_idle=0)
        ctrl = server.Controller(cfg)
        ready, reading, resume = (threading.Event() for _ in range(3))

        def memory():
            if ctrl.status=="ready" and ctrl.batch_index==1:
                reading.set()
                if not resume.wait(WATCHDOG):
                    raise AssertionError("snapshot was not released")
            return ctrl.batch_index

        engine = FakeEngine(memory,fail_warm)

        def pipeline(owner,_engine,_widths):
            pipe = Queue18.__new__(Queue18)
            def scrub(kind):
                engine.scrubbed.append((kind,engine.syncs))
            def prime(jobs,full,source):
                pipe.front.pending = (tuple(jobs),)
                pipe.front.lead801.ticket = (tuple(jobs),)
            # Inspect the auxiliary reservation after cleanup using an external
            # observer. The real engine must relinquish its own references.
            lead = NS(roots=dict(engine.slots),ticket=None,ids=NS(zero_=lambda:scrub("drafts")),
                      host=NS(zero_=lambda:scrub("order")))
            front = NS(ctrl=NS(switch793="W"),e=engine,t=NS(inference_mode=nullcontext),
                       pending=None,lead801=lead,scrub=lambda:scrub("audio"),
                       ready=lambda jobs:True,prime=prime)
            pipe.__dict__.update(c=owner,pending=None,meta=Counter(),select783=lambda:None,
                                 arm783="stage",front=front,minimum=4,maximum=16,
                                 full=True,step=1,delay=0.,allow_one=True)
            engine.pipe18 = engine.observer = pipe
            return pipe

        def inference(eng,items,send):
            rows = eng.infer(items)
            for i,item in enumerate(items):
                if fail_second and i==1:
                    engine.reserved = self.queue(ctrl,"q1","q2","q3","q4")
                    eng.pipe18.offer(1,len(items),1)
                    self.assertIsNotNone(eng.pipe18.pending)
                    raise RuntimeError("second row failed")
                item.tokens9 = (250,)
                send(i,"fixture",1)
            return rows

        def finish():
            if fail_probe:
                raise OSError("cannot write GC report")

        modules = dict(
            enc_opt=NS(Policy11=lambda *_:NS(meta={},ran18=False,active=False)),
            adaptive=NS(AdaptiveBackend=FakeEngine,AdaptiveStep=NS(_ready_patched=True),check19=lambda _:{}),
            first_visible=NS(install=lambda _:None,BatchTrace=lambda *_:NS(infer=inference,stages=lambda _:{})),
        )
        env = dict(WHISPER_BLOCK="1",WHISPER_EARLY="1",WHISPER_VISIBLE="1",W5_JOIN="off",ASR_802="off")
        with ExitStack() as stack:
            for context in (patch.dict(sys.modules,modules),patch.dict(os.environ,env),
                    patch.object(server,"now",lambda:100.),patch.object(runtime18,"now",lambda:100.),
                    patch.object(server,"warm9",lambda _:{}),patch.object(runtime18,"Queue18",pipeline),
                    patch.object(server,"Probe781",lambda:NS(begin=lambda:None,finish=finish)),
                    patch.object(transport812,"require_routes",lambda *_:None),
                    patch.object(transport812,"publish",lambda _:ready.set()),redirect_stdout(io.StringIO())):
                stack.enter_context(context)
            worker = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            warm = [NS(lang="en",pcm=b"\x01\x00") for _ in range(16)]
            future = worker.submit(ctrl.run,engine,warm,dict(parity_count=8))
            try:
                if not fail_warm and not ready.wait(WATCHDOG):
                    if future.done():
                        future.result()
                    self.fail("server never became ready")
                yield ctrl,engine,future,reading
            finally:
                ctrl.request_drain()
                resume.set()
                with ctrl.gate:
                    ctrl.gate.notify_all()
                future.exception(timeout=WATCHDOG)

    def queue(self, ctrl, *ids):
        jobs = [server.Job(rid,"en",b"\x01\x00",100.,101.,ready=ControlledReady(),over18="fast",
                           quant11=True,fast9=True,w10=True) for rid in ids]
        with ctrl.gate:
            for job in jobs:
                server.admit(ctrl,job,server.RequestError,clock=server.now)
        return jobs

    def test_memory_query_cannot_hold_the_admission_lock(self):
        with self.run_owner() as (ctrl,engine,future,reading):
            first, = self.queue(ctrl,"one")
            self.assertTrue(reading.wait(WATCHDOG))
            self.assertTrue(first.ready.is_set())
            self.assertTrue(ctrl.gate.acquire(False),"backend probe blocks both listeners")
            try:
                self.assertEqual(ctrl.health()["outstanding"],0)
                self.assertIs(ctrl.health()["backend_active"],True)
                self.assertEqual(ctrl.health()["shapes"]["memory_allocated_bytes"],0)
                second, = self.queue(ctrl,"two")
            finally:
                ctrl.gate.release()
        future.result()
        self.assertEqual([j.response[0] for j in (first,second)],[200,200])
        self.assertEqual(ctrl.stats["batches"],2)
        self.assertIs(ctrl.health()["backend_active"],False)
        self.assertEqual(ctrl.health()["shapes"]["memory_allocated_bytes"],2)
        self.assertFalse(engine.slots or ctrl.active or ctrl.queue)

    def test_probe_write_error_cannot_leak_graphs_or_report_a_clean_stop(self):
        with self.run_owner(fail_probe=True) as (ctrl,engine,future,_):
            self.assertEqual(ctrl.health()["shapes"]["graph_slots"],109)
        with self.assertRaisesRegex(OSError,"GC report"):
            future.result()
        self.assertEqual(len(engine.slots),0)
        self.assertEqual(ctrl.health()["state"],"engine_failed")
        self.assert_released(engine)

    def assert_released(self, engine):
        pipe = engine.observer
        self.assertIsNone(pipe.pending)
        self.assertIsNone(pipe.front.pending)
        self.assertIsNone(pipe.front.lead801.ticket)
        self.assertEqual(len(pipe.front.lead801.roots),0)
        self.assertFalse(hasattr(engine,"pipe18"))
        self.assertEqual(sorted(k for k,_ in engine.scrubbed),["audio","drafts","order"])
        self.assertTrue(all(n>0 for _,n in engine.scrubbed))

    def test_unconsumed_ticket_must_not_look_like_a_clean_shutdown(self):
        with self.run_owner() as (ctrl,engine,future,_):
            engine.pipe18.front.lead801.ticket = ("unconsumed",)
        with self.assertRaisesRegex(RuntimeError,"reservation"):
            future.result()
        self.assert_released(engine)
        self.assertEqual(len(engine.slots),0)
        self.assertEqual(ctrl.health()["state"],"engine_failed")

    def test_capture_failure_releases_partial_graphs(self):
        with self.run_owner(fail_warm=True) as (ctrl,engine,future,_):
            with self.assertRaisesRegex(RuntimeError,"graph capture"):
                future.result(timeout=WATCHDOG)
        self.assertEqual(len(engine.slots),0)
        self.assertEqual(ctrl.health()["state"],"engine_failed")

    def test_backend_failure_after_early_reply_settles_only_the_remainder(self):
        with self.run_owner(fail_second=True) as (ctrl,engine,future,_):
            jobs = self.queue(ctrl,"first","second")
            with self.assertRaisesRegex(RuntimeError,"second row"):
                future.result(timeout=WATCHDOG)
        self.assertEqual([j.response[0] for j in jobs],[200,503])
        self.assertEqual([j.ready.completions for j in jobs],[1,1])
        self.assertEqual([j.response[0] for j in engine.reserved],[503]*4)
        self.assertEqual([j.ready.completions for j in engine.reserved],[1]*4)
        self.assertEqual(ctrl.health()["state"],"engine_failed")
        self.assertIs(ctrl.health()["backend_active"],True)
        self.assertFalse(engine.slots or ctrl.active or ctrl.queue)
        self.assert_released(engine)


class Launcher(unittest.TestCase):
    def lifecycle(self):
        start = dict(ports=[18080,18081],model="weights",model_id="own",
                     calibration="inputs",route="W_stage,D")
        reg = dict(model_id="own",weights_sha256="weights",native_ready=True,
                   route=start["route"],calibration_inputs="inputs")
        ready = dict(run_id="worker",model="own",weights_sha256="weights",
                     route812=start["route"],ports812=start["ports"][:],
                     calibration_inputs="inputs",registration=reg,
                     outstanding=0,queue=0,backend_active=False,state="ready")
        final = dict(ready,state="stopping",registration=reg.copy(),
                     shapes=dict(roots=[],graph_slots=0,bank_graphs=0),
                     stats=dict(admitted=2,http_200=1,http_504=1,http_timeouts=1))
        summary = dict(state="service_stopped",kind="local_whisper_service",
                       run_id="worker",final_health=final)
        return start,ready,summary

    def test_check_both_lifecycle_boundaries_and_all_terminal_statuses(self):
        from serving.short import _verify_shutdown
        start,ready,summary = self.lifecycle()
        _verify_shutdown(start,ready,summary)
        for fault in (dict(backend_active=True),dict(backend_active=0),dict(queue=1),
                      dict(outstanding=1),dict(state="engine_failed"),dict(run_id="old"),
                      dict(weights_sha256="other"),dict(model="other"),dict(registration=None),
                      dict(ports812=[18081,18080]),dict(calibration_inputs="other"),
                      dict(route812="W_flow,A"),dict(stats={"admitted":2,"http_200":1}),
                      dict(stats={"admitted":1,"http_200":True}),
                      dict(shapes={"roots":[1],"graph_slots":1,"bank_graphs":1})):
            with self.subTest(fault=fault), self.assertRaises(RuntimeError):
                _verify_shutdown(start,ready,dict(summary,final_health=dict(summary["final_health"],**fault)))
        ready.pop("registration")
        summary["final_health"].pop("registration")
        with self.assertRaisesRegex(RuntimeError,"registration"):
            _verify_shutdown(start,ready,summary)
        ready["model"] = summary["final_health"]["model"] = start["model_id"] = "naijavox"
        _verify_shutdown(start,ready,summary)

    def test_launcher_publishes_failure_when_summary_is_for_a_different_owner(self):
        from serving import short
        start,ready,summary = self.lifecycle()
        summary["run_id"] = "stale"
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp).resolve()
            bound = NS(data=NS(digest="inputs"),scope=nullcontext,prepare=lambda _:None,
                       key=start["model_id"],sha=start["model"])
            a = NS(check=False,run=root/"run",weights=root/"model.safetensors",
                   calibration=root/"startup",ports=start["ports"],bound=bound,fallback=False)
            def fake_driver():
                short.write_once(a.run,"ready.json",ready)
                session = a.run/"state/session"
                session.mkdir(parents=True)
                short.write_once(session,"summary.json",summary)
            for context in (patch.object(short,"configure",lambda _:None),
                            patch.object(short,"validate",lambda:dict(outputs={},sources={})),
                            patch.object(short,"exclusive",nullcontext),patch.object(os,"umask"),
                            patch.object(os,"chdir"),patch.object(sys,"path",sys.path[:]),
                            patch.object(sys,"argv",sys.argv[:]),patch.dict(sys.modules,driver=NS(main=fake_driver))):
                stack.enter_context(context)
            with self.assertRaisesRegex(RuntimeError,"lifecycle"):
                short.run_owner(a,NS(graph_key="plan",kernels=[]))
            result = json.loads((a.run/"exit.json").read_bytes())
            self.assertTrue(result["ready"])
            self.assertFalse(result["drained"])


class WaitPolicy(unittest.TestCase):
    def run_wait(self, jobs, on_wait):
        now = [0.]
        queue = deque(NS(start=0., deadline=deadline) for deadline in jobs)
        expired, waits = [], []

        class Condition:
            def __enter__(self): return self
            def __exit__(self, *exc): pass

            def wait(self, seconds):
                waits.append(seconds)
                now[0] += seconds
                on_wait(queue)

        ready = take_ready(queue, Condition(), threading.Event(), 4, .5, lambda: now[0], expired.append)
        return ready, expired, waits

    def test_cancelled_only_waiter_does_not_leave_a_stale_delay(self):
        ready, expired, waits = self.run_wait([1.], lambda q: q.clear())
        self.assertFalse(ready or expired)
        self.assertEqual(waits, [.1])

    def test_shorter_deadline_behind_the_head_bounds_wait(self):
        ready, expired, waits = self.run_wait([1., .0625], lambda q: None)
        self.assertFalse(waits or expired)
        self.assertEqual([j.deadline for j in ready], [1., .0625])


if __name__ == "__main__":
    unittest.main(verbosity=2)
