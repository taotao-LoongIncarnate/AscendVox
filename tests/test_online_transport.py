"""Two real loopback ports, cancellation, model pinning and shutdown."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from hashlib import sha256
from http.client import HTTPConnection, HTTPResponse
from io import BytesIO
import json
import socket
import threading
from time import perf_counter
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from test_online_replay import fixtures, loopback
from sdk.ascend import ShortSession, RecognitionError


class DelayedFirst:
    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()
        self.done = threading.Event()
        self.jobs = []

    def __call__(self, ctrl, token):
        while not ctrl.stop.is_set():
            for job in ctrl.take():
                self.jobs.append((len(job.pcm),job.draft9))
                job.dispatch8 = perf_counter()
                if not self.entered.is_set():
                    self.entered.set()
                    self.release.wait(10)
                ctrl.finish(job,200,language=job.lang,text="fixture",tokens9=[token],
                            token_count=1,eos=True,truncated=False,accepted9=0)
                self.done.set()


def raw_call(port, key):
    with closing(HTTPConnection("127.0.0.1",port,timeout=10)) as conn:
        conn.request("POST","/v1/transcribe",b"\x01\x00",
                     {"Content-Type":"application/octet-stream","X-Request-Id":key,
                      "X-Language":"fr","X-Interim":"0"})
        r = conn.getresponse()
        return r.status, json.loads(r.read())


class Transport(unittest.TestCase):
    def setUp(self):
        case = fixtures.ModelBoundary()
        case.setUp()
        self.addCleanup(case.doCleanups)
        self.bound = case.plan()

    def test_duplicate_on_second_listener_and_drain_both(self):
        backend = DelayedFirst()
        with loopback(self.bound,emulate=backend) as (ports,ctrl), ThreadPoolExecutor(1) as pool:
            first = pool.submit(raw_call,ports[0],"x")
            try:
                self.assertTrue(backend.entered.wait(5))
                status,body = raw_call(ports[1],"x")
                self.assertEqual((status,body["error"]), (409,"duplicate_active_id"))
                ctrl.request_drain()
                for port in ports:
                    status,body = raw_call(port,"different")
                    self.assertEqual((status,body["error"]), (503,"not_ready"))
                self.assertEqual(ctrl.health()["outstanding"], 1)
            finally:
                backend.release.set()
            self.assertEqual(first.result(5)[0], 200)
        self.assertEqual(ctrl.stats["admitted"],1)
        self.assertEqual(ctrl.stats["duplicate_active_id"],1)
        self.assertEqual(ctrl.stats["http_200"],1)
        self.assertFalse(ctrl.replies.count or ctrl.replies.clients)

    def test_reset_and_close_interrupt_wait_without_reusing_backend_row(self):
        for action in ("reset","close"):
            backend = DelayedFirst()
            with self.subTest(action=action), loopback(self.bound,emulate=backend) as (ports,ctrl), \
                    ShortSession(ports[0],"fr",timeout=12.) as speaker, ThreadPoolExecutor(1) as pool:
                pending = pool.submit(speaker.feed,b"\x01\x00"*1500)
                try:
                    self.assertTrue(backend.entered.wait(5))
                    getattr(speaker,action)()
                    with self.assertRaisesRegex(RecognitionError,"cancelled"):
                        pending.result(3)
                    self.assertEqual(ctrl.health()["outstanding"],1)
                finally:
                    backend.release.set()
                self.assertTrue(backend.done.wait(5))
                if action=="reset":
                    result = speaker.feed(b"\x02\x00"*50,final=True)
                    self.assertEqual(result.samples,50)
                    self.assertEqual(backend.jobs,[(3000,()),(100,())])
                else:
                    with self.assertRaisesRegex(RuntimeError,"closed"):
                        speaker.feed(b"\x02\x00"*50,final=True)

    def test_owner_change_cannot_split_an_utterance(self):
        with loopback(self.bound) as (ports,ctrl), ShortSession(ports[1],"fr") as speaker:
            self.assertIsNone(speaker.model_id)
            speaker.feed(b"\x00\x00"*30)
            self.assertEqual(speaker.model_id,self.bound.key)
            ctrl.run_id = "replacement"
            with self.assertRaises(RecognitionError) as ctx:
                speaker.feed(b"\x00\x00"*50,final=True)
            self.assertEqual(ctx.exception.status,409)
            self.assertEqual(ctx.exception.partial["error"],"service_owner_mismatch")
            self.assertEqual(ctrl.stats["admitted"],1)
            self.assertEqual(speaker.feed(b"\x01\x00"*22,final=True).samples,22)

    def test_stop_interrupts_partial_uploads_but_preserves_the_admitted_reply(self):
        backend = DelayedFirst()
        with loopback(self.bound, emulate=backend) as (ports,ctrl), ThreadPoolExecutor(2) as pool, \
                ExitStack() as stack:
            def partial(port, key):
                conn = stack.enter_context(closing(HTTPConnection("127.0.0.1",port,timeout=3)))
                conn.request("POST","/v1/transcribe",b"\1\0",{
                    "Content-Type":"application/octet-stream", "Content-Length":"4096",
                    "X-Language":"fr", "X-Request-Id":key})
                return conn

            # An independent truncated upload remains a 400 before shutdown.
            bad = partial(ports[0], "cut")
            bad.sock.shutdown(socket.SHUT_WR)
            with bad.getresponse() as reply:
                self.assertEqual((reply.status,json.loads(reply.read())["error"]), (400,"short_body"))

            active = pool.submit(raw_call, ports[0], "assigned")
            both = threading.Event()
            try:
                self.assertTrue(backend.entered.wait(5))
                writing = ctrl.replies.writing
                partials = 0

                @contextmanager
                def observed():
                    nonlocal partials
                    with writing() as admitted:
                        if admitted:
                            with ctrl.replies.gate:
                                partials += 1
                                if partials == 2:
                                    both.set()
                        yield admitted

                with patch.object(ctrl.replies, "writing", observed):
                    pending = [partial(port, f"upload{i}") for i,port in enumerate(ports)]
                    self.assertTrue(both.wait(5))
                    ctrl.request_drain()
                    draining = pool.submit(ctrl.replies.drain)
                    for i, conn in enumerate(pending):
                        with conn.getresponse() as reply:
                            value = json.loads(reply.read())
                            self.assertEqual((reply.status,value["error"],value["request_id"]),
                                             (503,"not_ready",f"upload{i}"))
                            self.assertEqual(reply.headers.get("Retry-After"), "1")
                    self.assertFalse(draining.done())
                    self.assertEqual(ctrl.stats["admitted"], 1)
            finally:
                backend.release.set()
            self.assertEqual(active.result(5)[0], 200)
            draining.result(5)
            self.assertFalse(ctrl.replies.clients or ctrl.replies.count)
            self.assertEqual(ctrl.stats["http_200"], 1)

    def test_shutdown_flushes_replies_and_closes_idle_keep_alive(self):
        connections = []
        with loopback(self.bound) as (ports,ctrl):
            for port in ports:
                conn = HTTPConnection("127.0.0.1", port, timeout=3.)
                self.addCleanup(conn.close)
                conn.request("GET","/readyz")
                reply = conn.getresponse()
                self.assertEqual(reply.status,200)
                # Leave response bytes unread on the client until after drain.
                connections.append((conn,reply))
            self.assertEqual(len(ctrl.replies.clients),2)
        self.assertFalse(ctrl.replies.clients or ctrl.replies.count)
        for conn,reply in connections:
            self.assertEqual(json.loads(reply.read())["state"],"ready")
            self.assertEqual(conn.sock.recv(1),b"")
        with ctrl.replies.writing() as admitted:
            self.assertFalse(admitted)
        ctrl.replies.drain()


class Scripted:
    sock = None

    def __init__(self):
        self.changes = {}

    def request(self, method, path, body, headers):
        self.headers = headers
        self.data = dict(ok=True,eos=True,truncated=False,port773=1111,
                         model_id="naijavox",run_id="owner",request_id=headers["X-Request-Id"],
                         preview804=headers["X-Interim"]=="1",pcm_sha256=sha256(body).hexdigest(),
                         language="en",tokens=[11],tokens9=[11],token_count=1,accepted9=0,
                         text="word",timing_ms={},fold802=["D",8,0,-1])

    def getresponse(self):
        value = json.dumps(dict(self.data,**self.changes)).encode()
        head = f"HTTP/1.1 200 OK\r\nContent-Length: {len(value)}\r\n\r\n".encode()
        response = HTTPResponse(NS(makefile=lambda _: BytesIO(head + value)))
        response.begin()
        return response

    def close(self):
        pass


class Session(unittest.TestCase):
    def test_failed_socket_close_cannot_keep_prefix_or_hide_recognition_error(self):
        wire = Scripted()
        with patch("sdk.ascend.HTTPConnection",return_value=wire), ShortSession(1111,"en") as speaker:
            speaker.feed(b"\x01\x00"*80)
            wire.changes = dict(eos=False)
            with patch.object(wire,"close",side_effect=OSError("socket cleanup failed")):
                with self.assertRaises(RecognitionError) as result:
                    speaker.feed(b"\x02\x00",final=True)
            self.assertTrue(any("OSError" in note for note in result.exception.__notes__))
            wire.changes = {}
            self.assertEqual(speaker.feed(b"\x02\x00",final=True).samples,1)
            self.assertNotIn("X-Run-Id",wire.headers)
            self.assertNotIn("X-Draft9",wire.headers)

    def test_invalid_finals_and_wrong_drafts_clear_context(self):
        for fault in (dict(tokens=[True]),dict(tokens9=[12]),dict(token_count=True),
                      dict(text=" "),dict(eos=False),dict(possible_cap=True),
                      dict(fold802=["D",6,0,1]),dict(accepted9=2),dict(accepted9=True),
                      dict(accepted9=1,tokens=[12],tokens9=[12]),
                      dict(run_id="other"),dict(model_id="lv3-"+"f"*64)):
            wire = Scripted()
            with self.subTest(fault=fault), patch("sdk.ascend.HTTPConnection",return_value=wire), \
                    ShortSession(1111,"en") as speaker:
                speaker.feed(b"\x01\x00")
                wire.changes = fault
                with self.assertRaises(RecognitionError):
                    speaker.feed(b"\x00\x00",final=True)
                self.assertEqual(wire.headers["X-Draft9"],"11")
                self.assertEqual(wire.headers["X-Run-Id"],"owner")
                self.assertEqual(wire.headers["X-Model-Id"],"naijavox")
                wire.changes = {}
                self.assertEqual(speaker.feed(b"\x02\x00",final=True).samples,1)
                self.assertNotIn("X-Run-Id",wire.headers)
                self.assertNotIn("X-Draft9",wire.headers)

    def test_empty_commit_never_proposes_draft(self):
        wire = Scripted()
        with patch("sdk.ascend.HTTPConnection",return_value=wire), ShortSession(1111,"en") as speaker:
            speaker.feed(b"\x01\x00"*64000)
            self.assertEqual(speaker.feed(b"",final=True).samples,64000)
            self.assertNotIn("X-Draft9",wire.headers)
            with self.assertRaises(ValueError):
                speaker.feed(b"",final=True)
            wire.changes = dict(text="",tokens=[],tokens9=[],token_count=0)
            self.assertFalse(speaker.feed(b"\x00\x00").text)
            with self.assertRaises(RecognitionError):
                speaker.feed(b"",final=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
