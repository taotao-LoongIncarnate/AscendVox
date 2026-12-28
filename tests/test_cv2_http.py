"""Real loopback HTTP tests with synthetic, interruptible PCM generators."""
from contextlib import closing, contextmanager, ExitStack, redirect_stderr
import http.client as http
import io
import json
from pathlib import Path
from queue import Full
import socket
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    arg = sys.argv.index("--stage")
    ROOT = Path(sys.argv[arg+1]).resolve(strict=True)
    del sys.argv[arg:arg+2]
sys.path.insert(0, str(ROOT / "app" if (ROOT / "app/core").is_dir() else ROOT))

from benchmarks import tts
from core.batching.streams import StreamBatcher
from serving.tts import Busy, TTSHTTPServer


HEADERS = {"Content-Type": "application/json"}
PCM = b"\x00\x01" * 2400


class Model:
    sample_rate = 24000

    def __init__(self):
        self.calls = []
        self.blocked, self.release, self.closed = (threading.Event() for _ in range(3))

    def list_available_spks(self):
        return ["demo"]

    def synthesize(self, text, *, mode, voice, stream=False, speed=1., instruct_text="", seed=None):
        self.calls.append((text, mode, voice, stream, speed, instruct_text, seed))
        try:
            if text == "empty":
                return
            if text == "busy":
                raise Busy
            if text == "invalid":
                raise ValueError("private input")
            if text == "fail":
                raise RuntimeError("private path")
            if text == "odd":
                yield b"a"
            if text != "wait":
                yield PCM
            if text in {"wait", "pause"}:
                self.blocked.set()
                if not self.release.wait(5):
                    raise TimeoutError
            if text == "truncate":
                raise RuntimeError("private path")
            if text == "wrong":
                yield None
            yield PCM
        finally:
            self.closed.set()


@contextmanager
def running(**limits):
    model = Model()
    with TTSHTTPServer(model, port=0, **limits) as server:
        thread = threading.Thread(target=server.serve_forever, args=(.01,))
        thread.start()
        try:
            yield server
        finally:
            model.release.set()
            server.shutdown()
            thread.join()


def body(text="您好", **opts):
    return json.dumps({"text": text, "voice": "demo", **opts}).encode()


def send(server, payload=None, path=None, headers=None):
    with closing(http.HTTPConnection(*server.server_address, timeout=3)) as conn:
        conn.request("GET" if path else "POST", path or "/v1/tts", payload,
                     HEADERS if headers is None else headers)
        response = conn.getresponse()
        with response:
            return response.status, response.read()


class HTTP(unittest.TestCase):
    def test_routes_and_modes(self):
        with running() as s:
            status, data = send(s, path="/health")
            self.assertEqual((status, json.loads(data)), (200, {"status": "ready", "sample_rate": 24000}))
            self.assertEqual(json.loads(send(s, path="/v1/voices")[1]), {"voices": ["demo"]})
            self.assertEqual(send(s, path="/health?query")[0], 404)
            self.assertEqual(send(s, path="/studio")[0], 404)
            for args in ({}, {"mode": "cross_lingual", "speed": .5},
                         {"mode": "sft", "speed": 2, "seed": 0},
                         {"mode": "instruct2", "instruct_text": "轻声", "stream": True, "seed": 2**63-1}):
                self.assertEqual(send(s, body(**args)), (200, PCM * 2))
            self.assertEqual(s.model.calls[0], ("您好", "zero_shot", "demo", False, 1., "", None))
            self.assertEqual(s.model.calls[-1], ("您好", "instruct2", "demo", True, 1., "轻声", 2**63-1))

    def test_studio_upload_controls_need_authenticated_form_routes(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "synthetic"
            path.write_bytes(b"fixture-only\n")
            for forms, auth in ((False, True), (True, False), (True, True)):
                with running(studio=True, cosyvoice_api=forms, token_file=path if auth else None) as s:
                    status, html = send(s, path="/studio")
                    self.assertEqual(status, 200)
                    enabled = b"true" if forms and auth else b"false"
                    self.assertIn(b'data-upload="' + enabled + b'"', html)
                    self.assertNotIn(b"fixture-only", html)

    def test_optional_upstream_forms(self):
        path = "/inference_sft"
        fields = b"tts_text=Thank+you&spk_id=demo&stream=true&speed=1&temperature=1.0&seed=9"
        headers = {"Content-Type": "application/x-www-form-urlencoded"}
        with running() as s:
            self.assertEqual(send(s, fields, path=path, headers=headers)[0], 404)
        with running(cosyvoice_api=True) as s:
            self.assertEqual(send(s, fields, path=path, headers=headers), (200, PCM * 2))
            self.assertEqual(s.model.calls[-1], ("Thank you", "sft", "demo", True, 1., "", 9))
            self.assertEqual(send(s, fields + b"&seed=0", path=path, headers=headers)[0], 400)
            self.assertEqual(send(s, fields, headers=headers)[0], 415)

    def test_request_local_voice(self):
        wav = b"RIFF" + bytes(4) + b"WAVE" + b"\n\r\0\xff" * 20000
        prompt = "Akwaaba!"
        received = []

        def capture(**params):
            received.append((params.pop("prompt_wav").read(), params))
            yield PCM

        with running(cosyvoice_api=True) as s:
            s.model.synthesize = capture
            for mode in ("zero_shot", "cross_lingual", "instruct2"):
                fields = {"tts_text": "Accra", "stream": "True"}
                if mode == "zero_shot":
                    fields["prompt_text"] = prompt
                elif mode == "instruct2":
                    fields["instruct_text"] = "轻声"
                payload = b"".join(
                    f'--ABC\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
                    for k, v in fields.items())
                payload += (b'--ABC\r\nContent-Disposition: form-data; name="prompt_wav"; filename="unused"\r\n'
                            b'Content-Type: application/octet-stream\r\n\r\n' + wav + b"\r\n--ABC--\r\n")
                with closing(http.HTTPConnection(*s.server_address, timeout=3)) as conn:
                    conn.request("POST", "/inference_" + mode, payload,
                                 {"Content-Type": 'multipart/form-data; boundary="ABC"'})
                    with conn.getresponse() as reply:
                        self.assertEqual((reply.status, reply.read()), (200, PCM))
                        self.assertEqual(reply.getheader("Content-Type"), "audio/raw")
                        self.assertEqual(reply.getheader("X-Format"), "pcm-int16")
                raw, args = received[-1]
                self.assertEqual((raw, args["text"], args["voice"], args["mode"]), (wav, "Accra", "", mode))
                self.assertEqual(args["prompt_text"], fields.get("prompt_text", ""))
                self.assertEqual(args["instruct_text"], fields.get("instruct_text", ""))
            self.assertEqual(json.loads(send(s, path="/v1/voices")[1]), {"voices": ["demo"]})

    def test_first_packet_precedes_completion(self):
        with running() as s, closing(http.HTTPConnection(*s.server_address, timeout=3)) as conn:
            conn.request("POST", "/v1/tts", body("pause", stream=True), HEADERS)
            with conn.getresponse() as response:
                self.assertEqual(response.status, 200)
                self.assertEqual(response.getheader("Content-Type"), "audio/pcm")
                self.assertEqual(response.getheader("X-Sample-Rate"), "24000")
                self.assertTrue(response.chunked)
                self.assertIsNone(response.getheader("Content-Length"))
                self.assertEqual(response.read1(), PCM)
                self.assertFalse(s.model.closed.is_set())
                s.model.release.set()
                self.assertEqual(response.read(), PCM)
                self.assertTrue(s.model.closed.is_set())

    def test_benchmark_observes_truncation(self):
        with running() as s:
            target = tts.endpoint("http://127.0.0.1:%s" % s.server_port)
            opts = dict(headers=HEADERS, target=target, timeout=3, buffer_ms=80)
            for stream in (False, True):
                trial = tts.request(body(stream=stream), **opts)
                self.assertFalse(trial.error)
                self.assertEqual(trial.metrics["audio_s"], .2)
            for text in ("truncate", "wrong"):
                trial = tts.request(body(text, stream=True), **opts)
                self.assertEqual(trial.error, "IncompleteRead")

    def test_request_limits_and_types(self):
        with running(max_body=180, max_chars=5) as s:
            for payload in (b"", b"\xff", b"{}", b'{"text":"a","text":"b","voice":"demo"}',
                            body(" "), body("\ud800"), body("a\0"), body(mode="other"), body(voice="unknown"),
                            body(voice=["demo"]), body(mode="instruct2"), body(instruct_text="wrong"),
                            body(stream=1), body(seed=True), body(speed=True), body(seed=-1),
                            body(seed=2**63), body(stream=True, speed=2), body(speed=.4), body(speed=2.1),
                            body(speed=float("nan")), body(prompt_wav="local-path")):
                self.assertEqual(send(s, payload)[0], 400)
            for payload in (body("123456"), b"x" * 181):
                self.assertEqual(send(s, payload)[0], 413)
            for headers in ({}, {"Content-Type": "text/plain"}, {**HEADERS, "Transfer-Encoding": "chunked"},
                            {**HEADERS, "Content-Encoding": "gzip"}):
                self.assertEqual(send(s, body(), headers=headers)[0], 415)
            self.assertEqual(s.model.calls, [])

    def test_malformed_framing_and_read_timeout(self):
        with running(io_timeout=.15) as s:
            for extra, expected in ((b"", 411), (b"Content-Length: x\r\n", 400),
                                    (b"Content-Length: 1\r\nContent-Length: 1\r\n", 400),
                                    (b"Content-Length: 4\r\n", 408)):
                with socket.create_connection(s.server_address, timeout=2) as conn:
                    conn.sendall(b"POST /v1/tts HTTP/1.1\r\nHost: localhost\r\n"
                                 b"Content-Type: application/json\r\n" + extra + b"\r\n")
                    with http.HTTPResponse(conn) as response:
                        response.begin()
                        self.assertEqual(response.status, expected)
            self.assertEqual(s.model.calls, [])

    def test_token_and_safe_errors(self):
        self.assertRaises(ValueError, TTSHTTPServer, Model(), "0.0.0.0", 0)
        with tempfile.TemporaryDirectory() as work, redirect_stderr(io.StringIO()) as errors:
            path = Path(work) / "synthetic"
            with self.assertRaisesRegex(ValueError, "^invalid token file$"):
                TTSHTTPServer(Model(), port=0, token_file=path)
            path.write_bytes(b"bad value\n")
            self.assertRaises(ValueError, TTSHTTPServer, Model(), port=0, token_file=path)
            path.write_bytes(b"fixture-only\n")
            with running(token_file=path, studio=True) as s:
                status, page = send(s, path="/studio")
                self.assertEqual(status, 200)
                self.assertIn(b"/v1/tts", page)
                self.assertNotIn(b"fixture-only", page)
                auth = {**HEADERS, "Authorization": "Bearer fixture-only"}
                for path in ("/health", "/v1/voices"):
                    self.assertEqual(send(s, path=path)[0], 401)
                    self.assertEqual(send(s, path=path, headers=auth)[0], 200)
                self.assertEqual(send(s, body(), headers={**HEADERS, "Authorization": "Bearer no"})[0], 401)
                self.assertFalse(s.model.calls)
                for text, status in (("empty", 502), ("odd", 502), ("invalid", 400),
                                     ("busy", 429), ("fail", 500)):
                    got, raw = send(s, body(text), headers=auth)
                    self.assertEqual(got, status)
                    self.assertNotIn(b"private", raw)
                    self.assertNotIn(b"fixture-only", raw)
                self.assertEqual(send(s, body(), headers=auth)[0], 200)
            self.assertEqual(errors.getvalue(), "")

    def test_disconnect_cancels_before_resuming_generator(self):
        with running() as s, closing(http.HTTPConnection(*s.server_address, timeout=3)) as conn:
            conn.request("POST", "/v1/tts", body("pause", stream=True), HEADERS)
            with conn.getresponse() as response:
                self.assertEqual(response.read1(), PCM)
                self.assertTrue(s.model.blocked.wait(1))
                with s.gate:
                    job, = s.active.values()
            self.assertTrue(job.cancel.wait(1))
            s.model.release.set()
            self.assertTrue(s.model.closed.wait(1))
            self.assertEqual(send(s, body())[0], 200)

    def test_running_timeout_does_not_free_busy_slot(self):
        with running(timeout=.15, queue_size=0) as s:
            self.assertEqual(send(s, body("wait"))[0], 504)
            self.assertTrue(s.model.blocked.is_set())
            self.assertEqual(send(s, body())[0], 429)
            self.assertFalse(s.model.closed.is_set())
            s.model.release.set()
            self.assertTrue(s.model.closed.wait(1))

    def test_concurrency_and_pending_cancel(self):
        with running(concurrency=2, queue_size=0) as s, \
                closing(http.HTTPConnection(*s.server_address, timeout=3)) as first:
            first.request("POST", "/v1/tts", body("wait"), HEADERS)
            self.assertTrue(s.model.blocked.wait(1))
            self.assertEqual(send(s, body())[0], 200)
            s.model.release.set()
            with first.getresponse() as response:
                self.assertEqual(response.read(), PCM)
        with running(queue_size=1) as s, closing(http.HTTPConnection(*s.server_address, timeout=3)) as first:
            first.request("POST", "/v1/tts", body("wait"), HEADERS)
            self.assertTrue(s.model.blocked.wait(1))
            with closing(http.HTTPConnection(*s.server_address, timeout=3)) as second:
                second.request("POST", "/v1/tts", body("queued"), HEADERS)
                with s.gate:
                    self.assertTrue(s.gate.wait_for(lambda: len(s.queue) == 1, 1))
                    job, = s.queue
            self.assertTrue(job.cancel.wait(1))
            s.model.release.set()
            with first.getresponse() as response:
                self.assertEqual(response.read(), PCM)
            self.assertEqual(len(s.model.calls), 1)

    def test_timeout_after_first_packet_is_not_success(self):
        with running(timeout=.15) as s:
            with self.assertRaises(http.IncompleteRead) as caught:
                send(s, body("pause", stream=True))
            self.assertEqual(caught.exception.partial, PCM)
            s.model.release.set()
            self.assertTrue(s.model.closed.wait(1))

    def test_full_decoder_queue_is_overload(self):
        def overloaded(**_):
            raise Full("private decoder state")

        with running() as s:
            s.model.synthesize = overloaded
            status, raw = send(s, body())
            self.assertEqual((status, json.loads(raw)), (429, {"error": "busy"}))

    def test_backend_exit_does_not_remove_service_capacity(self):
        def synthesize(**kwargs):
            if kwargs["stream"]:
                yield PCM
            raise SystemExit("private decoder state")

        with running(timeout=.5, queue_timeout=.5) as s:
            original = s.model.synthesize
            s.model.synthesize = synthesize
            status, raw = send(s, body())
            self.assertEqual((status, json.loads(raw)), (500, {"error": "synthesis_failed"}))
            with self.assertRaises(http.IncompleteRead) as error:
                send(s, body(stream=True))
            self.assertEqual(error.exception.partial, PCM)
            s.model.synthesize = original
            self.assertEqual(send(s, body()), (200, PCM * 2))

    def test_drip_stream_cannot_extend_overall_deadline(self):
        with running(timeout=.2) as s:
            def synthesize(**_):
                try:
                    for _ in range(40):
                        yield PCM
                        s.model.release.wait(.02)
                finally:
                    s.model.closed.set()

            s.model.synthesize = synthesize
            with self.assertRaises(http.IncompleteRead) as error:
                send(s, body(stream=True))
            self.assertTrue(0 < len(error.exception.partial) < len(PCM)*40)
            self.assertTrue(s.model.closed.wait(1))

    def test_decoder_wait_cancels_on_timeout_or_disconnect(self):
        for close_peer in (False, True):
            release = threading.Event()
            active = threading.Event()

            def produce(items):
                active.set()
                release.wait(3)
                yield items

            with closing(StreamBatcher(produce, 1)) as batcher, running(
                    timeout=2 if close_peer else .2, queue_size=0) as s:
                previous = s.model.synthesize

                def synthesize(**_):
                    try:
                        yield PCM
                        yield from batcher.stream(PCM)
                    finally:
                        s.model.closed.set()

                s.model.synthesize = synthesize
                try:
                    with closing(http.HTTPConnection(*s.server_address, timeout=3)) as connection:
                        connection.request("POST", "/v1/tts", body(stream=True), HEADERS)
                        with connection.getresponse() as response:
                            self.assertEqual(response.read1(), PCM)
                            self.assertTrue(active.wait(1))
                            if not close_peer:
                                self.assertRaises(http.IncompleteRead, response.read)
                    self.assertTrue(s.model.closed.wait(1))
                    with s.gate:
                        self.assertTrue(s.gate.wait_for(lambda: not s.active, 1))
                    # The HTTP worker can serve a new client even while the old decoder returns.
                    s.model.synthesize = previous
                    self.assertEqual(send(s, body())[0], 200)
                finally:
                    release.set()

    def test_slow_reader_applies_backpressure_then_closes(self):
        with running(io_timeout=.2) as s, closing(http.HTTPConnection(*s.server_address, timeout=3)) as conn:
            generated = []

            def synthesize(**kwargs):
                packet = bytes(1024 * 1024)
                try:
                    for i in range(64):
                        generated.append(i)
                        yield packet
                finally:
                    s.model.closed.set()

            s.model.synthesize = synthesize
            conn.connect()
            conn.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
            conn.request("POST", "/v1/tts", body(stream=True), HEADERS)
            self.assertTrue(s.model.closed.wait(2))
            self.assertTrue(0 < len(generated) < 64)

    def test_connection_cap_before_reading_body(self):
        with running(queue_size=0) as s, ExitStack() as stack:
            for _ in range(9):
                stack.enter_context(socket.create_connection(s.server_address, timeout=2))
            with socket.create_connection(s.server_address, timeout=2) as sock, http.HTTPResponse(sock) as r:
                r.begin()
                self.assertEqual(r.status, 503)
            self.assertEqual(s.model.calls, [])

    def test_handler_start_failure_does_not_poison_shutdown(self):
        with running() as s:
            with patch("threading.Thread.start", side_effect=RuntimeError("no threads")):
                with socket.create_connection(s.server_address, timeout=2) as sock, http.HTTPResponse(sock) as r:
                    r.begin()
                    self.assertEqual(r.status, 503)
            self.assertFalse(s._connections)
            self.assertFalse(s._reading)

    def test_queue_expiry_and_drain(self):
        for drain in (False, True):
            with running(queue_timeout=.35, queue_size=1) as s, \
                    closing(http.HTTPConnection(*s.server_address, timeout=3)) as first, \
                    closing(http.HTTPConnection(*s.server_address, timeout=3)) as second:
                first.request("POST", "/v1/tts", body("wait"), HEADERS)
                self.assertTrue(s.model.blocked.wait(1))
                second.request("POST", "/v1/tts", body("queued"), HEADERS)
                with s.gate:
                    self.assertTrue(s.gate.wait_for(lambda: len(s.queue) == 1, 1))
                self.assertEqual(send(s, body())[0], 429)
                if drain:
                    s.drain()
                    self.assertEqual(send(s, path="/health")[0], 503)
                with second.getresponse() as response:
                    self.assertEqual(response.status, 503 if drain else 504)
                s.model.release.set()
                with first.getresponse() as response:
                    self.assertEqual(response.read(), PCM)
                self.assertEqual(len(s.model.calls), 1)


if __name__ == "__main__":
    unittest.main()
