"""Bounded, local speech service contracts. No accelerator or export required."""
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from io import BytesIO
import json
from pathlib import Path
import socket
import sys
from threading import Barrier, Event, Thread
from time import monotonic
from types import SimpleNamespace as NS
import unittest
import wave

if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    sys.path.insert(0, str(Path(sys.argv[i + 1]).resolve(strict=True)))
    del sys.argv[i:i + 2]
elif "--installed" in sys.argv:
    sys.argv.remove("--installed")
    import ascendvox
    ascendvox.list_models()
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serving.speech_http import Server, RECORDINGS, STREAMS
from serving.speech_queue import Batcher, Job, Limits, RequestError

try:
    import numpy
except ImportError:
    numpy = None


class Double:
    profile = "packed"
    model_id = "0" * 64
    frame_seconds = .08
    sample_rate = 16000
    minimum_samples = 160
    max_batch = 8

    def __init__(self, family="nemotron"):
        self.ref = NS(family=family)
        self.enter, self.release = Event(), Event()
        self.release.set()
        self.opens = []
        self.groups = []

    def validate_transcription(self, *, language=None):
        if language not in (None, "fr"):
            raise ValueError("language")

    def transcribe(self, values, *, batch_size, return_hypotheses, **options):
        self.groups.append([len(x) for x in values])
        self.enter.set()
        if not self.release.wait(5) or not return_hypotheses or batch_size != len(values):
            raise RuntimeError("unexpected call")
        return [NS(text=str(len(x)), y_sequence=(7,), timestamp=(2,), stop="end_of_audio",
                   execution=NS(profile="packed")) for x in values]

    def open_stream(self, *, language):
        self.validate_transcription(language=language)
        stop = Event()
        self.opens.append(stop)
        return NS(samples=0, close=stop.set)

    def stream_step(self, entries):
        result = []
        for s, data, final in entries:
            if data.startswith(b"failure!"):
                raise RuntimeError("session state must be discarded")
            s.samples += len(data) // 2
            result.append(NS(text=str(s.samples), new_ids=(2,), new_frames=(1,), final=final,
                             samples=s.samples, encoded_frames=1))
        return result


def wav(n=1600, rate=16000):
    out = BytesIO()
    with wave.open(out, "wb") as fp:
        fp.setparams((1, 2, rate, 0, "NONE", ""))
        fp.writeframes(b"\r\n"*n)
    return out.getvalue()


def form(*items):
    data = bytearray()
    for k, v in items:
        name = f'name="{k}"' + ('; filename="../client.wav"' if k == "file" else "")
        data.extend(f"--boundary\r\nContent-Disposition: form-data; {name}\r\n\r\n".encode())
        data.extend(v if isinstance(v, bytes) else v.encode())
        data.extend(b"\r\n")
    return bytes(data + b"--boundary--\r\n"), {"Content-Type": "multipart/form-data; boundary=boundary"}


class AdmissionTest(unittest.TestCase):
    @unittest.skipIf(numpy is None, "requires NumPy")
    def test_fixed_width_pads_silence_and_returns_only_live_rows(self):
        with self.assertRaisesRegex(ValueError, "shape grouping"):
            Limits(fixed_width=True)
        model = Double("parakeet")
        model.profile = "graph"
        model.recording_extent = lambda n: 128
        checked = []
        transcribe = model.transcribe

        def recording(values, **opts):
            checked.append([int(v.sum()) for v in values])
            return transcribe(values, **opts)

        model.transcribe = recording
        queue = Batcher(model, Limits(batch_size=3, group_shapes=True, fixed_width=True, wait_ms=0))
        self.addCleanup(queue.close)
        self.assertEqual(queue.transcribe(numpy.ones(321)).text, "321")
        self.assertEqual(checked, [[321, 0, 0]])
        self.assertEqual(model.groups, [[321, 160, 160]])
        counts = queue.metrics()["counts"]
        self.assertEqual((counts["completed"], counts["padding_rows"], counts["padding_frames"]), (1, 2, 256))

    def test_matching_graphs_keep_oldest_and_expire_lookahead(self):
        limits = Limits(batch_size=3, group_shapes=True, wait_ms=0)
        with self.assertRaises(ValueError):
            Limits(group_shapes=1)
        with self.assertRaisesRegex(ValueError, "Parakeet"):
            Batcher(Double(), limits)
        model = Double("parakeet")
        with self.assertRaisesRegex(ValueError, "graph"):
            Batcher(model, limits)
        model.profile = "graph"
        model.recording_extent = lambda n: n // 10
        queue = Batcher(model, limits)
        self.addCleanup(queue.close)
        with queue.gate:
            now = monotonic()
            tasks = [Job(str(i), b"x", {}, now-3, now+30, bucket=n)
                     for i, n in enumerate((1, 3, 1, 1, 2, 1, 2, 3, 2))]
            tasks[3].deadline = now-1
            queue.queue.extend(tasks)
            self.assertEqual([j.id for j in queue._take()], ["0", "2", "5"])
            self.assertEqual(tasks[3].failure.status, 504)
            self.assertEqual([j.id for j in queue._take()], ["1", "7"])
            self.assertEqual([j.id for j in queue._take()], ["4", "6", "8"])
            self.assertFalse(queue.queue)
        self.assertEqual(queue.transcribe(b"x"*23).text, "23")

    def create(self, **kwargs):
        self.model = Double()
        self.queue = Batcher(self.model, Limits(**kwargs))
        self.addCleanup(self.queue.close)
        self.addCleanup(self.model.release.set)
        return self.queue

    def test_shared_owner_restores_order_and_guards_prompts(self):
        queue = self.create(batch_size=4, wait_ms=500)
        with self.assertRaises(RequestError):
            queue.transcribe(b"x", language=[])
        gate = Barrier(4)

        def run(n):
            gate.wait(5)
            return queue.transcribe(b"x"*n, language="fr" if n % 2 else None).text
        with ThreadPoolExecutor(4) as pool:
            self.assertEqual(list(pool.map(run, range(1, 5))), list("1234"))
        self.assertEqual(sorted(sorted(g) for g in self.model.groups), [[1, 3], [2, 4]])
        self.assertEqual(queue.metrics()["counts"]["max_width"], 2)
        queue.close()
        self.assertFalse(queue.metrics()["ready"])
        with self.assertRaisesRegex(RequestError, "not_ready"):
            queue.transcribe(b"x")

    def test_queue_backpressure_and_abandonment(self):
        queue = self.create(queue_size=1, batch_size=1, timeout=1)
        self.model.release.clear()
        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(queue.transcribe, b"a")
            self.assertTrue(self.model.enter.wait(3))
            second = pool.submit(queue.transcribe, b"ab")
            with queue.gate:
                self.assertTrue(queue.gate.wait_for(lambda: queue.queue, timeout=3))
            with self.assertRaisesRegex(RequestError, "queue_full"):
                queue.transcribe(b"abc")
            with self.assertRaisesRegex(RequestError, "deadline_exceeded"):
                first.result(timeout=4)
            with self.assertRaisesRegex(RequestError, "deadline_exceeded"):
                second.result(timeout=4)
            self.model.release.set()
        queue.close()
        self.assertEqual(queue.metrics()["active"], 0)
        self.assertEqual(self.model.groups, [[1]])

    def test_deadline_cannot_resume_uncertain_stream(self):
        queue = self.create(batch_size=1, timeout=.4)
        key = queue.open_stream()
        self.model.release.clear()
        with ThreadPoolExecutor(1) as pool:
            first = pool.submit(queue.transcribe, b"xx")
            self.assertTrue(self.model.enter.wait(3))
            with self.assertRaisesRegex(RequestError, "deadline_exceeded"):
                queue.push(key, 0, bytes(10), final=False)
            self.model.release.set()
            self.assertTrue(self.model.opens[0].wait(3))
            self.assertIsInstance(first.exception(timeout=3), RequestError)
        with self.assertRaisesRegex(RequestError, "unknown_stream"):
            queue.push(key, 0, bytes(10), final=False)

    def test_ttl_close_failed_sessions_and_capacity(self):
        queue = self.create(streams=1, idle=1, wait_ms=0)
        key = queue.open_stream()
        with self.assertRaisesRegex(RequestError, "stream_capacity"):
            queue.open_stream()
        with self.assertRaisesRegex(RequestError, "inference_failed"):
            queue.push(key, 0, b"failure!", final=False)
        self.assertTrue(self.model.opens[0].is_set())
        second = queue.open_stream()
        with queue.gate:
            queue.streams[second].updated = monotonic()-2
            queue.gate.notify_all()
        self.assertTrue(self.model.opens[1].wait(3))
        self.assertEqual(queue.metrics()["counts"]["expired_streams"], 1)
        queue.open_stream()
        queue.close()
        self.assertTrue(self.model.opens[2].is_set())

    def test_bad_limits(self):
        for params in (dict(batch_size=True), dict(timeout=float("nan")), dict(queue_size=-1),
                       dict(wait_ms=-1), dict(recording_seconds=1000)):
            with self.assertRaises(ValueError):
                Limits(**params)
        with self.assertRaises(ValueError):
            Batcher(Double(), Limits(batch_size=9))


class HTTPTest(unittest.TestCase):
    def setUp(self):
        self.model = Double()
        self.server = Server(self.model, port=0, limits=Limits(wait_ms=0, recording_seconds=1))
        runner = Thread(target=self.server.serve_forever, args=(.02,))
        runner.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(runner.join)
        self.addCleanup(self.server.shutdown)

    def call(self, path, body=None, headers=None, method="POST", status=200):
        conn = HTTPConnection(*self.server.server_address, timeout=8)
        try:
            conn.request(method, path, body, headers or {})
            response = conn.getresponse()
            data = response.read()
            self.assertEqual(response.status, status, data[:120])
            return (data.decode() if response.headers.get_content_type() == "text/plain"
                    else json.loads(data))
        finally:
            conn.close()

    def test_stream_lifecycle_offsets_and_privacy(self):
        self.assertEqual(self.call("/v1/models", method="GET")["data"][0]["sample_rate"], 16000)
        token = self.call(STREAMS, status=201)["id"]
        path = STREAMS + "/" + token
        health = self.call("/health", method="GET")
        self.assertNotIn(token, json.dumps(health))
        self.assertEqual(health["streams"], 1)
        header = {"Content-Type": "application/octet-stream", "X-Sample-Offset": "0"}
        self.call(path, b"1", header, status=400)
        self.call(path, bytes(64002), header, status=413)
        self.call(path, bytes(20), dict(header, **{"X-Final": "1"}), status=400)
        self.assertEqual(self.call(path, bytes(320), header)["offset"], 160)
        self.call(path, bytes(2), header, status=409)
        header.update({"X-Sample-Offset": "160", "X-Final": "1"})
        self.assertTrue(self.call(path, b"", header)["final"])
        self.call(path, b"", header, status=404)
        self.assertTrue(self.model.opens[0].is_set())
        key = self.call(STREAMS, headers={"X-Language": "fr"}, status=201)["id"]
        self.assertTrue(self.call(STREAMS+"/"+key, method="DELETE")["cancelled"])
        self.call(STREAMS, headers={"X-Language": "invalid"}, status=400)
        self.model.ref.family = "parakeet"
        self.call(STREAMS, status=400)

    @unittest.skipIf(numpy is None, "requires NumPy")
    def test_wav_and_binary_form(self):
        raw = {"Content-Type": "audio/wav"}
        self.assertEqual(self.call(RECORDINGS, wav(), raw), {"text": "1600"})
        for value, status in ((wav(159), 400), (wav(16001), 413), (wav(200, 8000), 400),
                              (b"https://invalid", 400), (wav()[:-1], 400)):
            self.call(RECORDINGS, value, raw, status=status)
        f = ("file", wav())
        data = self.call(RECORDINGS, *form(f, ("response_format", "verbose_json"),
                                         ("language", "fr"), ("temperature", "0"), ("model", "nemotron")))
        self.assertEqual((data["frames"], data["ids"], data["duration"]), ([2], [7], .1))
        self.assertEqual(self.call(RECORDINGS, *form(f, ("response_format", "text"))), "1600")
        for pair in (f, ("temperature", "1"), ("model", "unknown"), ("language", "xx"), ("prompt", "p")):
            self.call(RECORDINGS, *form(f, pair), status=400)
        self.assertEqual(len(self.model.groups), 3)

    @staticmethod
    def connect(name, *args, **kwargs):
        import ascendvox as av
        from ascendvox._speech_client import Client
        # A shared transport test can run under any single-family installation.
        # Verify the public binding for installed families only.
        present = {row["family"] for row in av.list_models()}
        factory = av.open_client if name in present else Client
        return factory(name, *args, **kwargs)

    def test_bound_client_checks_identity_and_releases_failed_streams(self):
        from ascendvox._speech_client import ServiceError
        connect = self.connect
        url = "http://127.0.0.1:%s" % self.server.server_port
        with self.assertRaisesRegex(ValueError, "identity"):
            connect("nemotron", url, expected_id="1" * 64)
        with self.assertRaisesRegex(ValueError, "family"):
            connect("parakeet", url)
        with self.assertRaises(ValueError):
            connect("nemotron", "http://untrusted.invalid")
        client = connect("nemotron", url, expected_id=self.model.model_id)
        with client.open_stream(language="fr") as session:
            with self.assertRaises(ValueError):
                session.push(b"x")
            with self.assertRaises(ServiceError):
                session.push(b"failure!")
            self.assertTrue(session.closed)
        self.assertEqual(self.server.owner.metrics()["streams"], 0)
        self.model.model_id = "2" * 64
        with self.assertRaises(ServiceError) as error:
            client.open_stream()
        self.assertEqual(error.exception.status, 409)
        self.assertEqual(self.server.owner.metrics()["streams"], 0)

    def test_packet_grid_hint_is_optional_and_validated(self):
        client = self.connect("nemotron", port=self.server.server_port)
        with client.open_stream() as stream:
            self.assertIsNone(stream.packet_sizes)
        self.model.stream_packet_sizes = lambda: (256, 1280)
        with client.open_stream(keep_alive=True) as stream:
            self.assertEqual(stream.packet_sizes, (256, 1280))
        for bad in ([0, 1280], [True, 1280], [256, 32001], [1280, 256], [256]):
            self.model.stream_packet_sizes = lambda: bad
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                client.open_stream()
            self.assertEqual(self.server.owner.metrics()["streams"], 0)

    def test_persistent_stream_socket_closes_on_final_or_error(self):
        conn = HTTPConnection(*self.server.server_address, timeout=5)
        self.addCleanup(conn.close)
        headers = {"Connection": "keep-alive"}
        conn.request("POST", STREAMS, b"", headers)
        opened = conn.sock
        response = conn.getresponse()
        route = STREAMS + "/" + json.loads(response.read())["id"]
        self.assertFalse(response.will_close)
        self.assertIs(conn.sock, opened)
        for i in range(3):
            data = {**headers, "Content-Type": "application/octet-stream",
                    "X-Final": str(int(i == 2)), "X-Sample-Offset": str(i*160)}
            conn.request("POST", route, bytes(320), data)
            self.assertIs(conn.sock, opened)
            response = conn.getresponse()
            self.assertEqual(json.loads(response.read())["offset"], (i+1)*160)
            self.assertEqual(response.will_close, i == 2)
        self.assertIsNone(conn.sock)
        for method, path, body, status in (("GET", "/health", None, 200), ("POST", STREAMS, b"x", 413),
                                           ("POST", route, b"x", 415)):
            conn.request(method, path, body, headers)
            response = conn.getresponse()
            response.read()
            self.assertEqual(response.status, status)
            self.assertTrue(response.will_close)
            self.assertIsNone(conn.sock)

    def test_persistent_client_cancel_and_error(self):
        from ascendvox._speech_client import ServiceError
        client = self.connect("nemotron", port=self.server.server_port)
        with self.assertRaisesRegex(ValueError, "boolean"):
            client.open_stream(keep_alive=1)
        for fail in (False, True):
            with client.open_stream(keep_alive=True) as s:
                self.assertIsNotNone(s._connection.sock)
                if fail:
                    with self.assertRaises(ServiceError):
                        s.push(b"failure!")
            self.assertTrue(s.closed)
            self.assertIsNone(s._connection.sock)
            self.assertEqual(self.server.owner.metrics()["streams"], 0)

    def test_local_transport(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")
        self.call("/health", headers={"Host": "untrusted.invalid"}, method="GET", status=403)
        self.call(STREAMS, headers={"Origin": "null"}, status=403)
        self.call(STREAMS, b"{}", status=413)
        self.call(RECORDINGS, b"raw", {"Content-Type": "application/json"}, status=415)
        self.call(RECORDINGS, b"", {"Transfer-Encoding": "chunked"}, status=400)
        self.call(STREAMS, b"", {"Expect": "100-continue", "Connection": "keep-alive"}, status=417)
        with socket.create_connection(self.server.server_address, timeout=5) as s:
            s.sendall(b"POST /v1/audio/streams HTTP/1.1\r\nHost: localhost\r\n"
                      b"Content-Length: 0\r\nContent-Length: 0\r\n\r\n")
            self.assertIn(b"400", s.recv(128))
        self.assertFalse(self.model.opens)


if __name__ == "__main__":
    unittest.main()
