"""HTTP/1.1 duplex tests. A model is never loaded without explicit arguments."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, ExitStack, redirect_stderr
from hashlib import sha256
import http.client as http
from io import StringIO
import json
import os
from pathlib import Path
import select
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter, perf_counter_ns
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1]
ROOT = SOURCE
if "--stage" in sys.argv:
    index = sys.argv.index("--stage")
    ROOT = Path(sys.argv[index + 1]).resolve(strict=True)
    if (ROOT / "app/core").is_dir():
        ROOT = ROOT / "app"
    del sys.argv[index:index + 2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from serving.tts import TTSHTTPServer
from cv2_duplex_client import DuplexError, Session

PATH = "/v1/tts/stream"
HEADER = "X-Stream-ID"
AUTH = {"Authorization": "Bearer fixture-only"}


def pcm(part):
    return part.encode("utf-16-le")


class Model:
    sample_rate = 24000

    def __init__(self):
        self.called = Event()
        self.closed = Event()
        self.waiting = Event()
        self.release = Event()
        self.calls = []

    def list_available_spks(self):
        return ["demo", "second"]

    def synthesize(self, text, **opts):
        self.calls.append(opts)
        self.called.set()
        try:
            if isinstance(text, str):
                if text == "wait":
                    self.waiting.set()
                    self.release.wait(20)
                yield pcm(text)
                return
            for part in text:
                if part == "quiet":
                    self.waiting.set()
                    continue
                if part == "error":
                    raise RuntimeError("private backend failure")
                if part == "wait":
                    self.waiting.set()
                    self.release.wait(20)
                yield pcm(part)
                if part == "early":
                    return
        finally:
            self.closed.set()


@contextmanager
def running(**opts):
    with TTSHTTPServer(Model(), port=0, **opts) as server:
        server.url = "http://127.0.0.1:" + str(server.server_port)
        thread = Thread(target=server.serve_forever, args=(.01,))
        thread.start()
        try:
            yield server
        finally:
            server.model.release.set()
            server.shutdown()
            thread.join()
    if server.active or server.streams.entries or server.queue or server._connections:
        raise AssertionError("leaked streams, jobs or connections")


def connection(server):
    return http.HTTPConnection(*server.server_address, timeout=12)


def request(server, method, path=PATH, data=None, *, key=None, headers=None):
    body = data if data is None or isinstance(data, bytes) else json.dumps(data).encode()
    fields = {"Content-Type": "application/json", **({HEADER: key} if key is not None else {}),
              **(headers or {})}
    with closing(connection(server)) as conn:
        conn.request(method, path, body, fields)
        with conn.getresponse() as response:
            return response.status, response.read()


def create(server, text="a", *, headers=None, **opts):
    status, raw = request(server, "POST", data={"text": text, "voice": "demo", **opts}, headers=headers)
    if status != 201:
        raise AssertionError(f"unexpected create status {status}")
    key = json.loads(raw)["stream_id"]
    if len(key) != 64 or not key.isalnum():
        raise AssertionError("malformed identifier")
    return key


def append(server, key, text="", *, seq=1, final=False, headers=None):
    return request(server, "POST", PATH + "/text", dict(seq=seq, text=text, final=final), key=key,
                   headers=headers)[0]


def ordinary(server, text="ordinary"):
    return request(server, "POST", "/v1/tts", {"voice": "demo", "text": text})


@contextmanager
def audio(server, key):
    with closing(connection(server)) as conn:
        conn.request("GET", PATH, headers={HEADER: key})
        with conn.getresponse() as response:
            if response.status != 200 or not response.chunked:
                raise AssertionError(f"audio status {response.status}")
            yield response


class Service(unittest.TestCase):
    def test_audio_precedes_final_input_and_preserves_utterance(self):
        with running() as s:
            key = create(s, "今", mode="instruct2", instruct_text="轻声", voice="second", seed=7)
            self.assertFalse(s.model.called.is_set())
            with audio(s, key) as r:
                self.assertEqual(r.read1(), pcm("今"))
                self.assertEqual(r.getheader("X-Sample-Rate"), "24000")
                self.assertEqual(r.getheader("Content-Type"), "audio/pcm")
                self.assertFalse(s.model.closed.is_set())
                self.assertEqual(request(s, "GET", key=key)[0], 409)
                self.assertEqual(append(s, key, "天"), 200)
                self.assertEqual(r.read1(), pcm("天"))
                self.assertEqual(append(s, key, "很好。", seq=2, final=True), 200)
                self.assertEqual(r.read(), pcm("很好。"))
            self.assertEqual(s.model.calls, [dict(voice="second", mode="instruct2", instruct_text="轻声",
                                                  seed=7, stream=True, speed=1.)])

    def test_telephony_format_checked_before_claim(self):
        with running() as s:
            key = create(s)
            self.assertEqual(request(s, "GET", key=key, headers={"X-Audio-Format": "bad"})[0], 400)
            self.assertEqual(append(s, key, final=True, headers={"X-Audio-Format": "alaw"}), 400)
            self.assertFalse(s.model.called.is_set())
            self.assertEqual(append(s, key, final=True), 200)
            status, body = request(s, "GET", key=key, headers={"X-Audio-Format": "alaw"})
            self.assertEqual((status, len(body)), (200, 1))

    def test_strict_body_contract(self):
        with running(max_body=160, max_chars=5) as s:
            for obj in (b"[]", b"\xff", b'{"text":"a","text":"b","voice":"demo"}',
                        {"text": "a", "voice": "demo", "stream": False},
                        {"text": "a", "voice": "demo", "stream": 1},
                        {"text": "a", "voice": "demo", "speed": 2},
                        {"text": "a", "voice": "demo", "prompt_wav": "/other"},
                        {"text": "a", "voice": "unknown"}, {"text": "\ud800", "voice": "demo"}):
                self.assertEqual(request(s, "POST", data=obj)[0], 400)
            self.assertEqual(request(s, "POST", data=b"x" * 161)[0], 413)
            self.assertEqual(request(s, "POST", data={"voice": "demo", "text": "abcdef"})[0], 413)
            key = create(s, "ab")
            self.assertEqual(request(s, "POST", data={"voice": "demo", "text": "a"}, key=key)[0], 400)
            for text in ([], {}, "\0", "\udfff", None, ""):
                self.assertEqual(append(s, key, text), 400)
            for seq in (0, -1, True, "1", 1.0):
                self.assertEqual(append(s, key, "c", seq=seq), 400)
            self.assertEqual(append(s, key, "c", final=1), 400)
            for obj in (b'{"text":"c","seq":1,"seq":1,"final":true}',
                        dict(text="c", seq=1), dict(text="c", seq=1, final=False, voice="other")):
                self.assertEqual(request(s, "POST", PATH + "/text", obj, key=key)[0], 400)
            self.assertEqual(append(s, key, "c", seq=2), 409)
            self.assertEqual(append(s, key, "cd"), 200)
            self.assertEqual(append(s, key, "cd"), 409)
            self.assertEqual(append(s, key, "ef", seq=2, final=True), 413)
            self.assertEqual(append(s, key, "e", seq=2, final=True), 200)
            self.assertEqual(append(s, key, "x", seq=3), 409)
            self.assertEqual(request(s, "GET", key=key), (200, pcm("abcde")))

    def test_fragment_count_bound_and_empty_final(self):
        with running(io_timeout=120) as s:
            key = create(s)
            for n in range(1, 256):
                self.assertEqual(append(s, key, "b", seq=n), 200)
            self.assertEqual(append(s, key, "c", seq=256), 413)
            self.assertEqual(append(s, key, seq=256, final=True), 200)
            self.assertEqual(request(s, "GET", key=key), (200, pcm("a" + "b" * 255)))

    def test_token_required_on_all_routes_and_no_leaks(self):
        with TemporaryDirectory() as tmp, redirect_stderr(StringIO()) as logged:
            credential = Path(tmp) / "fixture"
            credential.write_bytes(b"fixture-only\n")
            with running(token_file=credential) as s:
                self.assertEqual(request(s, "POST", data={})[0], 401)
                key = create(s, "error", headers=AUTH)
                self.assertEqual(request(s, "GET", key=key)[0], 401)
                self.assertEqual(request(s, "DELETE", key=key)[0], 401)
                self.assertEqual(append(s, key, "private"), 401)
                self.assertEqual(append(s, key, final=True, headers=AUTH), 200)
                status, body = request(s, "GET", key=key, headers=AUTH)
                self.assertEqual((status, json.loads(body)), (500, {"error": "synthesis_failed"}))
            self.assertFalse(logged.getvalue())

    def test_identifier_and_framing(self):
        with running() as s:
            key = create(s)
            for method in ("GET", "DELETE"):
                for invalid in (None, "bad", "x" * 64):
                    self.assertEqual(request(s, method, key=invalid)[0], 400)
                self.assertEqual(request(s, method, key="0" * 64)[0], 404)
                self.assertEqual(request(s, method, key=key, data=b"body")[0], 400)
                self.assertEqual(request(s, method, key=key, headers={"Transfer-Encoding": "chunked"})[0], 400)
                self.assertEqual(request(s, method, PATH + "?invalid", key=key)[0], 404)
            with closing(connection(s)) as conn:
                conn.putrequest("GET", PATH)
                conn.putheader(HEADER, key)
                conn.putheader(HEADER, key)
                conn.endheaders()
                with conn.getresponse() as r:
                    self.assertEqual(r.status, 400)
            self.assertEqual(request(s, "DELETE", key=key)[0], 200)
            self.assertEqual(request(s, "GET", key=key)[0], 404)
            self.assertEqual(append(s, key, "later"), 404)
            self.assertFalse(s.model.called.is_set())

    def test_unclaimed_bound_and_expiration_without_worker(self):
        with running(queue_size=0) as s:
            key = create(s)
            self.assertEqual(request(s, "POST", data={"text": "b", "voice": "demo"})[0], 429)
            self.assertEqual(ordinary(s), (200, pcm("ordinary")))
            self.assertEqual(append(s, key, "b"), 200)
            with s.gate:
                s.streams.entries[key].expires = 0
            s.service_actions()
            self.assertEqual(request(s, "GET", key=key)[0], 404)
            self.assertEqual(request(s, "DELETE", key=create(s))[0], 200)

    def test_two_live_voices_and_reserved_ordinary_slot(self):
        with running(concurrency=3, queue_size=0) as s:
            a, b = create(s, "ab"), create(s, "xy", voice="second")
            with audio(s, a) as ar, audio(s, b) as br:
                self.assertEqual(ar.read1(), pcm("ab"))
                self.assertEqual(br.read1(), pcm("xy"))
                third = create(s)
                self.assertEqual(request(s, "GET", key=third)[0], 429)
                self.assertEqual(ordinary(s), (200, pcm("ordinary")))
                self.assertEqual(append(s, b, "z", final=True), 200)
                self.assertEqual(append(s, a, "c", final=True), 200)
                self.assertEqual(br.read(), pcm("z"))
                self.assertEqual(ar.read(), pcm("c"))
            with s.gate:
                self.assertTrue(s.gate.wait_for(lambda: not s.active, 5))
            self.assertEqual(append(s, third, final=True), 200)
            self.assertEqual(request(s, "GET", key=third), (200, pcm("a")))

    def test_simultaneous_duplicate_append_commits_once(self):
        with running() as s, ThreadPoolExecutor(max_workers=2) as executor:
            key = create(s)
            results = list(executor.map(lambda _: append(s, key, "b"), range(2)))
            self.assertEqual(sorted(results), [200, 409])
            self.assertEqual(append(s, key, seq=2, final=True), 200)
            self.assertEqual(request(s, "GET", key=key), (200, pcm("ab")))

    def test_each_live_audio_reader_can_have_a_control_in_flight(self):
        with running(concurrency=11, queue_size=0) as s, ExitStack() as stack:
            keys = [create(s) for _ in range(10)]
            readers = [stack.enter_context(audio(s, key)) for key in keys]
            for reader in readers:
                self.assertEqual(reader.read1(), pcm("a"))
            # Send all ten sets of headers before allowing any upload to finish.
            # Eight generic spare connections alone cannot support the overlap.
            payload = b'{"seq":1,"text":"b","final":true}'
            senders = []
            for key in keys:
                conn = stack.enter_context(closing(connection(s)))
                conn.putrequest("POST", PATH + "/text")
                conn.putheader(HEADER, key)
                conn.putheader("Content-Type", "application/json")
                conn.putheader("Content-Length", str(len(payload)))
                conn.endheaders()
                senders.append(conn)
            self.assertEqual(ordinary(s), (200, pcm("ordinary")))
            for conn in senders:
                conn.send(payload)
                with conn.getresponse() as response:
                    self.assertEqual(response.status, 200)
                    response.read()
            for reader in readers:
                self.assertEqual(reader.read(), pcm("b"))

    def test_cancel_waiting_input_before_or_after_audio(self):
        with running() as s, closing(connection(s)) as conn:
            key = create(s, "quiet")
            conn.request("GET", PATH, headers={HEADER: key})
            self.assertTrue(s.model.waiting.wait(5))
            self.assertEqual(request(s, "DELETE", key=key)[0], 200)
            with conn.getresponse() as r:
                self.assertEqual(r.status, 410)
            self.assertTrue(s.model.closed.wait(5))
        with running() as s:
            key = create(s)
            with audio(s, key) as r:
                self.assertEqual(r.read1(), pcm("a"))
                self.assertEqual(request(s, "DELETE", key=key)[0], 200)
                self.assertRaises(http.IncompleteRead, r.read)
                self.assertTrue(s.model.closed.wait(5))
            self.assertEqual(ordinary(s)[0], 200)

    def test_disconnect_waiting_text_releases_worker(self):
        with running(queue_size=0) as s:
            key = create(s)
            with audio(s, key) as r:
                self.assertEqual(r.read1(), pcm("a"))
            self.assertTrue(s.model.closed.wait(5))
            with s.gate:
                self.assertTrue(s.gate.wait_for(lambda: not s.active, 5))
            self.assertEqual(append(s, key, "b"), 404)
            self.assertEqual(ordinary(s)[0], 200)

    def test_uninterruptible_backend_retains_its_slot_after_delete(self):
        with running(concurrency=2) as s, closing(connection(s)) as conn:
            key = create(s, "wait")
            conn.request("GET", PATH, headers={HEADER: key})
            self.assertTrue(s.model.waiting.wait(5))
            self.assertEqual(request(s, "DELETE", key=key)[0], 200)
            with conn.getresponse() as r:
                self.assertEqual(r.status, 410)
            self.assertEqual(request(s, "GET", key=create(s))[0], 429)
            self.assertEqual(ordinary(s)[0], 200)
            s.model.release.set()

    def test_deadlines_before_and_after_first_packet(self):
        for deadline in ("input", "job"):
            for after in (False, True):
                with self.subTest(deadline=deadline, after=after), running() as s, closing(connection(s)) as conn:
                    key = create(s, "a" if after else "quiet")
                    with s.gate:
                        entry = s.streams.entries[key]
                        if deadline == "input":
                            # The initial fragment is available. Expire only the
                            # next wait, not the GET claim or HTTP header read.
                            entry.idle = 0
                    conn.request("GET", PATH, headers={HEADER: key})
                    if not after and deadline == "job":
                        self.assertTrue(s.model.waiting.wait(5))
                        with s.gate:
                            entry.job.deadline = 0
                    with conn.getresponse() as response:
                        if after:
                            self.assertEqual(response.status, 200)
                            self.assertEqual(response.read1(), pcm("a"))
                            if deadline == "job":
                                with s.gate:
                                    entry.job.deadline = 0
                            self.assertRaises(http.IncompleteRead, response.read)
                        else:
                            self.assertEqual(response.status, 504)
                    self.assertTrue(s.model.closed.wait(5))

    def test_queued_expiry_and_shutdown(self):
        for drain in (True, False):
            with running(queue_size=1) as s, closing(connection(s)) as first, \
                    closing(connection(s)) as second:
                first.request("POST", "/v1/tts", b'{"voice":"demo","text":"wait"}',
                              {"Content-Type": "application/json"})
                self.assertTrue(s.model.waiting.wait(5))
                key = create(s)
                second.request("GET", PATH, headers={HEADER: key})
                with s.gate:
                    self.assertTrue(s.gate.wait_for(lambda: bool(s.queue), 5))
                    if not drain:
                        s.queue[0].deadline = 0
                if drain:
                    s.drain()
                with second.getresponse() as r:
                    self.assertEqual(r.status, 503 if drain else 504)
                s.model.release.set()
                with first.getresponse() as r:
                    self.assertEqual(r.read(), pcm("wait"))
                self.assertEqual(len(s.model.calls), 1)

    def test_drain_aborts_open_input_preserves_sealed_input(self):
        with running() as s:
            with audio(s, create(s)) as r:
                self.assertEqual(r.read1(), pcm("a"))
                s.drain()
                self.assertRaises(http.IncompleteRead, r.read)
                self.assertTrue(s.model.closed.wait(5))
        with running() as s, closing(connection(s)) as conn:
            key = create(s, "wait")
            self.assertEqual(append(s, key, "done", final=True), 200)
            conn.request("GET", PATH, headers={HEADER: key})
            self.assertTrue(s.model.waiting.wait(5))
            s.drain()
            s.model.release.set()
            with conn.getresponse() as r:
                self.assertEqual(r.read(), pcm("waitdone"))

    def test_backend_must_consume_text_until_final(self):
        with running() as s:
            key = create(s, "early")
            self.assertEqual(append(s, key, "ignored", final=True), 200)
            with audio(s, key) as response:
                with self.assertRaises(http.IncompleteRead) as exc:
                    response.read()
                self.assertEqual(exc.exception.partial, pcm("early"))


class Client(unittest.TestCase):
    def test_wire_counts_match_only_the_completed_synthesis(self):
        probe = _Wire(Model())
        self.assertFalse(probe.matches(b""))
        with closing(probe.synthesize(text=iter(["first", "next"]))) as chunks:
            a = next(chunks)
            self.assertFalse(probe.matches(a))
            joined = a + b"".join(chunks)
        self.assertTrue(probe.matches(joined))
        self.assertFalse(probe.matches(joined[:-2]))
        self.assertFalse(probe.matches(bytes([joined[0] ^ 1])+joined[1:]))
        self.assertRaises(RuntimeError, next, probe.synthesize(text="first"))

    def test_ipv6_default_port_keeps_the_entire_address(self):
        for url, address, port in (("http://[::1]", "::1", 80),
                                   ("https://[2001:db8::abcd]", "2001:db8::abcd", 443),
                                   ("http://[::1]:8888", "::1", 8888)):
            session = Session(url, "a", voice="demo")
            # Both HTTP and HTTPS use the same address parser. No connection is opened.
            conn = http.HTTPConnection(session._host, session._port)
            self.assertEqual((conn.host, conn.port), (address, port))

    def test_audio_limit_is_visible_to_the_sender(self):
        with running(concurrency=2) as s:
            first = create(s)
            with audio(s, first) as active, Session(s.url, "a", voice="demo") as excess:
                self.assertEqual(active.read1(), pcm("a"))
                with self.assertRaisesRegex(DuplexError, "^http_429$"):
                    next(excess.audio())
                with self.assertRaisesRegex(DuplexError, "^http_429$"):
                    excess.send("b", final=True)
                self.assertEqual(ordinary(s), (200, pcm("ordinary")))
                self.assertEqual(append(s, first, "z", final=True), 200)
                self.assertEqual(active.read(), pcm("z"))

    def test_standard_library_client_interleaves_input_and_output(self):
        with TemporaryDirectory() as tmp:
            cred = Path(tmp) / "fixture"
            cred.write_text("fixture-only")
            with running(token_file=cred) as s, Session(
                    s.url + PATH, "start", voice="demo", token_file=cred, timeout=12) as session:
                with closing(session.audio()) as reader:
                    self.assertEqual(next(reader), pcm("start"))
                    self.assertRaises(DuplexError, next, session.audio())
                    session.send(" second")
                    self.assertEqual(next(reader), pcm(" second"))
                    session.send(" final", final=True)
                    self.assertRaises(DuplexError, session.send, "repeated")
                    self.assertEqual(b"".join(reader), pcm(" final"))

    def test_duplex_phone_packets_before_final(self):
        from audio.telephony import CODECS, TelephonyEncoder
        from sdk.tts_client import TTSClient, telephony_frames

        first, last = "Your payment has reached Accra. " * 17, "Thank you."
        with running() as s:
            client = TTSClient(s.url, timeout=5)
            for codec in CODECS:
                reference = TelephonyEncoder(codec)
                with client.duplex(first, voice="demo", codec=codec) as session, closing(session.audio()) as audio:
                    self.assertEqual((audio.codec, audio.sample_rate, audio.sample_width),
                                     (codec, 8000, reference.sample_width))
                    frames = telephony_frames(audio, pad_final=False)
                    head = next(frames)
                    self.assertEqual(len(head), 160 * reference.sample_width)
                    session.send(last, final=True)
                    received = head + b"".join(frames)
                self.assertEqual(received, reference.feed(pcm(first + last)) + reference.finish())

    def test_client_cancels_partial_stream(self):
        with running() as s:
            with Session(s.url, "a", voice="demo", timeout=12) as session:
                with closing(session.audio()) as reader:
                    self.assertEqual(next(reader), pcm("a"))
            self.assertTrue(s.model.closed.wait(5))
            with s.gate:
                self.assertTrue(s.gate.wait_for(lambda: not s.active, 5))
                self.assertFalse(s.streams.entries)
            with Session(s.url, "b", voice="demo", timeout=12):
                pass
            self.assertFalse(s.streams.entries)

    def test_client_rejects_untrusted_url_and_hides_errors(self):
        for url in ("http://remote", "http://10.1.1.1", "http://u:p@localhost", "http://localhost?secret",
                    "http://localhost#fragment", "file:///a", "http://localhost/other",
                    "http://localhost:65536", "http://localhost:0", "http://localhost\n"):
            self.assertRaises(DuplexError, Session, url, "a", voice="demo")
        with running() as s:
            with self.assertRaisesRegex(DuplexError, "^http_400$"), Session(s.url, "a", voice="unknown"):
                pass
            with Session(s.url, "error", voice="demo") as session:
                session.send(final=True)
                with self.assertRaisesRegex(DuplexError, "^http_500$"):
                    list(session.audio())
            with s.gate:
                self.assertTrue(s.gate.wait_for(lambda: not s.active, 5))
            with Session(s.url, "early", voice="demo") as session:
                session.send(final=True)
                with self.assertRaisesRegex(DuplexError, "^audio_failed$"):
                    list(session.audio())

    def test_client_checks_trailer_and_reassembles_split_samples(self):
        def respond(handler, job, encoder=None):
            try:
                handler._headers(200, "audio/pcm")
                handler.wfile.write(payload)
            finally:
                handler.server.cancel(job)

        with running() as s, patch("serving.tts._Handler._audio", respond):
            for payload in (b"2\r\nxy\r\n0\r\n", b"2\r\nxy\r\n", b"1\r\nx\r\n0\r\n\r\n",
                            b"0\r\n\r\n"):
                with Session(s.url, "a", voice="demo") as session:
                    session.send(final=True)
                    with self.assertRaisesRegex(DuplexError, "^(audio_failed|incomplete_audio)$"):
                        list(session.audio())
                with s.gate:
                    self.assertTrue(s.gate.wait_for(lambda: not s.active, 5))
            payload = b"1\r\nx\r\n3\r\nyzw\r\n0\r\n\r\n"
            with Session(s.url, "a", voice="demo") as session:
                session.send(final=True)
                pieces = list(session.audio())
                self.assertTrue(all(len(p) % 2 == 0 for p in pieces))
                self.assertEqual(b"".join(pieces), b"xyzw")

    def test_cli_accepts_live_stdin_and_streams_pcm(self):
        script = ROOT / "tools/cv2_duplex_client.py"
        with running() as s, subprocess.Popen(
                [sys.executable, "-I", "-B", "-S", str(script), "--url", s.url, "--voice", "demo",
                 "--timeout", "12"], stdout=subprocess.PIPE, stdin=subprocess.PIPE, stderr=subprocess.PIPE) as child:
            child.stdin.write(b"a\n")
            child.stdin.flush()
            self.assertTrue(select.select([child.stdout], [], [], 5)[0])
            self.assertEqual(os.read(child.stdout.fileno(), 2), pcm("a"))
            rest, errors = child.communicate(" 继续\n最后".encode(), timeout=12)
            self.assertEqual((child.returncode, errors, rest), (0, b"", pcm(" 继续最后")))

    def test_cli_phone_audio(self):
        from audio.telephony import TelephonyEncoder

        script = ROOT / "tools/cv2_duplex_client.py"
        with running() as s:
            cli = subprocess.run([sys.executable, "-I", "-B", "-S", str(script), "--url", s.url,
                                  "--voice", "demo", "--codec", "mulaw"],
                                 input=b"Welcome to\n Lagos.\n", capture_output=True, timeout=12, check=True)
            reference = TelephonyEncoder("mulaw")
            self.assertEqual(cli.stdout, reference.feed(pcm("Welcome to Lagos.")) + reference.finish())

    def test_simultaneous_clients_keep_their_own_audio(self):
        with running(concurrency=8) as s, ThreadPoolExecutor(max_workers=4) as pool:
            def trial(i):
                with Session(s.url, str(i), voice="demo", timeout=12) as session:
                    with closing(session.audio()) as audio:
                        first = next(audio)
                        session.send("-" + str(i), final=True)
                        return first + b"".join(audio)

            self.assertEqual(list(pool.map(trial, range(32))), [pcm(f"{i}-{i}") for i in range(32)])


def _real_case(path):
    from models.cosyvoice2.requests import decode_request
    with path.open("rb") as source:
        raw = source.read(65537)
    if len(raw) > 65536:
        raise ValueError("case too large")
    row = decode_request(raw)
    if not isinstance(row, dict) or set(row) != {"voice", "parts", "seed"}:
        raise ValueError("invalid case")
    parts = row["parts"]
    if (type(row["seed"]) is not int or not 0 <= row["seed"] < 2**63
            or not isinstance(row["voice"], str) or not row["voice"].strip()
            or not isinstance(parts, list) or not 2 <= len(parts) <= 256
            or not all(isinstance(p, str) and p and "\0" not in p for p in parts)
            or not parts[0].strip() or sum(map(len, parts)) > 4096):
        raise ValueError("invalid case")
    for part in parts:
        part.encode("utf-8")
    return parts, row["voice"], row["seed"]


class _Wire:
    """Witness exactly one HTTP job at the boundary before transport framing."""
    def __init__(self, model):
        self.model, self.sample_rate = model, model.sample_rate
        self.digest, self.sizes = sha256(), []
        self.started = self.completed = False

    def list_available_spks(self):
        return self.model.list_available_spks()

    def synthesize(self, **kwargs):
        if self.started:
            raise RuntimeError("unexpected additional synthesis")
        self.started = True
        with closing(self.model.synthesize(**kwargs)) as packets:
            for block in packets:
                self.digest.update(block)
                self.sizes.append(len(block))
                yield block
        self.completed = True

    def matches(self, pcm):
        return (self.completed and len(pcm) > 0 and sum(self.sizes) == len(pcm)
                and sha256(pcm).digest() == self.digest.digest())


def _distance(left, right):
    import numpy as np
    x, y = (np.frombuffer(data, dtype="<i2") for data in (left, right))
    n = min(len(x), len(y))
    if not n:
        raise ValueError("empty PCM")
    delta = x[:n].astype(np.float64) - y[:n]
    return n, int(np.abs(delta).max()), float(np.sqrt((delta * delta).mean()))


def _real(opts):
    """Require complete PCM frames on the socket before sending the final text fragment."""
    import torch
    from evaluation.tts import DEFAULT_SIGNAL_DBFS, PCMPlayback, WINDOW_MS
    from sdk import open_cosyvoice2
    from sdk.cosyvoice2 import load_voices

    parts, voice, seed = _real_case(opts.case)
    torch.set_num_threads(opts.threads)
    started = perf_counter()
    with open_cosyvoice2(opts.model_dir, device=opts.device, profile=opts.profile, precision=opts.precision,
                         flow_graph_frames=opts.flow_graph_frames, flow_graph_precision=opts.flow_graph_precision,
                         flow_batch_size=opts.flow_batch_size, flow_steps=opts.flow_steps,
                         flow_encoder_graph=opts.flow_encoder_graph) as model:
        load_voices(model, opts.voices)
        load_s = perf_counter() - started
        warmup_s = None
        if opts.warmup:
            started = perf_counter()
            with closing(model.synthesize(iter(parts), voice=voice, seed=seed, stream=True)) as warm:
                if not sum(len(data) for data in warm):
                    raise RuntimeError("empty warmup")
            warmup_s = perf_counter() - started
        playback = PCMPlayback(24000, opts.buffer_ms)
        wire = _Wire(model)
        with TTSHTTPServer(wire, port=0, concurrency=2, io_timeout=60, timeout=opts.timeout) as server:
            thread = Thread(target=server.serve_forever, args=(.01,))
            thread.start()
            try:
                url = "http://127.0.0.1:" + str(server.server_port)
                start_ns = perf_counter_ns()
                with Session(url, parts[0], voice=voice, seed=seed, timeout=opts.timeout + 70) as session:
                    for part in parts[1:-1]:
                        session.send(part)
                    with closing(session.audio()) as reader:
                        pcm = bytearray(next(reader))
                        first_ns = perf_counter_ns()
                        first_bytes = len(pcm)
                        session.send(parts[-1], final=True)
                        playback.receive(first_ns, pcm)
                        for packet in reader:
                            playback.receive(perf_counter_ns(), packet)
                            pcm.extend(packet)
                    end_ns = perf_counter_ns()
                    metrics = playback.finish(start_ns, start_ns, end_ns).metrics
            finally:
                server.shutdown()
                thread.join()
        if server.active or server.queue or server.streams.entries:
            raise RuntimeError("server did not drain")
        started = perf_counter()
        with closing(model.synthesize(iter(parts), voice=voice, seed=seed, stream=True)) as direct:
            reference = b"".join(direct)
        sdk_s = perf_counter() - started
        if not reference or len(reference) % 2:
            raise ValueError("invalid SDK reference")
        length, peak, rms = _distance(pcm, reference)
        tolerance = (0 if opts.device == "cpu" else 2) if opts.max_abs_lsb is None else opts.max_abs_lsb
        passed = wire.matches(pcm) and len(pcm) == len(reference) and peak <= tolerance
        repeat = None
        if opts.repeat_reference:
            with closing(model.synthesize(iter(parts), voice=voice, seed=seed, stream=True)) as direct:
                other = b"".join(direct)
            count, high, quadratic = _distance(reference, other)
            passed = passed and len(reference) == len(other) and high <= tolerance
            repeat = dict(sdk_frames=len(other)//2, compared_frames=count, max_abs_lsb=high,
                          rms_lsb=quadratic, exact_pcm=other == reference)
        return dict(schema="cv2-duplex-v1", passed=passed, model_id=model.ref.model_id, device=model.ref.device,
                    profile=model.plan.profile, precision=model.ref.precision, threads=opts.threads,
                    flow_graph_frames=list(opts.flow_graph_frames), flow_graph_precision=opts.flow_graph_precision,
                    flow_batch_size=opts.flow_batch_size, flow_steps=opts.flow_steps, parts=len(parts),
                    first_before_last=True, http_first_bytes=first_bytes, http_first_s=(first_ns-start_ns)/1e9,
                    load_s=load_s, warmup_s=warmup_s, http_s=(end_ns-start_ns)/1e9, sdk_s=sdk_s,
                    playback=dict(buffer_ms=opts.buffer_ms, signal_dbfs=DEFAULT_SIGNAL_DBFS,
                                  window_ms=WINDOW_MS, **metrics),
                    http_frames=len(pcm)//2, sdk_frames=len(reference)//2,
                    flow_encoder_graph=opts.flow_encoder_graph, wire_exact=wire.matches(pcm),
                    server_packets=len(wire.sizes), sdk_repeat=repeat,
                    sample_rate=24000, audio_s=len(pcm)/48000, exact_pcm=pcm == reference,
                    compared_frames=length, max_abs_lsb=peak, rms_lsb=rms, tolerance_lsb=tolerance)


def _real_main():
    parser = argparse.ArgumentParser(description="Compare one incremental HTTP session with the local SDK.")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--voices", type=Path, required=True)
    parser.add_argument("--case", type=Path, required=True, help="JSON containing voice, seed and parts")
    parser.add_argument("--device", default="cpu", help="cpu or npu:<index>")
    parser.add_argument("--profile", choices=("auto", "eager", "fused", "graph"), default="auto")
    parser.add_argument("--precision", choices=("auto", "fp32", "bf16", "fp16"), default="auto")
    parser.add_argument("--flow-graph-frames", type=int, nargs="+", default=())
    parser.add_argument("--flow-graph-precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--flow-encoder-graph", action="store_true")
    parser.add_argument("--repeat-reference", action="store_true",
                        help="repeat the direct SDK call to measure same-process drift independently")
    parser.add_argument("--flow-batch-size", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--flow-steps", type=int, choices=range(1, 33), default=10)
    parser.add_argument("--max-abs-lsb", type=int, choices=range(33))
    parser.add_argument("--threads", type=int, choices=range(1, 17), default=2)
    parser.add_argument("--warmup", action="store_true", help="run a complete SDK synthesis before the HTTP trial")
    parser.add_argument("--buffer-ms", type=int, default=120, help="simulated playback prebuffer")
    parser.add_argument("--timeout", type=int, default=600, help="HTTP synthesis deadline in seconds")
    opts = parser.parse_args()
    if not 1 <= opts.timeout <= 3600:
        parser.error("invalid timeout")
    if not 0 <= opts.buffer_ms <= 30000:
        parser.error("invalid prebuffer")
    try:
        report = _real(opts)
    except Exception as exc:
        report = dict(schema="cv2-duplex-v1", passed=False, error=type(exc).__name__)
        if isinstance(exc, DuplexError):
            report["code"] = str(exc)
    print(json.dumps(report, allow_nan=False))
    return int(not report["passed"])


if __name__ == "__main__":
    if any(arg.split("=")[0] in ("--model-dir", "--voices", "--case", "--device") for arg in sys.argv[1:]):
        raise SystemExit(_real_main())
    unittest.main()
