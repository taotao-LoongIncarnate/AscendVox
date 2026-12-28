"""No model dependencies. Exercise installed and standalone HTTP client contracts."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from threading import Thread
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i+1]).resolve(strict=True) / "app"
    del sys.argv[i:i+2]
sys.path.insert(0, str(ROOT))
import ascendvox as av

FAMILIES = {item["family"]: item for item in av.list_models()}
MODEL = "wsp-" + "a" * 64


@contextmanager
def service(change=None):
    requests = []

    class Fixture(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            pcm = self.rfile.read(int(self.headers["Content-Length"]))
            requests.append((self.path, self.headers["X-Model-Id"], self.headers["X-Request-Id"], pcm))
            reply = dict(request_id=self.headers["X-Request-Id"], language=self.headers["X-Language"],
                         model_id=self.headers["X-Model-Id"], pcm_sha256=hashlib.sha256(pcm).hexdigest(),
                         mode="eager", text="private words", tokens=[7, 9], eos=True, error=None,
                         ok=True, timing_ms={"queue": 0, "backend": 1.2, "server": 1.7})
            code, data = change(reply) if change else (200, reply)
            if not isinstance(data, bytes):
                data = json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)

    with ThreadingHTTPServer(("127.0.0.1", 0), Fixture) as server:
        thread = Thread(target=server.serve_forever, args=(.015,))
        thread.start()
        try:
            yield server.server_port, requests
        finally:
            server.shutdown()
            thread.join()


class Registration(unittest.TestCase):
    def test_local_preview_matches_standalone_reading_at_every_split(self):
        if "whisper" in FAMILIES:
            self.assertFalse(FAMILIES["whisper"]["preview_text"])
            self.assertEqual(FAMILIES["whisper"]["commands"], ["transcribe", "translate"])
            with self.assertRaises(av.Unavailable):
                av.preview_text("test", family="whisper")
        if "cosyvoice2" not in FAMILIES:
            return
        self.assertTrue(FAMILIES["cosyvoice2"]["preview_text"])
        self.assertEqual(FAMILIES["cosyvoice2"]["commands"], ["synthesize"])
        rows = [("en-GH", "Your total is GHS 4.05.", "four cedis and five pesewas"),
                ("en-NG", "Send ₦2.50 to 0803 002 0407.", "two naira and fifty kobo"),
                ("en", "At 09:05 the fare is $1.50.", "nine oh five"),
                ("zh", "重3.50kg，涨幅12.5%。", "三点五零千克")]
        for language, raw, phrase in rows:
            expected = av.preview_text(raw, text_language=language)
            from models.cosyvoice2.stream_text import fragments
            from sdk.tts_client import preview_text
            self.assertIn(phrase, expected)
            self.assertEqual(expected, preview_text(raw, text_language=language))
            for i in range(1, len(raw)):
                self.assertEqual("".join(fragments((raw[:i], raw[i:]), language)), expected)
            self.assertEqual("".join(fragments(iter(raw), language)), expected)
        with self.assertRaises(ValueError):
            av.preview_text("hello", text_language="unknown")
        for dep in ("torch", "numpy", "transformers", "onnxruntime"):
            self.assertNotIn(dep, sys.modules)

    def test_minimal_installation(self):
        self.assertTrue(FAMILIES)
        if "cosyvoice2" in FAMILIES:
            self.assertEqual(FAMILIES["cosyvoice2"]["clients"], ["http"])
            resident = av.open_client("cosyvoice2", "http://127.0.0.1:8080")
            self.assertIs(type(resident), type(av.open_tts_client()))
            with self.assertRaises(av.Unavailable):
                av.open_client("cosyvoice2", protocol="short")
        if "whisper" in FAMILIES:
            self.assertEqual(FAMILIES["whisper"]["clients"], ["http", "short", "orders"])
            with av.open_client("whisper", protocol="short", port=8080, language="en",
                                expected_id="naijavox") as session:
                self.assertEqual(session.model_id, "naijavox")
            with self.assertRaises(ValueError):
                av.open_client("whisper", protocol="short", port=8080, language="en", expected_id=MODEL)
        for dep in ("numpy", "torch", "torch_npu", "transformers", "onnxruntime"):
            self.assertNotIn(dep, sys.modules)

    def test_independent_client_can_use_a_different_protocol(self):
        factory = Mock(return_value=object())
        clients = {"events": factory}
        provider = av.Provider("fixture", {("segment", "stream"): "live"}, (), Mock(), Mock(), clients=clients)
        providers = av.Registry().register(provider)
        clients.clear()
        with self.assertRaises(av.Unavailable):
            av.open_client("fixture", catalog=providers)
        self.assertIs(av.open_client("fixture", protocol="events", catalog=providers, channel=3),
                      factory.return_value)
        factory.assert_called_once_with(channel=3)
        with self.assertRaises(ValueError):
            av.Registry().register(av.Provider("fixture", provider.routes, (), Mock(), Mock(), clients={"bad": None}))


@unittest.skipUnless("whisper" in FAMILIES, "Whisper transport is absent from a synthesis-only kit")
class Whisper(unittest.TestCase):
    def test_resident_api_attachment_is_pinned_and_close_never_stops_a_peer(self):
        uploads = []

        class Orders(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def respond(self, value, *, request=None):
                data = json.dumps(value).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                if request:
                    self.send_header("X-Request-Id", request)
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path != "/health":
                    return self.send_error(404)
                self.respond(dict(status="ready", port=self.server.server_port, host="127.0.0.1",
                                  languages=["en", "ig"], language="en", route="full-graph",
                                  model=MODEL, max_seconds=30, max_batch=4))

            def do_POST(self):
                if self.path != "/v1/audio/transcriptions":
                    return self.send_error(404)
                body = self.rfile.read(int(self.headers["Content-Length"]))
                lang = self.headers["X-Language"]
                uploads.append((self.headers["X-Model-Id"], lang, body))
                self.respond(dict(text=lang, language=lang, timestamp_basis="audio_slices",
                                  segments=[dict(id=0, text=lang, start=0, end=1,
                                                 start_sample=0, end_sample=16000)]), request=lang)

        with ThreadingHTTPServer(("127.0.0.1", 0), Orders) as server:
            thread = Thread(target=server.serve_forever, args=(.01,))
            thread.start()
            try:
                def connect(expected_id=MODEL):
                    return av.open_client("whisper", protocol="orders", port=server.server_port,
                                          expected_id=expected_id, timeout=5)
                with patch("subprocess.Popen", side_effect=AssertionError("unexpected service launch")):
                    with self.assertRaises(ValueError):
                        connect(None)
                    with self.assertRaises(RuntimeError):
                        connect("wsp-" + "b" * 64)
                    self.assertEqual(uploads, [])
                    with connect() as client:
                        self.assertFalse(client.owns_service)
                        rows = list(client.transcribe_many([b"first", b"second"], languages=["ig", "en"]))
                        self.assertEqual([info.language for _, info in rows], ["ig", "en"])
                        self.assertEqual([parts[0].end_sample for parts, _ in rows], [16000, 16000])
                        self.assertCountEqual(uploads, [(MODEL, "ig", b"first"), (MODEL, "en", b"second")])
                    with self.assertRaises(RuntimeError):
                        client.health()
                    with connect() as fresh:
                        self.assertEqual(fresh.health()["model"], MODEL)
            finally:
                server.shutdown()
                thread.join()

    def test_limits_rejected_before_sending(self):
        with self.assertRaises(ValueError):
            av.open_client("whisper", port=True, expected_id=MODEL)
        with self.assertRaises(ValueError):
            av.open_client("whisper", port=18080, expected_id="wrong")
        with self.assertRaises(ValueError):
            av.open_client("whisper", port=18080, expected_id=MODEL, timeout=float("nan"))
        client = av.open_client("whisper", port=18080, expected_id=MODEL)
        with patch("sdk.ascend.HTTPConnection") as connection:
            for pcm in (b"", b"x", b"x"*960002, b"RIFF0000WAVE", ["bad"]):
                with self.assertRaises(ValueError):
                    client.transcribe(pcm, language="en")
            with self.assertRaises(ValueError):
                client.transcribe(b"ab", language="en\r\n")
            connection.assert_not_called()

    def test_overlapping_calls_never_share_socket_or_audio(self):
        with service() as (port, requests):
            client = av.open_client("whisper", port=port, expected_id=MODEL)
            with ThreadPoolExecutor(max_workers=3) as pool:
                replies = list(pool.map(lambda n: client.transcribe(b"xy"*n, language="en"), [2, 3, 4]))
        self.assertEqual([r.samples for r in replies], [2, 3, 4])
        self.assertEqual(len({r.request_id for r in replies}), 3)
        self.assertEqual({req[2] for req in requests}, {r.request_id for r in replies})
        self.assertTrue(all(r[:2] == ("/v1/transcribe", MODEL) for r in requests))
        self.assertTrue(all(r.model_id == MODEL and r.tokens == (7, 9) and r.text == "private words" for r in replies))
        self.assertNotIn("private words", repr(replies))

    def test_mismatch_incomplete_or_ambiguous_reply_fails(self):
        for changed in (dict(request_id="foreign"), dict(model_id="other"), dict(language="es"),
                        dict(pcm_sha256="wrong"), dict(preview804=False), dict(truncated=True), dict(eos=False),
                        dict(fallback=True), dict(error="bad"), dict(ok=1), dict(text=123),
                        dict(tokens=[True]), dict(tokens=[0]*257), dict(timing_ms=None)):
            with self.subTest(keys=list(changed)), service(lambda r: (200, dict(r, **changed))) as (port, calls):
                client = av.open_client("whisper", port=port, expected_id=MODEL)
                with self.assertRaises(RuntimeError) as error:
                    client.transcribe(b"xy", language="en")
                self.assertEqual(error.exception.status, 200)
                self.assertNotIn("private", str(error.exception))
                self.assertEqual(len(calls), 1)
        with service(lambda r: (200, b'{"ok":true,"ok":true}')) as (port, calls):
            with self.assertRaisesRegex(RuntimeError, "invalid server response"):
                av.open_client("whisper", port=port, expected_id=MODEL).transcribe(b"ab", language="en")

    def test_no_automatic_resubmission(self):
        with service(lambda r: (409, {"error":"model_identity_mismatch"})) as (port, calls):
            client = av.open_client("whisper", port=port, expected_id=MODEL)
            with self.assertRaises(RuntimeError) as error:
                client.transcribe(b"ab", language="en")
            self.assertEqual(error.exception.status, 409)
            self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
