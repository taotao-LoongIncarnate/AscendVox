"""Standard-library TTS client tests. Use synthetic PCM, loopback and local socket pairs only."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, redirect_stderr
from http import client as http
import io
import json
from pathlib import Path
import socket
import sys
import tempfile
from threading import Event, Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    index = sys.argv.index("--stage")
    ROOT = Path(sys.argv[index + 1]).resolve(strict=True)
    if (ROOT / "app/core").is_dir():
        ROOT = ROOT / "app"
    del sys.argv[index:index + 2]
sys.path.insert(0, str(ROOT))

from sdk import open_tts_client
from sdk.tts_client import TTSClient, TTSClientError
from serving.tts import Busy, TTSHTTPServer

PCM = b"\x00\x80\xff\xff\x02\x00\xff\x7f"
HEAD = (b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: audio/pcm\r\n"
        b"X-Sample-Rate: 24000\r\nTransfer-Encoding: chunked\r\n\r\n")
END = b"0\r\n\r\n"


def chunk(pcm):
    return f"{len(pcm):x}\r\n".encode() + pcm + b"\r\n"


class Model:
    sample_rate = 24000

    def __init__(self):
        self.calls = []
        self.waiting, self.release, self.closed = Event(), Event(), Event()

    def list_available_spks(self):
        return ["demo", "second"]

    def preview_text(self, text, *, text_language):
        return dict(text_language=text_language, lexicon=False, segments=[dict(text=text, tokens=2)])

    def synthesize(self, text, **kwargs):
        self.calls.append(kwargs)
        try:
            if not isinstance(text, str):
                for _ in text:
                    yield PCM
                return
            if text == "busy":
                raise Busy
            yield PCM
            if text == "pause":
                self.waiting.set()
                if not self.release.wait(5):
                    raise TimeoutError
            if text == "truncate":
                raise RuntimeError("private-backend-diagnostic")
            yield PCM
        finally:
            self.closed.set()


@contextmanager
def running(**settings):
    with TTSHTTPServer(Model(), port=0, **settings) as server:
        worker = Thread(target=server.serve_forever, args=(.01,))
        worker.start()
        try:
            yield "http://127.0.0.1:" + str(server.server_port), server.model
        finally:
            server.model.release.set()
            server.shutdown()
            worker.join()
    if server.active or server.queue or server.streams.entries or server._connections:
        raise AssertionError("leaked requests or connections")


@contextmanager
def wire(response, *, hold=False, tail=None):
    """Inject exact HTTP bytes on a local socket, including invalid or interrupted framing."""
    left, right = socket.socketpair()
    state = SimpleNamespace(sent=Event(), disconnected=Event(), release=Event(), attempts=0)

    def connect(conn):
        state.attempts += 1
        left.settimeout(conn.timeout)
        conn.sock = left

    def respond():
        with right:
            right.settimeout(5)
            try:
                with right.makefile("rb") as fp:
                    state.line = fp.readline()
                    if not state.line:
                        return
                    state.headers = http.parse_headers(fp)
                    state.body = fp.read(int(state.headers["Content-Length"]))
                right.sendall(response)
                state.sent.set()
                if tail is not None and state.release.wait(5):
                    right.sendall(tail)
                if hold and not right.recv(1):
                    state.disconnected.set()
            except (BrokenPipeError, ConnectionResetError):
                state.disconnected.set()

    thread = Thread(target=respond)
    with patch.object(http.HTTPConnection, "connect", connect):
        thread.start()
        try:
            yield state
        finally:
            state.release.set()
            left.close()
            thread.join(6)
            if thread.is_alive():
                raise AssertionError("client left a connection open")


def collect(client=None):
    with (client or TTSClient()).synthesize("synthetic", voice="demo") as packets:
        return b"".join(packets)


class Contract(unittest.TestCase):
    def test_authenticated_preview_needs_no_voice_or_audio_worker(self):
        with tempfile.TemporaryDirectory() as folder:
            token = Path(folder) / "fixture"
            token.write_text("fixture-only", encoding="ascii")
            with running(token_file=token) as (url, model):
                with self.assertRaisesRegex(TTSClientError, "http_401"):
                    TTSClient(url).preview_text("hello")
                api = TTSClient(url, token_file=token)
                self.assertEqual(api.preview_text("Adé.", text_language="en-NG"),
                                 dict(text_language="en-NG", lexicon=False, segments=[dict(text="Adé.", tokens=2)]))
                self.assertRaises(TTSClientError, api.preview_text, "   ")
                self.assertEqual(model.calls, [])

    def test_local_and_https_endpoints(self):
        cases = [("http://localhost:6000", http.HTTPConnection, "127.0.0.1", 6000, "/v1/tts"),
                 ("http://[::1]/", http.HTTPConnection, "::1", 80, "/v1/tts"),
                 ("https://[2001:db8::abcd]", http.HTTPSConnection, "2001:db8::abcd", 443, "/v1/tts"),
                 ("https://tts.example.org/v1/tts", http.HTTPSConnection, "tts.example.org", None, "/v1/tts"),
                 ("https://proxy.invalid:443/app/v1/tts", http.HTTPSConnection, "proxy.invalid", 443, "/app/v1/tts")]
        for url, cls, host, port, path in cases:
            client = open_tts_client(url)
            self.assertIsInstance(client, TTSClient)
            self.assertEqual(client._target, (cls, host, port, path))
            self.assertEqual(client.duplex("one", voice="demo")._path, path + "/stream")
        for url in (None, b"http://localhost", "", "http://", "ftp://localhost", "http://0.0.0.0",
                    "http://example.org", "http://[::]", "http://localhost:0", "http://localhost:99999",
                    "http://[::1]x", "https://u:p@host", "https://host/#", "https://host/a?b",
                    "https://host/a b/v1/tts", "https://host/a/b", "https://host/%2f/v1/tts",
                    "https://host\\x/v1/tts", "https://host/../v1/tts", "http://localhost/\n/v1/tts",
                    "http://localhost/v1/tts/stream"):
            self.assertRaisesRegex(TTSClientError, "^invalid_endpoint_or_missing_tls$", TTSClient, url)

    def test_request_scoped_wav(self):
        raw = b"RIFF" + bytes(4) + b"WAVE" + bytes(60)
        with running(cosyvoice_api=True) as (url, model), tempfile.TemporaryDirectory() as root:
            client = TTSClient(url)
            with client.synthesize_reference("Kumasi", wav=raw, prompt_text="Test.", text_language="en") as audio:
                self.assertEqual(b"".join(audio), PCM * 2)
                self.assertTrue(audio.complete)
            call = model.calls[-1]
            self.assertEqual(call["prompt_wav"].read(), raw)
            self.assertEqual((call["voice"], call["prompt_text"], call["text_language"]), ("", "Test.", "en"))
            out = Path(root).resolve() / "speech.wav"
            n = client.save_reference_wav("Lagos", out, wav=raw, mode="instruct2", instruct_text="whisper", seed=0)
            self.assertEqual(n, len(PCM))
            self.assertEqual(model.calls[-1]["instruct_text"], "whisper")
            self.assertRaises(TTSClientError, client.synthesize_reference, "A", wav="/srv/speech.wav")
            self.assertRaises(TTSClientError, client.synthesize_reference, "A", wav=raw)
            self.assertEqual(len(model.calls), 2)

    def test_voice_conversion_keeps_the_two_roles_separate(self):
        source = b"RIFF" + bytes(4) + b"WAVE" + bytes(range(64))
        target = b"RIFF" + bytes(4) + b"WAVE" + b"target" * 12
        with running(cosyvoice_api=True) as (url, model), tempfile.TemporaryDirectory() as root:
            client = TTSClient(url)
            with client.convert_voice(source, target, seed=12) as audio:
                self.assertEqual(b"".join(audio), PCM * 2)
                self.assertTrue(audio.complete)
            call = model.calls[-1]
            self.assertEqual((call["mode"], call["seed"], call["stream"]), ("vc", 12, True))
            self.assertEqual((call["source_wav"].read(), call["prompt_wav"].read()), (source, target))
            out = Path(root).resolve() / "vc.wav"
            self.assertEqual(client.save_converted_wav(source, target, out, stream=False), len(PCM))
            self.assertFalse(model.calls[-1]["stream"])
            self.assertRaises(TTSClientError, client.convert_voice, "/bad.wav", target)
            self.assertRaises(TTSClientError, client.convert_voice, source, target, speed=.9)
            self.assertRaises(TTSClientError, client.synthesize_reference, "A", wav=target, mode="vc")
            self.assertEqual(len(model.calls), 2)

    def test_telephone_audio_from_temporary_wavs(self):
        from audio.telephony import CODECS, TelephonyEncoder
        raw = b"RIFF" + bytes(4) + b"WAVE" + bytes(60)
        with running(cosyvoice_api=True) as (url, model):
            client = TTSClient(url)
            for codec in CODECS:
                reference = TelephonyEncoder(codec)
                expected = reference.feed(PCM * 2) + reference.finish()
                for source in (client.synthesize_reference("Accra", wav=raw, mode="cross_lingual", codec=codec),
                               client.convert_voice(raw, raw, codec=codec)):
                    with source as packets:
                        self.assertEqual(b"".join(packets), expected)
                        self.assertEqual((packets.frames, packets.sample_rate, packets.codec), (3, 8000, codec))
                        self.assertTrue(packets.complete)
            self.assertRaisesRegex(TTSClientError, "wav_requires", client.save_converted_wav,
                                   raw, raw, None, codec="alaw")
            self.assertRaisesRegex(TTSClientError, "invalid_audio_format", client.convert_voice,
                                   raw, raw, codec="invalid")
            self.assertEqual(len(model.calls), 2 * len(CODECS))

    def test_explicit_reading_language(self):
        with running() as (url, model):
            client = TTSClient(url)
            for method in (client.synthesize, client.telephony):
                with method("Adé, your balance is ₦12.", voice="demo", text_language="en") as packets:
                    self.assertTrue(b"".join(packets))
                self.assertEqual(model.calls[-1]["text_language"], "en")

    def test_telephone_audio(self):
        from audio.telephony import CODECS, TelephonyEncoder
        with running() as (url, model):
            client = TTSClient(url)
            for codec in CODECS:
                reference = TelephonyEncoder(codec)
                with client.telephony("demo", voice="demo", codec=codec) as packets:
                    self.assertEqual(b"".join(packets), reference.feed(PCM * 2) + reference.finish())
                    self.assertEqual((packets.frames, packets.sample_rate), (3, 8000))
                    self.assertTrue(packets.complete)
            self.assertEqual(len(model.calls), 3)

    def test_ogg_opus_live_pages_and_source_frames(self):
        try:
            import soundfile as sf
        except ImportError:
            self.skipTest("requires kit soundfile")
        if not sf.check_format("OGG", "OPUS"):
            self.skipTest("requires libsndfile with Opus")
        from audio.opus import OpusEncoder
        from tools.cv2_duplex_client import _opus_pages

        def count(encoded):
            with sf.SoundFile(io.BytesIO(encoded)) as recording:
                self.assertEqual((recording.samplerate, recording.channels), (24000, 1))
                return len(recording.buffer_read(-1, "int16")) // 2

        # Fragment a sample at the first byte. The first 100 ms already yield an audio page.
        enc = OpusEncoder()
        pcm = PCM * 600
        first = enc.feed(pcm[:1]) + enc.feed(pcm[1:])
        self.assertGreaterEqual(first.count(b"OggS"), 3)
        encoded = first + enc.feed(pcm) + enc.finish()
        self.assertEqual(count(encoded), 4800)
        pieces = (encoded[i:i+7] for i in range(0, len(encoded), 7))
        pages = list(_opus_pages(pieces, 9600))
        self.assertEqual((pages[0][1], pages[1][1], pages[-1][1]), (0, 0, 4800))
        self.assertRaisesRegex(TTSClientError, "incomplete_audio", list, _opus_pages([encoded[:-1]], 9600))

        raw = b"RIFF" + bytes(4) + b"WAVE" + bytes(60)
        with running(cosyvoice_api=True) as (url, _), tempfile.TemporaryDirectory() as folder:
            c = TTSClient(url, max_audio_seconds=8 / 24000)
            path = Path(folder) / "voice.opus"
            self.assertEqual(c.save_opus("Accra", path, voice="demo"), 8)
            self.assertEqual(count(path.read_bytes()), 8)
            with c.synthesize_reference("Lagos", wav=raw, mode="cross_lingual", codec="opus") as r:
                self.assertEqual(count(b"".join(r)), 8)
                self.assertEqual((r.sample_rate, r.frames, r.complete), (24000, 8, True))
            with c.duplex("first", voice="demo", codec="opus") as session:
                session.send(" second", final=True)
                self.assertEqual(count(b"".join(session.audio())), 8)
            with TTSClient(url, max_audio_seconds=7 / 24000).opus("Accra", voice="demo") as stream:
                self.assertRaisesRegex(TTSClientError, "audio_too_long", list, stream)

    def test_duplex_phone_limit_in_source_frames(self):
        from audio.telephony import CODECS

        with running() as (url, model):
            # Two fragments produce eight 24 kHz frames, hence three 8 kHz frames.
            for codec in CODECS:
                for allowed in (6, 8):
                    client = TTSClient(url, max_audio_seconds=allowed / 24000, timeout=4.)
                    with client.duplex("first", voice="demo", codec=codec) as session:
                        session.send(" second", final=True)
                        if allowed == 6:
                            self.assertRaisesRegex(TTSClientError, "^audio_too_long$", list, session.audio())
                        else:
                            self.assertEqual(len(b"".join(session.audio())), 3 * session.sample_width)

    def test_local_request_limits(self):
        for field, too_big in (("timeout", 86401), ("max_audio_seconds", 3601)):
            for value in (0, -1, True, None, "1", float("inf"), float("nan"), too_big):
                self.assertRaises(TTSClientError, TTSClient, **{field: value})
        self.assertRaises(TTSClientError, TTSClient, max_audio_seconds=1/48000)
        client = TTSClient()
        args = dict(text="synthetic", voice="demo")
        with patch.object(http.HTTPConnection, "connect") as connect:
            for change in (dict(text=""), dict(text="\0"), dict(text=b"binary"), dict(text="\ud800"),
                           dict(text="a"*4097), dict(voice="  "), dict(voice=[]), dict(voice="v"*65537),
                           dict(voice="歌"*23000), dict(mode="vc"), dict(mode="instruct2"), dict(text_language="yo"),
                           dict(instruct_text="forbidden"), dict(mode="instruct2", instruct_text="a"*1025),
                           dict(speed=.5), dict(speed=.4, stream=False), dict(speed=True), dict(stream=1),
                           dict(speed=float("nan")), dict(seed=True), dict(seed=-1), dict(seed=1 << 63)):
                self.assertRaises(TTSClientError, client.synthesize, **{**args, **change})
            self.assertRaises(TypeError, client.synthesize, **args, prompt_wav="not-an-upload")
            self.assertRaises(TypeError, client.duplex, "synthetic", voice="demo", source_wav=b"not-an-upload")
            self.assertRaises(TTSClientError, client.duplex, b"\x00", voice="demo")
            with client.synthesize(**args) as audio:
                self.assertFalse(audio.complete)
            self.assertRaisesRegex(TTSClientError, "cancelled", next, audio)
            connect.assert_not_called()

    def test_authorization_fixed_length_and_utf8(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic"
            client = TTSClient("http://localhost/proxy/v1/tts", token_file=path)
            for fixture in (None, b"", b"bad value", b"bad\x00", b"\xff", b"a"*4097):
                if fixture is not None:
                    path.write_bytes(fixture)
                with patch.object(http.HTTPConnection, "connect") as connect:
                    self.assertRaisesRegex(TTSClientError, "invalid_token_file", collect, client)
                    connect.assert_not_called()
            for value in ("fixture-a", "fixture-b"):
                path.write_text(value + "\n")
                with wire(HEAD + chunk(PCM) + END) as state:
                    with client.synthesize("例子", voice="demo", mode="instruct2", instruct_text="轻声",
                                           stream=False, speed=1.5, seed=7) as packets:
                        self.assertEqual(b"".join(packets), PCM)
                    self.assertEqual(state.line, b"POST /proxy/v1/tts HTTP/1.1\r\n")
                    self.assertEqual(state.headers.get_all("Authorization"), ["Bearer " + value])
                    self.assertEqual(state.headers.get_all("Content-Length"), [str(len(state.body))])
                    self.assertEqual(state.headers.get_all("Content-Type"), ["application/json"])
                    self.assertNotIn("Transfer-Encoding", state.headers)
                    self.assertIn("例子".encode(), state.body)
                    self.assertEqual(json.loads(state.body), dict(text="例子", voice="demo", mode="instruct2",
                                     instruct_text="轻声", stream=False, speed=1.5, seed=7))

    def test_real_handler_modes_authentication_and_first_packet(self):
        with tempfile.TemporaryDirectory() as tmp:
            token = Path(tmp) / "synthetic"
            token.write_bytes(b"fixture-only\n")
            with running(token_file=token) as (url, model):
                self.assertRaisesRegex(TTSClientError, "^http_401$", collect, TTSClient(url))
                client = TTSClient(url + "/v1/tts", token_file=token)
                with client.synthesize("pause", voice="demo") as audio:
                    self.assertEqual(next(audio), PCM)
                    self.assertFalse(audio.complete)
                    self.assertEqual(audio.frames, 4)
                    self.assertTrue(model.waiting.wait(2))
                    self.assertFalse(model.closed.is_set())
                    model.release.set()
                    self.assertEqual(list(audio), [PCM])
                    self.assertTrue(audio.complete)
                    self.assertEqual(audio.frames, 8)
                    self.assertEqual(audio.sample_rate, 24000)
                self.assertRaises(StopIteration, next, audio)
                self.assertRaisesRegex(TTSClientError, "^already_used$", audio.__enter__)
                for opts in (dict(mode="sft", stream=False, speed=.5), dict(mode="cross_lingual"),
                             dict(mode="instruct2", instruct_text="柔和", seed=2**63-1)):
                    self.assertEqual(b"".join(client.synthesize("test", voice="second", **opts)), PCM*2)
                self.assertEqual(model.calls[0], dict(mode="zero_shot", voice="demo", stream=True, speed=1.,
                                                    seed=None, instruct_text=""))
                self.assertEqual(model.calls[1]["speed"], .5)
                self.assertEqual(model.calls[-1]["instruct_text"], "柔和")
                for voice, text, error in (("wrong", "valid", "http_400"), ("demo", "busy", "http_429"),
                                           ("demo", "truncate", "invalid_chunk")):
                    with client.synthesize(text, voice=voice) as packets:
                        self.assertRaisesRegex(TTSClientError, "^" + error + "$", list, packets)
                        self.assertFalse(packets.complete)

    def test_stream_reading_language_is_sent_once_on_creation(self):
        with running(concurrency=2) as (url, model):
            client = TTSClient(url, timeout=4.)
            with client.duplex("Your balance is GH₵35.", voice="demo", text_language="en") as session:
                session.send("50.", final=True)
                self.assertEqual(b"".join(session.audio()), PCM*2)
            self.assertEqual(model.calls[-1]["text_language"], "en")
            self.assertRaises(TTSClientError, client.duplex, "invalid", voice="demo", text_language="xx")

    def test_incremental_session_and_custom_limit(self):
        with running(concurrency=2) as (url, model):
            for limit in (1., 4/24000):
                client = TTSClient(url, max_audio_seconds=limit, timeout=4.)
                with client.duplex("first", voice="demo") as session:
                    if limit < 1:
                        # Let the final ACK finish first. Concurrent cancellation can
                        # otherwise deliver audio_too_long to the sender as well.
                        session.send("second", final=True)
                        self.assertRaisesRegex(TTSClientError, "^audio_too_long$", list, session.audio())
                        continue
                    with ThreadPoolExecutor(1) as pool:
                        read = pool.submit(b"".join, session.audio())
                        session.send("second", final=True)
                        self.assertEqual(read.result(3), PCM*2)



class Framing(unittest.TestCase):
    def test_partial_samples_and_large_chunk(self):
        for payload, expected in ((chunk(PCM[:1]) + chunk(PCM[1:2]), PCM[:2]),
                                  (b"".join(chunk(bytes([b])) for b in PCM), PCM),
                                  (chunk(PCM[:3]) + chunk(PCM[3:]), PCM),
                                  (chunk(PCM*20000), PCM*20000)):
            with wire(HEAD + payload + END), TTSClient().synthesize("test", voice="demo") as audio:
                parts = list(audio)
                self.assertTrue(all(0 < len(p) <= 65536 and len(p) % 2 == 0 for p in parts))
                self.assertEqual(b"".join(parts), expected)
                self.assertEqual(audio.frames * 2, len(expected))
                self.assertTrue(audio.complete)

    def test_sample_ready_before_end_of_current_http_chunk(self):
        with wire(HEAD + b"8\r\n" + PCM[:2], tail=PCM[2:] + b"\r\n" + END) as state:
            with TTSClient(timeout=3).synthesize("test", voice="demo") as audio:
                self.assertEqual(next(audio), PCM[:2])
                self.assertFalse(audio.complete)
                state.release.set()
                self.assertEqual(b"".join(audio), PCM[2:])
                self.assertTrue(audio.complete)

    def test_strict_headers(self):
        for head in (HEAD.replace(b"1.1", b"1.0"), HEAD.replace(b"24000", b"16000"),
                     HEAD.replace(b"audio/pcm", b"audio/wav"), HEAD.replace(b"chunked", b"gzip, chunked"),
                     HEAD.replace(b"X-Sample-Rate: 24000\r\n", b""),
                     HEAD.replace(b"Transfer-Encoding: chunked\r\n", b""),
                     *(HEAD[:-2] + extra + b"\r\n\r\n" for extra in (
                         b"Content-Length: 8", b"Trailer: x", b"Content-Encoding: gzip",
                         b"Transfer-Encoding: chunked", b"X-Sample-Rate: 24000", b"Content-Type: audio/pcm"))):
            with wire(head + chunk(PCM) + END):
                self.assertRaisesRegex(TTSClientError, "^invalid_audio_headers$", collect)

    def test_rejected_empty_odd_or_corrupt_framing(self):
        for payload in (b"", END, chunk(PCM), chunk(PCM) + b"0\r\n", chunk(PCM) + b"0\r\nX: 1\r\n\r\n",
                        chunk(PCM[:-1]) + END, b"8\r\n" + PCM[:3], b"8\r\n" + PCM + b"XX" + END,
                        b"8\n" + PCM + b"\r\n" + END, b"8\r\n" + PCM + b"\r\n0\r\nZZ",
                        b"+8\r\n", b"-1\r\n", b"0x8\r\n", b"8;extension\r\n", b"0"*17 + b"\r\n\r\n"):
            with wire(HEAD + payload), TTSClient().synthesize("test", voice="demo") as audio:
                self.assertRaises(TTSClientError, list, audio)
                self.assertFalse(audio.complete)
                self.assertRaises(TTSClientError, next, audio)

    def test_audio_limit_checked_before_large_read(self):
        client = TTSClient(max_audio_seconds=4/24000)
        with wire(HEAD + chunk(PCM) + END):
            self.assertEqual(collect(client), PCM)
        for payload in (b"ffffffffffffffff\r\n", chunk(PCM[:1]) + chunk(PCM), chunk(PCM) + b"1\r\n"):
            with wire(HEAD + payload, hold=True) as state:
                self.assertRaisesRegex(TTSClientError, "^audio_too_long$", collect, client)
                self.assertTrue(state.disconnected.wait(2))

    def test_no_redirect_no_retry_no_sensitive_diagnostics(self):
        secret = "fixture-private"
        with redirect_stderr(io.StringIO()) as log:
            for status in (201, 302, 401, 429, 500, 503):
                response = (f"HTTP/1.1 {status} {secret}\r\nLocation: https://untrusted.invalid/\r\n"
                            f"Content-Length: {len(secret)}\r\n\r\n{secret}").encode()
                with wire(response) as state, TTSClient().synthesize(secret, voice="demo") as packets:
                    self.assertRaisesRegex(TTSClientError, f"^http_{status}$", list, packets)
                    self.assertEqual(state.attempts, 1)
            with wire(secret.encode() + b"\r\n"):
                self.assertRaisesRegex(TTSClientError, "^transport_failed$", collect)
        self.assertEqual(log.getvalue(), "")


class Lifetime(unittest.TestCase):
    def test_exit_interrupts_a_blocked_reader(self):
        # Before response headers, after connection detachment, and halfway through a sample.
        for prefix in (b"", HEAD, HEAD + b"2\r\n\x00"):
            with wire(prefix, hold=True) as state, ThreadPoolExecutor(1) as pool:
                with TTSClient(timeout=8).synthesize("test", voice="demo") as stream:
                    task = pool.submit(next, stream)
                    self.assertTrue(state.sent.wait(2))
                    self.assertRaisesRegex(TTSClientError, "already_reading", next, stream)
                self.assertRaisesRegex(TTSClientError, "^cancelled$", task.result, 2)
                self.assertTrue(state.disconnected.wait(2))
                self.assertFalse(stream.complete)
                stream.cancel()
                stream.close()

    def test_cancel_paused_stream(self):
        with wire(HEAD + chunk(PCM), hold=True) as state:
            with TTSClient().synthesize("test", voice="demo") as stream:
                self.assertEqual(next(stream), PCM)
                stream.cancel()
                self.assertTrue(state.disconnected.wait(2))
                self.assertRaisesRegex(TTSClientError, "^cancelled$", next, stream)
                self.assertFalse(stream.complete)

    def test_absolute_deadline_between_chunks(self):
        with wire(HEAD + chunk(PCM), hold=True) as state:
            with TTSClient(timeout=.4).synthesize("test", voice="demo") as stream:
                self.assertEqual(next(stream), PCM)
                self.assertTrue(state.disconnected.wait(3))
                self.assertRaisesRegex(TTSClientError, "^deadline_exceeded$", next, stream)
                self.assertFalse(stream.complete)

    def test_absolute_deadline_during_read(self):
        with wire(HEAD + b"8\r\n" + PCM[:1], hold=True) as state:
            self.assertRaisesRegex(TTSClientError, "^deadline_exceeded$", collect, TTSClient(timeout=.3))
            self.assertTrue(state.disconnected.wait(2))

    def test_timer_start_failure_is_safe(self):
        with patch("sdk.tts_client.Timer.start", side_effect=RuntimeError("private")), \
                patch.object(http.HTTPConnection, "connect") as connect:
            self.assertRaisesRegex(TTSClientError, "^timer_unavailable$", collect)
            connect.assert_not_called()


class Download(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "out.wav"
        self.client = TTSClient(timeout=4.)

    def save(self):
        return self.client.save_wav("synthetic", self.path, voice="demo", speed=.75, stream=False)

    def test_private_valid_wav(self):
        with wire(HEAD + chunk(PCM[:3]) + chunk(PCM[3:]) + END) as state:
            self.assertEqual(self.save(), 4)
            self.assertEqual(json.loads(state.body)["speed"], .75)
        self.assertEqual(list(self.root.iterdir()), [self.path])
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        with wave.open(str(self.path)) as wav:
            self.assertEqual(wav.getparams()[:4], (1, 2, 24000, 4))
            self.assertEqual(wav.readframes(4), PCM)

    def test_existing_target_and_symlink_are_untouched(self):
        self.path.write_bytes(b"owner")
        with patch.object(http.HTTPConnection, "connect") as connect:
            self.assertRaisesRegex(TTSClientError, "^output_exists$", self.save)
            target = self.path
            self.path = self.root / "link.wav"
            self.path.symlink_to(target)
            self.assertRaisesRegex(TTSClientError, "^unsafe_output_path$", self.save)
            self.assertTrue(self.path.is_symlink())
            self.assertEqual(target.read_bytes(), b"owner")
            connect.assert_not_called()

    def test_incomplete_or_disk_error_removes_staging_file(self):
        for payload in (END, chunk(PCM) + b"0\r\n", chunk(PCM[:-1]) + END, chunk(PCM) + b"Z\r\n"):
            with wire(HEAD + payload):
                self.assertRaises(TTSClientError, self.save)
                self.assertEqual(list(self.root.iterdir()), [])
        with wire(HEAD + chunk(PCM) + END), patch.object(wave.Wave_write, "writeframesraw",
                                                      side_effect=OSError("private")):
            self.assertRaisesRegex(TTSClientError, "^output_failed$", self.save)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_publish_race_does_not_replace_existing_output(self):
        with wire(HEAD + chunk(PCM), tail=END) as state, ThreadPoolExecutor(1) as pool:
            future = pool.submit(self.save)
            self.assertTrue(state.sent.wait(2))
            self.assertFalse(self.path.exists())
            self.path.write_bytes(b"late-owner")
            state.release.set()
            self.assertRaisesRegex(TTSClientError, "^output_exists$", future.result, 3)
        self.assertEqual(list(self.root.iterdir()), [self.path])
        self.assertEqual(self.path.read_bytes(), b"late-owner")


if __name__ == "__main__":
    unittest.main()
