"""Loopback-only lifecycle tests. Reuse the duplex suite's fake model and --stage loader."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
import http.client as http
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
from threading import Event
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_cv2_duplex import ROOT, Model, ordinary, pcm, running
import cv2_duplex_client as client
from serving import tts


@contextmanager
def child_process(*args, stdout=subprocess.PIPE):
    with subprocess.Popen([sys.executable, "-I", "-B", "-S", *args], stdin=subprocess.PIPE,
                          stdout=stdout, stderr=subprocess.PIPE, bufsize=0) as proc:
        try:
            yield proc
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)


def signal_fixture():
    """Run in a separate process, with a barrier halfway through shutdown."""
    model = Model()
    original = tts.TTSHTTPServer.serve_forever
    drain = tts.TTSHTTPServer.drain
    previous = signal.getsignal(signal.SIGTERM)

    def serve(server, **kwargs):
        print(server.server_port, flush=True)
        original(server, **kwargs)

    def draining(server):
        drain(server)
        print("draining", flush=True)
        sys.stdin.buffer.read(1)
        model.release.set()

    def synthesize(**_):
        yield b"xy"
        if model.release.wait(15):
            yield b"zz"

    model.synthesize = synthesize
    with patch.object(tts.TTSHTTPServer, "serve_forever", serve), patch.object(
            tts.TTSHTTPServer, "drain", draining):
        tts.serve(model, port=0)
    if signal.getsignal(signal.SIGTERM) == previous:
        print("restored", flush=True)


class Lifecycle(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix", "POSIX signals")
    def test_repeated_stop_does_not_truncate_in_flight_audio(self):
        with child_process(str(Path(__file__).resolve()), "--stage", str(ROOT), "--signal-fixture") as proc:
            def line():
                self.assertTrue(select.select([proc.stdout], [], [], 5)[0])
                return proc.stdout.readline().strip()

            with closing(http.HTTPConnection("127.0.0.1", int(line()), timeout=10)) as conn:
                conn.request("POST", "/v1/tts", json.dumps(dict(voice="demo", text="a")),
                             {"Content-Type": "application/json"})
                with conn.getresponse() as response:
                    self.assertEqual(response.read(2), b"xy")
                    proc.terminate()
                    self.assertEqual(line(), b"draining")
                    proc.terminate()
                    proc.stdin.write(b"x")
                    self.assertEqual(response.read(), b"zz")
            self.assertEqual(line(), b"restored")
            self.assertEqual(proc.wait(timeout=5), 0)

    def test_queued_long_input_and_cancellation(self):
        for cancel in (False, True):
            with self.subTest(cancel=cancel), running(concurrency=1, queue_size=1) as server, \
                    ThreadPoolExecutor(2) as pool:
                first = pool.submit(ordinary, server, "wait")
                try:
                    self.assertTrue(server.model.waiting.wait(5))
                    text = "甲" * 4095
                    with client.Session(server.url, text, voice="demo", timeout=15) as session:
                        reader = pool.submit(b"".join, session.audio())
                        with server.gate:
                            self.assertTrue(server.gate.wait_for(lambda: server.queue, timeout=5))
                        session.send("乙", final=True)
                        self.assertEqual(ordinary(server)[0], 429)
                        if cancel:
                            session.cancel()
                            with self.assertRaisesRegex(client.DuplexError, "^cancelled$"):
                                reader.result(5)
                            with server.gate:
                                self.assertFalse(server.queue)
                                self.assertEqual(len(server.active), 1)
                        else:
                            server.model.release.set()
                            self.assertEqual(reader.result(5), pcm(text + "乙"))
                finally:
                    server.model.release.set()
                self.assertEqual(first.result(5), (200, pcm("wait")))
                self.assertEqual(len(server.model.calls), 1 if cancel else 2)

    def test_cli_preserves_send_error_after_first_audio(self):
        for bad, code in [(b"too-long\n", b"http_413\n"), (b"\xff\n", b"invalid_utf8\n")]:
            with self.subTest(code=code), running(max_chars=2) as server, child_process(
                    str(ROOT / "tools/cv2_duplex_client.py"), "--url", server.url,
                    "--voice", "demo", "--timeout", "12") as proc:
                proc.stdin.write(b"a\n")
                self.assertTrue(select.select([proc.stdout], [], [], 5)[0])
                self.assertEqual(proc.stdout.read(2), pcm("a"))
                rest, stderr = proc.communicate(bad, timeout=10)
                self.assertEqual((proc.returncode, rest, stderr), (1, b"", code))

    @unittest.skipUnless(os.name == "posix", "POSIX pipes")
    def test_cli_deadline_when_player_stops_consuming(self):
        read_fd, write_fd = os.pipe()
        try:
            os.set_blocking(write_fd, False)
            with self.assertRaises(BlockingIOError):
                while True:
                    os.write(write_fd, b"x" * select.PIPE_BUF)
            os.set_blocking(write_fd, True)
            with running() as server, child_process(
                    str(ROOT / "tools/cv2_duplex_client.py"), "--url", server.url,
                    "--voice", "demo", "--timeout", "1", stdout=write_fd) as proc:
                _, stderr = proc.communicate(b"a\n", timeout=10)
                self.assertTrue(server.model.called.is_set())
                self.assertEqual((proc.returncode, stderr), (1, b"deadline_exceeded\n"))
        finally:
            os.close(read_fd)
            os.close(write_fd)

    def test_fragment_limit_across_reads_including_delimiter(self):
        def fragments(*tail):
            chunks = [b"a" * 4096] * 4 + [*tail, b""]
            with patch.object(client.select, "select", return_value=([0], [], [])), \
                    patch.object(client.os, "read", side_effect=chunks):
                return list(client._fragments(Event()))

        self.assertEqual(fragments(b"\r", b"\n"), ["a" * 16384])
        with self.assertRaisesRegex(client.DuplexError, "^fragment_too_long$"):
            fragments(b"x\n")


    def test_abort_interrupts_get_even_when_peer_stays_open(self):
        for started, expired in [(False, False), (True, False), (False, True), (True, True)]:
            entered, release = Event(), Event()

            def stalled(handler, job, encoder=None):
                try:
                    if started:
                        handler._headers(200, "audio/pcm")
                        handler.wfile.write(b"2\r\nxy\r\n")
                    entered.set()
                    release.wait(15)
                finally:
                    handler.server.cancel(job)

            with self.subTest(started=started, expired=expired), patch.object(tts._Handler, "_audio", stalled), \
                    running() as server, client.Session(server.url, "a", voice="demo", timeout=20) as session, \
                    ThreadPoolExecutor(1) as pool:
                try:
                    audio = session.audio()
                    if started:
                        self.assertEqual(next(audio), b"xy")
                    reader = pool.submit(list, audio)
                    self.assertTrue(entered.wait(5))
                    if expired:
                        # Run the timer callback synchronously while the GET is blocked.
                        session._interrupt(expired=True)
                    else:
                        session.cancel()
                    code = "deadline_exceeded" if expired else "cancelled"
                    with self.assertRaisesRegex(client.DuplexError, f"^{code}$"):
                        reader.result(5)
                    session._timer.join(5)
                    self.assertFalse(session._timer.is_alive())
                finally:
                    release.set()

    def test_audio_waits_for_successful_final_ack(self):
        for valid in (True, False):
            with self.subTest(valid=valid), running() as server, \
                    client.Session(server.url, "a", voice="demo", timeout=20) as session, \
                    ThreadPoolExecutor(2) as pool:
                ack, release, eof = Event(), Event(), Event()
                control = session._control
                trailer = client._Response._read_and_discard_trailer

                def delayed(*args, **kwargs):
                    result = control(*args, **kwargs)
                    if kwargs.get("suffix"):
                        ack.set()
                        release.wait(15)
                        return result if valid else {"accepted": False}
                    return result

                def observed(response):
                    trailer(response)
                    eof.set()

                with patch.object(session, "_control", delayed), \
                        patch.object(client._Response, "_read_and_discard_trailer", observed):
                    try:
                        writer = pool.submit(session.send, final=True)
                        self.assertTrue(ack.wait(5))
                        reader = pool.submit(b"".join, session.audio())
                        self.assertTrue(eof.wait(5))
                        self.assertFalse(session._final)
                        self.assertFalse(reader.done())
                    finally:
                        release.set()
                    if valid:
                        self.assertIsNone(writer.result(5))
                        self.assertEqual(reader.result(5), pcm("a"))
                    else:
                        for future in (writer, reader):
                            with self.assertRaisesRegex(client.DuplexError, "^invalid_control_response$"):
                                future.result(5)

    def test_deadline_is_rechecked_after_control_response(self):
        clock = [1.]
        original = tts._Handler._json

        def late(handler, status, value):
            if value.get("accepted"):
                clock[0] = 100.
            original(handler, status, value)

        with running() as server, patch.object(client, "monotonic", lambda: clock[0]), \
                patch.object(tts._Handler, "_json", late), \
                client.Session(server.url, "a", voice="demo", timeout=10) as session:
            with self.assertRaisesRegex(client.DuplexError, "^deadline_exceeded$"):
                session.send(final=True)
            with server.gate:
                self.assertFalse(server.streams.entries)


if __name__ == "__main__":
    if "--signal-fixture" in sys.argv:
        signal_fixture()
    else:
        unittest.main()
