"""Private HTTP fixtures for short-session cancellation, framing and transport budgets."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import gc
import hashlib
from http.client import HTTPResponse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    index = sys.argv.index("--stage")
    ROOT = Path(sys.argv[index + 1]).resolve(strict=True)
    del sys.argv[index:index+2]
APP = ROOT / "app"
sys.path.insert(0, str(APP if (APP/"core").is_dir() else ROOT))
from sdk.ascend import ShortSession, RecognitionError

GUARD = 5


def headers(length):
    return (f"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {length}\r\n\r\n").encode()


@contextmanager
def serve(script):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def do_POST(self):
            pcm = self.rfile.read(int(self.headers["Content-Length"]))
            data = dict(ok=True, model_id="naijavox", run_id="mock", request_id=self.headers["X-Request-Id"],
                        pcm_sha256=hashlib.sha256(pcm).hexdigest(), language="en", port773=self.server.server_port,
                        preview804=self.headers["X-Interim"] == "1", eos=True, truncated=False,
                        tokens=[12], tokens9=[12], token_count=1, accepted9=0, text="fixture", timing_ms={})
            self.close_connection = True
            try:
                script(self, json.dumps(data).encode())
            except (ConnectionError, TimeoutError):
                pass

    failures = []
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as listener:
        listener.daemon_threads = False
        listener.handle_error = lambda *_: failures.append(sys.exception())
        worker = threading.Thread(target=listener.serve_forever, args=(.02,))
        worker.start()
        try:
            yield listener.server_port
        finally:
            listener.shutdown()
            worker.join(GUARD)
    if worker.is_alive() or failures:
        raise AssertionError(("mock listener did not shut down cleanly", failures))


class Transport(unittest.TestCase):
    def test_cancel_during_detached_body_and_do_not_reuse_prefix(self):
        for action in ("reset", "close"):
            reading, release = threading.Event(), threading.Event()
            calls = []
            read = HTTPResponse.read

            def observe(*args, **kwargs):
                reading.set()
                return read(*args, **kwargs)

            def answer(h, raw):
                calls.append(h.headers)
                if len(calls) == 1:
                    h.wfile.write(headers(len(raw)) + raw[:1])
                    release.wait(GUARD*2)
                else:
                    h.wfile.write(headers(len(raw)) + raw)

            with self.subTest(action=action), serve(answer) as port, ShortSession(port, "en", timeout=15) as client,\
                    ThreadPoolExecutor(2) as pool, patch.object(HTTPResponse, "read", observe):
                task = pool.submit(client.feed, b"\x01\0"*100)
                try:
                    self.assertTrue(reading.wait(GUARD))
                    self.assertIsNone(client._client.sock)
                    cancel = pool.submit(getattr(client, action))
                    with self.assertRaisesRegex(RecognitionError, "cancelled"):
                        task.result(2)
                    cancel.result(2)
                finally:
                    release.set()
                if action == "reset":
                    item = client.feed(b"\x02\0", final=True)
                    self.assertEqual(item.samples, 1)
                    self.assertNotIn("X-Draft9", calls[1])
                else:
                    with self.assertRaisesRegex(RuntimeError, "closed"):
                        client.feed(b"\x02\0", final=True)

    def test_malformed_length_or_chunked_reply_cannot_pass_valid_json(self):
        for fault in ("duplicate", "missing", "signed", "truncated", "chunked"):
            def answer(h, raw):
                size = f"Content-Length: {len(raw)}\r\n".encode()
                lines = {"duplicate": size*2, "missing": b"", "signed": size.replace(b": ", b": +"),
                         "truncated": f"Content-Length: {len(raw)+1}\r\n".encode(),
                         "chunked": b"Transfer-Encoding: chunked\r\n"}[fault]
                if fault == "chunked":
                    raw = f"{len(raw):x}\r\n".encode() + raw + b"\r\n0\r\n\r\n"
                h.wfile.write(b"HTTP/1.1 200 OK\r\nConnection: close\r\n" + lines + b"\r\n" + raw)

            with self.subTest(fault=fault), serve(answer) as port, ShortSession(port, "en") as client:
                with self.assertRaises(RecognitionError):
                    client.feed(b"\0\0", final=True)
                self.assertIsNone(client.model_id)

    @unittest.skipUnless(Path("/proc/self/fd").is_dir(), "Linux FD check")
    def test_held_errors_never_keep_a_detached_response_descriptor(self):
        done = threading.Event()

        def answer(h, raw):
            try:
                h.wfile.write(headers(1048578) + b"x"*1048578)
            finally:
                done.set()

        errors = []

        def check():
            with serve(answer) as port, ShortSession(port, "en") as client:
                for _ in range(4):
                    done.clear()
                    try:
                        client.feed(b"\0\0", final=True)
                    except RecognitionError as exc:
                        errors.append(exc)
                    self.assertTrue(done.wait(GUARD))
            gc.collect()
            return len(list(Path("/proc/self/fd").iterdir()))

        before = len(list(Path("/proc/self/fd").iterdir()))
        try:
            self.assertEqual(check(), before)
            self.assertEqual(len(errors), 4)
        finally:
            errors.clear()
            gc.collect()

    def test_new_feed_resets_budget_on_the_same_persistent_connection(self):
        clock, peers = [2.], []

        def answer(h, raw):
            peers.append(h.client_address)
            head = headers(len(raw))
            if len(peers) == 1:
                h.close_connection = False
                head = head.replace(b"close", b"keep-alive")
            h.wfile.write(head + raw)

        with serve(answer) as port, ShortSession(port, "en", timeout=5) as client, \
                patch("sdk.ascend.monotonic", lambda: clock[0]):
            first = client.feed(b"\0\0")
            clock[0] += 20
            final = client.feed(b"\1\0", final=True)
            self.assertEqual((first.samples, final.samples), (1, 2))
            self.assertEqual(peers, [peers[0], peers[0]])

    def test_intermittent_header_or_body_bytes_do_not_extend_transport_budget(self):
        # Advance the SDK clock after receiving the first fragment, leaving
        # both the socket inactivity timeout and the test clock unchanged.
        for split in ("header", "body", "complete"):
            clock = [100.]
            got_first = threading.Event()
            original = socket.socket.recv_into

            def answer(h, raw):
                full = headers(len(raw)) + raw
                first = {"header": 7, "body": len(full)-4, "complete": len(full)}[split]
                h.wfile.write(full[:first])
                if not got_first.wait(GUARD):
                    raise AssertionError("client did not start reading")
                h.wfile.write(full[first:])

            def receive(sock, *args, **kwargs):
                count = original(sock, *args, **kwargs)
                if count and not got_first.is_set() and sock.getpeername()[1] == port:
                    clock[0] += 35
                    got_first.set()
                return count

            with self.subTest(split=split), serve(answer) as port, ShortSession(port, "en") as client,\
                    patch("sdk.ascend.monotonic", lambda: clock[0], create=True),\
                    patch.object(socket.socket, "recv_into", receive):
                with self.assertRaises(TimeoutError):
                    client.feed(b"\0\0", final=True)
                self.assertTrue(got_first.is_set())
                self.assertIsNone(client.model_id)
                # A new feed receives its own budget after the first fails.
                self.assertTrue(client.feed(b"\0\0", final=True).final)



def stress(rounds):
    """Alternate a persistent preview, an invalid reply, a fresh final and an oversize reply."""
    if not 1 <= rounds <= 10000 or not __debug__:
        raise ValueError("use 1..10000 rounds with assertions enabled")

    def sample():
        gc.collect()
        if not Path("/proc/self/statm").exists():
            return None
        return dict(fds=len(os.listdir("/proc/self/fd")),
                    rss=int(Path("/proc/self/statm").read_text().split()[1])*os.sysconf("SC_PAGE_SIZE"))

    calls = good = failed = 0

    def answer(h, raw):
        nonlocal calls
        step = calls % 4
        calls += 1
        packet = headers(len(raw)) + raw
        if step == 0:
            assert h.headers["X-Interim"] == "1"
            h.close_connection = False
            packet = packet.replace(b"close", b"keep-alive", 1)
        elif step == 1:
            assert h.headers["X-Draft9"] == "12"
            packet = packet.replace(b"\r\n\r\n", f"\r\nContent-Length: {len(raw)}\r\n\r\n".encode(), 1)
        elif step == 2:
            assert "X-Draft9" not in h.headers and "X-Run-Id" not in h.headers
        else:
            packet = headers(1_048_577)
        h.wfile.write(packet)

    start, baseline, samples = time.monotonic(), sample(), []
    with serve(answer) as port, ShortSession(port, "en", timeout=5) as client:
        for i in range(rounds):
            for step in range(4):
                try:
                    item = client.feed(b"\0\0", final=step != 0)
                except RecognitionError:
                    assert step in (1, 3)
                    failed += 1
                else:
                    assert step in (0, 2) and item.samples == 1 and item.final == (step == 2)
                    good += 1
            assert client._reading is client._client.sock is None
            if (i+1) % 50 == 0:
                samples.append(sample())
    after = sample()
    assert (not baseline or baseline["fds"] == after["fds"]) and calls == rounds*4 and good == failed == rounds*2
    print(json.dumps(dict(calls=calls, verified=good, framing_rejected=failed, elapsed_s=time.monotonic()-start,
                          before=baseline, samples=samples, after=after)))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--stress":
        stress(int(sys.argv[2]))
    else:
        unittest.main()
