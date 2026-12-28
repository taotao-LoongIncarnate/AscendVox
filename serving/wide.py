"""One asyncio loop per owner, with two independent ports and the ordinary HTTP handler."""
from __future__ import annotations

import asyncio
from contextlib import suppress
import io
import os
import re
import time


class _Fields(dict):
    """Only for the single-valued, exact ASCII grammar below."""
    def get_all(self, name, default=None):
        return [self[name]] if name in self else default


_POST = re.compile(
    rb"POST /v1/transcribe HTTP/1.1\r\nHost: 127\.0\.0\.1:([0-9]{1,5})\r\n"
    rb"Accept-Encoding: identity\r\nContent-Length: ([0-9]{1,9})\r\n"
    rb"Content-Type: application/octet-stream\r\nX-Request-Id: ([A-Za-z0-9._-]{1,96})\r\n"
    rb"X-Language: ([a-z]{2,3})\r\n(X-First-Preview: 1\r\n)?\r\n")


def descriptors(cap):
    """Raise only this dedicated process's soft limit if both listeners need it."""
    import resource
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    need = len(os.listdir("/proc/self/fd")) - 1 + 2*(cap + 4) + 32
    if soft != resource.RLIM_INFINITY and soft < need:
        if hard != resource.RLIM_INFINITY and hard < need:
            raise ValueError(f"need {need} descriptors in this dedicated service")
        resource.setrlimit(resource.RLIMIT_NOFILE, (need, hard))


def session_type(web):
    class Session(web.Handler):
        """Use the same request parser, admission, PCM digest and response checks."""

        def __init__(self, http, head):
            self.server = http
            self.wfile = io.BytesIO()
            self.close_connection = True
            self.body = self.pending = None
            self.discard = 0
            # Avoid the MIME parser only for the fixed, unambiguous HTTP/1.1 form.
            # All field checks, body limits, owner selection and timing use do_POST.
            parsed = _POST.fullmatch(head)
            if not parsed or int(parsed[1]) != http.server_port:
                self.rfile = io.BytesIO(head)
                self.handle_one_request()
                return
            self.command, self.path, self.request_version = "POST", "/v1/transcribe", "HTTP/1.1"
            self.requestline = "POST /v1/transcribe HTTP/1.1"
            self.close_connection = False
            self.headers = _Fields({"Host": "127.0.0.1:" + parsed[1].decode(), "Accept-Encoding": "identity",
                                    "Content-Length": parsed[2].decode(), "Content-Type": "application/octet-stream",
                                    "X-Request-Id": parsed[3].decode(), "X-Language": parsed[4].decode()})
            if parsed[5]:
                self.headers["X-First-Preview"] = "1"
            self.do_POST()

        def discard_body(self, left):
            self.discard = left

        def post_body(self, size, *args):
            self.body = (size, args)

        def post_result(self, result, out, entered):
            self.pending = (result, out, entered)

        def submit(self, pcm):
            (size, args), self.body = self.body, None
            self.rfile = io.BytesIO(pcm)
            super().post_body(size, *args)
            self.rfile.close()

        def finish_reply(self):
            pending, self.pending = self.pending, None
            super().post_result(*pending)

    return Session


class Channel(asyncio.Protocol):
    """Exactly one active request per connection. A user's PCM never enters another channel."""

    def __init__(self, listener):
        self.listener = listener
        self.http = listener.http
        self.owner = self.http.owner
        self.loop = listener.loop
        self.request = self.expiry = self.idle = None
        self.buffer = b""
        self.discard = 0
        self.waiting = self.paused = False

    def connection_made(self, transport):
        self.transport = transport
        if self.http.closing:
            transport.close()
            return
        if len(self.listener.clients) >= self.owner.cfg["max_connections"]:
            with self.owner.lock:
                self.owner.events["connection_limit"] += 1
            transport.write(b"HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\nContent-Length: 0\r\n\r\n")
            transport.close()
            return
        self.listener.clients.add(self)
        self.listener.peak_connections = max(self.listener.peak_connections, len(self.listener.clients))
        self.timeout = self.owner.cfg["idle_timeout_s"]
        self.activity = time.monotonic()
        self.idle = self.loop.call_later(self.timeout, self._check_idle)

    def connection_lost(self, exc):
        if self.idle:
            self.idle.cancel()
        self.listener.clients.discard(self)
        if not self.listener.clients and self.http.closing:
            self.listener.empty.set()

    def eof_received(self):
        if self.waiting:
            self.request.close_connection = True
            return True
        if self.request is not None and self.request.body:
            self.request.submit(self.buffer)
            self._send()
        return False

    def _check_idle(self):
        left = self.timeout if self.waiting else self.timeout + self.activity - time.monotonic()
        if left <= 0:
            self.transport.close()
        else:
            self.idle = self.loop.call_later(left, self._check_idle)

    def data_received(self, data):
        self.activity = time.monotonic()
        if self.discard:
            self.discard -= len(data)
            if self.discard <= 0:
                self.transport.close()
            return
        # Keep at most one buffered request behind a pipelined one. Benchmark
        # clients have one outstanding request and never take this branch.
        self.buffer += data
        if self.waiting:
            if len(self.buffer) > 65536 + 2*self.owner.cfg["max_samples"]:
                self.transport.close()
            else:
                self.transport.pause_reading()
                self.paused = True
            return
        self._accept()

    def _accept(self):
        try:
            while self.buffer and not self.waiting and not self.transport.is_closing():
                if self.request is None:
                    end = self.buffer.find(b"\r\n\r\n")
                    if end > 65532 or end < 0 and len(self.buffer) > 65536:
                        self.transport.close()
                        return
                    if end < 0:
                        return
                    head, self.buffer = self.buffer[:end+4], self.buffer[end+4:]
                    self.request = self.listener.session(self.http, head)
                request = self.request
                if request.body:
                    size = request.body[0]
                    if len(self.buffer) < size:
                        return
                    pcm, self.buffer = self.buffer[:size], self.buffer[size:]
                    request.submit(pcm)
                if request.pending:
                    reply = request.pending[0]
                    if not reply.done():
                        self.waiting = True
                        self.expiry = self.loop.call_at(reply.deadline/1e9, self._expire)
                        reply.add_done_callback(self._completed)
                        return
                    request.finish_reply()
                self._send()
        except Exception as exc:
            self.listener._fail(exc)
            self.transport.close()

    def _expire(self):
        # As with _Reply.result(), only queued jobs can expire. The backend
        # still owns any row it has assigned, even if the client disconnected.
        with self.owner.gate:
            now = self.owner.web.now()
            left = self.request.pending[0].deadline - now
            if left > 0:  # asyncio timers may wake one clock tick early.
                self.expiry = self.loop.call_later(left / 1e9, self._expire)
            else:
                self.owner._expire(now)

    def _completed(self, _):
        self.loop.call_soon_threadsafe(self._finish)

    def _finish(self):
        self.expiry.cancel()
        self.waiting = False
        try:
            self.request.finish_reply()
            self._send()
            if self.buffer and not self.transport.is_closing():
                if self.paused:
                    self.paused = False
                    self.transport.resume_reading()
                self._accept()
        except Exception as exc:
            self.listener._fail(exc)
            self.transport.close()

    def _send(self):
        request, self.request = self.request, None
        self.activity = time.monotonic()
        if self.transport.is_closing():
            with self.owner.lock:
                self.owner.events["write_failed"] += 1
            return
        self.transport.write(request.wfile.getvalue())
        if request.close_connection or self.http.closing:
            if request.discard > len(self.buffer) and not self.http.closing:
                self.discard = request.discard - len(self.buffer)
                self.buffer = b""
                self.loop.call_later(.5, self.transport.close)
            else:
                self.transport.close()


class Port:
    """One logical listener with independent connection accounting and reply clocks."""

    def __init__(self, web, owner, port):
        self.http = web.HTTP(owner, port)
        self.server_port = self.http.server_port
        self.session = session_type(web)
        self.clients = set()
        self.loop = None
        self.peak_connections = 0

    def drain(self):
        self.http.closing = True
        if self.loop is not None:
            with suppress(RuntimeError):
                self.loop.call_soon_threadsafe(self.stop.set)

    def server_close(self):
        self.http.server_close()

    def _fail(self, exc):
        self.http.owner.failed = type(exc).__name__
        self.http.owner.request_stop()

    async def _serve(self):
        self.stop, self.empty = asyncio.Event(), asyncio.Event()
        self.loop = asyncio.get_running_loop()
        server = await self.loop.create_server(lambda: Channel(self), sock=self.http.socket, backlog=128)
        try:
            if not self.http.closing:
                await self.stop.wait()
        finally:
            self.http.closing = True
            server.close()
            for client in self.clients:
                if not client.waiting:
                    client.transport.close()
            if self.clients:
                await self.empty.wait()
            await server.wait_closed()


class Listeners:
    """Give both sockets one I/O thread, independent of the model's single device thread."""

    def __init__(self, web, owner, ports):
        self.items = []
        try:
            for port in ports:
                self.items.append(Port(web, owner, port))
        except BaseException:
            self.server_close()
            raise

    def server_close(self):
        for item in self.items:
            item.server_close()

    def drain(self):
        for item in self.items:
            item.drain()

    def serve_forever(self, poll_interval=.05):
        async def run():
            await asyncio.gather(*(p._serve() for p in self.items))
        try:
            asyncio.run(run())
        except BaseException as exc:
            self.items[0]._fail(exc)
            raise
        finally:
            self.server_close()
