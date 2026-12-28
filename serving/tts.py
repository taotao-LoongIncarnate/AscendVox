"""Bounded HTTP/1.1 service for a caller-supplied PCM synthesis model."""
from base64 import b64encode
from collections import Counter, deque
from contextlib import closing, suppress
from hashlib import sha256
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import ip_address
import json
from pathlib import Path
from queue import Empty, Full, Queue
import select
import signal
import socket
import threading
from time import monotonic
from types import SimpleNamespace

from audio.opus import OpusEncoder, OpusUnavailable
from core.batching.streams import cancellation
from core.scheduler import take_ready
from models.cosyvoice2.requests import decode_request, parse_request, validate_preview
from serving import tts_form
from serving.admission import admit
from serving.tts_stream import PATH as STREAM_PATH, RequestError as _Error, Streams


_FORMATS = {"mulaw": "audio/basic", "alaw": "audio/pcma", "pcm_s16le": "audio/pcm", "opus": "audio/ogg"}


class Busy(Exception):
    """Backend has no capacity for this request."""


def _token(path):
    if path is None:
        return None
    try:
        with Path(path).open("rb") as f:
            raw = f.read(4097)
        value = raw.strip()
        if len(raw) <= 4096 and value and all(33 <= b <= 126 for b in value):
            return value
    except (OSError, ValueError):
        pass
    raise ValueError("invalid token file")


def _studio(*, uploads=False):
    """Load the single shipped page. Never map a request path into the filesystem."""
    from audio.preview import preview_tables
    page = (Path(__file__).resolve().parents[1] / "tools/cv2_studio.html").read_text("utf-8")
    page = page.replace("__PHONE_TABLES__", json.dumps(preview_tables(), separators=(",", ":")))
    page = page.replace("__DIRECT_UPLOAD__", "true" if uploads else "false")
    rules = ["default-src 'none'", "base-uri 'none'", "form-action 'none'", "frame-ancestors 'none'",
             "connect-src 'self'", "img-src data:", "media-src blob:"]
    for tag in ("style", "script"):
        _, start, tail = page.partition(f"<{tag}>")
        body, end, _ = tail.partition(f"</{tag}>")
        if not (start and end and body):
            raise ValueError("invalid bundled studio page")
        pin = b64encode(sha256(body.encode()).digest()).decode("ascii")
        rules.append(f"{tag}-src 'sha256-{pin}'")
    return page.encode(), "; ".join(rules)


class _Job:
    def __init__(self, args, queue_timeout):
        self.id, self.args = object(), args
        self.start = monotonic()
        self.deadline = self.start + queue_timeout
        self.cancel = threading.Event()
        self.output = Queue(maxsize=1)

    def put(self, item):
        while not self.cancel.is_set():
            left = self.deadline - monotonic()
            if left <= 0:
                return False
            try:
                self.output.put(item, timeout=min(.05, left))
                return True
            except Full:
                pass
        return False


class TTSHTTPServer(ThreadingHTTPServer):
    """Use as a context manager. Call shutdown() from outside the serving thread."""
    daemon_threads = False
    request_queue_size = 128

    def __init__(self, model, host="127.0.0.1", port=8000, *, token_file=None,
                 concurrency=1, queue_size=8, queue_timeout=30.0, timeout=300.0,
                 io_timeout=10.0, max_body=65536, max_chars=4096, studio=False, cosyvoice_api=False):
        addr = ip_address("127.0.0.1" if host == "localhost" else host)
        if addr.version == 6:
            self.address_family = socket.AF_INET6
        self.token = _token(token_file)
        if not addr.is_loopback and self.token is None:
            raise ValueError("non-loopback HTTP requires token_file")
        if (any(type(x) is not int or x < 1 for x in (concurrency, max_body, max_chars))
                or type(queue_size) is not int or queue_size < 0
                or any(type(x) not in (int, float) or not 0 < x <= threading.TIMEOUT_MAX
                       for x in (queue_timeout, timeout, io_timeout))):
            raise ValueError("invalid service limits")
        if model.sample_rate != 24000:
            raise ValueError("expected 24 kHz PCM")
        self.cosyvoice_api = cosyvoice_api
        self.studio = _studio(uploads=cosyvoice_api and self.token is not None) if studio else None
        self.model = model
        self.voices = sorted(model.list_available_spks())
        self.max_body, self.max_chars = max_body, max_chars
        self.queue_timeout, self.timeout_s, self.io_timeout = queue_timeout, timeout, io_timeout
        self.gate, self.stop = threading.Condition(), threading.Event()
        self.cfg = SimpleNamespace(queue_size=concurrency + queue_size)
        self.queue, self.active, self.stats = deque(), {}, Counter()
        self.streams = Streams(self, concurrency)
        self.status, self.draining = "ready", False
        self._connections, self._reading, self._workers = {}, {}, []
        self._exit = False
        super().__init__((str(addr), port), _Handler)
        try:
            for _ in range(concurrency):
                worker = threading.Thread(target=self._work, daemon=False)
                worker.start()
                self._workers.append(worker)
        except BaseException:
            self.server_close()
            raise

    def process_request(self, request, client_address):
        request.settimeout(self.io_timeout)
        with self.gate:
            # Each live GET needs a separate connection for the next fragment.
            limit = self.cfg.queue_size + 8 + self.streams.control_slots()
            if len(self._connections) < limit:
                # ThreadingMixIn registers a thread before start() succeeds. A rejected
                # start would otherwise make server_close() join an unstarted thread.
                thread = threading.Thread(target=self.process_request_thread,
                                          args=(request, client_address), daemon=False)
                try:
                    thread.start()
                except (OSError, RuntimeError):
                    pass
                else:
                    self._connections[request] = thread
                    self._reading[request] = monotonic() + self.io_timeout
                    return
        with suppress(OSError):
            request.setblocking(False)
            request.sendall(b"HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\n"
                            b"Content-Length: 0\r\n\r\n")
        self.shutdown_request(request)

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self.gate:
                self._reading.pop(request, None)
                self._connections.pop(request)

    def handle_error(self, request, client_address):
        # Never send exception strings or request lines to stderr.
        pass

    def service_actions(self):
        # Bound the entire header + body read even if a peer trickles bytes.
        with self.gate:
            self.streams.sweep()
            for sock, deadline in list(self._reading.items()):
                if monotonic() >= deadline:
                    with suppress(OSError):
                        sock.shutdown(socket.SHUT_RD)
                    del self._reading[sock]
        if self._exit:
            raise KeyboardInterrupt

    def submit(self, args):
        with self.gate:
            if not self.draining and len(self.active) >= self.cfg.queue_size:
                self.stats["queue_full"] += 1
                raise _Error(429, "queue_full")
            job = _Job(args, self.queue_timeout)
            admit(self, job, _Error)
            return job

    def cancel(self, job):
        with self.gate:
            job.cancel.set()
            self.streams.release(job)
            if job in self.queue:
                self.queue.remove(job)
                self.active.pop(job.id)
                self.gate.notify_all()

    def _run(self, job):
        emitted = False
        try:
            if job.cancel.is_set() or monotonic() >= job.deadline:
                return _Error(504, "deadline_exceeded")
            with cancellation(job.cancel, job.deadline), closing(self.model.synthesize(**job.args)) as chunks:
                while not job.cancel.is_set() and monotonic() < job.deadline:
                    try:
                        data = next(chunks)
                    except StopIteration:
                        break
                    if not isinstance(data, bytes) or not data or len(data) % 2:
                        return _Error(502, "invalid_pcm")
                    if not job.put(data):
                        return _Error(504, "deadline_exceeded")
                    emitted = True
            if self.streams.incomplete(job):
                return _Error(502, "incomplete_input")
            return None if emitted else _Error(502, "empty_pcm")
        except ValueError:
            return _Error(400, "invalid_input")
        except (Busy, Full):
            return _Error(429, "busy")
        except TimeoutError:
            return _Error(504, "deadline_exceeded")
        except BaseException:
            # A backend SystemExit must not permanently retire a synthesis worker.
            # Process shutdown signals are handled by serve() on the main thread.
            return _Error(500, "synthesis_failed")

    def _work(self):
        while not self.stop.is_set():
            with self.gate:
                ready = take_ready(self.queue, self.gate, self.stop, 1, 0, monotonic,
                                   lambda job: self.active.pop(job.id))
                if not ready:
                    continue
                job = ready.pop()
                job.deadline = monotonic() + self.timeout_s
            # Only the worker that advances the generator may close it.
            try:
                job.put(self._run(job))
            finally:
                with self.gate:
                    self.active.pop(job.id)
                    if not self.active:
                        self.gate.notify_all()
            del job

    def drain(self):
        with self.gate:
            self.draining = True
            self.stop.set()
            self.streams.drain()
            for sock in self._reading:
                with suppress(OSError):
                    sock.shutdown(socket.SHUT_RD)
            while self.queue:
                job = self.queue.popleft()
                self.active.pop(job.id)
                job.output.put_nowait(_Error(503, "not_ready"))
            self.gate.notify_all()

    def shutdown(self):
        self.drain()
        super().shutdown()

    def server_close(self):
        self.drain()
        super().server_close()
        with self.gate:
            handlers = tuple(self._connections.values())
        for worker in (*handlers, *self._workers):
            worker.join()


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    started = False

    def log_message(self, *args):
        pass

    def _headers(self, status, mime, length=None, *, policy=None, codec=None):
        self.close_connection = self.started = True
        self.send_response_only(status)
        self.send_header("Connection", "close")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Type", mime)
        if policy:
            self.send_header("Content-Security-Policy", policy)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
        if mime == "audio/raw":
            self.send_header("X-Format", "pcm-int16")
        if length is None:
            self.send_header("X-Sample-Rate", "24000" if codec in (None, "opus") else "8000")
            if codec:
                self.send_header("X-Audio-Format", codec)
            self.send_header("Transfer-Encoding", "chunked")
        else:
            self.send_header("Content-Length", str(length))
        if status == 401:
            self.send_header("WWW-Authenticate", "Bearer")
        if status in (429, 503):
            self.send_header("Retry-After", "1")
        self.end_headers()

    def _json(self, status, value):
        body = json.dumps(value).encode()
        self._headers(status, "application/json", len(body))
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_error(self, code, message=None, explain=None):
        self._json(code, {"error": "invalid_request"})

    def handle_expect_100(self):
        self.send_error(417)
        return False

    def _read_done(self):
        with self.server.gate:
            if monotonic() >= self.server._reading.pop(self.connection, 0):
                raise _Error(408, "read_timeout")

    def _empty_body(self):
        if self.request_version != "HTTP/1.1":
            raise _Error(505, "http_1_1_required")
        if (self.headers.get_all("Transfer-Encoding") or self.headers.get_all("Content-Encoding")
                or self.headers.get_all("Content-Length", []) not in ([], ["0"])):
            raise _Error(400, "unexpected_body")
        self._read_done()

    def _body(self, *, form=None):
        if self.request_version != "HTTP/1.1":
            raise _Error(505, "http_1_1_required")
        if (self.headers.get_all("Transfer-Encoding") or self.headers.get_all("Content-Encoding")
                or len(self.headers.get_all("Content-Type", [])) != 1
                or self.headers.get_content_type() not in (tts_form.TYPES if form else ("application/json",))
                or self.headers.get_content_charset("utf-8") != "utf-8"):
            raise _Error(415, "unsupported_encoding")
        lengths = self.headers.get_all("Content-Length", [])
        if not lengths:
            raise _Error(411, "length_required")
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit():
            raise _Error(400, "invalid_length")
        limit = tts_form.MAX_BODY if form else self.server.max_body
        if form == "vc":
            limit = tts_form.MAX_CONVERSION
        if len(lengths[0]) > 16 or int(lengths[0]) > limit:
            raise _Error(413, "body_too_large")
        size = int(lengths[0])
        try:
            data = self.rfile.read(size)
        except TimeoutError:
            raise _Error(408, "read_timeout") from None
        self._read_done()
        if len(data) != size:
            raise _Error(400, "incomplete_body")
        return data

    def _read(self, mode=None):
        data = self._body(form=mode)
        try:
            if mode is not None:
                return tts_form.decode_form(mode, self.headers, data, self.server.voices,
                                            max_chars=self.server.max_chars)
            return parse_request(data, self.server.voices, max_chars=self.server.max_chars)
        except ValueError as exc:
            if str(exc) in ("text_too_long", "instruct_too_long"):
                raise _Error(413, "text_too_long") from None
            raise _Error(400, "invalid_request") from None

    def _preview(self):
        preview = getattr(self.server.model, "preview_text", None)
        if preview is None:
            raise _Error(404, "not_found")
        try:
            args = validate_preview(decode_request(self._body()), max_chars=self.server.max_chars)
            result = preview(**args)
        except ValueError as exc:
            if str(exc) == "text_too_long":
                raise _Error(413, "text_too_long") from None
            raise _Error(400, "invalid_request") from None
        except RuntimeError:
            raise _Error(503, "not_ready") from None
        self._json(200, result)

    @staticmethod
    def _encode(packet, encoder):
        try:
            if encoder is None:
                yield packet
            elif packet is None:
                yield encoder.finish()
            elif encoder.codec == "opus":
                yield from encoder.blocks(packet)
            else:
                yield encoder.feed(packet)
        except (ValueError, RuntimeError):
            raise _Error(500, "audio_encoding_failed") from None

    def _audio(self, job, encoder=None, *, mime="audio/pcm"):
        try:
            peer = select.poll()
            peer.register(self.connection, select.POLLIN)
            while True:
                with self.server.gate:
                    left = job.deadline - monotonic()
                    if job.cancel.is_set():
                        if self.server.draining:
                            raise _Error(503, "not_ready")
                        raise _Error(410, "cancelled")
                if left <= 0:
                    raise _Error(504, "deadline_exceeded")
                if peer.poll(0):
                    raise ConnectionAbortedError
                try:
                    packet = job.output.get(timeout=min(.05, left))
                except Empty:
                    continue
                if isinstance(packet, _Error):
                    raise packet
                if job.cancel.is_set():
                    continue
                final = packet is None
                for block in self._encode(packet, encoder):
                    left = job.deadline - monotonic()
                    if left <= 0:
                        raise _Error(504, "deadline_exceeded")
                    if job.cancel.is_set():
                        return
                    self.connection.settimeout(min(left, self.server.io_timeout))
                    if block:
                        if not self.started:
                            codec = encoder.codec if encoder else None
                            self._headers(200, _FORMATS.get(codec, mime), codec=codec)
                        self.wfile.write(f"{len(block):x}\r\n".encode() + block + b"\r\n")
                if final:
                    self.wfile.write(b"0\r\n\r\n")
                    return
        finally:
            self.server.cancel(job)

    def _handle(self):
        encoder = None
        try:
            srv = self.server
            if srv.studio and self.command == "GET" and self.path in ("/studio", "/studio/"):
                # Only this static document is public. Every API call still authenticates.
                self._empty_body()
                page, policy = srv.studio
                self._headers(200, "text/html; charset=utf-8", len(page), policy=policy)
                self.wfile.write(page)
                return
            if srv.token is not None:
                auth = self.headers.get_all("Authorization", [])
                if (len(auth) != 1 or not auth[0].isascii()
                        or auth[0][:7].lower() != "bearer "
                        or not compare_digest(auth[0][7:].encode(), srv.token)):
                    raise _Error(401, "unauthorized")
            if srv.draining:
                raise _Error(503, "not_ready")
            form = (srv.cosyvoice_api and self.command in ("POST", "GET") and self.path in tts_form.ROUTES)
            formats = self.headers.get_all("X-Audio-Format", [])
            if formats:
                audio = form or (self.command, self.path) in (("POST", "/v1/tts"), ("GET", STREAM_PATH))
                if not audio or len(formats) != 1 or formats[0] not in _FORMATS:
                    raise _Error(400, "invalid_audio_format")
                if formats[0] == "opus":
                    try:
                        encoder = OpusEncoder()
                    except OpusUnavailable:
                        raise _Error(501, "opus_unavailable") from None
                else:
                    from audio.telephony import TelephonyEncoder
                    encoder = TelephonyEncoder(formats[0])
            if self.command == "GET" and self.path == "/health":
                self._json(200, {"status": "ready", "sample_rate": 24000})
            elif self.command == "GET" and self.path == "/v1/voices":
                self._json(200, {"voices": srv.voices})
            elif self.command == "POST" and self.path == "/v1/tts/preview":
                self._preview()
            elif self.command == "POST" and self.path == "/v1/tts":
                self._audio(srv.submit(self._read()), encoder)
            elif form:
                if not srv.token and "Origin" in self.headers:
                    raise _Error(403, "authentication_required")
                self._audio(srv.submit(self._read(tts_form.ROUTES[self.path])), encoder, mime="audio/raw")
            elif self.command == "POST" and self.path == STREAM_PATH:
                key = srv.streams.create(self.headers, self._body())
                self._json(201, {"stream_id": key})
            elif self.command == "POST" and self.path == STREAM_PATH + "/text":
                srv.streams.append(self.headers, self._body())
                self._json(200, {"accepted": True})
            elif self.command == "GET" and self.path == STREAM_PATH:
                self._empty_body()
                self._audio(srv.streams.claim(self.headers), encoder)
            elif self.command == "DELETE" and self.path == STREAM_PATH:
                self._empty_body()
                srv.streams.delete(self.headers)
                self._json(200, {"cancelled": True})
            else:
                raise _Error(404, "not_found")
        except _Error as exc:
            if not self.started:
                self._json(exc.status, {"error": exc.code})
        except OSError:
            self.close_connection = True
        finally:
            if isinstance(encoder, OpusEncoder):
                # On cancellation discard the tail, including the Ogg end marker.
                encoder.close()

    do_POST = do_GET = do_DELETE = _handle


def serve(model, host="127.0.0.1", port=8000, *, token_file=None, **limits):
    """Run until SIGINT/SIGTERM. Ownership of the loaded model remains with the caller."""
    previous = {}
    try:
        with TTSHTTPServer(model, host, port, token_file=token_file, **limits) as srv:
            def stop(*_):
                srv._exit = True

            if threading.current_thread() is threading.main_thread():
                for sig in (signal.SIGINT, signal.SIGTERM):
                    previous[sig] = signal.signal(sig, stop)
            try:
                srv.serve_forever(poll_interval=.1)
            except KeyboardInterrupt:
                pass
    finally:
        # Keep repeated stop signals idempotent while server_close drains and joins.
        for sig, handler in previous.items():
            signal.signal(sig, handler)
