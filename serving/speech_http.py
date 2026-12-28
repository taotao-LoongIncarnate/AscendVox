"""Loopback HTTP transport for a single, already-loaded speech model.

Callers supply audio, never a local path, a model location or a download URL.
Session identifiers are opaque and are deliberately absent from logs and health.
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import re
import struct
from threading import BoundedSemaphore
from time import monotonic
import wave

from serving.multipart import parts
from serving.speech_queue import Batcher, Limits, RequestError

RECORDINGS = "/v1/audio/transcriptions"
STREAMS = "/v1/audio/streams"
SESSION = re.compile(STREAMS + r"/([a-zA-Z0-9_-]{32})")


def decode_recording(headers, body, model, limits):
    """Validate the complete request before admitting any of its fields."""
    kind = headers.get_content_type()
    fields = {}
    if kind == "multipart/form-data":
        for key, value in parts(headers, body, ("file",)):
            if not isinstance(key, str) or key in fields:
                raise RequestError(400, "invalid_form")
            fields[key] = value
        body = fields.pop("file", None)
    elif kind not in ("audio/wav", "audio/x-wav"):
        raise RequestError(415, "expected_wav_or_multipart")
    if fields.pop("model", model.model_id) not in (model.model_id, model.ref.family):
        raise RequestError(400, "unknown_model")
    if float(fields.pop("temperature", "0")) != 0:
        raise RequestError(400, "only_greedy_decoding_supported")
    fmt = fields.pop("response_format", "json")
    if fmt not in ("text", "json", "verbose_json"):
        raise RequestError(400, "invalid_response_format")
    if not isinstance(body, bytes) or not body:
        raise RequestError(400, "missing_file")
    if model.ref.family == "canary":
        if "language" in fields:
            if "source_lang" in fields:
                raise RequestError(400, "duplicate_source_language")
            fields["source_lang"] = fields.pop("language")
        if "pnc" in fields:
            if fields["pnc"] not in ("true", "false"):
                raise RequestError(400, "invalid_pnc")
            fields["pnc"] = fields["pnc"] == "true"
        accepted = {"source_lang", "target_lang", "pnc"}
    else:
        accepted = {"language"}
    if fields.keys() - accepted:
        raise RequestError(400, "unsupported_fields")
    # Strict WAV reader only. No fallback to FFmpeg, playlists or filesystem.
    from audio.decode import _wave
    try:
        samples = _wave(BytesIO(body), model.sample_rate, False)
    except (wave.Error, EOFError, ValueError, struct.error, OverflowError, RuntimeError) as exc:
        raise RequestError(400, "expected_mono_pcm16_wav_at_model_rate") from exc
    if len(samples) < model.minimum_samples:
        raise RequestError(400, "audio_too_short")
    if len(samples) > limits.recording_seconds * model.sample_rate:
        raise RequestError(413, "recording_too_long")
    return samples, fmt, fields


class Handler(BaseHTTPRequestHandler):
    server_version = "AscendVox"
    sys_version = ""
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def log_message(self, *args):
        pass

    def send_error(self, code, *args, **kwargs):
        self._send(code, {"error": "invalid_http_request"})

    def handle_expect_100(self):
        # The transport accepts complete, bounded requests only.
        self._send(417, {"error": "unsupported_expectation"})
        return False

    def _send(self, code, result, *, keep=False):
        plain = isinstance(result, str)
        data = (result if plain else json.dumps(result, ensure_ascii=False, allow_nan=False)).encode()
        self.close_connection = not keep
        self.send_response(code)
        self.send_header("Content-Type", ("text/plain" if plain else "application/json") + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "keep-alive" if keep else "close")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _header(self, key, default=None):
        values = self.headers.get_all(key, [])
        if len(values) > 1:
            raise RequestError(400, "duplicate_header")
        return values[0] if values else default

    def _body(self, limit, *, optional=False):
        size = self._header("Content-Length", "0" if optional else None)
        if size is None:
            raise RequestError(411, "content_length_required")
        if not re.fullmatch("[0-9]{1,10}", size):
            raise RequestError(400, "invalid_length")
        remaining = int(size)
        if remaining > limit:
            raise RequestError(413, "body_too_large")
        data = bytearray()
        until = monotonic() + self.server.io_timeout
        while remaining:
            self.connection.settimeout(max(.001, until - monotonic()))
            chunk = self.rfile.read1(min(remaining, 65536))
            if monotonic() >= until:
                raise RequestError(408, "upload_timeout")
            if not chunk:
                raise RequestError(400, "short_upload")
            remaining -= len(chunk)
            data.extend(chunk)
        self.connection.settimeout(self.server.io_timeout)
        return bytes(data)

    def _request(self):
        if "Transfer-Encoding" in self.headers or "Content-Encoding" in self.headers:
            raise RequestError(400, "unsupported_encoding")
        if ("Origin" in self.headers or not re.fullmatch(
                r"(?:localhost|127\.0\.0\.1)(?::[0-9]{1,5})?", self._header("Host", "").lower())):
            raise RequestError(403, "local_clients_only")
        if "Expect" in self.headers:
            raise RequestError(417, "unsupported_expectation")
        self._header("Content-Type")
        owner = self.server.owner
        model = owner.model
        if self._header("X-Model-ID", model.model_id) != model.model_id:
            raise RequestError(409, "model_changed")
        match = SESSION.fullmatch(self.path)
        if self.command in ("GET", "DELETE"):
            self._body(0, optional=True)
        if self.command == "GET" and self.path == "/health":
            state = owner.metrics()
            return (200 if state["ready"] else 503), state
        if self.command == "GET" and self.path == "/v1/models":
            return 200, dict(object="list", data=[dict(object="model", id=model.model_id,
                                    family=model.ref.family, sample_rate=model.sample_rate,
                                    frame_seconds=model.frame_seconds)])
        if self.command == "DELETE" and match:
            owner.cancel(match[1])
            return 200, dict(cancelled=True)
        if self.command != "POST":
            raise RequestError(404, "unknown_route")
        if self.path == RECORDINGS:
            data = self._body(owner.cfg.recording_seconds * model.sample_rate * 2 + 65536)
            samples, fmt, fields = decode_recording(self.headers, data, model, owner.cfg)
            row = owner.transcribe(samples, **fields)
            if fmt == "text":
                return 200, row.text
            response = dict(text=row.text)
            if fmt == "verbose_json":
                response.update(duration=len(samples) / model.sample_rate, model=model.model_id,
                                ids=row.y_sequence, frames=row.timestamp, frame_seconds=model.frame_seconds,
                                stop=row.stop, profile=row.execution.profile)
            return 200, response
        if self.path == STREAMS:
            self._body(0, optional=True)
            language = self._header("X-Language")
            if language is not None and not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", language):
                raise RequestError(400, "invalid_language")
            sizes = getattr(model, "stream_packet_sizes", None)
            hint = sizes() if sizes and model.ref.family == "nemotron" else None
            result = dict(id=owner.open_stream(language), model=model.model_id,
                          sample_rate=model.sample_rate, offset=0)
            if hint is not None:
                result["packet_sizes"] = hint
            return 201, result
        if match:
            if self.headers.get_content_type() != "application/octet-stream":
                raise RequestError(415, "expected_pcm16le")
            offset = self._header("X-Sample-Offset", "")
            final = self._header("X-Final", "0")
            if not re.fullmatch("[0-9]{1,12}", offset) or final not in ("0", "1"):
                raise RequestError(400, "invalid_stream_headers")
            data = self._body(4 * model.sample_rate)
            update = owner.push(match[1], int(offset), data, final=final == "1")
            return 200, dict(text=update.text, model=model.model_id, offset=update.samples, final=update.final,
                             new_ids=update.new_ids, new_frames=update.new_frames,
                             encoded_frames=update.encoded_frames)
        raise RequestError(404, "unknown_route")

    def _handle(self):
        keep = False
        try:
            requested = (self.request_version == "HTTP/1.1"
                         and self._header("Connection", "").strip().lower() == "keep-alive")
            code, result = self._request()
            # Reuse only after a successfully consumed stream request.
            # Close on final, cancellation, malformed framing or any error.
            keep = bool(requested and self.command == "POST" and
                        (self.path == STREAMS or SESSION.fullmatch(self.path) and not result["final"]))
        except RequestError as exc:
            code, result = exc.status, {"error": exc.reason}
        except TimeoutError:
            code, result = 408, {"error": "request_timeout"}
        except (ValueError, TypeError):
            code, result = 400, {"error": "invalid_request"}
        except Exception:
            code, result = 500, {"error": "service_error"}
        try:
            self._send(code, result, keep=keep)
        except OSError:
            self.close_connection = True

    do_GET = do_POST = do_DELETE = _handle


class Server(ThreadingHTTPServer):
    """Bound both pending model work and the threads reading request bodies."""
    daemon_threads = False
    request_queue_size = 128

    def __init__(self, model, *, port=8000, limits=Limits(), connections=96, io_timeout=10):
        if (type(port) is not int or not 0 <= port <= 65535 or type(connections) is not int
                or not 1 <= connections <= 2048 or type(io_timeout) not in (int, float)
                or not .01 <= io_timeout <= 300):
            raise ValueError("invalid service transport limits")
        self.slots = BoundedSemaphore(connections)
        self.io_timeout = io_timeout
        self.owner = Batcher(model, limits)
        try:
            super().__init__(("127.0.0.1", port), Handler)
        except BaseException:
            self.owner.close()
            raise

    def process_request(self, request, client_address):
        request.settimeout(self.io_timeout)
        if self.slots.acquire(blocking=False):
            try:
                return super().process_request(request, client_address)
            except BaseException:
                self.slots.release()
                raise
        try:
            request.sendall(b"HTTP/1.0 429 Too Many Requests\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        except OSError:
            pass
        finally:
            self.shutdown_request(request)

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()

    def handle_error(self, request, client_address):
        # Never log request lines, headers, audio, client addresses or stream IDs.
        with self.owner.gate:
            self.owner.stats["transport_errors"] += 1

    def server_close(self):
        self.owner.close()
        super().server_close()


def serve(model, *, port=8000, connections=96, **options):
    with Server(model, port=port, connections=connections, limits=Limits(**options)) as server:
        print(json.dumps(dict(model=model.model_id, url="http://127.0.0.1:%d" % server.server_port,
                              sample_rate=model.sample_rate)), flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
