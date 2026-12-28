"""Standard-library client for incremental CosyVoice 2 over HTTP/1.1.

CLI: one UTF-8 text fragment per input line. Mono audio on stdout, default 24 kHz PCM16LE.
"""
import argparse
from contextlib import closing, contextmanager, suppress
import http.client as http
from ipaddress import ip_address
import json
import os
from pathlib import Path
import re
import select
import socket
import sys
from threading import Event, Lock, Thread, Timer
from time import monotonic
from urllib.parse import urlsplit

PATH = "/v1/tts/stream"
# Shared with the ordinary HTTP client. The standalone script needs no encoder.
_TELEPHONY = {"mulaw": "audio/basic", "alaw": "audio/pcma", "pcm_s16le": "audio/pcm"}
_FORMATS = {**_TELEPHONY, "opus": "audio/ogg"}


class DuplexError(Exception):
    """Expose fixed error codes only. Do not expose request or response bodies."""


def _audio_limit(native_bytes, codec):
    # The encoder maps each three PCM frames, including a final partial group,
    # to one 8 kHz frame. Bound both POST and GET at the same source duration.
    if codec is None:
        return native_bytes
    if codec == "opus":
        # Separate wire cap for compressed pages, including very short clips.
        # _opus_pages enforces the exact duration independently.
        return native_bytes + 4096
    return ((native_bytes // 2 + 2) // 3) * (2 if codec == "pcm_s16le" else 1)


def _opus_pages(chunks, native_limit):
    """Count source frames using the 48 kHz Ogg Opus clock (RFC 7845 §4).

    The server emits a single mono logical stream without continued packets.
    A short recording can have just one audio page, with both trims applied.
    """
    pending = bytearray()
    sequence = frames = 0
    serial = skip = None
    ended = False
    for chunk in chunks:
        pending.extend(chunk)
        while len(pending) >= 27:
            if ended or pending[:5] != b"OggS\0":
                raise DuplexError("invalid_ogg_page")
            start = 27 + pending[26]
            if len(pending) < start:
                break
            end = start + sum(pending[27:start])
            if len(pending) < end:
                break
            page = bytes(pending[:end])
            del pending[:end]
            if sequence == 0:
                serial = page[14:18]
            if (page[14:18] != serial or int.from_bytes(page[18:22], "little") != sequence
                    or start == 27 or page[start - 1] == 255 or page[5] not in ((2,) if not sequence else (0, 4))):
                raise DuplexError("invalid_ogg_page")
            if sequence == 0:
                head = page[start:]
                if (len(head) != 19 or head[:10] != b"OpusHead\x01\x01"
                        or int.from_bytes(head[12:16], "little") != 24000):
                    raise DuplexError("invalid_opus_header")
                skip = int.from_bytes(head[10:12], "little")
            elif sequence == 1:
                if not page.startswith(b"OpusTags", start) or page[5]:
                    raise DuplexError("invalid_opus_header")
            else:
                ticks = int.from_bytes(page[6:14], "little") - skip
                if ticks < frames * 2 or ticks % 2:
                    raise DuplexError("invalid_opus_duration")
                if ticks > native_limit:
                    raise DuplexError("audio_too_long")
                frames = ticks // 2
                ended = page[5] == 4
            sequence += 1
            yield page, frames
    if pending or not ended or not frames:
        raise DuplexError("incomplete_audio")


def _check_audio_headers(response, codec, *, form=False):
    if response.status != 200:
        raise DuplexError(f"http_{response.status}")
    if (response.version != 11 or response.headers.defects or not response.chunked
            or response.getheader("Content-Type") != ("audio/raw" if form else _FORMATS.get(codec, "audio/pcm"))
            or (form and response.getheader("X-Format") != "pcm-int16")
            or response.getheader("X-Audio-Format") != codec
            or response.getheader("X-Sample-Rate") != ("8000" if codec in _TELEPHONY else "24000")
            or response.getheader("Content-Encoding", "identity") != "identity"
            or response.getheader("Transfer-Encoding", "").lower() != "chunked"
            or response.getheader("Content-Length") is not None or response.getheader("Trailer") is not None):
        raise DuplexError("invalid_audio_headers")


class _Response(http.HTTPResponse):
    def _read_and_discard_trailer(self):
        # CPython normally accepts EOF immediately after the last chunk size.
        for _ in range(101):
            line = self.fp.readline(65537)
            if line == b"\r\n":
                return
            if len(line) > 65536 or not line.endswith(b"\r\n"):
                break
        raise http.IncompleteRead(b"")


def _control_object(pairs):
    # Every successful control response has exactly one field.
    if len(pairs) != 1:
        raise DuplexError("invalid_control_response")
    return dict(pairs)


def _target(url):
    try:
        p = urlsplit(url)
        if (p.scheme not in ("http", "https") or not p.hostname or p.username is not None
                or p.query or p.fragment or not url.isascii() or not url.isprintable()
                or " " in url or p.port == 0):
            raise ValueError
        host = p.hostname
        if p.scheme == "http":
            host = "127.0.0.1" if host == "localhost" else host
            if not ip_address(host).is_loopback:
                raise ValueError
        path = PATH if p.path in ("", "/") else p.path
        if not path.endswith(PATH):
            raise ValueError
        cls = http.HTTPSConnection if p.scheme == "https" else http.HTTPConnection
        # urlsplit strips IPv6 brackets. With port=None, http.client would
        # parse the final hextet (e.g. the 1 in ::1) as an explicit port.
        port = cls.default_port if p.port is None and ":" in host else p.port
        return cls, host, port, path
    except (AttributeError, ValueError, TypeError):
        raise DuplexError("invalid_endpoint_or_missing_tls") from None


def _token(path):
    try:
        with Path(path).open("rb") as f:
            raw = f.read(4097)
        token = raw.strip()
        if len(raw) <= 4096 and token and all(33 <= b <= 126 for b in token):
            return "Bearer " + token.decode("ascii")
    except (OSError, TypeError, ValueError):
        pass
    raise DuplexError("invalid_token_file")


class _Audio:
    """A closeable iterator carrying its wire format for telephony_frames."""
    def __init__(self, session):
        self.codec = session.codec
        self.sample_rate = session.sample_rate
        self.sample_width = session.sample_width
        self._reader = session._read_audio()

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._reader)

    def close(self):
        self._reader.close()


class Session:
    """One sending thread and one reading thread. Use as a context manager."""
    def __init__(self, url, first, *, voice, mode="zero_shot", instruct_text=None, seed=None,
                 token_file=None, timeout=340., codec=None, text_language="auto"):
        self._conn, self._host, self._port, self._path = _target(url)
        if type(timeout) not in (int, float) or not 0 < timeout <= 86400:
            raise DuplexError("invalid_timeout")
        if codec is not None and (not isinstance(codec, str) or codec not in _FORMATS):
            raise DuplexError("invalid_audio_format")
        self.codec = codec
        self.sample_rate = 8000 if codec in _TELEPHONY else 24000
        self.sample_width = None if codec == "opus" else (1 if codec in ("mulaw", "alaw") else 2)
        self._native_limit = 48000 * 3600
        self._limit = _audio_limit(self._native_limit, codec)
        self._timeout = timeout
        self._request = dict(voice=voice, mode=mode, seed=seed, text=first)
        if text_language not in ("auto", "en", "zh", "en-GH", "en-NG"):
            raise DuplexError("invalid_text_language")
        if text_language != "auto":
            self._request["text_language"] = text_language
        if instruct_text is not None:
            self._request["instruct_text"] = instruct_text
        self._headers = {} if token_file is None else {"Authorization": _token(token_file)}
        self._lock, self._sender = Lock(), Lock()
        self._seq = 1
        self._deadline = None
        self._final = self._closed = self._reading = False
        self._sockets = set()
        self._cause = None

    def _failure(self, code):
        # A failed send cancels the GET and vice versa. Preserve the first
        # fixed diagnostic before the other thread observes the disconnect.
        with self._lock:
            if self._cause is None:
                self._cause = "deadline_exceeded" if monotonic() >= self._deadline else code
            return DuplexError(self._cause)

    def _check_locked(self):
        if self._cause or self._closed:
            raise DuplexError(self._cause or "cancelled")
        if monotonic() >= self._deadline:
            raise DuplexError("deadline_exceeded")

    def _interrupt(self, *, expired=False):
        with self._lock:
            if self._closed or (not expired and "X-Stream-ID" not in self._headers):
                return False
            self._cause = self._cause or ("deadline_exceeded" if expired else "cancelled")
            if not expired:
                self._closed = True
                self._timer.cancel()
            sockets = tuple(self._sockets)
        for sock in sockets:
            with suppress(OSError, ValueError):
                sock.shutdown(socket.SHUT_RDWR)
        return True

    @contextmanager
    def _client(self, *, audio=False, cleanup=False):
        left = self._deadline - monotonic()
        if left <= 0 and not cleanup:
            raise DuplexError("deadline_exceeded")
        timeout = 2 if cleanup else left if audio else min(left, 10)
        with closing(self._conn(self._host, self._port, timeout=timeout)) as conn:
            conn.response_class = _Response
            if cleanup:
                yield conn
                return
            conn.connect()
            # getresponse() may detach a Connection: close socket from the
            # connection. Retain it until the response itself has closed.
            sock = conn.sock
            with self._lock:
                self._check_locked()
                self._sockets.add(sock)
            try:
                yield conn
            finally:
                with self._lock:
                    self._sockets.discard(sock)

    def _control(self, method, data=None, *, suffix="", expected=200):
        try:
            headers = self._headers.copy()
            body = None
            if data is not None:
                body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
                if len(body) > 65536:
                    raise DuplexError("request_too_large")
                headers["Content-Type"] = "application/json"
            with self._client(cleanup=method == "DELETE") as client:
                client.request(method, self._path + suffix, body, headers)
                with client.getresponse() as r:
                    if r.status != expected:
                        raise DuplexError(f"http_{r.status}")
                    if r.headers.get_content_type() != "application/json":
                        raise DuplexError("invalid_control_response")
                    raw = r.read(4097)
                    if len(raw) > 4096 or r.getheader("Content-Length", str(len(raw))) != str(len(raw)):
                        raise DuplexError("invalid_control_response")
                    result = json.loads(raw.decode(), object_pairs_hook=_control_object)
                    if method == "DELETE" and (not isinstance(result, dict) or result.get("cancelled") is not True):
                        raise DuplexError("invalid_control_response")
                    return result
        except (OSError, http.HTTPException, ValueError, TypeError, RecursionError):
            raise DuplexError("control_failed") from None

    def __enter__(self):
        if self._deadline is not None:
            raise DuplexError("already_used")
        self._deadline = monotonic() + self._timeout
        self._timer = Timer(self._timeout, self._interrupt, kwargs={"expired": True})
        self._timer.daemon = True
        try:
            self._timer.start()
        except (RuntimeError, OSError):
            raise DuplexError("timer_unavailable") from None
        try:
            value = self._control("POST", self._request, expected=201)
            key = value.get("stream_id") if isinstance(value, dict) else None
            if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key):
                raise DuplexError("invalid_control_response")
            with self._lock:
                self._headers["X-Stream-ID"] = key
                self._check_locked()
            return self
        except DuplexError as exc:
            error = self._failure(str(exc))
            with suppress(DuplexError):
                self.cancel()
            raise error from None
        finally:
            self._request = None
            if "X-Stream-ID" not in self._headers:
                self._timer.cancel()

    def __exit__(self, *_):
        with suppress(DuplexError):
            self.cancel()

    def cancel(self):
        if not self._interrupt():
            return
        try:
            self._control("DELETE")
        except DuplexError as exc:
            if str(exc) != "http_404":
                raise

    def send(self, text="", *, final=False):
        """Append a fragment once. An empty final seals the input."""
        with self._sender:
            with self._lock:
                if self._closed or self._final or "X-Stream-ID" not in self._headers:
                    raise DuplexError(self._cause or "input_closed")
                if type(final) is not bool or not isinstance(text, str) or not (text or final):
                    raise DuplexError("invalid_fragment")
            try:
                result = self._control("POST", dict(seq=self._seq, text=text, final=final), suffix="/text")
                if not isinstance(result, dict) or result.get("accepted") is not True:
                    raise DuplexError("invalid_control_response")
                with self._lock:
                    self._check_locked()
                    self._final = final
            except DuplexError as exc:
                # An interrupted acknowledgment cannot be retried unambiguously.
                error = self._failure(str(exc))
                with suppress(DuplexError):
                    self.cancel()
                raise error from None
            self._seq += 1

    def audio(self):
        """Read one stream of sample-aligned audio or whole Ogg pages."""
        return _Audio(self)

    def _packets(self, response):
        carry = b""
        size = 0
        width = self.sample_width or 1
        while True:
            packet = response.read1(65536)
            with self._lock:
                self._check_locked()
            if not packet:
                break
            size += len(packet)
            if size > self._limit:
                raise DuplexError("audio_too_long")
            data = carry + packet
            end = len(data) - len(data) % width
            carry = data[end:]
            if end:
                yield data[:end]
        if not size or carry:
            raise DuplexError("incomplete_audio")

    def _read_audio(self):
        """Success requires clean HTTP termination and a confirmed final POST."""
        with self._lock:
            if self._closed or self._reading or "X-Stream-ID" not in self._headers:
                raise DuplexError(self._cause or "audio_closed")
            self._reading = True
        try:
            with self._client(audio=True) as client:
                headers = self._headers.copy()
                if self.codec:
                    headers["X-Audio-Format"] = self.codec
                client.request("GET", self._path, headers=headers)
                with client.getresponse() as r:
                    _check_audio_headers(r, self.codec)
                    if self.codec == "opus":
                        for page, _ in _opus_pages(self._packets(r), self._native_limit):
                            yield page
                    else:
                        yield from self._packets(r)
            # The final POST and the audio EOF arrive over separate sockets.
            # Do not report success before the sender has validated its ACK.
            if not self._sender.acquire(timeout=max(0., self._deadline - monotonic())):
                raise DuplexError("deadline_exceeded")
            try:
                with self._lock:
                    self._check_locked()
                    if not self._final:
                        raise DuplexError("incomplete_audio")
                    self._closed = True
                    self._timer.cancel()
            finally:
                self._sender.release()
        except DuplexError as exc:
            raise self._failure(str(exc)) from None
        except (OSError, http.HTTPException, ValueError):
            raise self._failure("audio_failed") from None
        finally:
            with suppress(DuplexError):
                self.cancel()


def _fragments(stop):
    """Cancellable POSIX stdin, bounded even if a producer omits the newline."""
    pending = b""
    while not stop.is_set():
        if not select.select([0], [], [], .1)[0]:
            continue
        data = os.read(0, 4096)
        lines = (pending + data).split(b"\n")
        pending = lines.pop() if data else b""
        if len(pending.removesuffix(b"\r")) > 16384:
            raise DuplexError("fragment_too_long")
        for value in lines:
            if value.endswith(b"\r"):
                value = value[:-1]
            if len(value) > 16384:
                raise DuplexError("fragment_too_long")
            if value:
                try:
                    yield value.decode("utf-8")
                except UnicodeDecodeError:
                    raise DuplexError("invalid_utf8") from None
        if not data:
            return


def _write_pcm(stream, packet):
    # A paused player may leave its pipe open indefinitely. After POLLOUT,
    # POSIX permits a single writer to write PIPE_BUF bytes without blocking.
    pending = memoryview(packet)
    while pending:
        with stream._lock:
            stream._check_locked()
        if select.select([], [1], [], .1)[1]:
            count = os.write(1, pending[:select.PIPE_BUF])
            if not count:
                raise DuplexError("audio_sink_closed")
            pending = pending[count:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--voice", required=True)
    parser.add_argument("--codec", choices=tuple(_FORMATS), help="request 8 kHz telephony audio or Ogg Opus")
    parser.add_argument("--mode", default="zero_shot", choices=["zero_shot", "cross_lingual", "instruct2", "sft"])
    parser.add_argument("--text-language", choices=("auto", "en", "zh", "en-GH", "en-NG"), default="auto",
                        help="normalise split amounts and numbers, auto keeps original fragments")
    parser.add_argument("--instruction-file", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--token-file", type=Path)
    parser.add_argument("--timeout", type=float, default=340)
    opts = parser.parse_args()
    stopped = Event()
    failed = Event()
    if sys.stdout.isatty():
        raise DuplexError("pipe_pcm_output")
    lines = _fragments(stopped)
    first = next(lines, None)
    if first is None:
        raise DuplexError("empty_text_input")
    instruction = None
    if opts.instruction_file:
        with opts.instruction_file.open(encoding="utf-8") as f:
            instruction = f.read(1025)
    with Session(opts.url, first, voice=opts.voice, mode=opts.mode, seed=opts.seed, instruct_text=instruction,
                 token_file=opts.token_file, timeout=opts.timeout, codec=opts.codec,
                 text_language=opts.text_language) as stream:
        def send():
            try:
                for part in lines:
                    if stopped.is_set():
                        return
                    stream.send(part)
                if not stopped.is_set():
                    stream.send(final=True)
            except (DuplexError, OSError, ValueError) as exc:
                stream._failure(str(exc) if isinstance(exc, DuplexError) else "input_failed")
                failed.set()
                with suppress(DuplexError):
                    stream.cancel()

        sender = Thread(target=send, daemon=True)
        sender.start()
        try:
            with closing(stream.audio()) as audio:
                for packet in audio:
                    _write_pcm(stream, packet)
        finally:
            stopped.set()
            sender.join(13)
        if sender.is_alive() or failed.is_set():
            raise stream._failure("sender_failed")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except DuplexError as exc:
        sys.exit(str(exc))
    except BrokenPipeError:
        # Do not flush a failed pipe a second time on interpreter shutdown.
        with open(os.devnull, "wb") as sink:
            os.dup2(sink.fileno(), 1)
        sys.exit("audio_sink_closed")
    except (OSError, ValueError):
        sys.exit("client_io_error")
