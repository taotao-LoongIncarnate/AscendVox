"""Standard-library client for a local AscendVox speech owner."""
from contextlib import suppress
import http.client
import json
import math
from pathlib import Path
import re
import secrets
from threading import RLock
from urllib.parse import urlsplit

from ._nvidia_tasks import _validate

RECORDINGS = "/v1/audio/transcriptions"
STREAMS = "/v1/audio/streams"


class ServiceError(RuntimeError):
    def __init__(self, status, code):
        self.status = status
        self.code = code
        super().__init__(f"speech service HTTP {status} ({code})")


def _check(ok):
    if not ok:
        raise ValueError("inconsistent speech service response")


def _integers(items):
    return isinstance(items, list) and all(type(x) is int and x >= 0 for x in items)


def _form(wav, fields):
    boundary = "av-" + secrets.token_hex(24)
    marker = ("--" + boundary).encode("ascii")
    data = []
    for key, value in fields.items():
        if value is None:
            continue
        if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", value):
            raise ValueError("invalid audio request field")
        data.append(marker + f'\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode("ascii"))
    data.extend((marker, b'\r\nContent-Disposition: form-data; name="file"; filename="audio.wav"\r\n',
                 b'Content-Type: audio/wav\r\n\r\n', wav, b'\r\n', marker, b'--\r\n'))
    return b"".join(data), {"Content-Type": "multipart/form-data; boundary=" + boundary}


class Client:
    """Bind a local endpoint and verify its identity before submitting PCM."""
    def __init__(self, family, url=None, *, port=None, expected_id=None, timeout=30.):
        if url is not None and port is not None:
            raise ValueError("use url or port")
        if port is None:
            port = 8000
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("invalid port")
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("expected a positive finite timeout")
        origin = urlsplit(f"http://127.0.0.1:{port}" if url is None else url)
        if (origin.scheme != "http" or origin.hostname not in ("localhost", "127.0.0.1")
                or origin.path not in ("", "/") or origin.query or origin.fragment
                or origin.username is not None or origin.password is not None or origin.port == 0):
            raise ValueError("expected the local HTTP service origin")
        self.port = origin.port or 80
        self.timeout, self.family = timeout, family
        data = self._call("GET", "/v1/models").get("data")
        _check(isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict))
        row = data[0]
        self.model_id = row.get("id")
        if (row.get("family") != family or not isinstance(self.model_id, str)
                or not re.fullmatch("[0-9a-f]{64}", self.model_id)
                or expected_id is not None and expected_id != self.model_id):
            raise ValueError("speech service family or model identity mismatch")
        self.sample_rate = row.get("sample_rate")
        self.frame_seconds = row.get("frame_seconds")
        _check(type(self.sample_rate) is int and 0 < self.sample_rate <= 768000
               and type(self.frame_seconds) in (float, int) and 0 < self.frame_seconds <= 1)

    def _connection(self):
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)

    def _call(self, method, path, body=None, headers=None, expected=200, *, connection=None):
        # Never retry a potentially committed packet. Each optional
        # persistent connection belongs to one serialized stream.
        conn = connection if connection is not None else self._connection()
        fields = dict(headers or {})
        if connection is not None:
            fields["Connection"] = "keep-alive"
        if hasattr(self, "model_id"):
            fields["X-Model-ID"] = self.model_id
        try:
            conn.request(method, path, body, headers=fields)
            with conn.getresponse() as response:
                limit = 16 << 20
                _check(response.headers.get_content_type() == "application/json")
                raw = response.read(limit + 1)
                _check(len(raw) <= limit and response.getheader("Content-Length") == str(len(raw)))
                result = json.loads(raw)
                _check(isinstance(result, dict))
                if response.status != expected:
                    code = result.get("error")
                    if not isinstance(code, str) or not re.fullmatch("[a-z0-9_]{1,96}", code):
                        code = "unexpected_response"
                    raise ServiceError(response.status, code)
                return result
        except BaseException:
            conn.close()
            raise
        finally:
            if connection is None:
                conn.close()

    def _audio(self, task, audio, language, target_language, pnc):
        _validate(self.family, False, task=task, language=language, target_language=target_language, pnc=pnc)
        if pnc is not None and type(pnc) is not bool:
            raise ValueError("pnc must be a boolean")
        data = Path(audio).read_bytes() if isinstance(audio, (Path, str)) else audio
        if not isinstance(data, bytes) or not data:
            raise ValueError("expected WAV bytes or a local WAV path")
        body, headers = _form(data, dict(model=self.model_id, response_format="verbose_json",
                                        language=language, target_lang=target_language,
                                        pnc=None if pnc is None else str(pnc).lower()))
        result = self._call("POST", RECORDINGS, body, headers)
        ids, frames = result.get("ids"), result.get("frames")
        _check(result.get("model") == self.model_id and isinstance(result.get("text"), str)
               and result.get("frame_seconds") == self.frame_seconds
               and _integers(ids) and _integers(frames) and len(frames) in (0, len(ids))
               and frames == sorted(frames))
        return result

    def transcribe(self, audio, *, language=None, pnc=None):
        return self._audio("transcribe", audio, language, None, pnc)

    def translate(self, audio, *, language, target_language, pnc=None):
        return self._audio("translate", audio, language, target_language, pnc)

    def open_stream(self, *, language=None, keep_alive=False):
        if self.family != "nemotron":
            raise ValueError("native streaming requires Nemotron")
        if type(keep_alive) is not bool:
            raise ValueError("keep_alive must be boolean")
        if language is not None and (not isinstance(language, str) or not re.fullmatch("[a-zA-Z0-9_-]{1,64}", language)):
            raise ValueError("invalid stream language")
        headers = {} if language is None else {"X-Language": language}
        conn = self._connection() if keep_alive else None
        session = None
        try:
            result = self._call("POST", STREAMS, b"", headers, expected=201, connection=conn)
            key = result.get("id")
            _check(isinstance(key, str) and re.fullmatch("[a-zA-Z0-9_-]{32}", key))
            session = _Stream(self, STREAMS + "/" + key, conn)
            _check(result.get("model") == self.model_id and result.get("sample_rate") == self.sample_rate
                   and result.get("offset") == 0)
            if "packet_sizes" in result:
                sizes = result["packet_sizes"]
                _check(_integers(sizes) and len(sizes) == 2 and 0 < sizes[0] <= sizes[1] <= 2*self.sample_rate)
                session.packet_sizes = tuple(sizes)
        except BaseException:
            if session is not None:
                with suppress(Exception):
                    session.close()
            elif conn is not None:
                conn.close()
            raise
        return session


class _Stream:
    def __init__(self, client, path, connection=None):
        self._client, self._path = client, path
        self._connection = connection
        self._lock = RLock()
        self.closed = False
        self.offset = self.frames = 0
        self.packet_sizes = None

    def push(self, pcm, *, final=False):
        with self._lock:
            if self.closed:
                raise RuntimeError("stream ended")
            if (type(final) is not bool or not isinstance(pcm, bytes) or len(pcm) % 2
                    or len(pcm) > 4*self._client.sample_rate or not (pcm or final)):
                raise ValueError("use at most two seconds of complete PCM16LE samples")
            headers = {"Content-Type": "application/octet-stream", "X-Sample-Offset": str(self.offset),
                       "X-Final": str(int(final))}
            try:
                result = self._client._call("POST", self._path, pcm, headers, connection=self._connection)
                offset = self.offset + len(pcm)//2
                frames = result.get("encoded_frames")
                ids, steps = result.get("new_ids"), result.get("new_frames")
                _check(result.get("model") == self._client.model_id and result.get("offset") == offset
                       and result.get("final") is final and isinstance(result.get("text"), str)
                       and type(frames) is int and frames >= self.frames
                       and _integers(ids) and _integers(steps) and len(steps) == len(ids)
                       and steps == sorted(steps) and all(self.frames <= x < frames for x in steps))
            except BaseException:
                with suppress(Exception):
                    self.close()
                raise
            self.offset, self.frames, self.closed = offset, frames, final
            if final and self._connection is not None:
                self._connection.close()
            return result

    def finish(self):
        return self.push(b"", final=True)

    def close(self):
        with self._lock:
            if not self.closed:
                self.closed = True
                try:
                    self._client._call("DELETE", self._path, connection=self._connection)
                finally:
                    if self._connection is not None:
                        self._connection.close()

    cancel = close

    def __enter__(self):
        if self.closed:
            raise RuntimeError("stream ended")
        return self

    def __exit__(self, kind, value, traceback):
        if kind is None:
            self.close()
        else:
            with suppress(Exception):
                self.close()
