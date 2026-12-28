"""HTTP/1.1 client for CosyVoice 2 synthesis and voice conversion."""
from contextlib import closing, suppress
import http.client as http
import json
import os
from pathlib import Path
import re
import socket
import sys
from threading import Lock, Timer
from time import monotonic
from urllib.parse import urlsplit
import wave

from audio.keypad import SpokenKeypad, SpokenAmount
from models.cosyvoice2.reading import preview_text
from models.cosyvoice2.requests import decode_request, validate_conversion, validate_preview, validate_request, validate_upload
from offline import tts_order as _orders
from tools import cv2_duplex_client as _duplex
from .tts_frames import telephony_frames

# One public exception covers ordinary and incremental text input.
TTSClientError = _duplex.DuplexError
_RATE = 24000
_PATH = _duplex.PATH.removesuffix("/stream")


def _endpoint(url):
    """Apply the duplex TLS/loopback policy to the matching ordinary POST endpoint."""
    error = "invalid_endpoint_or_missing_tls"
    try:
        if type(url) is not str or len(url) > 4096 or any(c in url for c in "?#\\"):
            raise ValueError
        parts = urlsplit(url)
        if not re.fullmatch(r"(?:[A-Za-z0-9.-]+|\[[0-9A-Fa-f:.]+\])(?::[0-9]{1,5})?", parts.netloc):
            raise ValueError
        if parts.path in ("", "/"):
            duplex = url
        elif (parts.path.endswith(_PATH) and re.fullmatch(r"(?:/[A-Za-z0-9._~-]+)+", parts.path)
              and not set(parts.path.split("/")) & {".", ".."}):
            duplex = url + "/stream"
        else:
            raise ValueError
        cls, host, port, path = _duplex._target(duplex)
        return (cls, host, port, path.removesuffix("/stream")), duplex
    except (ValueError, TypeError):
        raise TTSClientError(error) from None


def _request(text, voice, mode, instruct_text, seed, stream, speed, text_language="auto"):
    if isinstance(voice, str) and len(voice) > 65536:
        raise TTSClientError("request_too_large")
    row = dict(text=text, voice=voice, mode=mode, seed=seed, stream=stream, speed=speed)
    if instruct_text is not None:
        row["instruct_text"] = instruct_text
    if text_language != "auto":
        row["text_language"] = text_language
    try:
        # Only the server knows the voice registry. Reuse every other request constraint locally.
        validate_request(row, (voice,))
    except ValueError as exc:
        raise TTSClientError(str(exc)) from None
    data = json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    if len(data) > 65536:
        raise TTSClientError("request_too_large")
    return data


def _reference(text, mode, wav, prompt_text, instruct_text, seed, stream, speed, language):
    fields = dict(text=text, mode=mode, speed=speed, stream=stream, seed=seed, text_language=language)
    if instruct_text is not None:
        fields["instruct_text"] = instruct_text
    try:
        validate_upload(fields, wav, prompt_text)
    except ValueError as exc:
        raise TTSClientError(str(exc)) from None
    # A reference is an explicit byte string. Never resolve a caller's text as a path.
    fields["tts_text"] = fields.pop("text")
    fields.pop("mode")
    if prompt_text is not None:
        fields["prompt_text"] = prompt_text
    return _multipart(fields, {"prompt_wav": wav})


def _multipart(fields, files):
    boundary = "AscendVox-" + os.urandom(16).hex()
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode()
             for key, value in fields.items() if value is not None]
    for key, wav in files.items():
        parts.extend([f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"; filename="{key}.wav"\r\n'
                      'Content-Type: audio/wav\r\n\r\n'.encode("ascii"), wav, b"\r\n"])
    parts.append(f"--{boundary}--\r\n".encode("ascii"))
    return b"".join(parts), "multipart/form-data; boundary=" + boundary


def _packets(response, limit, *, codec=None, form=False):
    width = 1 if codec in ("mulaw", "alaw", "opus") else 2
    _duplex._check_audio_headers(response, codec, form=form)

    # The service sends plain hex sizes and no extensions or trailers. CPython's
    # default chunk reader skips two bytes without checking the CRLF and accepts
    # EOF before the last blank line. Check the actual framing on this one-use connection.
    source = response.fp
    size, carry = 0, b""
    while True:
        line = source.readline(19)
        if not re.fullmatch(rb"[0-9a-fA-F]{1,16}\r\n", line):
            raise TTSClientError("invalid_chunk")
        remaining = int(line[:-2], 16)
        if not remaining:
            if source.read(2) != b"\r\n" or not size or carry:
                raise TTSClientError("incomplete_audio")
            return
        size += remaining
        if size > limit:
            raise TTSClientError("audio_too_long")
        while remaining:
            part = source.read1(min(remaining, 65536))
            if not part:
                raise TTSClientError("incomplete_audio")
            remaining -= len(part)
            pcm = carry + part
            end = len(pcm) - len(pcm) % width
            carry = pcm[end:]
            if end:
                yield pcm[:end]
        if source.read(2) != b"\r\n":
            raise TTSClientError("invalid_chunk")


class PCMStream:
    """One reader. Completion means the reader verified the terminating blank line."""
    sample_rate = _RATE

    def __init__(self, client, text, *, voice, mode, instruct_text, stream, speed, seed, codec=None,
                 text_language="auto", reference=None, conversion=None):
        if codec is not None and (not isinstance(codec, str) or codec not in _duplex._FORMATS):
            raise TTSClientError("invalid_audio_format")
        self.codec = codec
        self.sample_rate = 8000 if codec in _duplex._TELEPHONY else _RATE
        self.sample_width = None if codec == "opus" else (1 if codec in ("mulaw", "alaw") else 2)
        self._client = client
        self._form = reference is not None or conversion is not None
        self._path = client._target[-1]
        if conversion is not None:
            source, target = conversion
            controls = dict(stream=stream, speed=speed, seed=seed)
            try:
                validate_conversion(source, target, **controls)
            except ValueError as exc:
                raise TTSClientError(str(exc)) from None
            self._body, self._media = _multipart(controls, {"source_wav": source, "prompt_wav": target})
            self._path = self._path.removesuffix(_PATH) + "/inference_vc"
        elif self._form:
            if voice is not None:
                raise TTSClientError("invalid_reference_request")
            wav, transcript = reference
            self._body, self._media = _reference(text, mode, wav, transcript, instruct_text,
                                                  seed, stream, speed, text_language)
            self._path = self._path.removesuffix(_PATH) + "/inference_" + mode
        else:
            self._body = _request(text, voice, mode, instruct_text, seed, stream, speed, text_language)
            self._media = "application/json"
        self._lock = Lock()
        self._entered = self._reading = self._complete = False
        self._deadline = self._cause = self._timer = self._socket = self._reader = None
        self._frames = 0

    @property
    def complete(self):
        return self._complete

    @property
    def frames(self):
        return self._frames

    def __enter__(self):
        with self._lock:
            if self._entered or self._deadline is not None or self._cause:
                raise TTSClientError(self._cause or "already_used")
            self._entered = True
        return self

    def __exit__(self, *_):
        self.close()

    def _stop(self, cause):
        with self._lock:
            if self._complete or self._cause:
                return
            if self._deadline is not None and monotonic() >= self._deadline:
                cause = "deadline_exceeded"
            self._cause = cause
            if self._timer:
                self._timer.cancel()
            sock, reader = self._socket, None if self._reading else self._reader
            self._socket = self._timer = self._body = self._reader = None
        # Wake the reader even when getresponse() detached a Connection: close socket.
        if sock is not None:
            with suppress(OSError, ValueError):
                sock.shutdown(socket.SHUT_RDWR)
        if reader is not None:
            reader.close()

    def cancel(self):
        """Interrupt an active read or a stream paused between packets. Safe from another thread."""
        self._stop("cancelled")

    close = cancel

    def _check_locked(self):
        if self._cause:
            raise TTSClientError(self._cause)
        if self._deadline is not None and monotonic() >= self._deadline:
            raise TTSClientError("deadline_exceeded")

    def _receive(self):
        client = self._client
        cls, host, port, _ = client._target
        headers = {"Content-Type": self._media, "Connection": "close"}
        if self.codec:
            headers["X-Audio-Format"] = self.codec
        if client._token_file is not None:
            headers["Authorization"] = _duplex._token(client._token_file)
        with self._lock:
            self._check_locked()
            body, self._body = self._body, None
            self._deadline = monotonic() + client._timeout
            self._timer = Timer(client._timeout, self._stop, args=("deadline_exceeded",))
            self._timer.daemon = True
            try:
                self._timer.start()
            except (OSError, RuntimeError):
                raise TTSClientError("timer_unavailable") from None
        with closing(cls(host, port, timeout=client._timeout)) as conn:
            conn.connect()
            with self._lock:
                self._check_locked()
                self._socket = conn.sock
            conn.request("POST", self._path, body, headers)
            del body, headers
            with conn.getresponse() as response:
                limit = _duplex._audio_limit(client._limit, self.codec)
                packets = _packets(response, limit, codec=self.codec, form=self._form and self.codec is None)
                if self.codec == "opus":
                    for page, count in _duplex._opus_pages(packets, client._limit):
                        self._frames = count
                        yield page
                else:
                    yield from packets

    def __iter__(self):
        return self

    def __next__(self):
        with self._lock:
            if self._complete:
                raise StopIteration
            if self._cause or self._reading:
                raise TTSClientError(self._cause or "already_reading")
            self._reading = True
            if self._reader is None:
                self._reader = self._receive()
            reader = self._reader
        try:
            part = next(reader, None)
            with self._lock:
                self._check_locked()
                if part is None:
                    self._complete = True
                    self._timer.cancel()
                    self._timer = self._socket = self._reader = None
                    raise StopIteration
                if self.sample_width is not None:
                    self._frames += len(part) // self.sample_width
            return part
        except (TTSClientError, OSError, http.HTTPException, ValueError, OverflowError) as exc:
            code = "deadline_exceeded" if isinstance(exc, TimeoutError) else "transport_failed"
            self._stop(str(exc) if isinstance(exc, TTSClientError) else code)
            raise TTSClientError(self._cause) from None
        finally:
            with self._lock:
                self._reading = False
                failed = self._cause is not None
            if failed:
                reader.close()


class _Session(_duplex.Session):
    """Keep the existing duplex protocol and additionally enforce the caller's shorter audio limit."""
    def __init__(self, *args, limit, **kwargs):
        super().__init__(*args, **kwargs)
        self._native_limit = limit
        self._limit = _duplex._audio_limit(limit, self.codec)


class TTSClient:
    """Reusable endpoint configuration. Each synthesize() call owns one connection."""
    sample_rate = _RATE

    def __init__(self, url="http://127.0.0.1:8000", *, token_file=None, timeout=340., max_audio_seconds=3600.):
        self._target, self._duplex_url = _endpoint(url)
        if type(timeout) not in (int, float) or not 0 < timeout <= 86400:
            raise TTSClientError("invalid_timeout")
        if type(max_audio_seconds) not in (int, float) or not 1/_RATE <= max_audio_seconds <= 3600:
            raise TTSClientError("invalid_audio_limit")
        self._timeout, self._token_file = timeout, token_file
        self._limit = int(max_audio_seconds * _RATE) * 2

    def preview_text(self, text, *, text_language="auto"):
        """Preview complete-text chunks using the server's tokenizer and pronunciation dictionary."""
        try:
            args = validate_preview(dict(text=text, text_language=text_language))
        except ValueError as exc:
            raise TTSClientError(str(exc)) from None
        cls, host, port, path = self._target
        headers = {"Content-Type": "application/json", "Connection": "close"}
        if self._token_file is not None:
            headers["Authorization"] = _duplex._token(self._token_file)
        body = json.dumps(args, ensure_ascii=False).encode()
        try:
            with closing(cls(host, port, timeout=self._timeout)) as conn:
                conn.request("POST", path + "/preview", body, headers)
                with conn.getresponse() as reply:
                    if reply.status != 200:
                        raise TTSClientError(f"http_{reply.status}")
                    if reply.headers.get_content_type() != "application/json":
                        raise TTSClientError("invalid_preview")
                    data = reply.read((1 << 20) + 1)
                    if len(data) > 1 << 20:
                        raise TTSClientError("invalid_preview")
            result = decode_request(data)
            if (not isinstance(result, dict) or result.get("text_language") != text_language
                    or type(result.get("lexicon")) is not bool or not isinstance(result.get("segments"), list)
                    or not result["segments"] or not all(
                        isinstance(row, dict) and isinstance(row.get("text"), str)
                        and type(row.get("tokens")) is int and row["tokens"] > 0 for row in result["segments"])):
                raise TTSClientError("invalid_preview")
            return result
        except (OSError, http.HTTPException):
            raise TTSClientError("transport_error") from None
        except ValueError:
            raise TTSClientError("invalid_preview") from None

    def synthesize(self, text, *, voice, mode="zero_shot", instruct_text=None, stream=True, speed=1., seed=None,
                   text_language="auto"):
        """Return a context-managed, single-pass iterator of frame-aligned mono PCM16LE bytes."""
        return PCMStream(self, text, voice=voice, mode=mode, instruct_text=instruct_text,
                         stream=stream, speed=speed, seed=seed, text_language=text_language)

    def opus(self, text, *, voice, mode="zero_shot", instruct_text=None, stream=True, speed=1.,
             seed=None, text_language="auto"):
        """Return a stream of complete Ogg Opus pages. The first two pages carry metadata."""
        return PCMStream(self, text, voice=voice, mode=mode, instruct_text=instruct_text,
                         stream=stream, speed=speed, seed=seed, codec="opus", text_language=text_language)

    def synthesize_reference(self, text, *, wav, mode="zero_shot", prompt_text=None, instruct_text=None,
                             stream=True, speed=1., seed=None, text_language="auto", codec=None):
        """Send an authorized WAV. Set codec for 8 kHz audio or Ogg Opus."""
        return PCMStream(self, text, voice=None, mode=mode, instruct_text=instruct_text,
                         stream=stream, speed=speed, seed=seed, text_language=text_language,
                         reference=(wav, prompt_text), codec=codec)

    def convert_voice(self, source_wav, prompt_wav, *, stream=True, speed=1., seed=None, codec=None):
        """Convert authorized WAV bytes to a target voice. Set codec for 8 kHz audio or Ogg Opus."""
        return PCMStream(self, "", voice=None, mode="vc", instruct_text=None, stream=stream,
                         speed=speed, seed=seed, conversion=(source_wav, prompt_wav), codec=codec)

    def save_converted_wav(self, source_wav, prompt_wav, path, **options):
        """Save a complete 24 kHz WAV without replacing an existing file."""
        return self._save(self.convert_voice(source_wav, prompt_wav, **options), path)

    def telephony(self, text, *, voice, codec="mulaw", mode="zero_shot", instruct_text=None,
                  stream=True, speed=1., seed=None, text_language="auto"):
        """Receive raw mono 8 kHz G.711 or signed PCM16LE, encoded before transmission."""
        if codec is None or codec == "opus":
            raise TTSClientError("invalid_audio_format")
        return PCMStream(self, text, voice=voice, mode=mode, instruct_text=instruct_text,
                         stream=stream, speed=speed, seed=seed, codec=codec, text_language=text_language)

    def save_wav(self, text, path, *, voice, mode="zero_shot", instruct_text=None, stream=True, speed=1.,
                 seed=None, text_language="auto"):
        """Stream to a private temporary WAV and publish without replacement. Return the frame count."""
        audio = self.synthesize(text, voice=voice, mode=mode, instruct_text=instruct_text,
                                stream=stream, speed=speed, seed=seed, text_language=text_language)
        return self._save(audio, path)

    def save_batch(self, requests_path, output_dir, *, workers=2, price_per_hour=None):
        """Submit JSONL files to a running service and save numbered WAVs and a local receipt."""
        start = monotonic()
        if type(workers) is not int or not 1 <= workers <= 32:
            raise ValueError("invalid_workers")
        if price_per_hour is not None and (type(price_per_hour) not in (float, int)
                                           or not 0 <= price_per_hour <= sys.float_info.max):
            raise ValueError("invalid_price")
        paths = requests_path if isinstance(requests_path, (tuple, list)) else [requests_path]
        if not paths:
            raise ValueError("empty_order")
        out = Path(output_dir).absolute()
        if out.resolve() != out:
            raise ValueError("unsafe_output_path")

        def parse(line):
            row = decode_request(line)
            opts = validate_request(row, (row.get("voice"),) if isinstance(row, dict) else ())
            if not opts["instruct_text"]:
                del opts["instruct_text"]
            return opts

        rows, tasks, batches = [], [], []
        for number, path in enumerate(paths, 1):
            current, valid = _orders.read_order(path, parse, len(rows))
            batches.append(dict(batch=number, first_index=len(rows), rows=len(current)))
            rows.extend(current)
            tasks.extend(valid)
        tasks.sort(key=lambda job: -len(job[1]["text"]))
        planned = monotonic()
        out.mkdir(mode=0o700)
        audio = out / "audio"
        audio.mkdir(mode=0o700)

        def submit(row, args):
            name = f'{row["index"]:06d}.wav'
            row["attempts"] += 1
            try:
                frames = self.save_wav(path=audio / name, **args)
            except TTSClientError as exc:
                row["error"] = str(exc)
            else:
                row.update(file=name, frames=frames, ok=True, error=None)

        _orders.dispatch(tasks, workers, submit)
        report = _orders.receipt(rows, workers, self.sample_rate, planned-start, monotonic()-start,
                                 price_per_hour, schema="tts-http-batch-v1")
        with (out / "report.json").open("x", encoding="utf-8") as f:
            print(json.dumps(report, allow_nan=False), file=f)
        _orders.batch_summary(out, report, report["wall_s"], batches if len(batches) > 1 else (), client=True)
        return report

    def save_opus(self, text, path, *, voice, **options):
        """Publish a complete Ogg Opus file without replacing existing files. Return 24 kHz frames."""
        return self._save(self.opus(text, voice=voice, **options), path, ogg=True)

    def save_reference_wav(self, text, path, *, wav, **options):
        """Save a complete WAV from one reference upload. Return the frame count."""
        return self._save(self.synthesize_reference(text, wav=wav, **options), path)

    @staticmethod
    def _save(audio, path, *, ogg=False):
        from ._files import _new_file

        if not ogg and audio.codec is not None:
            raise TTSClientError("wav_requires_24khz_pcm")
        if (not ogg and sys.byteorder != "little") or not hasattr(os, "O_DIRECTORY"):
            raise TTSClientError("unsupported_output_platform" if ogg else "unsupported_wav_platform")
        with audio:
            try:
                target = Path(path).absolute()
                if target.resolve() != target:
                    raise TTSClientError("unsafe_output_path")
                with _new_file(target) as out:
                    if ogg:
                        for page in audio:
                            out.write(page)
                    else:
                        with wave.open(out, "wb") as wav:
                            wav.setparams((1, 2, _RATE, 0, "NONE", "not compressed"))
                            for packet in audio:
                                wav.writeframesraw(packet)
                return audio.frames
            except FileExistsError:
                raise TTSClientError("output_exists") from None
            except (OSError, TypeError, ValueError, RuntimeError, wave.Error):
                raise TTSClientError("output_failed") from None

    def duplex(self, first, *, voice, mode="zero_shot", instruct_text=None, seed=None, codec=None,
               text_language="auto"):
        """Send text and read audio concurrently. Set codec for 8 kHz telephony audio or Ogg Opus."""
        _request(first, voice, mode, instruct_text, seed, True, 1., text_language)
        return _Session(self._duplex_url, first, voice=voice, mode=mode, instruct_text=instruct_text, seed=seed,
                        token_file=self._token_file, timeout=self._timeout, limit=self._limit, codec=codec,
                        text_language=text_language)


__all__ = ["preview_text", "TTSClient", "TTSClientError", "PCMStream", "telephony_frames", "SpokenKeypad", "SpokenAmount"]
