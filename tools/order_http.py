"""Accept one audio upload per request on 127.0.0.1. Ctrl+C drains accepted orders.

    python3 -IB Optimize/tools/order_http.py TUNING_DIR --language en
    curl -F file=@call.wav http://127.0.0.1:PORT/v1/audio/transcriptions

Use the port printed in the first JSON line. The optional multipart fields
are language, model (registered ID), and response_format (json, text,
verbose_json, srt or vtt). Timestamps follow audio slice boundaries.
Use --pyav for additional media formats, including FLAC, MP3, Opus and M4A.
Use --max-audio-seconds 600 to split calls longer than the selected window.
"""
import argparse
from collections import deque
from concurrent.futures import wait
from contextlib import contextmanager
from email.parser import BytesHeaderParser
from functools import cached_property
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mmap
import os
from pathlib import Path
from queue import Full
import runpy
import select
import signal
import sys
from tempfile import TemporaryDirectory, TemporaryFile
import threading
import time
import wave

HERE = Path(__file__).resolve().parent
ORDERS = runpy.run_path(str(HERE/"order_pool.py"))
LocalOrders = runpy.run_path(str(HERE/"local_orders.py"))["LocalOrders"]
TABLE = runpy.run_path(str(HERE/"voice_table.py"))
Phone = TABLE["decoder"]()
RATE = TABLE["RATE"]
SMALL = 2 << 20
FORMATS = {"json":"application/json", "text":"text/plain", "verbose_json":"application/json",
           "srt":"application/x-subrip", "vtt":"text/vtt"}
MEDIA_TYPES = {"audio/wave", "audio/vnd.wave", "audio/flac", "audio/x-flac", "audio/mpeg",
               "audio/mp3", "audio/x-mp3", "audio/ogg", "audio/opus", "application/ogg",
               "audio/mp4", "audio/m4a", "audio/x-m4a", "audio/aac", "audio/amr",
               "audio/webm", "audio/x-matroska", "video/mp4", "video/webm", "video/x-matroska"}


class Reject(Exception):
    def __init__(self, status, code, row=None):
        self.status, self.code, self.row = status, code, row


def transcription(server, future):
    row = future.result()
    if not server.owner_matches():
        raise Reject(503, "resident_identity_mismatch")
    if "transcription_error" in row:
        raise Reject(422, row["transcription_error"], row)
    return row


def upload(stream, size, work):
    """Spool large requests once. Parse their MIME headers by offset."""
    if size <= SMALL:
        data = stream.read(size)
        if len(data) != size:
            raise Reject(400, "incomplete_upload")
        return data
    with TemporaryFile(dir=work) as raw:
        while size:
            chunk = stream.read(min(size, 256 << 10))
            if not chunk:
                raise Reject(400, "incomplete_upload")
            raw.write(chunk)
            size -= len(chunk)
        raw.flush()
        return mmap.mmap(raw.fileno(), 0, access=mmap.ACCESS_READ)


def fields(headers, body, pyav=False):
    kind = headers.get_content_type()
    if kind in ("audio/wav", "audio/x-wav") or (pyav and kind in MEDIA_TYPES):
        return dict(file=memoryview(body), language=headers.get("X-Language"), model=headers.get("X-Model-Id"),
                    response_format=headers.get("X-Response-Format","json"))
    if kind != "multipart/form-data":
        raise Reject(415, "unsupported_audio_type" if pyav else "expected_multipart_or_wav")
    boundary = headers.get_boundary()
    if not boundary or not boundary.isascii() or len(boundary) > 70:
        raise Reject(400, "invalid_boundary")
    # Only parse the MIME headers as text. Keep binary PCM intact, including
    # any CRLF at the very end, and bound the number of form parts.
    marker = b"\r\n--" + boundary.encode()
    pos = len(marker)
    if body[:pos] != marker[2:] + b"\r\n":
        raise Reject(400, "invalid_multipart")
    result = {}
    while True:
        sep = body.find(b"\r\n\r\n", pos, pos+8196)
        if sep < 0:
            raise Reject(400, "invalid_part")
        part = BytesHeaderParser().parsebytes(body[pos:sep])
        name = part.get_param("name", header="content-disposition")
        if (part.get_content_disposition() != "form-data" or "Content-Transfer-Encoding" in part
                or name not in ("file", "model", "language", "response_format") or name in result):
            raise Reject(400, "unsupported_or_duplicate_field")
        start = sep+4
        end = body.find(marker, start)
        if end < 0 or (name != "file" and end-start > 256):
            raise Reject(400, "invalid_part")
        result[name] = memoryview(body)[start:end] if name == "file" else body[start:end].decode("utf-8")
        pos = end+len(marker)
        if len(body)-pos <= 4 and body[pos:] in (b"--", b"--\r\n"):
            break
        if body[pos:pos+2] != b"\r\n":
            raise Reject(400, "invalid_multipart")
        pos += 2
    if "file" not in result:
        raise Reject(400, "missing_file")
    return result


def save_media(path, blob, limit, window, media):
    """Decode once into a local WAV. Bound the real decoded clock before admission."""
    source = path.with_name("upload")
    source.write_bytes(blob)
    digest, samples = hashlib.sha256(), 0
    try:
        with wave.open(str(path),"wb") as out:
            out.setparams((1,2,RATE,0,"NONE","NONE"))
            for pcm in media(source):
                if len(pcm) % 2:
                    raise Reject(422, "invalid_audio")
                samples += len(pcm)//2
                if samples > RATE*limit:
                    raise Reject(422, f"expected_1_to_{limit}_seconds")
                if samples <= RATE*window:
                    digest.update(pcm)
                out.writeframesraw(pcm)
    except ValueError:
        raise Reject(422, "invalid_audio") from None
    source.unlink()
    if samples < RATE:
        raise Reject(422, f"expected_1_to_{limit}_seconds")
    return digest.hexdigest() if samples <= RATE*window else None, samples, "pyav"


def save_wave(path, blob, limit, window, media=None):
    """Normalize to the resident's WAV format. Never use an upload filename."""
    if blob[:4] == b"RIFF" and int.from_bytes(blob[4:8], "little") + 8 != len(blob):
        raise Reject(422, "invalid_wav")
    try:
        pcm, codec = TABLE["unpack_wav"](blob)
    except TABLE["Problem"]:
        if media is not None:
            return save_media(path, blob, limit, window, media)
        raise Reject(422, "invalid_wav") from None
    try:
        width = 2 if codec in ("pcm16k", "s16le") else 1
        if len(pcm) % width:
            raise ValueError()
        samples = len(pcm)//width * (1 if codec == "pcm16k" else 2)
        if not RATE <= samples <= RATE*limit:
            raise Reject(422, f"expected_1_to_{limit}_seconds")
        if samples > RATE*window:
            # The whole-call decoder retains phone filter history over cuts.
            path.write_bytes(blob)
            return None, samples, codec
        if codec != "pcm16k":
            path.write_bytes(blob)
            pcm, _, _ = TABLE["audio"](path, "wav", Phone)
    except ValueError:
        raise Reject(422, "invalid_wav") from None
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        out.writeframes(pcm)
    return hashlib.sha256(pcm).hexdigest(), samples, codec


def long_order(server, path, language):
    """One complete recording, at most one batch of outstanding pieces."""
    pool, tool = server.pool, server.long
    source = dict(source=1, language=language)
    audio = path.parent/"audio"
    audio.mkdir()
    parts = tool["prepare"](dict(path=path), source, audio, prompts=pool.prompts, pyav=False,
                            short=server.window==4, limit=server.window*RATE, phone=Phone)
    path.unlink()  # Verified slices now cover the entire source.
    active = [p for p in parts if p["status"] != "flat"]
    if not active:
        raise Reject(422, "constant_recording")
    if any(p["status"] != "planned" for p in active):
        raise Reject(422, "invalid_segment")
    pending = deque()

    def receive():
        part, future = pending.popleft()
        row = transcription(server, future)
        if row.get("samples") != part["samples"] or row.get("error") or not row.get("tokens"):
            raise Reject(503, "incomplete_segment")
        part.update(status="complete", text=row["text"], request_id=row["resident_request_id"])

    try:
        with server.producing():
            for i, part in enumerate(active):
                if len(pending) == pool.max_batch:
                    receive()
                # Only a request with no admitted pieces may receive a 429.
                job = pool.submit(path.parent/part["path"], language, pcm_sha256=part["pcm_sha256"], block=i>0)
                pending.append((part, job))
        while pending:
            receive()
    finally:
        # A sibling may already be using the temporary WAVs on a failed order.
        wait([job for _, job in pending])
    tool["summarize"](source, parts, False)
    if source["status"] != "complete" or not source["text"].strip():
        raise Reject(503, "incomplete_recording")
    return dict(source, resident_request_id=active[0]["request_id"]), parts


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 10

    def log_message(self, *args):
        pass

    def reply(self, status, data, row=None, fmt="json"):
        plain = isinstance(data, str)
        raw = (data if plain else json.dumps(data, ensure_ascii=False)).encode()
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", FORMATS[fmt] + "; charset=utf-8")
        if fmt not in ("json","text"):
            self.send_header("X-Timestamp-Basis", "audio_slices")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        if row:
            self.send_header("X-Request-Id", row["resident_request_id"])
            if "segments" in row:
                self.send_header("X-Segment-Count", str(row["segments"]))
                self.send_header("X-Sample-Count", str(row["samples"]))
                self.send_header("X-Flat-Samples", str(row["flat_samples"]))
            else:
                self.send_header("X-Order-Index", str(row["order_index"]))
                self.send_header("X-Order-Count", str(row["order_count"]))
        self.end_headers()
        self.wfile.write(raw)

    def reject(self, status, code, row=None):
        self.reply(status, dict(error=dict(code=code, message=code.replace("_", " "))), row)
        if status == 413:
            # A sender may still be writing. A short drain avoids losing the
            # rejection to a TCP reset without buffering the oversized upload.
            self.connection.settimeout(.25)
            end = time.monotonic() + .25
            left = int(self.headers["Content-Length"])
            while left > 0 and time.monotonic() < end:
                chunk = self.rfile.read1(min(65536, left))
                if not chunk:
                    break
                left -= len(chunk)

    def do_GET(self):
        if self.path != "/health":
            return self.reject(404, "unknown_route")
        if not self.server.available():
            return self.reject(503, "resident_stopped")
        pool = self.server.pool
        health = dict(self.server.info, status="ready", warmed=bool(pool.client.submitted),
                      batches=pool.batch_stats)
        fit = (pool.client.ready or {}).get("dhi_fit")
        if fit in ("restored","refit"):
            health["dhi_fit"] = fit
        self.reply(200, health)

    def receive(self, path):
        h = self.headers
        if self.path != "/v1/audio/transcriptions":
            raise Reject(404, "unknown_route")
        if "Origin" in h or h.get("Host") not in (f"127.0.0.1:{self.server.server_port}",
                                                f"localhost:{self.server.server_port}"):
            raise Reject(403, "local_client_only")
        if ("Transfer-Encoding" in h or len(h.get_all("Content-Length", [])) != 1
                or len(h.get_all("Content-Type", [])) != 1):
            raise Reject(400, "expected_fixed_length_upload")
        size = int(h["Content-Length"])
        if not 0 < size <= self.server.size_limit:
            raise Reject(413, "expected_upload_up_to_2_mib" if self.server.size_limit==SMALL else "upload_too_large")
        media = self.server.media
        form = fields(h, upload(self.rfile, size, path.parent), media is not None)
        pool, info = self.server.pool, self.server.info
        if form.get("model") not in (None, info["model"]):
            raise Reject(409, "model_identity_mismatch")
        language = form.get("language")
        if language is None:
            language = pool.language
        if language not in pool.prompts:
            raise Reject(400, "choose_registered_language")
        fmt = form.get("response_format", "json")
        if fmt not in FORMATS:
            raise Reject(400, "unsupported_response_format")
        return save_wave(path, form["file"], info["max_seconds"], self.server.window, media), language, fmt

    def do_POST(self):
        try:
            with TemporaryDirectory(prefix="av-upload-") as work:
                path = Path(work)/"clip.wav"
                (digest, samples, codec), language, fmt = self.receive(path)
                if digest is None:
                    row, parts = long_order(self.server, path, language)
                else:
                    parts = None
                    row = transcription(self.server, self.server.pool.submit(path, language, pcm_sha256=digest))
                if fmt in ("json","text"):
                    data = row["text"] if fmt == "text" else dict(text=row["text"])
                else:
                    if row.get("samples") != samples or row.get("error"):
                        raise Reject(503, "incomplete_recording")
                    try:
                        data = self.server.long["timed_result"](dict(row,codec=codec),parts,fmt)
                    except ValueError:
                        raise Reject(503, "invalid_caption") from None
        except Reject as exc:
            return self.reject(exc.status, exc.code, exc.row)
        except Full:
            return self.reject(429, "queue_full")
        except ValueError:
            return self.reject(400, "invalid_request")
        except (RuntimeError, OSError):
            return self.reject(503, "order_unavailable")
        self.reply(200, data, row, fmt)


class Server(ThreadingHTTPServer):
    daemon_threads = False  # Join response writers after flushing the OrderPool.
    request_queue_size = 256
    timeout = .1
    stopping = False
    media = None

    def __init__(self, port):
        self.gate = threading.Condition()
        self.producers = 0
        super().__init__(("127.0.0.1", port), Handler)

    @cached_property
    def long(self):
        return runpy.run_path(str(HERE/"long_batch.py"))

    @contextmanager
    def producing(self):
        with self.gate:
            if self.stopping:
                raise Reject(503, "resident_stopped")
            self.producers += 1
        try:
            yield
        finally:
            with self.gate:
                self.producers -= 1
                self.gate.notify_all()

    def drain(self):
        # Let admitted long uploads enqueue their tails before pool.close().
        # Waiting for their replies here would delay a partially filled batch.
        self.stopping = True
        self.socket.close()
        with self.gate:
            self.gate.wait_for(lambda: not self.producers)

    def owner_matches(self):
        # Without warmup the resident rereads the tuning directory on the
        # first order, potentially much later than the HTTP ready message.
        session = self.pool.client.session
        return session is None or (session.get("model_id") == self.info["model"]
                                   and session.get("route") == self.info["route"])

    def available(self):
        proc = self.pool.client.proc
        return (not self.stopping and self.owner_matches() and self.pool._worker.is_alive()
                and (proc is None or proc.poll() is None))

    def stop(self, *_):
        self.stopping = True


def main(argv=None):
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tuning_dir", type=Path)
    p.add_argument("--port", type=int, default=0, help="127.0.0.1 only, 0 chooses a free port")
    p.add_argument("--max-audio-seconds", type=int, help="split recordings exceeding the selected 4 or 30 s window")
    p.add_argument("--pyav", action="store_true", help="use the available PyAV decoder for additional upload formats")
    p.add_argument("--language", help="default registered language")
    p.add_argument("--warmup", help="complete a separate local order before announcing readiness")
    p.add_argument("--max-batch", type=int)
    p.add_argument("--wait-ms", type=float, default=20)
    p.add_argument("--capacity", type=int, default=256, help="pending rows before HTTP 429")
    p.add_argument("--idle-seconds", type=int, default=300)
    p.add_argument("--out", type=Path)
    p.add_argument("--max-wer-rise-pp", type=float)
    p.add_argument("--tail", choices=("auto", "exact", "reuse"), default="auto")
    p.add_argument("--dhi-teacher", type=int, choices=(2, 4, 10, 20))
    p.add_argument("--launcher", type=Path, help="local AscendVox start.sh")
    args = p.parse_args(argv)
    port = vars(args).pop("port")
    limit = vars(args).pop("max_audio_seconds")
    pyav = vars(args).pop("pyav")
    if limit is not None and limit < 1:
        p.error("expected a positive audio duration")
    if not 0 <= port <= 65535:
        p.error("expected port 0 to 65535")

    def emit(event, **data):
        print(json.dumps(dict(event=event, **data), ensure_ascii=False), flush=True)

    try:
        plan = ORDERS["selection"](args.tuning_dir.expanduser(), args.max_wer_rise_pp)
        with Server(port) as server, LocalOrders(server, args, plan) as local:
            server.window = 4 if plan.winner["route"].startswith("short-") else 30
            limit = limit or server.window
            if pyav:
                decoder = server.long["LONG"]
                version = decoder["media_backend"]().__version__
                server.media = decoder["media"]
            # Allow a stereo 48 kHz float WAV as well as compressed input.
            server.size_limit = max(SMALL, limit*(48000*2*4 if pyav else RATE*2)+(1<<20))
            signal.signal(signal.SIGINT, server.stop)
            signal.signal(signal.SIGTERM, server.stop)
            # Terminal Ctrl+C reaches the whole process group. Let the resident
            # spawned by the owner thread receive EOF after its last order.
            old = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
            try:
                pool = server.pool = ORDERS["OrderPool"](**vars(args), isolate_failures=True)
            finally:
                signal.pthread_sigmask(signal.SIG_SETMASK, old)
            with pool:
                server.info = dict(host="127.0.0.1", port=server.server_port, model=plan.expect_id,
                                   route=pool.route, languages=pool.prompts, language=pool.language,
                                   min_seconds=1, max_seconds=limit, phone_backend=Phone("pcma").backend,
                                   max_batch=pool.max_batch, wait_ms=pool.wait*1000, capacity=pool.capacity,
                                   batch_size=None if pool.route=="dhi" else plan.winner["batch_size"],
                                   min_dhi_batch=10 if pool.route=="dhi" else None,
                                   single_order=True, memory_order=True)
                if pyav:
                    server.info.update(pyav_version=version)
                if limit > server.window or pyav:
                    server.info.update(window_seconds=server.window, max_upload_bytes=server.size_limit)
                if server.available():
                    emit("ready", **server.info, warmup=pool.warmup, local_orders=True)
                while server.available():
                    for listener in select.select([server, local], [], [], .1)[0]:
                        listener.handle_request()
                server.drain()
        if not server.owner_matches():
            raise RuntimeError("resident_identity_mismatch")
        receipt = pool.client.exit
        code = receipt["exit_code"] if receipt else 0
        emit("exit", exit_code=code, receipt=receipt, batches=pool.batch_stats,
             output_dir=(pool.client.session or {}).get("output_dir"),
             **({"error": "incomplete_orders"} if code else {}))
        return code
    except (ValueError, KeyError, TypeError, RuntimeError, OSError) as exc:
        emit("exit", exit_code=2, error=str(exc))
        return 2


if __name__ == "__main__":
    sys.exit(main())
