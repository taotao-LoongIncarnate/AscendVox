"""DirectKit eager client. One socket per session. Send prefixes or feed new PCM frames."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing, contextmanager, nullcontext
from hashlib import sha256
import http.client
import json
from pathlib import Path
import re
import secrets
import subprocess
import sys
import threading
import wave


class ClientError(RuntimeError):
    def __init__(self, code, status=None):
        super().__init__(code)
        self.code, self.status = code, status


def require(condition, code):
    if not condition:
        raise ClientError(code)


def exchange(conn, method, path, body=None, headers=None):
    try:
        conn.request(method, path, body=body, headers=headers or {})
        with conn.getresponse() as response:
            if response.status == 503 and response.length == 0:
                raise ClientError("connection_limit", 503)
            require(len(response.headers.get_all("Content-Length", [])) == 1
                    and not response.headers.get_all("Transfer-Encoding")
                    and response.length is not None and 0 < response.length <= 1 << 20, "bad_framing")
            reply = json.loads(response.read())
            require(isinstance(reply, dict), "invalid_reply")
            return response.status, reply
    except (OSError, http.client.HTTPException) as exc:
        raise ClientError("transport_error") from exc
    except (ValueError, RecursionError) as exc:
        raise ClientError("invalid_reply") from exc


def check_pcm(pcm):
    require(isinstance(pcm, bytes) and 32000 <= len(pcm) <= 128000 and len(pcm) % 2 == 0,
            "expected_1_to_4_seconds_pcm16")


class Session:
    """One speaker. Calls take complete prefixes, never just the newest samples."""

    def __init__(self, conn, ready, language, listener):
        self.conn, self.language, self.listener = conn, language, listener
        self.model_id = ready["model"]
        self.lock = threading.Lock()
        self.max_tokens = ready["execution_plan"]["max_tokens"]
        self.preview_boost_ms = ready["execution_plan"].get("preview_boost_ms", 0)
        self.vocab = ready["bound_model"]["projection"]
        status, info = exchange(conn, "GET", "/healthz")
        limit = 64000 if "short_window" in ready["execution_plan"] else 480000
        require(status == 200 and conn.sock is not None and info.get("ready") is True
                and info.get("mode") == "eager" and info.get("lane") == "shared"
                and info.get("pid") == ready["pid"] and info.get("languages") == ready["languages"]
                and info.get("max_samples") == limit, "owner_changed")
        conn.auto_open = False  # Never silently reconnect to a different process.

    def utterance(self):
        """Start a 1–4 s utterance with client-side buffering and one-second previews."""
        return Utterance(self)

    def send(self, pcm, *, final=True, first_preview=False):
        """Return replacement preview text or final text. The caller owns the utterance boundary."""
        check_pcm(pcm)
        require(type(final) is bool, "invalid_final")
        require(type(first_preview) is bool and not (final and first_preview), "invalid_first_preview")
        rid = secrets.token_hex(16)
        headers = {"Content-Type": "application/octet-stream", "X-Request-Id": rid, "X-Language": self.language,
                   "X-Model-Id": self.model_id}
        if first_preview and self.preview_boost_ms:
            headers["X-First-Preview"] = "1"
        with self.lock:
            status, data = exchange(self.conn, "POST", "/v1/transcribe", pcm, headers)
        if status == 409 and data.get("error") == "model_identity_mismatch":
            raise ClientError("model_identity_mismatch", status)
        require(data.get("model_id") == self.model_id, "model_identity_mismatch")
        require(data.get("request_id") == rid and data.get("language") == self.language
                and data.get("mode") == "eager" and data.get("pcm_sha256") == sha256(pcm).hexdigest(),
                "reply_mismatch")
        if status != 200:
            errors = {409: "duplicate_active_id", 422: "no_eos", 429: "queue_full",
                      500: "backend_failure", 503: "not_ready", 504: "queue_timeout"}
            code = errors.get(status, "http_error")
            if status == 503 and data.get("error") == "owner_failed":
                code = "owner_failed"
            require(data.get("ok") is False and data.get("eos") is False, "invalid_error_reply")
            if status in (422, 429):
                require(data.get("error") == code, "invalid_error_reply")
            raise ClientError(code, status)
        text, tokens = data.get("text"), data.get("tokens")
        require(data.get("ok") is True and data.get("eos") is True and data.get("error") is None
                and isinstance(text, str) and isinstance(tokens, list) and len(tokens) <= self.max_tokens
                and all(type(t) is int and 0 <= t < self.vocab for t in tokens), "invalid_result")
        require(not text.strip() or tokens, "invalid_result")
        if final and not text.strip():
            raise ClientError("empty_final", 200)
        return text


class Utterance:
    """One ordered producer. Only new samples belong in feed(); the server sees complete prefixes."""

    def __init__(self, session):
        self._session = session
        self._pcm = bytearray()
        self._cut = 32000
        self._closed = False

    def cancel(self):
        """Discard locally buffered samples without sending a final."""
        self._closed = True
        self._pcm.clear()

    def feed(self, chunk, *, final=False):
        """Return None while buffering, otherwise a replacement preview or the requested final."""
        require(not self._closed, "utterance_closed")
        require(type(final) is bool, "invalid_final")
        require(isinstance(chunk, bytes) and len(chunk) % 2 == 0
                and (final or 0 < len(chunk) <= 32000), "invalid_pcm_frame")
        size = len(self._pcm) + len(chunk)
        require(size <= 128000 and (not final or size >= 32000), "expected_1_to_4_seconds_pcm16")
        self._pcm.extend(chunk)
        if final:
            pcm = bytes(self._pcm)
            self.cancel()
            return self._session.send(pcm)
        if size < self._cut or self._cut >= 128000:
            return None
        cut = self._cut
        self._cut += 32000
        try:
            return self._session.send(bytes(memoryview(self._pcm)[:cut]), final=False,
                                      first_preview=cut == 32000)
        except ClientError as exc:
            if exc.code != "no_eos":
                self.cancel()
            raise


class ShortPool:
    """Discover one or two local workers from a trusted DirectKit status call."""

    def __init__(self, start, expect_id, *, timeout=35, connections_per_port=64):
        require(re.fullmatch(r"(?:wsp|lv3)-[a-f0-9]{64}", expect_id), "invalid_model_id")
        call = subprocess.run(["bash", str(Path(start).resolve(strict=True)), "status"],
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, check=True, timeout=60)
        status = json.loads(call.stdout)
        require(status["ok"] is True and status["state"] == "ready"
                and status["model_id"] == expect_id, "check_service_and_model")
        self.ports = status["ports"]
        workers = status.get("workers", 1)
        runs = status["runs"] if workers == 2 else [status["run"]]
        require(workers in (1, 2) and len(runs) == workers and
                len(self.ports) == len(set(self.ports)) == 2 * workers
                and all(type(p) is int and 0 < p < 65536 for p in self.ports), "invalid_listeners")
        self.owners = []
        boost = status.get("preview_boost_ms", 0)
        require(type(boost) is int and 0 <= boost <= 24, "invalid_preview_priority")
        for i, run in enumerate(runs):
            ready = json.loads((Path(run) / "ready.json").read_bytes())
            require(ready["model"] == expect_id and ready["mode"] == "eager"
                    and ready["ports"] == self.ports[2*i:2*i+2]
                    and ready["execution_plan"].get("preview_boost_ms", 0) == boost, "owner_changed")
            self.owners.append(ready)
        require(type(connections_per_port) is int and connections_per_port in (64, 128, 192, 256), "invalid_connection_limit")
        if connections_per_port > 64:
            require(workers == 2 and status.get("short_window") is True and status.get("connections_per_port") == connections_per_port
                    and status.get("wide_listener_limit") == connections_per_port + 4
                    and all(o.get("wide_listener_limit") == connections_per_port + 4 and "short_window" in o["execution_plan"]
                            for o in self.owners), f"need_two_short_workers_with_{connections_per_port}_connections_per_port")
        self.connections_per_port = connections_per_port
        self.timeout = timeout
        self.lock = threading.Lock()
        self.active = [0] * len(self.ports)
        self.uses = [0] * len(self.ports)

    @contextmanager
    def session(self, language):
        """Reserve the least active worker, then a listener, until context exit."""
        require(isinstance(language, str) and re.fullmatch("[a-z]{2,3}", language)
                and language in self.owners[0]["languages"], "unsupported_language")

        def load(i):
            return self.active[i] + self.active[i ^ 1], self.active[i], self.uses[i]

        with self.lock:
            index = min(range(len(self.ports)), key=load)
            require(self.active[index] < self.connections_per_port, "local_session_limit")
            self.active[index] += 1
            self.uses[index] += 1
        try:
            with closing(http.client.HTTPConnection("127.0.0.1", self.ports[index], timeout=self.timeout)) as conn:
                yield Session(conn, self.owners[index//2], language, index)
        finally:
            with self.lock:
                self.active[index] -= 1


def read_pcm(path):
    if path.suffix.lower() == ".wav":
        with wave.open(str(path), "rb") as f:
            require((f.getnchannels(), f.getframerate(), f.getsampwidth(), f.getcomptype()) == (1, 16000, 2, "NONE")
                    and 16000 <= f.getnframes() <= 64000, "invalid_wav")
            pcm = f.readframes(f.getnframes())
            require(len(pcm) == 2 * f.getnframes(), "truncated_wav")
    else:
        require(path.suffix.lower() == ".pcm", "expected_wav_or_pcm")
        with path.open("rb") as f:
            pcm = f.read(128001)
    check_pcm(pcm)
    return pcm


def run_manifest(pool, lines, base, args):
    output = threading.Lock()
    failed = threading.Event()

    def process(number, raw):
        fields = dict(line=number)

        def publish(**result):
            if not result["ok"]:
                failed.set()
            with output:
                print(json.dumps(dict(fields, **result), ensure_ascii=False), flush=True)

        try:
            row = json.loads(raw)
            rid, lang = row["request_id"], row["language"]
            require(isinstance(rid, str) and re.fullmatch("[A-Za-z0-9._-]{1,96}", rid), "invalid_request_id")
            fields.update(request_id=rid)
            pcm = read_pcm(base / row["path"])
            if "pcm_sha256" in row:
                require(row["pcm_sha256"] == sha256(pcm).hexdigest(), "pcm_mismatch")
            n, commit = len(pcm)//2, row.get("final", True)
            require(type(commit) is bool, "invalid_final")
            cuts = range(16000, n-3200, 16000) if args.preview and commit else ()
            with pool.session(lang) as session:
                fields.update(listener=session.listener, language=lang)
                for idx, samples in enumerate((*cuts, n)):
                    final = commit and samples == n
                    fields.update(samples=samples, final=final)
                    try:
                        text = session.send(pcm[:2*samples], final=final,
                                            first_preview=idx == 0 and commit and not final)
                    except ClientError as exc:
                        if exc.code == "no_eos" and samples < n:
                            publish(ok=False, done=False, error=exc.code, status=exc.status)
                            continue
                        raise
                    publish(ok=True, done=samples == n, status=200, has_text=bool(text.strip()),
                            **({"text": text} if args.show_text else {}))
        except ClientError as exc:
            publish(ok=False, done=True, error=exc.code, status=exc.status)
        except (KeyError, OSError, TypeError, ValueError, RecursionError, wave.Error, EOFError):
            publish(ok=False, done=True, error="invalid_input")

    # Workers flush each event while stdin may still be open. Never queue the entire manifest.
    pending = set()
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        for number, raw in enumerate(lines, 1):
            if len(pending) == args.jobs:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for job in done:
                    job.result()
            pending.add(executor.submit(process, number, raw))
        require(pending, "empty_manifest")
        for job in pending:
            job.result()
    return int(failed.is_set())


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--start", type=Path, default=Path(__file__).resolve().parents[1] / "start.sh",
                        help="trusted DirectKit start.sh used only for status")
    parser.add_argument("--expect-id", required=True, help="full model ID from registration")
    parser.add_argument("--manifest", default="-", help="JSONL path or - for stdin")
    parser.add_argument("--connections-per-port", type=int, choices=(64, 128, 192, 256), default=64,
                        help="128/192/256 require two short-window workers with the same setting")
    parser.add_argument("--jobs", type=int, default=1, help="maximum active utterances")
    parser.add_argument("--preview", action="store_true", help="also submit complete prefixes at one-second steps")
    parser.add_argument("--show-text", action="store_true", help="print recognized text on local stdout")
    args = parser.parse_args()
    try:
        pool = ShortPool(args.start, args.expect_id, connections_per_port=args.connections_per_port)
        maximum = pool.connections_per_port * len(pool.ports)
        if not 1 <= args.jobs <= maximum:
            parser.error(f"choose 1 to {maximum} jobs")
        if args.connections_per_port > 128:
            import os
            import resource
            soft = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
            if soft != resource.RLIM_INFINITY and args.jobs + len(os.listdir("/proc/self/fd")) + 8 > soft:
                parser.error("insufficient file descriptors for --jobs, use fewer jobs or split the input across clients")
        path = Path(args.manifest) if args.manifest != "-" else None
        with (path.open("rb") if path else nullcontext(sys.stdin.buffer)) as lines:
            return run_manifest(pool, lines, path.parent if path else Path.cwd(), args)
    except ClientError as exc:
        parser.exit(2, exc.code + "\n")
    except (KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError):
        parser.exit(2, "Check the trusted DirectKit launcher, service status and manifest path.\n")


if __name__ == "__main__":
    raise SystemExit(main())
