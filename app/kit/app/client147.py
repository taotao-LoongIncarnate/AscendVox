"""Serial HTTP/1.1 PCM client for Python 3.11+. One GET and one POST per item, no retries."""
import argparse
import hashlib
import http.client
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import sys
import time
import wave

ID = re.compile(r"[A-Za-z0-9._-]{1,96}")
LANG = re.compile(r"[a-z]{2,3}")
HASH = re.compile(r"[0-9A-Fa-f]{64}")
TIMES = ("queue", "backend", "server")
SERVER_FAILURE, CLIENT_FAILURE = 3, 4


def require(test, message):
    if not test:
        raise ValueError(message)


def object_from_json(data):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate JSON key")
        return obj

    def no_constant(_):
        raise ValueError("invalid JSON number")

    result = json.loads(data, object_pairs_hook=unique, parse_constant=no_constant)
    require(isinstance(result, dict), "expected a JSON object")
    return result


def line(row):
    return (json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")


def pcm(path):
    suffix = path.suffix.lower()
    if suffix == ".wav":
        with wave.open(str(path), "rb") as wav:
            require((wav.getnchannels(), wav.getframerate(), wav.getsampwidth(), wav.getcomptype()) ==
                    (1, 16000, 2, "NONE"), "expected mono 16 kHz PCM16 WAV")
            n = wav.getnframes()
            data = wav.readframes(n + 1)
            require(len(data) == 2 * n, "truncated or unaligned WAV")
            # wave.readframes returns native-order samples on big-endian hosts.
            if sys.byteorder != "little":
                from array import array
                samples = array("h", data)
                samples.byteswap()
                data = samples.tobytes()
    elif suffix == ".pcm":
        data = path.read_bytes()
    else:
        raise ValueError("expected .wav or .pcm")
    require(data and len(data) % 2 == 0, "empty or unaligned PCM16")
    return data


def check_digest(value, actual):
    require(isinstance(value, str) and HASH.fullmatch(value) and actual == value.lower(), "pcm_sha256 mismatch")


def inputs(path):
    records, seen = [], set()
    with path.open("r", encoding="utf-8") as f:
        for n, text in enumerate(f, 1):
            try:
                obj = object_from_json(text)
                rid, lang, name = (obj.get(k) for k in ("request_id", "language", "path"))
                require(isinstance(rid, str) and ID.fullmatch(rid) and rid not in seen, "invalid or duplicate request_id")
                require(isinstance(lang, str) and LANG.fullmatch(lang), "invalid language")
                require(isinstance(name, str) and name and not Path(name).anchor and not PureWindowsPath(name).anchor,
                        "expected a path relative to the manifest")
                audio = path.parent / name
                require(audio.is_file(), "audio file not found")
                sha = hashlib.sha256(pcm(audio)).hexdigest()
                provided = obj.get("pcm_sha256")
                if provided is not None and provided != "":
                    check_digest(provided, sha)
                records.append((audio, dict(request_id=rid, language=lang, pcm_sha256=sha)))
                seen.add(rid)
            except (ValueError, wave.Error, EOFError, OSError, RecursionError) as exc:
                raise ValueError(f"manifest line {n}: {type(exc).__name__} {exc}") from exc
    require(records, "empty manifest")
    return records


def timing_value(x):
    return type(x) in (float, int) and x >= 0 and math.isfinite(x)


def response(data, status, item, expect_mode):
    obj = object_from_json(data.decode("utf-8"))
    require("http_status" not in obj and "client_ms" not in obj, "client field supplied by server")
    for k in ("request_id", "language"):
        require(obj.get(k) == item[k], k + " mismatch")
    if "pcm_sha256" in obj:
        check_digest(obj["pcm_sha256"], item["pcm_sha256"])
    mode = obj.get("mode")
    require(isinstance(mode, str) and mode and (expect_mode is None or mode == expect_mode), "mode mismatch")
    ok = status == 200
    require(ok or 400 <= status <= 599, "unexpected HTTP status")
    require(obj.get("ok") is ok, "ok/status mismatch")
    require("error" in obj, "missing error")
    if ok:
        require(obj["error"] is None, "error on successful response")
    else:
        require(isinstance(obj["error"], str) and obj["error"] and ((obj["error"] == "no_eos") == (status == 422)),
                "error/status mismatch")
    if not ok:
        obj.setdefault("tokens", [])
        obj.setdefault("text", "")
        obj.setdefault("eos", False)
    if not ok and status != 422:
        obj.setdefault("timing_ms", dict.fromkeys(TIMES))
    require(obj.get("eos") is ok and isinstance(obj.get("text"), str), "invalid eos/text")
    tokens = obj.get("tokens")
    require(isinstance(tokens, list) and all(type(t) is int and t >= 0 for t in tokens), "invalid tokens")
    tm = obj.get("timing_ms")
    require(isinstance(tm, dict) and all(k in tm and (timing_value(tm[k]) or
            (not ok and status != 422 and tm[k] is None)) for k in TIMES), "invalid timing_ms")
    obj["pcm_sha256"] = item["pcm_sha256"]
    line(obj)  # Detect unpaired surrogates or invalid numbers before writing any bytes.
    return obj


class Connection(http.client.HTTPConnection):
    """HTTPConnection normally auto-connects on the next send after peer close."""
    auto_open = False
    original = None

    def connect(self):
        require(self.original is None, "reconnection forbidden")
        super().connect()
        self.original = self.sock

    def active(self):
        return self.sock is not None and self.sock is self.original and self.sock.fileno() >= 0

    def exchange(self, method, path, body=None, headers=None):
        self.status, self.elapsed = None, 0.0
        require(self.active(), "persistent connection lost")
        start = time.perf_counter_ns()
        try:
            self.request(method, path, body=body, headers=headers or {})
            with self.getresponse() as res:
                self.status = res.status
                require(res.version == 11, "HTTP/1.1 required")
                lengths = res.headers.get_all("Content-Length", [])
                enc = res.headers.get_all("Transfer-Encoding", [])
                require((not enc and len(lengths) == 1 and re.fullmatch("[0-9]+", lengths[0]))
                        or (not lengths and len(enc) == 1 and res.chunked), "invalid response framing")
                data = res.read()
                self.elapsed = (time.perf_counter_ns() - start) / 1e6
                if lengths:
                    require(len(data) == int(lengths[0]), "short response")
                return data
        finally:
            if not self.elapsed:
                self.elapsed = (time.perf_counter_ns() - start) / 1e6


def failed(item, mode, reason, status=None, elapsed=0.0):
    return dict(item, mode=mode, ok=False, eos=False, text="", tokens=[], error=reason, timing_ms=dict.fromkeys(TIMES),
                http_status=status, client_ms=elapsed)


FAILURES = (ValueError, OSError, EOFError, http.client.HTTPException, wave.Error, RecursionError, OverflowError)


def report(where, exc):
    print(f"client147 {where}: {type(exc).__name__}: {exc}", file=sys.stderr)


def predict(records, out, port, timeout, mode):
    conn = Connection("127.0.0.1", port=port, timeout=timeout)
    try:
        try:
            conn.connect()
            raw = conn.exchange("GET", "/healthz", headers={"Connection": "keep-alive"})
            require(conn.status == 200, f"health HTTP {conn.status}")
            health = object_from_json(raw.decode("utf-8"))
            require(health.get("ok", True) is True and health.get("ready", True) is True and conn.active(),
                    "health or keep-alive failed")
            if "mode" in health:
                require(isinstance(health["mode"], str) and health["mode"] and
                        (mode is None or health["mode"] == mode), "health mode mismatch")
                mode = health["mode"]
        except FAILURES as exc:
            report("health", exc)
            for _, item in records:
                out.write(line(failed(item, mode, "client_health_failed")))
            return CLIENT_FAILURE

        rc = 0
        for i, (path, item) in enumerate(records):
            rid = item["request_id"]
            if rc == CLIENT_FAILURE:
                row = failed(item, mode, "client_not_sent")
            else:
                stage = "input"
                try:
                    body = pcm(path)
                    check_digest(item["pcm_sha256"], hashlib.sha256(body).hexdigest())
                    headers = {"Content-Type": "application/octet-stream", "Content-Length": str(len(body)),
                               "X-Request-Id": rid, "X-Language": item["language"], "Connection": "keep-alive"}
                    stage = "transport"
                    raw = conn.exchange("POST", "/v1/transcribe", body, headers)
                    stage = "protocol"
                    row = response(raw, conn.status, item, mode)
                    row.update(http_status=conn.status, client_ms=conn.elapsed)
                    if not row["ok"]:
                        print(f"client147 {rid}: HTTP {conn.status} {row['error']}", file=sys.stderr)
                        rc = SERVER_FAILURE
                    if not conn.active() and i + 1 < len(records):
                        print(f"client147 {rid}: peer closed before end of round", file=sys.stderr)
                        rc = CLIENT_FAILURE
                except FAILURES as exc:
                    report(f"{rid} {stage}", exc)
                    code = "client_timeout" if stage == "transport" and isinstance(exc, TimeoutError) else "client_" + stage + "_failed"
                    row = failed(item, mode, code,
                                 None if stage == "input" else conn.status,
                                 0.0 if stage == "input" else conn.elapsed)
                    rc = CLIENT_FAILURE
            out.write(line(row))
            out.flush()
        return rc
    finally:
        conn.close()


def run(manifest, output, *, port, timeout=120.0, expect_mode=None):
    """Return 0, 3 (service error), or 4 (invalid run). Setup and write failures raise."""
    require(type(port) is int and 0 < port < 65536 and timing_value(timeout) and timeout > 0, "invalid port/timeout")
    require(expect_mode is None or (isinstance(expect_mode, str) and expect_mode), "invalid expected mode")
    output = Path(output)
    sidecar = Path(str(output) + ".manifest.jsonl")
    for p in (output, sidecar):
        if os.path.lexists(p):
            raise FileExistsError(f"refuse existing result: {p}")
    records = inputs(Path(manifest))
    with sidecar.open("xb") as index:
        for _, item in records:
            index.write(line(item))
    with output.open("xb") as out:
        return predict(records, out, port, timeout, expect_mode)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--timeout", type=float, default=120.0, help="per-socket timeout in seconds")
    ap.add_argument("--expect-mode")
    args = ap.parse_args(argv)
    try:
        return run(**vars(args))
    except (ValueError, OSError, OverflowError) as exc:
        report("setup/output", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
