"""Share the API's existing OrderPool with local transcribe clients on Linux.

The abstract socket disappears with its owner. Both ends check the OS user
before exchanging local paths. No file upload, service registry or port needed.
"""
from concurrent.futures import wait
from contextlib import ExitStack
import errno
import hashlib
import json
import os
from pathlib import Path
from queue import Full
import shutil
import socket
import socketserver
import struct
from tempfile import TemporaryDirectory


def address(tuning):
    path = os.fsencode(Path(tuning).expanduser().resolve())
    return b"\0ascendvox-%d-%s" % (os.geteuid(), hashlib.sha256(path).hexdigest().encode())


def peer(sock):
    pid, uid, _ = struct.unpack("iII", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
    if uid != os.geteuid():
        raise PermissionError("local order owner belongs to a different account")
    return pid


def signature(plan):
    settings = json.dumps([plan.expect_id, plan.winner], sort_keys=True).encode()
    return hashlib.sha256(settings).hexdigest()


def _file_jobs(host, base, rows):
    """Keep a ready file batch together. Preserve blocking admission for the CLI."""
    width = host.pool.max_batch
    minimum = host.info.get("min_dhi_batch") or min(width,host.info["batch_size"])
    futures = []
    for start in range(0,len(rows),width):
        group = rows[start:start+width]
        # Resolve every file before opening the batch deadline. A small tail
        # can still share the ordinary queue with other callers.
        pinned = [dict(r,path=base/r["path"]) for r in group]
        futures.extend(host.pool.submit_order(pinned,block=True,merge=len(group)<minimum))
    return futures


def _single_order(host, rows, stack):
    """Keep private WAVs alive even after a client timeout or disconnect."""
    work = None
    limit = min(host.window, host.info["max_seconds"])
    if not 1 <= len(rows) <= host.pool.max_batch:
        raise ValueError("invalid order size")
    for i,row in enumerate(rows):
        if not 16000 <= row["samples"] <= 16000*limit:
            raise ValueError("expected local single-window files")
        if "temporary_path" in row:
            source = Path(row.pop("temporary_path"))
            if (not source.is_absolute() or not source.is_file()
                    or source.stat().st_size != 44 + 2*row["samples"]):
                raise ValueError("invalid staged WAV")
            if work is None:
                work = Path(stack.enter_context(TemporaryDirectory(prefix="av-pinned-")))
            target = work/f"{i}.wav"
            try:
                os.link(source, target)
            except OSError as exc:
                if exc.errno != errno.EXDEV:
                    raise
                shutil.copyfile(source, target)
            row["path"] = str(target)
        elif not Path(row["path"]).is_absolute():
            raise ValueError("expected local single-window files")
    futures = host.pool.submit_order(rows)
    if work is not None:
        # Wait for every sibling before deleting any links, even if one fails.
        stack.callback(wait, futures)
    return futures


class _Request(socketserver.StreamRequestHandler):
    def handle(self):
        host = self.server.host
        try:
            peer(self.connection)
            self.connection.settimeout(10)
            request = json.load(self.rfile)
            if (request["selection"] != self.server.selection
                    or request["tail"] not in ("auto", self.server.tail)
                    or request["teacher"] not in (None, self.server.teacher)):
                raise ValueError("different resident settings")
            if request.get("action") == "health":
                self.wfile.write(json.dumps(dict(port=host.info["port"])).encode())
                return
            whole = "single_order" in request
            if whole:
                if request["port"] != host.info["port"]:
                    raise ValueError("different API port for this tuning directory")
                data = request["single_order"].encode()
            else:
                manifest = Path(request["order"])
                data = manifest.read_bytes()
            if hashlib.sha256(data).hexdigest() != request["sha256"]:
                raise ValueError("changed order")
            with ExitStack() as stack:
                with host.producing():
                    rows = [json.loads(row) for row in data.splitlines()]
                    if whole:
                        futures = _single_order(host, rows, stack)
                    else:
                        futures = _file_jobs(host, manifest.parent, rows)
                rows = [f.result() if whole else dict(f.result(), index=i) for i, f in enumerate(futures)]
            if not host.owner_matches():
                raise RuntimeError("resident identity changed")
            result = dict(rows=rows, model_id=host.info["model"], route=host.info["route"])
        except Full:
            result = dict(error="queue_full")
        except Exception as exc:
            result = dict(error=str(exc) or "resident unavailable")
        try:
            self.wfile.write(json.dumps(result, ensure_ascii=False).encode())
        except OSError:
            pass  # The caller disconnected. Admitted rows still drain.


class LocalOrders(socketserver.ThreadingUnixStreamServer):
    request_queue_size = 128
    timeout = 0

    def __init__(self, host, args, plan):
        self.host = host
        self.selection = signature(plan)
        self.tail = args.tail
        # A caller requesting a fresh B10 fit must not attach to a cached one.
        self.teacher = args.dhi_teacher if plan.dhi_fit is not None else args.dhi_teacher or 10
        super().__init__(address(args.tuning_dir), _Request)


class SharedSession:
    """Submit entire staged manifests to one owner. Never resubmit on a lost reply."""
    exit = None
    submitted = 0
    session = None

    def __init__(self, tuning, plan, out, tail, teacher):
        self.address = address(tuning)
        self.out = out
        self.options = dict(selection=signature(plan), tail=tail, teacher=teacher)
        self.sock = self.connect()

    def connect(self):
        sock = socket.socket(socket.AF_UNIX)
        try:
            sock.connect(self.address)
            pid = peer(sock)
            if self.submitted and pid != self.owner:
                raise RuntimeError("local order owner changed")
            self.owner = pid
            return sock
        except Exception:
            sock.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.sock.close()

    def _request(self, **fields):
        with (self.connect() if self.submitted else self.sock) as sock:
            sock.sendall(json.dumps(dict(self.options, **fields)).encode())
            sock.shutdown(socket.SHUT_WR)
            with sock.makefile("rb") as reply:
                data = json.load(reply)
        if "error" in data:
            raise RuntimeError(data["error"])
        return data

    def deliver(self, manifest):
        pin = hashlib.sha256(manifest.read_bytes()).hexdigest()
        data = self._request(order=str(manifest), sha256=pin)
        rows = data.pop("rows")
        self.session = data
        self.out.mkdir(mode=0o700, exist_ok=True)
        target = self.out / f"{self.submitted:03d}.jsonl"
        with target.open("x", encoding="utf-8") as dest:
            for row in rows:
                dest.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.submitted += 1
        state = "incomplete" if any(r.get("transcription_error") for r in rows) else "complete"
        return dict(manifest_sha256=pin, output=str(target), count=len(rows), state=state)

    def single_order(self, rows, port, timeout):
        """Inline the pinned manifest, never the audio. Older owners must not split it."""
        self.sock.settimeout(timeout)
        data = "\n".join(map(json.dumps, rows))
        try:
            return self._request(single_order=data, port=port, sha256=hashlib.sha256(data.encode()).hexdigest())
        except RuntimeError as exc:
            if str(exc) == "'order'":
                raise RuntimeError("this API does not support single orders") from exc
            if str(exc) == "queue_full":
                raise Full("queue_full") from exc
            raise


def attach(tuning, plan, out, tail, teacher):
    try:
        return SharedSession(tuning, plan, out, tail, teacher)
    except ConnectionRefusedError:
        return None


def api_port(tuning, plan, timeout, port=None):
    """Never start another owner on a discovery error or an older protocol."""
    session = attach(tuning, plan, None, "auto", None)
    if session is None:
        return port
    with session:
        session.sock.settimeout(timeout)
        try:
            found = session._request(action="health")["port"]
        except RuntimeError as exc:
            if str(exc) == "'order'":  # Earlier versions require a manifest.
                if port is not None:
                    return port
                raise RuntimeError("this API needs an explicit port= from its ready event") from exc
            raise
        if port is not None and port != found:
            raise RuntimeError("different API port for this tuning directory")
        return found
