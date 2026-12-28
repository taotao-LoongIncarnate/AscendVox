"""Private two-owner short-window supervisor for a single verified RC3 container."""
from contextlib import contextmanager
from copy import copy
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import runpy
import signal
import stat
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace as NS

APP = Path("/opt/whisper/app")
STATE = Path("/state")
DATA = Path("/data")
AVCTL_SHA = "5254387ae4ca53999183e2ffdd207be9fff60e059cea64b4fe72dc8c1aea15f2"
REPLAY = ("replay_online.py", "replay_whisper_prefix.py", "audit_whisper_prefix.py")
OWNERS = ("live", "live-2")
EXPORTS = {
    "serve": ("ready.json", "exit.json", "live.log", "live-2.log"),
    "screen": ("batch/summary.json", "batch/outputs/000.jsonl"),
    "benchmark": ("benchmark.json", "audit.json", "batch/summary.json", "live/ready.json",
                  "live-2/ready.json", "live/exit.json", "live-2/exit.json", "replay/plan.json",
                  "replay/summary.json", "replay/events.jsonl"),
}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    need(path.resolve(strict=True) == path and path.is_file() and path.stat().st_size <= 32 << 20,
         "Expected a local receipt")
    return json.loads(path.read_bytes())


def verified(path, pin):
    need(path.resolve(strict=True) == path and path.is_file() and path.stat().st_size <= 4 << 20,
         "Expected a private control file")
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == pin, "Changed control file")
    return raw


@contextmanager
def host_output(path):
    """Write only to the original private file provided by the host."""
    need(path.parent.resolve(strict=True) == path.parent, "Unexpected export path")
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "wb") as out:
        st = os.fstat(out.fileno())
        need(stat.S_ISREG(st.st_mode) and stat.S_IMODE(st.st_mode) == 0o600 and st.st_nlink == 1
             and st.st_size == 0 and st.st_uid == path.parent.stat().st_uid, "Invalid host export slot")
        yield out


def slot(path, source):
    h = sha256()
    with host_output(path) as out:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            out.write(chunk)
            h.update(chunk)
    return h.hexdigest()


def publish(path, info):
    return slot(path, BytesIO((json.dumps(info, allow_nan=False) + "\n").encode()))


def config(pin):
    job = json.loads(verified(DATA / "job.json", pin))
    need(job["action"] in EXPORTS and re.fullmatch("[a-f0-9]{24}", job["nonce"])
         and re.fullmatch("(wsp|lv3)-[a-f0-9]{64}", job["model_id"])
         and re.fullmatch("[a-f0-9]{64}", job["weights_sha256"]), "Unexpected job identity")
    verified(APP / "SHA256SUMS", job["inventory"])
    verified(DATA / "docker_short_worker.py", job["worker_sha256"])
    verified(DATA / "avctl.py", AVCTL_SHA)
    a = NS(**job)
    a.workers, a.short_window = 2, True
    a.short_profile = DATA / "short-profile.json" if a.short_profile_sha256 else None
    a.model = STATE / "models" / a.model_id
    a.export = STATE / ("export-" + a.nonce)
    need(a.export.resolve(strict=True) == a.export and a.export.is_dir(), "Unexpected export folder")
    a.ctl = NS(**runpy.run_path(str(DATA / "avctl.py")))
    a.flags = a.ctl.short_flags(a, a.model)
    a.env = dict(os.environ, ASCENDVOX_EAGER_FRONTEND="npu-dft", OMP_NUM_THREADS="1",
                 OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    a.env.pop("ASCENDVOX_DUAL_SHORT_CONNECTIONS", None)
    return a


def common(a, mode, width):
    return [mode, "--registered", str(a.model), "--expect-id", a.model_id, "--device", "910B3",
            "--engine", "eager", "--batch-size", str(width), *a.flags]


def offline(a, root):
    """Use the original reader, short-window flags and graph work checks."""
    pinned = root / "pinned.jsonl"
    signed = a.ctl.bind_order(APP, DATA / "order-0.jsonl", pinned, short_languages=a.ctl.short_languages(a.model))
    width = 1 if a.action == "benchmark" else min(a.batch_size, len(signed))
    folder = root / "batch"
    a.ctl.command(sys.executable, APP, a.env, root, "serial",
                  [*common(a, "offline", width), "--manifest", pinned, "--run", folder],
                  json_output=False, timeout=None)
    a.ctl.confirm_batch(folder, a.model_id, "npu-dft", None, signed, short_window=True,
                        short_profile_sha256=a.short_profile_sha256, short_batch_size=width,
                        short_repeat_guard=a.short_repeat_guard, short_frames=a.short_frames)
    need(load(folder / "summary.json")["execution_plan"]["weights_sha256"] == a.weights_sha256,
         "The reference used different weights")
    if a.action == "benchmark":
        return a.ctl.benchmark_inputs(pinned, signed, DATA / "labels.jsonl")


def online(a, ports, live):
    return [sys.executable, "-Bu", str(APP / "asr.py"), *common(a, "online", a.batch_size),
            "--queue-capacity", str(a.queue_capacity), "--batch-wait-ms", str(a.batch_wait_ms),
            "--warmup", "--ports", *map(str, ports), "--run", str(live),
            *(["--early-eos", a.early_eos] if a.early_eos else [])]


def verify_owner(a, child, live, ports):
    ready = a.ctl.read(live / "ready.json")
    plan = ready["execution_plan"]
    need(child.poll() is None and ready["pid"] == child.pid and ready["mode"] == "eager"
         and ready["model"] == plan["model_id"] == a.model_id and plan["device"] == "910B3"
         and plan["weights_sha256"] == a.weights_sha256 and plan["engine"] == "eager"
         and ready["bound_model"]["device"] == "npu", "Unexpected online owner")
    requested = copy(a)
    requested.ports = ports
    a.ctl.confirm_launch(requested, ready)
    subprocess.run([sys.executable, "-IBS", APP / "service_health.py", live / "ready.json"],
                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, check=True, timeout=10)
    return ready


def drain(children):
    """Drain only this invocation's own two processes, even if one failed."""
    for child, live, _ in children:
        if child.poll() is None:
            if (live / "ready.json").is_file():
                marker = live / "STOP"
                if not marker.exists():
                    marker.touch(mode=0o600, exist_ok=False)
            else:
                child.terminate()
    deadline = time.monotonic() + 180
    clean = len(children) == 2
    for child, live, _ in children:
        code = child.wait(timeout=max(0.01, deadline - time.monotonic()))
        if code or not (live / "exit.json").is_file():
            clean = False
            continue
        final, ready = load(live / "exit.json"), load(live / "ready.json")
        clean &= final["stopped_cleanly"] is True and final["pid"] == child.pid and all(
            final[k] == ready[k] for k in ("ports", "model", "pid", "ready_ns", "execution_plan"))
    need(clean, "Both owners must confirm a clean drain")


@contextmanager
def pair(a, root):
    children = []
    env = a.env
    if a.connections_per_port > 64:
        env = dict(env, ASCENDVOX_DUAL_SHORT_CONNECTIONS=str(a.connections_per_port))
    try:
        for i, name in enumerate(OWNERS):
            live, ports = root / name, a.ports[2*i:2*i+2]
            log = name + ".log"
            with (host_output(a.export / log) if a.action == "serve" else (root / log).open("xb")) as stream:
                child = subprocess.Popen(online(a, ports, live), cwd=root, env=env, stdin=subprocess.DEVNULL,
                                         stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            children.append((child, live, ports))
        end = time.monotonic() + 1200
        while not all((live / "ready.json").is_file() for _, live, _ in children):
            need(time.monotonic() < end and all(p.poll() is None for p, _, _ in children)
                 and not (a.export / "DRAIN").exists(), "Service startup cancelled or owner unavailable")
            time.sleep(0.25)
        left, right = [verify_owner(a, *owner) for owner in children]
        ports = left["ports"] + right["ports"]
        need(len(set(ports)) == 4 and left["pid"] != right["pid"]
             and left["bound_model"]["probe_sha256"] == right["bound_model"]["probe_sha256"]
             and all(left[k] == right[k] for k in ("languages", "execution_plan", "batch_size",
                                                     "queue_capacity", "batch_wait_ms")),
             "Two independent owners with identical plans are required")
        yield children, ports
    finally:
        if children:
            drain(children)


def benchmark(a, root, labels):
    """Run the exact shipped replay and audit against the app directory in this image."""
    view = root / "validation"
    (view / "tools").mkdir(parents=True)
    (view / "app").symlink_to(APP, target_is_directory=True)
    for name in REPLAY:
        (view / "tools" / name).write_bytes(verified(DATA / name, a.replay_sha256[name]))
    dest = root / "replay"
    a.replay_driver = a.ctl.short_driver(a)
    args = [sys.executable, "-IBS", view / "tools/replay_whisper_prefix.py", "--driver", a.replay_driver,
            "--expect-id", a.model_id, "--manifest", root / "pinned.jsonl", "--reference", root / "batch",
            "--output", dest, "--lanes", str(a.lanes), "--seconds", str(a.seconds), "--seed", str(a.seed),
            "--stop", "--labels", DATA / "labels.jsonl", "--connections-per-port", str(a.connections_per_port)]
    for name in OWNERS:
        args.extend(["--owner", root / name])
    with pair(a, root):
        proc = subprocess.run(args, cwd=root, env=a.env, stdin=subprocess.DEVNULL)
        need(proc.returncode in (0, 1), "The replay could not be verified")
    with (root / "audit.json").open("xb") as out:
        subprocess.run([sys.executable, "-IBS", view / "tools/audit_whisper_prefix.py", dest],
                       cwd=root, env=a.env, stdin=subprocess.DEVNULL, stdout=out, check=True)
    a.ctl.bench_result(root, a.model_id, a, labels, proc.returncode)


def serve(a):
    root = STATE / ("service-" + a.nonce)
    root.mkdir(mode=0o700)
    identity = dict(nonce=a.nonce, model_id=a.model_id, weights_sha256=a.weights_sha256)
    clean = False
    try:
        with pair(a, root) as (children, ports):
            publish(a.export / "ready.json", dict(identity, ports=ports, workers=2))
            request = a.export / "DRAIN"
            while not request.exists():
                need(all(p.poll() is None for p, _, _ in children), "Service owner exited")
                time.sleep(0.25)
            need(not request.is_symlink() and request.read_text() == a.nonce, "Invalid drain request")
        clean = True
    finally:
        publish(a.export / "exit.json", dict(identity, stopped_cleanly=clean))


def main(pin):
    os.umask(0o077)
    a = config(pin)
    if a.action == "serve":
        serve(a)
        return
    with tempfile.TemporaryDirectory(dir=STATE) as directory:
        root = Path(directory)
        try:
            labels = offline(a, root)
            if a.action == "benchmark":
                benchmark(a, root, labels)
        except Exception:
            # These go to the private trial log. Keep only a bounded tail of each diagnostic.
            for name in ("serial.err", "live.log", "live-2.log"):
                f = root / name
                if f.is_file() and not f.is_symlink():
                    with f.open("rb") as src:
                        src.seek(max(0, f.stat().st_size - 16384))
                        sys.stderr.buffer.write(src.read())
            raise
        pins = {}
        for name in EXPORTS[a.action]:
            path = root / name
            need(path.resolve(strict=True) == path and path.is_file(), "Unexpected export file")
            with path.open("rb") as source:
                pins[name] = slot(a.export / name, source)
    print(json.dumps(dict(short_export=a.nonce, model_id=a.model_id, files=pins)))


if __name__ == "__main__":
    def interrupt(*_):
        raise InterruptedError("Worker interrupted")
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)
    main(sys.argv[1])
