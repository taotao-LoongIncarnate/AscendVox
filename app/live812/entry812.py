"""Serve live NaijaVox previews and final transcripts on two loopback ports."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
ENGINE = ROOT/"c288"
from build812 import sources, validate
from calibration812 import load
from transport812 import MODEL_SHA, write_once


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True, help="new output directory outside the streaming runtime")
    p.add_argument("--ports", type=int, nargs=2, required=True, metavar=("A", "B"))
    p.add_argument("--calibration", type=Path, help="local WAV manifest directory, default: calibration next to weights")
    p.add_argument("--fallback", action="store_true", help="use the conservative preview scheduler at startup")
    p.add_argument("--check", action="store_true", help="offline sources, model and audio validation only; no device")
    a = p.parse_args(argv)
    if len(set(a.ports)) != 2 or not all(1 <= x <= 65535 for x in a.ports):
        p.error("two distinct TCP ports required")
    a.weights = a.weights.expanduser().absolute()
    if a.weights.name != "model.safetensors" or not a.weights.is_file():
        p.error("expected the locked NaijaVox model.safetensors")
    a.weights = a.weights.parent.resolve(strict=True)/a.weights.name
    a.calibration = (a.calibration or a.weights.parent/"calibration").expanduser().resolve(strict=True)
    if not a.calibration.is_dir():
        p.error("--calibration must be a directory")
    a.run = a.run.expanduser().resolve()
    if (a.run.exists() or a.run.is_relative_to(ROOT) or a.run.is_relative_to(a.calibration)
            or a.run.is_relative_to(a.weights.parent)):
        p.error("--run requires a new path outside the runtime, model and calibration directories")
    return a


def configure(a):
    for k in ("W5_COUNT", "W5_MANIFEST", "W5_RECOMPILE", "PYTHONOPTIMIZE",
              "PYTORCH_NPU_ALLOC_CONF", "WHISPER_BLOCK_MAX", "ASR_CAP776", "ASR_EDF779",
              "SPEC9_MIN_IDS", "SPEC9_WIDTHS", "FAST9_GAIN", "SPEC9_PROFILE", "SPEC9_PROFILE_WIDTHS"):
        os.environ.pop(k, None)
    os.environ.update(json.loads((ROOT/"settings812.json").read_bytes()))
    os.environ.update(OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="4",
        TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", PYTHONDONTWRITEBYTECODE="1",
        ASR_HTTP773="on", ASR_ATTENTION778="on", ASR_802="on",
        E802_ROOT=str(ROOT), ASR_LIB778=str(ROOT/"p778"), R781_DIR=str(a.run),
        ASR812_PORT_B=str(a.ports[1]), ASR812_FALLBACK="1" if a.fallback else "0")
    reserve = int(os.getenv("BUCKET_MIN_FREE_MIB", "2048"))
    if reserve < 2048:
        raise ValueError("reserve must be at least 2048 MiB")


def precheck(a):
    sig = sources()
    sys.path.insert(0, str(ENGINE/"engine/l20_ready/app/asr_adaptation"))
    from whisper_models.snapshots import verify_snapshot
    model = verify_snapshot("naijavox", a.weights.parent)
    if model["weights_sha256"] != MODEL_SHA:
        raise ValueError("incompatible model")
    inputs = load(a.calibration/"manifest.jsonl")
    print(json.dumps(dict(check="files_only", sources=sig, weight=MODEL_SHA,
          calibration=inputs.digest, parity=8, warm=len(inputs.warm), fc1=len(inputs.fc1))))


@contextmanager
def exclusive():
    import fcntl
    path = Path(f"/tmp/asr-live812-{os.getuid()}.lock")
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = subprocess.check_output(["npu-smi", "info"], text=True, timeout=25)
        if not re.search(r"910B3.*OK", status) or "No running processes found" not in status:
            raise RuntimeError("an idle, healthy 910B3 is required")
        yield


def main(argv=None):
    if not __debug__ or sys.flags.optimize:
        raise RuntimeError("do not disable runtime checks")
    a = options(argv)
    configure(a)
    if a.check:
        precheck(a)
        return 0
    if not sys.platform.startswith("linux") or sys.version_info < (3, 11):
        raise RuntimeError("Linux with Python 3.11 and Ascend CANN is required")
    os.umask(0o077)
    start = time.monotonic()
    build = validate()
    with exclusive():
        a.run.mkdir(mode=0o700, parents=True, exist_ok=False)
        os.chdir(a.run)
        route = "W_flow,A" if a.fallback else "W_stage,D"
        ok = False
        try:
            startup = load(a.calibration/"manifest.jsonl")
            write_once(a.run, "start.json", dict(pid=os.getpid(), ports=a.ports, route=route,
                sources=build["sources"], model=MODEL_SHA, calibration=startup.digest))
            del startup
            sys.path.insert(0, str(ENGINE))
            import driver
            sys.argv = ["driver.py", "16", str(a.weights.parent), str(a.calibration),
                        str(a.run/"state"), str(a.ports[0])]
            driver.main()
            summary = json.loads((a.run/"state/session/summary.json").read_bytes())
            health = summary["final_health"]
            if health["outstanding"] or health["queue"] or health["state"] != "stopping":
                raise RuntimeError("controller did not drain")
            ok = True
            return 0
        finally:
            write_once(a.run, "exit.json", dict(drained=ok, route=route,
                       elapsed_s=time.monotonic()-start, ready=(a.run/"ready.json").is_file()))


if __name__ == "__main__":
    raise SystemExit(main())
