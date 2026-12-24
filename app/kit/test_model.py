"""Full-window inference and integrity checks. Use --check for the package only."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HOME = Path(__file__).resolve().parent
APP = HOME / "app"
BACKEND = APP / "fullserve157"
ACCEL = ("DEXQ",)
DYNAMIC = ("D", *ACCEL)
PREFILL = ("FG", "FG-fft", "FG-lean", *DYNAMIC)
FUSED = ("F0", *PREFILL)
MODULES = {"FG-lean": "backend171", "FG-fft": "backend167", "D": "backend174", **dict.fromkeys(ACCEL, "backend183")}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def package():
    # One flat inventory includes backend files and both of its manifests.
    # Each new backend process still checks its own sources and model before use.
    need(sys.version_info >= (3, 11) and __debug__ and sys.dont_write_bytecode,
         "run python -B 3.11+ without -O")
    pin = HOME / "SHA256SUMS"
    paths = {pin}
    for line in pin.read_text("ascii").splitlines():
        h, name = line.split("  ", 1)
        p = HOME / name
        need(p.is_file() and p.resolve() == p and p.is_relative_to(HOME)
             and p not in paths and sha(p) == h, "file mismatch: " + name)
        paths.add(p)
    actual = set()
    for p in HOME.rglob("*"):
        need(p.resolve() == p and not p.is_symlink(), "unexpected link")
        if not p.is_dir():
            actual.add(p)
    need(paths == actual, "unexpected package files")
    return len(actual) - 1


def configure(dest, model, candidate, weights, library):
    # Backend.validate_options checks the file names, mode and locally built kernel.
    # engine33.load verifies the pinned model in each actual owner.
    sys.path.insert(0, str(BACKEND))
    import model_runtime
    plan = model_runtime.install(json.loads((BACKEND / "_full157" / "plan.json").read_bytes()))[model]
    languages = sorted(plan["prompts"])
    dest.mkdir()
    for mode in ((candidate,) if model_runtime.is_registered(model) else ("reference",candidate)):
        opts = dict(model=model, mode=mode, weights=str(weights))
        if mode in FUSED:
            opts["library"] = str(library)
        if mode in DYNAMIC:
            opts["frontend"] = "fft4_full_mel"
        name = MODULES.get(mode, "backend157")
        backend = importlib.import_module(name)
        src = BACKEND / (name+".py")
        need(Path(backend.__file__).resolve()==src, "foreign module")
        cfg = dict(languages=languages, backend=str(src), backend_sha256=sha(src), mode=mode, options=opts)
        backend.validate_options(opts)
        with (dest / (mode + ".json")).open("x", encoding="utf8", newline="\n") as f:
            json.dump(cfg, f, sort_keys=True, indent=2)
            f.write("\n")


def run(a):
    n = package()
    if a.check:
        print("Verified", n, "local files")
        return 0
    need(sys.platform == "linux" and sys.version_info[:2] == (3, 11), "deployment requires Linux Python 3.11")
    need(not os.environ.get("PYTHONOPTIMIZE"), "unset PYTHONOPTIMIZE")
    work = a.work.resolve()
    manifest = a.manifest.resolve(strict=True)
    weights = a.weights.resolve(strict=True)
    refs = a.references.resolve(strict=True) if a.references else None
    lib = a.library.resolve(strict=True) if a.library else None
    need(manifest.is_file() and (refs is None or refs.is_file()), "missing input file")
    need(weights.name == "model.safetensors" and weights.is_file(), "expected model.safetensors")
    need(not work.is_relative_to(HOME) and not work.is_relative_to(weights.parent),
         "work must be outside the kit and model directory")
    need(not os.path.lexists(a.work), "work directory already exists")
    work.mkdir(mode=0o700)
    opts = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4",
                OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="4")
    cfg = work / "configs"
    replay = work / "replay"
    with (work / "steps.jsonl").open("x", encoding="utf8") as log:
        def invoke(name, *args):
            cmd = list(args) if name == "compile" else [sys.executable, "-Bu", APP / args[0], *args[1:]]
            print("Running", name, flush=True)
            path = work / (name + ".log")
            start = time.monotonic()
            with path.open("xb") as f:
                rc = subprocess.run(cmd, cwd=work, stdin=subprocess.DEVNULL, stdout=f,
                                    stderr=subprocess.STDOUT, env=opts).returncode
            log.write(json.dumps(dict(stage=name, exit_code=rc, elapsed_s=time.monotonic()-start))+"\n")
            log.flush()
            if rc:
                print("Review", path, file=sys.stderr)
            return rc

        if a.candidate in FUSED and lib is None:
            build = work / "build"
            build.mkdir()
            source, script, library = (
                ("self174.asc", "build174.sh", "libself174.so") if a.candidate in DYNAMIC else
                ("kvemit57.asc", "build57.sh", "libkvemit57.so"))
            for item in (source, script):
                shutil.copyfile(BACKEND / "kernel" / item, build / item)
            rc = invoke("compile", "bash", build / script)
            if rc:
                return rc
            lib = build / library
        configure(cfg, a.model, a.candidate, weights, lib)
        modes = [a.candidate] if a.candidate_only else ["reference", a.candidate, "reference"]
        configs = [v for mode in modes for v in ("--config", cfg / (mode+".json"))]
        rc = invoke("owners", "run142.py", *configs, "--manifest", manifest, "--out", replay)
        if rc:
            return rc
        score_rc = 0
        if not a.candidate_only:
            # Reference labels never enter the service, request driver or configuration.
            score_rc = invoke("score", "accept145.py",
                "--manifest", replay / "run01/responses.jsonl.manifest.jsonl",
                "--native", replay / "run01/responses.jsonl", "--candidate", replay / "run02/responses.jsonl",
                "--native-mode", "reference", "--candidate-mode", a.candidate, "--out", work / "assessment",
                *(["--references", refs] if refs else []))
            print("Score", work / "assessment/summary.json")
        stage = "receipt" if a.candidate_only else "compare"
        rc = invoke(stage, "compare160.py", "--root", replay, "--manifest", manifest,
                    "--model", a.model, "--candidate", a.candidate,
                    *(["--candidate-only"] if a.candidate_only else []))
        print("Candidate receipt only, no comparison or rollback" if a.candidate_only else "Comparison",
              work / (stage + ".log"))
        return rc or score_rc


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="check the archive contents without using an NPU")
    mode.add_argument("--candidate", choices=["B0", *FUSED], help="FG and D family modes require NaijaVox")
    p.add_argument("--model", choices=["naijavox", "turbo"], help="default: naijavox")
    p.add_argument("--candidate-only", action="store_true", help="one receipt, no scoring, comparison or rollback")
    p.add_argument("--weights", type=Path, help="public model.safetensors")
    p.add_argument("--library", type=Path, help="trusted local libself174.so with built174.sha256 for the D family, or libkvemit57.so with built57.sha256 for F0 and FG modes")
    p.add_argument("--manifest", type=Path, help="local requests.jsonl")
    p.add_argument("--work", type=Path, help="new directory for this run")
    p.add_argument("--references", type=Path, help="optional offline labels for the full three runs")
    a = p.parse_args(argv)
    if a.check:
        if a.candidate_only or any((a.weights, a.work, a.manifest, a.references, a.library, a.model)):
            p.error("--check must run without inputs or outputs")
    elif not all((a.weights, a.work, a.manifest)):
        p.error("provide --weights, --manifest and --work")
    elif a.candidate in PREFILL and a.model == "turbo":
        p.error("FG and D family modes require NaijaVox")
    elif a.candidate_only and a.references:
        p.error("--references requires a full comparison")
    elif a.library and a.candidate not in FUSED:
        p.error("--library is only for F0, FG modes or D")
    a.model = a.model or "naijavox"
    return a


if __name__ == "__main__":
    os.umask(0o077)
    raise SystemExit(run(parse()))
