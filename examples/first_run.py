"""One public checkpoint and real CPU request in a new, isolated Linux x86-64 environment."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deployment.cpu.prepare import download, requirements
from examples import checkpoint, samples
from tools.accept_installed import digest, prepare_python, read_catalog, require
from tools.get_release import fetch, release
from tools.inference_stack import lock


def resolve(args, folder):
    """Return one hash-locked install plan for either a public asset or a candidate."""
    if args.release:
        root = args.release.resolve(strict=True)
        catalog, pins = read_catalog(root, args.ledger)
        require(args.family in catalog["models"], "model absent from this candidate")
        key = f"locks/{args.form}/{args.family}-cpu.lock"
        require(digest(root / key) == pins[key], "wrong candidate dependency lock")
        dist = root / args.form
        if args.form == "standalone":
            dist = dist / args.family
        return dist, root / key
    record = release("v0.1.0.dev2")
    assets = args.public_assets.resolve(strict=True) if args.public_assets else folder / "assets"
    path = fetch(record, args.family, assets, offline=bool(args.public_assets))
    version = path.name.split("-")[1]
    pin = record["assets"][args.family]["sha256"]
    req = folder / "public.lock"
    req.write_text(f"ascendvox[{args.family}]==={version} --hash=sha256:{pin}\n"
                   + lock(requirements(args.family)), "ascii")
    return path.parent, req


def run(args):
    require(args.accept_model_terms, "review the model card first, then pass --accept-model-terms")
    require(bool(args.release) == bool(args.ledger), "provide both --release and its trusted --ledger")
    require(args.release or args.form == "standalone", "the pinned public release has standalone wheels only")
    require(sys.platform == "linux" and platform.machine() == "x86_64"
            and sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 12),
            "use CPython 3.12 on Linux x86-64 for this CPU example")
    require(shutil.which("ffmpeg"), "install FFmpeg with the Flite filter")
    require(not args.work.is_symlink() and not args.work.exists()
            and not args.work.resolve().is_relative_to(ROOT), "choose a new working directory outside the checkout")
    prepare_python("cpu")
    os.environ.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
                      HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false",
                      TRANSFORMERS_OFFLINE="1", TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    folder = args.work.resolve()
    folder.mkdir(parents=True, mode=0o700)
    samples.generate(folder / "samples")
    dist, req = resolve(args, folder)
    house = args.wheelhouse.resolve(strict=True) if args.wheelhouse else folder / "wheels"
    if not args.wheelhouse:
        download(requirements(args.family), house)
    env = folder / "venv"
    python = env / "bin/python"
    def execute(command):
        subprocess.run(command, check=True, stdout=sys.stderr, cwd=folder)

    execute([sys.executable, "-IBm", "venv", env])
    pip = [python, "-IBm", "pip", "--isolated", "--disable-pip-version-check", "--no-cache-dir"]
    execute([*pip, "install", "--no-index", "--no-compile", "--only-binary=:all:", "--require-hashes",
             "--find-links", house, "--find-links", dist, "-r", req])
    execute([*pip, "check"])
    model = checkpoint.obtain(checkpoint.INDEX[args.family], args.weights or folder / "model",
                              download=not args.weights)
    if args.release:
        execute([python, "-IB", ROOT / "tools/accept_installed.py", args.family, model, folder / "samples",
                 folder / "run", "--release", args.release.resolve(), "--ledger", args.ledger, "--form", args.form])
        output = folder / "run/sdk"
    else:
        execute([python, "-IB", ROOT / "examples/infer.py", args.family, model, folder / "samples", folder / "run"])
        output = folder / "run"
    result = json.loads((output / "result.json").read_bytes())
    require(result["execution"]["family"] == args.family and result["execution"]["device"] == "cpu",
            "wrong execution path")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("family", choices=sorted(checkpoint.INDEX))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--accept-model-terms", action="store_true", help="only after reviewing the model card")
    parser.add_argument("--weights", type=Path, help="verify a local pinned directory instead of downloading")
    parser.add_argument("--wheelhouse", type=Path, help="local directory of the locked CPU dependencies")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--public-assets", type=Path, help="use cached, verified public wheels offline")
    mode.add_argument("--release", type=Path, help="use a staged candidate instead of the public wheel")
    parser.add_argument("--ledger", help="trusted SHA256 of candidate SHA256SUMS")
    parser.add_argument("--form", choices=("standalone", "components", "bundle"), default="standalone")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        run(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
