"""Stage CosyVoice 2 assets on any Linux build host, then start the ARM64 preview offline."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import sys


KIT = Path(__file__).resolve().parent
LOCK = KIT / "runtime/wheels.sha256"


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("prepare", "verify", "local"))
    parser.add_argument("assets", type=Path, help="private assets directory outside the extracted kit")
    parser.add_argument("options", nargs=argparse.REMAINDER, help="start.sh options in local mode")
    args = parser.parse_args()
    if sys.platform != "linux" or sys.version_info < (3, 11) or not LOCK.is_file():
        parser.error("Use Linux, Python 3.11+ and an extracted preview kit.")
    root = args.assets.expanduser().resolve()
    if root.is_relative_to(KIT) or KIT.is_relative_to(root):
        parser.error("Keep the kit and the private assets in separate directories.")
    os.umask(0o077)
    model = root / "model"
    wheels = root / ("wheels-" + sha256(LOCK.read_bytes()).hexdigest()[:16])

    if args.action == "local":
        fixed = {"--backend", "--model", "--download", "--wheel-dir", "--cli"}
        if any(option.split("=", 1)[0] in fixed for option in args.options):
            parser.error("Offline start uses the native backend, local wheels and the official snapshot.")
        if not (model / "cosyvoice2.yaml").is_file() or not wheels.is_dir():
            parser.error("Missing offline assets. Prepare on a connected host, then transfer and verify.")
        # The standard launcher disables automatic downloads when both local paths are present.
        os.execvp("bash", ["bash", str(KIT / "start.sh"), "--backend", "native", "--model", str(model),
                           "--wheel-dir", str(wheels), *args.options])

    if args.options:
        parser.error("Additional options are only supported in local mode.")
    download = args.action == "prepare"
    if download:
        root.mkdir(mode=0o700, exist_ok=True)
    sys.path.insert(0, str(KIT))
    from wheelhouse import prepare
    sys.path.insert(0, str(KIT / "runtime/app"))
    from tools.cv2_fetch import Failure, run

    try:
        print("Checking pinned ARM64 wheels...", flush=True)
        folder = prepare(LOCK, root, "auto", local=None if download else wheels)
        if folder != wheels:
            raise ValueError("Unexpected wheel directory.")
        print("Checking official CosyVoice2-0.5B...", flush=True)
        report = run(model, fetch=download, source="auto")
    except (Failure, RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
    except OSError:
        raise SystemExit("Check access, storage, hard links and transfer completeness.") from None
    print(f"Verified {len(LOCK.read_text('ascii').splitlines())} wheels and {report['files']} model files.")


if __name__ == "__main__":
    main()
