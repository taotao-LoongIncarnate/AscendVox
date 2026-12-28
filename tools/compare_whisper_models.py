"""Evaluate one or more registered Whisper models against a fixed model on matching offline SDK runs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--app", type=Path, default=root / "app")
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True, metavar="PATH",
                        help="PLAN RUN REGISTERED [CT2], arm 0")
    parser.add_argument("--candidate", type=Path, nargs="+", action="append", required=True, metavar="PATH",
                        help="PLAN RUN REGISTERED [CT2], repeat for arms 1, 2, ...")
    parser.add_argument("--source", action="append", nargs="+", default=[], metavar="VALUE",
                        help="INDEX SOURCE [METADATA], optionally re-import an original local source")
    parser.add_argument("--prior-plan", action="append", nargs=2, default=[], type=Path, metavar=("PLAN", "REFERENCES"),
                        help="verify equivalent exclusions from separately frozen model histories, repeat per plan")
    parser.add_argument("--recorded-tools", type=Path, help="measured tools/whisper_eval directory, hash only")
    parser.add_argument("--quality-draws", type=int, default=2000, help="paired cluster draws, 0 for counts only")
    parser.add_argument("--quality-seed", type=int, default=1217)
    parser.add_argument("--require-intervals", action="store_true",
                        help="return a separate nonzero status for insufficient interval evidence")
    args = parser.parse_args()
    if not __debug__ or sys.version_info < (3, 11) or not sys.flags.isolated:
        parser.error("use Python 3.11+ with -I and assertions enabled")
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    args.app = args.app.resolve(strict=True)
    packages = args.app if (args.app / "core").is_dir() else args.app.parent
    if not (packages / "models/whisper/registry.py").is_file() or not (args.app / "av_paths.py").is_file():
        parser.error("expected a trusted AscendVox app")
    sys.path[:0] = [str(root / "tools"), str(packages), str(args.app)]
    from whisper_eval.model_quality import ReviewError, evaluate
    try:
        result = evaluate(args)
    except ReviewError as exc:
        parser.error(str(exc))
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return result["exit_code"]


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError, IndexError, TypeError, RuntimeError, ImportError,
            OverflowError, subprocess.TimeoutExpired) as exc:
        # Keep model paths, recorded values and subprocess arguments out of the CLI response.
        print("check local inputs, SDK evidence and pinned review dependencies (" +
              type(exc).__name__ + ")", file=sys.stderr)
        sys.exit(2)
