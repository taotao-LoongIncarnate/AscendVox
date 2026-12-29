"""Fetch and verify the two optional CPython inputs for the native CosyVoice 2 kit."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deployment.cosyvoice2 import host_python
from tools.get_release import PYTHON_BASE, download_asset

SIZES = {host_python.RUNTIME: 31154065, host_python.NOTICES: 76886725}


def fetch(directory, *, offline):
    directory = directory.resolve()
    if directory.is_relative_to(ROOT):
        raise ValueError("use a dedicated directory outside the checkout")
    for name, digest in host_python.PINS.items():
        row = dict(name=name, sha256=digest, bytes=SIZES[name])
        download_asset(PYTHON_BASE, host_python.BUILD, row, directory, offline=offline)
        print(digest, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--offline", action="store_true", help="only check local archives")
    args = parser.parse_args()
    try:
        fetch(args.directory, offline=args.offline)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
