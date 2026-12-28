"""Compatibility entry point for both short-utterance owners."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import av_paths
from serving.short import *

def main(argv=None):
    if not __debug__ or sys.flags.optimize:
        raise RuntimeError("do not disable runtime checks")
    a = options(argv)
    from sdk.whisper import short
    return short(a)


if __name__ == "__main__":
    raise SystemExit(main())
