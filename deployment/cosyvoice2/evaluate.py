"""Measure a running service or review local speech from a verified kit."""
import argparse
from importlib import import_module
from pathlib import Path
import sys

COMMANDS = ("capacity", "report", "prompts", "accept", "listen", "asr_check", "speaker_check", "prosody", "naturalness",
            "cases", "transactions", "dictation", "west_africa", "market", "market_listen", "levels", "market_values")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("options", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root / "runtime/app"))
    import tools
    tools.__path__.append(str(root / "assessment"))
    return import_module("tools.cv2_" + args.command).main(args.options)


if __name__ == "__main__":
    sys.exit(main())
