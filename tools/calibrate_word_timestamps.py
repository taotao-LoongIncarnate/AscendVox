"""Compatibility entry point for the shared word timing implementation."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT if (ROOT / "evaluation/wer.py").is_file() else ROOT / "app"))
from evaluation.word_calibration import (
    Rejected, apply, binding, calibrate, digest, main, shift_boundaries,
)

if __name__ == "__main__":
    raise SystemExit(main())
