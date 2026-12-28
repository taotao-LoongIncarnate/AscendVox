"""Check long-recording Mel workspace and exact signal coverage. No model or files needed."""
import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path
import sys
import tracemalloc

import numpy as np


def measure(func):
    gc.collect()
    tracemalloc.start()
    try:
        digest = func()
        return digest, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--seconds", default=[90, 600], type=int, nargs="+")
    parser.add_argument("--bins", default=[80, 128], type=int, nargs="+", choices=(80, 128))
    args = parser.parse_args()
    if min(args.seconds) < 61:
        parser.error("supply at least 61 seconds")
    root = args.stage or Path(__file__).resolve().parents[1]
    sys.path.insert(0, str((root / "app").resolve(strict=True)))
    import av_paths
    from models.whisper.features import MelWindows
    from audio.decode import pad_or_trim
    from transformers import WhisperFeatureExtractor

    def collect(rows):
        digest = sha256()
        for row in rows:
            if row.shape != (bins, 3000) or not np.isfinite(row).all():
                raise RuntimeError("invalid encoder input")
            digest.update(np.ascontiguousarray(row).view(np.uint8))
        return digest.hexdigest()

    for bins in args.bins:
        fe = WhisperFeatureExtractor(feature_size=bins)
        # Start with a quiet periodic pattern, then a loud ending. Per-window
        # normalization would change the early dB floor and fail this check.
        t = np.arange(16000) * (2 * np.pi / 16000)
        quiet = np.rint(5 * np.sin(400 * t)).astype("<i2").tobytes()
        loud = np.rint(32000 * np.sin(1000 * t)).astype("<i2").tobytes()
        MelWindows(fe, quiet, True).features(quiet)
        for duration in args.seconds:
            raw = quiet * (duration - 1) + loud
            n = len(raw) // 2

            def full():
                mel = MelWindows(fe, raw, True).features(raw)[:, :-1]
                return collect(pad_or_trim(mel[:, i:i+3000]) for i in range(0, mel.shape[1], 3000))

            def bounded():
                plan = MelWindows(fe, raw, True)
                digest = collect(plan.row(i, min(i + 480000, n)) for i in range(0, n, 480000))
                if plan._full is not None or not np.isfinite(plan._peak):
                    raise RuntimeError("unbounded feature cache")
                return digest

            control, a = measure(full)
            candidate, b = measure(bounded)
            print(json.dumps(dict(mel_bins=bins, seconds=duration, pcm_bytes=len(raw),
                                  full_peak=a, bounded_peak=b, identical=control == candidate)), flush=True)
            if control != candidate:
                raise RuntimeError("encoder inputs changed")


if __name__ == "__main__":
    run()
