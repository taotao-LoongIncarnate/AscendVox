"""Compare Ghanaian English TTS and reference speech using the same phoneme recognizer."""
import argparse
from collections import Counter
from itertools import groupby
import json
import os
from pathlib import Path
import sys
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.wer import distance
from tools import cv2_listen as files
from tools.cv2_asr_check import _pcm
from tools.cv2_west_africa import asset

MODEL = "ghananlpcommunity/ghana-english-phoneme-asr"
REV = "c3f32e3be3685e660a06b14f17474c26c990d281"
PINS = {
    "tokens.txt": "422aead8e9c88f00fdea0c2c1981dfc8cb73fa4b88ea43b26ca4e6eca935d8f0",
    "model.int8.onnx": "ed462670a413290f0f2ad56b4d18de5c8ff285e1517bf137dd8dbb99495c65f0",
}


def windows(audio):
    """Cut at a quiet 20 ms frame in seconds 4.5–6. Keep at least 1 s for the tail."""
    import numpy as np

    start = 0
    while len(audio) - start > 96000:
        lo = start + 72000
        hi = min(start + 96000, len(audio) - 16000)
        frames = audio[lo:lo + (hi-lo)//320*320].reshape(-1, 320)
        cut = lo + int(np.square(frames).mean(axis=1).argmin()) * 320 + 160
        yield audio[start:cut]
        start = cut
    yield audio[start:]


class Phonemes:
    def __init__(self, directory, *, fetch=False, threads=1):
        import onnxruntime as ort

        folder = files.external(directory)
        if fetch:
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        base = f"https://huggingface.co/{MODEL}/resolve/{REV}/onnx/"
        paths = {name: asset(folder, name, pin, (base,), fetch, limit=366 << 20) for name, pin in PINS.items()}
        self.units = {}
        for line in paths["tokens.txt"].read_text(encoding="utf8").splitlines():
            unit, i = line.rsplit(" ", 1)
            self.units[int(i)] = unit
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(paths["model.int8.onnx"]), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.version = ort.__version__

    def __call__(self, pcm):
        import numpy as np
        from scipy.signal import resample_poly

        audio = resample_poly(np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768., 2, 3)
        result = []
        for part in windows(audio):
            x = (part - part.mean()) / np.sqrt(part.var() + np.float32(1.e-5))
            logits, = self.session.run(["logits"], {"x": x[None, :]})
            ids = logits[0, :, :len(self.units)].argmax(axis=-1)
            result.extend(self.units[i] for i, _ in groupby(ids) if i >= 4)
        return result


def compare(data, recognize, *, natural_only=False):
    """Report distances without exporting decoded strings, source text or reference audio."""
    folder = files.external(data)
    labels = [json.loads(line) for line in (folder / "ipa.jsonl").read_bytes().splitlines()]
    if not labels:
        raise ValueError("no IPA references")
    totals, rows = Counter(), []
    for index, entry in enumerate(labels):
        name = f"{index:06d}.wav"
        original = _pcm(folder / "natural" / name)
        natural = recognize(original)
        annotation = entry["ipa"]
        row = dict(label_units=len(annotation), natural_units=len(natural),
                   natural_vs_label=distance(annotation, natural), natural_frames=len(original)//2)
        if not natural_only:
            generated = _pcm(folder / "audio" / name)
            candidate = recognize(generated)
            row.update(candidate_units=len(candidate), candidate_frames=len(generated)//2,
                       candidate_vs_label=distance(annotation, candidate),
                       candidate_vs_natural=distance(natural, candidate))
        totals.update(row)
        rows.append(dict(id=entry["id"], **row))
    return dict(schema="cv2-ghana-ipa-v1", recognizer=MODEL, revision=REV, onnxruntime=recognize.version,
                quality_approved=False, rows=rows, totals=totals)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--natural-only", action="store_true")
    p.add_argument("--threads", type=int, choices=range(1, 17), default=1)
    args = p.parse_args()
    os.umask(0o077)
    try:
        model = Phonemes(args.model_dir, fetch=args.fetch, threads=args.threads)
        result = compare(args.data, model, natural_only=args.natural_only)
    except (OSError, ImportError, ValueError, wave.Error, files.Failure) as exc:
        p.error(str(exc) if isinstance(exc, (ValueError, ImportError)) else "Check data and model directory.")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
