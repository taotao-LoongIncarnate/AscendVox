"""Paired UTMOS22 screening of local 24 kHz WAVs. No human opinion scores are inferred as approval."""
import argparse
from collections import defaultdict
import hashlib
from http.client import HTTPException
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import tempfile
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.cosyvoice2.requests import decode_request
from tools.cv2_prosody import RATE, _samples, np
from tools.cv2_speaker_check import _read


REVISION = "417c324a2fbdaea0ed5db3c719ff108e18b8f019"
NAME = "utmos22_strong.onnx"
URL = f"https://huggingface.co/OpenVoiceOS-Model-Exports/utmos-onnx/resolve/{REVISION}/{NAME}"
PIN = "ece7ddb0999d0f12ffe8d7586b3618b8b6fa89269b5152288e4440d686409f69"
SIZE = 411_462_406


def _check(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != SIZE:
        raise ValueError("missing or incomplete UTMOS22 model")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != PIN:
            raise ValueError("unexpected UTMOS22 model digest")


def model_path(directory, fetch=False):
    path = Path(directory) / NAME
    if fetch and not path.exists():
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as folder:
            tmp = Path(folder) / NAME
            with urlopen(URL, timeout=120) as response, tmp.open("xb") as out:
                while chunk := response.read(1 << 20):
                    if out.tell() + len(chunk) > SIZE:
                        raise ValueError("unexpected UTMOS22 model size")
                    out.write(chunk)
            _check(tmp)
            os.link(tmp, path)
    else:
        _check(path)
    return path


class Predictor:
    def __init__(self, directory, fetch=False):
        import onnxruntime as ort
        import scipy.signal
        self.resample = scipy.signal.resample_poly
        self.versions = dict(numpy=np.__version__, scipy=scipy.__version__, onnxruntime=ort.__version__)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = opts.enable_mem_pattern = False
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        self.model = ort.InferenceSession(str(model_path(directory, fetch)), sess_options=opts,
                                          providers=["CPUExecutionProvider"])

    def __call__(self, samples):
        # No attention padding mask in this export. Never pad or batch clips.
        wave = self.resample(samples / 32768., 2, 3)
        mono = np.clip(wave, -1., 1.).astype(np.float32)
        score = float(self.model.run(["mos"], {"wave": mono[None, :]})[0][0])
        if not math.isfinite(score):
            raise ValueError("non-finite model prediction")
        return score


def _score(samples, predict, cache):
    # The exporter checked 1–10 s. Distribute the tail evenly, including every sample.
    chunks = np.array_split(samples, math.ceil(len(samples) / (10 * RATE)))
    total = 0.
    for part in chunks:
        key = hashlib.sha256(part).digest()
        if key not in cache:
            cache[key] = predict(part)
        total += cache[key] * len(part)
    return total / len(samples)


def _summary(rows):
    if not rows:
        return dict(pairs=0)
    deltas = [r["delta"] for r in rows]
    return dict(pairs=len(rows), candidate_mean=statistics.fmean(r["candidate"] for r in rows),
                baseline_mean=statistics.fmean(r["baseline"] for r in rows),
                delta_mean=statistics.fmean(deltas), delta_median=statistics.median(deltas),
                lower=sum(d < 0 for d in deltas),
                listen_first=[r["row"] for r in sorted(rows, key=lambda r: r["delta"])[:5] if r["delta"] < 0])


def evaluate(manifest, predict):
    if np is None:
        raise ImportError("NumPy is required")
    path = Path(manifest)
    lines = _read(path, 8 << 20).splitlines()
    seen, cache, groups = set(), {}, defaultdict(list)
    for i, line in enumerate(lines, 1):
        try:
            row = decode_request(line)
            name, lang = row["id"], row["language"]
            if (not isinstance(name, str) or not name.strip() or name in seen or not isinstance(lang, str)
                    or not re.fullmatch("[a-z]{2,3}(?:-[a-zA-Z0-9]{2,8}){0,2}", lang)):
                raise ValueError
            seen.add(name)
            a, b = (_samples(path.parent / row[k]["wav"]) for k in ("candidate", "baseline"))
        except (KeyError, IndexError, TypeError, ValueError, OSError, RuntimeError, OverflowError):
            raise ValueError(f"invalid pair or WAV on row {i}") from None
        item = dict(row=i, candidate_s=len(a)/RATE, baseline_s=len(b)/RATE)
        if min(len(a), len(b)) < RATE:
            item["kind"] = "under_1s"
        else:
            item["kind"] = "whole" if max(len(a), len(b)) <= 10*RATE else "windowed"
            ca, bl = _score(a, predict, cache), _score(b, predict, cache)
            item.update(candidate=ca, baseline=bl, delta=ca-bl)
        groups[lang].append(item)
    if not groups:
        raise ValueError("empty manifest")
    results = []
    for lang, rows in groups.items():
        results.append(dict(language=lang, whole=_summary([r for r in rows if r["kind"] == "whole"]),
                            windowed=_summary([r for r in rows if r["kind"] == "windowed"]),
                            under_1s=sum(r["kind"] == "under_1s" for r in rows), rows=rows))
    return dict(schema="cv2-naturalness-v1", quality_approved=False, model=NAME, sha256=PIN,
                pairs=len(seen), unique_windows=len(cache), groups=results)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="same paired JSONL as prosody")
    parser.add_argument("--model-dir", type=Path, required=True, help="UTMOS22 directory on the review host")
    parser.add_argument("--fetch", action="store_true", help="download and verify the pinned model if absent")
    args = parser.parse_args(argv)
    try:
        model = Predictor(args.model_dir, args.fetch)
        result = evaluate(args.manifest, model)
    except (ValueError, ImportError) as exc:
        parser.error(str(exc))
    except (OSError, HTTPException):
        parser.error("cannot read local input or obtain UTMOS22 model")
    result.update(versions=model.versions)
    print(json.dumps(result, allow_nan=False, indent=2))
    return 0 if result["unique_windows"] else 1


if __name__ == "__main__":
    sys.exit(main())
