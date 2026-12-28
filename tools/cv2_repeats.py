"""Compare 0–6 leading zeros in the fixed English USSD speech trials using a local CTC model."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.cv2_asr_check import _pcm
from tools.cv2_transactions import SHORT_CODES, _phone_path

REVISION = "22aad52d435eb6dbaf354bdad9b0da84ce7d6156"
SNAPSHOT = "f3121eac65edefb08d9f74dd79c6691737291d139fa477a3ed5ac5c5b9fb03c3"


def hypotheses(probe, keys_only):
    """Change just the initial run after the first star, retaining any adjacent digit."""
    count = len(re.match(r"\*0+", probe.source)[0]) - 1
    phrase = probe.reading if keys_only else probe.frame.format(probe.reading)
    prefix, suffix = re.sub("[^a-z ]", "", phrase.lower()).split("star ", 1)
    remainder = suffix.removeprefix("zero " * count)
    return count, [prefix + "star " + "zero " * n + remainder for n in range(7)]


def load(directory):
    from transformers import Wav2Vec2ForCTC

    pins = {}
    for name in ("config.json", "model.safetensors", "vocab.json"):
        with (directory / name).open("rb") as f:
            pins[name] = hashlib.file_digest(f, "sha256").hexdigest()
    raw = json.dumps(pins, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(raw).hexdigest() != SNAPSHOT:
        raise ValueError("expected wav2vec2-base-960h at " + REVISION)
    vocab = json.loads((directory / "vocab.json").read_bytes())
    labels = {k.lower(): v for k, v in vocab.items()}
    labels[" "] = vocab["|"]
    model = Wav2Vec2ForCTC.from_pretrained(directory, local_files_only=True, use_safetensors=True)
    return model.cpu().eval(), labels


def phrase_costs(model, labels, pcm, phrases):
    """Score complete, lower-case English phrases with one CTC forward pass."""
    import numpy as np
    from scipy.signal import resample_poly
    import torch
    from torch.nn.functional import ctc_loss

    pad = bytes(4800)
    raw = np.frombuffer(pad + pcm + pad, dtype="<i2").astype(np.float32) / 32768
    x = resample_poly(raw, 2, 3)
    data = torch.from_numpy((x - x.mean()) / np.sqrt(x.var() + 1e-7))
    with torch.inference_mode():
        y = model(data[None]).logits[0].log_softmax(-1)
        batch = y[:, None].expand(-1, len(phrases), -1).contiguous()
        targets = torch.tensor([labels[c] for p in phrases for c in p])
        costs = ctc_loss(batch, targets, torch.full((len(phrases),), len(y)),
                         torch.tensor([len(p) for p in phrases]), blank=labels["<pad>"],
                         reduction="none").tolist()
    return costs


def rank_costs(costs):
    ranks = sorted(range(len(costs)), key=costs.__getitem__)
    best, second = ranks[:2]
    if not math.isfinite(costs[best]) or not math.isfinite(costs[second]) or costs[best] == costs[second]:
        return None, None
    return best, round(costs[second] - costs[best], 2)


def rank_phrases(model, labels, pcm, phrases):
    return rank_costs(phrase_costs(model, labels, pcm, phrases))


def count_zeros(model, labels, pcm, phrases):
    best, gap = rank_phrases(model, labels, pcm, phrases)
    return dict(zeros=best, margin=gap)


def evaluate(args):
    import torch

    torch.set_num_threads(args.threads)
    model, labels = load(args.model_dir)
    phone = _phone_path("mulaw")
    results = []
    for i in args.indices:
        probe = SHORT_CODES[i]
        expected, phrases = hypotheses(probe, args.keys_only)
        pcm = _pcm(args.audio / f"{i:06d}.wav")
        results.append(dict(index=i, id=probe.id, expected=expected,
                            native=count_zeros(model, labels, pcm, phrases),
                            mulaw=count_zeros(model, labels, phone(pcm), phrases)))
    matched = {k: sum(r[k]["zeros"] == r["expected"] for r in results) for k in ("native", "mulaw")}
    return dict(schema="cv2-repeats-v1", revision=REVISION, keys_only=args.keys_only,
                trials=len(results), matched=matched, rows=results, quality_approved=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio", type=Path, help="numbered 24 kHz WAVs in the --short-codes order")
    p.add_argument("--model-dir", type=Path, required=True, help="local facebook/wav2vec2-base-960h")
    p.add_argument("--indices", nargs="+", type=int, choices=range(len(SHORT_CODES)),
                   default=range(len(SHORT_CODES)))
    p.add_argument("--keys-only", action="store_true", help="keypad clips without a carrier sentence")
    p.add_argument("--threads", type=int, default=1)
    args = p.parse_args()
    if args.threads < 1 or len(set(args.indices)) != len(args.indices):
        p.error("choose positive threads and distinct indices")
    start = perf_counter()
    try:
        result = evaluate(args)
        print(json.dumps(dict(result, elapsed_s=perf_counter() - start), allow_nan=False))
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        p.error(f"{type(exc).__name__}. Check local speech files, CTC model and dependencies.")


if __name__ == "__main__":
    main()
