"""Compare text readings against the same consented recordings, without synthesizing a voice."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.cosyvoice2.pronunciation import load_lexicon
from models.cosyvoice2.requests import decode_request, validate_request


def orders(path):
    data = path.read_bytes()
    rows = []
    for raw in data.splitlines():
        row = decode_request(raw)
        if not isinstance(row, dict) or row.get("mode") != "cross_lingual":
            raise ValueError("use cross_lingual orders")
        validate_request(row, [row.get("voice")])
        rows.append(row)
    if not rows:
        raise ValueError("empty orders")
    return sha256(data).hexdigest(), rows


def scores(model, ids, speech):
    import torch
    from models.cosyvoice2.llm import EOS, SPEECH_LIMIT

    logits = model.forced_logits(ids, speech)
    labels = torch.tensor([*speech, EOS])
    losses = torch.nn.functional.cross_entropy(logits, labels, reduction="none").tolist()
    return dict(text_tokens=len(ids), nll_per_token=sum(losses[:-1]) / len(speech), eos_nll=losses[-1],
                in_duration_range=2*len(ids) <= len(speech) <= SPEECH_LIMIT*len(ids))


def evaluate(args):
    import torch
    from models.cosyvoice2.frontend import AcousticFrontend
    from models.cosyvoice2.inventory import inspect_model
    from models.cosyvoice2.llm import Qwen
    from models.cosyvoice2.text import Text
    from models.cosyvoice2.weights import load_state

    torch.set_num_threads(args.threads)
    inputs = [orders(p) for p in args.orders]
    _, base = inputs[0]
    variants = [dict(orders_sha256=pin) for pin, _ in inputs]
    lexicons = [None] * len(inputs)
    for path in args.lexicon:
        lex = load_lexicon(path)
        variants.append(dict(orders_sha256=inputs[0][0], lexicon_sha256=lex.sha256))
        lexicons.append(lex)
    if len(variants) < 2 or any(len(rows) != len(base) for _, rows in inputs):
        raise ValueError("supply aligned orders or at least one candidate lexicon")
    indices = args.indices if args.indices is not None else range(len(base))
    if len(set(indices)) != len(indices) or not all(0 <= i < len(base) for i in indices):
        raise ValueError("invalid indices")
    inv = inspect_model(args.model_dir)
    text = Text(inv)
    encoder = AcousticFrontend(inv)
    model = Qwen({k: v.float() for k, v in load_state(inv, "llm").items()}).eval()
    inv.verify()
    results, segmented = [], []
    with torch.inference_mode():
        for i in indices:
            candidates = [rows[i] for _, rows in inputs] + [base[i]] * len(args.lexicon)
            encoded = []
            for row, lex in zip(candidates, lexicons, strict=True):
                text.lexicon = lex
                parts = list(text.segments(row["text"], language=row.get("text_language", "auto")))
                if len(parts) != 1:
                    break
                encoded.append(tuple(parts[0]))
            if len(encoded) != len(candidates):
                # No reference boundaries for aligning a second generated segment.
                segmented.append(i)
                continue
            speech = encoder.source(str(args.recordings / f"{i:06d}.wav"))
            unique = {ids: scores(model, ids, speech) for ids in dict.fromkeys(encoded)}
            results.append(dict(index=i, speech_tokens=len(speech), distinct=len(unique),
                                scores=[unique[ids] for ids in encoded]))
    return dict(schema="cv2-alignment-v1", model=inv.model_id, variants=variants, rows=results,
                segmented=segmented, quality_approved=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--recordings", type=Path, required=True, help="numbered reference WAVs starting at 000000.wav")
    p.add_argument("--orders", nargs="+", type=Path, required=True, help="aligned JSONL, original first")
    p.add_argument("--lexicon", action="append", default=[], type=Path, help="try on the original, repeatable")
    p.add_argument("--indices", nargs="+", type=int, help="zero-based subset of the original")
    p.add_argument("--threads", type=int, default=1)
    a = p.parse_args()
    if a.threads < 1:
        p.error("choose a positive CPU thread count")
    start = perf_counter()
    try:
        result = evaluate(a)
        print(json.dumps(dict(result, elapsed_s=perf_counter()-start), allow_nan=False))
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        p.error(f"{type(exc).__name__}. Check model, dependencies, orders and reference WAVs.")


if __name__ == "__main__":
    main()
