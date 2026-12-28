"""Fit per-channel Qwen W8A8 gains on local, authorized text or prompt pairs."""
import argparse
from contextlib import closing
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.cosyvoice2.inventory import inspect_model, _require, _stamp
from models.cosyvoice2.requests import TEXT_LANGUAGES, decode_request, instruction_prefix
from models.cosyvoice2.text import normalize, Text


def examples(corpus):
    """Reject unrecognized options, malformed UTF-8 and out-of-tree audio."""
    path = Path(corpus).absolute()
    stamp = _stamp(path)
    _require(stamp[0] <= 4 << 20, "calibration corpus exceeds 4 MiB")
    rows = []
    with path.open("rb") as source:
        while raw := source.readline(65537):
            _require(len(raw) <= 65536 and len(rows) < 4096, "corpus limit exceeded")
            row = decode_request(raw)
            allowed = {"text", "instruct_text", "prompt_text", "prompt_wav", "seed", "text_frontend", "text_language"}
            _require(type(row) is dict and row.keys() <= allowed and "text" in row,
                     "expected a calibration object with text")
            for k in row.keys() - {"seed", "text_frontend"}:
                v = row[k]
                _require(isinstance(v, str) and v.strip() and len(v) <= 4096 and "\x00" not in v,
                         "invalid calibration field")
            _require(("prompt_text" in row) == ("prompt_wav" in row) and
                     not ("instruct_text" in row and "prompt_wav" in row), "invalid prompt combination")
            seed = row.setdefault("seed", 0)
            _require(type(seed) is int and 0 <= seed < 2**63 and type(row.setdefault("text_frontend", True)) is bool,
                     "invalid calibration seed or text frontend")
            language = row.get("text_language", "auto")
            _require(language in TEXT_LANGUAGES and (row["text_frontend"] or language == "auto"),
                     "invalid calibration text language")
            if "prompt_wav" in row:
                audio = Path(row["prompt_wav"])
                _require(not audio.is_absolute() and ".." not in audio.parts, "use local relative prompt audio")
                row["prompt_wav"] = path.parent / audio
                _require(_stamp(row["prompt_wav"])[0] <= 64 << 20, "oversized calibration prompt")
            rows.append(row)
    _require(rows and stamp == _stamp(path), "empty or changed calibration corpus")
    return rows


def _registered(inventory, requests, voice_pack=None, voice_pack_sha256=None):
    """Map prevalidated synthesis requests to the exact prompt tokens used by the engine."""
    from models.cosyvoice2.frontend import Prompt
    from models.cosyvoice2.voice_pack import read_pack
    from models.cosyvoice2.weights import load_speakers

    voices = {k: Prompt.from_table(v) for k, v in load_speakers(inventory).items()}
    if voice_pack is not None:
        _require(voice_pack_sha256 is not None, "registered calibration needs a voice pack pin")
        packed = read_pack(inventory, voice_pack, sha256=voice_pack_sha256)
        _require(not (voices.keys() & packed.keys()), "conflicting calibration voices")
        voices.update(packed)
    else:
        _require(voice_pack_sha256 is None, "missing calibration voice pack")
    rows = []
    for request in requests:
        name, mode = request["voice"], request["mode"]
        _require(name in voices, "unregistered calibration voice")
        prompt = voices[name]
        _require(mode in ("zero_shot", "cross_lingual", "instruct2", "sft")
                 and bool(prompt.speech) == (mode != "sft"), "wrong calibration voice type")
        row = dict(text=request["text"], text_frontend=True, seed=request["seed"],
                   text_language=request.get("text_language", "auto"))
        if mode == "zero_shot":
            _require(prompt.text, "missing calibration prompt text")
            row["_prompt_tokens"] = (prompt.text, prompt.speech)
        elif mode == "instruct2":
            row["instruct_text"] = request["instruct_text"]
            # Request length is in Unicode characters. Byte-level BPE may
            # retain all four bytes of each character as distinct tokens.
            row["_instruction_limit"] = 4096
        rows.append(row)
    _require(rows, "empty calibration orders")
    return rows


class Observation:
    """Track peaks on all tokens and a bounded uniform sample for sensitivity fitting."""
    def __init__(self, limit):
        import torch
        self.rng = torch.Generator().manual_seed(917)
        self.count, self.limit = 0, limit
        self.peak = self.values = self.priority = None

    def __call__(self, _, args):
        import torch
        x = args[0].detach().reshape(-1, args[0].shape[-1]).float()
        self.count += len(x)
        peak = x.abs().amax(0)
        self.peak = peak if self.peak is None else self.peak.maximum(peak)
        priority = torch.rand(len(x), generator=self.rng)
        if self.values is not None:
            priority = torch.cat((self.priority, priority))
            x = torch.cat((self.values, x))
        self.priority, keep = priority.topk(min(len(priority), self.limit))
        self.values = x.index_select(0, keep)


def collect(lm, inventory, rows, steps, samples, *, lexicon=None):
    """Use the runtime tokenizer, prompt extractor and sampler, without Flow/HiFT."""
    import torch
    from models.cosyvoice2.quantization import projections

    text, frontend = Text(inventory, lexicon=lexicon), None
    observations = {k: Observation(samples) for k, _ in projections(lm)}
    handles = [op.register_forward_pre_hook(observations[k]) for k, op in projections(lm)]
    digest = hashlib.sha256()
    count = 0
    try:
        for row in rows:
            enabled = row["text_frontend"]
            prefix, speech = [], []
            if "_prompt_tokens" in row:
                prefix, speech = row["_prompt_tokens"]
            elif "prompt_wav" in row:
                from models.cosyvoice2.frontend import AcousticFrontend
                if frontend is None:
                    frontend = AcousticFrontend(inventory)
                prompt = row["prompt_text"]
                prefix = text.encode(normalize(prompt) if enabled else prompt)
                _require(1 <= len(prefix) <= 1024, "invalid prompt token length")
                speech = frontend.extract(prefix, row["prompt_wav"]).speech
            elif "instruct_text" in row:
                direction = instruction_prefix(row["instruct_text"], enabled)
                prefix = text.encode(direction)
                limit = row.get("_instruction_limit", 1024) + int(direction != row["instruct_text"])
                _require(1 <= len(prefix) <= limit, "invalid instruction token length")
            for i, ids in enumerate(text.segments(row["text"], enabled, language=row.get("text_language", "auto"))):
                _require(count < 4096, "too many calibration segments")
                count += 1
                seed = (row["seed"] + i) % 2**63
                decoded = []
                if steps:
                    rng = torch.Generator().manual_seed(seed)
                    with closing(lm.generate([(ids, prefix, speech, rng)])) as generation:
                        for result in generation:
                            token = result[0]
                            if isinstance(token, Exception):
                                raise token
                            decoded.append(token)
                            if len(decoded) > steps:
                                break
                else:
                    features = lm.prefix(ids, prefix, speech).unsqueeze(0)
                    lm(features, lm.cache(features.shape[1]))
                # Bind effective token sequences, never retain or print them.
                digest.update(json.dumps([ids, prefix, speech, seed, decoded]).encode("ascii"))
    finally:
        for hook in handles:
            hook.remove()
    seen = {obs.count for obs in observations.values()}
    _require(count > 0 and len(seen) == 1 and min(seen) > 0, "incomplete Qwen calibration coverage")
    return observations, count, digest.hexdigest()


def gain_for(activation, weight, alpha):
    """Power-of-two SmoothQuant input multiplier. Weight columns use its reciprocal."""
    import torch
    active = (activation > 0) & (weight > 0)
    scores = (1-alpha) * weight.clamp_min(1e-12).log2() - alpha * activation.clamp_min(1e-12).log2()
    if not active.any():
        return torch.ones_like(activation)
    scores = scores - scores[active].median()
    return torch.where(active, scores.round().clamp(-6, 6).exp2(), 1.)


def fit(lm, observations, precision, alpha):
    """Evaluate fixed whole-layer inputs. This local error is not an audio metric."""
    import torch
    from models.cosyvoice2.quantization import DTYPES, W8A8Linear, projections

    choices = (None, .25, .5, .75) if alpha == "auto" else (None, float(alpha))
    gains, total, selected = {}, {}, {}
    for key, op in projections(lm):
        obs = observations[key]
        _require(torch.isfinite(obs.peak).all(), "non-finite Qwen activation")
        reference = op(obs.values)
        columns = op.weight.abs().amax(0)
        best = math.inf
        for option in choices:
            gain = None if option is None else gain_for(obs.peak, columns, option)
            candidate = W8A8Linear(op, DTYPES[precision], gain=gain, simulate=True)
            error = float((candidate(obs.values)-reference).square().sum())
            _require(math.isfinite(error), "invalid W8A8 calibration result")
            if option is None:
                baseline = error
            if error < best or alpha != "auto":
                best, chosen = error, option
                gains[key] = torch.ones_like(columns) if gain is None else gain
        label = "unit" if chosen is None else str(chosen)
        selected[label] = selected.get(label, 0) + 1
        layer = int(key.partition(".")[0])
        record = total.setdefault(layer, [0., 0., 0.])
        record[0] += float(reference.square().sum())
        record[1] += baseline
        record[2] += best

    def report(entries):
        power, baseline, chosen = map(sum, zip(*entries))
        _require(math.isfinite(power) and power > 0, "empty calibration projection")
        return {"unit_relative_l2": math.sqrt(baseline / power), "selected_relative_l2": math.sqrt(chosen / power)}
    stats = report(total.values())
    stats["per_layer"] = {i: report([entry]) for i, entry in total.items()}
    stats["choices"] = selected
    return gains, stats


def calibrate(model_dir, corpus, output, *, precision="bf16", alpha="auto", steps=8, samples=64,
              trusted_frontends=None, _requests=None, voice_pack=None, voice_pack_sha256=None,
              lexicon=None, lexicon_sha256=None):
    import torch
    from models.cosyvoice2.llm import Qwen
    from models.cosyvoice2.quantization import calibration_bytes, read_calibration, DTYPES
    from models.cosyvoice2.pronunciation import optional_lexicon
    dictionary = optional_lexicon(lexicon, lexicon_sha256)
    from models.cosyvoice2.weights import load_state

    target = Path(output).absolute()
    _require(target.suffix == ".safetensors" and not target.exists() and not target.is_symlink()
             and target.resolve() == target and not target.is_relative_to(ROOT) and
             not target.is_relative_to(Path(model_dir).resolve()), "use a new .safetensors outside source and model")
    _require(precision in DTYPES and type(steps) is int and 0 <= steps <= 256 and
             type(samples) is int and 1 <= samples <= 256 and
             (alpha == "auto" or (type(alpha) in (float, int, str) and 0 <= float(alpha) <= 1)),
             "invalid W8A8 calibration options")
    inv = inspect_model(model_dir, trusted_frontends=trusted_frontends)
    if _requests is not None:
        _require(corpus is None, "choose one calibration source")
        rows = _registered(inv, _requests, voice_pack, voice_pack_sha256)
    else:
        _require(corpus is not None and voice_pack is None and voice_pack_sha256 is None,
                 "expected calibration corpus")
        rows = examples(corpus)
    with torch.inference_mode():
        lm = Qwen({k: v.float() for k, v in load_state(inv, "llm").items()}).eval()
        observations, segments, corpus_id = collect(lm, inv, rows, steps, samples, lexicon=dictionary)
        gains, stats = fit(lm, observations, precision, alpha)
        tokens = next(iter(observations.values())).count
        data = calibration_bytes(lm, inv, precision, gains, corpus_id=corpus_id, rows=len(rows), tokens=tokens)
        digest = hashlib.sha256(data).hexdigest()
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as folder:
            part = Path(folder) / "calibration.safetensors"
            with os.fdopen(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
                stream.write(data)
            _, calibration_id = read_calibration(lm, inv, precision, part, digest)
            inv.verify()
            os.link(part, target, follow_symlinks=False)
    return dict(model_id=inv.model_id, precision=precision, rows=len(rows), segments=segments,
                observed_tokens=tokens, calibration_id=calibration_id, sha256=digest, fit=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--lexicon", type=Path)
    parser.add_argument("--lexicon-sha256")
    parser.add_argument("--corpus", type=Path, required=True, help="UTF-8 JSONL with local calibration examples")
    parser.add_argument("--output", type=Path, required=True, help="new calibration .safetensors path")
    parser.add_argument("--precision", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--alpha", default="auto", help="auto tunes each projection, or give one exponent in [0,1]")
    parser.add_argument("--steps", type=int, default=8, help="maximum decode inputs per segment, 0 for prefill only")
    parser.add_argument("--samples", type=int, default=64, help="maximum sampled inputs per projection")
    parser.add_argument("--threads", type=int, default=2, help="CPU threads")
    parser.add_argument("--campplus-sha256")
    parser.add_argument("--speech-tokenizer-sha256")
    args = parser.parse_args()
    if not 1 <= args.threads <= 256:
        parser.error("threads must be between 1 and 256")
    import torch
    torch.set_num_threads(args.threads)
    pins = {"campplus.onnx": args.campplus_sha256, "speech_tokenizer_v2.onnx": args.speech_tokenizer_sha256}
    try:
        result = calibrate(args.model_dir, args.corpus, args.output,
                           precision=args.precision, alpha=args.alpha, steps=args.steps, samples=args.samples,
                           lexicon=args.lexicon, lexicon_sha256=args.lexicon_sha256,
                           trusted_frontends={k: v for k, v in pins.items() if v is not None})
    except (ValueError, OSError, RuntimeError, ImportError, OverflowError) as exc:
        parser.exit(1, "Calibration failed (" + type(exc).__name__ + "). Verify inputs, model ID and output path.\n")
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
