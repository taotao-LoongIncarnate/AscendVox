"""Convert a validated local CosyVoice 2 model to a separate safetensors directory."""
import argparse
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.cosyvoice2.inventory import PARTS, QUANTIZATION, inspect_model
from models.cosyvoice2.weights import HEAD, PROJECTIONS, load_speakers, load_state, quantize_rows


def _save(inv, part, destination, quantize):
    import torch
    from safetensors.torch import load_file, save_file

    state = load_state(inv, part)
    if part == "llm":
        del state[HEAD]  # tied to EMBED by construction
    info = {}
    metadata = None
    if quantize:
        metadata = {"ascendvox_quantization": QUANTIZATION}
        power = error = 0.0
        for key in PROJECTIONS:
            weight = state[key]
            q, scale = quantize_rows(weight)
            state[key], state[key + ".scale"] = q, scale
            power += weight.double().square_().sum().item()
            error += (weight.double() - (q.float() * scale[:, None])).square_().sum().item()
        info = dict(matrices=len(PROJECTIONS), relative_l2=math.sqrt(error / power) if power else 0.0)
    path = destination / (part + ".safetensors")
    save_file(state, path, metadata=metadata)
    actual = load_file(path, device="cpu")
    if state.keys() != actual.keys() or not all(
            x.dtype == actual[k].dtype and torch.equal(x, actual[k]) for k, x in state.items()):
        raise ValueError("safetensors round trip failed for " + part)
    info["bytes"] = path.stat().st_size
    return info


def convert(model_dir, output, *, quantize=None, include_speakers=False, trusted_frontends=None):
    """Verify a new, private sibling tree completely before publishing it by local rename."""
    if quantize not in (None, QUANTIZATION):
        raise ValueError("unsupported quantization")
    target = Path(output).expanduser()
    if target.exists() or target.is_symlink():
        raise ValueError("output must not exist")
    target = target.resolve()
    if target.is_relative_to(ROOT) or target.is_relative_to(Path(model_dir).expanduser().resolve()):
        raise ValueError("output must be outside the repository and input model")
    inv = inspect_model(model_dir, trusted_frontends=trusted_frontends)
    if inv.quantization:
        raise ValueError("start from a floating-point checkpoint to avoid requantization")
    source_parts = {inv.component(part) for part in PARTS}
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        build = Path(temp) / "export"
        build.mkdir(mode=0o700)
        copied = {}
        speakers = "absent"
        for asset in inv.files:
            name = asset.name
            if name in source_parts:
                continue
            if name == "spk2info.pt":
                if not include_speakers:
                    speakers = "excluded"
                    continue
                load_speakers(inv)
                speakers = "included"
            dest = build / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(inv.path(name), dest)
            dest.chmod(0o600)
            copied[name] = asset.sha256

        stats = {part: _save(inv, part, build, part == "llm" and quantize) for part in PARTS}
        result = inspect_model(build, trusted_frontends=trusted_frontends)
        pins = {asset.name: asset.sha256 for asset in result.files}
        if any(pins.get(k) != digest for k, digest in copied.items()) or result.quantization != quantize:
            raise ValueError("converted artifacts differ from the plan")
        for part in PARTS:
            load_state(result, part)
        inv.verify()
        if target.exists() or target.is_symlink():
            raise ValueError("output already exists")
        build.rename(target)
    return dict(source=inv.model_id, output=result.model_id, speakers=speakers,
                quantization=quantize, components=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--quantize", choices=[QUANTIZATION], help="Lossy storage only. Decode to FP32 at load.")
    parser.add_argument("--include-speakers", action="store_true", help="Also copy the private spk2info.pt table")
    parser.add_argument("--campplus-sha256", help="Trusted SHA-256 for a reviewed custom CAMPPlus graph")
    parser.add_argument("--speech-tokenizer-sha256", help="Trusted SHA-256 for a reviewed custom tokenizer graph")
    args = parser.parse_args()
    pins = {"campplus.onnx": args.campplus_sha256, "speech_tokenizer_v2.onnx": args.speech_tokenizer_sha256}
    try:
        result = convert(args.model_dir, args.output, quantize=args.quantize, include_speakers=args.include_speakers,
                         trusted_frontends={k: v for k, v in pins.items() if v is not None})
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, ImportError, OSError) as exc:
        parser.exit(1, f"Cannot convert CosyVoice 2: {exc}\n")


if __name__ == "__main__":
    main()
