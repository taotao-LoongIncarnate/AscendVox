"""Identify one local CosyVoice 2 input. Default to a read-only report, never auto-select a base."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.graph import fingerprint
from models.cosyvoice2 import inventory as inv, weights
from tools import cv2_dequant as w4, cv2_gguf as gguf, cv2_import as native, cv2_mlx as mlx
from tools.cv2_fetch import MODEL_ID

_ROLES = (*inv.PARTS, "hifigan")
_SUFFIXES = (".pt", ".safetensors", native._INDEX)
_HINTS = {
    "usage": "Use --help. Select a local --source and supply only flags applicable to that format.",
    "path": "Use independent local inputs without symlinks, scripts or special files.",
    "output": "Choose a new --output outside the repository and both inputs, with an existing parent.",
    "checksums": "Check SHA256SUMS. List each included model asset once, with its matching SHA-256 digest.",
    "mixed": "Separate exports. Keep only their required files and indexed shards in a clean directory.",
    "unknown": "Supply a complete SDK directory, an export with its config, or one supported checkpoint.",
    "gguf_selection": "Pass one reviewed .gguf file explicitly as --source.",
    "component": "Select one checkpoint and declare --component llm, flow, hift or hifigan for an unnamed .pt.",
    "conflict": "Remove duplicate or conflicting components and check the declared checkpoint role.",
    "native": "Check the complete component ABI or supply the adapter or quantized export directory instead.",
    "adapter": "Supply a complete, ordinary PEFT Qwen2 LoRA export and check its training base.",
    "grpo": "Supply the merged CV2 GRPO Qwen2 export including vocabulary, merges and special tokens.",
    "w4": "Use a complete AWQ GEMM, GPTQ or bitsandbytes NF4, FP4 or INT8 export with matching configuration.",
    "mlx": "Use the reviewed MLX W4 layout. For a compatible fine-tune supply a trusted --weights-sha256.",
    "gguf": "Use a reviewed Tinysoft or Vokra GGUF. Only partial Tinysoft exports require --gguf-base-bias.",
    "sdk": "Verify the complete SDK inventory, tokenizer and trusted ONNX digests before --analyze.",
    "direct": "This is a complete directory. Omit --output and base options. Use --analyze for tensor checks.",
    "base": "Provide --model-dir and the matching training record --base-id for a verified floating SDK base.",
    "official": "Use the pinned official floating base and built-in frontends for this release.",
    "identity": "Check --input-id against a fresh report of the same files and format.",
    "analysis": "Strict component reload failed. Check the model ABI and registered weight encoding.",
    "dependency": "Use the project's locked CPU dependencies for this operation.",
    "import": "Import failed. Check the selected format, trusted identities, available space and component ABI.",
}


class PrepareError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(_HINTS[code])


def _need(condition, code):
    if not condition:
        raise PrepareError(code)


@dataclass(frozen=True)
class Route:
    format: str
    inputs: tuple[Path, ...]
    layout: str | None = None
    readmes: int = 0
    group_size: int | None = None
    double_quant: bool | None = None


def _entries(root, *, allow_blank=False):
    names = set()
    for path in root.iterdir():
        _need(len(names) < 256 and not path.is_symlink() and
              (path.is_file() or allow_blank and path.name == inv.BLANK.rstrip("/") and path.is_dir()), "path")
        names.add(path.name)
    return names


def _sdk_files(root):
    """inventory.inspect_model pins recognized inputs. Reject unaccounted files before using it."""
    names = _entries(root, allow_blank=True)
    blank = inv.BLANK.rstrip("/")
    _need(blank in names and (root / blank).is_dir(), "sdk")
    files = (names - {blank, "README.md", "SHA256SUMS"}) | {inv.BLANK + name for name in _entries(root / blank)}
    allowed = {*inv._REQUIRED, *inv._OPTIONAL, *inv._FRONTEND, inv._SPEAKERS}
    for part in inv.PARTS:
        variants = {part + suffix for suffix in (".pt", ".safetensors")}
        _need(len(variants & files) == 1, "sdk")
        allowed.update(variants)
    _need(set(inv._REQUIRED + inv._FRONTEND) <= files, "sdk")
    _need(files <= allowed, "mixed")
    return int("README.md" in names)


def _primary(root, names):
    """Count an index and its shards once. Do not take an arbitrary first match."""
    shards = set()
    for name in sorted(names):
        if name.endswith(native._INDEX):
            path = root / name
            _need(inv._stamp(path)[0] <= 2 << 20, "mixed")
            group, _ = native._index(path)
            _need(group.keys() <= names and shards.isdisjoint(group), "mixed")
            shards.update(group)
    return names - shards


def _config(path):
    _need(inv._stamp(path)[0] <= 1 << 20, "unknown")
    obj = inv._json(path.read_bytes())
    _need(not any(obj.get(k) for k in ("auto_map", "trust_remote_code")), "unknown")
    return obj


def _qwen(root, names, cfg):
    """Only a routing decision. The selected importer owns the actual tokenizer and tensor checks."""
    _need(cfg.get("model_type") == "qwen2" and type(cfg.get("tie_word_embeddings")) is bool, "unknown")
    packed = "quantization_config" in cfg
    layout = "cv2" if cfg["tie_word_embeddings"] else "grpo"
    files = _primary(root, names)
    weights_files = {name + ext for name in (("llm", "model") if layout == "cv2" else ("model",))
                     for ext in (".safetensors", native._INDEX)}
    _need(len(files & weights_files) == 1, "mixed")
    required = {"config.json"}
    optional = set()
    group_size = double_quant = None
    if layout == "grpo":
        required.update(("tokenizer_config.json", "vocab.json", "merges.txt"))
        optional.update(("added_tokens.json", "tokenizer.json"))
        _need(cfg.get("vocab_size") in (native._TOTAL, (native._TOTAL + 127) // 128 * 128)
              and cfg.get("eos_token_id") == native._FIRST + native._CODES, "grpo")
    if packed:
        q = cfg["quantization_config"]
        _need(type(q) is dict, "w4")
        if q.get("quant_method") == "bitsandbytes":
            if q.get("load_in_8bit", q.get("_load_in_8bit")) is True:
                fmt = "bnb-int8"
            else:
                _need(q.get("bnb_4bit_quant_type") in ("nf4", "fp4"), "w4")
                fmt = "bnb-" + q["bnb_4bit_quant_type"]
        elif q.get("quant_method") == "awq":
            fmt = "awq-gemm"
        else:
            fmt = q.get("format", q.get("checkpoint_format", "gptq"))
            _need(fmt in ("gptq", "gptq_v2"), "w4")
        spec = _call("w4", w4._spec, q, fmt)
        group_size = spec.group
        if fmt in w4._BNB:
            double_quant = spec.nested
        if fmt in ("gptq", "gptq_v2"):
            optional.add("quantize_config.json")
    else:
        _need(layout == "grpo", "grpo")
        fmt = "grpo"
        optional.add("README.md")
    _need(required <= files and files <= required | optional | weights_files, "mixed")
    return Route(fmt, (root,), layout, int("README.md" in files), group_size, double_quant)


def _route(path):
    if path.is_file():
        if path.suffix == ".gguf":
            return Route("gguf", (path,))
        _need(path.name.endswith(_SUFFIXES), "unknown")
        return Route("native", (path,))
    _need(path.is_dir(), "path")
    names = _entries(path, allow_blank=True)
    notes = int("README.md" in names)
    files = names - {"README.md"}
    if "cosyvoice2.yaml" in names or inv.BLANK.rstrip("/") in names:
        return Route("sdk", (path,), readmes=_sdk_files(path))
    if any(k.endswith(".gguf") for k in names):
        _need(len(files) == 1, "gguf_selection")
        return Route("gguf", (path / next(iter(files)),), readmes=notes)
    if "adapter_config.json" in names:
        _need("config.json" not in names, "mixed")
        return Route("lora", (path,), readmes=notes)
    if "config.json" in names:
        cfg = _config(path / "config.json")
        if cfg.get("model_type") == "cosyvoice2":
            _need(fingerprint(cfg) == fingerprint(mlx._CONFIG), "mlx")
            return Route("mlx", (path,))
        return _qwen(path, names, cfg)
    _need(files and all(k.endswith(_SUFFIXES) for k in files), "unknown")
    primaries = _primary(path, files)
    _need(1 <= len(primaries) <= len(inv.PARTS), "mixed")
    return Route("native", tuple(path / name for name in sorted(primaries)), readmes=notes)


def _shape_role(source):
    """Inspect Safetensors descriptors only. Use the native wrapper rules and ABI fingerprints."""
    from safetensors import safe_open

    shapes, total = {}, 0
    for name, expected in source.groups.items():
        with safe_open(source.inventory.path(name), framework="numpy") as archive:
            keys = set(archive.keys())
            _need((expected is None or keys == expected) and shapes.keys().isdisjoint(keys), "native")
            for key in keys:
                tensor = archive.get_slice(key)
                shapes[key] = tuple(tensor.get_shape())
                total += math.prod(shapes[key]) * w4._BYTES[tensor.get_dtype()]
    _need(source.total is None or source.total == total, "native")
    source.verify()
    matches = []
    for part in inv.PARTS:
        fields = weights._unwrap(shapes, part)
        if fingerprint(fields) == weights._SCHEMA[part]:
            matches.append(part)
        if part == "hift":
            gen = {k.removeprefix("generator."): v for k, v in fields.items() if k.startswith("generator.")}
            disc = sum(k.startswith("discriminator.") for k in fields)
            if disc and len(fields) == len(gen) + disc and fingerprint(gen) == weights._SCHEMA[part]:
                matches.append("hifigan")
    _need(len(matches) == 1, "native")
    return matches[0]


def _components(paths, component):
    _need(component is None or component in _ROLES and len(paths) == 1, "component")
    chosen, digests, declarations = {}, {}, 0
    for path in paths:
        stem = path.name.removesuffix(native._INDEX) if path.name.endswith(native._INDEX) else path.stem
        declared = stem if stem in _ROLES else component
        if path.suffix == ".pt":
            _need(declared, "component")
            declarations += 1
        # LLM has the largest byte limit. Recheck the resolved component's tighter limit below.
        src = native.Source(declared or "llm", path)
        role = declared if path.suffix == ".pt" else _shape_role(src)
        _need(role not in chosen and declared in (None, role) and component in (None, role), "conflict")
        _need(sum(src.assets[k].size for k in src.groups) <= native._LIMITS[role] << 20, "native")
        chosen[role], digests[role] = path, src.hashes
    _need(not {"hift", "hifigan"} <= chosen.keys(), "conflict")
    return chosen, fingerprint(digests), declarations


def _export(kind, path, base):
    src = native.Source(kind, path)
    _need(_entries(path) - {"README.md"} == src.assets.keys(), "mixed")
    cfg = src.json("adapter_config.json" if kind == "lora" else "config.json")
    # A declared ID is only checked for consistency. It never selects or authorizes a base.
    bound = cfg.get("ascendvox_base_id")
    if kind == "lora":
        label = cfg.get("base_model_name_or_path")
        if bound is None and isinstance(label, str) and label.startswith("cv2-"):
            bound = label
    if bound is not None:
        _need(isinstance(bound, str) and re.fullmatch(r"cv2-[a-f0-9]{64}", bound)
              and (base is None or bound == base.model_id), "base")
    if kind == "lora":
        native._lora_spec(cfg, base.model_id if base else bound)
        native._prefixes(cfg)
    elif base is not None:
        native._grpo_vocab(src, base)
    src.verify()
    return fingerprint({kind: src.hashes})


def _call(code, operation, *args, **kwargs):
    """Never propagate parser diagnostics, paths or customer-controlled names to the CLI."""
    try:
        return operation(*args, **kwargs)
    except PrepareError:
        raise
    except ImportError:
        raise PrepareError("dependency") from None
    except Exception:
        raise PrepareError(code) from None


def _sdk(root, report, pins, input_id, analyze):
    model = _call("sdk", inv.inspect_model, root, trusted_frontends=pins)
    sums = root / "SHA256SUMS"
    if sums.exists():
        # Deployment bundles may carry a subset manifest. Compare with the
        # existing inventory, never interpret manifest names as file paths.
        _need(inv._stamp(sums)[0] <= 65536, "checksums")
        pins_by_name = {asset.name: asset.sha256 for asset in model.files}
        checked = 0
        for line in sums.read_bytes().splitlines():
            match = re.fullmatch(rb"([a-f0-9]{64}) [ *](?:\./)?([a-zA-Z0-9_./-]+)", line)
            _need(match and pins_by_name.pop(match[2].decode("ascii"), None) == match[1].decode("ascii"),
                  "checksums")
            checked += 1
        _need(checked > 0, "checksums")
        report["checksums_verified"] = checked
    _need(input_id in (None, model.model_id), "identity")
    report.update(status="inspected", validation="inventory", model_id=model.model_id, input_id=model.model_id,
                  quantization=model.quantization, components=list(inv.PARTS),
                  containers={k: Path(model.component(k)).suffix[1:] for k in inv.PARTS})
    if analyze:
        stats = _call("analysis", weights.analyze_weights, model)
        for asset in model.files:
            _call("analysis", model.path, asset.name)
        report.update(validation="components_reloaded", analysis={
            k: {name: stats[k][name] for name in ("tensors", "parameters", "dtypes", "schema")} for k in inv.PARTS})
    return report


def _publish(route, inputs, target, base, identity, pins, include_speakers, digest, gguf_base_bias):
    common = dict(model_dir=base.root, base_id=base.model_id, output=target)
    path = route.inputs[0]
    if route.format == "gguf":
        return gguf.import_gguf(**common, source=path, input_id=identity, gguf_base_bias=gguf_base_bias)
    common.update(input_id=identity)
    if route.format == "mlx":
        return mlx.import_mlx(**common, source=path, weights_sha256=digest)
    common.update(trusted_frontends=pins, include_speakers=include_speakers)
    if route.format in w4._FORMATS:
        return w4.import_w4(**common, source=path, layout=route.layout, format=route.format)
    return native.import_checkpoints(**common, **inputs)


def prepare(source, output=None, *, model_dir=None, base_id=None, component=None, input_id=None,
            weights_sha256=None, trusted_frontends=None, include_speakers=False, analyze=False, gguf_base_bias=False):
    """Inspect one explicit source. Only an explicit output can publish a derived model."""
    _need(type(analyze) is bool and type(include_speakers) is bool, "usage")
    src = _call("path", native._local, source)
    route = _call("unknown", _route, src)
    kind, path = route.format, route.inputs[0]
    report = dict(format=kind, scope="file" if src.is_file() else "directory", readmes_skipped=route.readmes)
    if route.layout:
        report["layout"] = route.layout
    if kind in w4._FORMATS:
        report["source_quantization"] = dict(method=kind, bits=8 if kind == "bnb-int8" else 4,
                                             group_size=route.group_size)
        if route.double_quant is not None:
            report["source_quantization"]["double_quant"] = route.double_quant
    elif kind == "mlx":
        report["source_quantization"] = dict(method="affine", bits=4, group_size=64)
    _need(component is None or kind == "native", "component")
    _need(weights_sha256 is None or kind == "mlx", "usage")
    _need(type(gguf_base_bias) is bool and (not gguf_base_bias or kind == "gguf"), "usage")
    _need(not include_speakers or output is not None and kind not in ("gguf", "mlx"), "usage")
    if kind == "sdk":
        _need(model_dir is None and base_id is None and output is None, "direct")
        return _sdk(src, report, trusted_frontends, input_id, analyze)

    _need(not analyze, "usage")
    _need((model_dir is None) == (base_id is None) and (output is None or model_dir is not None), "base")
    _need(not trusted_frontends or model_dir is not None, "base")
    if kind in ("gguf", "mlx"):
        _need(not trusted_frontends and base_id in (None, MODEL_ID), "official")
    base = None
    if model_dir is not None:
        _need(isinstance(base_id, str) and re.fullmatch(r"cv2-[a-f0-9]{64}", base_id), "base")
        root = _call("path", native._local, model_dir)
        _need(not src.is_relative_to(root) and not root.is_relative_to(src), "path")
        if output is not None:
            target = _call("output", native._local, output)
            _need(target.parent.is_dir() and not os.path.lexists(target)
                  and not any(target.is_relative_to(p) for p in (ROOT, root, src if src.is_dir() else src.parent)),
                  "output")
        report["readmes_skipped"] += _call("base", _sdk_files, root)
        base = _call("base", inv.inspect_model, root, trusted_frontends=trusted_frontends)
        _need(base.model_id == base_id and base.quantization is None, "base")
        report["base"] = base.model_id

    inputs, identity = {}, None
    digest = mlx.WEIGHTS if weights_sha256 is None else weights_sha256
    if kind == "native":
        inputs, identity, declarations = _call("native", _components, route.inputs, component)
        report["declared_pt_components"] = declarations
        report["source_roles"] = sorted(inputs)
    elif kind in ("lora", "grpo"):
        inputs[kind] = path
        identity = _call("adapter" if kind == "lora" else "grpo", _export, kind, path, base)
    elif kind == "gguf":
        packed = _call("gguf", gguf.GGUFSource, path, gguf_base_bias=gguf_base_bias)
        identity = packed.release.sha256
        report.update(source_format=packed.role, **packed.precision(), **packed.provenance())
    elif kind == "mlx":
        packed = _call("mlx", mlx.MLXSource, path, digest)
        identity = fingerprint(dict(format=mlx._FORMAT, base=MODEL_ID, files=packed.hashes))
    elif kind in w4._FORMATS and base is not None:
        packed = _call("w4", w4.PackedSource, path, base, route.layout, kind)
        identity = fingerprint(dict(format=kind, layout=route.layout, files=packed.hashes))

    _need(input_id is None or input_id == identity, "identity")
    parts = {"hift" if name == "hifigan" else name for name in inputs} if kind == "native" else {"llm"}
    report.update(components=sorted(parts), retained_from_base=sorted(set(inv.PARTS) - parts),
                  input_id=identity, status="identified" if identity else "candidate",
                  validation="source_metadata" if identity else "config_only",
                  required=["--output"] if base else ["--model-dir", "--base-id", "--output"])
    if output is None:
        return report
    _need(base is not None and identity is not None, "base")
    result = _call("import", _publish, route, inputs, target, base, identity, trusted_frontends,
                   include_speakers, digest, gguf_base_bias)
    report.update(status="published", model_id=result["output"], validation="components_reloaded",
                  speakers=result["speakers"], required=[])
    if "hifigan" in inputs:
        report["excluded_discriminator_tensors"] = result["replacements"]["hift"]["excluded_discriminator_tensors"]
    return report


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise PrepareError("usage")


def main(argv=None):
    parser = _Parser(prog="cv2_prepare", description=__doc__, allow_abbrev=False)
    parser.add_argument("--source", required=True, type=Path, help="one local directory, checkpoint or shard index")
    parser.add_argument("--analyze", action="store_true", help="strict CPU reload of complete SDK components")
    parser.add_argument("--component", choices=_ROLES, help="declare a single native checkpoint role")
    parser.add_argument("--model-dir", type=Path, help="verified floating-point base for a derived model")
    parser.add_argument("--base-id", help="training record identity for that base")
    parser.add_argument("--output", type=Path, help="explicitly publish a derived model into a new directory")
    parser.add_argument("--input-id", help="require a previously inspected input identity")
    parser.add_argument("--weights-sha256", help="trusted weight digest for a same-layout MLX fine-tune")
    parser.add_argument("--gguf-base-bias", action="store_true",
                        help="merge the official speech bias for a reviewed partial Tinysoft export")
    parser.add_argument("--campplus-sha256")
    parser.add_argument("--speech-tokenizer-sha256")
    parser.add_argument("--include-speakers", action="store_true", help="copy authorized base speaker records")
    try:
        args = vars(parser.parse_args(argv))
        pins = {"campplus.onnx": args.pop("campplus_sha256"),
                "speech_tokenizer_v2.onnx": args.pop("speech_tokenizer_sha256")}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if args["analyze"] or args["output"] is not None:
                import torch
                torch.set_num_threads(1)
            result = prepare(**args, trusted_frontends={k: v for k, v in pins.items() if v is not None})
        print(json.dumps(result, allow_nan=False, indent=2))
        return 0
    except Exception as exc:
        code = "dependency" if isinstance(exc, ImportError) else "unknown"
        if isinstance(exc, PrepareError):
            code = exc.code
        print(json.dumps({"error": code, "hint": _HINTS[code]}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
