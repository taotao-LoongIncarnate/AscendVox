"""Merge one local PEFT LoRA into a verified Whisper registration. No PEFT or model code is run."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from functools import partial
import json
import math
import os
from pathlib import Path
import re
from typing import NamedTuple
import zlib

from .registry import (SIZES, _publish, pieces, plan_import, regfile, registration_path,
                       source_stamp, tensor_header, verify)
from .shape import digest, identity, load, require

CONFIG = "adapter_config.json"
WEIGHTS = "adapter_model.safetensors"
TORCH_WEIGHTS = "adapter_model.bin"
LINEAR = re.compile(r"model\.(encoder|decoder)\.layers\.([0-9]+)\."
                    r"(?:(?:self_attn|encoder_attn)\.(?:q|k|v|out)_proj|fc[12])")
KEY = re.compile(r"(base_model\.model\.)?(model\..+)\.lora_([AB])(\.default)?\.weight")
# Extra PEFT operations need their own derivation, even when tensor names look compatible.
EMPTY = {"modules_to_save", "layer_replication",
         "trainable_token_indices", "target_parameters", "megatron_config", "loftq_config",
         "eva_config", "corda_config", "alora_invocation_tokens", "arrow_config", "lora_variant"}
INACTIVE = {"use_dora", "use_qalora", "fan_in_fan_out", "ensure_weight_tying"}
PLAIN = {"peft_type", "peft_version", "task_type", "auto_mapping", "r", "lora_alpha",
         "rank_pattern", "alpha_pattern", "exclude_modules",
         "target_modules", "use_rslora", "bias", "lora_bias", "layers_to_transform", "layers_pattern",
         "base_model_name_or_path", "revision", "inference_mode", "init_lora_weights",
         "lora_dropout", "megatron_core", "qalora_group_size"}


class Setting(NamedTuple):
    rank: int
    alpha: float
    scale: float


class Matrix(NamedTuple):
    path: Path
    offset: int
    length: int
    dtype: str
    shape: tuple
    crc: int | None = None
    transpose: bool = False


class Delta(NamedTuple):
    base: tuple
    a: tuple
    b: tuple
    scale: float
    shape: tuple


class Bias(NamedTuple):
    base: tuple
    replacement: Matrix | None
    delta: Matrix | None
    scale: float
    shape: tuple


def setting(r, alpha, rs):
    require(type(r) is int and 1 <= r <= 1024 and type(alpha) in (int, float)
            and 0 < alpha <= 1e9 and type(rs) is bool, "invalid LoRA rank, alpha or scaling")
    scale = alpha / (math.sqrt(r) if rs else r)
    require(scale >= 2**-149, "LoRA scale is too small for FP32")
    return Setting(r, float(alpha), scale)


def recipe(config, family, multilingual):
    require(type(config) is dict and config.get("peft_type") == "LORA", "expected PEFT LORA")
    require(set(config) <= PLAIN | EMPTY | INACTIVE, "unknown adapter options, export plain LoRA")
    require(all(config.get(k) in (None, {}, []) for k in EMPTY)
            and all(config.get(k) is False or config.get(k) is None for k in INACTIVE),
            "unsupported LoRA variant or extra parameters")
    require(config.get("bias")!="lora_only",
            "PEFT bias=lora_only may omit trained base biases, export full weights or a complete bias=all adapter")
    require(config.get("bias","none") in ("none","all") and
            (config.get("lora_bias") is None or type(config["lora_bias"]) is bool), "invalid LoRA bias options")
    require(config.get("task_type") in (None, "SEQ_2_SEQ_LM"), "incompatible adapter task")
    auto = config.get("auto_mapping")
    require(auto is None or auto == {"base_model_class":"WhisperForConditionalGeneration",
                                    "parent_library":"transformers.models.whisper.modeling_whisper"},
            "unsupported adapter class mapping")
    init = config.get("init_lora_weights", True)
    require(type(init) is bool or (init == "gaussian" and not config.get("lora_bias")),
            "export LoRA with an unmodified base and supported bias initialization")
    default = setting(config.get("r"), config.get("lora_alpha"), config.get("use_rslora", False))
    base = config.get("base_model_name_or_path")
    require(base is None or type(base) is str, "invalid base name")
    # A known architecture mismatch is fatal. A name alone can never authenticate weights.
    if base and base.startswith("openai/whisper-"):
        expected = base[len("openai/whisper-"):]
        english = expected.endswith(".en")
        expected = expected.removesuffix(".en")
        if expected in ("large", "large-v1", "large-v2"):
            expected = "large-v1/v2"
        require(expected == family and english == (not multilingual), "declared OpenAI base differs from registration")
    return default


def _names(names):
    require(type(names) is list and 0 < len(names) <= 2048
            and all(type(m) is str and 0 < len(m) <= 192 for m in names)
            and len(set(names)) == len(names), "expected a list of distinct linear module names")
    return set(names)


def _suffixes(module):
    fields = module.split(".")
    return {".".join(fields[i:]) for i in range(len(fields))}


def targets(config, parts):
    modules = config.get("target_modules")
    every = modules == "all-linear"
    wanted = set() if every else _names(modules)
    excluded = config.get("exclude_modules")
    omit = set() if excluded in (None, []) else _names(excluded)
    layers = config.get("layers_to_transform")
    if type(layers) is int:
        layers = [layers]
    require(layers is None or (not every and type(layers) is list and layers and
            all(type(i) is int and i >= 0 for i in layers) and len(layers) == len(set(layers))),
            "invalid selected layers")
    patterns = config.get("layers_pattern")
    if type(patterns) is str:
        patterns = [patterns]
    if patterns is not None:
        patterns = {p.replace(r"\.", ".") for p in _names(patterns)}
        require(layers is not None and patterns <= {"layers", "encoder.layers", "decoder.layers"},
                "unsupported layers pattern")
    selected, matched, removed, covered = set(), set(), set(), set()
    for key in parts:
        name = key.removesuffix(".weight")
        match = LINEAR.fullmatch(name)
        if not match:
            continue
        stack, index = match.groups()
        layer = int(index)
        if layers is not None and layer not in layers:
            continue
        if patterns and not patterns.intersection(("layers", stack + ".layers")):
            continue
        suffixes = _suffixes(name)
        matches = wanted & suffixes
        if not every and not matches:
            continue
        matched.update(matches)
        if omit & suffixes:
            removed.update(omit & suffixes)
            continue
        selected.add(name)
        covered.add(layer)
    require(matched == wanted, "target_modules contains a missing or unsupported linear module")
    require(removed == omit, "exclude_modules contains a module outside the chosen targets")
    require(selected, "no active LoRA targets after layer selection and exclusions")
    require(layers is None or covered == set(layers), "a requested layer has no active LoRA targets")
    return selected


def _overrides(mapping, label, suffixes, selected):
    """Resolve PEFT's literal suffix subset without compiling customer-supplied expressions."""
    if mapping is None:
        return {}
    require(type(mapping) is dict and len(mapping) <= 2048, "invalid " + label)
    resolved = {}
    for raw, value in mapping.items():
        require(type(raw) is str and 0 < len(raw) <= 192, "invalid " + label + " name")
        key = raw.removeprefix("^").removesuffix("$").replace(r"\.", ".")
        if raw.startswith("^"):
            matches = {key} if key in selected else set()
        else:
            matches = suffixes.get(key)
        require(matches, label + " must name an active module or a literal dotted suffix")
        for module in matches:
            # PEFT takes the first match, but serializing JSON may reorder keys.
            # Reject conflicts even if the serialized order happens to look unambiguous.
            require(module not in resolved or (type(value) is type(resolved[module]) and value == resolved[module]),
                    "conflicting " + label + " settings")
            resolved[module] = value
    return resolved


def settings(config, selected, default):
    suffixes = {}
    for module in selected:
        for key in _suffixes(module):
            suffixes.setdefault(key, set()).add(module)
    ranks = _overrides(config.get("rank_pattern"), "rank_pattern", suffixes, selected)
    alphas = _overrides(config.get("alpha_pattern"), "alpha_pattern", suffixes, selected)
    rs = config.get("use_rslora", False)
    return {m:setting(ranks.get(m, default.rank), alphas.get(m, default.alpha), rs) for m in selected}


def describe_settings(options, default):
    groups = Counter(options.values())
    ranks = {s.rank for s in groups}
    scales = {s.scale for s in groups}
    return dict(rank=next(iter(ranks)) if len(ranks)==1 else None,
                scale=next(iter(scales)) if len(scales)==1 else None,
                defaults=default._asdict(), target_settings_sha256=identity(options),
                effective_settings=[dict(s._asdict(), targets=groups[s]) for s in sorted(groups)])


def matrix_table(path, *, verify_crc=False):
    if path.name == TORCH_WEIGHTS:
        from .torch_zip import archive
        return {k: Matrix(file, offset, length, dtype, dims, crc, transpose)
                for k, (file, offset, length, dtype, crc, transpose, dims)
                in archive(path, None, verify_crc=verify_crc).items()}
    header, start = tensor_header(path)
    table = {}
    for key, item in header.items():
        a, b = item["data_offsets"]
        table[key] = Matrix(path, start+a, b-a, item["dtype"], tuple(item["shape"]))
    return table


def matrices(path, options, parts, *, verify_crc=False, bias="none", lora_bias=False):
    header = matrix_table(path, verify_crc=verify_crc)
    require(bias in ("none","all") and type(lora_bias) is bool, "invalid LoRA bias options")
    types = Counter(value.dtype for value in header.values())
    first = next((m for name in header if (m:=KEY.fullmatch(name))), None)
    require(first and options, "expected one A/B pair for every target")
    parent, suffix = first[1] or "", first[4] or ""

    def take(name, shape, role):
        value = header.pop(parent+name,None)
        require(value is not None, "unexpected adapter tensor set, missing or inconsistent LoRA "+role+" for "+name)
        require(value.shape==shape, f"wrong LoRA {role} dimensions for {name}, expected {shape}")
        return value

    merged = parts.copy()
    for module, option in options.items():
        name = module+".weight"
        nout, nin = parts[name][-1]
        a = take(module+".lora_A"+suffix+".weight",(option.rank,nin),"rank or linear")
        b = take(module+".lora_B"+suffix+".weight",(nout,option.rank),"rank or linear")
        merged[name] = Delta(parts[name],a,b,option.scale,parts[name][-1])
        require(not lora_bias or module+".bias" in parts, "lora_bias requires a base bias on every target, missing "+module)

    # bias=all stores the trained value of every base bias, including non-target
    # layers. lora_bias stores an independent, scaled addition for each B matrix.
    for name, base in parts.items():
        if not name.endswith(".bias"):
            continue
        module = name.removesuffix(".bias")
        opt = options.get(module)
        if bias=="none" and not (lora_bias and opt):
            continue
        shape = base[-1]
        require(len(shape)==1 and (not opt or shape==(parts[module+".weight"][-1][0],)),
                "invalid registered bias dimensions")
        replacement, delta = None, None
        if bias=="all":
            key = module+".base_layer.bias" if opt else name
            replacement = take(key,shape,"base bias")
        if lora_bias and opt:
            delta = take(module+".lora_B"+suffix+".bias",shape,"B bias")
        merged[name] = Bias(base,replacement,delta,opt.scale if delta else 0.,shape)
    require(bias!="all" or any(isinstance(v,Bias) for v in merged.values()), "base has no bias tensors")
    require(not header, "unexpected adapter tensor or duplicate LoRA alias")
    return merged, dict(types)


def bias_summary(parts):
    rows = {k:(v.replacement is not None,v.delta is not None) for k,v in parts.items() if isinstance(v,Bias)}
    if not rows:
        return {}
    base = sum(x[0] for x in rows.values())
    additions = sum(x[1] for x in rows.values())
    return dict(bias="all" if base else "none",lora_bias=bool(additions),
                base_bias_tensors=base,lora_bias_tensors=additions,bias_targets_sha256=identity(rows),
                rank_one_policy="outer_product")


def wide(matrix):
    import numpy as np
    path, offset, length, dtype, dims, crc, transpose = Matrix(*matrix)
    with path.open("rb") as source:
        source.seek(offset)
        raw = source.read(length)
    require(len(raw) == length == math.prod(dims)*SIZES[dtype], "truncated LoRA tensor")
    require(crc is None or zlib.crc32(raw) == crc, "LoRA storage CRC mismatch")
    # Adaptation factors enter B @ A in their original precision. The model
    # importer's block reader would round F32 and BF16 to FP16 too early.
    if dtype == "BF16":
        values = (np.frombuffer(raw,dtype="<u2").astype("<u4") << 16).view("<f4")
    else:
        values = np.frombuffer(raw,dtype={"F32":"<f4","F16":"<f2"}[dtype]).astype("<f4",copy=False)
    require(np.isfinite(values).all(), "non-finite LoRA matrix")
    # Feed BLAS the same layout for logically identical matrices from either container.
    return np.ascontiguousarray(values.reshape(dims, order="F" if transpose else "C"))


def _finish(values, base, changes):
    import numpy as np
    require(np.isfinite(values).all() and np.abs(values).max()<=65504, "non-finite or overflowing merged weight")
    rounded = values.astype("<f2")
    if changes is not None:
        # Preserve PEFT's bytes, including -0 + 0 becoming +0. Both
        # operands are finite, so only signed zeros compare equal with different bits.
        numeric = int(np.count_nonzero(rounded!=base))
        bitwise = int(np.count_nonzero(rounded.view("<u2")!=base.view("<u2")))
        changes["numeric"] += numeric
        changes["signed_zero"] += bitwise-numeric
    return rounded.tobytes()


def merged_blocks(item, *, changes=None, rank_one_outer=False):
    if isinstance(item,Bias):
        import numpy as np
        require(item.base[3]=="F16" and item.base[-1]==item.shape, "expected registered FP16 bias")
        base = wide(item.base)
        values = wide(item.replacement) if item.replacement else base
        if item.delta:
            with np.errstate(over="ignore",invalid="ignore"):
                values = values + wide(item.delta)*np.float32(item.scale)
        yield _finish(values,base.astype("<f2"),changes)
        return
    if not isinstance(item, Delta):
        yield from pieces(item)
        return
    import numpy as np
    a, b = wide(item.a), wide(item.b)
    nout, nin = item.shape
    path, offset, length, dtype, dims = item.base
    require(dtype == "F16" and dims == item.shape and length == 2*nout*nin, "expected registered FP16 base")
    # Limit each FP32 update tile to 4 MiB. Never instantiate an entire model in RAM.
    rows = max(1, (1<<20)//nin)
    with path.open("rb") as source:
        source.seek(offset)
        for first in range(0,nout,rows):
            last = min(nout,first+rows)
            raw = source.read((last-first)*nin*2)
            require(len(raw) == (last-first)*nin*2, "truncated base matrix")
            base = np.frombuffer(raw,dtype="<f2").reshape(last-first,nin)
            with np.errstate(over="ignore", invalid="ignore"):
                # Preserve the original A/B-only merge contract and its registered IDs.
                # For newly supported biased adapters, compute rank one as a pure outer
                # product. A +0 accumulator in GEMM can erase the sign of a -0 product.
                if rank_one_outer and a.shape[0]==1:
                    delta = b[first:last]*a
                else:
                    delta = b[first:last] @ a
                delta *= np.float32(item.scale)
                delta += base
            yield _finish(delta,base,changes)


def merge_adapter(registered, adapter, registry=None, *, expected_id=None, expected_adapter_id=None, check=False):
    """A registered FP16 base defines the exact addition point. No remote lookup or custom modeling code."""
    base = registration_path(registered, expected_id)
    folder = Path(adapter).expanduser()
    require(folder.is_dir() and not folder.is_symlink(), "expected a local adapter directory")
    folder = folder.resolve(strict=True)
    config = regfile(folder/CONFIG)
    files = [folder/n for n in (WEIGHTS, TORCH_WEIGHTS) if (folder/n).exists() or (folder/n).is_symlink()]
    require(len(files) == 1, "use a dedicated directory with one adapter_model.safetensors or adapter_model.bin")
    weights = regfile(files[0])
    require(type(check) is bool and (check or registry is not None), "choose a registry or --check")
    allowed = {CONFIG, weights.name, "README.md","LICENSE","LICENSE.txt",".gitattributes","NOTICE","NOTICE.txt"}
    require(all(not p.is_symlink() and ((p.name in allowed and p.is_file())
                or (p.name == ".cache" and p.is_dir())) for p in folder.iterdir()),
            "use a dedicated adapter directory without other weights, code or tokenizer files")
    snap = base/"snapshot"
    require(snap.is_dir() and not snap.is_symlink(), "expected an unlinked base snapshot")
    def stamp():
        return source_stamp(base), source_stamp(snap), source_stamp(folder)
    before = stamp()
    card, snap = verify(base, expected_id)
    imp = plan_import(snap, sorted(card["spec"]["prompts"]))
    cfg = load(config, 1<<20)
    default = recipe(cfg, imp.geometry.family(), imp.spec.get("multilingual",True))
    wanted = targets(cfg, imp.parts)
    options = settings(cfg, wanted, default)
    parts, types = matrices(weights, options, imp.parts, verify_crc=check,
                            bias=cfg.get("bias","none"),lora_bias=cfg.get("lora_bias") is True)
    config_pin, file_pin = digest(config), digest(weights)
    key = "lora-"+identity({CONFIG:config_pin, weights.name:file_pin})
    require(expected_adapter_id is None or expected_adapter_id == key, "different adapter requested")
    require(before == stamp(), "adapter or base changed during inspection")
    proof = dict(base_id=card["model_id"], adapter_id=key, adapter_sha256=file_pin,
                 adapter_format="torch-zip" if weights.name == TORCH_WEIGHTS else "safetensors",
                 adapter_file=weights.name,
                 adapter_config_sha256=config_pin, targets=len(wanted), **describe_settings(options, default),
                 scaling="alpha_over_sqrt_rank" if cfg.get("use_rslora") else "alpha_over_rank",
                 adapter_dtypes=types, target_names_sha256=identity(sorted(wanted)), **bias_summary(parts),
                 training_base_provenance_verified=False)
    if check:
        return dict(proof, check="structure_and_file_digests", merged=False)
    root = Path(registry).resolve()
    require(not root.is_relative_to(base) and not root.is_relative_to(folder),
            "keep output registry separate from the input model and adapter")
    changes = Counter()
    reader = partial(merged_blocks,changes=changes,rank_one_outer=proof.get("rank_one_policy")=="outer_product")
    candidate = replace(imp,format="peft-lora",parts=parts,read=reader,
                        sources=imp.sources|{weights})
    out = _publish(candidate, root, lambda: stamp() == before)
    changed = out["model_id"] != card["model_id"]
    if not changed:
        out["warnings"].append("adapter has no effect after FP16 rounding")
    elif not changes["numeric"] and changes["signed_zero"]:
        out["warnings"].append("only FP16 signed zeros changed, no numerical weight change")
    return dict(out, **proof, merged=True, changed=changed, numeric_changes=changes["numeric"],
                signed_zero_changes=changes["signed_zero"],
                weight_transform="registered_fp16_with_bias_plus_lora_fp32_to_fp16" if "bias" in proof
                                 else "registered_fp16_plus_lora_fp32_to_fp16")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="asr.py merge-adapter", description=__doc__, allow_abbrev=False)
    parser.add_argument("--registered", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True,
                        help="local PEFT config with one adapter_model.safetensors or adapter_model.bin (torch ZIP)")
    parser.add_argument("--expect-id", help="expected full registered base ID")
    parser.add_argument("--expect-adapter-id", help="adapter ID from a trusted --check")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--registry",type=Path)
    action.add_argument("--check",action="store_true",help="verify base, adapter layout and file hashes only")
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        out = merge_adapter(args.registered,args.adapter,args.registry,expected_id=args.expect_id,
                            expected_adapter_id=args.expect_adapter_id,check=args.check)
        print(json.dumps(out,sort_keys=True,ensure_ascii=False,allow_nan=False))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0
