"""Offline conversion of CosyVoice 2 AWQ GEMM, GPTQ and bitsandbytes 4/8-bit exports."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.graph import fingerprint
from models.cosyvoice2 import weights
from models.cosyvoice2.inventory import BLANK, Inventory, _json, _require, inspect_model
from tools import cv2_import as convert
from tools.cv2_fetch import Failure, _install, _parent

_INTEGER = ("awq-gemm", "gptq", "gptq_v2")
_BNB = ("bnb-nf4", "bnb-fp4")
_FORMATS = _INTEGER + _BNB + ("bnb-int8",)
_ARCH = (24, 896, 128, 4864)
_FLOATS = {"F16", "BF16", "F32"}
_BYTES = {"I32": 4, "F32": 4, "F16": 2, "BF16": 2}


@dataclass(frozen=True)
class Spec:
    format: str
    group: int
    desc_act: bool = False
    symmetric: bool = False
    static_groups: bool = False
    legacy: bool = False

    @property
    def awq(self):
        return self.format == "awq-gemm"

    def shapes(self, out, inp):
        group = inp if self.group == -1 else self.group
        _require(out > 0 and inp > 0 and group > 0 and out % 8 == inp % 8 == inp % group == 0,
                 "incompatible group size or packing dimension")
        shapes = dict(qweight=(inp, out // 8) if self.awq else (inp // 8, out),
                      qzeros=(inp // group, out // 8), scales=(inp // group, out))
        if not self.awq:
            shapes["g_idx"] = (inp,)
        return shapes


@dataclass(frozen=True)
class BnbSpec:
    """bitsandbytes Linear4bit blocks or Linear8bitLt row-major weights."""
    format: str
    nested: bool
    desc_act = False

    @property
    def group(self):
        return -1 if self.format == "bnb-int8" else 64

    @property
    def state_key(self):
        return "weight.quant_state.bitsandbytes__" + self.format[4:]

    def fields(self, out, inp):
        if self.format == "bnb-int8":
            return {"weight": ((out, inp), "I8"), "SCB": ((out,), "F32"), "weight_format": ((), "U8")}
        count = out * inp
        _require(count > 0 and count % self.group == 0, "expected full 64-value bitsandbytes blocks")
        blocks = count // self.group
        fields = {"weight": ((count // 2, 1), "U8"), "weight.quant_map": ((16,), "F32"),
                  "weight.absmax": ((blocks,), "U8" if self.nested else "F32"),
                  self.state_key: (None, "U8")}  # Packed JSON length varies per projection.
        if self.nested:
            fields["weight.nested_absmax"] = (((blocks + 255) // 256,), "F32")
            fields["weight.nested_quant_map"] = ((256,), "F32")
        return fields


def _bnb_spec(q, fmt):
    allowed = {"quant_method", "_load_in_4bit", "load_in_4bit", "_load_in_8bit", "load_in_8bit",
               "bnb_4bit_quant_type", "bnb_4bit_use_double_quant", "bnb_4bit_compute_dtype",
               "bnb_4bit_quant_storage", "llm_int8_skip_modules", "llm_int8_threshold",
               "llm_int8_enable_fp32_cpu_offload", "llm_int8_has_fp16_weight"}
    enabled, disabled = (("load_in_8bit", "load_in_4bit") if fmt == "bnb-int8"
                         else ("load_in_4bit", "load_in_8bit"))
    _require(type(q) is dict and q.keys() <= allowed and q.get("quant_method") == "bitsandbytes"
             and q.get(enabled, q.get("_" + enabled)) is True and q.get("_" + enabled, True) is True
             and q.get(disabled, False) is False and q.get("_" + disabled, False) is False
             and q.get("bnb_4bit_quant_storage", "uint8") == "uint8"
             and q.get("bnb_4bit_compute_dtype", "float32") in ("float32", "bfloat16", "float16")
             and type(q.get("bnb_4bit_use_double_quant", False)) is bool
             and q.get("llm_int8_skip_modules") in (None, [], ["lm_head"])
             and q.get("llm_int8_enable_fp32_cpu_offload", False) is False
             and q.get("llm_int8_has_fp16_weight", False) is False, "unsupported bitsandbytes configuration")
    nested = q.get("bnb_4bit_use_double_quant", False)
    if fmt == "bnb-int8":
        # Transformers includes the default 4-bit type even in an 8-bit export.
        _require(not nested and q.get("bnb_4bit_quant_type", "fp4") in ("fp4", "nf4"),
                 "conflicting bitsandbytes 8-bit configuration")
    else:
        _require(q.get("bnb_4bit_quant_type") == fmt[4:], "wrong bitsandbytes 4-bit type")
    return BnbSpec(fmt, nested)


# The serialized 16-level tables from bitsandbytes.functional.get_4bit_type.
_NF4 = (-1., -.696192801, -.525073051, -.394917488, -.284441382, -.184773430, -.091050036, 0.,
        .079580300, .160930201, .246112302, .337915242, .440709829, .562617004, .722956836, 1.)
_FP4 = tuple(sign * value / 12 for sign in (1., -1.) for value in (0., .0625, 8., 12., 4., 6., 2., 3.))


def _bnb_unpack(data, shape, spec):
    import torch

    fields = spec.fields(*shape)
    _require(data.keys() == fields.keys(), "incomplete bitsandbytes projection")
    types = {"I8": torch.int8, "U8": torch.uint8, "F32": torch.float32}
    for key, (dims, dtype) in fields.items():
        t = data[key]
        _require(isinstance(t, torch.Tensor) and t.device.type == "cpu" and t.layout == torch.strided
                 and t.is_contiguous() and t.dtype == types[dtype]
                 and (t.shape == dims if dims is not None else t.ndim == 1 and 0 < t.numel() <= 4096),
                 "unexpected bitsandbytes tensor shape or dtype")
    if spec.format == "bnb-int8":
        weight, scales = data["weight"], data["SCB"]
        _require(data["weight_format"].item() == 0 and weight.min() >= -127
                 and weights._finite(scales) and scales.min() >= 0, "invalid row-major bitsandbytes weights")
        # SCB stores row maxima. Match the library's two rounded multiplications.
        dense = weight * scales[:, None] * (1. / 127.)
        _require(weights._finite(dense), "bitsandbytes INT8 dequantization overflow")
        return dense
    state = _json(bytes(data[spec.state_key].tolist()))
    keys = {"quant_type", "blocksize", "dtype", "shape"}
    if spec.nested:
        keys.update(("nested_blocksize", "nested_dtype", "nested_offset"))
    _require(state.keys() == keys and state["quant_type"] == spec.format[4:]
             and type(state["blocksize"]) is int and state["blocksize"] == spec.group
             and state["shape"] == list(shape) and all(type(n) is int for n in state["shape"])
             and state["dtype"] in ("float16", "bfloat16", "float32"), "conflicting bitsandbytes state")
    table = data["weight.quant_map"]
    expected = _NF4 if spec.format == "bnb-nf4" else _FP4
    _require(torch.equal(table, table.new_tensor(expected)), "unexpected 4-bit codebook")
    scales = data["weight.absmax"]
    if spec.nested:
        offset = state["nested_offset"]
        _require(state["nested_dtype"] == "float32" and type(state["nested_blocksize"]) is int
                 and state["nested_blocksize"] == 256 and type(offset) in (int, float)
                 and 0 <= offset <= torch.finfo(torch.float32).max, "invalid nested scale metadata")
        levels, factors = data["weight.nested_quant_map"], data["weight.nested_absmax"]
        _require(weights._finite(levels) and weights._finite(factors) and factors.min() >= 0
                 and levels.min() >= -1 and levels.max() <= 1 and (levels[1:] >= levels[:-1]).all(),
                 "invalid nested scale codebook or factors")
        scales = levels[scales.long()] * factors.repeat_interleave(256)[:len(scales)] + offset
    _require(weights._finite(scales) and (spec.nested or scales.min() >= 0), "invalid bitsandbytes scales")
    # Apply the stored values in FP32. The runtime decides the final model precision.
    packed = data["weight"].view(-1)
    indices = torch.stack((packed >> 4, packed & 15), 1).view(-1, spec.group)
    result = table[indices.long()] * scales[:, None]
    _require(weights._finite(result), "non-finite bitsandbytes projection")
    return result.view(shape)


def _spec(q, fmt):
    if fmt in _BNB or fmt == "bnb-int8":
        return _bnb_spec(q, fmt)
    _require(type(q) is dict and fmt in _INTEGER and type(q.get("bits")) is int and q["bits"] == 4
             and type(q.get("group_size")) is int and q["group_size"] in (-1, 32, 64, 128),
             "expected explicit W4 quantization and a supported group size")
    fields = {"quant_method", "bits", "group_size"}
    if fmt == "awq-gemm":
        fields.update(("version", "zero_point", "backend", "modules_to_not_convert", "do_fuse"))
        _require(q.keys() <= fields and q.get("quant_method") == "awq"
                 and q.get("version") in ("gemm", "GEMM") and q.get("zero_point") is True
                 and q.get("backend", "autoawq") == "autoawq" and q.get("do_fuse", False) is False
                 and q.get("modules_to_not_convert") in (None, [], ["lm_head"]),
                 "expected AutoAWQ GEMM with explicit zero points and no excluded projections")
        return Spec(fmt, q["group_size"])

    fields.update(("format", "checkpoint_format", "pack_dtype", "desc_act", "sym", "static_groups",
                   "is_marlin_format", "true_sequential", "damp_percent", "model_name_or_path",
                   "model_file_base_name", "lm_head", "dynamic"))
    versions = [q[k] for k in ("format", "checkpoint_format") if k in q]
    # AutoGPTQ 0.7.1 omits the format. Require its exact per-shard producer metadata below.
    legacy = not versions and fmt == "gptq" and q.get("is_marlin_format") is False
    _require(q.keys() <= fields and q.get("quant_method") == "gptq" and (legacy or versions == [fmt])
             and q.get("pack_dtype", "int32") == "int32" and q.get("is_marlin_format", False) is False
             and q.get("lm_head", False) is False and q.get("dynamic") is None
             and type(q.get("desc_act")) is bool and type(q.get("sym")) is bool
             and type(q.get("static_groups", False)) is bool and type(q.get("true_sequential", True)) is bool
             and all(q.get(k) is None or type(q[k]) is str for k in ("model_name_or_path", "model_file_base_name"))
             and ("damp_percent" not in q or type(q["damp_percent"]) is float and 0 < q["damp_percent"] < 1),
             "unsupported or ambiguous GPTQ version, packing or group policy")
    return Spec(fmt, q["group_size"], q["desc_act"], q["sym"], q.get("static_groups", False), legacy)


def _metadata(meta, spec, q):
    _require(type(meta) is dict and all(type(v) is str for v in meta.values())
             and meta.get("format", "pt") == "pt", "expected PyTorch safetensors metadata")
    if spec.format == "gptq" and ("auto_gptq_version" in meta or spec.legacy):
        expected = dict(format="pt", auto_gptq_version="0.7.1", gptq_bits="4", gptq_group_size=str(spec.group),
                        gptq_desc_act=str(spec.desc_act), gptq_is_marlin_format="False",
                        gptq_damp_percent=str(q.get("damp_percent")))
        _require("damp_percent" in q and meta == expected, "missing or conflicting AutoGPTQ 0.7.1 metadata")
    else:
        _require(meta.keys() <= {"format"}, "unknown or conflicting packed tensor metadata")


def _unpack(data, shape, spec):
    """Recover a contiguous [out, in] FP32 projection on CPU from a checked 4-bit export."""
    import torch

    out, inp = shape
    shapes = spec.shapes(out, inp)
    _require(data.keys() == shapes.keys(), "missing or unexpected packed tensor")
    for key, dims in shapes.items():
        t = data[key]
        _require(isinstance(t, torch.Tensor) and t.device.type == "cpu" and t.layout == torch.strided
                 and t.is_contiguous() and t.shape == dims
                 and (t.dtype in (torch.float16, torch.bfloat16, torch.float32) if key == "scales"
                      else t.dtype == torch.int32), "invalid packed tensor shape or dtype")
    scales = data["scales"]
    _require(weights._finite(scales) and scales.amin().item() > 0, "expected finite, positive scales")
    # Position of each logical output channel in the little-endian int32 word.
    shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28] if spec.awq else list(range(0, 32, 4)),
                          dtype=torch.int32, device="cpu")
    zeros = ((data["qzeros"][..., None] >> shifts) & 15).reshape_as(scales)
    if spec.format == "gptq":
        # A stored 15 would decode to 16 or indicate a legacy zero-point underflow.
        _require(zeros.amax().item() < 15, "ambiguous GPTQ v1 zero point")
        zeros += 1
    if spec.symmetric:
        _require((zeros == 8).all().item(), "inconsistent symmetric GPTQ zero point")

    group_count = scales.shape[0]
    width = inp // group_count
    group = torch.arange(inp, device="cpu") // width
    raw = data["qweight"]
    if spec.awq:
        codes = ((raw[..., None] >> shifts) & 15).reshape(inp, out)
    else:
        # g_idx maps ORIGINAL input channels to scale rows. Do not sort or permute the weights.
        index = data["g_idx"].long()
        if not spec.desc_act or spec.static_groups:
            _require(torch.equal(index, group), "unexpected GPTQ group permutation")
        else:
            _require(index.amin().item() == 0 and index.amax().item() == group_count - 1
                     and (torch.bincount(index) == width).all().item(), "invalid GPTQ group membership")
        group = index
        codes = ((raw[:, None, :] >> shifts[:, None]) & 15).reshape(inp, out)
    dense = (codes - zeros[group]).float().mul_(scales.float()[group]).t().contiguous()
    _require(weights._finite(dense), "W4 dequantization overflow")
    return dense


def _config(cfg, base):
    """Match Qwen2 against the reviewed base. GRPO token ranges are checked by its importer."""
    ref = _json(base.path(BLANK + "config.json").read_bytes())
    common = {"architectures", "model_type", "hidden_size", "intermediate_size", "num_hidden_layers",
              "num_attention_heads", "num_key_value_heads", "max_position_embeddings",
              "hidden_act", "rope_theta", "rms_norm_eps", "bos_token_id"}
    extras = {"tie_word_embeddings", "eos_token_id", "vocab_size", "torch_dtype", "dtype", "head_dim",
              "attention_bias", "use_sliding_window", "rope_scaling", "attention_dropout",
              "initializer_range", "max_window_layers", "sliding_window", "use_cache", "transformers_version",
              "_name_or_path", "ascendvox_base_id", "quantization_config"}
    _require(cfg.keys() <= common | extras and all(k in cfg and k in ref and cfg[k] == ref[k]
             and (type(cfg[k]) is type(ref[k]) or k in ("rope_theta", "rms_norm_eps")
                  and type(cfg[k]) in (int, float))
             for k in common) and type(cfg.get("eos_token_id")) is int and type(cfg.get("vocab_size")) is int
             and type(cfg.get("tie_word_embeddings")) is bool and type(cfg.get("head_dim", 64)) is int
             and cfg.get("head_dim", 64) == 64 and type(cfg.get("use_cache", True)) is bool
             and all(type(cfg.get(k, "")) is str for k in ("_name_or_path", "transformers_version"))
             and all(cfg[k] in ("float16", "bfloat16", "float32") for k in ("dtype", "torch_dtype") if k in cfg)
             and ("dtype" not in cfg or "torch_dtype" not in cfg or cfg["dtype"] == cfg["torch_dtype"])
             and cfg.get("attention_bias", True) is True and cfg.get("use_sliding_window", False) is False
             and cfg.get("rope_scaling") is None and cfg.get("ascendvox_base_id", base.model_id) == base.model_id,
             "unknown, incompatible or unbound Qwen2 architecture")
    if cfg["tie_word_embeddings"]:
        _require(all(cfg[k] == ref.get(k) for k in ("vocab_size", "eos_token_id", "tie_word_embeddings")),
                 "unexpected native CosyVoice 2 vocabulary")


def _geometry(native, size):
    """Expected logical shapes. Bind the projection list back to the SDK's full native ABI."""
    layers, dim, kv, mlp = _ARCH
    text = convert._PADDED_TEXT
    speech = convert._SPEECH
    full = {weights.EMBED: (text, dim), weights.HEAD: (text, dim),
            "llm.model.model.norm.weight": (dim,), "llm_embedding.weight": (2, dim),
            "speech_embedding.weight": (speech, dim), "llm_decoder.weight": (speech, dim),
            "llm_decoder.bias": (speech,)}
    for i in range(layers):
        root = f"llm.model.model.layers.{i}."
        for name in ("input_layernorm", "post_attention_layernorm"):
            full[root + name + ".weight"] = (dim,)
        for name, out in (("q", dim), ("k", kv), ("v", kv), ("o", dim)):
            op = root + "self_attn." + name + "_proj."
            full[op + "weight"] = (out, dim)
            if name != "o":
                full[op + "bias"] = (out,)
        for name in ("gate", "up", "down"):
            full[root + "mlp." + name + "_proj.weight"] = (dim, mlp) if name == "down" else (mlp, dim)
    _require(fingerprint(full) == weights._SCHEMA["llm"], "unsupported SDK tensor schema")
    packed = {key: full.pop(key) for key in weights.PROJECTIONS}
    if not native:
        packed = {key.removeprefix("llm.model."): v for key, v in packed.items()}
        full = {k.removeprefix("llm.model."): v for k, v in full.items() if k.startswith("llm.model.")}
        full["model.embed_tokens.weight"] = full["lm_head.weight"] = (size, dim)
        full["lm_head.bias"] = (size,)
    return full, packed


def _header(path, size, spec, q):
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        _require(0 < n <= 2 << 20 and n % 8 == 0 and n + 8 < size, "invalid safetensors header")
        raw = f.read(n)
        _require(len(raw) == n and raw.startswith(b"{"), "invalid safetensors JSON")
        header = _json(raw)
    _metadata(header.pop("__metadata__", {}), spec, q)
    bnb = isinstance(spec, BnbSpec)
    widths = {**_BYTES, "U8": 1, "I8": 1} if bnb else _BYTES
    _require(0 < len(header) <= (2048 if bnb else 1024), "invalid tensor count")
    spans, tables = [], {}
    for key, desc in header.items():
        _require(0 < len(key) < 512 and type(desc) is dict and desc.keys() == {"shape", "dtype", "data_offsets"},
                 "invalid safetensors entry")
        shape, dtype, span = desc["shape"], desc["dtype"], desc["data_offsets"]
        limit = 4864 * 896 // 2 if bnb and dtype == "U8" else 200000
        scalar = spec.format == "bnb-int8" and key.endswith(".weight_format") and dtype == "U8"
        _require(type(shape) is list and (len(shape) in (1, 2) or (scalar and shape == []))
                 and all(type(i) is int and 0 < i <= limit for i in shape)
                 and type(dtype) is str and dtype in widths and type(span) is list and len(span) == 2
                 and all(type(i) is int for i in span) and span[1] - span[0] == math.prod(shape) * widths[dtype],
                 "invalid tensor dimensions, dtype or range")
        spans.append(span)
        tables[key] = (tuple(shape), dtype)
    offset = 0
    for start, end in sorted(spans):
        _require(start == offset, "overlapping or noncontiguous tensor data")
        offset = end
    _require(offset == size - n - 8, "truncated or trailing tensor data")
    return tables, offset


def _validate(tables, native, size, spec):
    dense, packed = _geometry(native, size)
    if native:
        _require(weights.EMBED in tables or weights.HEAD in tables, "missing tied Qwen2 text embedding")
        for key in (weights.EMBED, weights.HEAD):
            if key not in tables:
                del dense[key]
    elif "lm_head.bias" not in tables:
        del dense["lm_head.bias"]
    expected = {name: (shape, _FLOATS) for name, shape in dense.items()}
    for name, shape in packed.items():
        if isinstance(spec, BnbSpec):
            for field, (dims, kind) in spec.fields(*shape).items():
                expected[name.removesuffix("weight") + field] = (dims, {kind})
            continue
        for field, dims in spec.shapes(*shape).items():
            key = name.removesuffix("weight") + field
            expected[key] = (dims, _FLOATS if field == "scales" else {"I32"})
    _require(tables.keys() == expected.keys(), "missing, extra or mixed-layout packed tensors")
    for key, (shape, kinds) in expected.items():
        actual, dtype = tables[key]
        matches = actual == shape if shape is not None else len(actual) == 1 and 0 < actual[0] <= 4096
        _require(matches and dtype in kinds, "unexpected shape or dtype at " + key)
    return packed


class PackedSource(convert.Source):
    """Reuse the existing shard reader and assembly after validating all packed headers."""
    def __init__(self, root, base, layout, fmt):
        _require(layout in ("cv2", "grpo") and root.is_dir(), "expected local CV2 or GRPO directory")
        self.root = root
        native = layout == "cv2"
        self.role = "llm" if native else "grpo"
        self.assets = {}
        names = {path.name for path in root.iterdir()}
        self.pin("config.json", 1 << 20)
        cfg = _json((root / "config.json").read_bytes())
        _config(cfg, base)
        _require(cfg["tie_word_embeddings"] is native, "mismatched CV2 or GRPO layout")
        q = cfg.pop("quantization_config", None)
        self.spec = _spec(q, fmt)
        self.cfg = cfg
        if "quantize_config.json" in names:
            self.pin("quantize_config.json", 1 << 20)
            duplicate = _json((root / "quantize_config.json").read_bytes())
            _require(fmt in ("gptq", "gptq_v2") and fingerprint(q) == fingerprint(duplicate),
                     "conflicting or unexpected GPTQ configuration")
        if not native:
            for name in ("tokenizer_config.json", "vocab.json", "merges.txt"):
                self.pin(name, 8 << 20)
            for name in ("added_tokens.json", "tokenizer.json"):
                if name in names:
                    self.pin(name, 32 << 20)
        choices = {prefix + suffix for prefix in (("model", "llm") if native else ("model",))
                   for suffix in (".safetensors", convert._INDEX)}
        _require(len(choices & names) == 1, "expected one packed safetensors file or index")
        primary = (choices & names).pop()
        self.total = None
        if primary.endswith(convert._INDEX):
            self.pin(primary, 2 << 20)
            self.groups, self.total = convert._index(root / primary)
        else:
            self.groups = {primary: None}
        _require(names == self.assets.keys() | self.groups.keys(), "unexpected or missing packed directory entry")
        remain = convert._LIMITS[self.role] << 20
        tables, total = {}, 0
        for name, group in sorted(self.groups.items()):
            self.pin(name, remain)
            size = self.assets[name].size
            remain -= size
            entries, n = _header(root / name, size, self.spec, q)
            _require((group is None or entries.keys() == group) and tables.keys().isdisjoint(entries),
                     "inconsistent index or duplicate shard tensor")
            tables.update(entries)
            total += n
        _require(self.total is None or total == self.total, "wrong index byte count")
        self.inventory = Inventory(root, tuple(self.assets.values()), 25, None)
        self.verify()
        size = cfg["vocab_size"] if native else convert._grpo_vocab(self, base)
        self.packed = _validate(tables, native, size, self.spec)

    def json(self, name):
        if name == "config.json":
            self.inventory.path(name)
            return self.cfg.copy()  # Hand the validated dense architecture to the GRPO converter.
        return super().json(name)

    def verify(self):
        super().verify()
        _require({p.name for p in self.root.iterdir()} == self.assets.keys(), "packed directory changed")

    def read(self):
        state = super().read()
        for name, shape in self.packed.items():
            prefix = name.removesuffix("weight")
            if isinstance(self.spec, BnbSpec):
                fields = {k: state.pop(prefix + k) for k in self.spec.fields(*shape)}
                state[name] = _bnb_unpack(fields, shape, self.spec)
            else:
                fields = {k: state.pop(prefix + k) for k in self.spec.shapes(*shape)}
                state[name] = _unpack(fields, shape, self.spec)
        return state


def import_w4(model_dir, source, output, *, base_id, layout, format, input_id=None, trusted_frontends=None,
              include_speakers=False):
    """Build a fresh floating-point SDK model. Never select a kernel or execute a customer loader."""
    target, root, src = map(convert._local, (output, model_dir, source))
    _require(type(include_speakers) is bool and not target.is_relative_to(ROOT) and target.parent.is_dir()
             and not os.path.lexists(target) and not target.is_relative_to(root) and not target.is_relative_to(src)
             and not src.is_relative_to(root) and not root.is_relative_to(src),
             "expected separate input directories and a new output outside the repository")
    base = inspect_model(root, trusted_frontends=trusted_frontends)
    _require(base.model_id == base_id and base.quantization is None, "wrong or quantized base model")
    packed = PackedSource(src, base, layout, format)
    identity = fingerprint(dict(layout=layout, format=format, files=packed.hashes))
    _require(input_id is None or input_id == identity, "wrong packed input identity")

    import torch
    with _parent(target) as parent, tempfile.TemporaryDirectory(dir=target.parent, prefix=".cv2-") as tmp:
        build = Path(tmp, "model")
        build.mkdir(mode=0o700)
        with torch.no_grad():
            report = convert._build(base, {"llm": packed}, build, include_speakers)
        with _parent(build) as work:
            try:
                _install(work, build.name, parent, target.name)
            except Failure as exc:
                raise ValueError("cannot publish packed import without replacement") from exc
    if format in _BNB:
        report["double_quant"] = packed.spec.nested
    return dict(report, input_id=identity, layout=layout, format=format, group_size=packed.spec.group,
                desc_act=packed.spec.desc_act, projections=len(packed.packed), projection_dtype="float32")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="reviewed floating-point base")
    parser.add_argument("--base-id", required=True, help="model_id from the training record")
    parser.add_argument("--source", type=Path, required=True, help="local packed export directory")
    parser.add_argument("--layout", choices=("cv2", "grpo"), required=True)
    parser.add_argument("--format", choices=_FORMATS, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new SDK model directory")
    parser.add_argument("--input-id", help="verify the exact packed input and format against a previous run")
    parser.add_argument("--include-speakers", action="store_true", help="copy authorized base speaker records")
    parser.add_argument("--campplus-sha256")
    parser.add_argument("--speech-tokenizer-sha256")
    args = vars(parser.parse_args())
    trust = {"campplus.onnx": args.pop("campplus_sha256"),
             "speech_tokenizer_v2.onnx": args.pop("speech_tokenizer_sha256")}
    try:
        import torch
        torch.set_num_threads(1)
        report = import_w4(**args, trusted_frontends={k: v for k, v in trust.items() if v is not None})
        print(json.dumps(report, allow_nan=False, indent=2))
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"Cannot import packed CosyVoice 2 weights: {exc}\n")


if __name__ == "__main__":
    main()
