"""Offline import of the reviewed CosyVoice2-0.5B MLX affine W4 LLM into an official SDK base."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.graph import fingerprint
from models.cosyvoice2 import weights
from models.cosyvoice2.inventory import Inventory, _json, _require, inspect_model
from tools import cv2_dequant as w4, cv2_import as convert
from tools.cv2_fetch import Failure, MODEL_ID, _install, _parent

REVISION = "cb3383463f173cb5c630ab2c8eebe35c7333bd20"
WEIGHTS = "199205e31f3b962da69f4b816f7ce2280723f6ecaafff88aa0caa1811cdc3e54"
_FORMAT = "cosyvoice2-mlx-affine-w4-g64-llm-v1"
_FILE = "model.safetensors"
_CONFIG = {"model_type": "cosyvoice2", "version": "0.5B", "sample_rate": 24000, "mel_channels": 80,
           "speech_token_size": 6561, "dtype": "float16",
           "quantization": {"bits": 4, "group_size": 64, "quantized_components": ["tokenizer/model.layers"]}}
_METADATA = {
    "config.json": "8e409468c0e733ed0f725377cd67be76af08673057c177de8141fa055258de84",
    "README.md": "b4f862c709565bbac0f9d1b3e6337c59844b199c009a5b6234a940e07bf79d8f",
    "tokenizer_config.json": "46a369aa40642d4be780e4842ea299e08764ff8edc64c2ad7738e04d94a51637",
}
# The SDK keeps the base components. Never silently discard custom changes
# to these MLX-only layouts. Pin both schema and raw data in sorted key order.
_PRESERVED = {
    "flow": ("59b5729d8b78bd002c540d7c921bd6c973488e0760dec11726fe2dda79425156",
             "e04beac7a3149fea6893ade534fee4cc49579f27dd0c7edc92e94ed1e50b21d5"),
    "hift": ("41755fb3e75bfbfe8f2e64cb1de7ca4aeea6d9354a8f8a16e19d4f3b5e560d01",
             "c8bf63b90f4464d5d992077ceaa77dc2e00b65656ca5726b4c7a469532c16b43"),
    "campplus": ("a9097ca300e57738be7eff3f34f52e9e023ca03b9fd6918d80330c05b433b681",
                 "f4833240615c882095a0ffac4f4c40d2fad65f9da80cc4bb994b5d19e64f2897"),
}


def _name(native):
    if native.startswith("llm.model.model."):
        return "qwen2." + native.removeprefix("llm.model.")
    return "llm." + native


def _shapes(shape):
    out, inp = shape
    _require(out > 0 and inp > 0 and inp % 64 == 0, "invalid MLX affine W4 geometry")
    return {"weight": ((out, inp // 8), "U32"), "scales": ((out, inp // 64), "F16"),
            "biases": ((out, inp // 64), "F16")}


def _geometry():
    dense, packed = w4._geometry(True, convert._PADDED_TEXT)
    # The reviewed export has a single tied text embedding. The native
    # importer restores its alias before checking the full Qwen2 ABI.
    del dense[weights.HEAD]
    table = {_name(k): (v, "F16") for k, v in dense.items()}
    for key, shape in packed.items():
        prefix = _name(key).removesuffix("weight")
        table.update({prefix + k: v for k, v in _shapes(shape).items()})
    return dense, packed, table


def _header(path, size, expected):
    with path.open("rb") as stream:
        n = int.from_bytes(stream.read(8), "little")
        _require(0 < n <= 2 << 20 and n % 8 == 0 and n + 8 < size, "invalid MLX header size")
        raw = stream.read(n)
        _require(len(raw) == n and raw.startswith(b"{"), "invalid MLX header")
        header = _json(raw)
        _require(header.pop("__metadata__", {}) in ({}, {"format": "mlx"}) and 0 < len(header) <= 4096,
                 "unsupported MLX metadata or tensor count")
        tables, spans = {}, []
        for key, desc in header.items():
            _require(0 < len(key) < 512 and type(desc) is dict
                     and desc.keys() == {"shape", "dtype", "data_offsets"}, "invalid MLX tensor descriptor")
            shape, dtype, span = desc["shape"], desc["dtype"], desc["data_offsets"]
            _require(type(shape) is list and 1 <= len(shape) <= 4
                     and all(type(i) is int and 0 < i <= 200000 for i in shape)
                     and dtype in ("U32", "F16") and type(span) is list and len(span) == 2
                     and all(type(i) is int for i in span)
                     and span[1] - span[0] == math.prod(shape) * (4 if dtype == "U32" else 2),
                     "invalid MLX tensor dimensions, dtype or range")
            tables[key] = (tuple(shape), dtype)
            spans.append(span)
        offset = 0
        for start, end in sorted(spans):
            _require(start == offset, "overlapping or noncontiguous MLX data")
            offset = end
        _require(offset == size - 8 - n, "truncated or trailing MLX data")

        for component, (schema, digest) in _PRESERVED.items():
            keys = sorted(k for k in tables if k.startswith(component + "."))
            _require(fingerprint({k: tables.pop(k) for k in keys}) == schema,
                     "unknown MLX layout for " + component)
            hasher = hashlib.sha256()
            for key in keys:
                start, end = header[key]["data_offsets"]
                stream.seek(8 + n + start)
                left = end - start
                while left:
                    block = stream.read(min(left, 1 << 20))
                    _require(block, "truncated MLX component")
                    hasher.update(block)
                    left -= len(block)
            _require(hasher.hexdigest() == digest, "cannot discard changes to MLX " + component)
        _require(tables == expected, "missing, extra or incompatible MLX LLM tensors")


def _unpack(data, shape):
    """Decode MLX's row-major, low-nibble-first unsigned words, not GPTQ zero points."""
    import torch

    fields = _shapes(shape)
    _require(data.keys() == fields.keys(), "expected one MLX W4 weight, scales and biases")
    for key, (dims, dtype) in fields.items():
        t = data[key]
        _require(isinstance(t, torch.Tensor) and t.device.type == "cpu" and t.layout == torch.strided
                 and t.is_contiguous() and t.shape == dims
                 and t.dtype == (torch.uint32 if dtype == "U32" else torch.float16),
                 "invalid MLX tensor shape or dtype")
    scales, offsets = data["scales"], data["biases"]
    _require(weights._finite(scales) and weights._finite(offsets) and (scales != 0).all().item(),
             "non-finite or zero MLX scales, or non-finite biases")
    # MLX can use a negative scale. Signed shifts are safe after masking,
    # including the high nibble of words whose most significant bit is set.
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device="cpu")
    codes = (data["weight"].view(torch.int32)[..., None] >> shifts).bitwise_and_(15)
    values = codes.view(*scales.shape, 64).float()
    values.mul_(scales[..., None]).add_(offsets[..., None])
    lo, hi = torch.aminmax(values)
    _require(-65504 <= lo.item() and hi.item() <= 65504, "decoded projection exceeds MLX FP16 source range")
    return values.view(*shape)


class MLXSource(convert.Source):
    role = "mlx-w4"

    def __init__(self, root, weights_sha256=WEIGHTS):
        _require(root.is_dir() and isinstance(weights_sha256, str)
                 and re.fullmatch("[a-f0-9]{64}", weights_sha256), "expected local MLX directory and trusted SHA-256")
        self.root = root
        self.groups = {_FILE: None}
        self.assets = {}
        names = {p.name for p in root.iterdir()}
        _require({_FILE, "config.json"} <= names <= _METADATA.keys() | {_FILE},
                 "expected only reviewed MLX files")
        for name in sorted(_METADATA.keys() & names):
            self.pin(name, 1 << 20)
            _require(self.assets[name].sha256 == _METADATA[name], "unreviewed MLX " + name)
        self.pin(_FILE, 780 << 20)
        _require(self.assets[_FILE].sha256 == weights_sha256, "wrong MLX weight identity")
        self.inventory = Inventory(root, tuple(self.assets.values()), 25, None)
        _require(fingerprint(self.json("config.json")) == fingerprint(_CONFIG),
                 "incompatible MLX architecture or quantization")
        self.dense, self.packed, table = _geometry()
        _header(self.inventory.path(_FILE), self.assets[_FILE].size, table)
        self.verify()

    def verify(self):
        super().verify()
        _require({p.name for p in self.root.iterdir()} == self.assets.keys(), "MLX directory changed")

    def read(self, *, check_only=False):
        from safetensors import safe_open

        self.verify()
        state = {}
        try:
            with safe_open(self.inventory.path(_FILE), framework="pt", device="cpu") as archive:
                for name, shape in self.dense.items():
                    value = archive.get_tensor(_name(name))
                    _require(tuple(value.shape) == shape and weights._finite(value),
                             "invalid dense MLX LLM tensor")
                    if not check_only:
                        state[name] = value
                for name, shape in self.packed.items():
                    prefix = _name(name).removesuffix("weight")
                    data = {prefix_key: archive.get_tensor(prefix + prefix_key) for prefix_key in _shapes(shape)}
                    value = _unpack(data, shape)
                    if not check_only:
                        state[name] = value
        except (ImportError, ValueError, OSError):
            raise
        except Exception as exc:
            raise ValueError("cannot load reviewed MLX Safetensors on CPU") from exc
        self.verify()
        return state


def import_mlx(model_dir, source, output=None, *, base_id=MODEL_ID, weights_sha256=WEIGHTS, input_id=None):
    """With no output, audit every MLX LLM tensor without assembling or writing a model."""
    root, src = map(convert._local, (model_dir, source))
    _require(not src.is_relative_to(root) and not root.is_relative_to(src), "keep MLX and base directories separate")
    if output is not None:
        target = convert._local(output)
        _require(not target.is_relative_to(ROOT) and not target.is_relative_to(root)
                 and not target.is_relative_to(src) and target.parent.is_dir() and not os.path.lexists(target),
                 "expected a new output outside the repository, base and MLX input")
    base = inspect_model(root)
    _require(base.model_id == base_id == MODEL_ID and base.quantization is None, "expected official floating base")
    packed = MLXSource(src, weights_sha256)
    identity = fingerprint(dict(format=_FORMAT, base=base_id, files=packed.hashes))
    _require(input_id is None or identity == input_id, "wrong MLX input identity")
    report = dict(format=_FORMAT, base=base_id, input_id=identity, weights_sha256=weights_sha256,
                  revision=REVISION if weights_sha256 == WEIGHTS else None,
                  group_size=64, projections=len(packed.packed), projection_dtype="float32",
                  dense_tensors=len(packed.dense), dense_dtype="float16", output=None)
    import torch
    with torch.no_grad():
        if output is None:
            packed.read(check_only=True)
            base.verify()
            packed.verify()
        else:
            with _parent(target) as parent, tempfile.TemporaryDirectory(dir=target.parent, prefix=".cv2-") as tmp:
                build = Path(tmp, "model")
                build.mkdir(mode=0o700)
                report.update(convert._build(base, {"llm": packed}, build, False))
                with _parent(build) as work:
                    try:
                        _install(work, build.name, parent, target.name)
                    except Failure as exc:
                        raise ValueError("cannot publish MLX import without replacement") from exc
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="reviewed official floating-point base")
    parser.add_argument("--base-id", default=MODEL_ID, help="verify the training base identity")
    parser.add_argument("--source", type=Path, required=True, help="local MLX export")
    parser.add_argument("--weights-sha256", default=WEIGHTS, help="trusted digest for a same-layout LLM fine-tune")
    parser.add_argument("--input-id", help="bind to a previous audit of this exact source")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="publish a new floating-point SDK model")
    mode.add_argument("--check", action="store_true", help="audit without creating a model")
    args = vars(parser.parse_args())
    args.pop("check")
    try:
        import torch
        torch.set_num_threads(1)
        print(json.dumps(import_mlx(**args), allow_nan=False, indent=2))
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"Cannot import CosyVoice 2 MLX: {exc}\n")


if __name__ == "__main__":
    main()
