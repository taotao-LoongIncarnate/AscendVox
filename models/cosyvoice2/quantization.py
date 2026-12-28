"""CosyVoice 2 Qwen W8A8. Quantize activations at each token and weights once per row.

Only CPU setup reads calibration files or inspects tensor contents. The native
forward path contains device operations only, including during graph capture.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import torch
from torch import nn

from core.graph import fingerprint
from core.quantization import fingerprints, tensor_hash
from core.runtime import Unsupported
from .inventory import _require, _stamp, _unique
from .limits import MAX_CALIBRATION_BYTES, PROJECTIONS
from .weights import quantize_rows

VERSION = "cv2-w8a8-v1"
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}
MAX_FILE = MAX_CALIBRATION_BYTES


def projections(lm):
    """Yield the four fused/unfused linear modules in each decoder layer."""
    for index, layer in enumerate(lm.layers):
        for attr in PROJECTIONS:
            op = getattr(layer, attr)
            _require(type(op) is nn.Linear and op.weight.device.type == "cpu" and not op.training,
                     "expected an unquantized CPU Qwen in evaluation mode")
            yield f"{index}.{attr}", op


def _source(lm, inventory, precision):
    # Also bind the actual packed CPU tensors. A change to projection order
    # or a stale lm paired with a new inventory must invalidate calibration.
    _require(precision in DTYPES, "W8A8 requires bf16 or fp16")
    shapes = {}
    for key, op in projections(lm):
        w = op.weight.detach()
        shapes[key] = [list(w.shape), str(w.dtype), tensor_hash(w.contiguous().view(torch.uint8))]
    return dict(version=VERSION, model=inventory.model_id, precision=precision, packed=fingerprint(shapes))


def _validate(lm, gains):
    pending = dict(gains)
    for key, op in projections(lm):
        value = pending.pop(key, None)
        _require(isinstance(value, torch.Tensor) and value.dtype == torch.float32 and
                 value.device.type == "cpu" and value.shape == (op.in_features,) and
                 bool(((value >= 1/64) & (value <= 64)).all()) and
                 torch.equal(value.log2().round().exp2(), value), "invalid W8A8 input gains")
    _require(not pending, "unexpected W8A8 input gains")


def calibration_bytes(lm, inventory, precision, gains, *, corpus_id, rows, tokens):
    """Produce a portable, self-checking scale bundle, without raw examples."""
    from safetensors.torch import save

    _validate(lm, gains)
    _require(re.fullmatch("[a-f0-9]{64}", corpus_id) and
             all(type(i) is int and 1 <= i <= 10**9 for i in (rows, tokens)), "bad corpus identity")
    meta = dict(_source(lm, inventory, precision), corpus=corpus_id, rows=str(rows), tokens=str(tokens))
    meta["digest"] = fingerprint([meta, fingerprints(gains)])
    return save(gains, metadata=meta)


def read_calibration(lm, inventory, precision, path, expected_sha256=None):
    """Load only the bounded bytes we checked. No pickle or untrusted model code."""
    from safetensors import SafetensorError
    from safetensors.torch import load

    target = Path(path).absolute()
    stamp = _stamp(target)
    _require(8 < stamp[0] <= MAX_FILE, "invalid W8A8 calibration size")
    with target.open("rb") as source:
        raw = source.read(stamp[0]+1)
    _require(stamp == _stamp(target) and len(raw) == stamp[0], "W8A8 calibration changed")
    if expected_sha256 is not None:
        _require(hashlib.sha256(raw).hexdigest() == expected_sha256, "wrong W8A8 file digest")
    header = int.from_bytes(raw[:8], "little")
    _require(0 < header <= min(len(raw)-8, 65536), "invalid W8A8 header")
    try:
        root = json.loads(raw[8:8+header], object_pairs_hook=_unique)
        meta = root["__metadata__"]
        gains = load(raw)
    except (KeyError, TypeError, ValueError, RecursionError, SafetensorError) as exc:
        raise ValueError("invalid W8A8 calibration") from exc
    source = _source(lm, inventory, precision)
    _require(isinstance(meta, dict) and set(meta) == set(source) | {"digest", "rows", "tokens", "corpus"}
             and all(type(v) is str for v in meta.values())
             and all(meta[k] == v for k, v in source.items())
             and re.fullmatch("[a-f0-9]{64}", meta["corpus"])
             and all(re.fullmatch("[1-9][0-9]{0,9}", meta[k]) and int(meta[k]) <= 10**9
                     for k in ("rows", "tokens")), "wrong W8A8 calibration identity")
    _validate(lm, gains)
    digest = meta.pop("digest")
    _require(fingerprint([meta, fingerprints(gains)]) == digest, "wrong W8A8 scale digest")
    return gains, digest


def _simulate(x, weight, scale, gain):
    # This is an explicit CPU test path. Keep integer accumulation so
    # quantization errors are observable even on hosts without torch_npu.
    values = x.float()
    if gain is not None:
        values = values * gain.float()
    quant, per_token = quantize_rows(values)
    if hasattr(torch, "_int_mm"):
        accum = torch._int_mm(quant, weight.t())
    else:
        accum = quant.int() @ weight.int().t()
    return (accum.float() * scale * per_token[:, None]).to(x.dtype)


class W8A8Linear(nn.Module):
    """Per-row [out,in] int8 weights, ND x NT GEMM, plus optional floating bias."""
    def __init__(self, linear, dtype, *, gain=None, simulate=False):
        super().__init__()
        _require(dtype in DTYPES.values() and type(simulate) is bool, "invalid W8A8 execution type")
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.dtype, self.simulate = dtype, simulate
        w = linear.weight.detach().float()
        if gain is not None:
            _require(gain.shape == (self.in_features,) and gain.dtype == torch.float32 and
                     bool(((gain >= 1/64) & (gain <= 64)).all()), "invalid input gain")
            gain = gain.detach().to(dtype).contiguous()
            w = w / gain.float()
        quant, scale = quantize_rows(w)
        self.register_buffer("weight", quant.contiguous())
        self.register_buffer("scale", scale.contiguous())
        self.register_buffer("gain", gain)
        bias = None if linear.bias is None else linear.bias.detach().to(dtype)
        _require(bias is None or torch.isfinite(bias).all(), "unrepresentable W8A8 bias")
        self.register_buffer("bias", bias)
        self.eval()

    def _apply(self, fn, recurse=True):
        # nn.Module.to(dtype=...) must never round dequantization scales to
        # the model dtype. FP16 scales are also invalid for this CANN kernel.
        scale = self.scale
        super()._apply(fn, recurse)
        self.scale = scale.to(device=self.weight.device)
        return self

    def forward(self, x):
        if x.ndim < 2 or x.shape[-1] != self.in_features or x.device != self.weight.device:
            raise ValueError("incompatible W8A8 input")
        values = x.reshape(-1, self.in_features).contiguous()
        if self.simulate:
            if x.device.type != "cpu" or x.dtype not in (self.dtype, torch.float32):
                raise Unsupported("W8A8 simulation requires a CPU input of the selected precision or fp32")
            y = _simulate(values.to(self.dtype), self.weight, self.scale, self.gain)
        else:
            if x.device.type != "npu" or x.dtype != self.dtype or self.scale.dtype != torch.float32:
                raise Unsupported("native W8A8 requires the configured Ascend device and precision")
            import torch_npu
            quant, per_token = torch_npu.npu_dynamic_quant(values, smooth_scales=self.gain, dst_type=torch.int8)
            y = torch_npu.npu_quant_matmul(quant, self.weight.t(), self.scale,
                                          pertoken_scale=per_token.reshape(-1), output_dtype=self.dtype)
        if self.bias is not None:
            y = y + self.bias
        return y.to(x.dtype).reshape(*x.shape[:-1], self.out_features)


def apply_w8a8(lm, inventory, *, precision, calibration=None, skip_layers=(),
               simulate=False, expected_sha256=None):
    """Replace Qwen projections before device transfer and graph construction.

    Returns a stable identity for the runtime/graph key. The CPU test path
    and the native executor have disjoint identities. No fallback is implicit.
    """
    if precision not in DTYPES or type(simulate) is not bool:
        raise Unsupported("W8A8 requires bf16 or fp16")
    if not simulate:
        try:
            import torch_npu
        except ImportError as exc:
            raise Unsupported("W8A8 requires torch_npu") from exc
        if not all(callable(getattr(torch_npu, f, None)) for f in ("npu_dynamic_quant", "npu_quant_matmul")):
            raise Unsupported("Ascend dynamic quantization or quantized matmul unavailable")
    _require(isinstance(skip_layers, (tuple, list)) and
             all(type(i) is int and 0 <= i < len(lm.layers) for i in skip_layers)
             and len(set(skip_layers)) == len(skip_layers) < len(lm.layers), "invalid W8A8 layer exclusion")
    _require(calibration is not None or expected_sha256 is None, "expected W8A8 calibration file")
    gains, calibration_id = ({}, None) if calibration is None else read_calibration(
        lm, inventory, precision, calibration, expected_sha256)
    selected = {key: op for key, op in projections(lm) if int(key.partition(".")[0]) not in skip_layers}
    replacements = {}
    for key, op in selected.items():
        gain = gains.get(key)
        if gain is not None and torch.all(gain == 1):
            gain = None
        replacements[key] = W8A8Linear(op, DTYPES[precision], gain=gain, simulate=simulate)
    identity = fingerprint([VERSION, inventory.model_id, precision, simulate, sorted(skip_layers), calibration_id])
    for key, op in replacements.items():
        index, _, attr = key.partition(".")
        setattr(lm.layers[int(index)], attr, op)
    # A caller holding an old eager cache or decode graph must not be able
    # to consume KV computed by the previous set of dense projections.
    lm.owner = object()
    return identity
