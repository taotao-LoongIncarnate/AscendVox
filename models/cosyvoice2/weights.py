"""Restricted CPU state-dict import. Validate the complete inference ABI before device allocation."""
from __future__ import annotations

from collections import Counter
import math
import re

from core.graph import fingerprint
from .inventory import Inventory, PARTS, QUANTIZATION, _SPEAKERS, _require

# Sorted {parameter name: shape} at FunAudioLLM/CosyVoice2-0.5B @ eec1ae6c.
# Hashes bind the ABI, not values. A merged fine-tune can change every parameter.
_SCHEMA = {
    "llm": "76eaf9340be20e89465499fd5d1eedc11a69e40d1e5f631721adcdc7d4211e6f",
    "flow": "8f002e0fca715deae5a5bc1e954d9624565725c005a13b2a4b3371319c8a3842",
    "hift": "e9e04db451382ec2daa59ff8a3538fcb7f9c772547abefb217469e3c31823cea",
}
EMBED = "llm.model.model.embed_tokens.weight"
HEAD = "llm.model.lm_head.weight"
PROJECTIONS = tuple(
    f"llm.model.model.layers.{layer}.{module}.{op}_proj.weight"
    for layer in range(24)
    for module, names in (("self_attn", ("q", "k", "v", "o")), ("mlp", ("gate", "up", "down")))
    for op in names
)


def _read(inv, name):
    import torch

    path = inv.path(name)
    try:
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file
            obj = load_file(path, device="cpu")
        else:
            version = re.match(r"(\d+)\.(\d+)\.", torch.__version__)
            _require(version and tuple(map(int, version.groups())) >= (2, 6),
                     "torch >= 2.6 required for .pt files")
            obj = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    except (ValueError, ImportError):
        raise
    except Exception as exc:
        # No fallback to arbitrary pickle, TorchScript, or custom globals.
        raise ValueError("cannot load restricted tensor archive: " + name) from exc
    inv.path(name)
    _require(isinstance(obj, dict), "expected state dictionary in " + name)
    return obj


def _unwrap(state, part):
    """Handle CosyVoice epoch/step snapshots and uniformly wrapped checkpoints only."""
    wrappers = {"model", "state_dict", "model_state_dict", "module", part}
    prefixes = ("module.", "_orig_mod.", "model.", part + ".")
    if part == "hift":
        wrappers.add("generator")
        prefixes += ("generator.",)
    for _ in range(4):
        state = {k: v for k, v in state.items()
                 if not (k in ("step", "epoch", "global_step") and type(v) is int)}
        if len(state) != 1 or next(iter(state)) not in wrappers:
            break
        state = next(iter(state.values()))
        _require(isinstance(state, dict), "invalid checkpoint wrapper")
    _require(0 < len(state) <= 4096 and all(isinstance(k, str) and 0 < len(k) < 512 for k in state),
             "invalid " + part + " state")
    for _ in range(5):
        prefix = next((p for p in prefixes if all(k.startswith(p) for k in state)), None)
        if not prefix:
            break
        state = {k[len(prefix):]: v for k, v in state.items()}
    if part == "hift":
        # torch.nn.utils.weight_norm -> torch.nn.utils.parametrizations.weight_norm.
        names = {".weight_g": ".parametrizations.weight.original0",
                 ".weight_v": ".parametrizations.weight.original1"}
        renamed = {next((k[:-len(old)] + new for old, new in names.items() if k.endswith(old)), k): v
                   for k, v in state.items()}
        _require(len(renamed) == len(state), "conflicting weight norm keys")
        state = renamed
    if part == "llm":
        # Safetensors writers differ in which of two tied keys they preserve.
        if EMBED in state:
            state.setdefault(HEAD, state[EMBED])
        elif HEAD in state:
            state[EMBED] = state[HEAD]
    return state


def _finite(tensor):
    # Avoid materializing a second copy of a large embedding matrix.
    import torch
    low, high = torch.aminmax(tensor.detach())
    return math.isfinite(low.item()) and math.isfinite(high.item())


def quantize_rows(tensor):
    """Symmetric int8 storage with one FP32 scale per output row. Zero rows use scale 1."""
    import torch

    _require(tensor.ndim == 2 and tensor.numel() and
             tensor.dtype in (torch.float32, torch.float16, torch.bfloat16) and _finite(tensor),
             "expected a finite floating projection")
    x = tensor.detach().float()
    peak = x.abs().amax(dim=1)
    scale = torch.where(peak > 0, (peak / 127).clamp_min(torch.finfo(x.dtype).tiny), 1.0)
    return (x / scale[:, None]).round_().clamp_(-127, 127).to(torch.int8), scale


def _restore(q, scale):
    import torch

    _require(q.dtype == torch.int8 and q.ndim == 2 and scale.dtype == torch.float32 and
             scale.shape == (q.shape[0],) and q.numel() and _finite(scale)
             and (scale > 0).all().item() and q.amin().item() >= -127,
             "invalid int8 projection or row scales")
    return q.float() * scale[:, None]


def _check(state, part, encoding):
    import torch

    _require(all(isinstance(t, torch.Tensor) and t.device.type == "cpu" and
                 t.layout == torch.strided and t.is_contiguous() and not t.is_quantized
                 for t in state.values()), "expected dense contiguous CPU tensors")
    scales = {k + ".scale" for k in PROJECTIONS} if encoding else set()
    _require(not encoding or (part == "llm" and encoding == QUANTIZATION and scales <= state.keys()),
             "missing or unknown int8 scales")
    geometry = {k: tuple(t.shape) for k, t in state.items() if k not in scales}
    _require(fingerprint(geometry) == _SCHEMA[part], "incompatible parameter names or shapes for " + part)
    if encoding:
        for name in PROJECTIONS:
            state[name] = _restore(state[name], state.pop(name + ".scale"))
    if part == "llm":
        _require(state[HEAD].dtype == state[EMBED].dtype and torch.equal(state[HEAD], state[EMBED]),
                 "conflicting tied Qwen2 embedding and language head")
        state[HEAD] = state[EMBED]
    for name, tensor in state.items():
        _require(tensor.dtype in (torch.float32, torch.float16, torch.bfloat16),
                 "unsupported or undeclared quantization in " + part)
        _require(name == HEAD or _finite(tensor), "non-finite " + part + " parameter")
    return state


def load_state(inv: Inventory, part: str) -> dict:
    """Load one validated CPU state at a time. Consumer must still use strict=True."""
    name = inv.component(part)
    state = _unwrap(_read(inv, name), part)
    return _check(state, part, inv.quantization if part == "llm" else None)


def load_speakers(inv: Inventory) -> dict:
    """Read a local speaker table if pinned. The frontend checks the mode-specific tensor schema."""
    if not any(a.name == _SPEAKERS for a in inv.files):
        return {}
    import torch
    speakers = _read(inv, _SPEAKERS)
    for key, record in speakers.items():
        _require(isinstance(key, str) and 0 < len(key) <= 256 and isinstance(record, dict) and record
                 and all(isinstance(k, str) and isinstance(t, torch.Tensor) and t.device.type == "cpu"
                         and t.layout == torch.strided and t.ndim <= 3 and t.numel() <= 1500 * 80 and t.dtype in
                         (torch.float32, torch.float16, torch.bfloat16, torch.int32, torch.int64)
                         for k, t in record.items()), "unsupported speaker record")
    return speakers


def analyze_weights(inv: Inventory) -> dict:
    """Report post-load parameter counts with the tied Qwen head counted once."""
    report = {}
    for part in PARTS:
        state = load_state(inv, part)
        counts = Counter()
        for name, t in state.items():
            if name != HEAD:
                counts[str(t.dtype)] += t.numel()
        report[part] = dict(tensors=len(state), parameters=sum(counts.values()), dtypes=dict(counts),
                            schema=_SCHEMA[part], file=inv.component(part))
        del state
    return report
