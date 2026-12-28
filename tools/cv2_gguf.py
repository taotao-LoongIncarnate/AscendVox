"""Restore reviewed CV2 language models without using GGUF tokenizers or external code."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.cosyvoice2 import weights
from models.cosyvoice2.inventory import Asset, Inventory, _require, inspect_model
from tools import cv2_import as convert
from tools.cv2_dequant import _geometry
from tools.cv2_fetch import MODEL_ID, Failure, _install, _parent


REPO = "Tinysoft/Cosyvoice2-0.5B-GGUF"
REVISION = "8c8443b92b10ee6a95cb70758054e57d9ccbfc74"
FILENAME = "cosyvoice_q8.gguf"
SIZE = 688_660_480
SHA256 = "c4a0cd9d26180dea5d80fe4a3474b5a869b0c7e67f83e0eb49db2224a27b17f8"
_BIAS = "llm_decoder.bias"
# Bind the exact little-endian v3 architecture, quantization version, tokenizer
# arrays and template as opaque bytes. No template, token or merge is evaluated.
_PREFIX_SIZE = 5_695_515
_PREFIX_HASH = "4576947d9f225c9d730037a3a3b16a16fd00d5aa28a224a040bb4bf8b6312cd9"
_KV = 23
_VOCAB = 158528
_F32, _F16, _Q5_0, _Q8, _Q4_K, _Q6_K = 0, 1, 6, 8, 12, 14
# GGML type -> weights and bytes per block.
_BLOCKS = {_Q5_0: (32, 22), _Q8: (32, 34), _Q4_K: (256, 144), _Q6_K: (256, 210)}
_MODULES = {
    "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output", "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down", "input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm",
}


@dataclass(frozen=True)
class Release:
    repo: str
    revision: str
    filename: str
    size: int
    sha256: str
    prefix_size: int
    prefix_hash: str
    metadata: int
    matrix: int
    role: str
    base_bias: bool = False
    decoded_sha256: str | None = None


def _q8():
    return Release(REPO, REVISION, FILENAME, SIZE, SHA256, _PREFIX_SIZE, _PREFIX_HASH, _KV, _Q8, "gguf-q8_0")


# The file named cosyvoice_f16.gguf at this revision lacks output.bias.
TINY_F16 = Release(
    REPO, REVISION, "cosyvoice.gguf", 1_290_449_920,
    "4fa1bf80f38f0b0f75ed0c7aab4d0cf5f1822d9db2b65ec7e8cfd061e5e26d49", 5_695_515,
    "dbcf377393b3119a3e2e68afb349ce4c7047649fbc410754d3e357c91d703341", 23, _F16, "gguf-tinysoft-f16")
VOKRA = Release(
    "vokra/cosyvoice2-0.5b", "d707e0277e2a29e8fbd3972aec1b6a1cba0192ea", "cosyvoice2-0.5b.gguf",
    2_567_779_936, "bf4d5eb7d4be00118be4fa3c2605957e3699185d9dd1159a8710e6e8dd07c4c4", 1283,
    "bbc930979dd0c9e9e3b655ce84f02b90591448a690bd9ff2379045aaff2c0fdf", 25, _F32, "gguf-vokra-f32")


# These three derivatives are only available through an explicit merge.
# The last two hashes pin the active FP32 rows in file order, independently
# decoded with gguf 0.19.0. They exclude the one missing vector.
_PARTIAL = (
    Release(REPO, REVISION, "cosyvoice_f16.gguf", 1_289_815_776,
            "f625aefc06556fe5e7b99dd8eda81932e4b2fc0e8094dbcbc73fe1e98740812b", 5_695_513,
            "82c535d7180edbef94c081e654dc5d4ef32cc68fe93659681c77b978e35a262f", 23, _F16,
            "gguf-tinysoft-f16-base-bias", True),
    Release(REPO, REVISION, "cosyvoice_q4k.gguf", 501_500_640,
            "6c9aad8666e65ff863c157e83eb2688df4d9938bb2069193e77dc620a1f5988d", 5_695_513,
            "ae8ab9c673de67a7dc14279afd5b4e695cad0aca27efe298a3ca281ed24fae01", 23, _Q4_K,
            "gguf-tinysoft-q4k-base-bias", True,
            "bfc7ad90de33c4a7637bf2996a7d26c8f0544bfc4bf0393c08647379c56390c5"),
    Release(REPO, REVISION, "cosyvoice_q6k.gguf", 662_694_624,
            "85e858d30e1bda55938f461d120d3293982a3f801d5974ce1a13ff4cbaaa0f69", 5_695_513,
            "1e02ce47c69b552db8ec90d3a36ea3e7f4ff7c7d2e15787e21f5322aa2fca5ce", 23, _Q6_K,
            "gguf-tinysoft-q6k-base-bias", True,
            "d7cbd477316640a034e1e4b43e97d7ccc9bdb1cb9d07f76201cdcf0fb3c462d9"),
)


@dataclass(frozen=True)
class Entry:
    shape: tuple[int, ...]
    kind: int
    # Consecutive row ranges in file order. None denotes verified inactive rows.
    sections: tuple[tuple[str | None, int, float | None], ...]

    @property
    def stride(self):
        if self.kind in _BLOCKS:
            width, length = _BLOCKS[self.kind]
            _require(len(self.shape) == 2 and not self.shape[1] % width, "unaligned GGUF block")
            return length * (self.shape[1] // width)
        return (4 if self.kind == _F32 else 2) * math.prod(self.shape[1:])


def _layout(matrix=_Q8):
    dense, packed = _geometry(True, convert._PADDED_TEXT)
    shapes = {**dense, **packed}
    if matrix == _F32:
        # Vokra stores both the embedding and its tied head as separate matrices.
        table = {key: Entry(shape, _F32, ((key, shape[0], None),)) for key, shape in shapes.items()}
        del shapes[weights.HEAD]
        return table, shapes
    _require(matrix in (_Q8, _F16), "unsupported GGUF storage")
    del shapes[weights.HEAD]  # Restored by the CV2 tied-embedding rule.
    text, dim = shapes[weights.EMBED]
    tasks, speech = shapes["llm_embedding.weight"][0], shapes["speech_embedding.weight"][0]
    head = text + tasks
    tail = _VOCAB - head - speech
    _require(tail > 0 and dim % 32 == 0, "unexpected CV2 embedding geometry")
    table = {
        "token_embd.weight": Entry((_VOCAB, dim), matrix, (
            (weights.EMBED, text, None), ("llm_embedding.weight", tasks, None),
            ("speech_embedding.weight", speech, None), (None, tail, 0.))),
        "output.weight": Entry((_VOCAB, dim), matrix, (
            (None, head, 0.), ("llm_decoder.weight", speech, None), (None, tail, 0.))),
        "output.bias": Entry((_VOCAB,), _F32, (
            (None, head, -99840.), ("llm_decoder.bias", speech, None), (None, tail, 0.))),
    }
    for key, shape in shapes.items():
        if key == "llm.model.model.norm.weight":
            label = "output_norm.weight"
        elif key.startswith("llm.model.model.layers."):
            layer, rest = key.removeprefix("llm.model.model.layers.").split(".", 1)
            module, param = rest.rsplit(".", 1)
            label = f"blk.{layer}.{_MODULES[module]}.{param}"
        else:
            continue
        _require(label not in table, "duplicate GGUF mapping")
        table[label] = Entry(shape, matrix if key in packed else _F32, ((key, shape[0], None),))

    covered = {}
    for info in table.values():
        _require(sum(n for _, n, _ in info.sections) == info.shape[0] and
                 (len(info.shape) == 1 if info.kind == _F32 else len(info.shape) == 2 and info.shape[1] % 32 == 0),
                 "invalid GGUF mapping geometry")
        for key, n, _ in info.sections:
            if key is not None:
                _require(key not in covered, "duplicate target in GGUF mapping")
                covered[key] = (n, *info.shape[1:])
    _require(covered == shapes, "incomplete GGUF to CV2 mapping")
    return table, shapes


def _storage(release):
    if not release.base_bias:
        return _layout(release.matrix)
    table, shapes = _layout(_F16 if release.matrix == _F16 else _Q8)
    del table["output.bias"]
    if release.matrix == _F16:
        return table, shapes
    # These reviewed exports are mixed. With an input width of 896, only
    # the down projections have the 256-aligned row width for K blocks.
    wide = {0, 1, 2, 5, 8, 11, 14, 17, 20, 21, 22, 23}
    for key, info in table.items():
        if info.kind == _F32 or key == "output.weight":
            continue
        if key.endswith(".ffn_down.weight"):
            kind = _Q6_K if release.matrix == _Q6_K or int(key.split(".")[1]) in wide else _Q4_K
        elif release.matrix == _Q6_K or key.endswith(".attn_v.weight") and int(key.split(".")[1]) in wide:
            kind = _Q8
        else:
            kind = _Q5_0
        table[key] = Entry(info.shape, kind, info.sections)
    return table, shapes


def _header(read, size, table, release=None):
    """Verify a pinned metadata prefix and its consecutive, 32-byte aligned tensors."""
    release = release or _q8()
    prefix = read(release.prefix_size)
    _require(prefix[:24] == struct.pack("<4sIQQ", b"GGUF", 3, len(table), release.metadata)
             and hashlib.sha256(prefix).hexdigest() == release.prefix_hash, "wrong GGUF header or metadata")
    cursor, offset = release.prefix_size, 0
    order, seen = [], set()
    for _ in table:
        n, = struct.unpack("<Q", read(8))
        _require(0 < n <= 96, "invalid GGUF tensor name")
        name = read(n).decode("ascii")
        _require(name not in seen and name in table, "unexpected or repeated GGUF tensor")
        seen.add(name)
        info = table[name]
        rank, = struct.unpack("<I", read(4))
        _require(rank == len(info.shape), "unexpected GGUF tensor rank")
        dims = struct.unpack("<"+"Q"*rank, read(8*rank))
        kind, start = struct.unpack("<IQ", read(12))
        # Vokra writes PyTorch dimensions in their original order. Its payload
        # remains row-major. Tinysoft uses GGML's fastest-dimension-first header.
        expected = info.shape if release.matrix == _F32 else info.shape[::-1]
        _require(dims == expected and kind == info.kind and start == offset and start % 32 == 0,
                 "invalid GGUF tensor geometry, storage or offset")
        cursor += 24 + n + 8*rank
        offset += info.shape[0] * info.stride
        offset += -offset % 32
        order.append(info)
    pad = (-cursor) % 32
    _require(read(pad) == bytes(pad) and cursor + pad + offset == size, "wrong GGUF padding or data length")
    return order


def _k_blocks(raw, kind):
    """Decode little-endian GGML blocks to row-major FP32. Group order matters."""
    import numpy as np

    width, length = _BLOCKS[kind]
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, length)
    if kind == _Q5_0:
        # A 32-bit plane precedes the 16 low/high nibble pairs.
        scale = b[:, :2].view("<f2").astype(np.float32)
        top = np.unpackbits(b[:, 2:6], axis=1, bitorder="little")
        low = np.concatenate((b[:, 6:] & 15, b[:, 6:] >> 4), axis=1)
        return scale * ((low | (top << 4)).astype(np.int8) - 16)
    if kind == _Q4_K:
        # Eight scale and offset pairs, each six bits, for eight 32-value groups.
        first, second, last = np.split(b[:, 4:16], (4, 8), axis=1)
        scale = np.concatenate((first & 63, (last & 15) | ((first >> 6) << 4)), axis=1)
        offset = np.concatenate((second & 63, (last >> 4) | ((second >> 6) << 4)), axis=1)
        factors = b[:, :4].view("<f2").astype(np.float32)
        pairs = b[:, 16:].reshape(-1, 4, 32)
        codes = np.stack((pairs & 15, pairs >> 4), axis=2).reshape(-1, 8, 32)
        d = factors[:, :1] * scale
        m = factors[:, 1:] * offset
        return (d[:, :, None] * codes - m[:, :, None]).reshape(-1, width)
    _require(kind == _Q6_K, "unsupported GGUF storage")
    # Two 128-value halves, each with four 32-value planes of high bits.
    pairs = b[:, :128].reshape(-1, 2, 64)
    low = np.concatenate((pairs & 15, pairs >> 4), axis=2).reshape(-1, 2, 4, 32)
    shifts = np.array([0, 2, 4, 6], dtype=np.uint8)[:, None]
    high = (b[:, 128:192].reshape(-1, 2, 1, 32) >> shifts) & 3
    codes = (low | (high << 4)).reshape(-1, 16, 16).astype(np.int8) - 32
    factors = b[:, 208:].view("<f2").astype(np.float32) * b[:, 192:208].view(np.int8)
    return (factors[:, :, None] * codes).reshape(-1, width)


def _decode(raw, info, count):
    import numpy as np

    _require(len(raw) == count*info.stride, "truncated GGUF tensor")
    if info.kind in (_F32, _F16):
        dtype = "<f4" if info.kind == _F32 else "<f2"
        values = np.frombuffer(raw, dtype=dtype).reshape(count, *info.shape[1:]).astype(np.float32, copy=False)
    elif info.kind in (_Q5_0, _Q4_K, _Q6_K):
        values = _k_blocks(raw, info.kind).reshape(count, info.shape[1])
    else:
        _require(info.kind == _Q8, "unsupported GGUF storage")
        # GGML Q8_0 stores each group as one FP16 scale followed by 32 signed int8 values.
        blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
        d = blocks[:, :2].view("<f2").astype(np.float32)
        q = blocks[:, 2:].view(np.int8)
        _require(np.isfinite(d).all() and (d >= 0).all() and (q >= -127).all()
                 and not q[d[:, 0] == 0].any(), "invalid Q8_0 scale or code")
        values = (q*d).reshape(count, info.shape[1])
    _require(np.isfinite(values).all(), "non-finite GGUF values")
    return values


class GGUFSource:
    """Read only the pinned local GGUF, never supplementary files from its directory."""

    def __init__(self, path, *, gguf_base_bias=False):
        path = convert._local(path)
        _require(path.suffix == ".gguf", "expected a local .gguf file")
        releases = (_q8(), TINY_F16, VOKRA, *_PARTIAL)
        asset = Asset.pin(path.parent, path.name, max(item.size for item in releases))
        release = next((r for r in releases if r.size == asset.size and r.sha256 == asset.sha256), None)
        _require(release is not None, "unknown GGUF release or wrong SHA-256")
        _require(gguf_base_bias is release.base_bias,
                 "GGUF without output.bias requires --gguf-base-bias" if release.base_bias
                 else "GGUF already has output.bias; omit --gguf-base-bias")
        self.release, self.role = release, release.role
        self._bias = None
        self.inventory = Inventory(path.parent, (asset,), 25, None)
        self.groups = (path.name,)
        self.table, self.shapes = _storage(release)

    def bind_bias(self, base):
        _require(self.release.base_bias and base.model_id == MODEL_ID and not base.quantization,
                 "expected the official floating-point base for the bias merge")
        # Match the vector rounding in the complete Tinysoft FP16 and Q8 releases.
        self._bias = weights.load_state(base, "llm")[_BIAS].bfloat16().float()

    def precision(self):
        if self.release.matrix in (_F16, _F32):
            return dict(matrix_dtype="fp16" if self.release.matrix == _F16 else "fp32")
        if self.release.matrix == _Q8:
            return dict(source_quantization=dict(method="Q8_0", bits=8, group_size=32))
        kinds = {_Q5_0: "Q5_0", _Q8: "Q8_0", _Q4_K: "Q4_K", _Q6_K: "Q6_K"}
        counts = {}
        for info in self.table.values():
            if info.kind in kinds:
                name = kinds[info.kind]
                counts[name] = counts.get(name, 0) + 1
        return dict(source_quantization=dict(method="mixed-ggml", matrix_counts=counts))

    def provenance(self):
        if not self.release.base_bias:
            return {}
        return dict(inherited_llm_parameters=[_BIAS], bias_source=MODEL_ID, bias_rounding="bf16")

    def verify(self):
        return self.inventory.path(self.groups[0])

    def blocks(self):
        release = self.release
        tied = {k: hashlib.sha256() for k in (weights.HEAD, weights.EMBED)} if weights.HEAD in self.table else {}
        digest = hashlib.sha256()
        decoded = hashlib.sha256() if release.decoded_sha256 else None
        with self.verify().open("rb") as stream:
            def take(n):
                data = stream.read(n)
                _require(len(data) == n, "truncated GGUF file")
                digest.update(data)
                return data

            for info in _header(take, release.size, self.table, release):
                batch = max(1, (1 << 18) // math.prod(info.shape[1:]))
                for key, rows, fill in info.sections:
                    for pos in range(0, rows, batch):
                        count = min(batch, rows - pos)
                        raw = take(count * info.stride)
                        values = _decode(raw, info, count)
                        if key in tied:
                            tied[key].update(raw)
                            if key == weights.HEAD:
                                continue
                        if key is None:
                            _require((values == fill).all(), "unexpected inactive GGUF rows or mask")
                        else:
                            if decoded is not None:
                                decoded.update(values.astype("<f4", copy=False).tobytes())
                            yield key, pos, values, raw
                pad = -(info.shape[0] * info.stride) % 32
                _require(not pad or take(pad) == bytes(pad), "unexpected GGUF tensor padding")
            if decoded is not None:
                _require(decoded.hexdigest() == release.decoded_sha256, "decoded GGUF reference mismatch")
            if tied:
                _require(tied[weights.HEAD].digest() == tied[weights.EMBED].digest(), "GGUF tied embeddings differ")
            _require(not stream.read(1) and digest.hexdigest() == release.sha256, "GGUF changed during decoding")
        self.verify()

    def read(self):
        import torch

        state = {}
        if self.release.base_bias:
            _require(self._bias is not None, "missing official speech bias")
            state[_BIAS] = self._bias
        for key, pos, values, _ in self.blocks():
            if key not in state:
                state[key] = torch.empty(self.shapes[key], dtype=torch.float32, device="cpu")
            state[key].numpy()[pos:pos + len(values)] = values
        _require(state.keys() == self.shapes.keys(), "incomplete GGUF state")
        return state


def _check_reference(ref, raw, actual, matrix=_Q8):
    """Reconstruct active values independently, starting from the official LLM."""
    import numpy as np

    if matrix == _F32:
        _require(np.array_equal(ref.float().numpy(), actual), "GGUF differs from the FP32 reference")
        return
    rounded = ref.bfloat16().float().numpy()
    if matrix == _F16 and rounded.ndim == 2:
        _require(np.array_equal(rounded.astype("<f2").astype(np.float32), actual),
                 "GGUF matrix differs from the BF16-rounded FP16 reference")
        return
    if rounded.ndim == 1:
        _require(np.array_equal(rounded, actual), "GGUF vector differs from the BF16-rounded reference")
        return
    x = rounded.reshape(-1, 32)
    scale = np.abs(x).max(axis=1) / np.float32(127)
    inv = np.divide(np.float32(1), scale, out=np.zeros_like(scale), where=scale > 0)
    v = x * inv[:, None]
    # GGML roundf rounds half away from zero. Widen to avoid rounding twice near half.
    codes = np.copysign(np.floor(np.abs(v).astype(np.float64) + 0.5), v).astype(np.int8)
    stored = np.frombuffer(raw, dtype=[("d", "<f2"), ("q", "i1", (32,))])
    fp16 = scale.astype("<f2")
    _require(np.array_equal(fp16, stored["d"]) and np.array_equal(codes, stored["q"])
             and np.array_equal(actual.reshape(-1, 32), codes * fp16.astype(np.float32)[:, None]),
             "GGUF codes, scales or decoded values differ from the reference")


def _audit(base, source):
    import numpy as np

    state = weights.load_state(base, "llm")
    norm = error = max_abs = 0.
    matrices = floats = 0
    for key, pos, values, raw in source.blocks():
        ref = state[key][pos:pos + len(values)]
        if not source.release.decoded_sha256 or values.ndim == 1:
            _check_reference(ref, raw, values, source.release.matrix)
        original = ref.double().numpy()
        delta = original - values
        norm += float(np.sum(original ** 2))
        error += float(np.sum(delta ** 2))
        max_abs = max(max_abs, float(np.max(np.abs(delta))))
        if values.ndim == 2:
            matrices += values.size
        else:
            floats += values.size
    missing = math.prod(source.shapes[_BIAS]) if source.release.base_bias else 0
    _require(norm > 0 and matrices + floats + missing == sum(map(math.prod, source.shapes.values())),
             "incomplete GGUF reference audit")
    del state
    base.verify()
    source.verify()
    codes = matrices if source.release.matrix == _Q8 else 0
    return dict(base=base.model_id, matched_matrix_elements=matrices, matched_codes=codes, matched_scales=codes // 32,
                matched_vector_elements=floats, relative_l2=math.sqrt(error / norm), max_absolute=max_abs)


def import_gguf(model_dir, source, output=None, *, base_id, check_only=False, input_id=None, gguf_base_bias=False):
    """Audit or publish a reviewed GGUF LLM with the original CV2 frontend and vocoder."""
    started = perf_counter()
    _require(type(check_only) is bool and check_only == (output is None), "choose check-only or a new output")
    _require(base_id == MODEL_ID, "expected the reviewed official base identity")
    root, path = convert._local(model_dir), convert._local(source)
    _require(not path.is_relative_to(root), "keep GGUF input separate from the base")
    if not check_only:
        target = convert._local(output)
        _require(not any(target.is_relative_to(p) for p in (ROOT, root, path.parent))
                 and target.parent.is_dir() and not os.path.lexists(target),
                 "expected a new output outside source directories with an existing parent")
    src = GGUFSource(path, gguf_base_bias=gguf_base_bias)
    export = src.release
    _require(input_id is None or input_id == export.sha256, "GGUF input identity changed")
    base = inspect_model(root)
    _require(base.model_id == MODEL_ID and not base.quantization, "wrong or quantized base model")
    import torch

    with torch.no_grad():
        if check_only:
            report = _audit(base, src)
        else:
            if export.base_bias:
                src.bind_bias(base)
            with _parent(target) as parent, tempfile.TemporaryDirectory(dir=target.parent, prefix=".cv2-") as tmp:
                build = Path(tmp, "model")
                build.mkdir(mode=0o700)
                report = convert._build(base, {"llm": src}, build, False)
                with _parent(build) as work:
                    try:
                        _install(work, build.name, parent, target.name)
                    except Failure as exc:
                        raise ValueError("cannot publish to this filesystem without replacement") from exc
    return dict(report, check_only=check_only, source_repo=export.repo, revision=export.revision,
                filename=export.filename, source_sha256=export.sha256, gguf_tensors=len(src.table),
                unique_llm_tensors=len(src.shapes), source_format=export.role,
                seconds=round(perf_counter() - started, 3), **src.provenance(), **src.precision())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path, help="pinned local official CV2 model")
    parser.add_argument("--base-id", required=True, help="reviewed official model identity")
    parser.add_argument("--source", "--gguf", required=True, type=Path, help="reviewed Tinysoft or Vokra GGUF")
    parser.add_argument("--gguf-base-bias", action="store_true",
                        help="explicitly merge the BF16-rounded official speech bias with a partial Tinysoft GGUF")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path, help="new SDK model directory, outside both inputs")
    action.add_argument("--check-only", action="store_true", help="re-encode reference and audit without writing")
    args = parser.parse_args()
    try:
        import torch
        torch.set_num_threads(1)
        print(json.dumps(import_gguf(**vars(args)), indent=2, allow_nan=False))
    except (ValueError, ImportError, OSError, RuntimeError) as exc:
        parser.exit(1, f"Cannot import CosyVoice 2 GGUF: {exc}\n")


if __name__ == "__main__":
    main()
