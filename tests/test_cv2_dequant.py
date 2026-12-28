"""Independent CPU checks for CV2 W4 import. Optional official input is pinned and memory-mapped."""
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i + 1]).resolve(strict=True) / "app"
    del sys.argv[i:i + 2]
sys.path.insert(0, str(ROOT))

from core.graph import fingerprint
from models.cosyvoice2 import inventory, weights
from tools import cv2_dequant as w4
from tools import cv2_import as convert
from tools.cv2_fetch import FILES

MODEL = None
if "--model-dir" in sys.argv:
    pos = sys.argv.index("--model-dir")
    MODEL = Path(sys.argv[pos + 1])
    del sys.argv[pos:pos + 2]

try:
    import numpy as np
    import torch
    from safetensors.torch import save_file
    torch.set_num_threads(1)
except ImportError:
    torch = None


def dump(path, obj):
    path.write_text(json.dumps(obj), encoding="utf8")


def config(fmt, **changes):
    if fmt == "bnb-int8":
        q = dict(quant_method="bitsandbytes", load_in_8bit=True, load_in_4bit=False,
                 bnb_4bit_quant_type="fp4", bnb_4bit_use_double_quant=False, llm_int8_threshold=6.)
    elif fmt in ("bnb-nf4", "bnb-fp4"):
        q = dict(quant_method="bitsandbytes", load_in_4bit=True, bnb_4bit_quant_type=fmt[4:],
                 bnb_4bit_quant_storage="uint8", bnb_4bit_use_double_quant=fmt == "bnb-nf4")
    elif fmt == "awq-gemm":
        q = dict(quant_method="awq", bits=4, group_size=32, zero_point=True, version="gemm")
    else:
        q = dict(quant_method="gptq", checkpoint_format=fmt, bits=4, group_size=32, desc_act=False, sym=True)
    return {**q, **changes}


class Contracts(unittest.TestCase):
    def test_supported_specs(self):
        for fmt in w4._INTEGER:
            for g in (-1, 32, 64, 128):
                q = config(fmt, group_size=g)
                spec = w4._spec(q, fmt)
                self.assertEqual(spec.group, g)
                self.assertEqual(spec.shapes(4864, 896)["scales"], (1 if g == -1 else 896 // g, 4864))
                self.assertEqual(spec.shapes(896, 4864)["qweight"],
                                 (4864, 112) if fmt == "awq-gemm" else (608, 896))
                self.assertRaises(ValueError, spec.shapes, 123, 896)
                self.assertRaises(ValueError, spec.shapes, 896, 123)
                for change in (dict(bits=4.), dict(bits=True), dict(bits=8), dict(quant_method="unknown"),
                               dict(group_size=32.), dict(group_size=0), dict(group_size=48), dict(other=None)):
                    self.assertRaises(ValueError, w4._spec, {**q, **change}, fmt)
        spec = w4._spec(config("gptq", group_size=128), "gptq")
        self.assertRaises(ValueError, spec.shapes, 896, 96)

    def test_bitsandbytes_specs(self):
        for fmt in ("bnb-nf4", "bnb-fp4"):
            q = config(fmt)
            spec = w4._spec(q, fmt)
            self.assertEqual(spec.fields(4864, 896)["weight"], ((2179072, 1), "U8"))
            for change in (dict(_load_in_4bit=False), dict(load_in_8bit=True), dict(bnb_4bit_use_double_quant=1),
                           dict(bnb_4bit_quant_storage="float16"), dict(llm_int8_skip_modules=["q_proj"])):
                self.assertRaises(ValueError, w4._spec, {**q, **change}, fmt)
            self.assertRaises(ValueError, w4._spec, q, "bnb-fp4" if fmt == "bnb-nf4" else "bnb-nf4")

    def test_int8_is_distinct_from_exporter_default_fp4_fields(self):
        q = config("bnb-int8")
        spec = w4._spec(q, "bnb-int8")
        self.assertEqual(spec.fields(128, 896)["weight"], ((128, 896), "I8"))
        self.assertRaises(ValueError, w4._spec, q, "bnb-fp4")
        for change in (dict(load_in_4bit=True), dict(_load_in_8bit=False), dict(bnb_4bit_use_double_quant=True)):
            self.assertRaises(ValueError, w4._spec, {**q, **change}, "bnb-int8")

    def test_reject_ambiguous_formats(self):
        for change in (dict(version="gemv"), dict(version="marlin"), dict(zero_point=False),
                       dict(zero_point=1), dict(backend="llm-awq"), dict(modules_to_not_convert=["k_proj"]),
                       dict(do_fuse=True), dict(checkpoint_format="gptq")):
            self.assertRaises(ValueError, w4._spec, config("awq-gemm", **change), "awq-gemm")
        for change in (dict(checkpoint_format="gptq_v2"), dict(format="gptq"), dict(pack_dtype="int8"),
                       dict(sym=1), dict(desc_act=None), dict(static_groups=1), dict(is_marlin_format=True),
                       dict(dynamic={}), dict(lm_head=True), dict(damp_percent=math.nan)):
            self.assertRaises(ValueError, w4._spec, config("gptq", **change), "gptq")
        for key in ("quant_method", "bits", "desc_act", "group_size", "checkpoint_format", "sym"):
            q = config("gptq")
            del q[key]
            self.assertRaises(ValueError, w4._spec, q, "gptq")
        self.assertRaises(ValueError, w4._spec, config("awq-gemm"), "gptq")

    def test_autogptq_metadata_is_mandatory_if_format_absent(self):
        q = config("gptq", damp_percent=.01, is_marlin_format=False)
        del q["checkpoint_format"]
        spec = w4._spec(q, "gptq")
        self.assertTrue(spec.legacy)
        meta = dict(format="pt", auto_gptq_version="0.7.1", gptq_bits="4", gptq_is_marlin_format="False",
                    gptq_group_size="32", gptq_desc_act="False", gptq_damp_percent="0.01")
        w4._metadata(meta, spec, q)
        for k in meta:
            self.assertRaises(ValueError, w4._metadata, {**meta, k: "different"}, spec, q)
        for invalid in ({}, {"format": "pt"}, {"format": "pt", "unknown": "untrusted"}):
            self.assertRaises(ValueError, w4._metadata, invalid, spec, q)
        self.assertRaises(ValueError, w4._metadata, meta, w4.Spec("gptq_v2", 32), q)
        self.assertRaises(ValueError, w4._spec, q, "gptq_v2")

    def test_full_official_shapes(self):
        for native in (True, False):
            for fmt in w4._INTEGER:
                spec = w4._spec(config(fmt, group_size=128), fmt)
                dense, packed = w4._geometry(native, 158229)
                self.assertEqual(len(packed), 168)
                self.assertEqual(len(dense), 127 if native else 124)
                tables = {k: (v, "F16") for k, v in dense.items()}
                for key, shape in packed.items():
                    for field, dims in spec.shapes(*shape).items():
                        name = key.removesuffix("weight") + field
                        tables[name] = (dims, "F16" if field == "scales" else "I32")
                self.assertEqual(w4._validate(tables, native, 158229, spec), packed)
                self.assertIn((128, 896), packed.values())
                if native:
                    self.assertEqual(fingerprint({**dense, **packed}), weights._SCHEMA["llm"])
                del tables[next(k for k in tables if k.endswith("down_proj.scales"))]
                self.assertRaises(ValueError, w4._validate, tables, native, 158229, spec)

    def test_malformed_safetensors(self):
        q = config("gptq_v2")
        spec = w4._spec(q, "gptq_v2")
        desc = dict(shape=[2], dtype="I32", data_offsets=[0, 8])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"
            def run(obj, data=bytes(8)):
                s = (obj if isinstance(obj, str) else json.dumps(obj)).encode()
                s += b" " * (-len(s) % 8)
                path.write_bytes(struct.pack("<Q", len(s)) + s + data)
                return w4._header(path, path.stat().st_size, spec, q)

            self.assertEqual(run({"a": desc}), ({"a": ((2,), "I32")}, 8))
            for change in (dict(shape=[True, 2]), dict(shape=[-2]), dict(dtype="U32"),
                           dict(data_offsets=[0, 4]), dict(data_offsets=[1, 9]), dict(external="unsafe")):
                self.assertRaises(ValueError, run, {"a": {**desc, **change}})
            self.assertRaises(ValueError, run, {"a": desc}, bytes(9))
            self.assertRaises(ValueError, run, {"a": desc}, bytes(7))
            self.assertRaises(ValueError, run, {"a": desc, "b": desc})
            self.assertRaisesRegex(ValueError, "duplicate", run, '{"a":{}, "a":{}}')
            self.assertRaises(ValueError, run, {"a": desc, "__metadata__": {"format": "tf"}})


def _pack(rows, order):
    """Scalar reference encoder, combining Python integers without tensor shifts."""
    words = [[sum(int(row[start+j]) * (16**i) for i, j in enumerate(order))
              for start in range(0, len(row), 8)] for row in rows]
    return torch.from_numpy(np.array(words, dtype="<u4").view("<i4"))


def reference(fmt, codes, zero, scales, groups):
    # Use logical arrays [inputs, outputs] for direct arithmetic. Concatenate input
    # nibbles for GPTQ, output nibbles for AWQ. Zero points always pack across outputs.
    awq = fmt == "awq-gemm"
    order = [0, 2, 4, 6, 1, 3, 5, 7] if awq else list(range(8))
    weight = _pack(codes, order) if awq else _pack(codes.T, order).T.contiguous()
    packed = dict(qweight=weight, qzeros=_pack(zero - int(fmt == "gptq"), order),
                  scales=torch.from_numpy(scales))
    if not awq:
        packed["g_idx"] = torch.from_numpy(groups.astype("int32"))
    expected = np.stack([(codes[i] - zero[g]) * scales[g].astype("float32") for i, g in enumerate(groups)])
    return packed, torch.from_numpy(expected.T.copy())


def bnb_sample(spec, out, inp, rng):
    if spec.format == "bnb-int8":
        w = rng.integers(-127, 128, size=(out, inp), dtype=np.int8)
        scales = rng.uniform(0., .5, size=out).astype(np.float32)
        w[0] = 0
        scales[0] = 0.
        data = dict(weight=torch.from_numpy(w), SCB=torch.from_numpy(scales),
                    weight_format=torch.tensor(0, dtype=torch.uint8))
        return data, torch.from_numpy(w * scales[:, None] * np.float32(1 / 127))
    codes = rng.integers(0, 16, size=out*inp, dtype=np.uint8)
    payload = (codes[::2] << 4) | codes[1::2]
    table = np.array(w4._NF4 if spec.format == "bnb-nf4" else w4._FP4, dtype=np.float32)
    meta = dict(quant_type=spec.format[4:], blocksize=64, dtype="bfloat16", shape=[out, inp])
    arrays = {"weight": payload[:, None], "weight.quant_map": table}
    blocks = len(codes)//64
    if spec.nested:
        factors = np.arange(1, 1 + (blocks + 255)//256, dtype=np.float32) * .25
        points = np.linspace(-1., 1., 256, dtype=np.float32)
        scale_ids = rng.integers(0, 256, size=blocks, dtype=np.uint8)
        scales = points[scale_ids] * factors[np.arange(blocks)//256] + 1.
        arrays.update({"weight.absmax": scale_ids, "weight.nested_absmax": factors, "weight.nested_quant_map": points})
        meta.update(nested_dtype="float32", nested_blocksize=256, nested_offset=1.)
    else:
        scales = rng.uniform(.02, 2., size=blocks).astype(np.float32)
        arrays["weight.absmax"] = scales
    arrays[spec.state_key] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8).copy()
    reference = (table[codes] * np.repeat(scales, 64)).reshape(out, inp)
    return {k: torch.from_numpy(v) for k, v in arrays.items()}, torch.from_numpy(reference)


def sample(spec, out, inp, seed=1111):
    rng = np.random.default_rng(seed)
    if isinstance(spec, w4.BnbSpec):
        return bnb_sample(spec, out, inp, rng)
    group = inp if spec.group == -1 else spec.group
    shape = (inp // group, out)
    codes = rng.integers(0, 16, size=(inp, out), dtype="int16")
    scales = rng.uniform(.02, 2, size=shape).astype("float16")
    zero = np.full(shape, 8, dtype="int16") if spec.symmetric else rng.integers(
        int(spec.format == "gptq"), 16, size=shape, dtype="int16")
    groups = np.arange(inp) // group
    if spec.desc_act and not spec.static_groups:
        groups = rng.permutation(groups)
    return reference(spec.format, codes, zero, scales, groups)


@unittest.skipUnless(torch, "PyTorch, NumPy and safetensors required")
class Numeric(unittest.TestCase):
    def test_row_maximum_int8(self):
        spec = w4._spec(config("bnb-int8"), "bnb-int8")
        data, want = sample(spec, 128, 896)
        self.assertTrue(torch.equal(w4._bnb_unpack(data, want.shape, spec), want))
        for bad in (data["weight_format"].reshape(1), torch.tensor(1, dtype=torch.uint8)):
            self.assertRaises(ValueError, w4._bnb_unpack, dict(data, weight_format=bad), want.shape, spec)
        data["SCB"][1] = -1.
        self.assertRaises(ValueError, w4._bnb_unpack, data, want.shape, spec)

    def test_bitsandbytes_high_nibble_and_nested_scale_tail(self):
        for fmt in w4._BNB:
            for nested in (False, True):
                spec = w4._spec(config(fmt, bnb_4bit_use_double_quant=nested), fmt)
                data, want = sample(spec, 257, 64)
                self.assertTrue(torch.equal(w4._bnb_unpack(data, want.shape, spec), want))
                self.assertRaises(ValueError, w4._bnb_unpack, data, (64, 257), spec)
                data["weight.quant_map"][0] = 2.
                self.assertRaises(ValueError, w4._bnb_unpack, data, want.shape, spec)

    def test_reference_codes_and_distinct_nibble_axes(self):
        for spec in (w4.Spec("awq-gemm", 32), w4.Spec("gptq", 32, True, False),
                     w4.Spec("gptq", 32, True, True, True), w4.Spec("gptq_v2", 32, True),
                     w4.Spec("gptq_v2", -1), w4.Spec("awq-gemm", -1)):
            with self.subTest(spec=spec):
                fields, expected = sample(spec, 96, 64)
                for dtype in (torch.float16, torch.bfloat16, torch.float32):
                    scales = fields["scales"].to(dtype)
                    fields2 = {**fields, "scales": scales}
                    actual = w4._unpack(fields2, expected.shape, spec)
                    self.assertTrue(actual.is_contiguous())
                    self.assertEqual(actual.dtype, torch.float32)
                    if dtype == torch.bfloat16:
                        idx = fields.get("g_idx", torch.arange(64) // (64 // len(scales)))
                        ratio = expected / fields["scales"].float()[idx].T
                        self.assertTrue(torch.equal(actual, ratio.round() * scales.float()[idx].T))
                    else:
                        self.assertTrue(torch.equal(actual, expected))

    def test_zero_conventions_known_little_endian_words(self):
        # Logical output channels [0,1,...,7] encoded in a single AWQ word.
        base = dict(qweight=torch.full((32, 1), 0x75316420, dtype=torch.int32),
                    qzeros=torch.zeros((1, 1), dtype=torch.int32), scales=torch.ones(1, 8))
        got = w4._unpack(base, (8, 32), w4.Spec("awq-gemm", 32))
        self.assertTrue(torch.equal(got, torch.arange(8)[:, None].expand(8, 32)))
        fields = {**base, "qweight": torch.full((4, 8), -1, dtype=torch.int32),
                  "qzeros": torch.full((1, 1), 0x76543210, dtype=torch.int32),
                  "g_idx": torch.zeros(32, dtype=torch.int32)}
        for fmt, first in (("gptq", 14), ("gptq_v2", 15)):
            got = w4._unpack(fields, (8, 32), w4.Spec(fmt, 32))
            self.assertEqual(got[:, 0].tolist(), list(range(first, first-8, -1)))

    def test_permutation_and_zero_point_guards(self):
        spec = w4.Spec("gptq", 32, desc_act=True, symmetric=True)
        data, want = sample(spec, 64, 96)
        self.assertTrue(torch.equal(w4._unpack(data, want.shape, spec), want))
        for bad in (w4.Spec("gptq", 32, False), w4.Spec("gptq", 32, True, True, True),
                    w4.Spec("gptq_v2", 32, True, True)):
            self.assertRaises(ValueError, w4._unpack, data, want.shape, bad)
        for changed in (-1, 3, 2**31-1, (data["g_idx"][0].item()+1) % 3):
            group = data["g_idx"].clone()
            group[0] = changed
            self.assertRaises(ValueError, w4._unpack, {**data, "g_idx": group}, want.shape, spec)
        zeros = data["qzeros"].clone()
        zeros[0, 0] |= 15
        self.assertRaisesRegex(ValueError, "ambiguous", w4._unpack, {**data, "qzeros": zeros}, want.shape,
                               w4.Spec("gptq", 32, True))

    def test_bad_tensors_and_overflow(self):
        for fmt in w4._INTEGER:
            spec = w4._spec(config(fmt), fmt)
            data, want = sample(spec, 32, 64)
            self.assertRaises(ValueError, w4._unpack, dict(data, unknown=True), want.shape, spec)
            for k, tensor in data.items():
                self.assertRaises(ValueError, w4._unpack, {n: t for n, t in data.items() if n != k}, want.shape, spec)
                for invalid in (tensor[:1], tensor.long(), tensor[:, ::2] if tensor.ndim > 1 else tensor[::2]):
                    self.assertRaises(ValueError, w4._unpack, {**data, k: invalid}, want.shape, spec)
            for val in (0, -1., math.nan, math.inf, 3.3e38):
                scales = torch.full(data["scales"].shape, val, dtype=torch.float32)
                self.assertRaises(ValueError, w4._unpack, {**data, "scales": scales}, want.shape, spec)

    @unittest.skipUnless(MODEL, "pass --model-dir for one pinned, controlled Qwen2 submatrix")
    def test_official_submatrix(self):
        # Map only the reviewed official ZIP with weights_only=True. Touch one 128x256 slice.
        root = convert._local(MODEL)
        size, sha = FILES["llm.pt"]
        asset = inventory.Asset.pin(root, "llm.pt", size)
        self.assertEqual((asset.size, asset.sha256), (size, sha))
        name = inventory.BLANK + "config.json"
        n, config_hash = FILES[name]
        info = inventory.Asset.pin(root, name, n)
        self.assertEqual((info.size, info.sha256), (n, config_hash))
        inv = inventory.Inventory(root, (asset, info), 25, None)
        cfg = inventory._json(inv.path(name).read_bytes())
        w4._config(dict(cfg, quantization_config=config("awq-gemm")), inv)
        key = "llm.model.model.layers.0.self_attn.q_proj.weight"
        state = weights._unwrap(weights._read(inv, "llm.pt"), "llm")
        dense, packed = w4._geometry(True, cfg["vocab_size"])
        self.assertEqual({k: tuple(t.shape) for k, t in state.items()}, {**dense, **packed})
        original = state[key][:128, :256].T.contiguous().numpy().copy()
        del state
        self.assertEqual(original.shape, (256, 128))
        x = np.random.default_rng(2026).normal(size=(4, 256)).astype("float32")
        for fmt in w4._INTEGER:
            # Deliberately tiny test quantizer. It exercises serialization, not AWQ or GPTQ training.
            awq = fmt == "awq-gemm"
            group = np.arange(256) // 128 if awq else np.random.default_rng(1111).permutation(256) // 128
            chunks = np.stack([original[group == n] for n in range(2)])
            if fmt == "gptq":
                scales = (np.abs(chunks).max(1) / 7).astype("float16")
                zero = np.full((2, 128), 8, dtype="int16")
            else:
                scales = ((chunks.max(1) - chunks.min(1)) / 15).astype("float16")
                zero = np.clip(np.rint(-chunks.min(1) / scales), 0, 15).astype("int16")
            codes = np.clip(np.rint(original / scales[group]) + zero[group], 0, 15).astype("int16")
            data, expected = reference(fmt, codes, zero, scales, group)
            spec = w4.Spec(fmt, 128, desc_act=not awq, symmetric=fmt == "gptq")
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "part.safetensors"
                save_file(data, path, metadata={"format": "pt"})
                q = inventory.Asset.pin(path.parent, path.name, 1 << 20)
                fields = weights._read(inventory.Inventory(path.parent, (q,), 25, None), path.name)
            result = w4._unpack(fields, (128, 256), spec)
            self.assertTrue(torch.equal(result, expected))
            y = torch.nn.functional.linear(torch.from_numpy(x), result).numpy()
            torch.testing.assert_close(torch.from_numpy(y), torch.from_numpy(x @ expected.numpy().T),
                                       atol=2e-6, rtol=1e-5)
            err = float(np.linalg.norm(result.numpy().T - original) / np.linalg.norm(original))
            print(json.dumps(dict(format=fmt, elements=result.numel(), max_absolute_error_vs_reference=0.,
                                  relative_l2_vs_original=err)))


@unittest.skipUnless(torch, "PyTorch, NumPy and safetensors required")
class RoundTrip(unittest.TestCase):
    """Tiny one-layer CV2 with all seven projections, speech rows, biases and tied embeddings."""
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.src, self.base, self.target = [self.root / n for n in ("src", "base", "out")]
        self.src.mkdir()
        blank = self.base / inventory.BLANK
        blank.mkdir(parents=True)
        for name in inventory._REQUIRED + inventory._FRONTEND:
            (self.base / name).write_bytes(b"fixture")
        self.cfg = dict(model_type="qwen2", architectures=["Qwen2ForCausalLM"], hidden_size=64,
                        num_hidden_layers=1, intermediate_size=96, num_attention_heads=2, num_key_value_heads=1,
                        vocab_size=25, max_position_embeddings=32768, hidden_act="silu", rms_norm_eps=1e-6,
                        rope_theta=1e6, bos_token_id=3, eos_token_id=5, tie_word_embeddings=True)
        dump(blank / "config.json", self.cfg)
        dump(blank / "vocab.json", {"x": 0, "y": 1, "xy": 2})
        (blank / "merges.txt").write_text("x y\n")
        pins = {k: hashlib.sha256(b"fixture").hexdigest() for k in inventory._FRONTEND}
        stack.enter_context(patch.object(inventory, "_ONNX", pins))
        stack.enter_context(patch.object(inventory, "_metadata", return_value=25))
        stack.enter_context(patch.object(w4, "_ARCH", (1, 64, 32, 96)))
        stack.enter_context(patch.object(weights, "PROJECTIONS", weights.PROJECTIONS[:7]))
        stack.enter_context(patch.multiple(convert, _DIM=64, _TEXT=3, _PADDED_TEXT=25, _FIRST=23, _CODES=3,
                                           _SPEECH=6, _END=29, _TOTAL=31))
        dims = {weights.EMBED: (25, 64), weights.HEAD: (25, 64), "llm.model.model.norm.weight": (64,),
                "llm_embedding.weight": (2, 64), "llm_decoder.bias": (6,), "llm_decoder.weight": (6, 64),
                "speech_embedding.weight": (6, 64)}
        layer = "llm.model.model.layers.0."
        for key in ("input_layernorm", "post_attention_layernorm"):
            dims[layer + key + ".weight"] = (64,)
        for key, shape in zip(weights.PROJECTIONS, [(64, 64), (32, 64), (32, 64), (64, 64),
                                                    (96, 64), (96, 64), (64, 96)], strict=True):
            dims[key] = shape
            if key in weights.PROJECTIONS[:3]:
                dims[key.removesuffix("weight") + "bias"] = shape[:1]
        self.state = {k: torch.full(v, i + .125, dtype=torch.float16) for i, (k, v) in enumerate(dims.items())}
        self.state[weights.HEAD] = self.state[weights.EMBED]
        other = {"a": torch.ones(4)}
        schemas = {}
        for part, state in (("llm", self.state), ("flow", other), ("hift", other)):
            schemas[part] = fingerprint({k: tuple(v.shape) for k, v in state.items()})
            save_file({k: v for k, v in state.items() if k != weights.HEAD}, self.base / (part + ".safetensors"))
        stack.enter_context(patch.dict(weights._SCHEMA, schemas))
        self.inv = inventory.inspect_model(self.base)
        self.path = self.src / "model.safetensors"
        self.index = self.src / "model.safetensors.index.json"

    def create(self, fmt, layout="cv2", shards=False):
        self.fmt, self.layout = fmt, layout
        q = config(fmt)
        if fmt in ("gptq", "gptq_v2"):
            q.update(desc_act=True, sym=fmt == "gptq")
        cfg = dict(self.cfg, quantization_config=q, ascendvox_base_id=self.inv.model_id)
        self.want = dict(self.state)
        data = {k: v.clone() for k, v in self.state.items() if k not in weights.PROJECTIONS and k != weights.HEAD}
        spec = w4._spec(q, fmt)
        for i, key in enumerate(weights.PROJECTIONS):
            packed, self.want[key] = sample(spec, *self.state[key].shape, seed=2000+i)
            data.update({key.removesuffix("weight") + k: v for k, v in packed.items()})
        if layout == "grpo":
            cfg.update(tie_word_embeddings=False, vocab_size=31, eos_token_id=26)
            for filename in ("vocab.json", "merges.txt"):
                (self.src / filename).write_bytes((self.base / inventory.BLANK / filename).read_bytes())
            tokens = [*convert.SPECIAL, "<|s_0|>", "<|s_1|>", "<|s_2|>", "<|eos1|>", "<|eos2|>",
                      "<|eos3|>", "<|sos|>", "<|task_id|>"]
            dump(self.src / "tokenizer_config.json", dict(tokenizer_class="Qwen2TokenizerFast",
                 added_tokens_decoder={str(i): {"content": token} for i, token in enumerate(tokens, 3)}))
            data = {k.removeprefix("llm.model."): v for k, v in data.items() if k.startswith("llm.model.")}
            embed = torch.arange(31 * 64).reshape(31, 64).half()
            head = embed + 9
            bias = torch.full((31,), -torch.inf)
            bias[23:29] = torch.arange(6).float()
            data.update({"model.embed_tokens.weight": embed, "lm_head.weight": head, "lm_head.bias": bias})
            self.want.update({weights.EMBED: embed[:25], weights.HEAD: embed[:25], "llm_decoder.bias": bias[23:29],
                              "llm_embedding.weight": embed[29:], "speech_embedding.weight": embed[23:29],
                              "llm_decoder.weight": head[23:29]})
        self.cfg_file = self.src / "config.json"
        dump(self.cfg_file, cfg)
        self.export = cfg
        if shards:
            names = ["part1.safetensors", "part2.safetensors"]
            mapping = {k: names[i % 2] for i, k in enumerate(sorted(data))}
            for name in names:
                save_file({k: v for k, v in data.items() if mapping[k] == name}, self.src / name)
            count = sum(t.numel() * t.element_size() for t in data.values())
            self.shards = dict(metadata=dict(total_size=count), weight_map=mapping)
            dump(self.index, self.shards)
        else:
            save_file(data, self.path, metadata={"format": "pt"})
        return data

    def run_import(self, **changes):
        opts = dict(model_dir=self.base, output=self.target, base_id=self.inv.model_id,
                    source=self.src, layout=self.layout, format=self.fmt)
        return w4.import_w4(**{**opts, **changes})

    def check(self, report):
        result = inventory.inspect_model(self.target)
        self.assertEqual(report["output"], result.model_id)
        self.assertEqual(report["projections"], 7)
        self.assertEqual(report["projection_dtype"], "float32")
        self.assertIsNone(result.quantization)
        self.assertNotEqual(result.model_id, self.inv.model_id)
        self.assertEqual(self.inv.config, result.config)
        self.assertEqual(self.target.stat().st_mode & 0o777, 0o700)
        self.assertTrue(all(result.path(a.name).stat().st_mode & 0o777 == 0o600 for a in result.files))
        actual = weights.load_state(result, "llm")
        self.assertIs(actual[weights.HEAD], actual[weights.EMBED])
        self.assertEqual(actual.keys(), self.want.keys())
        for key, t in actual.items():
            self.assertEqual(t.dtype, self.want[key].dtype)
            self.assertTrue(torch.equal(t, self.want[key]), key)
        self.inv.verify()
        result.verify()

    def test_double_quantization_in_native_shards(self):
        self.create("bnb-nf4", shards=True)
        self.check(self.run_import())

    def test_bnb_int8_shards(self):
        self.create("bnb-int8", shards=True)
        self.check(self.run_import())

    def test_fp4_merged_export(self):
        self.create("bnb-fp4", layout="grpo")
        self.check(self.run_import())

    def test_native_awq_and_identity(self):
        self.create("awq-gemm")
        report = self.run_import()
        self.check(report)
        self.assertRaises(ValueError, self.run_import)
        repeated = self.run_import(input_id=report["input_id"], output=self.root / "repeat")
        self.assertEqual(repeated, report)

    def test_native_sharded_gptq(self):
        self.create("gptq", shards=True)
        report = self.run_import()
        self.assertEqual(report["replacements"]["llm"]["shards"], 2)
        self.check(report)

    def test_legacy_gptq_with_verified_sidecar(self):
        data = self.create("gptq")
        q = self.export["quantization_config"]
        del q["checkpoint_format"]
        q.update(is_marlin_format=False, damp_percent=.01, true_sequential=True, static_groups=False)
        dump(self.cfg_file, self.export)
        sidecar = self.src / "quantize_config.json"
        for change in (dict(desc_act=1), dict(group_size=64), dict(checkpoint_format="gptq_v2")):
            dump(sidecar, {**q, **change})
            self.assertRaisesRegex(ValueError, "conflicting", self.run_import)
        dump(sidecar, q)
        self.assertRaisesRegex(ValueError, "AutoGPTQ", self.run_import)
        meta = dict(format="pt", auto_gptq_version="0.7.1", gptq_bits="4", gptq_is_marlin_format="False",
                    gptq_group_size="32", gptq_desc_act="True", gptq_damp_percent="0.01")
        save_file(data, self.path, metadata=meta)
        self.check(self.run_import())

    def test_tied_head_only_and_nonfinite_native_bias(self):
        data = self.create("awq-gemm")
        data[weights.HEAD] = data.pop(weights.EMBED)
        bias = data["llm_decoder.bias"]
        save_file({**data, "llm_decoder.bias": torch.full_like(bias, math.nan)}, self.path)
        self.assertRaisesRegex(ValueError, "non-finite", self.run_import)
        self.assertFalse(self.target.exists())
        save_file(data, self.path)
        self.check(self.run_import())

    def test_grpo_gptq_v2_and_bad_tokens(self):
        self.create("gptq_v2", layout="grpo", shards=True)
        tok = self.src / "tokenizer_config.json"
        cfg = json.loads(tok.read_bytes())
        bad = json.loads(tok.read_bytes())
        bad["added_tokens_decoder"]["23"]["content"] = "wrong"
        dump(tok, bad)
        self.assertRaisesRegex(ValueError, "misaligned", self.run_import)
        dump(tok, cfg)
        report = self.run_import()
        self.assertEqual(report["replacements"]["llm"]["bias"], "speech")
        self.check(report)

    def test_incomplete_and_mixed_layouts(self):
        data = self.create("gptq")
        key = weights.PROJECTIONS[0].removesuffix("weight")
        for k in ("speech_embedding.weight", "llm_decoder.weight", key + "g_idx", key + "scales",
                  key + "qweight", key + "qzeros", key + "bias"):
            save_file({n: v for n, v in data.items() if n != k}, self.path)
            self.assertRaisesRegex(ValueError, "missing", self.run_import)
        for bad in ({weights.PROJECTIONS[0]: torch.ones(64, 64)}, {key+"g_idx": torch.ones(64)},
                    {key+"scales": torch.ones(64, 2)}, {key+"qweight": torch.ones(64, 8, dtype=torch.int32)},
                    {"unknown": torch.zeros(1)}, {weights.HEAD: torch.zeros(25, 64)}):
            save_file({**data, **bad}, self.path)
            self.assertRaises(ValueError, self.run_import)
        self.assertFalse(self.target.exists())
        self.assertFalse(list(self.root.glob(".cv2-*")))

    def test_conflicting_metadata_shards_and_untrusted_files(self):
        self.create("gptq_v2", shards=True)
        for option in (dict(base_id="bad"), dict(input_id="bad"), dict(layout="grpo"),
                       dict(format="gptq"), dict(include_speakers=1), dict(output=self.src / "sub")):
            self.assertRaises(ValueError, self.run_import, **option)
        for change in (dict(auto_map={"X": "y"}), dict(rope_scaling={"factor": 2}), dict(ascendvox_base_id="bad"),
                       dict(dtype="float32", torch_dtype="bfloat16"), dict(head_dim=64.0),
                       dict(num_hidden_layers=2), dict(intermediate_size=128), dict(quantization_config=None)):
            dump(self.cfg_file, {**self.export, **change})
            self.assertRaises(ValueError, self.run_import)
        dump(self.cfg_file, self.export)
        for item in ("model.safetensors", "unused.safetensors", "pytorch_model.bin", "quant_config.json",
                     "loader.py"):
            bad = self.src / item
            bad.write_text("must not be executed")
            self.assertRaises(ValueError, self.run_import)
            bad.unlink()
        dump(self.index, {**self.shards, "metadata": dict(total_size=1)})
        self.assertRaisesRegex(ValueError, "byte count", self.run_import)
        swapped = {k: ("part1.safetensors" if v == "part2.safetensors" else "part2.safetensors")
                   for k, v in self.shards["weight_map"].items()}
        dump(self.index, dict(weight_map=swapped))
        self.assertRaisesRegex(ValueError, "index", self.run_import)
        dump(self.index, self.shards)
        part = self.src / "part2.safetensors"
        part.unlink()
        part.symlink_to(self.src / "part1.safetensors")
        self.assertRaises(ValueError, self.run_import)
        self.assertFalse(self.target.exists())

    def test_input_change_aborts_publication(self):
        self.create("awq-gemm")
        write = convert._write
        def change(*args):
            asset = write(*args)
            self.cfg_file.write_text("{}")
            return asset

        with patch.object(convert, "_write", side_effect=change), self.assertRaisesRegex(ValueError, "changed"):
            self.run_import()
        self.assertFalse(self.target.exists())
        self.assertFalse(list(self.root.glob(".cv2-*")))

    def test_output_creation_race(self):
        self.create("gptq")
        install = w4._install
        def race(*args):
            self.target.mkdir()
            (self.target / "other").write_text("untouched")
            return install(*args)

        with patch.object(w4, "_install", side_effect=race), self.assertRaisesRegex(ValueError, "publish"):
            self.run_import()
        self.assertEqual((self.target / "other").read_text(), "untouched")
        self.assertFalse(list(self.root.glob(".cv2-*")))


if __name__ == "__main__":
    unittest.main()
