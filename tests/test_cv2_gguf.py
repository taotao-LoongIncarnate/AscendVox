"""CPU fixtures and an optional read-only whole-model test of reviewed GGUF exports."""
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import io
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch


def option(name):
    if name in sys.argv:
        i = sys.argv.index(name)
        result = Path(sys.argv[i + 1])
        del sys.argv[i:i + 2]
        return result


STAGE = option("--stage")
ROOT = STAGE.resolve(strict=True) / "app" if STAGE else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODEL, SOURCE = option("--model-dir"), option("--source")
if (MODEL is None) != (SOURCE is None):
    raise SystemExit("supply both --model-dir and --source for the optional official audit")

from core.graph import fingerprint
from models.cosyvoice2 import inventory, weights
from tools import cv2_dequant as w4
from tools import cv2_gguf as gg
from tools import cv2_import as convert

try:
    import numpy as np
    import torch
    from safetensors.torch import save_file
    torch.set_num_threads(1)
except ImportError:
    torch = None
    if MODEL:
        raise


def fixture(entries):
    """Small independent GGUF writer. Tensor dimensions in the header run fastest first."""
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(entries), 0))
    body, offsets = bytearray(), {}
    for label, shape, kind, payload in entries:
        name = label.encode("ascii")
        offsets[label] = len(body)
        header.extend(struct.pack("<Q", len(name)) + name + struct.pack("<I", len(shape)))
        for n in reversed(shape):
            header.extend(struct.pack("<Q", n))
        header.extend(struct.pack("<IQ", kind, len(body)))
        body.extend(payload)
    header.extend(bytes(-len(header) % 32))
    return bytes(header + body), {key: len(header) + pos for key, pos in offsets.items()}


def metadata(data):
    return patch.multiple(gg, _PREFIX_SIZE=24, _PREFIX_HASH=hashlib.sha256(data[:24]).hexdigest(), _KV=0)


class Format(unittest.TestCase):
    def test_full_geometry(self):
        table, shapes = gg._layout()
        self.assertEqual(len(table), 292)
        self.assertEqual(len(shapes), 294)
        self.assertEqual(sum(item.kind == 8 for item in table.values()), 170)
        self.assertEqual(sum(map(math.prod, shapes.values())), 505803812)
        self.assertEqual(table["token_embd.weight"].sections, (
            (weights.EMBED, 151936, None), ("llm_embedding.weight", 2, None),
            ("speech_embedding.weight", 6564, None), (None, 26, 0.)))
        self.assertEqual(table["output.bias"].sections, (
            (None, 151938, -99840.), ("llm_decoder.bias", 6564, None), (None, 26, 0.)))
        self.assertEqual(table["blk.23.attn_k.weight"].shape, (128, 896))
        self.assertEqual(table["blk.3.ffn_down.weight"].shape, (896, 4864))
        self.assertEqual(gg.SIZE - sum(item.shape[0] * item.stride for item in table.values()), 5712128)
        self.assertEqual(fingerprint({**shapes, weights.HEAD: shapes[weights.EMBED]}), weights._SCHEMA["llm"])
        for release, start in ((gg.TINY_F16, 5712128), (gg.VOKRA, 26048)):
            table, restored = gg._layout(release.matrix)
            self.assertEqual(restored, shapes)
            size = sum((item.stride * item.shape[0] + 31) // 32 * 32 for item in table.values())
            self.assertEqual(size + start, release.size)
            self.assertEqual(len(table), 295 if release == gg.VOKRA else 292)

    def test_header_limits_names_shapes_offsets_and_padding(self):
        data, _ = fixture([("ab", (16, 64), 8, bytes(1088)), ("cd", (8,), 0, bytes(32))])
        table = {"ab": gg.Entry((16, 64), 8, ()), "cd": gg.Entry((8,), 0, ())}

        def parse(raw):
            return gg._header(io.BytesIO(raw).read, len(raw), table)

        with metadata(data):
            self.assertEqual(parse(data), list(table.values()))
            # Two records at offsets 24 and 66. Header ends at byte 100 before padding.
            for at, replacement in ((0, b"GGUx"), (4, b"\2"), (8, b"\x04"), (16, b"\x01"),
                                    (24, b"\xff"*8), (24, bytes(8)), (32, b"xx"), (32, b"\xff"),
                                    (34, b"\x00"), (34, b"\xff"), (38, b"\x10"), (46, b"\x40"),
                                    (54, b"\x02"), (58, b"\x20"), (74, b"ab"), (92, bytes(8)),
                                    (92, b"\x41"), (92, b"\x60"), (100, b"\x01")):
                with self.subTest(at=at, replacement=replacement):
                    self.assertRaises(ValueError, parse, data[:at] + replacement + data[at + len(replacement):])
            self.assertRaises(ValueError, parse, data[:-1])
            self.assertRaises(ValueError, parse, data + b"\x00")
        self.assertRaises(ValueError, parse, data)

    def test_source_path_and_pin(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "untrusted.gguf"
            path.write_bytes(b"wrong")
            link = root / "link.gguf"
            link.symlink_to(path)
            self.assertRaisesRegex(ValueError, "symlinks", gg.GGUFSource, link)
            self.assertRaisesRegex(ValueError, "SHA-256", gg.GGUFSource, path)
            self.assertRaisesRegex(ValueError, r"\.gguf", gg.GGUFSource, root / "model.pt")
            partial = replace(gg._PARTIAL[0], size=5, sha256=hashlib.sha256(b"wrong").hexdigest())
            with patch.object(gg, "_PARTIAL", (partial,)):
                self.assertRaisesRegex(ValueError, "without output.bias", gg.GGUFSource, path)


@unittest.skipUnless(torch, "PyTorch, NumPy and safetensors required")
class Numeric(unittest.TestCase):
    def test_ggml_mixed_blocks(self):
        # Reference digests from gguf 0.19.0 dequantize, including signed scales.
        for kind, width, length, expected in (
                (6, 32, 22, "0d8316337c4a9dff4935830b85cf628c04b6f391c2d7951fde6e408f69c4e5a1"),
                (12, 256, 144, "add23b716a24408587df6d11bbeb0a37c359191961e5c715c91f6af48e10d30e"),
                (14, 256, 210, "128cc52e4c53f8582f65accd225771a6ff1414159ba752a6148461ab64e05463")):
            raw = bytearray((37*i + 11) % 256 for i in range(3*length))
            for i in range(3):
                struct.pack_into("<e", raw, i*length + (208 if kind == 14 else 0), (-1)**i * .03125)
                if kind == 12:
                    struct.pack_into("<e", raw, i*length + 2, .125)
            x = gg._decode(raw, gg.Entry((3, width), kind, ()), 3)
            self.assertEqual(hashlib.sha256(x.astype("<f4").tobytes()).hexdigest(), expected)

    def test_signed_blocks_and_reference_rounding(self):
        info = gg.Entry((1, 64), 8, ())
        codes = [-127, 127, -2, 2, -1, 1, 0, -90] + [0]*24
        raw = struct.pack("<e32b", 0.25, *codes) + bytes(34)
        actual = gg._decode(raw, info, 1)
        np.testing.assert_array_equal(actual, [np.array(codes + [0]*32) / 4])
        ref = torch.tensor(actual)
        ref[0, 2:6] = torch.tensor([-.375, .375, -.125, .125])
        gg._check_reference(ref, raw, actual)
        self.assertRaises(ValueError, gg._check_reference, ref, raw[:3] + b"\x00" + raw[4:], actual)
        self.assertRaises(ValueError, gg._check_reference, ref, raw, -actual)
        self.assertRaises(ValueError, gg._check_reference, torch.ones(8), b"", np.zeros(8))

    def test_invalid_storage(self):
        info = gg.Entry((1, 32), 8, ())
        vector = gg.Entry((1,), 0, ())
        for scale, code in ((0., 1), (-1., 42), (1., -128), (math.nan, 1), (math.inf, 0)):
            raw = struct.pack("<eb", scale, code) + bytes(31)
            self.assertRaises(ValueError, gg._decode, raw, info, 1)
        for value in (math.nan, -math.inf, math.inf):
            self.assertRaises(ValueError, gg._decode, struct.pack("<f", value), vector, 1)
        self.assertRaises(ValueError, gg._decode, bytes(33), info, 1)
        self.assertRaises(ValueError, gg._decode, bytes(35), info, 1)



def tiny_model():
    """Build synthetic one-layer GGUF rows directly in published order, independent of the importer."""
    entries, state = [], {}

    def matrix(name, n, width, active=slice(None)):
        # Powers of two and one +/-127 code per block make BF16 rounding and Q8 re-encoding exact.
        scale = np.zeros((n, width // 32), dtype=np.float32)
        q = np.zeros((*scale.shape, 32), dtype=np.int8)
        seed = len(entries) + 1
        scale[active] = np.exp2(-(np.arange(scale[active].size).reshape(scale[active].shape) % 6 + 5))
        v = np.arange(q[active].size).reshape(q[active].shape)
        q[active] = (v * 3 + 27 * seed) % 231 - 115
        q[active, :, 0] = (-1)**seed * 127
        raw = b"".join(struct.pack("<e32b", d, *x) for d, x in
                       zip(scale.flat, q.reshape(-1, 32), strict=True))
        entries.append((name, (n, width), 8, raw))
        return torch.from_numpy((scale[:, :, None] * q).reshape(n, width))

    def vector(name, n):
        values = (torch.arange(n, dtype=torch.float32) + len(entries)) / 32
        if name == "output.bias":
            values[:34], values[42:] = -99840., 0.
        entries.append((name, (n,), 0, struct.pack("<" + "f"*n, *values)))
        return values

    emb = matrix("token_embd.weight", 64, 64, slice(42))
    state[weights.EMBED] = emb[:32]
    state["llm_embedding.weight"] = emb[32:34]
    state["speech_embedding.weight"] = emb[34:42]
    state["llm_decoder.weight"] = matrix("output.weight", 64, 64, slice(34, 42))[34:42]
    state["llm_decoder.bias"] = vector("output.bias", 64)[34:42]
    state["llm.model.model.norm.weight"] = vector("output_norm.weight", 64)
    prefix = "llm.model.model.layers.0."
    state[prefix + "input_layernorm.weight"] = vector("blk.0.attn_norm.weight", 64)
    state[prefix + "post_attention_layernorm.weight"] = vector("blk.0.ffn_norm.weight", 64)
    layers = [("attn_q", 64, 64), ("attn_k", 32, 64), ("attn_v", 32, 64), ("attn_output", 64, 64),
              ("ffn_gate", 96, 64), ("ffn_up", 96, 64), ("ffn_down", 64, 96)]
    for key, (op, n, width) in zip(weights.PROJECTIONS, layers, strict=True):
        state[key] = matrix(f"blk.0.{op}.weight", n, width)
        if op in {"attn_q", "attn_k", "attn_v"}:
            state[key.removesuffix("weight") + "bias"] = vector(f"blk.0.{op}.bias", n)
    return state, *fixture(entries[::-1])


@unittest.skipUnless(torch, "PyTorch, NumPy and safetensors required")
class RoundTrip(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.base, self.out = self.root / "base", self.root / "out"
        self.path = self.root / "tiny" / "model.gguf"
        self.path.parent.mkdir()
        (self.base / inventory.BLANK).mkdir(parents=True)
        for name in inventory._REQUIRED + inventory._FRONTEND:
            (self.base / name).write_bytes(b"fixture")
        pins = {k: hashlib.sha256(b"fixture").hexdigest() for k in inventory._FRONTEND}
        stack.enter_context(patch.object(inventory, "_ONNX", pins))
        stack.enter_context(patch.object(inventory, "_metadata", return_value=25))
        stack.enter_context(patch.object(w4, "_ARCH", (1, 64, 32, 96)))
        stack.enter_context(patch.object(weights, "PROJECTIONS", weights.PROJECTIONS[:7]))
        stack.enter_context(patch.multiple(convert, _PADDED_TEXT=32, _SPEECH=8))
        self.state, self.data, self.offsets = tiny_model()
        self.path.write_bytes(self.data)
        other = {"x": torch.ones(8)}
        schemas = {}
        for part, state in (("llm", self.state), ("flow", other), ("hift", other)):
            shapes = {k: tuple(v.shape) for k, v in state.items()}
            if part == "llm":
                shapes[weights.HEAD] = shapes[weights.EMBED]
            schemas[part] = fingerprint(shapes)
            save_file({k: v.clone() for k, v in state.items()}, self.base / f"{part}.safetensors")
        stack.enter_context(patch.dict(weights._SCHEMA, schemas))
        self.inv = inventory.inspect_model(self.base)
        stack.enter_context(metadata(self.data))
        stack.enter_context(patch.multiple(gg, SIZE=len(self.data), SHA256=hashlib.sha256(self.data).hexdigest(),
                                           MODEL_ID=self.inv.model_id, _VOCAB=64))
        self.args = dict(model_dir=self.base, source=self.path, base_id=self.inv.model_id)

    def test_audit_and_atomic_readback(self):
        result = gg.import_gguf(**self.args, check_only=True)
        self.assertEqual((result["relative_l2"], result["max_absolute"]), (0., 0.))
        self.assertFalse(self.out.exists())
        result = gg.import_gguf(**self.args, output=self.out)
        inv = inventory.inspect_model(self.out)
        self.assertEqual(result["output"], inv.model_id)
        actual = weights.load_state(inv, "llm")
        self.assertIs(actual.pop(weights.HEAD), actual[weights.EMBED])
        self.assertEqual(set(self.state), set(actual))
        for key, value in self.state.items():
            self.assertEqual(actual[key].dtype, torch.float32)
            self.assertTrue(torch.equal(value, actual[key]), key)
        for part in ("flow", "hift"):
            self.assertEqual(inv.path(inv.component(part)).read_bytes(),
                             self.inv.path(self.inv.component(part)).read_bytes())
        self.assertEqual(self.out.stat().st_mode & 0o777, 0o700)
        self.assertEqual(inv.path("llm.safetensors").stat().st_mode & 0o777, 0o600)
        self.assertRaises(ValueError, gg.import_gguf, **self.args, output=self.out)
        inv.verify()

    def test_wrong_mask_bias_padding_or_active_projection(self):
        for name, delta, replacement in (("output.bias", 0, struct.pack("<f", -99999.)),
                                         ("output.bias", 42*4, struct.pack("<f", 1.)),
                                         ("output.weight", 0, struct.pack("<eb", 0.5, 42)),
                                         ("token_embd.weight", 42*68, struct.pack("<eb", 0.5, 42)),
                                         ("output.bias", 34*4, struct.pack("<f", math.nan))):
            with self.subTest(name=name, delta=delta):
                start = self.offsets[name] + delta
                changed = self.data[:start] + replacement + self.data[start + len(replacement):]
                self.path.write_bytes(changed)
                with patch.object(gg, "SHA256", hashlib.sha256(changed).hexdigest()):
                    self.assertRaises(ValueError, gg.import_gguf, **self.args, output=self.out)
                self.assertFalse(self.out.exists())
                self.assertFalse(list(self.root.glob(".cv2-*")))
        pos = self.offsets["blk.0.attn_v.weight"] + 2
        changed = self.data[:pos] + b"\x01" + self.data[pos + 1:]
        self.path.write_bytes(changed)
        self.assertRaisesRegex(ValueError, "SHA-256", gg.import_gguf, **self.args, output=self.out)
        with patch.object(gg, "SHA256", hashlib.sha256(changed).hexdigest()):
            self.assertRaisesRegex(ValueError, "reference", gg.import_gguf, **self.args, check_only=True)

    def test_changed_input_and_wrong_base(self):
        src = gg.GGUFSource(self.path)
        self.path.write_bytes(self.data[:-1])
        self.assertRaisesRegex(ValueError, "changed", src.read)
        truncated = self.data[:-1]
        with patch.multiple(gg, SIZE=len(truncated), SHA256=hashlib.sha256(truncated).hexdigest()):
            self.assertRaisesRegex(ValueError, "length", gg.GGUFSource(self.path).read)
        self.path.write_bytes(self.data)
        src = gg.GGUFSource(self.path)
        with patch.object(src, "release", replace(src.release, sha256="0"*64)):
            self.assertRaisesRegex(ValueError, "during decoding", src.read)
        for change in (dict(base_id="wrong", check_only=True), dict(), dict(check_only=1),
                       dict(output=self.out, check_only=True), dict(output=self.path.parent / "out"),
                       dict(output=self.base / "out")):
            self.assertRaises(ValueError, gg.import_gguf, **{**self.args, **change})
        (self.base / "cosyvoice2.yaml").write_bytes(b"different")
        self.assertRaisesRegex(ValueError, "wrong or quantized base", gg.import_gguf, **self.args, check_only=True)

    def test_floating_point_layouts(self):
        # Vokra preserves native shapes in the header, including a second
        # physical copy of the tied Qwen head. Tinysoft concatenates tables.
        from tools import cv2_prepare
        state = dict(self.state, **{weights.HEAD: self.state[weights.EMBED]})
        for field in ("TINY_F16", "VOKRA"):
            release = getattr(gg, field)
            native = field == "VOKRA"
            entries = []
            for key, item in gg._layout(release.matrix)[0].items():
                parts = []
                for name, rows, fill in item.sections:
                    if name is None:
                        tensor = torch.full((rows, *item.shape[1:]), fill)
                    else:
                        tensor = state[name] if native else state[name].bfloat16().float()
                    parts.append(tensor)
                dtype = "<f2" if item.kind == 1 else "<f4"
                payload = torch.cat(parts).numpy().astype(dtype).tobytes()
                entries.append((key, item.shape[::-1] if native else item.shape, item.kind, payload))
            raw, offsets = fixture(entries)
            self.path.write_bytes(raw)
            profile = replace(release, metadata=0, prefix_size=24, prefix_hash=hashlib.sha256(raw[:24]).hexdigest(),
                              size=len(raw), sha256=hashlib.sha256(raw).hexdigest())
            with self.subTest(kind=field), patch.object(gg, field, profile):
                report = cv2_prepare.prepare(self.path)
                self.assertEqual(report["input_id"], profile.sha256)
                self.assertEqual(report["matrix_dtype"], "fp32" if native else "fp16")
                self.assertNotIn("source_quantization", report)
                result = gg.import_gguf(**self.args, check_only=True)
                self.assertEqual((result["matched_codes"], result["matched_scales"]), (0, 0))
                self.assertEqual(result["source_format"], release.role)
                if native:
                    self.assertEqual(result["relative_l2"], 0.)
                self.assertRaisesRegex(ValueError, "identity changed", gg.import_gguf, **self.args,
                                       check_only=True, input_id="0"*64)
                dest = self.root / field
                gg.import_gguf(**self.args, output=dest, input_id=profile.sha256)
                restored = weights.load_state(inventory.inspect_model(dest), "llm")
                for k, x in state.items():
                    expected = x if native else x.bfloat16().float()
                    if not native and expected.ndim == 2:
                        expected = expected.half().float()
                    self.assertTrue(torch.equal(restored[k], expected), k)
                if native:
                    pos = offsets[weights.HEAD]
                    damaged = raw[:pos] + bytes([raw[pos] ^ 1]) + raw[pos+1:]
                    self.path.write_bytes(damaged)
                    with patch.object(gg, field, replace(profile, sha256=hashlib.sha256(damaged).hexdigest())):
                        self.assertRaisesRegex(ValueError, "tied embeddings", gg.GGUFSource(self.path).read)

    def test_explicit_speech_bias_merge(self):
        from tools import cv2_prepare
        release = gg._PARTIAL[0]
        entries = []
        for key, item in gg._storage(release)[0].items():
            parts = [self.state[name].bfloat16().float() if name else torch.full((n, *item.shape[1:]), fill)
                     for name, n, fill in item.sections]
            raw = torch.cat(parts).numpy().astype("<f2" if item.kind == 1 else "<f4").tobytes()
            entries.append((key, item.shape, item.kind, raw))
        data, _ = fixture(entries)
        self.assertRaisesRegex(ValueError, "already has", gg.GGUFSource, self.path, gguf_base_bias=True)
        self.path.write_bytes(data)
        profile = replace(release, metadata=0, prefix_size=24, prefix_hash=hashlib.sha256(data[:24]).hexdigest(),
                          size=len(data), sha256=hashlib.sha256(data).hexdigest())
        with patch.object(gg, "_PARTIAL", (profile,)), patch.object(cv2_prepare, "MODEL_ID", self.inv.model_id):
            self.assertRaisesRegex(ValueError, "without output.bias", gg.import_gguf, **self.args, output=self.out)
            self.assertFalse(self.out.exists())
            report = cv2_prepare.prepare(**self.args, gguf_base_bias=True, input_id=profile.sha256, output=self.out)
            self.assertEqual(report["inherited_llm_parameters"], ["llm_decoder.bias"])
            self.assertEqual(report["bias_source"], self.inv.model_id)
            state = weights.load_state(inventory.inspect_model(self.out), "llm")
            self.assertTrue(torch.equal(state["llm_decoder.bias"], self.state["llm_decoder.bias"].bfloat16().float()))

    def test_competing_output_survives(self):
        install = gg._install

        def race(*args):
            self.out.mkdir()
            return install(*args)

        with patch.object(gg, "_install", race):
            self.assertRaisesRegex(ValueError, "publish", gg.import_gguf, **self.args, output=self.out)
        self.assertEqual(list(self.out.iterdir()), [])
        self.assertFalse(list(self.root.glob(".cv2-*")))


@unittest.skipUnless(MODEL, "optional pinned official model and GGUF not requested")
class Official(unittest.TestCase):
    def test_whole_reference(self):
        result = gg.import_gguf(MODEL, SOURCE, base_id=gg.MODEL_ID, check_only=True)
        self.assertEqual(result["matched_matrix_elements"], 505725696)
        self.assertEqual(result["matched_vector_elements"], 78116)
        if result["source_sha256"] == gg.SHA256:
            self.assertEqual(result["matched_codes"], 505725696)
            self.assertEqual(result["matched_scales"], 15803928)
            self.assertAlmostEqual(result["relative_l2"], 0.00552772645254, places=12)
            self.assertAlmostEqual(result["max_absolute"], 0.18349456787109375, places=12)
        elif result["source_sha256"] == gg.VOKRA.sha256:
            self.assertEqual(result["relative_l2"], 0.)
        else:
            self.assertEqual(result["source_sha256"], gg.TINY_F16.sha256)
            self.assertLess(result["relative_l2"], 0.01)


if __name__ == "__main__":
    unittest.main()
