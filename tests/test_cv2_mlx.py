"""MLX W4 CPU checks. The optional real-model comparison is strictly read-only."""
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


def path_arg(name):
    if name in sys.argv:
        i = sys.argv.index(name)
        p = Path(sys.argv[i + 1]).resolve(strict=True)
        del sys.argv[i:i + 2]
        return p


ROOT = path_arg("--stage") or Path(__file__).resolve().parents[1]
if (ROOT / "app/core").is_dir():
    ROOT = ROOT / "app"
sys.path.insert(0, str(ROOT))
MODEL, SOURCE = path_arg("--model-dir"), path_arg("--source")
if (MODEL is None) != (SOURCE is None):
    raise SystemExit("pass both --model-dir and --source")

from core.graph import fingerprint
from models.cosyvoice2 import inventory, weights
from tools import cv2_dequant as w4, cv2_import as convert, cv2_mlx as mlx

try:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    torch.set_num_threads(1)
except ImportError:
    if MODEL:
        raise
    torch = None


def archive_bytes(header, payload):
    data = json.dumps(header, separators=(",", ":")).encode() if isinstance(header, dict) else header
    raw = data.ljust((len(data) + 7) // 8 * 8, b" ")
    return struct.pack("<Q", len(raw)) + raw + payload


def tensor_bytes(t):
    return t.contiguous().view(torch.uint8).numpy().tobytes()


def serialize(tensors):
    # Use the binary format directly. Some supported safetensors versions
    # read U32 but lack a torch.uint32 writer.
    parts, table, offset = [], {}, 0
    for k, t in tensors.items():
        raw = tensor_bytes(t)
        kind = {torch.uint32: "U32", torch.float16: "F16"}[t.dtype]
        table[k] = dict(dtype=kind, shape=list(t.shape), data_offsets=[offset, offset + len(raw)])
        offset += len(raw)
        parts.append(raw)
    return archive_bytes(table, b"".join(parts))


class Contracts(unittest.TestCase):
    def test_reviewed_llm_schema(self):
        dense, packed, table = mlx._geometry()
        self.assertEqual((len(dense), len(packed), len(table)), (126, 168, 630))
        self.assertEqual(fingerprint(table), "b7ff4cc9d592c7a8108905230fa3cdcb3549bc5e6adbd88f47b7f179c257e7a3")
        self.assertEqual(table["qwen2.model.layers.0.self_attn.k_proj.bias"], ((128,), "F16"))
        self.assertEqual(table["qwen2.model.layers.0.self_attn.k_proj.biases"], ((128, 14), "F16"))
        self.assertEqual(table["qwen2.model.layers.23.mlp.down_proj.weight"], ((896, 608), "U32"))
        self.assertNotIn(weights.HEAD, dense)
        self.assertRaises(ValueError, mlx._shapes, (8, 96))

    def test_malformed_header_and_ranges(self):
        good = dict(shape=[1], dtype="U32", data_offsets=[0, 4])
        bad = [archive_bytes({"x": good}, b"aaa"), archive_bytes({"x": good}, b"aaabb"),
               archive_bytes({"x": good, "y": good}, b"abcdabcd"),
               archive_bytes({"x": good, "__metadata__": {"format": "pt"}}, b"abcd"),
               archive_bytes(b'{"x":{},"x":{}}', b"abcd"), b"\xff" * 8]
        for patch_value in (dict(dtype="I32"), dict(shape=[True]), dict(shape=[0]),
                            dict(shape=[2]), dict(data_offsets=[1, 5]), dict(extra=True)):
            bad.append(archive_bytes({"x": {**good, **patch_value}}, b"abcd"))
        with tempfile.TemporaryDirectory() as work, patch.object(mlx, "_PRESERVED", {}):
            path = Path(work, "model.safetensors")
            expected = {"x": ((1,), "U32")}
            path.write_bytes(archive_bytes({"x": good}, b"abcd"))
            mlx._header(path, path.stat().st_size, expected)
            for data in bad:
                path.write_bytes(data)
                with self.assertRaises(ValueError):
                    mlx._header(path, len(data), expected)


@unittest.skipUnless(torch, "PyTorch and safetensors required")
class Numeric(unittest.TestCase):
    def test_unsigned_order_group_axis_and_signed_scales(self):
        fields = dict(weight=torch.tensor([[0x76543210, 0xfedcba98] * 8,
                                           [0x01234567, 0x89abcdef] * 8], dtype=torch.uint32),
                      scales=torch.tensor([[-.25, .125], [.5, -.0625]], dtype=torch.float16),
                      biases=torch.tensor([[1., -2.], [-4., 3.]], dtype=torch.float16))
        actual = mlx._unpack(fields, (2, 128))
        expected = []
        for row, sequence in enumerate((list(range(16)), list(range(7, -1, -1)) + list(range(15, 7, -1)))):
            expected.append([sequence[i % 16] * fields["scales"][row, i // 64].item()
                             + fields["biases"][row, i // 64].item() for i in range(128)])
        self.assertEqual(actual.dtype, torch.float32)
        self.assertTrue(actual.is_contiguous() and torch.equal(actual, torch.tensor(expected)))

    def test_numerical_and_type_guards(self):
        fields = dict(weight=torch.full((2, 16), 0xffffffff, dtype=torch.uint32),
                      scales=torch.ones(2, 2, dtype=torch.float16),
                      biases=torch.zeros(2, 2, dtype=torch.float16))
        for key, value in fields.items():
            bad = {k: v for k, v in fields.items() if k != key}
            self.assertRaises(ValueError, mlx._unpack, bad, (2, 128))
            for invalid in (value[:1], value.float(), value[:, ::2]):
                self.assertRaises(ValueError, mlx._unpack, {**fields, key: invalid}, (2, 128))
        for key, val in (("scales", 0.), ("scales", math.inf), ("biases", math.nan), ("scales", 65504.)):
            bad = {**fields, key: torch.full_like(fields[key], val)}
            self.assertRaises(ValueError, mlx._unpack, bad, (2, 128))


@unittest.skipUnless(torch, "PyTorch and safetensors required")
class Miniature(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.base, self.src, self.target = (self.root / k for k in ("base", "src", "result"))
        self.src.mkdir()
        (self.base / inventory.BLANK).mkdir(parents=True)
        for name in inventory._REQUIRED + inventory._FRONTEND:
            (self.base / name).write_bytes(b"fixture")
        digest = hashlib.sha256(b"fixture").hexdigest()
        stack.enter_context(patch.object(inventory, "_ONNX", dict.fromkeys(inventory._FRONTEND, digest)))
        stack.enter_context(patch.object(inventory, "_metadata", return_value=25))
        stack.enter_context(patch.object(w4, "_ARCH", (1, 64, 32, 128)))
        stack.enter_context(patch.object(weights, "PROJECTIONS", weights.PROJECTIONS[:7]))
        stack.enter_context(patch.multiple(convert, _PADDED_TEXT=8, _SPEECH=6))

        dimensions = {weights.EMBED: (8, 64), weights.HEAD: (8, 64), "llm.model.model.norm.weight": (64,),
                      "speech_embedding.weight": (6, 64), "llm_embedding.weight": (2, 64),
                      "llm_decoder.weight": (6, 64), "llm_decoder.bias": (6,)}
        for key in ("input_layernorm", "post_attention_layernorm"):
            dimensions["llm.model.model.layers.0." + key + ".weight"] = (64,)
        shapes = [(64, 64), (32, 64), (32, 64), (64, 64), (128, 64), (128, 64), (64, 128)]
        for key, shape in zip(weights.PROJECTIONS, shapes, strict=True):
            dimensions[key] = shape
            if key in weights.PROJECTIONS[:3]:
                dimensions[key.removesuffix("weight") + "bias"] = shape[:1]
        schemas = {"llm": fingerprint(dimensions)}
        save_file({k: torch.ones(s) for k, s in dimensions.items() if k != weights.HEAD},
                  self.base / "llm.safetensors")
        for part in ("flow", "hift"):
            save_file({"other": torch.full((3,), 1.5)}, self.base / (part + ".safetensors"))
            schemas[part] = fingerprint({"other": (3,)})
        stack.enter_context(patch.dict(weights._SCHEMA, schemas))
        self.inv = inventory.inspect_model(self.base)
        stack.enter_context(patch.object(mlx, "MODEL_ID", self.inv.model_id))

        self.data, self.expected = {}, {}
        for i, (key, dims) in enumerate(dimensions.items()):
            name = mlx._name(key)
            if key == weights.HEAD:
                continue
            if key in weights.PROJECTIONS:
                rows, cols = dims
                stem = name.removesuffix("weight")
                self.data[name] = torch.full((rows, cols // 8), 0xfedcba98, dtype=torch.uint32)
                self.data[stem + "scales"] = torch.full((rows, cols // 64), -.125, dtype=torch.float16)
                self.data[stem + "biases"] = torch.full((rows, cols // 64), float(i), dtype=torch.float16)
                self.expected[key] = i - torch.arange(8, 16).repeat(rows, cols // 8).float() * .125
            else:
                self.expected[key] = self.data[name] = torch.full(dims, i * .125, dtype=torch.float16)
        self.expected[weights.HEAD] = self.expected[weights.EMBED]
        guards = {}
        for part, shape in (("flow", (2,)), ("hift", (2, 1, 2)), ("campplus", (1, 2, 1, 1))):
            k = part + ".other"
            self.data[k] = torch.ones(shape, dtype=torch.float16)
            guards[part] = (fingerprint({k: (shape, "F16")}), hashlib.sha256(tensor_bytes(self.data[k])).hexdigest())
        stack.enter_context(patch.object(mlx, "_PRESERVED", guards))
        cfg = json.dumps(mlx._CONFIG).encode()
        (self.src / "config.json").write_bytes(cfg)
        stack.enter_context(patch.dict(mlx._METADATA, {"config.json": hashlib.sha256(cfg).hexdigest()}))
        self.digest = self.save(self.data)

    def save(self, data):
        raw = serialize(data)
        (self.src / "model.safetensors").write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    def convert(self, **changes):
        opts = dict(model_dir=self.base, source=self.src, output=self.target, base_id=self.inv.model_id,
                    weights_sha256=self.digest)
        return mlx.import_mlx(**{**opts, **changes})

    def test_audit_and_atomic_roundtrip(self):
        report = self.convert(output=None)
        self.assertIsNone(report["revision"])
        self.assertIsNone(report["output"])
        self.assertFalse(self.target.exists())
        built = self.convert(input_id=report["input_id"])
        self.assertEqual(built["input_id"], report["input_id"])
        self.assertEqual(built["projections"], 7)
        self.assertEqual(list(built["replacements"]), ["llm"])
        self.assertEqual(self.target.stat().st_mode & 0o777, 0o700)
        result = inventory.inspect_model(self.target)
        self.assertEqual(result.model_id, built["output"])
        self.assertNotEqual(result.model_id, self.inv.model_id)
        self.assertIsNone(result.quantization)
        self.assertEqual(result.config, self.inv.config)
        for item in result.files:
            self.assertEqual(result.path(item.name).stat().st_mode & 0o777, 0o600)
            if item.name != "llm.safetensors":
                self.assertEqual(result.path(item.name).read_bytes(), self.inv.path(item.name).read_bytes())
        actual = weights.load_state(result, "llm")
        self.assertIs(actual[weights.EMBED], actual[weights.HEAD])
        self.assertEqual(actual.keys(), self.expected.keys())
        for key, expected in self.expected.items():
            self.assertEqual(actual[key].dtype, expected.dtype)
            self.assertTrue(torch.equal(actual[key], expected), key)
        with self.assertRaises(ValueError):
            self.convert()
        result.verify()
        self.inv.verify()

    def test_pins_and_separate_paths(self):
        for kwargs in (dict(base_id="wrong"), dict(weights_sha256=mlx.WEIGHTS), dict(weights_sha256="0"),
                       dict(input_id="wrong"), dict(output=self.src / "nested"), dict(output=self.base / "nested")):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.convert(**kwargs)
        path = self.src / "config.json"
        path.write_text(json.dumps({**mlx._CONFIG, "sample_rate": 16000}))
        with self.assertRaisesRegex(ValueError, "unreviewed"):
            self.convert()
        with patch.dict(mlx._METADATA, {"config.json": hashlib.sha256(path.read_bytes()).hexdigest()}), \
                self.assertRaisesRegex(ValueError, "incompatible"):
            self.convert()
        self.assertFalse(self.target.exists())

    def test_trusted_digest_cannot_override_incompatible_tensors(self):
        key = "qwen2.model.layers.0.self_attn.k_proj."
        for change in ({key + "bias": None}, {"llm.speech_embedding.weight": None}, {"flow.other": None},
                       {key + "weight": self.data[key + "weight"].view(torch.float16)},
                       {key + "scales": torch.ones(3, dtype=torch.float16)},
                       {"qwen2.lm_head.weight": self.data["qwen2.model.embed_tokens.weight"]},
                       {"hift.other": self.data["hift.other"] * 2}, {"campplus.other": self.data["campplus.other"] * 0},
                       {key + "scales": self.data[key + "scales"] * 0},
                       {"llm.llm_decoder.bias": self.data["llm.llm_decoder.bias"] * math.nan}):
            candidate = {k: v for k, v in {**self.data, **change}.items() if v is not None}
            with self.subTest(keys=list(change)), self.assertRaises(ValueError):
                self.convert(weights_sha256=self.save(candidate))
            self.assertEqual({p.name for p in self.root.iterdir()}, {"src", "base"})

    def test_source_mutation_and_unexpected_files(self):
        src = mlx.MLXSource(self.src, self.digest)
        extra = self.src / "extra"
        extra.write_bytes(b"fixture")
        self.assertRaises(ValueError, src.verify)
        self.assertRaises(ValueError, self.convert)
        extra.unlink()
        (self.src / "model.safetensors").write_bytes(b"changed")
        self.assertRaises(ValueError, src.read)

    def test_publication_failure_leaves_no_directory(self):
        with patch.object(mlx, "_install", side_effect=mlx.Failure("fixture")), self.assertRaisesRegex(
                ValueError, "publish"):
            self.convert()
        self.assertEqual({p.name for p in self.root.iterdir()}, {"src", "base"})
        self.inv.verify()


@unittest.skipUnless(MODEL, "pass --model-dir and --source for a read-only full LLM comparison")
class ReviewedWeights(unittest.TestCase):
    """Remap the official archive every four layers to bound the resident set."""
    def native(self):
        state = weights._unwrap(weights._read(self.base, self.base.component("llm")), "llm")
        self.assertEqual({k: tuple(t.shape) for k, t in state.items()},
                         {**self.mlx.dense, **self.mlx.packed, weights.HEAD: self.mlx.dense[weights.EMBED]})
        return state

    def archive(self):
        return safe_open(self.mlx.inventory.path("model.safetensors"), framework="pt", device="cpu")

    def compare_dense(self):
        state = self.native()
        self.assertTrue(torch.equal(state[weights.EMBED], state[weights.HEAD]))
        count = 0
        with self.archive() as source:
            for key, shape in self.mlx.dense.items():
                value = source.get_slice(mlx._name(key))
                for i in range(0, shape[0], 1024):
                    x = value[i:i+1024]
                    self.assertTrue(weights._finite(x) and torch.equal(x, state[key][i:i+1024].half()), key)
                    count += x.numel()
        return count

    def compare_group(self, keys):
        ref = self.native()
        rows = []
        with self.archive() as source:
            for key in keys:
                name = mlx._name(key).removesuffix("weight")
                fields = {k: source.get_tensor(name + k) for k in ("weight", "scales", "biases")}
                x = mlx._unpack(fields, self.mlx.packed[key])
                # Verify both ends and a group transition with a scalar oracle.
                for row, col in ((0, 0), (0, 63), (0, 64), (-1, x.shape[1] - 1)):
                    word = fields["weight"][row, col // 8].item()
                    code = (word // (16 ** (col % 8))) % 16
                    expected = (code * fields["scales"][row, col // 64].item()
                                + fields["biases"][row, col // 64].item())
                    self.assertEqual(x[row, col].item(), torch.tensor(expected, dtype=torch.float32).item())
                y = ref[key]
                delta = x - y
                err = delta.square().sum(dtype=torch.float64).item()
                power = y.square().sum(dtype=torch.float64).item()
                xy = (x * y).sum(dtype=torch.float64).item()
                cosine = xy / math.sqrt(x.square().sum(dtype=torch.float64).item() * power)
                rows.append((err, power, cosine, delta.abs().max().item(), (fields["scales"] < 0).sum().item()))
        return rows

    def test_all_mapped_llm_tensors(self):
        self.base = inventory.inspect_model(convert._local(MODEL))
        self.assertEqual(self.base.model_id, mlx.MODEL_ID)
        self.mlx = mlx.MLXSource(convert._local(SOURCE))
        count = self.compare_dense()
        self.assertEqual(count, 147977252)
        keys = list(self.mlx.packed)
        rows = []
        for i in range(0, len(keys), 28):
            rows.extend(self.compare_group(keys[i:i+28]))
        self.assertEqual(len(rows), 168)
        err = math.sqrt(sum(r[0] for r in rows) / sum(r[1] for r in rows))
        cosine, maximum = min(r[2] for r in rows), max(r[3] for r in rows)
        negative = sum(r[4] for r in rows)
        self.assertEqual(negative, 2800995)
        self.assertAlmostEqual(err, .0927894353, places=6)
        self.assertAlmostEqual(cosine, .9945537502, places=6)
        self.assertAlmostEqual(maximum, .0981001258, places=6)
        self.mlx.verify()
        self.base.verify()
        print(json.dumps(dict(dense_elements=count, projections=len(rows), relative_l2=err,
                              minimum_cosine=cosine, maximum_abs_error=maximum, negative_scales=negative)))


if __name__ == "__main__":
    unittest.main()
