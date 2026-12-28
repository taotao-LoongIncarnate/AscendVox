"""End-to-end CPU tests for the single-source, offline CosyVoice 2 preparation command."""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1]
ROOT = SOURCE
if "--stage" in sys.argv:
    index = sys.argv.index("--stage")
    ROOT = Path(sys.argv[index + 1]).resolve(strict=True)
    if (ROOT / "app/core").is_dir():
        ROOT = (ROOT / "app").resolve(strict=True)
    del sys.argv[index:index + 2]
sys.path.insert(0, str(ROOT))

from models.cosyvoice2 import inventory, weights
from tools import cv2_convert, cv2_prepare as p

try:
    import torch
    from safetensors.torch import save_file
    torch.set_num_threads(1)
except ImportError:
    torch = None

if torch:
    # Reuse the independent importers' tiny CPU fixtures. Their imports may
    # adjust sys.path, so resolve production modules in the selected stage first.
    with patch.object(sys, "path", [str(SOURCE / "tests"), *sys.path]):
        import test_cv2_dequant as packed
        import test_cv2_gguf as gg
        import test_cv2_import as native
        import test_cv2_mlx as mlx


@contextmanager
def fixture(case):
    sample = case()
    try:
        sample.setUp()
        yield sample
    finally:
        sample.doCleanups()


def args(sample):
    return dict(model_dir=sample.base, base_id=sample.inv.model_id)


def run(*argv):
    out, err = StringIO(), StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = p.main([str(arg) for arg in argv])
    return code, out.getvalue(), err.getvalue()


class Routes(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "sensitive-export"
        self.src.mkdir()

    def test_runtime_loaded_from_requested_tree(self):
        for module in (p, p.native, p.gguf, p.mlx, p.w4, inventory, weights, cv2_convert):
            self.assertTrue(Path(module.__file__).resolve().is_relative_to(ROOT))

    def test_cli_never_echoes_paths_arguments_or_errors(self):
        path = self.src / "sensitive-input.gguf"
        path.write_bytes(b"sensitive-file-content")
        with patch.object(p.gguf, "GGUFSource", side_effect=ValueError("sensitive-diagnostic")):
            for argv in (("--source", path), ("--unknown", "sensitive-argument"),
                         ("--source", path, "--component", "sensitive-name")):
                code, out, err = run(*argv)
                self.assertEqual((code, out), (1, ""))
                self.assertNotIn("sensitive", err)
                self.assertNotIn(str(self.root), err)
                self.assertEqual(json.loads(err).keys(), {"error", "hint"})

    def test_mixed_gguf_directory_requires_explicit_selection(self):
        for name in ("one.gguf", "two.gguf"):
            (self.src / name).write_bytes(b"unknown")
        result = run("--source", self.src)
        self.assertEqual(json.loads(result[2])["error"], "gguf_selection")
        self.assertEqual(json.loads(run("--source", self.src / "one.gguf")[2])["error"], "gguf")

    def test_no_execution_or_following_symlinks(self):
        marker = self.root / "never"
        script = self.src / "loader.py"
        script.write_text(f"open({str(marker)!r}, 'wb').close()")
        self.assertRaises(p.PrepareError, p.prepare, self.src)
        self.assertRaises(p.PrepareError, p.prepare, script)
        self.assertFalse(marker.exists())
        script.unlink()
        symbolic = self.src / "config.json"
        symbolic.symlink_to(self.root / "outside")
        self.assertRaises(p.PrepareError, p.prepare, self.src)
        self.assertRaises(p.PrepareError, p.prepare, symbolic)

    def test_ambiguous_formats_never_select_an_importer(self):
        (self.src / "model.safetensors").write_bytes(b"fixture")
        path = self.src / "config.json"
        for data in (b'{"model_type":"qwen2","model_type":"cosyvoice2"}',
                     b'{"model_type":"qwen2","tie_word_embeddings":false,"vocab_size":151936}',
                     b'{"model_type":"qwen2","tie_word_embeddings":true,"trust_remote_code":true}',
                     b'{"model_type":"qwen2","tie_word_embeddings":true,"quantization_config":{"bits":8}}',
                     b'{"model_type":"cosyvoice2","quantization":{}}'):
            path.write_bytes(data)
            self.assertRaises(p.PrepareError, p.prepare, self.src)
        (self.src / "adapter_config.json").write_bytes(b"{}")
        self.assertRaises(p.PrepareError, p.prepare, self.src)

    def test_an_index_cannot_point_outside_the_input(self):
        (self.src / "model.safetensors.index.json").write_text(
            '{"weight_map":{"a":"../elsewhere.safetensors"}}')
        self.assertRaises(p.PrepareError, p.prepare, self.src)

    def test_strict_legacy_gptq_is_only_a_candidate_without_its_base(self):
        q = dict(bits=4, group_size=32, quant_method="gptq", is_marlin_format=False,
                 desc_act=False, sym=True, damp_percent=.1)
        config = dict(model_type="qwen2", tie_word_embeddings=True, quantization_config=q)
        (self.src / "model.safetensors").write_bytes(b"not a validated tensor")
        path = self.src / "config.json"
        path.write_text(json.dumps(config))
        report = p.prepare(self.src)
        self.assertEqual(report["status"], "candidate")
        self.assertEqual((report["format"], report["validation"], report["input_id"]), ("gptq", "config_only", None))
        self.assertRaises(p.PrepareError, p.prepare, self.src, input_id="forged")
        self.assertRaises(p.PrepareError, p.prepare, self.src, output=self.root / "out")
        q["format"] = "gptq_v2"
        q["checkpoint_format"] = "gptq"
        path.write_text(json.dumps(config))
        self.assertRaises(p.PrepareError, p.prepare, self.src)


@unittest.skipUnless(torch, "PyTorch, NumPy and safetensors required")
class Models(unittest.TestCase):
    def exercise(self, sample, source, fmt, *, output=None, **kwargs):
        target = output or sample.root / "published"
        inspected = p.prepare(source, **args(sample), **kwargs)
        self.assertEqual((inspected["format"], inspected["status"]), (fmt, "identified"))
        self.assertTrue(inspected["input_id"])
        self.assertFalse(target.exists())
        opts = {**args(sample), **kwargs, "output": target}
        self.assertRaises(p.PrepareError, p.prepare, source, **opts, input_id="wrong")
        self.assertFalse(target.exists())
        published = p.prepare(source, **opts, input_id=inspected["input_id"])
        actual = inventory.inspect_model(target)
        self.assertEqual((published["status"], published["model_id"]), ("published", actual.model_id))
        self.assertEqual(published["input_id"], inspected["input_id"])
        self.assertEqual(published["validation"], "components_reloaded")
        self.assertNotIn(str(sample.root), json.dumps(published))
        self.assertRaises(p.PrepareError, p.prepare, source, **opts)
        actual.verify()
        sample.inv.verify()
        return published

    def test_sdk_pt_preview_then_analyze(self):
        with fixture(native.Numeric) as m:
            (m.base / "README.md").write_text("do not echo this note")
            with patch.object(weights, "_read", side_effect=AssertionError("no tensor loading")):
                code, out, err = run("--source", m.base)
            self.assertEqual((code, err), (0, ""))
            self.assertNotIn("echo", out)
            self.assertNotIn(str(m.base), out)
            report = json.loads(out)
            self.assertEqual(report["model_id"], m.inv.model_id)
            self.assertEqual(report["readmes_skipped"], 1)
            self.assertEqual(set(report["containers"].values()), {"pt"})
            self.assertEqual(report["validation"], "inventory")
            self.assertRaises(p.PrepareError, p.prepare, m.base, output=m.output)
            self.assertRaises(p.PrepareError, p.prepare, m.base, input_id="wrong")
            manifest = m.base / "SHA256SUMS"
            asset = m.inv.files[0]
            manifest.write_text(f"{asset.sha256}  {asset.name}\n")
            verified = p.prepare(m.base, analyze=True, input_id=m.inv.model_id)
            self.assertEqual(verified["checksums_verified"], 1)
            manifest.write_text("0" * 64 + "  " + asset.name + "\n")
            with self.assertRaises(p.PrepareError) as error:
                p.prepare(m.base)
            self.assertEqual(error.exception.code, "checksums")
            manifest.unlink()
            self.assertEqual(verified["analysis"]["flow"]["dtypes"], {"torch.float32": 12})
            self.assertNotIn("file", verified["analysis"]["flow"])
            (m.base / "extra.safetensors").write_bytes(b"extra")
            self.assertRaises(p.PrepareError, p.prepare, m.base)

    def test_sdk_safe_and_row_storage(self):
        with fixture(packed.RoundTrip) as m, patch.object(cv2_convert, "PROJECTIONS", weights.PROJECTIONS):
            checked = p.prepare(m.base, analyze=True)
            self.assertEqual(set(checked["containers"].values()), {"safetensors"})
            self.assertIsNone(checked["quantization"])
            cv2_convert.convert(m.base, m.target, quantize=inventory.QUANTIZATION)
            report = p.prepare(m.target, analyze=True)
            self.assertEqual(report["quantization"], inventory.QUANTIZATION)
            self.assertIn("torch.float32", report["analysis"]["llm"]["dtypes"])
            self.assertNotEqual(report["model_id"], m.inv.model_id)

    def test_unnamed_pt_needs_a_role_and_correct_training_record(self):
        with fixture(native.Numeric) as m:
            torch.save(m.parts["flow"], m.flow)
            with patch.object(torch, "load", side_effect=AssertionError("no default loading")):
                self.assertRaises(p.PrepareError, p.prepare, m.flow)
                dry = p.prepare(m.flow, component="flow")
                self.assertEqual(dry["declared_pt_components"], 1)
            opts = dict(component="flow", output=m.output, model_dir=m.base)
            for identity in (None, "wrong"):
                self.assertRaises(p.PrepareError, p.prepare, m.flow, **opts, base_id=identity)
            result = self.exercise(m, m.flow, "native", component="flow")
            self.assertEqual(result["retained_from_base"], ["hift", "llm"])

    def test_inferred_flow_and_gan_from_headers(self):
        with fixture(native.Numeric) as m:
            save_file({"module." + k: v for k, v in m.parts["flow"].items()}, m.inputs / "trained.safetensors")
            gan = {"module.generator.wave.weight_g": torch.ones(2, 3), "module.discriminator.layer": torch.ones(1)}
            save_file(gan, m.inputs / "vocoder.safetensors")
            self.assertRaises(p.PrepareError, p.prepare, m.inputs, component="flow")
            result = self.exercise(m, m.inputs, "native")
            self.assertEqual(result["source_roles"], ["flow", "hifigan"])
            self.assertEqual(result["excluded_discriminator_tensors"], 1)
            self.assertEqual(result["components"], ["flow", "hift"])

    def test_shard_index_counted_once_and_bound(self):
        with fixture(native.Numeric) as m:
            mapping = {}
            for k, tensor in m.parts["flow"].items():
                mapping[k] = f"part-{k}.safetensors"
                save_file({k: tensor}, m.inputs / mapping[k])
            table = dict(weight_map=mapping, metadata=dict(total_size=48))
            m.idx.write_text(json.dumps(table))
            self.assertEqual(p.prepare(m.inputs)["input_id"], p.prepare(m.idx)["input_id"])
            self.assertRaises(p.PrepareError, p.prepare, m.idx, component="llm")
            self.exercise(m, m.inputs, "native")
            table["metadata"]["total_size"] -= 1
            m.idx.write_text(json.dumps(table))
            self.assertRaises(p.PrepareError, p.prepare, m.inputs)

    def test_source_change_between_inspection_and_publication(self):
        with fixture(native.Numeric) as m:
            torch.save(m.parts["flow"], m.flow)
            importer = p.native.import_checkpoints

            def changed(**kwargs):
                torch.save({k: v + 10 for k, v in m.parts["flow"].items()}, m.flow)
                return importer(**kwargs)

            with patch.object(p.native, "import_checkpoints", changed):
                self.assertRaises(p.PrepareError, p.prepare, m.flow, m.output, **args(m), component="flow")
            self.assertFalse(m.output.exists())

    def test_lora_and_extra_files(self):
        with fixture(native.Numeric) as m:
            save_file(m.adapter_weights(), m.adapter)
            self.assertEqual(p.prepare(m.inputs)["format"], "lora")
            result = self.exercise(m, m.inputs, "lora")
            self.assertEqual(result["components"], ["llm"])
            (m.inputs / "discard-me.dat").write_bytes(b"private")
            self.assertRaises(p.PrepareError, p.prepare, m.inputs)

    def test_full_grpo(self):
        with fixture(packed.RoundTrip) as m:
            data = m.create("gptq_v2", layout="grpo")
            config = json.loads(m.cfg_file.read_bytes())
            del config["quantization_config"]
            m.cfg_file.write_text(json.dumps(config))
            dense = {k: v for k, v in data.items() if not k.endswith((".qweight", ".scales", ".qzeros", ".g_idx"))}
            dense.update({k.removeprefix("llm.model."): m.want[k] for k in weights.PROJECTIONS})
            save_file(dense, m.path)
            self.assertEqual(p.prepare(m.src)["layout"], "grpo")
            self.exercise(m, m.src, "grpo")

    def test_supported_packed_layouts(self):
        for fmt in ("awq-gemm", "gptq", "gptq_v2", "bnb-nf4", "bnb-fp4", "bnb-int8"):
            for layout in ("cv2", "grpo"):
                with self.subTest(fmt=fmt, layout=layout), fixture(packed.RoundTrip) as m:
                    m.create(fmt, layout=layout, shards=fmt == "gptq")
                    first = p.prepare(m.src)
                    self.assertEqual((first["format"], first["layout"]), (fmt, layout))
                    expected = dict(method=fmt, bits=4, group_size=32)
                    if fmt == "bnb-int8":
                        expected.update(bits=8, group_size=-1)
                    elif fmt.startswith("bnb-"):
                        expected.update(group_size=64, double_quant=fmt == "bnb-nf4")
                    self.assertEqual(first["source_quantization"], expected)
                    self.assertIsNone(first["input_id"])
                    self.exercise(m, m.src, fmt)

    def test_mlx_trusted_finetune(self):
        with fixture(mlx.Miniature) as m, patch.object(p, "MODEL_ID", m.inv.model_id):
            self.assertRaises(p.PrepareError, p.prepare, m.src)
            self.assertEqual(p.prepare(m.src, weights_sha256=m.digest)["format"], "mlx")
            self.assertRaises(p.PrepareError, p.prepare, m.src, m.target, **args(m),
                              weights_sha256=m.digest, include_speakers=True)
            self.assertRaises(p.PrepareError, p.prepare, m.src, weights_sha256=m.digest,
                              trusted_frontends={"campplus.onnx": "0" * 64}, **args(m))
            result = self.exercise(m, m.src, "mlx", weights_sha256=m.digest)
            self.assertEqual(result["source_quantization"], dict(method="affine", bits=4, group_size=64))

    def test_gguf_file_or_single_export(self):
        with fixture(gg.RoundTrip) as m, patch.object(p, "MODEL_ID", m.inv.model_id):
            self.assertEqual(p.prepare(m.path.parent)["input_id"], p.prepare(m.path)["input_id"])
            self.assertRaises(p.PrepareError, p.prepare, m.path, weights_sha256="arbitrary")
            result = self.exercise(m, m.path, "gguf")
            self.assertEqual(result["source_quantization"], dict(method="Q8_0", bits=8, group_size=32))

    def test_cli_explicit_import_including_speakers_and_frontend_policy(self):
        import hashlib
        with fixture(native.Numeric) as m:
            new = b"reviewed-frontend"
            digest = hashlib.sha256(new).hexdigest()
            (m.base / "campplus.onnx").write_bytes(new)
            torch.save({"private-voice": {"embedding": torch.ones(1, 192)}}, m.base / "spk2info.pt")
            torch.save(m.parts["flow"], m.flow)
            code, _, err = run("--source", m.base)
            self.assertEqual((code, json.loads(err)["error"]), (1, "sdk"))
            frontend = ["--campplus-sha256", digest]
            base = json.loads(run("--source", m.base, *frontend)[1])
            opts = ["--source", m.flow, "--component", "flow", "--model-dir", m.base,
                    "--base-id", base["model_id"], *frontend]
            first = json.loads(run(*opts)[1])
            code, out, err = run(*opts, "--input-id", first["input_id"], "--include-speakers", "--output", m.output)
            self.assertEqual((code, err), (0, ""))
            self.assertEqual(json.loads(out)["speakers"], "included")
            self.assertEqual((m.output / "campplus.onnx").read_bytes(), new)
            self.assertNotIn("private-voice", out)
            self.assertNotIn(str(m.root), out)

    def test_no_reinterpretation_of_incompatible_w4_or_mixed_sources(self):
        with fixture(packed.RoundTrip) as m:
            m.create("awq-gemm")
            bad = json.loads(m.cfg_file.read_bytes())
            bad["quantization_config"] = packed.config("gptq")
            m.cfg_file.write_text(json.dumps(bad))
            self.assertEqual(p.prepare(m.src)["status"], "candidate")
            self.assertRaises(p.PrepareError, p.prepare, m.src, m.target, **args(m))
            self.assertFalse(m.target.exists())
            (m.src / "flow.pt").write_bytes(b"extra")
            self.assertRaises(p.PrepareError, p.prepare, m.src)


if __name__ == "__main__":
    unittest.main()
