"""Synthetic, local CosyVoice 2 import checks. Pass --model-dir to inspect real weights too."""
from importlib.util import find_spec
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.graph import fingerprint
from models.cosyvoice2 import inventory as inv, weights
from tools import cv2_convert


def checkpoint(path):
    # Deliberately not a pickle. Inspecting a model must not deserialize it.
    with zipfile.ZipFile(path, "w") as f:
        f.writestr("test/data.pkl", b"metadata-only test")
        f.writestr("test/version", b"3")


def profile(obj):
    if isinstance(obj, dict):
        body = ", ".join(k + ": " + profile(v) for k, v in obj.items() if k != "@")
        return (obj.get("@", "") + " {" + body + "}").strip()
    return json.dumps(obj)


class Local(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "source"
        (self.root / inv.BLANK).mkdir(parents=True)
        for name in inv._REQUIRED + inv._FRONTEND:
            (self.root / name).write_bytes(b"fixture")
        self.frontends = {n: sha256(b"fixture").hexdigest() for n in inv._FRONTEND}
        pins = patch.object(inv, "_ONNX", self.frontends)
        pins.start()
        self.addCleanup(pins.stop)
        for part in inv.PARTS:
            checkpoint(self.root / (part + ".pt"))

    def inspect(self, path=None):
        with patch.object(inv, "_metadata", return_value=25):
            return inv.inspect_model(path or self.root)

    def test_trial_digests_are_local_to_one_search(self):
        with patch.object(inv.hashlib, "file_digest", wraps=inv.hashlib.file_digest) as digest:
            with inv._trial_inspection():
                model = self.inspect()
                calls = digest.call_count
                self.assertEqual(calls, len(model.files))
                self.assertIs(self.inspect(), model)
                extra = self.root / "spk2info.pt"
                checkpoint(extra)
                with self.assertRaisesRegex(ValueError, "files changed during tuning"):
                    self.inspect()
                extra.unlink()
                self.assertEqual(digest.call_count, calls)
                # Even replacing an artifact with the same bytes changes the snapshot.
                new = self.base / "new"
                new.write_bytes(b"fixture")
                new.replace(self.root / "campplus.onnx")
                with self.assertRaisesRegex(ValueError, "artifact changed"):
                    self.inspect()
            self.assertEqual(self.inspect().model_id, model.model_id)
            self.assertEqual(digest.call_count, 2 * calls)

    def test_path_independence_and_identity(self):
        model = self.inspect()
        moved = self.base / "copy"
        shutil.copytree(self.root, moved)
        self.assertEqual(self.inspect(moved).model_id, model.model_id)
        self.assertNotIn(str(self.root), json.dumps(model.summary()))
        self.assertEqual(model.model_ref("cpu", "fp32", "trial").calibration, "trial")
        (moved / inv.BLANK / "merges.txt").write_bytes(b"other")
        self.assertNotEqual(self.inspect(moved).config, model.config)
        self.assertEqual(self.inspect(moved).weights, model.weights)
        for name in inv._FRONTEND:
            (self.root / name).write_bytes(b"changed")
            self.frontends[name] = sha256(b"changed").hexdigest()
            changed = self.inspect()
            self.assertNotEqual(changed.weights, model.weights)
            self.assertEqual(changed.config, model.config)
            with self.assertRaisesRegex(ValueError, "changed"):
                model.path(name)
            with patch.object(inv, "_metadata", return_value=25), self.assertRaises(ValueError):
                model.verify()
            model = changed
        checkpoint(self.root / "spk2info.pt")
        self.assertNotEqual(self.inspect().weights, model.weights)

    def test_custom_frontend_requires_explicit_trust(self):
        name = "campplus.onnx"
        path = self.root / name
        path.write_bytes(b"custom")
        with patch.object(inv, "_metadata", return_value=25):
            for trust in (None, {name: "invalid"}, {name: "0" * 64}, {"unknown": "1" * 64}):
                with self.assertRaises(ValueError):
                    inv.inspect_model(self.root, trusted_frontends=trust)
            trust = {name: sha256(b"custom").hexdigest()}
            model = inv.inspect_model(self.root, trusted_frontends=trust)
            model.verify()
            self.assertEqual(model.summary()["custom_frontends"], [name])
            self.assertEqual(model.frontend_bytes(name), b"custom")
            trust.clear()
            path.write_bytes(b"after")
            self.assertRaises(ValueError, model.frontend_bytes, name)
            self.assertRaises(ValueError, inv.frontend_bytes, path, name)
            self.assertRaises(ValueError, model.verify)

    def test_unapproved_and_ambiguous_artifacts(self):
        for filename in ("llm.safetensors", "cosyvoice3.yaml", "adapter_config.json", "model.gguf",
                         "llm.safetensors.index.json", "extra.pt", "code.py", inv.BLANK + "tokenizer.2.json"):
            with self.subTest(filename=filename):
                path = self.root / filename
                path.write_bytes(b"other")
                with self.assertRaises(ValueError):
                    self.inspect()
                path.unlink()

    def test_symlink_missing_or_empty(self):
        path = self.root / "campplus.onnx"
        path.unlink()
        with self.assertRaises(ValueError):
            self.inspect()
        path.touch()
        with self.assertRaises(ValueError):
            self.inspect()
        path.unlink()
        path.symlink_to(self.root / "llm.pt")
        with self.assertRaises(ValueError):
            self.inspect()

    def test_archive_boundaries(self):
        path = self.root / "llm.pt"
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as f:
            f.writestr("test/data.pkl", b"compressed")
            f.writestr("test/version", b"3")
        with self.assertRaisesRegex(ValueError, "compressed"):
            self.inspect()
        with zipfile.ZipFile(path, "w") as f:
            f.writestr("test/data.pkl", b"x" * ((2 << 20) + 1))
            f.writestr("test/version", b"3")
        with self.assertRaisesRegex(ValueError, "oversized tensor metadata"):
            self.inspect()
        path.write_bytes(b"legacy pickle")
        with self.assertRaisesRegex(ValueError, "torch.save"):
            self.inspect()
        checkpoint(path)
        with zipfile.ZipFile(path, "a") as archive:
            archive.writestr("test/constants.pkl", b"script")
        with self.assertRaisesRegex(ValueError, "tensor checkpoint"):
            self.inspect()
        path.unlink()
        safe = path.with_suffix(".safetensors")
        for obj in ({"a": {"dtype": "I8"}}, {"a": {"dtype": "U8"}},
                    {"__metadata__": {"ascendvox_quantization": "unknown"}, "a": {"dtype": "F16"}}):
            header = json.dumps(obj).encode().ljust(128)
            safe.write_bytes(len(header).to_bytes(8, "little") + header)
            with self.assertRaisesRegex(ValueError, "quantization"):
                self.inspect()

    def test_bad_json(self):
        for raw in (b'{"x":0,"x":1}', b'{"x":NaN}', b"[]"):
            with self.assertRaises(ValueError):
                inv._json(raw)

    @unittest.skipUnless(find_spec("yaml"), "requires PyYAML")
    def test_model_schema_no_execution(self):
        recipe = inv._architecture(19)
        recipe["flow"]["decoder"]["estimator"]["static_chunk_size"] = "<chunk_size> * <token_mel_ratio>"
        data = profile(recipe).replace('"<chunk_size> * <token_mel_ratio>"',
                                       '!ref "<chunk_size> * <token_mel_ratio>"').encode()
        self.assertEqual(inv._settings(data), 19)
        for bad in (b"x: !apply:sys.exit [1]", b"x: !!python/object/apply:sys.exit [1]",
                    b"x: &a [*a]", b"chunk_size: 1\nchunk_size: 20", data.replace(b"24000", b"22050"),
                    data.replace(b"Qwen2LM", b"TransformerLM"), data.replace(b"0.8", b"0.9"),
                    data.replace(b"num_mid_blocks: 12", b"num_mid_blocks: 10"),
                    data.replace(b"<chunk_size>", b"<chunk_size> + 1")):
            with self.assertRaises(ValueError):
                inv._settings(bad)

    @unittest.skipUnless(find_spec("yaml"), "requires PyYAML")
    def test_real_dimensions_synthetic_vocabulary(self):
        blank = self.root / inv.BLANK
        (self.root / "cosyvoice2.yaml").write_text(profile(inv._architecture(25)))
        cfg = dict(model_type="qwen2", architectures=["Qwen2ForCausalLM"], hidden_size=896,
                   intermediate_size=4864, vocab_size=151936, num_hidden_layers=24, num_attention_heads=14,
                   num_key_value_heads=2, max_position_embeddings=32768, hidden_act="silu",
                   tie_word_embeddings=True, rms_norm_eps=1e-6, rope_theta=1000000.0,
                   bos_token_id=151643, eos_token_id=151645)
        (blank / "config.json").write_text(json.dumps(cfg))
        vocab = {token: i for i, token in enumerate(sorted(inv._BYTES) + ["10", "21"])}
        vocab.update({f"unit{i}": i for i in range(len(vocab), 151643)})
        (blank / "vocab.json").write_text(json.dumps(vocab))
        (blank / "merges.txt").write_text("1 0\n2 1\n")
        tokens = ("<|endoftext|>", "<|im_start|>", "<|im_end|>")
        added = {str(i): dict(content=item, special=True) for i, item in enumerate(tokens, 151643)}
        tok = dict(tokenizer_class="Qwen2Tokenizer", added_tokens_decoder=added)
        (blank / "tokenizer_config.json").write_text(json.dumps(tok))
        self.assertEqual(inv.inspect_model(self.root).sample_rate, 24000)
        bad_tokens = {**added, "151646": {"content": "wrong", "special": True}}
        (blank / "tokenizer_config.json").write_text(json.dumps({**tok, "added_tokens_decoder": bad_tokens}))
        with self.assertRaisesRegex(ValueError, "misaligned"):
            inv.inspect_model(self.root)
        (blank / "tokenizer_config.json").write_text(json.dumps(tok))
        for key, val in (("num_hidden_layers", 16), ("quantization_config", {"bits": 4}),
                         ("auto_map", {"name": "forbidden"})):
            (blank / "config.json").write_text(json.dumps({**cfg, key: val}))
            with self.assertRaises(ValueError):
                inv.inspect_model(self.root)
        (blank / "config.json").write_text(json.dumps(cfg))
        (blank / "merges.txt").write_text("1 0\n1 0\n")
        with self.assertRaisesRegex(ValueError, "BPE"):
            inv.inspect_model(self.root)
        (blank / "merges.txt").write_text("1 0\n")
        vocab["1"] = 2
        (blank / "vocab.json").write_text(json.dumps(vocab))
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            inv.inspect_model(self.root)


@unittest.skipUnless(find_spec("torch"), "requires torch >=2.6")
class Loading(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        fixture = Local()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.root, self.base = fixture.root, fixture.base
        self.proj = weights.PROJECTIONS[0]
        self.x = torch.tensor([[1.0, -2.0, 3.0], [0.0, 0.0, 0.0]])
        self.llm = {weights.EMBED: self.x.clone(), self.proj: self.x, "speech_embedding.weight": self.x.clone()}
        wrapped = {"module." + name: t for name, t in self.llm.items()}
        torch.save({"state_dict": wrapped, "step": 10}, self.root / "llm.pt")
        torch.save({"input_embedding.weight": self.x, "epoch": 1}, self.root / "flow.pt")
        torch.save({"generator.conv_pre.weight_v": self.x}, self.root / "hift.pt")
        schema = {
            "llm": fingerprint({k: [2, 3] for k in (*self.llm, weights.HEAD)}),
            "flow": fingerprint({"input_embedding.weight": [2, 3]}),
            "hift": fingerprint({"conv_pre.parametrizations.weight.original1": [2, 3]}),
        }
        for mock in (patch.object(weights, "_SCHEMA", schema), patch.object(inv, "_metadata", return_value=25),
                     patch.object(weights, "PROJECTIONS", (self.proj,)), patch.object(cv2_convert, "PROJECTIONS", (self.proj,))):
            mock.start()
            self.addCleanup(mock.stop)
        self.model = inv.inspect_model(self.root)

    def test_normalization_and_speakers(self):
        state = weights.load_state(self.model, "llm")
        self.assertIs(state[weights.HEAD], state[weights.EMBED])
        self.assertEqual(weights.analyze_weights(self.model)["llm"]["parameters"], 18)
        self.assertEqual(weights.load_speakers(self.model), {})
        self.torch.save({"test": {"embedding": self.x}}, self.root / "spk2info.pt")
        with self.assertRaises(ValueError):
            self.model.verify()
        speakers = weights.load_speakers(inv.inspect_model(self.root))
        self.assertTrue(self.torch.equal(speakers["test"]["embedding"], self.x))

    def test_reject_unsupported_pickle(self):
        # Path is not a built-in weights-only global.
        self.torch.save({"test": Path("unsupported")}, self.root / "llm.pt")
        self.assertRaisesRegex(ValueError, "changed", weights.load_state, self.model, "llm")
        self.assertRaises(ValueError, weights.load_state, inv.inspect_model(self.root), "llm")

    def test_abi_dtype_finite_and_tie_checks(self):
        torch = self.torch
        for change in ({self.proj: torch.zeros(2, 2)}, {self.proj: self.x.to(torch.int8)},
                       {self.proj: self.x * float("nan")}, {weights.HEAD: self.x.clone() + 1},
                       {"extra": self.x}):
            torch.save({**self.llm, **change}, self.root / "llm.pt")
            with self.assertRaises(ValueError):
                weights.load_state(inv.inspect_model(self.root), "llm")

    def test_scale_boundaries(self):
        q, scale = weights.quantize_rows(self.x)
        recovered = weights._restore(q, scale)
        self.assertEqual(scale[1].item(), 1)
        self.assertTrue(((recovered - self.x).abs() <= scale[:, None] * 0.51).all())
        for invalid in (scale[:1], scale * 0, -scale, scale * float("inf"), scale * float("nan")):
            self.assertRaises(ValueError, weights._restore, q, invalid)

    @unittest.skipUnless(find_spec("safetensors"), "requires safetensors")
    def test_export_reload_and_destination_protection(self):
        self.torch.save({"test": {"embedding": self.x}}, self.root / "spk2info.pt")
        (self.root / "campplus.onnx").write_bytes(b"reviewed")
        trust = {"campplus.onnx": sha256(b"reviewed").hexdigest()}
        for quantize in (None, inv.QUANTIZATION):
            directory = self.base / ("int8" if quantize else "dense")
            result = cv2_convert.convert(self.root, directory, quantize=quantize, trusted_frontends=trust)
            self.assertRaisesRegex(ValueError, "untrusted", inv.inspect_model, directory)
            model = inv.inspect_model(directory, trusted_frontends=trust)
            self.assertEqual(result["output"], model.model_id)
            self.assertNotEqual(result["output"], result["source"])
            self.assertEqual((model.quantization, result["speakers"]), (quantize, "excluded"))
            self.assertFalse((directory / "spk2info.pt").exists())
            state = weights.load_state(model, "llm")
            self.assertTrue(self.torch.allclose(state[self.proj], self.x, atol=0.012 if quantize else 0))
            self.assertRaises(ValueError, cv2_convert.convert, self.root, directory)
        self.assertRaises(ValueError, cv2_convert.convert, self.root, self.root / "inside")
        self.assertRaisesRegex(ValueError, "requantization", cv2_convert.convert, directory, self.base / "again",
                               trusted_frontends=trust)

    def test_head_only_alias_and_bfloat16(self):
        state = {k: t.bfloat16() for k, t in self.llm.items()}
        state[weights.HEAD] = state.pop(weights.EMBED)
        self.torch.save(state, self.root / "llm.pt")
        got = weights.load_state(inv.inspect_model(self.root), "llm")
        self.assertIs(got[weights.HEAD], got[weights.EMBED])
        self.assertEqual(got[weights.EMBED].dtype, self.torch.bfloat16)


if __name__ == "__main__":
    if "--model-dir" in sys.argv:
        index = sys.argv.index("--model-dir")
        model_dir = Path(sys.argv[index + 1])
        del sys.argv[index:index + 2]

        class FullModel(unittest.TestCase):
            def test_load_all_weights(self):
                model = inv.inspect_model(model_dir)
                counts = weights.analyze_weights(model)
                model.verify()
                self.assertEqual(sum(p["parameters"] for p in counts.values()), 639174467)

    unittest.main()
