"""Local CosyVoice 2 fine-tune import tests. No downloads or accelerator needed."""
from contextlib import ExitStack
from itertools import product
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
PEFT = "--peft" in sys.argv
if PEFT:
    sys.argv.remove("--peft")
if "--stage" in sys.argv:
    index = sys.argv.index("--stage")
    ROOT = Path(sys.argv[index + 1]).resolve(strict=True) / "app"
    del sys.argv[index:index + 2]
sys.path.insert(0, str(ROOT))

from core.graph import fingerprint
from models.cosyvoice2 import inventory, weights
from tools import cv2_import as convert

try:
    import torch
    from safetensors.torch import save_file
except ImportError:
    torch = None


def dump(path, obj):
    path.write_text(json.dumps(obj), encoding="utf8")


def peft(**extra):
    return dict(dict(peft_type="LORA", bias="none", r=2, lora_alpha=4,
                     target_modules=["q_proj"], layers_to_transform=0), **extra)


class Contracts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.idx = self.root / "model.safetensors.index.json"

    def test_index_boundaries(self):
        good = "model-00001-of-00001.safetensors"
        dump(self.idx, {"weight_map": {"x": good, "y": good}, "metadata": {"total_size": 80}})
        self.assertEqual(convert._index(self.idx), ({good: {"x", "y"}}, 80))
        self.idx.write_text('{"weight_map": {"x":"a", "x":"b"}}')
        with self.assertRaisesRegex(ValueError, "duplicate"):
            convert._index(self.idx)
        for obj in ({"weight_map": {}}, {"weight_map": {"a": good}, "metadata": {"total_size": True}},
                    {"weight_map": {"a": good}, "unsafe": {}},
                    {"weight_map": {"a": good}, "metadata": {"quantization": "bad"}},
                    {"weight_map": {"k" + str(i): f"m-{i}.safetensors" for i in range(65)}}):
            dump(self.idx, obj)
            with self.assertRaises(ValueError):
                convert._index(self.idx)

    def test_bad_shard_names(self):
        for name in ("../x.safetensors", "/x.safetensors", "x.pt", "x\\y.safetensors", ".x.safetensors",
                     "a/b.safetensors", "a..b.safetensors", "x.safetensors\0", "", None):
            with self.subTest(name=name):
                dump(self.idx, {"weight_map": {"x": name}})
                with self.assertRaises(ValueError):
                    convert._index(self.idx)

    def test_no_external_code_or_mixed_directory(self):
        (self.root / "adapter_config.json").write_text("{}")
        (self.root / "adapter_model.safetensors").write_bytes(b"unused")
        for name in ("customer.py", "adapter_model.bin", "another.safetensors",
                     "adapter_model.safetensors.index.json"):
            bad = self.root / name
            bad.write_text("raise RuntimeError('never run')")
            with self.assertRaises(ValueError):
                convert.Source("lora", self.root)
            bad.unlink()
        bad = self.root / "link.safetensors"
        bad.symlink_to(self.root / "adapter_config.json")
        with self.assertRaises(ValueError):
            convert._local(bad)

    def test_mode_and_path_exclusion(self):
        for options in ({}, dict(llm="x", grpo="y"), dict(grpo="x", lora="y"),
                        dict(hift="x", hifigan="y"), dict(llm="x", include_speakers=1)):
            with self.assertRaisesRegex(ValueError, "one source"):
                convert.import_checkpoints("absent", self.root / "out", base_id="", **options)
        link = self.root / "link"
        link.symlink_to(self.root / "target")
        for output in (link, self.root / "new", ROOT / "forbidden"):
            with self.assertRaises(ValueError):
                convert.import_checkpoints(self.root, output, base_id="", llm="ignored")

    def test_lora_specification(self):
        key = "llm.model.model.layers.0.self_attn.q_proj.weight"
        self.assertEqual(convert._lora_spec(peft(), "model"), (2, 2., [key]))
        default = peft(megatron_config=None, megatron_core="megatron.core",
                       use_qalora=False, qalora_group_size=16)
        self.assertEqual(convert._lora_spec(default, "model"), (2, 2., [key]))
        rank, scale, keys = convert._lora_spec(peft(layers_to_transform=None, use_rslora=True), "model")
        self.assertEqual((rank, len(keys)), (2, 24))
        self.assertAlmostEqual(scale, 4 / math.sqrt(2))
        for change in (dict(layers_to_transform=True), dict(layers_to_transform=[1, 1]), dict(r=0),
                       dict(r=1.5), dict(r=True), dict(r=3000), dict(lora_alpha=float("nan")),
                       dict(lora_alpha=float("inf")), dict(lora_alpha=0), dict(lora_alpha=True),
                       dict(ascendvox_base_id="wrong"), dict(base_model_name_or_path="cv2-other"),
                       dict(target_modules=["q_proj", "q_proj"]), dict(target_modules=["lm_head"]),
                       dict(rank_pattern={"q_proj": 0}), dict(alpha_pattern={"q_proj": True}),
                       dict(rank_pattern={".*q_proj": 4}), dict(use_dora=1), dict(peft_type="OTHER"),
                       dict(use_qalora=True, qalora_group_size=16),
                       dict(modules_to_save=["lm_head"]), dict(fan_in_fan_out=True), dict(bias="all"),
                       dict(megatron_config={"enabled": True}), dict(megatron_core="other.core"),
                       dict(init_lora_weights="pissa"), dict(use_rslora=1), dict(unrecognized="yes")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                convert._lora_spec(peft(**change), "model")

    def test_grpo_token_alignment(self):
        base = self.root / inventory.BLANK
        base.mkdir()
        config = dict(architectures=["Qwen2ForCausalLM"], model_type="qwen2", hidden_size=896,
                      intermediate_size=4864, num_hidden_layers=24, num_attention_heads=14,
                      num_key_value_heads=2, max_position_embeddings=32768, hidden_act="silu",
                      rope_theta=1000000., rms_norm_eps=1e-6, bos_token_id=151643)
        vocab = {"x": 0, "y": 1, "xy": 2}
        dump(base / "config.json", config)
        dump(base / "vocab.json", vocab)
        (base / "merges.txt").write_text("x y\n")
        for entry in ("merges.txt", "vocab.json"):
            (self.root / entry).write_bytes((base / entry).read_bytes())
        cfg = dict(config, vocab_size=158336, eos_token_id=158224, tie_word_embeddings=False)
        dump(self.root / "config.json", cfg)
        tags = list(convert.SPECIAL) + [f"<|s_{i}|>" for i in range(6561)]
        tags.extend(("<|eos1|>", "<|eos2|>", "<|eos3|>", "<|sos|>", "<|task_id|>"))
        tokens = {str(i): dict(content=s) for i, s in enumerate(tags, 151643)}
        tokenizer = dict(added_tokens_decoder=tokens, tokenizer_class="Qwen2TokenizerFast")
        dump(self.root / "tokenizer_config.json", tokenizer)
        (self.root / "model.safetensors").write_bytes(b"unread")
        fake = SimpleNamespace(path=lambda name: self.root / name)
        def vocab_size():
            source = SimpleNamespace(inventory=fake, assets={}, json=lambda name: json.loads(fake.path(name).read_bytes()))
            return convert._grpo_vocab(source, fake)

        self.assertEqual(vocab_size(), 158336)
        for change in (dict(tie_word_embeddings=True), dict(vocab_size=151936), dict(eos_token_id=151645),
                       dict(auto_map="unknown"), dict(num_attention_heads=16)):
            dump(self.root / "config.json", dict(cfg, **change))
            with self.assertRaisesRegex(ValueError, "architecture"):
                vocab_size()
        dump(self.root / "config.json", cfg)
        tokens["151663"], tokens["151664"] = tokens["151664"], tokens["151663"]
        dump(self.root / "tokenizer_config.json", tokenizer)
        with self.assertRaisesRegex(ValueError, "misaligned"):
            vocab_size()


@unittest.skipUnless(torch, "PyTorch and safetensors required")
class Numeric(unittest.TestCase):
    key = "llm.model.model.layers.0.self_attn.q_proj.weight"
    prefix = "base_model.model.model.layers.0.self_attn.q_proj.lora_"
    second = key.replace("layers.0", "layers.1")

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.base = self.root / "base"
        self.inputs = self.root / "inputs"
        self.output = self.root / "out"
        (self.base / inventory.BLANK).mkdir(parents=True)
        self.inputs.mkdir()
        for name in inventory._REQUIRED + inventory._FRONTEND:
            (self.base / name).write_bytes(b"fixture")
        import hashlib
        pins = {n: hashlib.sha256(b"fixture").hexdigest() for n in inventory._FRONTEND}
        stack.enter_context(patch.object(inventory, "_ONNX", pins))
        stack.enter_context(patch.object(inventory, "_metadata", return_value=25))
        t = torch.arange(6, dtype=torch.float32).view(2, 3)
        embed = torch.ones(5, 3)
        self.parts = {"llm": {self.key: t.clone(), self.second: t.bfloat16(),
                               weights.EMBED: embed, weights.HEAD: embed,
                               "speech_embedding.weight": t.clone()},
                      "flow": {"a": t.clone(), "b": t.clone()},
                      "hift": {"wave.parametrizations.weight.original0": t.clone()}}
        abi = {}
        for part, state in self.parts.items():
            torch.save(state, self.base / (part + ".pt"))
            abi[part] = fingerprint({k: tuple(x.shape) for k, x in state.items()})
        stack.enter_context(patch.dict(weights._SCHEMA, abi))
        self.inv = inventory.inspect_model(self.base)
        self.flow = self.inputs / "epoch_1.pt"
        self.idx = self.inputs / "flow.safetensors.index.json"
        self.config = self.inputs / "adapter_config.json"
        self.adapter = self.inputs / "adapter_model.safetensors"

    def run_import(self, **changes):
        opts = dict(model_dir=self.base, output=self.output, base_id=self.inv.model_id)
        opts.update(changes)
        return convert.import_checkpoints(**opts)

    def test_full_gan_and_wrapped_trainer(self):
        data = {"module._orig_mod." + k: t + 1 for k, t in self.parts["flow"].items()}
        torch.save(dict(state_dict=data, epoch=1, step=2), self.flow)
        gan = self.inputs / "hifigan.pt"
        torch.save({"epoch": 4, "module.generator.wave.weight_g": torch.ones(2, 3),
                    "module.discriminator.layer": torch.ones(1)}, gan)
        report = self.run_import(flow=self.flow, hifigan=gan)
        self.assertEqual(report["replacements"]["hift"]["excluded_discriminator_tensors"], 1)
        new = inventory.inspect_model(self.output)
        self.assertNotEqual(new.model_id, self.inv.model_id)
        self.assertEqual(new.model_id, report["output"])
        self.assertEqual(new.config, self.inv.config)
        self.assertEqual(new.component("llm"), "llm.pt")
        self.assertEqual(new.component("flow"), "flow.safetensors")
        self.assertEqual(self.output.stat().st_mode & 0o777, 0o700)
        self.assertTrue(all(new.path(a.name).stat().st_mode & 0o777 == 0o600 for a in new.files))
        self.assertNotEqual(self.inv.path("llm.pt").stat().st_ino, new.path("llm.pt").stat().st_ino)
        state = weights.load_state(new, "flow")
        self.assertTrue(torch.equal(state["a"], self.parts["flow"]["a"] + 1))
        self.inv.verify()
        self.assertRaises(ValueError, self.run_import, flow=self.flow, hifigan=gan)
        new.verify()
        repeated = self.run_import(output=self.root / "repeat", flow=self.flow, hifigan=gan,
                                   input_id=report["input_id"])
        self.assertEqual(repeated, report)


    def test_input_and_base_pins(self):
        torch.save(self.parts["flow"], self.flow)
        for options in (dict(base_id="bogus"), dict(input_id="0" * 64),
                        dict(output=self.inputs / "forbidden"), dict(flow=self.base / "flow.pt")):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.run_import(**dict(dict(flow=self.flow), **options))
        self.assertFalse(self.output.exists())
        self.assertFalse(list(self.root.glob(".cv2-*")))

    def test_reject_mixed_or_nonfinite_gan(self):
        gen = {"generator.wave.weight_g": torch.ones(2, 3)}
        disc = {"discriminator.feat": torch.ones(3)}
        for state in (gen, disc, {**gen, **disc, "opt": torch.ones(3)},
                      {**gen, "discriminator.x": torch.tensor([float("nan")])},
                      {**disc, "generator.wrong": torch.ones(5)},
                      {**disc, "generator.wave.weight_g": torch.full((2, 3), math.inf)}):
            torch.save(state, self.flow)
            with self.assertRaises(ValueError):
                self.run_import(hifigan=self.flow)
            self.assertFalse(self.output.exists())
        self.assertFalse(list(self.root.glob(".cv2-*")))

    def test_speaker_table_requires_opt_in(self):
        torch.save({"voice": {"embedding": torch.ones(1, 192)}}, self.base / "spk2info.pt")
        self.inv = inventory.inspect_model(self.base)
        torch.save(self.parts["flow"], self.flow)
        report = self.run_import(flow=self.flow)
        self.assertEqual(report["speakers"], "excluded")
        self.assertFalse((self.output / "spk2info.pt").exists())
        with_speakers = self.root / "with"
        other = self.run_import(flow=self.flow, output=with_speakers, include_speakers=True)
        self.assertEqual(other["speakers"], "included")
        self.assertNotEqual(report["output"], other["output"])
        self.assertIn("voice", weights.load_speakers(inventory.inspect_model(with_speakers)))

    def shards(self):
        mapping = {key: key + ".safetensors" for key in self.parts["flow"]}
        for key, filename in mapping.items():
            save_file({key: self.parts["flow"][key].half()}, self.inputs / filename)
        index = {"weight_map": mapping, "metadata": {"total_size": 24}}
        dump(self.idx, index)
        return index

    def test_shard_roundtrip(self):
        self.shards()
        report = self.run_import(flow=self.idx)
        self.assertEqual(report["replacements"]["flow"]["shards"], 2)
        loaded = weights.load_state(inventory.inspect_model(self.output), "flow")
        for k, v in loaded.items():
            self.assertEqual(v.dtype, torch.float16)
            self.assertTrue(torch.equal(v, self.parts["flow"][k]))

    def test_index_and_weight_mismatch(self):
        for change in ("size", "swap", "extra", "missing", "symlink", "quantized", "dim", "nan"):
            idx = self.shards()
            part = self.inputs / "a.safetensors"
            if change == "size":
                idx["metadata"]["total_size"] += 1
            elif change == "swap":
                idx["weight_map"] = {"a": "b.safetensors", "b": "a.safetensors"}
            elif change == "extra":
                save_file({"a": torch.ones(2, 3), "stale": torch.ones(2)}, part)
            elif change == "missing":
                part.unlink()
            elif change == "symlink":
                part.unlink()
                part.symlink_to(self.inputs / "b.safetensors")
            elif change == "quantized":
                save_file({"a": torch.ones(2, 3, dtype=torch.int8)}, part)
            elif change == "dim":
                save_file({"a": torch.ones(3, 2).half()}, part)
            else:
                save_file({"a": torch.full((2, 3), math.nan).half()}, part)
            dump(self.idx, idx)
            with self.subTest(change=change), self.assertRaises((ValueError, OSError)):
                self.run_import(flow=self.idx)
            part.unlink(missing_ok=True)
            self.assertFalse(self.output.exists())

    def adapter_weights(self):
        dump(self.config, peft(ascendvox_base_id=self.inv.model_id, rank_pattern={}, use_dora=False))
        return {self.prefix + "A.weight": torch.arange(6, dtype=torch.float32).view(2, 3),
                self.prefix + "B.weight": torch.eye(2, dtype=torch.float32)}

    def test_lora_and_rslora(self):
        for rs in (False, True):
            adapters = self.adapter_weights()
            if rs:
                dump(self.config, peft(use_rslora=True, layers_to_transform=[0]))
                adapters = {k.replace(".weight", ".default.weight"): t.bfloat16() for k, t in adapters.items()}
            save_file(adapters, self.adapter)
            target = self.root / str(rs)
            report = self.run_import(lora=self.inputs, output=target)
            self.assertEqual(report["replacements"]["llm"]["changed"], 1)
            candidate = weights.load_state(inventory.inspect_model(target), "llm")
            want = self.parts["llm"][self.key] * (1 + 4 / (math.sqrt(2) if rs else 2))
            torch.testing.assert_close(candidate[self.key], want)
            self.assertIs(candidate[weights.EMBED], candidate[weights.HEAD])
            self.inv.verify()

    def test_patterned_rslora_with_dora(self):
        other = self.prefix.replace("layers.0", "layers.1")
        config = peft(ascendvox_base_id=self.inv.model_id, layers_to_transform=[0, 1],
                      use_rslora=True, use_dora=True,
                      rank_pattern={r"^model\.layers\.0\.self_attn\.q_proj$": 1},
                      alpha_pattern={"layers.1.self_attn.q_proj": 7.5})
        dump(self.config, config)
        factors = {self.prefix + "A.weight": torch.tensor([[1., 0., -1.]]),
                   self.prefix + "B.weight": torch.tensor([[1.], [.5]]),
                   self.prefix + "magnitude_vector": torch.tensor([2., 4.]),
                   other + "A.weight": torch.tensor([[0., 1., -1.], [2., 1., 0.]]),
                   other + "B.weight": torch.tensor([[1., 2.], [-2., 1.]]),
                   other + "magnitude_vector": torch.tensor([3., 1.])}
        save_file(factors, self.adapter)
        report = self.run_import(lora=self.inputs)
        stats = report["replacements"]["llm"]
        self.assertEqual(stats["groups"], [dict(rank=1, alpha=4, scale=4, projections=1),
                                           dict(rank=2, alpha=7.5, scale=7.5 / math.sqrt(2), projections=1)])
        merged = weights.load_state(inventory.inspect_model(self.output), "llm")
        for key, prefix, scale in ((self.key, self.prefix, 4.), (self.second, other, 7.5 / math.sqrt(2))):
            base = self.parts["llm"][key]
            delta = factors[prefix + "B.weight"] @ factors[prefix + "A.weight"]
            unit = torch.nn.functional.normalize(base.float() + scale * delta, dim=1)
            expected = unit * factors[prefix + "magnitude_vector"][:, None]
            torch.testing.assert_close(merged[key], expected.to(base.dtype))
        self.inv.verify()

    def test_dora_default_keys_and_missing_or_undefined_direction(self):
        factors = {k.replace(".weight", ".default.weight"): t for k, t in self.adapter_weights().items()}
        dump(self.config, peft(use_dora=True))
        save_file(factors, self.adapter)
        with self.assertRaisesRegex(ValueError, "DoRA"):
            self.run_import(lora=self.inputs)
        factors[self.prefix + "magnitude_vector.default.weight"] = torch.tensor([3., 2.])
        save_file(factors, self.adapter)
        self.run_import(lora=self.inputs)
        merged = weights.load_state(inventory.inspect_model(self.output), "llm")
        torch.testing.assert_close(merged[self.key].norm(dim=1), torch.tensor([3., 2.]))
        factors[self.prefix + "B.default.weight"].mul_(-.5)
        save_file(factors, self.adapter)
        with self.assertRaisesRegex(ValueError, "direction norm"):
            self.run_import(lora=self.inputs, output=self.root / "singular")

    def test_lora_rejects_extra_or_missing_factors_invalid_shapes_overflow(self):
        for change in ("missing", "extra", "dim", "nan", "overflow", "mixed", "base", "mapping",
                       "wrong_wrapper", "targets"):
            factors = self.adapter_weights()
            key = self.prefix + "A.weight"
            if change == "missing":
                del factors[key]
            elif change == "extra":
                factors["x"] = torch.ones(1)
            elif change == "dim":
                factors[key] = torch.ones(3, 2)
            elif change == "nan":
                factors[key].fill_(float("nan"))
            elif change == "overflow":
                factors[key].fill_(3e38)
            elif change == "mixed":
                factors[key.replace("base_model.model.", "")] = factors.pop(key)
            elif change == "base":
                dump(self.config, peft(ascendvox_base_id="cv2-wrong"))
            elif change == "mapping":
                dump(self.config, peft(auto_mapping={"parent_library": "customer", "base_model_class": "X"}))
            elif change == "wrong_wrapper":
                mapping = {"parent_library": "cosyvoice.llm.llm", "base_model_class": "Qwen2LM"}
                dump(self.config, peft(auto_mapping=mapping))
            else:
                dump(self.config, peft(layers_to_transform=[0, 1]))
            save_file(factors, self.adapter)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.run_import(lora=self.inputs)
            self.assertFalse(self.output.exists())

    def test_no_unrestricted_deserialization(self):
        marker = self.root / "bad"
        class Unsafe:
            def __reduce__(self):
                return (Path.touch, (marker,))
        torch.save({"a": Unsafe()}, self.flow)
        with self.assertRaisesRegex(ValueError, "restricted"):
            self.run_import(flow=self.flow)
        self.assertFalse(marker.exists())
        self.assertFalse(self.output.exists())

    def test_grpo_untied_head_bias_and_overlap(self):
        # Small dimensions exercise the overlapping slices and both upstream bias policies.
        x = torch.arange(24, dtype=torch.float32).reshape(8, 3)
        y = x + 50
        source = SimpleNamespace()
        schemas = {weights.EMBED: (5, 3), weights.HEAD: (5, 3), "speech_embedding.weight": (2, 3),
                   "llm_embedding.weight": (2, 3), "llm_decoder.weight": (2, 3), "llm_decoder.bias": (2,)}
        with patch.multiple(convert, _FIRST=3, _END=5, _TOTAL=7, _SPEECH=2, _PADDED_TEXT=5, _DIM=3), \
                patch.object(convert, "_grpo_vocab", return_value=8), \
                patch.dict(weights._SCHEMA, {"llm": fingerprint(schemas)}):
            data = {"model.embed_tokens.weight": x, "lm_head.weight": y}
            source.read = lambda: dict(data)
            state, info = convert._grpo(source, None)
            self.assertEqual(info["bias"], "zero")
            self.assertTrue(torch.equal(state["llm_decoder.bias"], torch.zeros(2)))
            self.assertTrue(torch.equal(state[weights.EMBED], x[:5]))
            self.assertTrue(torch.equal(state["speech_embedding.weight"], x[3:5]))
            self.assertTrue(torch.equal(state["llm_embedding.weight"], x[5:7]))
            self.assertTrue(torch.equal(state["llm_decoder.weight"], y[3:5]))
            convert._write(state, "llm", self.root)
            bias = torch.full((8,), -torch.inf)
            bias[3:5] = torch.tensor([0.1, 0.2])
            data["lm_head.bias"] = bias
            state, info = convert._grpo(source, None)
            self.assertEqual(info["bias"], "speech")
            self.assertTrue(torch.equal(state["llm_decoder.bias"], bias[3:5]))
            bias[0] = 5
            with self.assertRaisesRegex(ValueError, "non-speech"):
                convert._grpo(source, None)
            bias[0], bias[3] = -torch.inf, float("nan")
            with self.assertRaisesRegex(ValueError, "finite"):
                convert._grpo(source, None)

    def test_concurrent_change_no_publication(self):
        torch.save(self.parts["flow"], self.flow)
        save = convert._write
        def change(*args):
            result = save(*args)
            self.flow.write_bytes(b"changed")
            return result

        with patch.object(convert, "_write", side_effect=change), self.assertRaisesRegex(ValueError, "changed"):
            self.run_import(flow=self.flow)
        self.assertFalse(self.output.exists())
        self.assertFalse(list(self.root.glob(".cv2-*")))

    def test_output_race_never_replaces_empty_directory(self):
        torch.save(self.parts["flow"], self.flow)
        install = convert._install
        inode = []
        def race(*args):
            self.output.mkdir()
            inode.append(self.output.stat().st_ino)
            return install(*args)

        with patch.object(convert, "_install", side_effect=race), self.assertRaisesRegex(ValueError, "publish"):
            self.run_import(flow=self.flow)
        self.assertEqual(self.output.stat().st_ino, inode[0])
        self.assertFalse(list(self.output.iterdir()))
        self.assertFalse(list(self.root.glob(".cv2-*")))


if PEFT:
    class PeftReference(unittest.TestCase):
        def test_against_merge_and_unload(self):
            """Offline PEFT reference with small random Qwen2 models."""
            from peft import LoraConfig, get_peft_model
            from transformers import Qwen2Config, Qwen2ForCausalLM

            for rs, variant in product((False, True), ("uniform", "pattern", "dora")):
                with self.subTest(rs=rs, variant=variant), tempfile.TemporaryDirectory() as tmp:
                    torch.manual_seed(1919)
                    layers = 1 if variant == "uniform" else 2
                    qwen = Qwen2ForCausalLM(Qwen2Config(
                        vocab_size=128, hidden_size=16, intermediate_size=48, num_hidden_layers=layers,
                        num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True,
                        use_sliding_window=False, sliding_window=None))
                    state = {"llm.model." + k: t.clone() for k, t in qwen.state_dict().items()}
                    schema = fingerprint({k: tuple(x.shape) for k, x in state.items()})
                    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
                    patterns = {} if layers == 1 else dict(
                        rank_pattern={"q_proj": 4, "layers.0.mlp.up_proj": 2},
                        alpha_pattern={"^model.layers.1.self_attn.q_proj": 9, "mlp.up_proj": 11})
                    config = LoraConfig(task_type=None if rs else "CAUSAL_LM", target_modules=targets,
                                        r=3, lora_alpha=7, init_lora_weights=False,
                                        layers_to_transform=list(range(layers)), use_rslora=rs,
                                        use_dora=variant == "dora", **patterns)
                    model = get_peft_model(qwen, config)
                    # At initialization the magnitudes exactly cancel normalization.
                    with torch.no_grad():
                        for name, param in model.named_parameters():
                            if "lora_magnitude_vector" in name:
                                param.mul_(torch.linspace(.4, 1.6, param.numel()))
                    model.save_pretrained(tmp, safe_serialization=True, save_embedding_layers=False)
                    src = convert.Source("lora", Path(tmp))
                    with patch.dict(weights._SCHEMA, {"llm": schema}):
                        actual, stats = convert._merge_lora(src, "cv2-fixture", state)
                    self.assertEqual(stats["changed"], 7 * layers)
                    expected = model.merge_and_unload(safe_merge=True).state_dict()
                    self.assertEqual(len(actual), len(expected))
                    maximum = 0.
                    for name, tensor in expected.items():
                        value = actual["llm.model." + name]
                        torch.testing.assert_close(value, tensor, rtol=1e-6, atol=2e-7)
                        maximum = max(maximum, (value - tensor).abs().max().item())
                    print(f"PEFT {variant} rsLoRA={rs} projections={7 * layers} max_abs={maximum:.9g}")


if __name__ == "__main__":
    unittest.main()
