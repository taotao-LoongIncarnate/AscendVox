"""CPU-only Canary prompt and decoder regression. No network, device or external checkpoint."""
from dataclasses import replace
from io import BytesIO
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i + 1]).resolve(strict=True)
    del sys.argv[i:i + 2]
sys.path.insert(0, str(ROOT))

from models.canary import PromptCodec, build_decoder, decoder_spec, load_aggregate, transcribe_long
from models.canary.prompt import Prompt


def config(*, width=16, encoder=16, layers=2, heads=4, vocab=32, strategy="beam"):
    return dict(
        prompt_format="canary2",
        prompt_defaults=[dict(role="user", slots=dict(
            source_lang="<|en|>", target_lang="<|en|>", pnc="<|pnc|>", emotion="<|emo:undefined|>",
            itn="<|noitn|>", timestamp="<|notimestamp|>", diarize="<|nodiarize|>"))],
        tokenizer=dict(type="bpe", custom_tokenizer=dict(_target_="CanaryBPETokenizer")),
        encoder=dict(d_model=encoder),
        model_defaults=dict(asr_enc_hidden=encoder, lm_dec_hidden=width),
        transf_decoder=dict(config_dict=dict(hidden_size=width, num_layers=layers, num_attention_heads=heads,
                                              max_sequence_length=31, inner_size=3 * width,
                                              pre_ln=True, num_token_types=0)),
        head=dict(_target_="TokenClassifier", hidden_size=width, num_classes=vocab),
        decoding=dict(strategy=strategy, beam=dict(beam_size=1, max_generation_delta=8),
                      greedy=dict(max_generation_delta=8)),
    )


def tokenizer_bytes(spm, *, swap=False):
    controls = ["<pad>", "<|endoftext|>", "<|startoftranscript|>", "<|startofcontext|>", "<|emo:undefined|>",
                "<|pnc|>", "<|nopnc|>", "<|noitn|>", "<|notimestamp|>", "<|nodiarize|>",
                "<|en|>", "<|es|>", "<|de|>", "<|zh|>", "<|transcribe|>", "<|translate|>"]
    if swap:
        controls[10], controls[11] = controls[11], controls[10]
    out = BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(["hello world", "hello everyone", "hola a todos", "please respond"]),
        model_writer=out, user_defined_symbols=controls, model_type="bpe", vocab_size=48,
        shuffle_input_sentence=False, bos_id=-1, eos_id=-1, pad_id=-1, num_threads=1, minloglevel=2,
    )
    return out.getvalue()


def aggregate_config(*, legacy=False):
    cfg = config(vocab=144)
    cfg["tokenizer"] = dict(
        type="agg", custom_tokenizer=dict(_target_="CanaryTokenizer"),
        langs={lang: dict(type="bpe", model_path=f"nemo:{lang}.model") for lang in ("spl_tokens", "en", "es")},
    )
    if legacy:
        cfg["prompt_format"] = "canary"
        del cfg["prompt_defaults"]
    return cfg


class Configuration(unittest.TestCase):
    def test_geometry(self):
        spec = decoder_spec(config(width=12, encoder=10, layers=3, heads=2, vocab=24))
        self.assertEqual((spec.encoder_size, spec.hidden_size, spec.num_layers, spec.vocab_size), (10, 12, 3, 24))
        with self.assertRaises(ValueError):
            decoder_spec(config(width=10))
        with self.assertRaises(ValueError):
            decoder_spec(config(heads=True))
        with self.assertRaises(ValueError):
            decoder_spec(config(vocab=27))

    def test_explicit_unsupported(self):
        for key, val in (("beam_size", 2), ("beam_size", True), ("max_generation_delta", -2),
                         ("ngram_lm_model", "unverified"), ("return_best_hypothesis", False),
                         ("boosting_tree", {"key_phrase_items_list": [{"phrase": "hello"}]})):
            cfg = config()
            cfg["decoding"]["beam"][key] = val
            with self.assertRaises(ValueError):
                decoder_spec(cfg)

    def test_reserialized_default_policy(self):
        cfg = config()
        cfg["decoding"]["beam"].update(boosting_tree=dict(model_path=None, key_phrases_file=None,
                                                          key_phrases_list=[], depth_scaling=1.0))
        self.assertEqual(decoder_spec(cfg), decoder_spec(config()))

    def test_unsupported_layers(self):
        for key, val in (("num_token_types", 1), ("pre_ln", False), ("self_attn", {"_target_": "custom"})):
            cfg = config()
            cfg["transf_decoder"]["config_dict"][key] = val
            with self.assertRaises(ValueError):
                decoder_spec(cfg)


class PromptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import sentencepiece as spm
        except ImportError:
            raise unittest.SkipTest("requires SentencePiece")
        cls.sp = spm.SentencePieceProcessor(model_proto=tokenizer_bytes(spm))
        cls.swap = spm.SentencePieceProcessor(model_proto=tokenizer_bytes(spm, swap=True))

    def test_full_prompt_and_direction(self):
        codec = PromptCodec(config(vocab=48), self.sp)
        value = codec.prompt("en", "es", pnc=False)
        prompt = ("<|startofcontext|><|startoftranscript|><|emo:undefined|>"
                  "<|en|><|es|><|nopnc|><|noitn|><|notimestamp|><|nodiarize|>")
        self.assertEqual(value.ids, tuple(self.sp.encode(prompt)))
        self.assertTrue(value.is_translation)
        self.assertFalse(codec.prompt("en", "<|en|>").is_translation)
        cfg = config(vocab=48)
        cfg["prompt_defaults"][0]["slots"]["target_lang"] = "<|es|>"
        custom = PromptCodec(cfg, self.sp)
        self.assertTrue(custom.prompt().is_translation)
        self.assertFalse(custom.prompt("en").is_translation)
        self.assertEqual(value.ids[0], self.sp.piece_to_id("▁"))
        self.assertEqual(value.eos, self.sp.piece_to_id("<|endoftext|>"))
        self.assertEqual(value.pad, self.sp.piece_to_id("<pad>"))
        self.assertNotEqual(value.eos, self.sp.eos_id())
        self.assertEqual(codec.prompt("es"), codec.prompt("es", "es"))
        self.assertNotEqual(codec.prompt("es", "en"), codec.prompt("en", "es"))
        self.assertEqual(codec.decode(self.sp.encode("hello world")), "hello world")

    def test_language_policy_and_bad_input(self):
        codec = PromptCodec(config(vocab=48), self.sp)
        self.assertEqual(codec.languages, ("en", "de", "es"))
        for source, target in (("zh", "zh"), ("es", "de"), ("zh|><|en", "en"), ("bg", "en")):
            with self.assertRaises(ValueError):
                codec.prompt(source, target)
        with self.assertRaises(ValueError):
            codec.prompt(pnc="invalid")
        with self.assertRaises(ValueError):
            codec.prompt(decodercontext="<|en|>")
        with self.assertRaises(ValueError):
            codec.decode([48])
        with self.assertRaises(ValueError):
            PromptCodec(config(vocab=56), self.sp)
        cfg = config(vocab=48)
        cfg["prompt_defaults"][0]["slots"]["timestamp"] = "<|timestamp|>"
        with self.assertRaises(ValueError):
            PromptCodec(cfg, self.sp)

    def test_prompt_batch(self):
        codec = PromptCodec(config(vocab=48), self.sp)
        rows = codec.batch(3, ["en", "es", "de"], ["es", "en", None], (False, True, False))
        self.assertEqual(rows, (codec.prompt("en", "es", False), codec.prompt("es", "en", True),
                                codec.prompt("de", "de", False)))
        self.assertEqual(codec.batch(2, ["es", "de"], "en"),
                         (codec.prompt("es", "en"), codec.prompt("de", "en")))
        self.assertEqual(codec.batch(2, "en"), (codec.prompt("en"),) * 2)
        for settings in ((0,), (True,), (2, "en", ["en"]), (2, [], "en"), (1, "es", "en", []),
                         (2, ["es", "de"], ["en", "es"])):
            with self.assertRaises(ValueError):
                codec.batch(*settings)

    def test_aggregate_order_context_and_legacy(self):
        raw = self.sp.serialized_model_proto()
        def member(name, limit):
            return BytesIO(raw), len(raw)
        cfg = aggregate_config()
        processor, key = load_aggregate(cfg, member)
        codec = PromptCodec(cfg, processor)
        self.assertEqual(len(codec.prompt("en", "es").ids), 9)
        prompt = codec.prompt("en", "es", decodercontext="hello")
        self.assertEqual(prompt.ids[1:-8], tuple(96 + i for i in self.sp.encode("hello")))
        self.assertEqual(codec.decode(prompt.ids[1:-8]), " hello")
        with self.assertRaises(ValueError):
            PromptCodec(cfg, processor, languages=["zh"])
        groups = cfg["tokenizer"]["langs"]
        groups["en"] = groups.pop("en")
        swapped, new_key = load_aggregate(cfg, member)
        self.assertNotEqual(key, new_key)
        self.assertEqual(swapped.context("hello", "es"), tuple(48 + i for i in self.sp.encode("hello")))
        with self.assertRaises(ValueError):
            PromptCodec(cfg, processor)
        old_cfg = aggregate_config(legacy=True)
        legacy = PromptCodec(old_cfg, processor)
        self.assertEqual(len(legacy.prompt("en", "es").ids), 5)
        self.assertEqual(legacy.prompt("en", "es").ids[2], self.sp.piece_to_id("<|translate|>"))
        self.assertEqual(legacy.prompt("es").ids[2], self.sp.piece_to_id("<|transcribe|>"))
        with self.assertRaises(ValueError):
            legacy.prompt("en", decodercontext="hello")
        del groups["spl_tokens"]
        with self.assertRaises(ValueError):
            load_aggregate(cfg, member)

    def test_changed_tokenizer(self):
        cfg = config(vocab=48)
        base = PromptCodec(cfg, self.sp)
        other = PromptCodec(cfg, self.swap, languages=["es", "zh", "en"])
        self.assertNotEqual(base.tokenizer, other.tokenizer)
        self.assertNotEqual(base.prompt("en", "es").ids, other.prompt("en", "es").ids)
        self.assertIn(self.swap.piece_to_id("<|zh|>"), other.prompt("zh").ids)
        custom = PromptCodec(dict(cfg, languages=["es", "zh"]), self.swap)
        self.assertEqual(custom.prompt("zh", "es"), other.prompt("zh", "es"))
        try:
            import torch
        except ImportError:
            return
        decoder = build_decoder(cfg, codec=base)
        with self.assertRaisesRegex(ValueError, "another tokenizer"):
            decoder(torch.randn(1, 5, 16), [5], prompts=[other.prompt()])


class NeuralTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("requires PyTorch")
        torch.set_num_threads(1)
        cls.t = torch
        cls.prompt = Prompt((4, 5, 6, 7), eos=2, pad=1, vocab_size=32, tokenizer="test")

    def setUp(self):
        self.t.manual_seed(1103)

    def _reference(self, dec, src, lengths, tokens):
        """Recompute the entire causal prefix without using any decoder cache."""
        t, spec, s = self.t, dec.spec, dec.state_dict()
        def linear(x, name):
            return t.nn.functional.linear(x, s[name + ".weight"], s[name + ".bias"])
        def norm(x, name):
            return t.nn.functional.layer_norm(x, (spec.hidden_size,), s[name + ".weight"], s[name + ".bias"])
        def attention(q, kv, name, allowed):
            def split(inp):
                return inp.view(inp.size(0), inp.size(1), spec.num_heads, -1)
            q, k, v = [split(linear(tensor, name + suffix))
                       for tensor, suffix in ((q, ".query_net"), (kv, ".key_net"), (kv, ".value_net"))]
            scores = t.einsum("bqhd,bkhd->bhqk", q, k) / q.shape[-1] ** 0.5
            probs = scores.masked_fill(~allowed[:, None], -t.inf).softmax(-1)
            return linear(t.einsum("bhqk,bkhd->bqhd", probs, v).flatten(2), name + ".out_projection")
        if spec.hidden_size != spec.encoder_size:
            src = linear(src, "encoder_decoder_proj")
        enc_mask = t.arange(src.size(1))[None, None] < lengths[:, None, None]
        dec_mask = t.ones((1, tokens.size(1), tokens.size(1)), dtype=t.bool).tril()
        emb = "transf_decoder._embedding."
        stack = "transf_decoder._decoder."
        x = s[emb + "token_embedding.weight"][tokens] + s[emb + "position_embedding.pos_enc"][:tokens.size(1)]
        x = norm(x, emb + "layer_norm")
        for i in range(spec.num_layers):
            layer = stack + f"layers.{i}."
            y = norm(x, layer + "layer_norm_1")
            x = x + attention(y, y, layer + "first_sub_layer", dec_mask)
            x = x + attention(norm(x, layer + "layer_norm_2"), src, layer + "second_sub_layer", enc_mask)
            x = x + linear(linear(norm(x, layer + "layer_norm_3"), layer + "third_sub_layer.dense_in").relu(),
                           layer + "third_sub_layer.dense_out")
        return linear(norm(x[:, -1], stack + "final_layer_norm"), "log_softmax.mlp.layer0")

    def test_free_generation_and_projected_kv(self):
        t = self.t
        for width, encoder, heads, frames, steps in ((16, 16, 4, 9, 5), (18, 12, 3, 37, 32)):
            cfg = config(width=width, encoder=encoder, heads=heads)
            cfg["transf_decoder"]["config_dict"]["max_sequence_length"] = 48
            dec = build_decoder(cfg)
            dec.transf_decoder._embedding.position_embedding.pos_enc.normal_()
            src, lengths = t.randn(2, frames, encoder), t.tensor([frames, frames // 2])
            prompts = [self.prompt, replace(self.prompt, ids=(4, 5, 8, 7))]
            expected, ids = [], t.tensor([p.ids for p in prompts])
            with t.no_grad():
                dec.log_softmax.mlp.layer0.bias[1:3].fill_(-100)
            for _ in range(steps):
                scores = self._reference(dec, src, lengths, ids)
                expected.append(scores)
                ids = t.cat((ids, scores.argmax(-1, keepdim=True)), 1)
            for strategy in ("eager", "sdpa", "packed"):
                if strategy == "packed":
                    dec.pack_projections()
                recorded = []
                hook = dec.log_softmax.mlp.layer0.register_forward_hook(lambda _, inputs, output: recorded.append(output))
                try:
                    actual, state, counts = dec(src, lengths, prompts=prompts, strategy=strategy, max_new_tokens=steps)
                finally:
                    hook.remove()
                self.assertIsNone(state)
                self.assertEqual(counts["canary_cross_kv"], dec.spec.num_layers)
                self.assertEqual(counts["canary_self_kv"], steps * dec.spec.num_layers)
                self.assertEqual(counts["canary_length"], 2)
                self.assertEqual(counts.get("canary_packed_qkv", 0),
                                 steps * dec.spec.num_layers if strategy == "packed" else 0)
                self.assertEqual(counts.get("canary_cross_kv_head_major", 0),
                                 dec.spec.num_layers if strategy == "packed" else 0)
                t.testing.assert_close(t.stack(recorded), t.stack(expected), rtol=2e-5, atol=1e-5)
                self.assertEqual([r.ids for r in actual], [tuple(row) for row in ids[:, -steps:].tolist()])

    def test_packed_cross_storage(self):
        t = self.t
        dec = build_decoder(config(width=18, heads=3))
        block = dec.transf_decoder._decoder.layers[0]
        cross = block.second_sub_layer
        dec.pack_projections()
        with t.inference_mode():
            for batch, frames in ((1, 1), (1, 17), (3, 1), (4, 37)):
                src = t.randn(batch, frames, dec.spec.hidden_size)
                key, value = cross.packed(src).chunk(2, dim=-1)
                expected = cross.split(key) / cross.scale, cross.split(value)
                query, actual = cross.project(src, False)
                self.assertIsNone(query)
                for tensor, ref in zip(actual, expected, strict=True):
                    self.assertTrue(t.equal(tensor, ref))
                    self.assertTrue(tensor.is_contiguous())
                    self.assertEqual(tensor.untyped_storage().nbytes(), tensor.numel() * tensor.element_size())
                self.assertNotEqual(actual[0].untyped_storage().data_ptr(), actual[1].untyped_storage().data_ptr())
                # Self-attention still emits a transient view copied into the preallocated history.
                query, (_, value) = block.first_sub_layer.project(src[:, :1], False)
                self.assertEqual(query.untyped_storage().data_ptr(), value.untyped_storage().data_ptr())

    def test_projection_ownership(self):
        t = self.t
        with t.device("meta"):
            meta = build_decoder(config())
        with self.assertRaises(ValueError):
            meta.pack_projections()
        model = build_decoder(config())
        x = t.randn(1, 7, 16)
        with self.assertRaises(ValueError):
            model(x, [7], prompts=[self.prompt], strategy="packed")
        before = sum(p.numel() for p in model.parameters())
        model.pack_projections()
        model.pack_projections()
        self.assertEqual(sum(p.numel() for p in model.parameters()), before)
        with self.assertRaises(ValueError):
            model(x, [7], prompts=[self.prompt], strategy="eager")

    def test_dead_rows_and_cache_lifetime(self):
        t = self.t
        dec = build_decoder(config())
        src = t.randn(2, 6, 16)
        def run(data):
            return dec(data, [3, 6], prompts=[self.prompt] * 2, max_new_tokens=3)[0]
        before = run(src)
        run(src * -4)
        src[0, 3:] = t.nan
        self.assertEqual(run(src), before)
        src[0, 0] = t.nan
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            run(src)
        self.assertEqual(run(src.nan_to_num()), run(src.nan_to_num()))

    def _force(self, dec, data, **opts):
        t, batch = self.t, len(data[0])
        stream = iter(data)
        def force(_, inputs, output):
            scores = t.full_like(output, -50)
            scores[t.arange(batch), t.tensor(next(stream))] = 0
            return scores
        hook = dec.log_softmax.mlp.layer0.register_forward_hook(force)
        try:
            return dec(t.zeros(batch, 2, 16), [2] * batch, prompts=[self.prompt] * batch, **opts)
        finally:
            hook.remove()

    def test_polling_preserves_finished_rows(self):
        seq = [[8, 9, 2], [2, 8, 8], [6, 1, 9], [8, 8, 2]]
        dec = build_decoder(config())
        rows, _, counts = self._force(dec, seq, poll_interval=4)
        self.assertEqual([(r.ids, r.stop) for r in rows], [((8,), "eos"), ((9, 8), "pad"), ((2, 8, 9), "eos")])
        self.assertEqual(counts["canary_extra_row_steps"], 3)
        self.assertEqual(counts["canary_polls"], 1)
        self.assertEqual(self._force(dec, seq, poll_interval=1)[0], rows)
        rows, _, counts = self._force(dec, [[8], [2], [6], [6]], poll_interval=4)
        self.assertEqual(rows[0].ids, (8,))
        self.assertEqual(counts["canary_extra_row_steps"], 2)
        self.assertEqual(counts["canary_steps"], 4)

    def test_native_budget_and_stop_conditions(self):
        for search, limit in (("beam", 7), ("greedy", 6)):
            dec = build_decoder(config(strategy=search))
            rows, _, counts = self._force(dec, [[8]] * limit)
            self.assertEqual(rows[0].decisions, limit)
            self.assertFalse(rows[0].ended)
            self.assertEqual(counts["canary_length"], 1)
            self.assertEqual(self._force(dec, [[8]], max_new_tokens=1)[0][0].ids, (8,))
        rows, _, _ = self._force(dec, [[2]])
        self.assertTrue(rows[0].ended)
        self.assertEqual(rows[0].ids, ())

    def test_tied_weights_and_bad_inputs(self):
        t = self.t
        dec = build_decoder(config())
        with t.device("meta"):
            reloaded = build_decoder(config())
        state = {k: v.clone() for k, v in dec.state_dict().items()}
        reloaded.load_state_dict(state, assign=True)
        self.assertIs(reloaded.transf_decoder._embedding.token_embedding.weight, reloaded.log_softmax.mlp.layer0.weight)
        reloaded.to("meta")
        self.assertIs(reloaded.transf_decoder._embedding.token_embedding.weight, reloaded.log_softmax.mlp.layer0.weight)
        state["log_softmax.mlp.layer0.weight"][0, 0] = -0.0
        state["transf_decoder._embedding.token_embedding.weight"][0, 0] = 0.0
        with self.assertRaisesRegex(ValueError, "weights disagree"):
            dec.load_state_dict(state)
        for lengths, opts in (([0], {}), ([8], {}), ([0.5], {}), ([2], {"strategy": "unknown"}),
                              ([2], {"max_new_tokens": -1}), ([2], {"poll_interval": False})):
            with self.assertRaises(ValueError):
                dec(t.randn(1, 4, 16), lengths, prompts=[self.prompt], **opts)
        with self.assertRaises(ValueError):
            dec(t.randn(2, 4, 16), [3, 2], prompts=[self.prompt, replace(self.prompt, tokenizer="other")])


class CanaryArchive(unittest.TestCase):
    """Exercise the public API from a complete tiny export, including repacked fine-tunes."""

    @classmethod
    def setUpClass(cls):
        try:
            import sentencepiece as spm
            import torch
            import yaml
        except ImportError:
            raise unittest.SkipTest("requires PyTorch, SentencePiece and PyYAML")
        torch.set_num_threads(1)
        cls.sp = spm.SentencePieceProcessor(model_proto=tokenizer_bytes(spm))
        cls.t = torch
        cls.yaml = yaml

    def export(self, path, *, aggregate=False, letter="h", missing=False):
        from models.fastconformer.encoder import EncoderSpec, FastConformer

        t = self.t
        t.manual_seed(719)
        cfg = aggregate_config() if aggregate else config(vocab=48)
        cfg["target"] = "nemo.collections.asr.models.aed_multitask_models.EncDecMultiTaskModel"
        cfg["encoder"].update(
            _target_="nemo.collections.asr.modules.ConformerEncoder", feat_in=8,
            subsampling_conv_channels=4, subsampling_factor=2, n_heads=2, n_layers=1,
            ff_expansion_factor=2, conv_kernel_size=3, self_attention_model="rel_pos",
            subsampling="dw_striding", xscaling=False,
        )
        cfg["preprocessor"] = dict(
            _target_="nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor",
            features=8, sample_rate=16000, window_size=.025, window_stride=.01, n_fft=512,
        )
        if aggregate:
            names = [key + ".model" for key in cfg["tokenizer"]["langs"]]
            offset = self.sp.get_piece_size()
        else:
            names, offset = ["primary.model"], 0
            cfg["tokenizer"]["model_path"] = "nemo:" + names[0]
        state = dict(build_decoder(cfg).state_dict())
        state.update(FastConformer(EncoderSpec.read(cfg)).state_dict(prefix="encoder."))
        # The production encoder expects both relative biases from a checkpoint.
        # A synthetic export must not serialize uninitialized torch.empty memory.
        for name, tensor in state.items():
            if name.endswith((".pos_bias_u", ".pos_bias_v")):
                tensor.normal_(std=.02)
        state["preprocessor.featurizer.window"] = t.hann_window(400)
        state["preprocessor.featurizer.fb"] = t.rand(1, 8, 257)
        predicted = self.sp.piece_to_id(letter) + offset
        state["log_softmax.mlp.layer0.bias"][predicted] = 100.
        if missing:
            del state["transf_decoder._embedding.position_embedding.pos_enc"]
        stream = BytesIO()
        t.save(state, stream)
        files = {"timestamps_asr_model_config.yaml": b"invalid", "timestamps_asr_model_weights.ckpt": b"invalid",
                 "unused.model": b"invalid", "model_config.yaml": self.yaml.safe_dump(cfg, sort_keys=False).encode(),
                 "model_weights.ckpt": stream.getvalue()}
        files.update(dict.fromkeys(names, self.sp.serialized_model_proto()))
        with tarfile.open(path, mode="w") as archive:
            for name, contents in files.items():
                header = tarfile.TarInfo("./" + name)
                header.size = len(contents)
                archive.addfile(header, BytesIO(contents))
        return predicted

    def test_new_weights_and_batch_ownership(self):
        import ascendvox

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "fixture.nemo"
            rng = self.t.Generator().manual_seed(719)
            rows = [self.t.randn(n, generator=rng) for n in (3461, 1600, 4992)]
            for aggregate in (False, True):
                with self.subTest(aggregate=aggregate):
                    token = self.export(path, aggregate=aggregate)
                    identity = ascendvox.inspect_model("canary", path, analyze=True)["model_id"]
                    common = dict(family="canary", language="es", device="cpu", max_new_tokens=1)
                    word = ascendvox.transcribe(path, rows[0], **common)
                    translation = ascendvox.translate(path, rows[0], target_language="en", **common)
                    self.assertEqual(word.execution.model_id, identity)
                    self.assertNotEqual(word.segments[0].prompt_ids, translation.segments[0].prompt_ids)
                    pairs = ascendvox.run("canary", path, rows[:2], task="translate", execution_mode="batch",
                                          language=["es", "en"], target_language=["en", "es"],
                                          max_new_tokens=1, model_options={"device": "cpu"})
                    self.assertEqual(pairs[0].segments[0].prompt_ids, translation.segments[0].prompt_ids)
                    self.assertNotEqual(pairs[0].segments[0].prompt_ids, pairs[1].segments[0].prompt_ids)
                    with ascendvox.open_model("canary", path, device="cpu", expected_id=identity) as original:
                        changed = self.export(path, aggregate=aggregate, letter="w")
                        with self.assertRaisesRegex(ValueError, "identity"):
                            ascendvox.open_model("canary", path, device="cpu", expected_id=identity)
                        with ascendvox.open_model("canary", path, device="cpu", decoder="packed") as updated:
                            self.assertNotEqual(original.ref.model_id, updated.ref.model_id)
                            for model, value, letter in ((updated, changed, "w"), (original, token, "h")):
                                options = dict(source_lang=["es", "en", "es"], target_lang=["en", "es", None],
                                               pnc=[False, True, True])
                                hyps = model.transcribe(rows, batch_size=2, order="duration", **options,
                                                       return_hypotheses=True, max_new_tokens=1)
                                self.assertEqual(len(hyps), 3)
                                for hyp, prompt in zip(hyps, model.network.codec.batch(3, **options), strict=True):
                                    self.assertEqual(hyp.execution.model_id, model.ref.model_id)
                                    self.assertEqual(hyp.execution.profile, "packed")
                                    self.assertEqual(bool(hyp.execution.counts.get("canary_packed_qkv")),
                                                     model is updated)
                                    self.assertEqual(hyp.y_sequence, (value,))
                                    self.assertEqual(hyp.text, letter)
                                    self.assertEqual((hyp.stop, hyp.decisions), ("length", 1))
                                    self.assertEqual(hyp.prompt_ids, prompt.ids)
                                    self.assertEqual(len(hyp.prompt_ids), 9 if aggregate else 10)
                                with self.assertRaises(ValueError):
                                    model.transcribe(rows, source_lang=["en"])
                                fragment = transcribe_long(model, rows[0].clamp(-1, 1), source_lang="es",
                                                           target_lang="en", max_new_tokens=1)
                                self.assertEqual((fragment.text, fragment.complete), (letter, False))
                                self.assertEqual(fragment.segments[0].stop, "length")
                    self.export(path, aggregate=aggregate, missing=True)
                    with self.assertRaisesRegex(ValueError, "pos_enc"):
                        ascendvox.open_model("canary", path, device="cpu")


if __name__ == "__main__":
    unittest.main()
