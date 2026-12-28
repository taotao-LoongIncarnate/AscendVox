"""Independent local fixtures. No hub, NeMo installation, driver or customer files."""
from __future__ import annotations

from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
import wave

FAMILY = None
if "--family" in sys.argv:
    i = sys.argv.index("--family")
    FAMILY = sys.argv[i + 1]
    del sys.argv[i:i + 2]
ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i + 1]).resolve(strict=True)
    del sys.argv[i:i + 2]
INSTALLED = "--installed" in sys.argv or ROOT.name == "_runtime" and not (ROOT / "ascendvox").exists()
if "--installed" in sys.argv:
    sys.argv.remove("--installed")
if not INSTALLED:
    sys.path.insert(0, str(ROOT))

import ascendvox as av

try:
    import sentencepiece as sp
    import torch
    import yaml
except ImportError:
    torch = None


def tokenizer(seed="bird"):
    out = BytesIO()
    phrases = ["this is a test.", "two languages", "summer and winter", "Paris et Madrid", seed] * 4
    sp.SentencePieceTrainer.train(sentence_iterator=iter(phrases), model_writer=out, model_type="bpe",
                                  vocab_size=40, hard_vocab_limit=True, bos_id=-1, eos_id=-1,
                                  num_threads=1, shuffle_input_sentence=False, minloglevel=2)
    return out.getvalue()


def configuration(proto, *, kind="tdt", causal=False, prompt=False, width=16, features=12):
    tok = sp.SentencePieceProcessor(model_proto=proto)
    vocab = [tok.id_to_piece(i) for i in range(len(tok))]
    e = dict(_target_="nemo.collections.asr.modules.ConformerEncoder", feat_in=features, n_layers=2,
             d_model=width, use_bias=True, subsampling="dw_striding", subsampling_factor=4,
             subsampling_conv_channels=4, causal_downsampling=causal, n_heads=2, conv_kernel_size=5,
             self_attention_model="rel_pos", ff_expansion_factor=2, xscaling=False,
             conv_norm_type="layer_norm" if causal else "batch_norm",
             conv_context_size="causal" if causal else None,
             att_context_size=[[6, 2], [6, 0]] if causal else [-1, -1],
             att_context_style="chunked_limited" if causal else "regular")
    p = dict(_target_="nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor", sample_rate=16000,
             normalize="NA" if causal else "per_feature", window_size=.025, window_stride=.01,
             window="hann", features=features, n_fft=512, log=True, pad_to=0)
    cfg = dict(encoder=e, preprocessor=p, tokenizer=dict(type="bpe", model_path="nemo:my.model"))
    ctc = dict(_target_="nemo.collections.asr.modules.ConvASRDecoder", feat_in=width, num_classes=len(tok),
               vocabulary=vocab)
    if kind == "ctc":
        cfg.update(target="EncDecCTCModelBPE", decoder=ctc, decoding=dict(strategy="greedy"))
        return cfg
    name = "EncDecRNNTBPEModel"
    if kind == "hybrid":
        name, kind = "EncDecHybridRNNTCTCBPEModel", "tdt"
        cfg["aux_ctc"] = dict(decoder=ctc, decoding=dict(strategy="greedy"))
    if prompt:
        name = "EncDecRNNTBPEModelWithPrompt"
        cfg.update(num_prompts=4, model_defaults=dict(enc_hidden=width, prompt_dictionary={"auto": 2, "es": 1}))
    ds = [0, 1, 3] if kind == "tdt" else []
    cfg.update(target=name, decoder=dict(_target_="nemo.collections.asr.modules.RNNTDecoder",
               vocab_size=len(tok), prednet=dict(pred_hidden=8, pred_rnn_layers=1)),
               joint=dict(_target_="nemo.collections.asr.modules.RNNTJoint",
                          jointnet=dict(encoder_hidden=width, pred_hidden=8, joint_hidden=12,
                                        activation="relu", dropout=.2),
                          vocabulary=vocab, num_classes=len(tok), num_extra_outputs=len(ds)),
               decoding=dict(model_type=kind, strategy="greedy_batch", durations=ds, greedy=dict(max_symbols=3)))
    return cfg


def tensors(cfg, proto):
    from models.fastconformer.source import Bundle
    from models.fastconformer.network import Architecture, build_parts
    tok = sp.SentencePieceProcessor(model_proto=proto)
    bundle = Bundle(cfg, tok, "w", "c", "v", "", None, 0)
    arch = Architecture.read(bundle)
    _, modules = build_parts(bundle, arch)
    gen = torch.Generator().manual_seed(23)
    state = {}
    for name, mod in modules.items():
        prefix = name if name.endswith(".") else ""
        for k, x in mod.state_dict().items():
            y = torch.randn(x.shape, generator=gen) * .15
            if k.endswith("running_var") or "norm" in k and k.endswith("weight"):
                y = y.abs() + 1
            if k == "window":
                y = torch.hann_window(x.shape[0], periodic=False)
            if k == "fb":
                y = y.abs() / 80
            state[prefix + k] = y.to(x.dtype)
    return state


def export(path, cfg, proto, state, *, extra=(), compressed=False):
    weights = BytesIO()
    torch.save(state, weights)
    rows = [("my.model", proto), ("model_config.yaml", yaml.safe_dump(cfg, allow_unicode=True).encode()),
            ("model_weights.ckpt", weights.getvalue()), *extra]
    if path.suffix == ".nemo":
        with tarfile.open(path, "w:gz" if compressed else "w") as archive:
            for key, data in rows:
                info = tarfile.TarInfo("./" + key)
                info.size = len(data)
                archive.addfile(info, BytesIO(data))
    else:
        path.mkdir()
        for key, data in rows:
            (path / key).write_bytes(data)
    return path


def applies(*families):
    def decorate(test):
        test.families = families
        return test
    return decorate


def load_tests(loader, standard_tests, pattern):
    # Filter the fixtures before opening a checkpoint. Each new test must
    # declare what it exercises, so no case disappears into a skip list.
    if FAMILY is None:
        return standard_tests
    names = loader.getTestCaseNames(FastConformerTest)
    selected = [name for name in names if FAMILY in getattr(FastConformerTest, name).families]
    if not selected:
        raise ValueError("no FastConformer tests for " + FAMILY)
    return unittest.TestSuite(FastConformerTest(name) for name in selected)


@unittest.skipIf(torch is None, "install the selected speech extra")
class FastConformerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        original = sys.path[:]
        av.list_models()
        if INSTALLED:
            # The synthetic checkpoint generator imports private training
            # layouts. Discovery itself must keep the host namespace clean.
            if sys.path != original or any(name in sys.modules for name in ("core", "models", "sdk")):
                raise AssertionError("unexpected runtime activation during discovery")
            from ascendvox.registry import _activate
            _activate()
        torch.set_num_threads(1)
        cls.proto = tokenizer()
        cls.gen = torch.Generator().manual_seed(420)
        cls.audio = torch.randn(8321, generator=cls.gen) * .02

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def model(self, name="speech.nemo", **opts):
        cfg = configuration(self.proto, **opts)
        return export(self.dir / name, cfg, self.proto, tensors(cfg, self.proto))

    @applies("parakeet")
    def test_timing_relaxation_is_explicit_bounded_and_stable(self):
        from types import SimpleNamespace
        from sdk.nvidia_speech import Hypothesis
        from sdk.nvidia_tuning import _eligible, _trial, _winner
        row = Hypothesis("ok", (1, 2), (0, 4), (2, 1), None)
        shifted = replace(row, timestamp=(1, 4), duration=(1, 1))

        def measure(first, later):
            batch = iter([[first], [later], [later], [later]])
            fake = SimpleNamespace(counts={}, transcribe=lambda *args, **kw: next(batch))
            _, trial = _trial(fake, [1], 1, 3, None, lambda: None, [row], "fifo")
            return trial

        good = measure(shifted, shifted)
        self.assertEqual(good["mismatches"], 4)
        self.assertEqual(good["max_frame_delta"], 1)
        self.assertEqual(good["differences"]["timestamp"], 4)
        self.assertFalse(_eligible(good, 0))
        self.assertTrue(_eligible(good, 1))
        slow = dict(measure(row, row), warm_ns=[10**12]*3)
        self.assertEqual(_winner(dict(fast=good, slow=slow)), "slow")
        self.assertEqual(_winner(dict(fast=good, slow=slow), 1), "fast")
        self.assertFalse(_eligible(measure(row, shifted), 1))
        for field in (dict(text="OK"), dict(y_sequence=(3, 4)), dict(stop="early"),
                      dict(timestamp=(2, 4)), dict(duration=(2, 3)), dict(duration=()),
                      dict(timestamp=(0,))):
            value = replace(row, **field)
            self.assertFalse(_eligible(measure(value, value), 1))
        for tolerance in (-1, True, 2, .1):
            with self.assertRaisesRegex(ValueError, "frame_tolerance"):
                av.tune_nemo("missing", [1], batch_size=1, frame_tolerance=tolerance)

    @applies("parakeet")
    def test_reject_inconsistent_timing_evidence_on_restore(self):
        from core.graph import fingerprint
        from sdk.nvidia_tuning import resolve
        plan = av.tune_nemo(self.model(), [self.audio], device="cpu", batch_size=1, frame_tolerance=1)
        doc, _, _ = resolve(plan)
        self.assertEqual(doc["selected_digest"], doc["trials"][doc["selected"]]["output_digest"])
        for key, value in (("selected_digest", "e"*64), ("frame_tolerance", True), ("frame_tolerance", 2)):
            bad = dict(doc, **{key: value})
            with self.assertRaises(ValueError):
                resolve(dict(bad, plan_id=fingerprint(bad)))
        for key, value in (("output_digest", "f"*64), ("stable", False), ("max_frame_delta", 1)):
            bad = json.loads(json.dumps(doc))
            bad["trials"]["packed"][key] = value
            with self.assertRaisesRegex(ValueError, "stability"):
                resolve(dict(bad, plan_id=fingerprint(bad)))

    @applies("nemotron")
    def test_longform_rejects_streaming_owner(self):
        from core.runtime import Unsupported
        with av.open_nemo(self.model(kind="rnnt", causal=True), device="cpu") as online:
            with self.assertRaises(Unsupported):
                online.transcribe_long(self.audio)

    @applies("parakeet")
    def test_parakeet_longform_keeps_single_window_and_owner(self):
        from core.runtime import Unsupported
        for kind, head in (("tdt", "tdt"), ("rnnt", "rnnt"), ("ctc", "ctc"), ("hybrid", "aux_ctc")):
            with self.subTest(kind=kind), av.open_nemo(self.model(kind=kind), device="cpu", head=head) as model:
                single = model.transcribe([self.audio], return_hypotheses=True)[0]
                out = model.transcribe_long(self.audio, max_seconds=2.)
                self.assertTrue(out.complete)
                self.assertEqual((out.text, out.y_sequence), (single.text, single.y_sequence))
                self.assertEqual(out.token_samples, tuple(t * 640 for t in single.timestamp))
                self.assertEqual(out.segments[0].hypothesis.execution.model_id, model.model_id)
                x = self.audio.repeat(6)
                result = model.transcribe_long(x, max_seconds=1., batch_size=2, order="duration")
                self.assertEqual(result.samples, len(x))
                self.assertTrue(all(s.end_sample-s.start_sample <= 16000 for s in result.segments))
                self.assertGreater(len(result.segments), 2)
                self.assertEqual(len(result.token_samples), len(result.y_sequence))
                self.assertEqual(sorted(result.token_samples), list(result.token_samples))
                self.assertEqual(model.network.codec.decode(result.y_sequence), result.text)
                with self.assertRaisesRegex(ValueError, "graph"):
                    model.transcribe_long(torch.zeros(300), order="compact")
            with self.assertRaises(Unsupported):
                model.transcribe_long(self.audio)

    @applies("nemotron")
    def test_batch_subsample_interleaved_phases_tails_and_prompt(self):
        from core.runtime import Unsupported
        if FAMILY is None:
            with self.assertRaisesRegex(Unsupported, "Nemotron"):
                av.open_nemo(self.model(), device="cpu", batch_subsample=True)
        live = self.model("batched.nemo", kind="rnnt", causal=True, prompt=True)
        with self.assertRaisesRegex(ValueError, "boolean"):
            av.open_nemo(live, device="cpu", batch_subsample=1)
        waves = [self.audio, self.audio.flip(0), self.audio * 0.4]
        for coalesce in (False, True):
            opts = dict(device="cpu", context=(6, 2), coalesce_stream=coalesce)
            with av.open_nemo(live, **opts) as raw, av.open_nemo(live, batch_subsample=True, **opts) as bat:
                self.assertNotEqual(raw.ref, bat.ref)
                def begin(model):
                    return [model.open_stream(language="es" if i == 1 else None) for i in range(3)]
                a, b = begin(raw), begin(bat)
                previous = [0] * 3
                # Stagger phase, rejoin two rows, reorder and mix terminal flags.
                for instructions in (((0, 1600, False), (1, 1600, False), (2, 1777, False)),
                                     ((2, 3377, False), (1, 3200, False), (0, 3200, False)),
                                     ((0, 4200, True), (2, 4700, False), (1, 4200, False)),
                                     ((1, 4999, True), (2, 4999, True))):
                    def entries(streams):
                        return [(streams[i], waves[i][previous[i]:end], final) for i, end, final in instructions]
                    ref = raw.stream_step(entries(a))
                    got = bat.stream_step(entries(b))
                    self.assertEqual([replace(x, execution=None) for x in ref],
                                     [replace(x, execution=None) for x in got])
                    owners = set()
                    for i, end, final in instructions:
                        previous[i] = end
                        if final:
                            self.assertIsNone(b[i].subsample)
                            continue
                        for x, y in zip(a[i].subsample.tail, b[i].subsample.tail):
                            if y is not None:
                                torch.testing.assert_close(x, y, atol=1e-5, rtol=1e-5)
                                addr = y.untyped_storage().data_ptr()
                                self.assertNotIn(addr, owners)
                                owners.add(addr)
                for field in ("new_mel_frames", "new_encoder_frames", "subsample_rows"):
                    self.assertEqual(raw.counts[field], bat.counts[field])
                self.assertLess(bat.counts["subsample_batches"], raw.counts["subsample_batches"])

    @applies("parakeet")
    def test_archive_directory_and_identity(self):
        cfg = configuration(self.proto, kind="hybrid")
        state = tensors(cfg, self.proto)
        a = export(self.dir / "a.nemo", cfg, self.proto, state, extra=[("unrelated.model", tokenizer("bad"))])
        b = export(self.dir / "b", cfg, self.proto, state)
        plain = av.inspect_model("parakeet", a)
        self.assertFalse(plain["weights_verified"])
        checked = av.inspect_model("parakeet", b, analyze=True, expected_id=plain["model_id"])
        self.assertEqual(checked["model_id"], plain["model_id"])
        self.assertTrue(checked["weights_verified"])
        self.assertFalse(checked["device_verified"])
        with av.open_nemo(a, device="cpu", head="aux_ctc") as m:
            self.assertEqual(m.ref.family, "parakeet")
            self.assertEqual(len(m.transcribe([self.audio, self.audio[:321]])), 2)
            self.assertEqual(m.counts["decode_aux_ctc"], 1)
        state["joint.joint_net.2.bias"][3] += 5
        c = export(self.dir / "c.nemo", cfg, self.proto, state, compressed=True)
        with self.assertRaisesRegex(ValueError, "identity"):
            av.open_nemo(c, device="cpu", expected_id=plain["model_id"])
        with av.open_nemo(c, device="cpu") as tuned:
            self.assertNotEqual(tuned.model_id, plain["model_id"])
            self.assertEqual(tuned.transcribe([self.audio], return_hypotheses=True)[0].execution.profile, "packed")

    @applies("parakeet")
    def test_offline_tuning_restores_answer_and_rejects_other_owners(self):
        from core.graph import fingerprint
        from sdk.nvidia_tuning import _winner
        cfg = configuration(self.proto)
        state = tensors(cfg, self.proto)
        state["joint.joint_net.2.bias"][4] += 16
        path = export(self.dir / "first.nemo", cfg, self.proto, state)
        audio = [self.audio, self.audio[:3100]]
        with self.assertRaisesRegex(ValueError, "batch size"):
            av.tune_nemo(path, audio, device="cpu", batch_size=3)
        plan = av.tune_nemo(path, audio, device="cpu", batch_size=2, order="throughput")
        self.assertEqual(set(plan["trials"]), {"packed", "eager", "packed_gates"})
        self.assertEqual(plan["selected"], _winner(plan["trials"]))
        self.assertNotIn(str(path), json.dumps(plan))
        self.assertEqual(_winner({"slow": dict(first_ns=4, warm_ns=[3, 4, 3], mismatches=0),
                                  "fast": dict(first_ns=2, warm_ns=[1, 1, 1], mismatches=1)}), "slow")
        with av.open_nemo(path, device="cpu", profile="packed") as plain:
            expected = plain.transcribe(audio, batch_size=2)
        tuning = self.dir / "profile.json"
        tuning.write_text(json.dumps(plan))
        with av.open_model("parakeet", path, tuning=tuning) as loaded:
            self.assertEqual(loaded.default_batch, 2)
            self.assertEqual(loaded.default_order, "throughput")
            self.assertEqual(loaded.tuning_id, plan["plan_id"])
            self.assertEqual(loaded.transcribe(audio), expected)
        with self.assertRaisesRegex(ValueError, "digest"):
            av.open_nemo(path, tuning={**plan, "batch_size": 3})
        with self.assertRaisesRegex(ValueError, "conflict"):
            av.open_nemo(path, tuning=plan, precision="float16")
        altered = {**plan, "environment": {}}
        altered.pop("plan_id")
        altered["plan_id"] = fingerprint(altered)
        with self.assertRaisesRegex(ValueError, "environment changed"):
            av.open_nemo(path, tuning=altered)
        state["joint.joint_net.2.bias"][7] += 32
        other = export(self.dir / "changed.nemo", cfg, self.proto, state)
        with self.assertRaisesRegex(ValueError, "identity"):
            av.open_nemo(other, tuning=plan)

    @applies("parakeet")
    def test_calibration_uses_one_snapshot_and_searches_batch_widths(self):
        from unittest.mock import patch
        from core.graph import fingerprint
        from models.fastconformer import source
        from sdk.nvidia_tuning import _calibration

        cfg = configuration(self.proto)
        state = tensors(cfg, self.proto)
        state["joint.joint_net.2.bias"][4] += 16
        path = export(self.dir/"cal.nemo", cfg, self.proto, state)
        items = [self.audio[:n] for n in (3072, 4000, 3750, 3300, 3000)]
        with patch.object(source, "load_source", wraps=source.load_source) as reader, torch.inference_mode():
            plan = av.tune_nemo(path, items, device="cpu", order="auto", batch_size=4)
        self.assertEqual([c.kwargs.get("tensors", True) for c in reader.call_args_list], [True, False])
        self.assertEqual(reader.call_args_list[-1].kwargs["expected_id"], plan["model_id"])
        self.assertEqual(plan["order"], "throughput")
        self.assertFalse(any(plan["trials"][plan["selected"]]["differences"].values()))
        self.assertEqual(plan["batch_limit"], 4)
        self.assertFalse(plan["needs_kernel"])
        self.assertEqual({k[-2:] for k in plan["trials"] if "_w" in k}, {"w2", "w3"})
        changed = json.loads(json.dumps(plan))
        changed["trials"][plan["selected"]]["differences"]["text"] = 1
        del changed["plan_id"]
        changed["plan_id"] = fingerprint(changed)
        with self.assertRaisesRegex(ValueError, "differences"):
            av.open_nemo(path, tuning=changed)
        with av.open_nemo(path, tuning=plan) as tuned:
            self.assertEqual(tuned.default_batch, plan["batch_size"])
            self.assertEqual(tuned.default_order, "throughput")
            with av.open_nemo(path, device="cpu", profile="packed") as baseline:
                self.assertEqual(tuned.transcribe(items), baseline.transcribe(items, order="throughput"))
        for edit in (dict(batch_size=1), dict(needs_kernel=True), dict(order="compact"),
                     dict(optimizations=dict(plan["optimizations"], fuse_norm=True)),
                     dict(trials={**plan["trials"], "bad_path": plan["trials"]["packed"]})):
            altered = dict(plan, **edit)
            del altered["plan_id"]
            altered["plan_id"] = fingerprint(altered)
            with self.assertRaises(ValueError):
                av.open_nemo(path, tuning=altered)
        with self.assertRaisesRegex(ValueError, "identity"):
            with _calibration(path, plan["model_id"]):
                state["joint.joint_net.2.bias"][7] += 16
                path.write_bytes(export(self.dir/"swap.nemo", cfg, self.proto, state).read_bytes())
        snapshot = source.load_source(path)
        with patch.object(source, "load_source", return_value=snapshot), self.assertRaisesRegex(ValueError, "mutated"):
            with _calibration(path, None) as candidate:
                with candidate(device="cpu", profile="packed"):
                    snapshot.state["joint.joint_net.2.bias"].view(-1)[4].add_(1)

    @applies("parakeet")
    def test_graph_calibration_never_promotes_mismatched_fusions(self):
        from sdk.nvidia_tuning import _schedules, _select
        info = dict(kind="tdt", device="npu:0", precision="float16", kernel_id="b"*64, batch_limit=32,
                    items=173, requested_order="auto",
                    optimizations=dict(fuse_norm=True, fusion_attention=True, fuse_input=True))
        choices = dict(packed=dict(profile="packed"), graph=dict(profile="graph"),
                       native=dict(profile="graph", native=True, pack_gates=True))
        def trial(ns, diff=0):
            return dict(warm_ns=[ns]*3, first_ns=1, mismatches=diff)
        trials = dict(packed=trial(100), graph=trial(10, 1), native=trial(30))
        policies = _schedules(info, choices, trials)
        self.assertEqual({w for _, w, order in policies.values() if order == "compact"}, {16, 25, 29, 32})
        self.assertTrue(policies["native_encoder"][0]["fuse_norm"])
        self.assertTrue(policies["native_fuse_input"][0]["fuse_input"])
        self.assertNotIn("fusion_attention", choices["native"])
        trials.update({k: trial(1, 1) for k in policies if k not in trials})
        trials["native_compact_w29"] = trial(22)
        info["trials"] = trials
        self.assertEqual(_select(info, policies), dict(selected="native_compact_w29", batch_size=29,
                                                       order="compact", needs_kernel=True))
        info["fine_buckets"] = True
        policies = _schedules(info, choices, trials)
        self.assertEqual(policies["graph_balanced_b8"][0]["max_graphs"], 12)
        trials.update({k: trial(1, 1) for k in policies if k not in trials})
        self.assertEqual(_select(info, policies)["order"], "compact")
        trials["graph_balanced_b8"] = trial(2)
        self.assertEqual(_select(info, policies)["order"], "balanced")

    @applies("parakeet", "nemotron")
    def test_tuning_eligibility_and_gate_preconditions(self):
        from core.runtime import Unsupported
        from sdk.nvidia_tuning import _choices
        minimal = _choices("npu:0", "tdt", "trusted")
        self.assertFalse(any("dft" in k or "fused" in k for k in minimal))
        all_paths = _choices("npu:0", "tdt", "trusted", gate=True, dft=True)
        fused = all_paths["graph_fused_dft_b128"]
        self.assertEqual(fused["frame_bucket"], 128)
        self.assertTrue(all(fused[k] for k in ("pack_gates", "fuse_gates", "native")))
        self.assertFalse(any("fused" in k for k in _choices("npu:0", "ctc", "trusted", dft=True)))
        with self.assertRaises(ValueError):
            _choices("npu:0", "ctc", "trusted", gate=True)
        with self.assertRaisesRegex(Unsupported, "fused gates"):
            av.open_nemo(self.dir/"unused.nemo", device="cpu", fuse_gates=True)
        with self.assertRaisesRegex(Unsupported, "fused predictor input"):
            av.open_nemo(self.dir/"unused.nemo", device="cpu", fuse_input=True)
        with self.assertRaisesRegex(Unsupported, "fused predictor input"):
            av.open_nemo(self.dir/"unused.nemo", device="cpu", fuse_input=True, pack_gates=True)

    @applies("parakeet", "nemotron", "canary")
    def test_encoder_fusions_require_a_real_fp16_npu(self):
        from core.runtime import Unsupported
        for key in ("fuse_norm", "fusion_attention"):
            with self.assertRaisesRegex(Unsupported, "encoder fusion"):
                av.open_nemo(self.dir/"unused.nemo", device="cpu", **{key: True})
            with self.assertRaisesRegex(ValueError, "boolean"):
                av.open_nemo(self.dir/"unused.nemo", device="cpu", **{key: 1})

    @applies("parakeet", "nemotron")
    def test_fusion_bindings_with_real_relative_tiles_padding_and_cache(self):
        from functools import partial
        from types import SimpleNamespace
        from kernels.transformer import biased_attention, residual_norm

        calls = []

        def norm(x, update, weight, bias, *, epsilon, additional_output):
            self.assertTrue(additional_output)
            calls.append("norm")
            z = x + update
            return torch.nn.functional.layer_norm(z, weight.shape, weight, bias, epsilon), None, None, z

        def attention(q, k, v, heads, layout, *, pse, atten_mask, scale, gen_mask_parallel, sync):
            self.assertEqual((layout, heads, gen_mask_parallel, sync), ("BNSD", q.size(1), False, True))
            self.assertTrue(all(x.is_contiguous() for x in (q, k, v, pse, atten_mask)))
            self.assertEqual(atten_mask.shape, (len(q), 1, q.size(-2), k.size(-2)))
            self.assertEqual(atten_mask.dtype, torch.bool)
            calls.append(("attention", bool(atten_mask.any())))
            logits = (q @ k.transpose(-2, -1) + pse) * scale
            return (logits.masked_fill(atten_mask, -10000.).softmax(-1) @ v,)

        backend = SimpleNamespace(npu_add_layer_norm=norm, npu_fusion_attention=attention)
        for causal in (False, True):
            if FAMILY and causal != (FAMILY == "nemotron"):
                continue
            if causal:
                from models.fastconformer.streaming import initial_cache
            with torch.inference_mode(), av.open_nemo(self.model(f"att{causal}.nemo", causal=causal, kind="rnnt"),
                                                       device="cpu", profile="packed") as m:
                enc = m.network.encoder
                enc.tile = 2
                for use_cache in ((False, True) if causal else (False,)):
                    cache = initial_cache(enc, 2) if use_cache else None
                    n = 3 if use_cache else 7
                    args = (torch.randn(2, n, enc.spec.width), torch.tensor([n, 1]),
                            enc.positions(n + (6 if use_cache else 0), project=True))
                    enc.bind_fusions()
                    base = enc.blocks(*args, cache=cache)
                    calls.clear()
                    enc.bind_fusions(add_norm=partial(residual_norm, backend), attend=partial(biased_attention, backend))
                    got = enc.blocks(*args, cache=cache)
                    torch.testing.assert_close(got, base, atol=2e-5, rtol=2e-5)
                    self.assertEqual(calls.count("norm"), 4 * enc.spec.layers)
                    self.assertEqual(len(calls) - calls.count("norm"), ((n + 1)//2)*enc.spec.layers)
                    self.assertIn(("attention", True), calls)

    @applies("parakeet", "nemotron", "canary")
    def test_relative_scores_with_offset_tile_and_past(self):
        from models.fastconformer.encoder import relative_diagonals
        for b, h, q, k in ((1, 1, 1, 1), (1, 8, 1, 71), (2, 4, 3, 7),
                           (2, 3, 7, 1), (2, 2, 14, 84), (1, 3, 8, 8)):
            span = q + k - 1
            start = torch.arange(7 + b*h*q*span)[7:]
            dense = start.view(b, h, q, span)
            for x in (dense, dense.transpose(0, 1), dense.repeat_interleave(2, -1)[..., 1::2]):
                target = torch.stack([x[..., i, q-1-i:q-1-i+k] for i in range(q)], dim=-2)
                got = relative_diagonals(x, k)
                self.assertTrue(torch.equal(got, target))
                if x.is_contiguous():
                    self.assertEqual(got.untyped_storage().data_ptr(), x.untyped_storage().data_ptr())

    @applies("parakeet", "nemotron", "canary")
    def test_bounded_relative_attention_matches_the_full_matrix(self):
        from models.fastconformer.encoder import EncoderSpec, RelativeAttention, position_table

        cfg = configuration(self.proto, kind="hybrid")
        enc = cfg["encoder"]
        enc["att_context_size"] = [3, 1]
        spec = EncoderSpec.read(cfg)
        self.assertFalse(spec.causal)
        self.assertEqual(spec.contexts, ((3, 1),))
        with torch.inference_mode():
            module = RelativeAttention(spec)
            for param in module.parameters():
                param.copy_(torch.randn(param.shape, generator=self.gen)*.2)
            n, h, d = 17, spec.heads, spec.width // spec.heads
            x = torch.randn(2, n, h*d, generator=self.gen)
            valid = torch.arange(n)[None, :] < torch.tensor([17, 8])[:, None]
            pos = position_table(n, h*d, x.device, x.dtype)

            def project(layer):
                return layer(x).view(2, n, h, d).transpose(1, 2)

            # Independent dense reference. Index the entire table by the
            # absolute query/key grid, without using the tiled shift helper.
            q, k, v = project(module.linear_q), project(module.linear_k), project(module.linear_v)
            diff = torch.arange(n)[:, None] - torch.arange(n)[None, :]
            table = module.linear_pos(pos).reshape(2*n-1, h, d)
            scores = (q + module.pos_bias_u[:, None]) @ k.transpose(-2, -1)
            scores += torch.einsum("bhid,ijhd->bhij", q + module.pos_bias_v[:, None], table[n-1-diff])
            scores = scores / d**.5
            spans = []

            def attend(query, key, value, bias, visible):
                spans.append(key.size(2))
                logits = (query @ key.transpose(-2, -1) + bias) / d**.5
                return logits.masked_fill(~visible, -10000.).softmax(-1) @ value

            for packed in (False, True):
                if packed:
                    module.pack()
                    module.attend = attend
                for left, right in ((3, 1), (0, 0), (-1, 2), (2, -1), (128, 128), (-1, -1)):
                    mask = torch.ones(n, n, dtype=torch.bool)
                    if left >= 0:
                        mask = mask.triu(-left)
                    if right >= 0:
                        mask = mask.tril(right)
                    allowed = valid[:, None, None, :] & mask
                    y = scores.masked_fill(~allowed, -10000.).softmax(-1) @ v
                    y = y.masked_fill(~valid[:, None, :, None], 0.)
                    expected = module.linear_out(y.transpose(1, 2).flatten(2))
                    for tile in (1, 4, n+1):
                        spans.clear()
                        projected = module.project_positions(pos) if packed else pos
                        got, cache = module(x, valid, projected, projected=packed, tile=tile,
                                            context=(left, right))
                        self.assertIsNone(cache)
                        torch.testing.assert_close(got, expected, rtol=1e-5, atol=2e-6)
                        if packed and min(left, right) >= 0:
                            self.assertLessEqual(max(spans), min(n, tile + left + right))
        for bounds in ([1], [1, 0, 2], [1, True], [-2, 1], 1, None):
            enc["att_context_size"] = bounds
            with self.assertRaisesRegex(ValueError, "attention bounds"):
                EncoderSpec.read(cfg)

    @applies("parakeet", "nemotron", "canary")
    def test_local_first_global_key_and_query_have_separate_scores(self):
        from models.fastconformer.encoder import EncoderSpec, RelativeAttention, position_table

        cfg = configuration(self.proto, kind="hybrid")
        enc = cfg["encoder"]
        enc.update(self_attention_model="rel_pos_local_attn", att_context_size=[2, 2], global_tokens=1)
        spec = EncoderSpec.read(cfg)
        self.assertTrue(spec.global_first)
        with torch.inference_mode():
            m = RelativeAttention(spec)
            for param in m.parameters():
                param.copy_(torch.randn(param.shape, generator=self.gen) * .35)
            n, h, d = 9, spec.heads, spec.width // spec.heads
            x = torch.randn(3, n, h*d, generator=self.gen)
            lengths = (9, 5, 1)
            valid = torch.arange(n)[None, :] < torch.tensor(lengths)[:, None]
            pos = position_table(n, h*d, x.device, x.dtype)
            q, k, v = [f(x).view(3, n, h, d) for f in (m.linear_q, m.linear_k, m.linear_v)]
            p = m.linear_pos(pos).view(-1, h, d)
            # Enumerate actual key indices, retaining a second copy of
            # frame zero wherever the local window also includes it.
            y = torch.zeros_like(x)
            for row, length in enumerate(lengths):
                for i in range(length):
                    query = q[row, i]
                    if i == 0:
                        values = v[row, :length]
                        logits = (query * k[row, :length]).sum(-1)
                    else:
                        js = torch.arange(max(0, i-2), min(length, i+3))
                        values = torch.cat((v[row, :1], v[row, js]))
                        local = (query + m.pos_bias_u) * k[row, js] + (query + m.pos_bias_v) * p[n-1-i+js]
                        logits = torch.cat((query * k[row, :1], local)).sum(-1)
                    weights = (logits / d**.5).softmax(0)
                    y[row, i] = (weights.unsqueeze(-1) * values).sum(0).flatten()
            expected = m.linear_out(y)

            def attend(query, key, value, bias, visible):
                logits = (query @ key.transpose(-2, -1) + bias) / d**.5
                return logits.masked_fill(~visible, -10000.).softmax(-1) @ value

            for packed in (False, True):
                if packed:
                    m.pack()
                    m.attend = attend
                for tile in (1, 3, 16):
                    result, state = m(x, valid, m.project_positions(pos) if packed else pos,
                                      projected=packed, tile=tile, context=spec.contexts[0])
                    self.assertIsNone(state)
                    torch.testing.assert_close(result, expected, rtol=1e-5, atol=3e-6)
        for edit in (dict(global_tokens=2), dict(global_tokens=True), dict(global_tokens_spacing=0),
                     dict(global_attn_separate=True), dict(att_context_size=[2, 1]), dict(att_context_size=[0, 0])):
            with self.assertRaisesRegex(ValueError, "local attention"):
                EncoderSpec.read(dict(cfg, encoder=dict(enc, **edit)))
        self.assertFalse(EncoderSpec.read(dict(cfg, encoder=dict(enc, global_tokens=0))).global_first)

    @applies("parakeet")
    def test_unified_offline_retains_global_context_and_rejects_streaming(self):
        from core.runtime import Unsupported
        from models.fastconformer.encoder import EncoderSpec
        cfg = configuration(self.proto, kind="rnnt")
        weights = tensors(cfg, self.proto)
        original = export(self.dir/"regular.nemo", cfg, self.proto, weights)
        cfg["encoder"].update(att_context_style="chunked_limited_with_rc", conv_context_style="dcc",
                              att_chunk_context_size=[[12], [1, 3], [0, 1, 2]])
        unified = export(self.dir/"unified.nemo", cfg, self.proto, weights)
        with av.open_nemo(original, device="cpu") as regular, av.open_nemo(unified, device="cpu") as model:
            self.assertTrue(model.network.arch.encoder.unified_offline)
            self.assertEqual(model.network.encoder.context, (-1, -1))
            self.assertNotEqual(model.ref.model_id, regular.ref.model_id)
            self.assertEqual(model.transcribe([self.audio]), regular.transcribe([self.audio]))
            with self.assertRaisesRegex(Unsupported, "transcribe/stream"):
                model.open_stream()
        for edit in (dict(att_context_size=[12, 0]), dict(att_chunk_context_size=[[1], [0], [2]]),
                     dict(att_chunk_context_size=[[12], [1]]), dict(conv_context_style="unknown")):
            bad = dict(cfg, encoder=dict(cfg["encoder"], **edit))
            with self.assertRaisesRegex(ValueError, "unified offline"):
                EncoderSpec.read(bad)

    @applies("parakeet", "nemotron")
    def test_scaled_first_residual_exceeds_half_range(self):
        import copy
        from models.fastconformer.encoder import FastConformer, EncoderSpec

        for causal in (False, True):
            cfg = configuration(self.proto, kind="rnnt", causal=causal)
            cfg["encoder"]["xscaling"] = True
            spec = EncoderSpec.read(cfg)
            model = FastConformer(spec).eval()
            state = tensors(cfg, self.proto)
            model.load_state_dict({k[8:]: v for k, v in state.items() if k.startswith("encoder.")})
            model.optimize()
            model.half()
            ref = copy.deepcopy(model).float()
            def half_only(x, update, norm):
                self.assertEqual(x.dtype, torch.float16)
                return x + update, norm(x + update)
            model.bind_fusions(add_norm=half_only)
            self.assertIsNone(model.layers[0].add_norm)
            self.assertIs(model.layers[1].add_norm, half_only)
            x = torch.linspace(-30000, 25000, 2*5*spec.width).view(2, 5, spec.width).half()
            self.assertFalse(torch.isfinite(x * spec.width**.5).all())
            lengths = torch.tensor([5, 3])
            with torch.inference_mode():
                expected, _ = ref.blocks(x.float(), lengths, ref.positions(5, project=True))
                actual, _ = model.blocks(x, lengths, model.positions(5, project=True))
            self.assertEqual(actual.dtype, torch.float16)
            self.assertTrue(torch.isfinite(actual).all())
            torch.testing.assert_close(actual.float(), expected, rtol=.01, atol=.004)

    @applies("parakeet", "nemotron")
    def test_matrix_frontend_preserves_shape_mask_and_owner(self):
        from models.fastconformer.frontend import MatrixFrontend
        for causal, width in ((False, 12), (True, 20)):
            if FAMILY and causal != (FAMILY == "nemotron"):
                continue
            path = self.model(f"{width}.nemo", features=width, kind="rnnt", causal=causal)
            rows = [self.audio, self.audio[:321], self.audio[:160], torch.zeros(1761)]
            with av.open_nemo(path, device="cpu", frontend="dft") as matrix, torch.inference_mode():
                ref, lengths = matrix.network.frontend(rows)
                raw, n = matrix.matrix.prepare(rows, 64)
                mel, valid = matrix.matrix(raw, n)
                self.assertEqual(mel.size(1) % 64, 0)
                self.assertEqual(valid.tolist(), lengths.tolist())
                torch.testing.assert_close(mel[:, :ref.size(1)], ref, atol=3e-5, rtol=3e-5)
                self.assertFalse(mel[:, ref.size(1):].any())
                with self.assertRaises(ValueError):
                    matrix.matrix.prepare([self.audio[:159]], 1)
                if causal:
                    with self.assertRaisesRegex(ValueError, "incremental"):
                        matrix.open_stream()
                hyps = matrix.transcribe(rows, return_hypotheses=True)
                self.assertEqual(hyps[0].execution.counts["dft_batches"], 1)
            self.assertIsNone(matrix.matrix)
            with av.open_nemo(path, device="cpu") as basic:
                self.assertEqual(matrix.model_id, basic.model_id)
                self.assertNotEqual(matrix.ref.config, basic.ref.config)
                plain = basic.transcribe(rows, return_hypotheses=True)
                self.assertEqual([(r.y_sequence, r.timestamp) for r in hyps],
                                 [(r.y_sequence, r.timestamp) for r in plain])
                front = basic.network.frontend
                front.spec = replace(front.spec, normalize="all_features")
                with self.assertRaises(ValueError):
                    MatrixFrontend(front, torch.device("cpu"))

    @applies("parakeet")
    def test_dft_uses_exported_window_and_nonstandard_mel_bank(self):
        from models.fastconformer.frontend import MatrixFrontend
        with av.open_nemo(self.model(), device="cpu") as engine, torch.inference_mode():
            front = engine.network.frontend
            for width, power in ((397, 1.), (400, 2.), (512, 1.5)):
                front.spec = replace(front.spec, power=power, window=width, preemph=None,
                                     guard_type="clamp", normalize=None, pad_to=8)
                front.window = torch.hamming_window(width)
                front.fb.mul_(.8)
                rows = [self.audio, self.audio[:639]]
                expected, valid = front(rows)
                dft = MatrixFrontend(front, torch.device("cpu"))
                actual, lengths = dft(*dft.prepare(rows, 1))
                torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
                torch.testing.assert_close(lengths, valid)

    @applies("parakeet")
    def test_compressed_exports_and_ambiguous_directory(self):
        import bz2
        from contextlib import ExitStack
        import gzip
        import lzma
        from models.fastconformer.source import _plain_tar

        path = self.model()
        identity = av.inspect_model("parakeet", path)["model_id"]
        for encode in (gzip.compress, bz2.compress, lzma.compress):
            archive = self.dir / (encode.__module__ + ".nemo")
            archive.write_bytes(encode(path.read_bytes()))
            with ExitStack() as stack, self.assertRaisesRegex(ValueError, "expanded size"):
                _plain_tar(BytesIO(archive.read_bytes()), stack, limit=1000)
            with av.open_nemo(archive, device="cpu", expected_id=identity) as m:
                self.assertEqual(m.model_id, identity)
        for name in ("config.json", "model_config.yaml", "model.safetensors"):
            (self.dir / name).touch()
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            av.open_nemo(self.dir, device="cpu")

    @applies("parakeet")
    def test_reject_malformed_and_shadowed_members(self):
        cfg = configuration(self.proto)
        state = tensors(cfg, self.proto)
        for i, name in enumerate(("../oops", "/absolute", "model_weights.ckpt", "my.model")):
            file = export(self.dir / f"{i}.nemo", cfg, self.proto, state, extra=[(name, b"bad")])
            with self.assertRaises(ValueError):
                av.inspect_model("parakeet", file)
        file = export(self.dir / "a", cfg, self.proto, state)
        (file / "my.model").write_bytes(tokenizer("rock"))
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            av.inspect_model("parakeet", file)
        key = "encoder.layers.1.feed_forward1.linear1.weight"
        state[key] = state[key][:-1]
        with self.assertRaisesRegex(ValueError, "incompatible"):
            av.open_nemo(export(self.dir / "bad.nemo", cfg, self.proto, state), device="cpu")
        state = tensors(cfg, self.proto)
        state["unused.weight"] = torch.ones(1)
        with self.assertRaisesRegex(ValueError, "undeclared"):
            av.open_nemo(export(self.dir / "extra.nemo", cfg, self.proto, state), device="cpu")

    @applies("parakeet")
    def test_recording_warmup_preflights_every_width_before_capture(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from core.runtime import Unsupported

        for kind, stages in (("ctc", 1), ("tdt", 2)):
            with av.open_nemo(self.model(kind+".nemo", kind=kind), device="cpu", frame_bucket=32) as m:
                slots = SimpleNamespace(slots=[], capacity=stages*4-1)
                batches = []

                def capture(rows, *, batch_size, order):
                    self.assertEqual((batch_size, order), (len(rows), "fifo"))
                    batches.append((len(rows), rows[0].numel()))
                    slots.slots.extend([None] * stages)
                    m.counts["encoder_captures"] += 1
                    if stages == 2:
                        m.counts["decoder_captures"] += 1

                with patch.object(m, "graphs", slots), patch.object(m, "profile", "graph"), \
                        patch.object(m, "transcribe", capture), patch.object(torch, "npu", Mock(), create=True):
                    opts = dict(recording_seconds=2, batch_size=2)
                    with self.assertRaisesRegex(ValueError, "max_graphs"):
                        m.warm_recordings(**opts)
                    self.assertFalse(batches)
                    slots.capacity += 1
                    report = m.warm_recordings(**opts)
                    self.assertEqual(batches, [(1, 20479), (2, 20479), (1, 32000), (2, 32000)])
                    self.assertEqual(report["slots"], stages*4)
                    self.assertEqual(report["shapes"], [[32, 20479], [64, 32000]])
                    with self.assertRaisesRegex(Unsupported, "first request"):
                        m.warm_recordings(**opts)
                    slots.slots.clear()
                    slots.capacity = 2*stages
                    batches.clear()
                    report = m.warm_recordings(**opts, fixed_width=True)
                    self.assertEqual(batches, [(2, 20479), (2, 32000)])
                    self.assertEqual(report["slots"], 2*stages)
                    self.assertTrue(report["fixed_width"])

    @applies("nemotron")
    def test_stream_warmup_covers_silence_tail_and_all_widths(self):
        from unittest.mock import Mock, patch
        from core.runtime import Unsupported
        path = self.model(kind="rnnt", causal=True, prompt=True)
        for right, tail in ((2, 0), (2, 2), (0, 2)):
            with av.open_nemo(path, device="cpu", profile="packed", decoder="blocked", context=[6, right],
                              coalesce_stream=True) as model:
                with self.assertRaisesRegex(Unsupported, "Nemotron graph"):
                    model.warm_streams(batch_size=2)
                slots = model.graphs.slots
                original = model.open_stream

                def stream():
                    # CPU fixture with a mock capture for each unique signature.
                    model.profile = "packed"
                    try:
                        item = original()
                    finally:
                        model.profile = "graph"
                    item.plan = replace(item.plan, profile="graph")
                    return item

                def replay(owner, stage, key, fn, args, counts, **kw):
                    signature = (stage, key, tuple(v.shape for v in args))
                    if signature not in slots:
                        slots[signature] = True
                        counts[stage + "_captures"] += 1
                    return fn(*args)

                width = 3
                needed = width*(2+bool(tail))
                model.replay_interval = 1
                model.tail_block_size = tail
                model.block_size = 20
                with patch.object(model, "profile", "graph"), patch.object(model, "open_stream", stream), \
                        patch.object(model.graphs, "run", replay), patch.object(torch, "npu", Mock(), create=True):
                    model.graphs.capacity = needed - 1
                    with self.assertRaisesRegex(ValueError, "max_graphs"):
                        model.warm_streams(batch_size=width)
                    self.assertFalse(slots)
                    model.graphs.capacity = needed
                    with model.open_stream(), self.assertRaisesRegex(Unsupported, "first request"):
                        model.warm_streams(batch_size=width)
                    report = model.warm_streams(batch_size=width)
                    self.assertEqual((len(slots), report["slots"], report["chunk"]), (needed, needed, right+1))
                    self.assertEqual(report["counts"].get("decoder_tail_warmups", 0), width*bool(tail))
                    self.assertFalse(any(not s.closed for s in model._sessions))
                    self.assertFalse(model._warming_streams)
                    with self.assertRaisesRegex(Unsupported, "first request"):
                        model.warm_streams(batch_size=width)
                    slots.clear()

    @applies("parakeet")
    def test_runtime_identity_and_explicit_failure(self):
        from models.fastconformer.adapter import Batch
        from core.runtime import Unsupported
        path = self.model()
        available = {item["family"] for item in av.list_models()}
        with self.assertRaises(ValueError if "nemotron" in available else av.Unavailable):
            av.open_model("nemotron", path, device="cpu")
        with self.assertRaises(Unsupported):
            av.open_nemo(path, device="cpu", profile="graph")
        with self.assertRaises(ValueError):
            av.open_nemo(path, device="cpu", head="ctc")
        with av.open_model("parakeet", path, device="cpu") as m:
            with self.assertRaisesRegex(Unsupported, "Parakeet graph"):
                m.warm_recordings(batch_size=1, recording_seconds=1)
            batch = Batch((self.audio,))
            plan = m.client.plan_task(m.ref, "transcribe", batch)
            self.assertIn("torch.rel_pos", plan.kernels)
            self.assertIn("graph", " ".join(plan.rejected))
            self.assertFalse(m.counts)
            with self.assertRaises(Unsupported):
                m.client.run_task(replace(m.ref, weights="other"), "transcribe", batch)
            with self.assertRaises(Unsupported):
                m.open_stream()
            with self.assertRaises(Unsupported):
                m.client.run_task(m.ref, "transcribe", batch, width=2)
            with self.assertRaises(ValueError):
                m.transcribe([torch.full((160,), float("nan"))])
            with self.assertRaises(ValueError):
                m.transcribe([torch.empty(0)])
        with self.assertRaises(Unsupported):
            m.transcribe(self.audio)

    @applies("parakeet")
    def test_batch_order_tiling_padding_and_pcm(self):
        path = self.model(width=24, features=10)
        audio = self.dir / "test.wav"
        with wave.open(str(audio), "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", ""))
            f.writeframes((self.audio * 32768).short().numpy().tobytes())
        rows = [self.audio[:999], audio, self.audio[:640], torch.zeros(160), self.audio[:5714]]
        with av.open_nemo(path, device="cpu", profile="eager", attention_tile=128) as eager:
            expected = eager.transcribe(rows, batch_size=1, return_hypotheses=True)
        with av.open_nemo(path, device="cpu", profile="packed", attention_tile=3) as fast:
            a = fast.transcribe(rows, batch_size=3, order="duration", return_hypotheses=True)
            b = fast.transcribe(rows, batch_size=3, order="throughput", return_hypotheses=True)
            self.assertEqual(fast.counts["position_hits"], 2)
            for group in (a, b):
                for row, ref in zip(group, expected, strict=True):
                    self.assertEqual((row.y_sequence, row.timestamp, row.text),
                                     (ref.y_sequence, ref.timestamp, ref.text))
        path = self.model("ctc.nemo", kind="ctc")
        with av.open_nemo(path, device="cpu") as ctc:
            self.assertEqual(len(ctc.transcribe(rows)), len(rows))
            self.assertEqual(ctc.counts["decode_ctc"], 2)

    @applies("nemotron")
    def test_prompted_batch_and_owner_lifetime(self):
        path = self.model(kind="rnnt", causal=True, prompt=True)
        a, b = self.audio[:4444], self.audio
        with av.open_nemo(path, device="cpu", pack_gates=True) as m:
            expected = m.transcribe(a, language="es") + m.transcribe(b)
            self.assertEqual(m.transcribe([a, b], order="duration", language=("es", None)), expected)
            self.assertEqual(m.transcribe([a, b], order="throughput", language=("es", None)), expected)
            self.assertGreater(m.counts["decoder_packed_predictor_calls"], 0)
            with self.assertRaisesRegex(ValueError, "setting per recording"):
                m.transcribe([a, b], language=["es"], batch_size=1)
            s = m.open_stream()
            s.push(b"\x00")
            with self.assertRaises(RuntimeError):
                s.set_language("es")
            s.push(b"\x00" + (self.audio * 32768).short().numpy().tobytes())
            self.assertIsNotNone(s.cache)
        self.assertTrue(s.closed)
        self.assertIsNone(s.cache)
        self.assertIsNone(s.predictor)

    @applies("nemotron")
    def test_native_incremental_state_and_stream_reordering(self):
        path = self.model(kind="rnnt", causal=True, prompt=True)
        pcm = (self.audio * 32768).short()
        a, b = pcm.numpy().tobytes(), pcm[:4757].numpy().tobytes()
        with av.open_nemo(path, device="cpu", context=(6, 2)) as m:
            with self.assertRaises(ValueError):
                m.open_stream(language="missing")
            refs = [m.transcribe([v.float()/32768], language=lang, return_hypotheses=True)[0]
                    for v, lang in ((pcm, None), (pcm[:4757], "es"))]
            x, y = m.open_stream(), m.open_stream(language="es")
            with self.assertRaises(ValueError):
                m.stream_step([(x, a, True), (x, b, True)])
            part = x.push(a[:5243])
            self.assertGreater(part.encoded_frames, 0)
            updates = m.stream_step([(y, b[:4528], False), (x, a[5243:8700], False)])
            tail = m.stream_step([(x, a[8700:], True), (y, b[4528:], True)])
            self.assertEqual(part.new_ids + updates[1].new_ids + tail[0].new_ids, refs[0].y_sequence)
            self.assertEqual(updates[0].new_ids + tail[1].new_ids, refs[1].y_sequence)
            self.assertEqual([t.text for t in tail], [v.text for v in refs])
            self.assertEqual(m.counts["new_mel_frames"], len(a)//320 + len(b)//320)
            self.assertEqual(m.counts["new_encoder_frames"], m.counts["valid_encoder_frames"])
            self.assertGreater(m.counts["stream_rows"], m.counts["stream_batches"])
            self.assertIsNone(y.cache)
            self.assertTrue(x.closed)
            with self.assertRaises(ValueError):
                x.finish()
            with m.open_stream() as z:
                z.push(a[:1])
                with self.assertRaises(ValueError):
                    z.finish()
                z.push(a[1:])
                self.assertEqual(z.finish().text, refs[0].text)
            with m.open_stream() as z:
                z.cancel()
                with self.assertRaises(ValueError):
                    z.push(a)

    @applies("nemotron")
    def test_pcm_coalescing_emits_at_same_packet_and_owns_buffer(self):
        from core.runtime import Unsupported
        if FAMILY is None:
            with self.assertRaisesRegex(Unsupported, "Nemotron"):
                av.open_nemo(self.model(), device="cpu", coalesce_stream=True)
        live = self.model("stream.nemo", kind="rnnt", causal=True, prompt=True)
        with self.assertRaisesRegex(ValueError, "boolean"):
            av.open_nemo(live, device="cpu", coalesce_stream=1)
        data = (self.audio * 32768).short()
        payload = data.numpy().tobytes()
        for right in (0, 2):
            common = dict(device="cpu", context=(6, right))
            with av.open_nemo(live, **common) as raw, av.open_nemo(live, coalesce_stream=True, **common) as fast:
                self.assertNotEqual(raw.ref, fast.ref)
                with raw.open_stream() as x, fast.open_stream() as y:
                    # Boundary just before and exactly at a full non-final chunk.
                    release = right * 4 * 160 + 256
                    self.assertEqual(x.packet_sizes, (256, 640))
                    self.assertEqual(y.packet_sizes, fast.stream_packet_sizes())
                    self.assertEqual(y.packet_sizes, (release, (right + 1)*640))
                    self.assertEqual(x.packet_sizes, fast.stream_packet_sizes(full_chunk=False))
                    self.assertEqual(y.packet_sizes, raw.stream_packet_sizes(full_chunk=True))
                    with self.assertRaisesRegex(ValueError, "boolean"):
                        raw.stream_packet_sizes(full_chunk=1)
                    self.assertEqual((release-x.packet_sizes[0]) % x.packet_sizes[1], 0)
                    at = 0
                    for end in (1, 2, 2*release-2, 2*release-1, 2*release, 5917, 6720, 8631, len(payload)):
                        packet = payload[at:end]
                        ref = x.push(packet)
                        actual = y.push(packet)
                        self.assertEqual(replace(actual, execution=None), replace(ref, execution=None))
                        if end < 2*release:
                            self.assertEqual(actual.encoded_frames, 0)
                            self.assertEqual(actual.execution.counts["deferred_packets"], 1)
                        if end == 2*release:
                            self.assertEqual(actual.encoded_frames, right + 1)
                        at = end
                    self.assertEqual(replace(x.finish(), execution=None), replace(y.finish(), execution=None))
                    self.assertIsNone(y._buffer)
                for name in ("new_mel_frames", "new_encoder_frames"):
                    self.assertEqual(raw.counts[name], fast.counts[name])
                self.assertLess(fast.counts["frontend_calls"], raw.counts["frontend_calls"])
                with raw.open_stream(language="es") as x, fast.open_stream(language="es") as y:
                    mutable = self.audio[:180].clone()
                    x.push(mutable)
                    y.push(mutable)
                    mutable.fill_(1.)
                    tail = self.audio[180:2282]
                    self.assertEqual(replace(x.push(tail, final=True), execution=None),
                                     replace(y.push(tail, final=True), execution=None))
                with fast.open_stream() as z:
                    z.push(payload[:151])
                    with self.assertRaisesRegex(ValueError, "incomplete"):
                        z.finish()
                    self.assertEqual(z.push(payload[151:320], final=True).samples, 160)
                    self.assertIsNone(z._buffer)

    @applies("nemotron")
    def test_tail_graph_reloads_invariant_inputs_on_first_use_in_each_chunk(self):
        from unittest.mock import patch
        from core.runtime import Unsupported
        path = self.model(kind="rnnt", causal=True, prompt=True)
        with self.assertRaisesRegex(Unsupported, "stream tail"):
            av.open_nemo(path, device="cpu", tail_block_size=2)
        with av.open_nemo(path, device="cpu", decoder="blocked") as m, torch.inference_mode():
            m.block_size, m.tail_block_size, m.replay_interval = 2, 1, 1
            seen = []
            storage = {}

            def replay(owner, stage, key, fn, args, counts, *, skip_prefix=0):
                identity = (stage, key, tuple(v.shape for v in args))
                if identity not in storage:
                    storage[identity] = tuple(torch.empty_like(x) for x in args)
                static = storage[identity]
                if stage == "decoder":
                    seen.append((key[-1], skip_prefix))
                for dst, src in zip(static[skip_prefix:], args[skip_prefix:], strict=True):
                    dst.copy_(src)
                return fn(*static)

            with patch.object(m.graphs, "run", side_effect=replay):
                for samples in (self.audio, self.audio.flip(0)):
                    base = m.open_stream().push(samples, final=True)
                    stream = m.open_stream()
                    stream.plan = replace(stream.plan, profile="graph")
                    result = stream.push(samples, final=True)
                    self.assertEqual((result.text, result.new_ids, result.new_frames),
                                     (base.text, base.new_ids, base.new_frames))
            self.assertGreater(m.counts["decoder_tail_blocks"], 1)
            self.assertGreater(seen.count((2, 0)), 1)
            self.assertGreater(seen.count((1, 0)), 1)
            for i, (width, skip) in enumerate(seen):
                self.assertEqual(skip, 3 if i and width == seen[i-1][0] == 1 else 0)

    @applies("nemotron")
    def test_cache_rows_survive_replay_and_stream_eviction(self):
        from models.fastconformer.streaming import initial_cache, pack_cache, unpack_cache
        from unittest.mock import patch
        path = self.model(kind="rnnt", causal=True, prompt=True)
        with torch.inference_mode(), av.open_nemo(path, device="cpu", decoder="blocked") as m:
            enc = m.network.encoder
            cache = initial_cache(enc, 3)
            for layer in cache[1:]:
                for value in layer:
                    value.normal_(generator=self.gen)
            packed = pack_cache(cache)
            other = unpack_cache(enc, *packed)
            for actual, expected in zip(other[1:], cache[1:], strict=True):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            baseline = m.transcribe([self.audio], return_hypotheses=True)[0]
            buffers = {}

            def reuse(owner, stage, key, fn, args, counts, **kwargs):
                self.assertIs(owner, m.ref)
                result = fn(*(x.clone() for x in args))
                index = (stage, tuple(x.shape for x in args))
                if index not in buffers:
                    buffers[index] = tuple(torch.empty_like(x) for x in result)
                for out, value in zip(buffers[index], result, strict=True):
                    out.copy_(value)
                return buffers[index]

            with patch.object(m.graphs, "run", side_effect=reuse):
                a, b, c = m.open_stream(), m.open_stream(), m.open_stream()
                for stream in (a, b, c):
                    stream.plan = replace(stream.plan, profile="graph")
                r = m.stream_step([(a, self.audio[:4000], False), (b, self.audio[:3000], False)])
                saved = tuple(x.clone() for x in b.cache)
                a.push(self.audio[4000:], final=True)
                c.push(self.audio, final=True)
                torch.testing.assert_close(b.cache, saved, rtol=0, atol=0)
                end = b.push(self.audio[3000:], final=True)
                self.assertEqual(end.text, baseline.text)
                self.assertEqual(r[1].new_ids + end.new_ids, baseline.y_sequence)
                self.assertEqual(r[1].new_frames + end.new_frames, baseline.timestamp)
                self.assertGreater(m.counts["stream_cache_bytes"], 0)

    @applies("parakeet")
    def test_parakeet_common_tasks_and_batch(self):
        path = self.model()
        model = av.prepare_model("parakeet", path)
        self.assertTrue(model["weights_verified"])
        self.assertFalse(model["device_verified"])
        with self.assertRaisesRegex(ValueError, "omit output"):
            av.prepare_model("parakeet", path, output=self.dir/"not-written")
        options = {"device": "cpu", "expected_id": model["model_id"]}
        response = av.transcribe(path, self.audio, family="parakeet", device="cpu")
        with av.worker("parakeet", path, task="transcribe", execution_mode="batch",
                       model_options=options) as worker:
            rows = worker.run([self.audio, self.audio[:2500]], batch_size=2, order="throughput")
            self.assertEqual(len(rows), 2)
            self.assertEqual(response.text, rows[0].text)
            self.assertEqual(rows[0].execution.model_id, model["model_id"])
            self.assertEqual(rows[0].segments[0].y_sequence, response.segments[0].y_sequence)
            self.assertIs(rows[0].execution, rows[1].execution)
        with self.assertRaisesRegex(ValueError, "language"):
            av.transcribe("missing", self.audio, family="parakeet", language="en")
        with self.assertRaises(av.Unavailable):
            with av.stream("parakeet", "missing", [], task="transcribe", require="native"):
                self.fail("unsupported streaming task")

    @applies("canary")
    def test_canary_rejects_identical_target(self):
        with self.assertRaisesRegex(ValueError, "different target"):
            av.translate("missing", self.audio, family="canary", language="en", target_language="en")
        with self.assertRaisesRegex(ValueError, "different target"):
            av.translate("missing", self.audio, family="canary", language="<|en|>", target_language="en")
        with self.assertRaisesRegex(ValueError, "different target"):
            av.run("canary", "missing", [self.audio, self.audio], task="translate", execution_mode="batch",
                   language=["es", "en"], target_language="<|en|>")

    @applies("nemotron")
    def test_nemotron_common_stream_intent(self):
        live = self.model("stream.nemo", kind="rnnt", causal=True, prompt=True)
        chunks = [self.audio[:637], self.audio[637:4096], self.audio[4096:]]
        with av.stream("nemotron", live, chunks, task="transcribe", language="es",
                       require="native", model_options={"device": "cpu"}) as stream:
            updates = list(stream)
        self.assertEqual([u.final for u in updates], [False, False, False, True])
        with av.worker("nemotron", live, task="transcribe", execution_mode="stream", require="native",
                       model_options={"device": "cpu"}) as owner:
            with owner.stream(chunks, language="es") as first:
                next(first)
            with owner.stream(chunks, language="es") as second:
                result = list(second)
            self.assertEqual(result[-1].text, updates[-1].text)
            self.assertEqual(result[-1].samples, len(self.audio))

    @applies("nemotron")
    def test_loopback_http_uses_current_model_and_incremental_state(self):
        from http.client import HTTPConnection
        from threading import Thread
        from serving.speech_http import Server, STREAMS, RECORDINGS
        from serving.speech_queue import Limits

        def request(path, body=b"", **headers):
            conn = HTTPConnection(*server.server_address, timeout=15)
            try:
                conn.request("POST", path, body, headers)
                response = conn.getresponse()
                data = json.loads(response.read())
                self.assertIn(response.status, (200, 201), data)
                return data
            finally:
                conn.close()

        pcm = (self.audio * 32767).to(torch.int16).numpy().tobytes()
        buf = BytesIO()
        with wave.open(buf, "wb") as file:
            file.setparams((1, 2, 16000, 0, "NONE", ""))
            file.writeframes(pcm)
        path = self.model(kind="rnnt", causal=True, prompt=True)
        with av.open_nemo(path, device="cpu") as model:
            expected = model.open_stream().push(pcm, final=True)
            with Server(model, port=0, limits=Limits(wait_ms=0)) as server:
                thread = Thread(target=server.serve_forever, args=(.03,))
                thread.start()
                try:
                    result = request(RECORDINGS, buf.getvalue(), **{"Content-Type": "audio/wav"})
                    self.assertEqual(result["text"], expected.text)
                    url = STREAMS + "/" + request(STREAMS)["id"]
                    seen = []
                    for start, end in ((0, 322), (322, 7704), (7704, len(pcm))):
                        result = request(url, pcm[start:end], **{"Content-Type": "application/octet-stream",
                                         "X-Sample-Offset": str(start//2), "X-Final": str(int(end == len(pcm)))})
                        self.assertEqual(result["offset"], end//2)
                        seen.extend(result["new_ids"])
                    self.assertEqual(tuple(seen), expected.new_ids)
                    self.assertEqual(result["text"], expected.text)
                    self.assertEqual(server.owner.metrics()["streams"], 0)
                    client = av.open_client("nemotron", port=server.server_port, expected_id=model.model_id)
                    self.assertEqual(client.transcribe(buf.getvalue())["text"], expected.text)
                    with client.open_stream(keep_alive=True) as session:
                        conn = session._connection.sock
                        self.assertIsNotNone(conn)
                        a = session.push(pcm[:320])
                        b = session.push(pcm[320:])
                        self.assertIs(session._connection.sock, conn)
                        c = session.finish()
                        self.assertIsNone(session._connection.sock)
                        self.assertEqual(c["text"], expected.text)
                        self.assertEqual(tuple(a["new_ids"] + b["new_ids"] + c["new_ids"]), expected.new_ids)
                        with self.assertRaisesRegex(RuntimeError, "ended"):
                            session.finish()
                    with client.open_stream() as session:
                        session.push(pcm[:320])
                    self.assertEqual(server.owner.metrics()["streams"], 0)
                finally:
                    server.shutdown()
                    thread.join()

    @applies("nemotron")
    def test_causal_native_layout_transfers_only_the_final_eight_inputs(self):
        from kernels.temporal import Temporal
        from models.fastconformer.streaming import initial_cache, pack_cache, unpack_cache
        from torch.nn import functional as f
        cfg = configuration(self.proto, kind="rnnt", causal=True, width=128)
        cfg["encoder"]["conv_kernel_size"] = 9
        path = export(self.dir / "causal.nemo", cfg, self.proto, tensors(cfg, self.proto))

        class LayoutReference:
            supports_causal = staticmethod(Temporal.supports_causal)

            @staticmethod
            def pack(conv, *, causal):
                assert causal
                return torch.cat((conv.weight[:, 0].T, conv.bias[None]))

            @staticmethod
            def apply_causal(x, weights, history):
                prefix = history if history is not None else x.new_zeros(x.shape[0], 8, x.shape[2])
                source = torch.cat((prefix, x), dim=1)
                y = f.conv1d(source.transpose(1, 2), weights[:-1].T[:, None], weights[-1], groups=x.shape[2])
                return y.transpose(1, 2), None if history is None else source[:, -8:].clone()

        with torch.inference_mode(), av.open_nemo(path, device="cpu") as m:
            enc = m.network.encoder
            xs = torch.randn(2, 12, 128, generator=self.gen)
            n = torch.tensor([12, 11])
            positions = enc.positions(12, project=False)
            ref, _ = enc.blocks(xs, n, positions)
            for layer in enc.layers:
                layer.conv.bind(LayoutReference())
            actual, _ = enc.blocks(xs, n, positions)
            torch.testing.assert_close(actual, ref)
            cache = initial_cache(enc, 2)
            outs = []
            for i, chunk in enumerate(xs.split(3, dim=1)):
                mask, data = pack_cache(cache)
                before = data.clone()
                view = unpack_cache(enc, mask, data)
                self.assertEqual(view[1][2].shape, (2, 8, 128))
                self.assertEqual(view[1][2].stride(0), data.shape[1])
                out, cache = enc.blocks(chunk, (n-i*3).clamp(max=3), enc.positions(9, project=False), cache=view)
                self.assertTrue(torch.equal(data, before))
                outs.append(out)
            torch.testing.assert_close(torch.cat(outs, 1), ref, atol=3e-5, rtol=1e-5)

    @applies("nemotron")
    def test_causal_subsampling_and_cache_match_whole_encoder(self):
        from models.fastconformer.streaming import SubsampleStream, initial_cache
        from models.fastconformer.frontend import FeatureStream
        path = self.model(kind="rnnt", causal=True)
        with torch.inference_mode(), av.open_nemo(path, device="cpu") as m:
            net = m.network
            enc = net.encoder
            for size in (160, 319, 480, 801, 1443, len(self.audio)):
                x = self.audio[:size]
                feat, length = net.frontend([x])
                y, count = enc(feat, length)
                fs, ds = FeatureStream(net.frontend), SubsampleStream(enc.pre_encode)
                parts = list(x.split(317))
                features = [fs.push(part, final=i == len(parts)-1) for i, part in enumerate(parts)]
                torch.testing.assert_close(torch.cat(features, 1), feat[:, :int(length[0])], atol=3e-5, rtol=1e-5)
                hidden = torch.cat([ds.push(part, final=i == len(parts)-1) for i, part in enumerate(features)], 1)
                self.assertEqual(hidden.shape[1], int(count[0]))
                cache, actual = initial_cache(enc, 1), []
                for chunk in hidden.split(3, dim=1):
                    n = chunk.shape[1]
                    a, cache = enc.blocks(chunk, torch.tensor([n]), enc.positions(6+n, project=False), cache=cache)
                    actual.append(a)
                torch.testing.assert_close(torch.cat(actual, 1), y[:, :int(count[0])], atol=3e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
