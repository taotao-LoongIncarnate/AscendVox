"""Real RC3 startup identity, masked teacher and owner receipts, with synthetic neural operations."""
from contextlib import nullcontext
from itertools import chain
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"tools"), str(ROOT/"app"), str(ROOT)]
import dhi_teacher
import performance
import test_registered as fixture
from core.graph import runtime_key
from core.quantization import fingerprints
from model_shape import identity
from models.whisper import fit as native


class Hidden(tuple):
    device = "npu"


class Encoder:
    def __init__(self, record):
        self.record = record

    def __call__(self, features, **kwargs):
        return self.forward(features, **kwargs)

    def forward(self, features, *, return_dict):
        self.record.append(features)
        return NS(last_hidden_state=Hidden(features))


class Scores:
    """Synthetic projection for the real _tokens loop. Keep EOS and masks observable."""
    def __init__(self, rows, step, fault):
        self.rows, self.step, self.fault = rows, step, fault
        self.bans = []

    def __getitem__(self, key):
        return self

    def float(self):
        return self

    def index_fill_(self, dim, ids, value):
        assert (dim, value) == (1, float("-inf"))
        self.bans.append(ids)

    def max(self, dim, keepdim):
        assert self.bans == [[12, 50258]] + ([[220, 50257]] if self.step == 0 else [])
        values = []
        for k in self.rows:
            token = 50257 if self.step >= 1+k % 4 else 100+k
            if len(self.rows) > 2 and k == 25 and self.step == 1:
                if self.fault == "length":
                    token = 50257
                if self.fault == "prefix":
                    token += 1
            values.append(token)
        return True, NS(flatten=lambda: NS(tolist=lambda: values))


class Param:
    """Small stand-in for a calibrated parameter passed to the native fingerprint routine."""
    dtype, shape = "fixture", (1,)

    def __init__(self, rows):
        self.value = json.dumps(rows).encode()

    def contiguous(self):
        return self

    def numpy(self):
        return self

    def tobytes(self):
        return self.value


class Grouped(unittest.TestCase):
    def setUp(self):
        case = fixture.ModelBoundary()
        case.setUp()
        self.addCleanup(case.doCleanups)
        self.root = case.root
        (case.snap / "generation_config.json").write_text("{}")
        self.bound = bound = case.plan("fast")
        bound.run.mkdir()
        bound.ctx.cache_key = runtime_key("whisper", bound.plan, {"runtime": "fixture"})
        self.calls, self.widths, self.encodings, self.fault = [], [], [], None
        torch = NS(inference_mode=nullcontext, equal=lambda x, y: x == y,
                   cat=lambda a, dim: Hidden(chain.from_iterable(a)), tensor=lambda data, **kw: data,
                   long=int, isfinite=lambda ok: NS(all=lambda: NS(item=lambda: ok)),
                   npu=NS(empty_cache=Mock()), float16="float16", manual_seed=Mock(), set_num_threads=Mock())
        np = NS(frombuffer=lambda pcm, dtype: NS(astype=lambda k: int.from_bytes(pcm[:2], "little")))
        self.encoder = Encoder(self.encodings)
        model = NS(training=False, get_encoder=lambda: self.encoder, proj_out=lambda scores: scores,
                   model=NS(encoder=self.encoder, decoder=self.decoder))
        self.engine = NS(torch=torch, np=np, model=model, fe=self.features,
                                       device="npu", dtype="float16", suppress=[12, 50258], eos=50257,
                                       first=[220, 50257], sync=Mock())
        self.spec = bound.ctx.spec
        self.teacher = native._tokens
        self.stats = self.fit(self.engine, self.spec, bound.data, "fast")[1]
        self.calls.clear()
        self.widths.clear()
        key = identity([bound.ctx.cache_key, self.stats])
        self.receipt = dict(stage="completed", route="DHI", calibration_overlap_rows=0,
                            calibration_sha256=bound.data.digest, calibration_key=key,
                            model_id=bound.key, weights_sha256=bound.sha, graph_key=bound.plan["graph_key"])
        self.prior = dict(model_id=bound.key, weights_sha256=bound.sha, graph_key=bound.plan["graph_key"],
                          inputs=bound.data.digest, profile="fast", runtime_key=bound.ctx.cache_key,
                          calibration_key=key, **self.stats)
        (self.root / "dhi").mkdir()
        self.save()

    def save(self, *, receipt=None, prior=None):
        (self.root / "result.json").write_text(json.dumps(receipt or self.receipt))
        (self.root / "dhi/performance-calibration.json").write_text(json.dumps(prior or self.prior))

    def features(self, waves, *, sampling_rate, return_tensors):
        self.assertEqual((sampling_rate, return_tensors, len(waves)), (16000, "pt", 2))
        rows = tuple(round(x*32768) for x in waves)
        return NS(input_features=NS(to=lambda **kw: rows))

    def decoder(self, input_ids, encoder_hidden_states, use_cache, past_key_values, return_dict):
        step = past_key_values or 0
        if not step:
            self.widths.append(len(encoder_hidden_states))
        if self.fault == "device":
            raise RuntimeError("device")
        return NS(last_hidden_state=Scores(encoder_hidden_states, step, self.fault), past_key_values=step+1)

    def fit(self, owner, spec, inputs, profile, **kwargs):
        self.calls.append(native._tokens is self.teacher)
        if self.fault == "native_error":
            raise ValueError("invalid fit")
        seq = []
        for n in range(0, 20, 2):
            rows = inputs.fc1[n:n+2]
            raw = [owner.np.frombuffer(row.pcm, dtype="<i2").astype("float32") / 32768. for row in rows]
            features = self.features(raw, sampling_rate=16000, return_tensors="pt").input_features.to()
            mismatch = n == 2 and not self.calls[-1]
            if self.fault == "feature" and mismatch:
                features = (0, 0)
            hidden = owner.model.model.encoder(features, return_dict=True).last_hidden_state
            if self.fault == "hidden" and mismatch:
                hidden = Hidden(hidden)
            prompts = [spec["prompts"][row.lang] for row in rows]
            if self.fault == "prompt" and mismatch:
                prompts = [[12]*4]*2
            seq.extend(native._tokens(owner, hidden, prompts, 32))
        params = dict(fc1=Param("encoder"), gain=Param("gain"), directions=Param(seq))
        stats = dict(algorithm=native.FIT_ABI, utterances=20, tokens=sum(len(x)-4 for x in seq),
                     parameters=fingerprints(params))
        return params, stats

    def trial(self, width=10, **kwargs):
        self.calls.clear()
        self.widths.clear()
        self.encodings.clear()
        with self.bound.scope(), patch.object(self.bound, "owner", self.engine), patch.object(performance, "fit", self.fit):
            with dhi_teacher.teacher_batches(self.bound.base, width) as report:
                params, stats = performance.fit(self.engine, self.spec, self.bound.data, "fast", **kwargs)
            self.assertEqual(performance.fit, self.fit)
        self.assertIs(native._tokens, self.teacher)
        self.assertNotIn("forward", vars(self.encoder))
        self.assertEqual(stats, self.stats)
        self.assertEqual(fingerprints(params), self.stats["parameters"])
        return report

    def test_same_trajectory_same_fit_for_all_group_widths(self):
        for width in (4, 10, 20):
            with self.subTest(width=width):
                report = self.trial(width)
                self.assertEqual((report["mode"], report["groups"], report["tokens"]),
                                 ("grouped", 20//width, self.stats["tokens"]))
                self.assertEqual(self.widths, [width]*(20//width))
                self.assertEqual(self.encodings, [(i, i+1) for i in range(25, 45, 2)])
                self.assertEqual(self.calls, [False])
                self.assertNotIn(str(self.root), json.dumps(report))

    def test_original_owner_still_fits_reads_back_and_publishes(self):
        bound, engine = self.bound, self.engine
        bound.owner = None
        args = NS(model_dir=bound.ctx.snap, card="910B3", dtype="float16", attention="eager",
                  fp32_norm=False, threads=4)
        tokenizers = NS(Tokenizer=NS(from_file=lambda p: NS(get_vocab=lambda: {"<|endoftext|>": 50257})))
        transformers = NS(WhisperFeatureExtractor=NS(from_pretrained=lambda *a, **k: self.features),
                          WhisperForConditionalGeneration=object)
        with patch.dict(sys.modules, torch=engine.torch, numpy=engine.np, transformers=transformers,
                        tokenizers=tokenizers), patch.object(performance, "fit", self.fit), bound.scope(), \
                patch.object(bound.ctx, "load_model", return_value=engine.model), \
                dhi_teacher.teacher_batches(bound.base) as report:
            bound.initialize(engine, args, lambda card: {"device": "npu"})
            ready = bound.ready(engine, dict(policy="DHI"))
            self.assertIs(bound.values(engine, "fast"), bound.params)
            with self.assertRaisesRegex(ValueError, "wrong native owner"):
                bound.values(NS(), "fast")
        self.assertEqual(report["mode"], "grouped")
        self.assertEqual(ready["calibration_key"], self.prior["calibration_key"])
        fitted = json.loads((bound.run/"performance-calibration.json").read_bytes())
        self.assertEqual(fitted["parameters"], self.stats["parameters"])
        self.assertTrue(ready["native_ready"])
        self.assertEqual(engine.sync.call_count, 2)
        engine.torch.npu.empty_cache.assert_called_once()

    def test_real_fit_observes_each_encoder_pair_once_and_only_masked_decoder_replays(self):
        """Stop at the observation boundary. This test makes no numerical claim."""
        class Hook:
            callback = None

            def register_forward_hook(self, fn):
                self.callback = fn
                return NS(remove=lambda: setattr(self, "callback", None))

            register_forward_pre_hook = register_forward_hook

        class Features(Hidden):
            ndim = 3
            shape = (2, 1500, 1280)
            def detach(self): return self
            def abs(self): return self
            def amax(self, axes): return self
            def cpu(self):
                transfers.append(tuple(self))
                return self

        class Grid(list):
            def __getitem__(self, key): return self
            def __lt__(self, other): return object()
            def to(self, device): return self

        class Moment(Exception):
            """The actual fit first transfers a decoder activation only when valid is set."""

        class Done(Exception):
            """The last masked replay finished."""

        class LocalEncoder(Encoder):
            layers = [NS(fc1=Hook()) for _ in range(32)]
            def forward(self, features, *, return_dict):
                h = Features(features)
                for layer in self.layers[1:31]:
                    layer.fc1.callback(layer, (h,))
                return NS(last_hidden_state=h)

        class LocalDecoder:
            layers = [NS(encoder_attn=NS(q_proj=Hook(), k_proj=Hook(), out_proj=Hook())) for _ in range(32)]
            def __call__(self, input_ids, encoder_hidden_states, use_cache, return_dict, past_key_values=None):
                step = NS(detach=lambda: NS(ndim=3, shape=(len(encoder_hidden_states), 1, 1280),
                                           cpu=Mock(side_effect=Moment)))
                for i in native.LAYERS:
                    attn = self.layers[i].encoder_attn
                    for op in (attn.q_proj, attn.k_proj, attn.out_proj):
                        try:
                            if op is attn.out_proj:
                                op.callback(op, (step,))
                            else:
                                op.callback(op, (), step)
                        except Moment:
                            if use_cache:
                                raise AssertionError("free-running teacher recorded a decoder moment")
                            moments.append(i)
                if use_cache:
                    return teacher(input_ids, encoder_hidden_states, True, past_key_values, return_dict)
                pairs.append(tuple(encoder_hidden_states))
                if len(pairs) == 10:
                    raise Done

        teacher = self.decoder
        transfers, pairs, moments = [], [], []
        encoder, decoder = LocalEncoder([]), LocalDecoder()
        self.engine.model.model = NS(encoder=encoder, decoder=decoder)
        self.engine.torch.tensor = lambda x, **kw: Grid(x)
        self.engine.torch.arange = lambda n: Grid(range(n))
        self.engine.torch.maximum = lambda left, right: right
        with self.bound.scope(), patch.object(self.bound, "owner", self.engine), \
                dhi_teacher.teacher_batches(self.bound.base), self.assertRaises(Done):
            performance.fit(self.engine, self.spec, self.bound.data, "fast")
        expected = [(i, i+1) for i in range(25, 45, 2)]
        self.assertEqual(pairs, expected)
        for pair in expected:
            self.assertEqual(transfers.count(pair), 31)  # 30 FC1 layers and one hidden maximum.
        self.assertEqual(moments, [i for i in native.LAYERS for _ in range(3)]*10)
        self.assertEqual(self.widths, [10, 10])
        self.assertTrue(all(not layer.fc1.callback for layer in encoder.layers))
        self.assertTrue(all(not op.callback for layer in decoder.layers for op in vars(layer.encoder_attn).values()))
        self.assertNotIn("forward", vars(encoder))
        self.assertIs(native._tokens, self.teacher)

    def test_missing_or_unreadable_prior_stays_on_original(self):
        p = self.root / "result.json"
        p.unlink()
        self.assertEqual(self.trial()["reason"], "missing_prior")
        p.write_text("not json")
        self.assertEqual(self.trial()["reason"], "missing_prior")
        self.assertEqual(self.widths, [2]*10)
        self.assertEqual(len(self.encodings), 10)

    def test_foreign_or_unverified_prior_never_generates_proposals(self):
        for key in ("runtime_key", "graph_key", "model_id", "weights_sha256", "inputs", "profile",
                    "tokens", "parameters", "calibration_key"):
            with self.subTest(field=key):
                self.save(prior=dict(self.prior, **{key: "other"}))
                self.assertEqual(self.trial()["mode"], "original")
                self.assertEqual(self.widths, [2]*10)
                self.assertEqual(len(self.encodings), 10)
        for update in (dict(stage="preflight_only"), dict(route="short144"), dict(calibration_overlap_rows=1)):
            with self.subTest(receipt=update):
                self.save(receipt=dict(self.receipt, **update))
                self.assertEqual(self.trial()["reason"], "different_prior")
                self.assertEqual(self.calls, [True])

    def test_shorter_draft_never_publishes_the_fit(self):
        self.fault = "length"
        self.assertEqual(self.trial()["reason"], "token_count_changed")
        self.assertEqual(self.widths, [10, 10]+[2]*10)
        self.assertEqual(self.calls, [False, True])

    def test_same_length_changed_prefix_rejects_the_whole_candidate(self):
        self.fault = "prefix"
        report = self.trial()
        self.assertEqual(report["tokens"], self.stats["tokens"])
        self.assertEqual(report["reason"], "different_calibration")
        self.assertEqual(self.calls, [False, True])
        self.assertEqual(self.widths, [10, 10]+[2]*10)

    def test_failed_feature_check_restores_native_forward_for_retry(self):
        self.fault = "feature"
        self.assertEqual(self.trial()["reason"], "changed_features")
        self.assertEqual(self.calls, [False, True])
        self.assertEqual(len(self.encodings), 15)

    def test_external_hooks_keep_the_original_path(self):
        self.encoder._forward_pre_hooks = {1: True}
        self.assertEqual(self.trial()["reason"], "external_encoder_hooks")
        self.assertEqual(self.calls, [True])

    def test_changed_hidden_or_prompt_never_authorizes_replay(self):
        for self.fault in ("hidden", "prompt"):
            with self.subTest(self.fault):
                self.assertEqual(self.trial()["reason"], "changed_encoder_or_prompt")
                self.assertEqual(self.calls, [False, True])

    def test_unexpected_failure_propagates_and_restores_native_bindings(self):
        original = performance.fit
        for self.fault, error in (("device", RuntimeError), ("native_error", ValueError)):
            with self.subTest(self.fault), self.assertRaises(error):
                self.trial()
            self.assertIsNone(performance.active())
            self.assertIs(performance.fit, original)
            self.assertIs(native._tokens, self.teacher)
            self.assertNotIn("forward", vars(self.encoder))

    def test_no_change_for_explicit_native_options(self):
        self.assertEqual(self.trial(batch=2)["reason"], "not_default_dhi")
        self.assertEqual(len(self.encodings), 10)
        for width in (True, 4., 8, 40):
            with self.assertRaisesRegex(ValueError, "teacher width"), dhi_teacher.teacher_batches(self.bound.base, width):
                self.fail()


if __name__ == "__main__":
    unittest.main()
