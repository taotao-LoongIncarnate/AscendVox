"""Scored SDK cache and fallback contracts. All audio-free, CPU-only fixtures."""
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace as NS
from threading import RLock
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    n=sys.argv.index("--stage")
    ROOT=Path(sys.argv[n+1]).resolve(strict=True)
    del sys.argv[n:n+2]
sys.path.insert(0,str(ROOT/"app"))
import av_paths
sys.path.insert(0,str(ROOT/"app/kit/app/fullserve157"))
from models.whisper.scored_decoder import acceleration, current
from models.whisper.search import TokenLimitError, search
from test_whisper_family import geometry


class ShortLayout(unittest.TestCase):
    def test_sdk_budget_reaches_vector_step(self):
        from models.whisper.vector_decoder import Vector

        class Base:
            def run(self, hs, prompts, *, max_steps=None):
                return max_steps

        step = Vector.step_type(NS(guard=False, observe=None), Base, ())
        self.assertEqual(step().run(None, None, max_steps=257), 257)

    def test_short_graph_is_private_and_opt_in(self):
        from models.whisper.sdk_short import build_plan
        from models.whisper.shape import execution_plan, identity
        from test_whisper_family import card
        g = geometry(384, 4)
        base = execution_plan(card(g, english=True), "910B3", "eager")
        base["eager_frontend"] = "sdk_windows"
        ctx = NS(geom=g, key=base["model_id"], plan=base)
        with self.assertRaisesRegex(ValueError, "npu_layout"):
            build_plan(ctx, None, None, 4)
        base["sdk_npu_layout"] = {"layout": "nd", "format_request": "allow_internal_format=False"}
        before = identity(base)
        plan = build_plan(ctx, None, None, 4)
        self.assertEqual(identity(base), before)
        self.assertEqual((base["context"]["encoder"], plan["context"]["encoder"]), (1500, 288))
        self.assertEqual(plan["short_window"]["method"], "graded_5_2_v1")
        spec = plan["sdk_scored_decoder"]
        self.assertEqual((spec["self_kernel"], spec["cross_kernel"]), ("av_self64", "av_cross288"))
        self.assertEqual(spec["scores"], "sot_silence_and_eos_inclusive")
        self.assertNotIn("decoder_trial", plan)
        with self.assertRaisesRegex(ValueError, "SHA256"):
            build_plan(ctx, None, "0"*64, 4)
        from tempfile import TemporaryDirectory
        from models.whisper.shape import digest, emit
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"profile.json"
            emit(path, dict(schema="whisper-c256-lab-v1", method="position_fit4_v1",
                            model_id=ctx.key, teacher_rows=4, calibration_sha256="b"*64,
                            positions=list(range(206,250)), mass=[29.0]*32+[30.0]*12))
            fitted = build_plan(ctx, path, digest(path), 4)
        self.assertEqual(fitted["sdk_scored_decoder"]["cross_kernel"], "av_cross256")
        self.assertEqual(fitted["cache"]["cross"][-2], 256)
        self.assertNotEqual(plan["graph_key"], fitted["graph_key"])
        self.assertEqual(identity(base), before)


class Scoped(unittest.TestCase):
    def test_tested_runtime_is_from_selected_root(self):
        from models.whisper import scored_decoder as target
        self.assertEqual(av_paths.APP, (ROOT / "app").resolve(strict=True))
        self.assertEqual(Path(target.__file__).resolve(), av_paths.PACKAGES / "models/whisper/scored_decoder.py")

    def setUp(self):
        try:
            import torch
            from transformers import WhisperConfig, WhisperForConditionalGeneration
        except ImportError:
            self.skipTest("optional local torch and transformers")
        torch.manual_seed(37)
        torch.set_num_threads(1)
        cfg=WhisperConfig(d_model=64,encoder_layers=2,decoder_layers=2,
                          encoder_attention_heads=1,decoder_attention_heads=1,
                          encoder_ffn_dim=256,decoder_ffn_dim=256,vocab_size=32,
                          pad_token_id=2,eos_token_id=2,bos_token_id=1,
                          max_target_positions=12,max_source_positions=1500)
        cfg._attn_implementation="eager"
        engine=WhisperForConditionalGeneration(cfg)
        engine.proj_out=torch.nn.Linear(64,32)
        with torch.no_grad():
            engine.proj_out.bias[2]=9
            engine.proj_out.bias[7]=6
        self.o=NS(torch=torch,model=engine.eval().half(),device="cpu",dtype=torch.float16,
                  eos=2,suppress=[0,1,3],first=[2,5],args=NS(),snapshot=dict(model="example"),
                  vocab={"<|startoftranscript|>":1,"<|nocaptions|>":3},sync=lambda:None)
        self.ctx=NS(key="example",cache_key="test",plan=dict(engine="eager",dtype="float16",context=dict(prompt=4)),
                    geom=replace(geometry(64,2),max_target_positions=12),tuning=False,runtime=dict(transformers="4.57.6"))
        self.model=NS(_gate=RLock(),_check=lambda:self.o,_ctx=self.ctx)
        self.opts=NS(no_repeat_ngram_size=0,repetition_penalty=1,beam_size=1,best_of=1,patience=1,
                     max_new_tokens=1,length_penalty=1.)
        self.hs=torch.randn((2,1500,64)).half()

    def call(self, b=2, state=None, defer=False, prompts=None):
        x=self.hs if state is None else state
        if prompts is None:
            prompts=[[1,4,5,6],[1,7,8,9]]
        with self.o.torch.inference_mode():
            return search(self.o,x[:b],prompts[:b],self.opts,self.o.suppress,self.o.first,0.,
                          defer_incomplete=defer)

    def scope(self, *, strict=False, mode="auto", slots=2):
        return acceleration(self.model,mode,slots,4,strict)

    def test_equal_tokens_and_scores_with_final_position_eos(self):
        samples=[(2,self.hs),(1,-self.hs),(2,-self.hs),(2,self.hs)]
        refs=[self.call(n,s) for n,s in samples]
        with self.scope(strict=True) as stats:
            for (n,s), expected in zip(samples,refs,strict=True):
                rows=self.call(n,s)
                for row,ref in zip(rows,expected,strict=True):
                    self.assertEqual(row.tokens,[7])
                    self.assertEqual(ref.tokens,row.tokens)
                    self.assertAlmostEqual(ref.avg_logprob,row.avg_logprob,places=4)
                    self.assertAlmostEqual(ref.no_speech_prob,row.no_speech_prob,places=5)
            self.assertEqual((stats.mode,stats.calls,stats.rows,stats.missing_eos),("static",4,7,0))
            self.assertEqual(stats.widths["2"]["steps"],3)
            self.assertEqual(stats.widths["1"]["prefill_calls"],1)
            self.assertIsNone(current(NS()))
            with ThreadPoolExecutor(1) as pool:
                self.assertIsNone(pool.submit(current,self.o).result())
            with self.assertRaises(ValueError):
                with self.scope():
                    pass
        self.assertIsNone(current(self.o))
        self.assertEqual(vars(self.o.args),{})
        self.assertEqual(refs[0],self.call())
        json.dumps(asdict(stats),allow_nan=False)

    def test_short_graph_fallback_restarts_from_pcm_and_respects_strict(self):
        import numpy as np
        from faster_whisper import WhisperModel
        from models.whisper.scored_decoder import Session
        from models.whisper.sdk_short import ShortMetrics, ShortSession

        class Exhausted(ShortSession):
            # Exercise routing and a real FP16 CPU fallback. No NPU graph is emulated.
            def __init__(self, *args):
                Session.__init__(self, *args)
                self.metrics = ShortMetrics("cpu-test", self.ctx.key)

            def _attempt(self, *args):
                raise TokenLimitError("short budget exhausted")

            release = Session.release

        model = WhisperModel.__new__(WhisperModel)
        model._gate, model._owner, model._ctx, model._closed = RLock(), self.o, self.ctx, False
        model._languages, model.is_multilingual, model.max_length = ("en",), True, 12
        model.calibration, self.ctx.spec = None, {}
        self.o.whisper_prompts = {"en": (1, 4, 5, 6)}
        self.o.np, self.o.gen = np, {}
        self.o.tok = NS(decode=lambda ids, **kw: "word")
        seen = []

        def features(rows, **kwargs):
            seen.append(rows[0])
            return NS(input_features=self.o.torch.zeros(1, 80, 3000))

        self.o.fe, self.o.run_encoder = features, lambda x: self.hs[:1]
        audio = np.arange(16000, dtype=np.int16)

        def transcribe(x):
            rows, _ = model._transcribe(x, language="en", beam_size=1, without_timestamps=True)
            return list(rows)

        with self.assertRaisesRegex(ValueError, "910B3"):
            with model.accelerate_greedy(mode="short-graph"):
                pass
        with acceleration(model, "static", 1, 4, False, factory=Exhausted) as stats:
            self.assertEqual(transcribe(audio)[0].tokens, [7])
            np.testing.assert_array_equal(seen[0], audio.astype(np.float32)/32768)
            self.assertEqual((stats.full_completed, stats.full_errors), (1, 0))
            self.assertEqual(stats.fallbacks, {"missing_eos": 1})
        with acceleration(model, "static", 1, 4, True, factory=Exhausted) as stats:
            with self.assertRaises(TokenLimitError):
                transcribe(audio)
            with self.assertRaisesRegex(ValueError, "duration"):
                transcribe(audio[:-1])
            self.assertEqual(stats.strict_errors, {"duration": 1, "missing_eos": 1})
            self.assertEqual(len(seen), 1)

    def test_full_capacity_and_retry_scope(self):
        t=self.o.torch
        with t.no_grad():
            self.o.model.proj_out.bias[2]=-100
        self.opts.max_new_tokens=8
        with self.scope() as stats:
            self.assertEqual(self.call(defer=True),[None,None])
            with self.assertRaisesRegex(TokenLimitError,"before EOS"):
                self.call()
            self.assertEqual(stats.missing_eos,4)
            self.assertEqual(stats.widths["2"]["steps"],16)
        with t.no_grad():
            self.o.model.proj_out.bias[2]=9
        with self.scope() as stats:
            self.assertEqual([r.tokens for r in self.call()],[[7],[7]])
            self.assertEqual(stats.widths["2"]["steps"],3)

    def test_mutations_are_rejected_before_replay(self):
        from copy import deepcopy
        from unittest.mock import patch
        owner=self.o
        with self.scope():
            self.call()
            with patch.object(owner.model,"proj_out",deepcopy(owner.model.proj_out)):
                with self.assertRaisesRegex(ValueError,"changed owner"):
                    self.call()
            with patch.object(owner,"suppress",owner.suppress+[7]):
                with self.assertRaisesRegex(ValueError,"changed owner"):
                    self.call()
            with owner.torch.no_grad():
                owner.model.proj_out.bias[7]+=1
            with self.assertRaisesRegex(ValueError,"changed owner"):
                self.call()

    def test_nested_hook_fails_without_delivering_corrupt_rows(self):
        def reenter(module, args, output):
            handle.remove()
            self.call(state=-self.hs)
        with self.scope() as stats:
            handle=self.o.model.model.decoder.register_forward_hook(reenter)
            try:
                with self.assertRaisesRegex(ValueError,"cannot be reentered"):
                    self.call()
                self.assertEqual(stats.calls,0)
            finally:
                handle.remove()
        self.assertEqual(self.call()[0].tokens,[7])

    def test_expired_or_thread_copied_context_and_autocast(self):
        from contextvars import copy_context
        import gc,weakref
        def local():
            with self.scope():
                return self.call()[0].tokens
        with self.scope():
            ref=weakref.ref(current(self.o))
            context=copy_context()
            with ThreadPoolExecutor(1) as pool:
                self.assertEqual(pool.submit(context.run,local).result(),[7])
            with self.o.torch.autocast("cpu",dtype=self.o.torch.bfloat16):
                with self.assertRaisesRegex(ValueError,"disable autocast"):
                    self.call()
            self.assertEqual(self.call()[0].tokens,[7])
        gc.collect()
        self.assertIsNone(ref())
        self.assertEqual(context.run(local),[7])

    def test_ineligible_inputs_and_failure_isolation(self):
        with self.assertRaisesRegex(ValueError,"910B3"):
            with self.scope(mode="graph"):
                pass
        with self.scope(slots=1) as stats:
            self.call(1)
            self.call()
            self.opts.no_repeat_ngram_size=2
            self.call()
            self.opts.no_repeat_ngram_size=0
            self.call(prompts=[[1,2],[1,3]])
            self.assertEqual(stats.fallbacks,dict(slot_limit=2,repetition_policy=2,prompt_context=2))
            self.assertEqual(stats.calls,1)
        with self.scope(strict=True):
            self.opts.beam_size=2
            with self.assertRaisesRegex(ValueError,"sampling_or_beam"):
                self.call()
            self.opts.beam_size=1
            self.ctx.cache_key="changed"
            with self.assertRaisesRegex(ValueError,"changed owner"):
                self.call()

    def beams(self, **kwargs):
        from faster_whisper import WhisperModel
        return WhisperModel.accelerate_beam(self.model,**kwargs)

    def test_beam_reorders_only_self_cache_and_never_aliases_children(self):
        from models.whisper.beam_decoder import _reorder
        t=self.o.torch
        layer=NS(keys=t.arange(36).reshape(3,2,3,2),values=t.arange(36,72).reshape(3,2,3,2))
        cross=NS(keys=layer.keys.clone(),values=layer.values.clone())
        store=NS(self_attention_cache=NS(layers=[layer]),cross_attention_cache=NS(layers=[cross]))
        old=[layer.keys.data_ptr(),layer.values.data_ptr()]
        _reorder(store,t.tensor([2,0,2]))
        self.assertEqual(old,[layer.keys.data_ptr(),layer.values.data_ptr()])
        self.assertTrue(t.equal(layer.keys,cross.keys[[2,0,2]]))
        self.assertTrue(t.equal(layer.values,cross.values[[2,0,2]]))
        layer.keys[0].zero_()
        self.assertTrue(t.equal(layer.keys[2],cross.keys[2]))

    def test_beam_matches_dynamic_scores_at_multiple_widths_after_poison(self):
        self.opts.max_new_tokens=6
        self.opts.length_penalty=.75
        self.opts.patience=1.5
        seq=[(5,self.hs),(2,-self.hs),(5,-self.hs),(2,self.hs)]
        refs=[]
        for width,hs in seq:
            self.opts.beam_size=width
            refs.append(self.call(1,hs)[0])
        with self.beams(strict=True) as stats:
            for (width,hs),ref in zip(seq,refs,strict=True):
                self.opts.beam_size=width
                result=self.call(1,hs)[0]
                self.assertEqual(result.tokens,ref.tokens)
                self.assertAlmostEqual(result.avg_logprob,ref.avg_logprob,places=4)
                self.assertEqual(result.no_speech_prob,ref.no_speech_prob)
                slot=current(self.o).slots[width]
                with self.o.torch.inference_mode():
                    for sub in (slot.cache.self_attention_cache,slot.cache.cross_attention_cache):
                        for layer in sub.layers:
                            layer.keys.fill_(float("nan"))
                            layer.values.fill_(float("nan"))
                with self.assertRaisesRegex(ValueError,"active"):
                    with self.scope():
                        pass
            self.assertEqual(stats.calls,stats.rows)
            self.assertEqual((stats.calls,stats.missing_eos,stats.fallbacks),(4,0,{}))
            self.assertEqual(set(stats.widths),{"2","5"})
            for width,proof in stats.widths.items():
                self.assertEqual(proof["batch"],int(width))
                self.assertGreater(proof["reordered_rows"],0)
                self.assertEqual(proof["candidate_reads"],proof["steps"]+2)
        self.assertIsNone(current(self.o))

    def test_beam_padded_rows_and_context_limit(self):
        self.opts.beam_size=5
        self.opts.max_new_tokens=1
        self.o.suppress=[i for i in range(32) if i not in (2,7)]
        ref=self.call(1)
        with self.beams(strict=True) as stats:
            self.assertEqual(self.call(1)[0].tokens,ref[0].tokens)
            self.assertEqual(stats.widths["5"]["padded_rows"],4)
        self.o.suppress.append(2)
        self.opts.max_new_tokens=8
        with self.beams(strict=True) as stats:
            self.assertEqual(self.call(1,defer=True),[None])
            with self.assertRaises(TokenLimitError):
                self.call(1)
            self.assertEqual((stats.missing_eos,stats.widths["5"]["steps"]),(2,16))
            self.assertEqual(stats.widths["5"]["padded_rows"],64)

    def test_beam_fallback_reentrancy_and_storage_checks(self):
        self.opts.max_new_tokens=3
        self.opts.beam_size=2
        with self.beams(max_slots=1) as stats:
            self.call(2)
            self.call(1)
            self.opts.beam_size=3
            self.call(1)
            self.opts.beam_size=1
            self.call(1)
            self.assertEqual(stats.fallbacks,dict(multiple_sources=2,slot_limit=1,sampling_or_greedy=1))
            self.assertEqual(stats.rows,1)
        self.opts.beam_size=2
        with self.beams(strict=True):
            with self.assertRaisesRegex(ValueError,"multiple_sources"):
                self.call(2)
            self.call(1)
            slot=current(self.o).slots[2]
            slot.command=slot.command.clone()
            with self.assertRaisesRegex(ValueError,"graph inputs moved"):
                self.call(1)
            with self.assertRaisesRegex(ValueError,"failed or changed owner"):
                self.call(1)

    def test_beam_nan_and_ineligible_masks(self):
        self.opts.beam_size=3
        self.opts.no_repeat_ngram_size=1
        with self.beams(strict=True):
            with self.assertRaisesRegex(ValueError,"repetition_policy"):
                self.call(1)
            self.opts.no_repeat_ngram_size=0
            with self.assertRaisesRegex(ValueError,"invalid or fully masked"):
                self.call(1,self.hs*float("nan"))
        self.assertIsNone(current(self.o))

    def test_nonfinite_score_poisons_only_current_session(self):
        with self.scope():
            with self.assertRaisesRegex(ValueError,"invalid or fully masked"):
                self.call(state=self.hs * float("nan"))
            with self.assertRaisesRegex(ValueError,"failed or changed owner"):
                self.call()
        with self.scope():
            self.assertEqual(self.call()[0].tokens,[7])


if __name__=="__main__":
    unittest.main(verbosity=2)
