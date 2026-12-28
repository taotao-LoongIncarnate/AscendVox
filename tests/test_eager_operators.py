"""Independent operator receipts checked against physical tails and per-row tokens."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"tools"),str(ROOT),str(ROOT/"app")]
from whisper_eval import eager, operators
from test_whisper_family import card, geometry
from models.whisper.shape import execution_plan,identity
from models.whisper.batches import bind_width
from models.whisper.greedy import bind_interval
from models.whisper.encoder_attention import bind as encoder
from models.whisper.fixed_decoder import bind as decoder


class Operators(unittest.TestCase):
    def setUp(self):
        self.plan=dict(origin=dict(prompts=dict(en=[3,4])),decoding=dict(max_new_tokens=12))
        self.batches,self.steps=Counter(),Counter()
        clips=[dict(samples=s) for s in (1000,7000,2000,6000)]
        rows=[dict(tokens=[7]*n,error=None) for n in (1,7,3,2)]
        for _ in range(2):
            eager.order_work(clips,rows,3,"compact",4,12,by_width=(self.batches,self.steps))
        self.assertEqual(self.batches,{"3":2,"1":2})
        self.assertEqual(self.steps,{"3":14,"1":6})
        shape=operators.expected(self.plan,"packed","graph",hidden=384,layers=4,depth=4)
        slots={}
        for key,n in self.batches.items():
            k=self.steps[key]
            slots[key]=dict(capture_ms=3.0,kv_bytes=int(key)*4*384*4*(1500+14),
                            live=dict(captures=1,prefill_calls=n,replays=k,steps=k),
                            warmup=dict(captures=0,prefill_calls=0,replays=0,steps=0))
        owner=dict(operator_shape=shape,device="npu",loaded=dict(encoder_layers=4,decoder_layers=4),
                   physical_widths={"3":2,"1":2},decoder_work=dict(decoder_steps=24),
                   fixed_decoder=dict(failed=False,mode="graph",slots=slots),
                   encoder_work=dict(kernel="torch_npu.npu_fused_infer_attention_score",mode="packed",
                                     layers=4,packed_bytes=3548160,batches={"3":2,"1":2},calls=16,physical_rows=8))
        self.data=dict(invocation=dict(encoder_attention="packed",decoder_mode="graph"),evidence=owner)

    def test_fusion_attention_is_not_an_infer_attention_receipt(self):
        proof = self.data["evidence"]
        self.data["invocation"]["encoder_attention"] = "flash"
        proof["encoder_work"].update(mode="flash", packed_bytes=0, kernel="torch_npu.npu_fusion_attention")
        proof["operator_shape"]["packed_bytes"] = 0
        operators.check(self.plan, self.data, self.batches, self.steps)
        proof["encoder_work"]["kernel"] = "torch_npu.npu_fused_infer_attention_score"
        with self.assertRaises(ValueError):
            operators.check(self.plan, self.data, self.batches, self.steps)
        proof["device"] = "cpu"
        with self.assertRaisesRegex(ValueError,"measured NPU"):
            operators.check(self.plan, self.data, self.batches, self.steps)

    def test_encoder_graph_verifies_both_probes_and_each_physical_replay(self):
        data = self.data
        data["invocation"]["encoder_attention"] = "packed-graph"
        counts = data["evidence"]["encoder_work"]
        counts["mode"] = "packed-graph"
        with self.assertRaises(ValueError):
            operators.check(self.plan,data,self.batches,self.steps)
        counts["graph"] = dict(captures={"1":1,"3":1},checks={"1":2,"3":2},replays={"1":2,"3":2})
        with self.assertRaises(ValueError):
            operators.check(self.plan,data,self.batches,self.steps)
        counts["format_request"] = "allow_internal_format=False"
        operators.check(self.plan,data,self.batches,self.steps)
        for key in ("captures","checks","replays"):
            both = counts["graph"][key]
            both["1"] += 1
            both["3"] -= 1
            with self.assertRaisesRegex(ValueError,"encoder execution"):
                operators.check(self.plan,data,self.batches,self.steps)
            both["1"] -= 1
            both["3"] += 1

    def test_layout_only_requires_the_request_and_rejects_graph_receipts(self):
        data = self.data
        counts = data["evidence"]["encoder_work"]
        counts["mode"] = data["invocation"]["encoder_attention"] = "packed-nd"
        with self.assertRaisesRegex(ValueError,"encoder execution"):
            operators.check(self.plan,data,self.batches,self.steps)
        counts["format_request"] = "allow_internal_format=False"
        operators.check(self.plan,data,self.batches,self.steps)
        counts["graph"] = {}
        with self.assertRaisesRegex(ValueError,"encoder execution"):
            operators.check(self.plan,data,self.batches,self.steps)

    def test_prefix_checks_and_replays_per_slot(self):
        owner=self.data["evidence"]["fixed_decoder"]
        owner["mode"]=self.data["invocation"]["decoder_mode"]="prefill-graph"
        with self.assertRaises(ValueError):
            operators.check(self.plan,self.data,self.batches,self.steps)
        for slot in owner["slots"].values():
            slot["live"].update(prefix_captures=1,prefix_replays=2,prefix_checks=1)
            slot["warmup"].update(prefix_captures=0,prefix_replays=0,prefix_checks=0)
        operators.check(self.plan,self.data,self.batches,self.steps)
        for field in ("prefix_captures","prefix_replays","prefix_checks"):
            broken=deepcopy(self.data)
            slots=broken["evidence"]["fixed_decoder"]["slots"]
            slots["1"]["live"][field]+=1
            slots["3"]["live"][field]-=1
            with self.subTest(field=field),self.assertRaises(ValueError):
                operators.check(self.plan,broken,self.batches,self.steps)

    def test_incremental_attention_name_and_each_layer_dispatch(self):
        owner=self.data["evidence"]["fixed_decoder"]
        owner["mode"]=self.data["invocation"]["decoder_mode"]="cross-graph"
        for slot in owner["slots"].values():
            slot["live"].update(prefix_captures=1,prefix_replays=2,prefix_checks=1,cross_dispatches=16)
            slot["warmup"].update(prefix_captures=0,prefix_replays=0,prefix_checks=0,cross_dispatches=0)
        for kernel in (None,"torch_npu.npu_fused_infer_attention_score"):
            owner["cross_kernel"]=kernel
            with self.assertRaisesRegex(ValueError,"cross attention kernel"):
                operators.check(self.plan,self.data,self.batches,self.steps)
        owner["cross_kernel"]="torch_npu.npu_incre_flash_attention"
        operators.check(self.plan,self.data,self.batches,self.steps)
        owner["slots"]["1"]["live"]["cross_dispatches"]+=1
        owner["slots"]["3"]["live"]["cross_dispatches"]-=1
        with self.assertRaisesRegex(ValueError,"decoder prefill"):
            operators.check(self.plan,self.data,self.batches,self.steps)

    def test_explicit_step_reconstructs_projection_mask_and_each_dispatch(self):
        owner=self.data["evidence"]["fixed_decoder"]
        self.data["invocation"]["decoder_mode"]="step-graph"
        owner.update(mode="step-graph",self_mask="bnsd_bool_future_mask",self_projection_bytes=6*384*385*4,
                     self_kernel="torch_npu.npu_incre_flash_attention",
                     cross_kernel="torch_npu.npu_incre_flash_attention")
        for slot in owner["slots"].values():
            slot["live"].update(prefix_captures=1,prefix_replays=2,prefix_checks=1,
                                cross_dispatches=16,self_dispatches=16)
            slot["warmup"].update(prefix_captures=0,prefix_replays=0,prefix_checks=0,
                                  cross_dispatches=0,self_dispatches=0)
        operators.check(self.plan,self.data,self.batches,self.steps)
        for k in ("self_kernel","cross_kernel","self_projection_bytes","self_mask"):
            item=owner.pop(k)
            with self.assertRaises(ValueError):
                operators.check(self.plan,self.data,self.batches,self.steps)
            owner[k]=item
        copy=deepcopy(self.data)
        mask=copy["evidence"]["fixed_decoder"]
        copy["invocation"]["decoder_mode"]=mask["mode"]="mask-graph"
        mask["token_mask"]="bool_masked_fill_argmax"
        for slot in mask["slots"].values():
            slot["live"]["mask_dispatches"]=4
            slot["warmup"]["mask_dispatches"]=0
        operators.check(self.plan,copy,self.batches,self.steps)
        mask["token_mask"]="index_fill"
        with self.assertRaises(ValueError):
            operators.check(self.plan,copy,self.batches,self.steps)
        mask["token_mask"]="bool_masked_fill_argmax"
        mask["slots"]["1"]["live"]["mask_dispatches"]+=1
        mask["slots"]["3"]["live"]["mask_dispatches"]-=1
        with self.assertRaises(ValueError):
            operators.check(self.plan,copy,self.batches,self.steps)
        owner["slots"]["1"]["live"]["self_dispatches"]+=1
        owner["slots"]["3"]["live"]["self_dispatches"]-=1
        with self.assertRaisesRegex(ValueError,"decoder prefill"):
            operators.check(self.plan,self.data,self.batches,self.steps)

    def test_short_dft_work_counts_the_unpadded_tail(self):
        clips = [dict(samples=n) for n in (32000, 64000, 40000, 56000)]
        rows = [{} for _ in clips]
        for short, frames, compact in ((False, 3000, 0), (True, 448, 4)):
            work = eager.order_work(clips, rows, 3, "npu-dft", None, 12, short_dft=short)
            self.assertEqual(work["frontend"], dict(mode="npu-dft", rows=4, computed_frames=4*frames,
                                                     compact_rows=compact, prepared_rows=0))
        with self.assertRaisesRegex(ValueError, "short DFT"):
            eager.order_work(clips, rows, 3, "compact-stft", None, 12, short_dft=True)

    def test_vector_graph_full_and_short_physical_receipts(self):
        self.plan.update(clips=[dict(samples=n) for n in (32000, 64000, 40000, 56000)],
                         decoding=dict(max_new_tokens=14))
        for mode, frames, kernel, cross in (
            ("fused-graph", 1500, "torch_npu.npu_fused_infer_attention_score", "torch_npu.npu_incre_flash_attention"),
            ("short-graph", 288, "torch_npu.npu_fusion_attention", "av_cross288"),
            ("short-graph", 256, "torch_npu.npu_fusion_attention", "av_cross256"),
        ):
            data = deepcopy(self.data)
            data["invocation"].update(encoder_attention=mode, decoder_mode="vector-graph")
            proof = data["evidence"]
            if frames == 256:
                data["invocation"].update(short_profile_sha256="b"*64, short_frames=256)
                proof["short_profile_sha256"] = "b"*64
            per_row = 4 * 384 * 4 * (frames + 16)
            proof["operator_shape"].update(packed_bytes=0, kv_bytes_per_row=per_row)
            proof["encoder_work"].update(mode=mode, kernel=kernel, packed_bytes=0,
                format_request="allow_internal_format=False",
                graph=dict(captures={"1":1,"3":1},checks={"1":2,"3":2},replays={"1":2,"3":2}))
            fixed = proof["fixed_decoder"]
            fixed.update(mode="vector-graph", cross_kernel=cross, self_kernel="av_self64",
                         self_mask="one_position_prefix_only", self_projection_bytes=6*384*385*4,
                         token_mask="bool_masked_fill_argmax")
            for k, slot in fixed["slots"].items():
                slot["kv_bytes"] = int(k) * per_row
                slot["live"].update(prefix_captures=1, prefix_replays=2, prefix_checks=1,
                                    cross_dispatches=16, self_dispatches=16, mask_dispatches=4)
                slot["warmup"] = dict.fromkeys(slot["live"], 0)
            operators.check(self.plan, data, self.batches, self.steps)
            if frames == 256:
                wrong = deepcopy(data)
                wrong["invocation"]["short_profile_sha256"] = "a"*64
                with self.assertRaisesRegex(ValueError, "C256 profile"):
                    operators.check(self.plan, wrong, self.batches, self.steps)
            fixed["cross_kernel"] = "av_cross288" if frames!=288 else "av_cross256"
            with self.assertRaisesRegex(ValueError, "cross attention kernel"):
                operators.check(self.plan, data, self.batches, self.steps)
        for count in (15999, 64001):
            self.plan["clips"][0]["samples"] = count
            with self.assertRaisesRegex(ValueError, "1 to 4"):
                operators.expected(self.plan, "short-graph", "vector-graph", hidden=384, layers=4, depth=4)
        with self.assertRaisesRegex(ValueError, "requires vector-graph"):
            operators.expected(self.plan, "short-graph", "mask-graph", hidden=384, layers=4, depth=4)

    def test_reject_equal_totals_but_wrong_slots(self):
        operators.check(self.plan,self.data,self.batches,self.steps)
        for key in ("replays","steps","prefill_calls","captures"):
            broken=deepcopy(self.data)
            slots=broken["evidence"]["fixed_decoder"]["slots"]
            slots["3"]["live"][key]-=1
            slots["1"]["live"][key]+=1
            with self.subTest(key=key),self.assertRaises(ValueError):
                operators.check(self.plan,broken,self.batches,self.steps)

    def test_foreign_width_or_missing_evidence(self):
        for key in ("operator_shape","fixed_decoder","encoder_work"):
            broken=deepcopy(self.data)
            del broken["evidence"][key]
            with self.subTest(key=key),self.assertRaises(ValueError):
                operators.check(self.plan,broken,self.batches,self.steps)
        for key in ("batches","kernel","packed_bytes","physical_rows"):
            broken=deepcopy(self.data)
            broken["evidence"]["encoder_work"][key]=None
            with self.subTest(key=key),self.assertRaises(ValueError):
                operators.check(self.plan,broken,self.batches,self.steps)
        with self.assertRaises(ValueError):
            operators.check(self.plan,dict(self.data,invocation={}),self.batches,self.steps)
        operators.check(self.plan,dict(evidence={}),self.batches,self.steps)

    def test_diagnostic_precision_requires_explicit_hf32_receipt(self):
        from whisper_eval.placement import validate
        base=dict(device="npu",compute_type="float32",arithmetic="fp16_storage_float32_compute",
                  host=dict(device="npu",card="910B3",name="910B3",torch_npu="2.9",total_bytes=1))
        validate(dict(base,runtime=dict(npu_hf32=dict(matmul=False,conv=False))))
        for flags in (None,{},dict(matmul=False),dict(matmul=False,conv=0),dict(matmul=True,conv=False)):
            with self.subTest(flags=flags),self.assertRaisesRegex(ValueError,"HF32"):
                validate(dict(base,runtime=dict(npu_hf32=flags)))

    def test_graph_request_reconstructed_from_registration(self):
        g=geometry(384,4)
        c=card(g)
        plan=execution_plan(c,"910B3","eager")
        encoder(plan,g,"fused")
        bind_width(plan,8,8)
        decoder(plan,"graph")
        bind_interval(plan,4)
        plan.update(threads=4,eager_frontend="compact",encoder_attention=plan["encoder_trial"]["kernel"],
                    decoder_attention="eager")
        plan["graph_key"]=identity({k:v for k,v in plan.items() if k!="graph_key"})
        meta=dict(execution_plan=plan,batch_decision=dict(reason="explicit_width"))
        def recover(**kw):
            return eager.reconstruct(c,meta,8,"npu",frontend="compact",interval=4,**kw)
        self.assertEqual(recover(encoder="fused",decoder="graph"),8)
        for wrong in (dict(encoder="packed",decoder="graph"),dict(encoder="fused"),dict(decoder="graph"),{}):
            with self.subTest(wrong=wrong),self.assertRaises(ValueError):
                recover(**wrong)


if __name__=="__main__":
    unittest.main(verbosity=2)
