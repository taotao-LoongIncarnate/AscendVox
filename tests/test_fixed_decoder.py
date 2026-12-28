"""CPU contracts, real HF cache replacement, prefill reset and step equivalence."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    n = sys.argv.index("--stage")
    ROOT = Path(sys.argv[n+1]).resolve(strict=True)
    del sys.argv[n:n+2]
sys.path.insert(0,str(ROOT/"app"))
import av_paths
sys.path.insert(0,str(ROOT/"app/kit/app/fullserve157"))
from test_whisper_family import card,geometry
from core.graph import Slots
import model_runtime
from models.whisper.batches import bind_width
from models.whisper.fixed_decoder import bind, claim, install, validate_work
from models.whisper import cross_attention, incremental
from models.whisper.greedy import bind_interval, DecoderWork
from models.whisper.shape import execution_plan


def planned(g,device="cpu",mode="static",width=2):
    plan=execution_plan(card(g),device,"eager")
    bind_width(plan,width,width)
    bind_interval(plan,2)
    bind(plan,mode)
    return model_runtime.bind_eager_options(plan,threads=1)


class Contracts(unittest.TestCase):
    def test_tested_runtime_is_from_selected_root(self):
        from models.whisper import fixed_decoder as target
        self.assertEqual(av_paths.APP, (ROOT / "app").resolve(strict=True))
        self.assertEqual(Path(target.__file__).resolve(), av_paths.PACKAGES / "models/whisper/fixed_decoder.py")

    def test_vector_geometry_in_full_and_short_graphs(self):
        from models.whisper import short_window, encoder_attention
        g=geometry(768,12,4)
        keys=set()
        for mode,n,kernel in [("fused-graph",1500,cross_attention.KERNEL),("short-graph",288,"av_cross288")]:
            plan=execution_plan(card(g),"910B3","eager")
            if n==288:
                short_window.bind(plan)
            encoder_attention.bind(plan,g,mode)
            bind_width(plan,8,8)
            bind(plan,"vector-graph")
            spec=plan["decoder_trial"]
            keys.add(plan["graph_key"])
            self.assertEqual(spec["kv_bytes_per_row"],4*768*4*(n+260))
            self.assertEqual(spec["self_kernel"],"av_self64")
            self.assertEqual(spec["cross_kernel"],kernel)
            self.assertEqual(plan["graphs"]["encoder_output"],[8,n,768])
            self.assertEqual(plan["cache"]["cross"],[4,2,8,12,n,64])
        self.assertEqual(len(keys),2)
        with self.assertRaises(ValueError):
            bind(plan,"mask-graph")
        for count in (16000,32000,64000):
            short_window.check_samples(count)
        with self.assertRaises(ValueError):
            short_window.check_samples(64001)

    def test_short_periodic_suffix_requires_long_uninterrupted_cycles(self):
        from models.whisper.vector_decoder import repeating_next
        from models.whisper import short_window
        self.assertIsNone(repeating_next([7]*19))
        self.assertIsNone(repeating_next(list(range(15))+[3]*7))
        self.assertIsNone(repeating_next([3,4,5]*3+list(range(11))))
        self.assertEqual(repeating_next([2]*20),2)
        self.assertEqual(repeating_next(list(range(10))+[7,8,9]*4),7)
        self.assertEqual(repeating_next(list(range(8))*4),0)
        plain=execution_plan(card(geometry(768,12,4)),"910B3","eager")
        guarded=deepcopy(plain)
        short_window.bind(plain)
        short_window.bind(guarded,repeat_guard=True)
        self.assertNotEqual(plain["graph_key"],guarded["graph_key"])
        guarded["short_repeat_guard"]="unknown"
        with self.assertRaisesRegex(ValueError,"repetition"):
            short_window.check_short_window(guarded)

    def test_short_position_contract_and_cache_identity(self):
        from tempfile import TemporaryDirectory
        from models.whisper import short_window as sw
        from models.whisper.shape import digest, emit
        g=geometry(768,12,4)
        base=execution_plan(card(g),"910B3","eager")
        ix,mass=zip(*sw.graded_positions())
        self.assertEqual((len(ix), sum(mass),min(mass),max(mass)),(76,1288,1,40))
        self.assertEqual(sum(k>=1160 for k in ix),28)
        profile=dict(schema="whisper-c288-v1",method=sw.FITTED,model_id=base["model_id"],
                     teacher_rows=4,calibration_sha256="a"*64,positions=[206+k for k in ix],mass=list(map(float,mass)))
        keys=set()
        for spec in (None,sw.GRADED,profile):
            plan=deepcopy(base)
            sw.bind(plan,spec)
            sw.check_short_window(plan)
            keys.add(plan["graph_key"])
        self.assertEqual(len(keys),3)
        with TemporaryDirectory() as d:
            file=Path(d)/"fitted.json"
            emit(file,profile)
            pin=digest(file)
            self.assertEqual(sw.load_profile(file,pin,base["model_id"]),profile)
            self.assertEqual(plan["short_window"]["profile_sha256"],pin)
            for given,model in (("x"*64,base["model_id"]),(pin,"another model")):
                with self.assertRaises(ValueError):
                    sw.load_profile(file,given,model)
        profile["positions"][1]=profile["positions"][0]
        with self.assertRaises(ValueError):
            sw.check_short_window(plan)

    def test_device_and_capacity(self):
        for hidden,depth in ((384,4),(512,6),(768,12),(1024,24),(1280,32)):
            g=geometry(hidden,depth,2)
            p=planned(g,"910B3","graph",8)
            self.assertEqual(p["decoder_trial"]["kv_bytes_per_row"],4*hidden*2*(1500+260))
            self.assertEqual(p["graphs"]["incremental_rows"],list(range(1,9)))
            self.assertNotEqual(p["graph_key"],planned(g,"910B3","static",8)["graph_key"])
            self.assertNotEqual(p["graph_key"],planned(g,"910B3","prefill-graph",8)["graph_key"])
            cross=planned(g,"910B3","cross-graph",8)
            self.assertNotEqual(cross["graph_key"],planned(g,"910B3","prefill-graph",8)["graph_key"])
            self.assertEqual(cross["decoder_trial"]["cross_kernel"],"torch_npu.npu_incre_flash_attention")
            fast=planned(g,"910B3","step-graph",8)
            masked=planned(g,"910B3","mask-graph",8)
            self.assertNotEqual(masked["graph_key"],fast["graph_key"])
            self.assertNotIn("token_mask",fast["decoder_trial"])
            self.assertEqual(masked["decoder_trial"]["token_mask"],"bool_masked_fill_argmax")
            with self.assertRaises(ValueError):
                planned(g,"cpu","mask-graph")
            self.assertNotEqual(fast["graph_key"],cross["graph_key"])
            self.assertEqual(fast["decoder_trial"]["self_projection_bytes"],12*hidden*(hidden+1))
            self.assertEqual(fast["decoder_trial"]["self_mask"],"bnsd_bool_future_mask")
            with self.assertRaises(ValueError):
                planned(g,"cpu","step-graph")
            with self.assertRaises(ValueError):
                planned(g,"cpu","cross-graph")
            with self.assertRaises(ValueError):
                planned(g,"cpu","prefill-graph")
            self.assertNotEqual(p["graph_key"],planned(g,"910B3","graph",7)["graph_key"])
            with self.assertRaises(ValueError):
                planned(g,"cpu","graph")
            with self.assertRaises(ValueError):
                planned(g,mode="unknown")
            with self.assertRaises(ValueError):
                planned(replace(g,decoder_attention_heads=g.decoder_attention_heads*2))

    def test_receipts_include_startup_but_exclude_it_from_scored_work(self):
        plan=planned(geometry(384,4),"910B3","graph")
        warm=dict(prefill_calls=1,steps=3,captures=1,replays=3)
        live=dict(prefill_calls=2,steps=8,captures=0,replays=8)
        slots={str(i):dict(warmup=warm.copy(),live=live.copy(),capture_ms=1.2,
                           kv_bytes=plan["decoder_trial"]["kv_bytes_per_row"]*i) for i in (1,2)}
        info=dict(fixed_decoder=dict(slots=slots,failed=False,mode="graph"),calls=6,
                  warmup=dict(physical_widths={"1":1,"2":1}),physical_widths={"1":2,"2":2},
                  decoder_work=dict(decoder_steps=20,batches=4,rows=6))
        validate_work(plan,info)
        for phase in ("live","warmup"):
            for field in live:
                modified=deepcopy(info)
                modified["fixed_decoder"]["slots"]["2"][phase][field] += 1
                with self.subTest(phase=phase,field=field), self.assertRaises(ValueError):
                    validate_work(plan,modified)
        broken=deepcopy(info)
        del broken["fixed_decoder"]["slots"]["1"]
        with self.assertRaises(ValueError):
            validate_work(plan,broken)
        with self.assertRaises(ValueError):
            validate_work({},info)
        prefix=planned(geometry(384,4),"910B3","prefill-graph")
        info["fixed_decoder"]["mode"]="prefill-graph"
        with self.assertRaises(ValueError):
            validate_work(prefix,info)
        for row in slots.values():
            row["warmup"].update(prefix_captures=1,prefix_replays=1,prefix_checks=1)
            row["live"].update(prefix_captures=0,prefix_replays=2,prefix_checks=0)
        validate_work(prefix,info)
        for phase in ("warmup","live"):
            for field in ("prefix_captures","prefix_replays","prefix_checks"):
                broken=deepcopy(info)
                broken["fixed_decoder"]["slots"]["2"][phase][field]=True
                with self.subTest(phase=phase,field=field),self.assertRaises(ValueError):
                    validate_work(prefix,broken)


        plan=planned(geometry(384,4),"910B3","cross-graph")
        proof=info["fixed_decoder"]
        proof.update(mode="cross-graph",cross_kernel="torch_npu.npu_incre_flash_attention")
        for row in slots.values():
            row["warmup"].update(cross_dispatches=16)
            row["live"].update(cross_dispatches=0)
        validate_work(plan,info)
        for phase in ("warmup","live"):
            for value in (False,1,15):
                broken=deepcopy(info)
                broken["fixed_decoder"]["slots"]["1"][phase]["cross_dispatches"]=value
                with self.assertRaises(ValueError):
                    validate_work(plan,broken)
        proof["cross_kernel"]="other"
        with self.assertRaises(ValueError):
            validate_work(plan,info)

        proof.update(mode="step-graph",cross_kernel=cross_attention.KERNEL,
                     self_kernel=incremental.KERNEL,self_mask=incremental.LAYOUT,
                     self_projection_bytes=6*384*385*4)
        for row in slots.values():
            row["warmup"].update(self_dispatches=16)
            row["live"].update(self_dispatches=0)
        plan=planned(geometry(384,4),"910B3","step-graph")
        validate_work(plan,info)
        for k in ("self_kernel","self_mask","self_projection_bytes","cross_kernel"):
            broken=deepcopy(info)
            del broken["fixed_decoder"][k]
            with self.assertRaises(ValueError):
                validate_work(plan,broken)
        for k,n in (("warmup",15),("live",False)):
            broken=deepcopy(info)
            broken["fixed_decoder"]["slots"]["2"][k]["self_dispatches"]=n
            with self.assertRaises(ValueError):
                validate_work(plan,broken)

        proof.update(mode="mask-graph",token_mask="bool_masked_fill_argmax")
        masked=planned(geometry(384,4),"910B3","mask-graph")
        with self.assertRaises(ValueError):
            validate_work(masked,info)
        for row in slots.values():
            row["warmup"].update(mask_dispatches=4)
            row["live"].update(mask_dispatches=0)
        validate_work(masked,info)
        for key in ("warmup","live"):
            for wrong in (True, 1, 3, 16):
                broken=deepcopy(info)
                broken["fixed_decoder"]["slots"]["2"][key]["mask_dispatches"]=wrong
                with self.assertRaises(ValueError):
                    validate_work(masked,broken)
        proof["token_mask"]="index_fill"
        with self.assertRaises(ValueError):
            validate_work(masked,info)

    def test_self_overrides_always_restore(self):
        modules=[NS(layer_idx=i) for i in range(2)]
        decoder=NS(layers=[NS(self_attn=m) for m in modules])
        model=NS(model=NS(decoder=decoder),training=False)
        slot=NS(device=NS(type="npu"),engine=NS(model=model),stats={},
                t=NS(is_inference_mode_enabled=lambda:True),cache=NS(self_attention_cache=decoder),
                addresses=lambda:(11,12),kv_ptrs=(11,12))
        with patch.dict(sys.modules,{"torch_npu":NS(npu_incre_flash_attention=None)}):
            with self.assertRaisesRegex(RuntimeError,"deliberate"):
                with incremental.capture(slot,(None,None)):
                    self.assertTrue(all(m.forward.__self__ is m for m in modules))
                    raise RuntimeError("deliberate")
            self.assertFalse(any(hasattr(m,"forward") for m in modules))
            with self.assertRaisesRegex(ValueError,"three warmups"):
                with incremental.capture(slot,(None,None)):
                    pass
            self.assertFalse(any(hasattr(m,"forward") for m in modules))
            self.assertEqual(slot.stats,{})
            modules[1].forward="foreign"
            with self.assertRaisesRegex(ValueError,"modified"):
                with incremental.capture(slot,(None,None)):
                    self.fail("foreign module")
            self.assertFalse(hasattr(modules[0],"forward"))
            self.assertEqual(modules[1].forward,"foreign")

    def test_cross_overrides_do_not_escape_failed_capture(self):
        modules=[NS(layer_idx=i) for i in range(2)]
        decoder=NS(layers=[NS(encoder_attn=m) for m in modules])
        model=NS(model=NS(decoder=decoder),training=False)
        slot=NS(device=NS(type="npu"),engine=NS(model=model),stats={},
                t=NS(is_inference_mode_enabled=lambda:True),cache=NS(cross_attention_cache=decoder),
                addresses=lambda:(11,12),kv_ptrs=(11,12))
        with patch.dict(sys.modules,{"torch_npu":NS(npu_incre_flash_attention=None)}):
            with self.assertRaisesRegex(RuntimeError,"deliberate"):
                with cross_attention.capture(slot):
                    self.assertTrue(all(m.forward.__self__ is m for m in modules))
                    raise RuntimeError("deliberate")
            self.assertFalse(any(hasattr(m,"forward") for m in modules))
            with self.assertRaisesRegex(ValueError,"three warmups"):
                with cross_attention.capture(slot):
                    pass
            self.assertFalse(any(hasattr(m,"forward") for m in modules))
            self.assertEqual(slot.stats,{})
            modules[1].forward="foreign"
            with self.assertRaisesRegex(ValueError,"modified"):
                with cross_attention.capture(slot):
                    self.fail("unexpected capture")
            self.assertEqual(modules[1].forward,"foreign")
            self.assertFalse(hasattr(modules[0],"forward"))


class Torch(unittest.TestCase):
    def test_repeat_guard_masks_one_row_for_one_step_and_preserves_unfinished_rows(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional CPU PyTorch")
        from models.whisper.vector_decoder import guarded_run
        slot=NS(a=NS(max_tokens=32,decoder_mode="graph",check_every=4),p=4,
                token_mask=torch.zeros((3,10),dtype=torch.bool),stats=dict(repeat_checks=0,
                repeat_masks=0,repeat_rows=0,steps=0,replays=0),engine=NS(eos=1),
                tokens=torch.zeros((36,3),dtype=torch.long),done=torch.zeros(3,dtype=torch.bool))
        slot.token_mask[:,9]=True
        original=slot.token_mask.clone()
        def prefill(hs,prompts):
            slot.n=1
            slot.done.zero_()
            slot.tokens[3]=torch.tensor([5,5,3])
        def replay():
            t=slot.n
            self.assertTrue(torch.equal(slot.token_mask[1:],original[1:]))
            row0=1 if slot.token_mask[0,5] or slot.done[0] else 5
            row1=1 if t>=3 else 5
            row2=2+((t*t+3*t)%7 if t%3 else 2)
            if slot.token_mask[2,row2]: row2=8
            nxt=torch.tensor([row0,row1,row2])
            slot.done.logical_or_(nxt==1)
            slot.tokens[3+t]=nxt
            slot.n+=1
        slot.prefill=prefill
        slot.graph=NS(replay=replay)
        for i in (1,2):
            a,b,c=guarded_run(slot,None,None)
            self.assertEqual(a,([5]*20,True))
            self.assertEqual(b,([5]*3,True))
            self.assertFalse(c[1])
            self.assertEqual(len(c[0]),32)
            self.assertTrue(torch.equal(slot.token_mask,original))
            self.assertEqual(slot.stats["repeat_rows"],i)
            self.assertEqual(slot.stats["steps"],31*i)

    def test_eos_snapshot_uses_only_written_steps_and_preserves_final_tokens(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional CPU PyTorch")
        from models.whisper.vector_decoder import guarded_run
        for k in (2,4):
            for last in (8,11):
                slot=NS(a=NS(max_tokens=32,decoder_mode="graph",check_every=k),p=3,
                    token_mask=torch.zeros((2,12),dtype=torch.bool),stats=dict(steps=0,replays=0),
                    engine=NS(eos=1),tokens=torch.ones((36,2),dtype=torch.long),done=torch.zeros(2,dtype=torch.bool))
                def prefill(*_):
                    slot.n=1
                    slot.tokens[2]=torch.tensor([4,5])
                def replay():
                    nxt=torch.tensor([1 if slot.n>=4 else 4,1 if slot.n>=last-1 else 5])
                    slot.done.logical_or_(nxt==1)
                    slot.tokens[2+slot.n]=nxt
                    slot.n+=1
                slot.prefill=prefill
                slot.graph=NS(replay=replay)
                seen=[]
                rows=guarded_run(slot,None,[[8]*3]*2,guard=False,observe=lambda s,p,e:seen.append(s))
                self.assertEqual(rows,[([4]*4,True),([5]*(last-1),True)])
                self.assertEqual(len(seen),int(last>8))
                if seen:
                    self.assertEqual(seen[0][1],(5,)*8)
                    self.assertEqual(seen[0][0].index(1),4)

    def test_boolean_vocabulary_mask_retains_first_token_ties_and_eos_rows(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional CPU PyTorch")
        from models.whisper.fixed_decoder import step_type
        original=step_type()
        masked=step_type(capture_prefix=True, incremental_cross=True, packed=(), token_mask=True)
        for width,vocab in ((1,31),(8,51865),(3,51200)):
            for ids in ([],[5,6,1,vocab-1]):
                def prepare(cls):
                    slot=object.__new__(cls)
                    slot.b,slot.device,slot.t=width,torch.device("cpu"),torch
                    slot.suppress=torch.tensor(ids,dtype=torch.long)
                    slot.first=torch.tensor([8,9],dtype=torch.long)
                    slot.input=torch.zeros((width,1),dtype=torch.long)
                    slot.eos=torch.tensor(2,dtype=torch.long)
                    slot.done=torch.zeros(width,dtype=torch.bool)
                    slot.done[1::3]=True
                    slot.stats={"mask_dispatches":0}
                    slot.token_mask=torch.zeros((1,vocab),dtype=torch.bool)
                    slot.token_mask.index_fill_(1,slot.suppress,True)
                    return slot
                ref,trial=prepare(original),prepare(masked)
                scores=torch.zeros((width,vocab),dtype=torch.float16)
                scores[:,[3,4]]=6
                scores[:,[8,9]]=7
                scores[:,5]=8
                scores[2::3,2]=10
                for first in (True,False,False):
                    a,b=scores.clone(),scores.clone()
                    self.assertTrue(torch.equal(ref.choose(a,first),trial.choose(b,first)))
                    self.assertTrue(torch.equal(a,b))
                    self.assertTrue(torch.equal(ref.done,trial.done))
                    self.assertTrue(torch.equal(ref.input,trial.input))
                self.assertEqual(trial.stats["mask_dispatches"],2)
                with self.assertRaises(ValueError):
                    trial.choose(scores[:,:-1])


    def test_prefill_resets_kv_and_reuses_only_matching_widths(self):
        try:
            import torch
            from transformers import WhisperConfig,WhisperForConditionalGeneration
        except ImportError:
            self.skipTest("optional CPU PyTorch and Transformers")
        from _full157.whisper_backend import Backend
        torch.manual_seed(101)
        torch.set_num_threads(1)
        g=replace(geometry(64,2),max_target_positions=12)
        plan=planned(g)
        cfg=WhisperConfig(d_model=64,encoder_layers=2,decoder_layers=2,
                          encoder_attention_heads=1,decoder_attention_heads=1,
                          encoder_ffn_dim=256,decoder_ffn_dim=256,vocab_size=32,
                          pad_token_id=2,eos_token_id=2,bos_token_id=1,
                          max_target_positions=12,max_source_positions=1500)
        cfg._attn_implementation="sdpa"
        model=WhisperForConditionalGeneration(cfg).eval().half()
        ctx=NS(key=plan["model_id"],cache_key="owner-A",plan=plan,geom=g,
               _graph_owners=Slots(),runtime=dict(transformers="4.57.6"))
        ctx.claim_slot=lambda s:claim(ctx,s)
        args=NS(max_tokens=8,check_every=2,no_cache=False,record_eos_work=True)
        engine=NS(torch=torch,model=model,device="cpu",dtype=torch.float16,
                  eos=2,suppress=[0,1,3],first=[2,7],args=args,snapshot=dict(model=ctx.key),sync=lambda:None)
        samples=[torch.randn((b,1500,64)).half() for b in (2,1,2)]
        samples.append(samples[0])
        prompts=[[1,4,5,6],[1,7,5,6]]
        with torch.inference_mode(), patch.object(model_runtime,"get",return_value=ctx), \
                patch.object(model_runtime,"is_registered",return_value=True):
            refs=[Backend.decode(engine,x,prompts[:len(x)]) for x in samples]
            with install(ctx,engine) as bank:
                work=DecoderWork(plan)
                for index,(x,ref) in enumerate(zip(samples,refs,strict=True)):
                    got=engine.decode(x,prompts[:len(x)])
                    self.assertEqual(got,ref)
                    work.add([dict(tokens=t,eos=e) for t,e in got],observed=engine._eos_work)
                    if index==0:
                        slot=bank.slots[2]
                        storage=slot.addresses()
                        for cache in (slot.cache.self_attention_cache,slot.cache.cross_attention_cache):
                            for layer in cache.layers:
                                layer.keys.fill_(float("nan"))
                                layer.values.fill_(float("nan"))
                self.assertEqual(storage,bank.slots[2].addresses())
                for cache in (slot.cache.self_attention_cache,slot.cache.cross_attention_cache):
                    for layer in cache.layers:
                        self.assertTrue(torch.isfinite(layer.keys).all() and torch.isfinite(layer.values).all())
                self.assertFalse(set(storage)&set(bank.slots[1].addresses()))
                validate_work(plan,dict(fixed_decoder=bank.evidence(),decoder_work=work.summary(),
                                        physical_widths={"2":3,"1":1},calls=7))
                # Replace only the NPU math with a CPU reference, keep the real cache and masking.
                from kernels.projection import PackedQKV
                from types import MethodType
                from contextlib import ExitStack
                layers=[x.self_attn for x in model.model.decoder.layers]
                counts, masks, checked = [0]*len(layers), [], []
                def check(q,k,v,*,atten_mask,num_heads,scale_value,input_layout,inner_precise):
                    self.assertEqual((num_heads,scale_value,input_layout,inner_precise),(1,1.,"BNSD",0))
                    at=int(slot.pos[0])
                    self.assertEqual(atten_mask.shape,(2,1,1,slot.length))
                    self.assertFalse(atten_mask[...,:at+1].any())
                    self.assertTrue(atten_mask[...,at+1:].all())
                    checked.append(at)
                    return torch.nn.functional.scaled_dot_product_attention(
                        q.float(),k.float(),v.float(),attn_mask=~atten_mask,scale=scale_value).half()
                slot.prefill(samples[0],prompts)
                with ExitStack() as stack:
                    for i,m in enumerate(layers):
                        fn=incremental._one(slot,i,PackedQKV(m,torch,64,"cpu"),check,counts,masks)
                        stack.enter_context(patch.object(m,"forward",MethodType(fn,m)))
                    for _ in range(7):
                        slot.step()
                self.assertEqual(counts,[7,7])
                self.assertEqual(checked,[p for p in range(4,11) for _ in layers])
                output=slot.tokens[slot.p-1:slot.p+7].T.tolist()
                self.assertEqual([(r[:r.index(2)],True) if 2 in r else (r,False) for r in output],refs[0])
                ctx.cache_key="owner-B"
                with self.assertRaises(ValueError):
                    engine.decode(samples[0],prompts)
        self.assertNotIn("decode",vars(engine))
        self.assertFalse(hasattr(args,"kv_write"))


if __name__=="__main__":
    unittest.main(verbosity=2)
