"""CPU proofs for geometry gates, projection packing, dispatch, ownership and tail batches."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i+1]).resolve(strict=True)
    del sys.argv[i:i+2]
sys.path.insert(0,str(ROOT/"app"))
import av_paths
sys.path.insert(0,str(ROOT/"app/kit/app/fullserve157"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_whisper_family import card, geometry
from model_runtime import bind_eager_options
from models.whisper.batches import bind_width, choose_width
from models.whisper.encoder_attention import Work, bind, install, trial, validate_work
from models.whisper.shape import ABI, execution_plan
from kernels.projection import PackedQKV
from attention175 import implementation


def make(g,mode="packed",device="cpu",w=3):
    plan = execution_plan(card(g),device,"eager")
    bind(plan,g,mode)
    bind_width(plan,w,w)
    return bind_eager_options(plan,threads=1)


class Layout(unittest.TestCase):
    def test_tested_runtime_is_from_selected_root(self):
        from models.whisper import encoder_attention as target
        self.assertEqual(av_paths.APP, (ROOT / "app").resolve(strict=True))
        self.assertEqual(Path(target.__file__).resolve(), av_paths.PACKAGES / "models/whisper/encoder_attention.py")

    def test_standard_and_custom(self):
        for size,depth in [(384,4),(512,6),(768,12),(1024,24),(1280,32)]:
            for g in [geometry(size,depth),geometry(size,depth,2)]:
                packed = make(g,"packed","910B3")
                basic = make(g,"fused","910B3")
                flash = make(g,"flash","910B3")
                self.assertEqual(flash["encoder_attention"],"torch_npu.npu_fusion_attention")
                self.assertEqual(flash["encoder_trial"]["packed_bytes"],0)
                self.assertNotIn("format_request",flash["encoder_trial"])
                self.assertEqual(len({flash["graph_key"],packed["graph_key"],basic["graph_key"]}),3)
                spec = packed["encoder_trial"]
                self.assertTrue(spec["eligible"])
                self.assertFalse(spec["device_verified"])
                self.assertEqual((spec["heads"],spec["head_size"],spec["layers"]),(size//64,64,depth))
                self.assertEqual(spec["packed_bytes"],6*size*(size+1)*depth)
                self.assertEqual(basic["encoder_trial"]["packed_bytes"],0)
                self.assertEqual(packed["decoder_attention"],"eager")
                self.assertIn("npu_fused_infer",packed["encoder_attention"])
        for g in (ABI,replace(ABI,decoder_layers=4)):
            self.assertTrue(trial(g,"910B3","fused")["eligible"])
        self.assertFalse(trial(ABI,"cpu","fused")["eligible"])
        for g in (geometry(64,2),replace(ABI,encoder_attention_heads=16),replace(ABI,encoder_layers=33)):
            self.assertFalse(trial(g,"910B3","packed")["eligible"])
        self.assertTrue(trial(geometry(64,2),"cpu","packed")["eligible"])
        for mode,device in [("flash","cpu"),("fused","cpu"),("custom","cpu"),("fused","cuda")]:
            with self.assertRaises(ValueError):
                make(ABI,mode,device)
        real = make(ABI)
        with self.assertRaises(ValueError):
            bind_eager_options(real,sdk=True,threads=1)
        with self.assertRaises(ValueError):
            bind(dict(real,engine="direct"),ABI,"packed")
        with self.assertRaises(ValueError):
            bind(dict(real,dtype="float32"),ABI,"packed")
        native=make(ABI,None)
        self.assertNotIn("encoder_trial",native)
        self.assertNotEqual(native["graph_key"],real["graph_key"])
        fixed=[choose_width(ABI,10**9,p,"offline","auto",10**10)[1]["estimated_fixed_bytes"]
               for p in (native,real)]
        self.assertEqual(fixed[1]-fixed[0],real["encoder_trial"]["packed_bytes"])

    def test_short_graph_requires_a_matching_window(self):
        from models.whisper.short_window import bind as shorten
        g = geometry(384,4)
        self.assertFalse(trial(g,"cpu","short-graph")["eligible"])
        with self.assertRaises(ValueError):
            make(g,"short-graph","910B3")
        plan = execution_plan(card(g),"910B3","eager")
        shorten(plan)
        for mode in (None,"flash","fused-graph"):
            with self.assertRaises(ValueError):
                bind(deepcopy(plan),g,mode)
        wrong = deepcopy(plan)
        wrong["cache"]["cross"][-2] = 1500
        with self.assertRaises(ValueError):
            bind(wrong,g,"short-graph")
        bind(plan,g,"short-graph")
        spec = plan["encoder_trial"]
        self.assertEqual((spec["rows"],spec["packed_bytes"]),(288,0))
        self.assertEqual(spec["kernel"],"torch_npu.npu_fusion_attention")
        self.assertEqual(spec["format_request"],"allow_internal_format=False")
        self.assertFalse(spec["device_verified"])

    def test_layout_request_only_for_explicit_modes(self):
        from models.whisper.encoder_attention import configure_process
        from unittest.mock import patch
        calls=[]
        class WriteOnly:
            def __setattr__(self, key, value):
                calls.append((key,value))
        torch=NS(npu=NS(config=WriteOnly()))
        with patch.dict(sys.modules,torch=torch,torch_npu=NS()):
            for mode,device in [(None,"cpu"),("packed","cpu"),("packed","910B3"),("fused","910B3")]:
                plan=make(ABI,mode,device)
                configure_process(plan)
            self.assertEqual(calls,[])
            plan=make(ABI,"fused-graph","910B3")
            self.assertEqual(plan["encoder_trial"]["format_request"],"allow_internal_format=False")
            self.assertEqual(calls,[])
            configure_process(plan)
            self.assertEqual(calls,[("allow_internal_format",False)])
            with self.assertRaises(ValueError):
                configure_process(dict(plan,device="cpu"))
            torch.npu.config=NS()
            with self.assertRaises(ValueError):
                configure_process(plan)

    def test_plain_layout_change_has_its_own_identity_and_no_capture(self):
        from models.whisper.encoder_attention import configure_process
        from unittest.mock import patch
        for prefix in ("packed", "fused"):
            mode = prefix + "-nd"
            with self.assertRaisesRegex(ValueError,"unsupported_device"):
                make(ABI,mode)
            plan = make(ABI,mode,"910B3")
            for other in (prefix,prefix+"-graph"):
                self.assertNotEqual(plan["graph_key"],make(ABI,other,"910B3")["graph_key"])
            cfg = {}
            class Writes:
                def __setattr__(self,k,v):
                    cfg[k] = v
            with patch.dict(sys.modules,torch=NS(npu=NS(config=Writes())),torch_npu=NS()):
                configure_process(plan)
            self.assertEqual(cfg,{"allow_internal_format":False})
            spec = plan["encoder_trial"]
            work = Work(spec,3)
            work.nbytes = spec["packed_bytes"]
            work.start(2)
            work.position = spec["layers"]
            work.finish()
            proof = work.evidence()
            self.assertNotIn("graph",proof)
            self.assertEqual(proof.get("format_request"),"allow_internal_format=False")
            summary = dict(encoder_work=proof,calls=2,physical_widths={"2":1})
            validate_work(plan,summary)
            proof["graph"] = {}
            with self.assertRaises(ValueError):
                validate_work(plan,summary)

    def test_sdk_layout_requires_explicit_fresh_owner_and_is_bound_until_exit(self):
        from unittest.mock import patch
        from models.whisper import encoder_attention as mod
        from models.whisper.shape import identity
        def fresh():
            return bind_eager_options(execution_plan(card(ABI), "910B3", "eager"), threads=1, sdk=True)
        calls = []
        class Config:
            def __setattr__(self, key, value):
                calls.append((key, value))
        npu = NS(is_initialized=lambda: True, config=Config())
        with patch.dict(sys.modules, torch=NS(npu=npu), torch_npu=NS()), patch.object(mod, "_sdk_layout", None):
            native = fresh()
            mod.claim_sdk_layout(native, None)
            self.assertNotIn("sdk_npu_layout", native)
            with self.assertRaisesRegex(ValueError, "new process"):
                mod.claim_sdk_layout(fresh(), "nd")
            mod._sdk_layout = None
            with self.assertRaisesRegex(ValueError, "fresh process"):
                mod.claim_sdk_layout(fresh(), "nd")
            for option in ("native", "other", False):
                with self.assertRaises(ValueError):
                    mod.claim_sdk_layout(fresh(), option)
            self.assertEqual(calls, [])
            npu.is_initialized = lambda: False
            plan = fresh()
            mod.claim_sdk_layout(plan, "nd")
            self.assertNotEqual(native["graph_key"], plan["graph_key"])
            self.assertEqual(plan["graph_key"], identity({k:v for k,v in plan.items() if k != "graph_key"}))
            npu.is_initialized = lambda: True
            again = fresh()
            mod.claim_sdk_layout(again, "nd")
            self.assertEqual(plan, again)
            self.assertEqual(calls, [("allow_internal_format", False)])
            with self.assertRaisesRegex(ValueError, "new process"):
                mod.claim_sdk_layout(fresh(), None)
            mod._sdk_layout = None
            npu.is_initialized = lambda: False
            npu.config = NS()
            with self.assertRaisesRegex(ValueError, "setter"):
                mod.claim_sdk_layout(fresh(), "nd")
            with self.assertRaisesRegex(ValueError, "new process"):
                mod.claim_sdk_layout(fresh(), None)

    def test_capture_requires_per_width_parity_and_live_replays(self):
        for mode in ("fused-graph","packed-graph"):
            with self.assertRaisesRegex(ValueError,"unsupported_device"):
                make(ABI,mode)
            plan = make(ABI,mode,"910B3")
            spec = plan["encoder_trial"]
            self.assertEqual(spec["packed_bytes"]>0, mode.startswith("packed"))
            work = Work(spec,3)
            work.nbytes = spec["packed_bytes"]
            for width in (1,2,3):
                work.start(width)
                work.position = 32
                work.captures[str(width)] += 1
                work.replays[str(width)] += 1
                work.checks[str(width)] += 2
                work.finish()
            warm = dict(encoder_work=work.mark_warm(),calls=6,physical_widths={"1":1,"2":1,"3":1})
            validate_work(plan,warm)
            for key in ("checks","captures","replays"):
                broken=deepcopy(warm)
                broken["encoder_work"]["graph"][key]["1"] -= 1
                with self.assertRaises(ValueError):
                    validate_work(plan,broken)
            work.start(3)
            work.position = 32
            work.replays["3"] += 1
            work.finish()
            live = dict(warmup=warm,encoder_work=work.evidence(),calls=3,physical_widths={"3":1})
            validate_work(dict(plan,online_warmup="silence"),live)
            self.assertEqual(live["encoder_work"]["graph"],dict(checks={},captures={},replays={"3":1}))
            del live["warmup"]
            with self.assertRaises(ValueError):
                validate_work(plan,live)

    def test_work_needs_every_layer_and_real_width(self):
        plan = make(ABI)
        spec = plan["encoder_trial"]
        work = Work(spec,3)
        work.start(1)
        with self.assertRaises(ValueError):
            work.start(2)
        with self.assertRaises(ValueError):
            work.finish()
        work.nbytes=spec["packed_bytes"]
        work.position=32
        work.finish()
        work.start(3)
        work.position=32
        work.finish()
        summary = dict(encoder_work=work.evidence(),calls=4,physical_widths={"1":1,"3":1})
        self.assertEqual(summary["encoder_work"]["calls"],64)
        validate_work(plan,summary)
        for name in summary["encoder_work"]:
            broken=deepcopy(summary)
            del broken["encoder_work"][name]
            with self.subTest(name=name),self.assertRaises(ValueError):
                validate_work(plan,broken)
        with self.assertRaises(ValueError):
            validate_work(make(ABI,None),summary)


class Torch(unittest.TestCase):
    def test_reject_sdk_layout_before_touching_models_or_hardware(self):
        from faster_whisper import WhisperModel
        for args in (dict(device="auto"), dict(device="cpu"), dict(device="npu",compute_type="float32"),
                     dict(device="910B3",calibration_manifest="blocked")):
            with self.assertRaisesRegex(ValueError, "npu_layout"):
                WhisperModel("never-open", npu_layout="nd", **args)

    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("requires CPU PyTorch")
        torch.manual_seed(4381)
        torch.set_num_threads(1)
        cls.t=torch

    def mod(self,width):
        t=self.t
        from eager_backend import cpu_linear_class
        def affine(bias=True):
            layer=cpu_linear_class()(width,width,bias=bias,dtype=t.float16)
            with t.no_grad():
                for p in layer.parameters():
                    p.copy_(t.randint(-5,5,p.shape).to(t.float16)/64)
            return layer.eval()
        m=t.nn.Module()
        m.q_proj,m.k_proj,m.v_proj,m.out_proj=affine(),affine(False),affine(),affine()
        m.scaling,m.num_heads,m.head_dim,m.is_causal,m.is_decoder=0.125,width//64,64,False,False
        return m.eval()

    def test_poisoned_output_must_be_refreshed_and_owner_restored(self):
        from models.whisper.encoder_graph import capture, _identity
        t = self.t
        class Owner:
            device = "npu"
            torch = t
            def run_encoder(self,x):
                return self.enc(x)
            def sync(self):
                pass
        engine = Owner()
        engine.enc = t.nn.Linear(4,4).eval()
        work = Work(dict(mode="fused-graph"),3)
        x = t.ones(1,4)
        inp, out = t.zeros_like(x), t.zeros_like(x)
        slot = NS(x=inp, y=out, graph=NS(replay=lambda:out.copy_(inp*2)))
        with capture(engine,work,geometry(64,2)):
            bank = engine.run_encoder
            with t.inference_mode():
                bank._verify(slot,x,x*2)
                self.assertTrue(t.equal(inp,x))
                self.assertTrue(t.equal(out,x*2))
                # A replay with stale or partially written output must not pass.
                slot.graph.replay = lambda:None
                with self.assertRaisesRegex(ValueError,"replay differs"):
                    bank._verify(slot,x,x*2)
                slot.graph.replay = lambda:out.copy_(inp+1)
                with self.assertRaisesRegex(ValueError,"replay differs"):
                    bank._verify(slot,x*2,x*4)
                sig = _identity(engine.enc)
                engine.enc.weight.add_(1)
                self.assertNotEqual(sig,_identity(engine.enc))
                with self.assertRaisesRegex(ValueError,"precision changed"):
                    bank(x)
        self.assertTrue(bank.failed)
        self.assertNotIn("run_encoder",vars(engine))
        with self.assertRaisesRegex(ValueError,"outside its owner"):
            bank(x)

    def test_short_position_gather_and_shared_flash_bias_per_width(self):
        from models.whisper.acoustic import uniform_positions
        from models.whisper.encoder_graph import Bank, ShortEncoder
        t = self.t
        g = geometry(128,2,mels=128)
        work = Work(dict(mode="short-graph",rows=288,layers=2),3)
        pos,mass = uniform_positions(t)
        log_mass = mass.log().half()
        seen = []

        class HalfLength(t.nn.Module):
            def forward(self,x):
                return x[:,:,::2]

        class Block(t.nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = self.k_proj = self.v_proj = self.out_proj = t.nn.Identity()
                self.scaling = .125
            def forward(self,x,attention_mask,**kw):
                out = invoke(self,x,attention_mask=attention_mask,**kw)
                work.position += 1
                return out

        def flash(q,k,v,heads,layout,*,pse,**kw):
            self.assertEqual((heads,layout),(2,"BSH"))
            self.assertEqual(kw,dict(scale=1.,keep_prob=1.,inner_precise=0,sparse_mode=0,
                                     atten_mask=None,gen_mask_parallel=False,sync=True))
            self.assertTrue(pse.is_contiguous() and t.equal(pse,log_mass.expand(len(q),2,1,288)))
            self.assertTrue(t.equal(q,k*.125) and t.equal(k,v))
            seen.append(len(q))
            return (q,)

        enc=t.nn.Module()
        enc.embed_positions=t.nn.Embedding(1500,128,dtype=t.float16)
        enc.conv1,enc.conv2=t.nn.Identity(),HalfLength()
        enc.layers=t.nn.ModuleList([Block(),Block()])
        enc.layer_norm=t.nn.Identity()
        engine=NS(torch=t,enc=enc.eval(),device="cpu")
        tile=NS(heads=2,head_size=64,rows=288,hidden=128)
        with t.inference_mode():
            short=ShortEncoder(engine,work,g,NS(npu_fusion_attention=flash),pos,log_mass)
            invoke=implementation("FA",short,t,tile=tile,widths=(1,2,3))
            bank=Bank(engine,work,g,short)
            for width in (3,1):
                work.start(width)
                x=t.randn(width,128,3000,dtype=t.float16)
                full=t.nn.functional.gelu(x)
                full=t.nn.functional.gelu(full[:,:,::2]).transpose(1,2)+enc.embed_positions.weight
                self.assertTrue(t.equal(bank._run(x),(full[:,pos]*.125)*.125))
                work.position = g.encoder_layers
                work.finish()
            self.assertEqual(seen,[3,3,1,1])
            self.assertEqual(bank.signature,bank._signature())
            short.pse.zero_()
            self.assertNotEqual(bank.signature,bank._signature())

    def test_packing_and_changed_parameters(self):
        t=self.t
        for width in (64,384,512,768,1024,1280):
            mod=self.mod(width)
            pack=PackedQKV(mod,t,width,"cpu")
            x=t.randint(-7,7,(2,7,width)).to(t.float16)/64
            self.assertEqual(pack.nbytes,6*width*(width+1))
            with t.inference_mode():
                for a,b in zip(pack(mod,x),(mod.q_proj(x)*.125,mod.k_proj(x),mod.v_proj(x)),strict=True):
                    self.assertTrue(t.equal(a,b) and a.is_contiguous())
            with self.assertRaises(ValueError):
                pack(mod,x)
            with t.no_grad():
                mod.q_proj.weight[0,0]+=1
            with t.inference_mode(),self.assertRaises(ValueError):
                pack(mod,x)
            pack=PackedQKV(mod,t,width,"cpu")
            mod.v_proj.bias=t.nn.Parameter(mod.v_proj.bias.detach().clone())
            with t.inference_mode(),self.assertRaises(ValueError):
                pack(mod,x)

    def test_bsh_with_cpu_oracle(self):
        t=self.t
        m=self.mod(384)
        x=t.randint(-11,11,(2,11,384)).to(t.float16)/16
        tile=NS(rows=11,heads=6,head_size=64,hidden=384)
        def operation(q,k,v,**kw):
            self.assertEqual(kw,dict(num_heads=6,input_layout="BSH",scale=1.,inner_precise=0))
            self.assertTrue(t.equal(q,m.q_proj(x)*.125))
            self.assertTrue(t.equal(k,m.k_proj(x)))
            self.assertTrue(t.equal(v,m.v_proj(x)))
            return (q+k+v,)
        def flash_op(q,k,v,h,layout,**kw):
            self.assertEqual((h,layout),(6,"BSH"))
            self.assertEqual(kw,dict(scale=1.,keep_prob=1.,inner_precise=0,sparse_mode=0))
            return operation(q,k,v,num_heads=h,input_layout=layout,scale=1.,inner_precise=0) + (None,)*6
        ops=NS(npu_fused_infer_attention_score=operation,npu_fusion_attention=flash_op)
        flash=implementation("FA",ops,t,tile=tile,widths=(1,2))
        pack=PackedQKV(m,t,384,"cpu")
        simple=implementation("B",ops,t,tile=tile,widths=(1,2))
        fused=implementation("B",ops,t,tile=tile,widths=(1,2),projection=pack)
        with t.inference_mode():
            self.assertTrue(t.equal(simple(m,x)[0],fused(m,x)[0]))
            self.assertTrue(t.equal(simple(m,x)[0],flash(m,x)[0]))
            with self.assertRaises(ValueError):
                flash(m,x,attention_mask=1)
            ops.npu_fusion_attention = lambda *args, **kw: (x[:1],)
            with self.assertRaisesRegex(ValueError,"attention output"):
                flash(m,x)
            for kw in [dict(output_attentions=True),dict(attention_mask=1),dict(past_key_values=1),
                       dict(layer_head_mask=1),dict(key_value_states=1),dict(cache_position=1),dict(unknown=2)]:
                with self.assertRaises(ValueError):
                    fused(m,x,**kw)
            with self.assertRaises(ValueError):
                fused(m,x[:,:-1])

    def test_per_owner_restore_and_partial_install(self):
        t=self.t
        g=geometry(64,2)
        models=[self.mod(64) for _ in range(2)]
        engine=NS(torch=t,dtype=t.float16,device="cpu",sync=lambda:None,
                  enc=NS(layers=[NS(self_attn=m) for m in models]))
        with install(make(g),engine,g) as work,t.inference_mode():
            with self.assertRaises(ValueError),install(make(g),engine,g):
                self.fail()
            x=t.randint(-32,32,(1,1500,64)).to(t.float16)/32
            work.start(1)
            with self.assertRaises(ValueError):
                models[1].forward(x)
            for m in models:
                q,k,v = [(p(x)*s).unsqueeze(1) for p,s in [(m.q_proj,.125),(m.k_proj,1.),(m.v_proj,1.)]]
                y=m.out_proj(t.nn.functional.scaled_dot_product_attention(q,k,v,scale=1.).squeeze(1))
                got,_=m.forward(x)
                self.assertTrue(t.equal(got,y))
            work.finish()
            self.assertEqual(work.evidence()["calls"],2)
        self.assertTrue(all("forward" not in vars(m) for m in models))
        models[1].k_proj.bias=models[1].q_proj.bias
        with self.assertRaises(ValueError),install(make(g),engine,g):
            self.fail()
        self.assertTrue(all("forward" not in vars(m) for m in models))


if __name__=="__main__":
    unittest.main(verbosity=2)
