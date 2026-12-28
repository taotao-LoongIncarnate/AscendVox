"""Offline tests for the FP23 policy, masks, fallback and Direct assembly."""
import argparse
from contextlib import nullcontext
from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import fp23
import render_fp23 as build
import test_native_short144_b3 as original_tests

base = build.base
ORIGIN = SERVICE = None


def load(path):
    spec = importlib.util.spec_from_file_location("_fp23_test_"+path.stem,path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    exec(compile(path.read_bytes(),str(path),"exec"),module.__dict__)
    return module


class Tensor(np.ndarray):
    def eq(self,other): return self==other
    def neg_(self): self *= -1
    def contiguous(self): return np.ascontiguousarray(self).view(Tensor)


class Clock:
    """The simulated clock advances only at graph replay, in arbitrary microseconds."""
    def __init__(self,costs):
        self.costs = iter(costs)
        self.us = 0
    def Stream(self): return NS(wait_stream=lambda old:None)
    def current_stream(self): return None
    def stream(self,stream): return nullcontext()
    def synchronize(self): pass
    def graph(self,*args,**kwargs): return nullcontext()
    def NPUGraph(self):
        cost = next(self.costs)
        def run(): self.us += cost
        return NS(replay=run)
    def Event(self,enable_timing):
        event = NS()
        event.record = lambda:setattr(event,"t",self.us)
        event.elapsed_time = lambda end:(end.t-event.t)/1000
        event.synchronize = lambda:None
        return event


def linear(x,w):
    return (x@w.T).view(Tensor)


T = NS(nn=NS(functional=NS(linear=linear)),mm=lambda x,w:(x@w).view(Tensor),
       stack=np.stack)
NPU = NS(get_npu_format=lambda x:2)


class Head:
    def __init__(self,weight): self.weight=weight
    def __call__(self,x): return linear(x,self.weight)


def choice(name,fast=True):
    return fp23.fp23_rank({"base":True,name:True},{"base":[100.]*5,name:[80. if fast else 110.]*5})


class Policy(unittest.TestCase):
    def test_requires_speed_and_exact_outputs_together(self):
        for exact,samples,pick in ((True,[95]*5,"kn"),(True,[96]*5,"base"),
                                  (True,[80]*3+[104]*2,"base"),(False,[12]*5,"base"),
                                  (True,[90]*4+[0],"base"),(True,[float("nan")]*5,"base")):
            decision = fp23.fp23_rank(dict(base=True,kn=exact),dict(base=[100]*5,kn=samples))
            self.assertEqual(decision["picked"],pick)
            self.assertEqual(decision["active"],"base")

    def test_timing_excludes_preceding_projections_and_catches_stale_input(self):
        clock = Clock([4000,100,80,60])
        t = NS(npu=clock,stack=np.stack,isfinite=np.isfinite)
        x = np.array([1,2,-3]).view(Tensor)
        previous = (clock.NPUGraph(),None,None)
        decision,_ = fp23.fp23_probe(t,(x,),dict(base=lambda:[x],align=lambda:[x],
                                             kn=lambda:[x.copy()]),before=previous)
        self.assertEqual(decision["options"]["base"]["us"],100)
        self.assertEqual(decision["options"]["align"]["wins"],5)
        self.assertFalse(decision["options"]["kn"]["exact"])
        self.assertEqual(decision["picked"],"align")
        self.assertGreaterEqual(clock.us,4000*3*5)

    def test_no_extra_token_can_win(self):
        # Real vocabulary length. Every real logit is negative, padding would win.
        w = -np.ones((51866,4),dtype=np.float32)
        w[31]=w[32]=-.25
        head = Head(w)
        padded = np.pad(w,((0,294),(0,0)))
        weights = dict(align=padded,kn=padded.T,nz=padded)
        for width in (1,4,9,16):
            x = np.ones((width,4),dtype=w.dtype)
            for name in weights:
                scores = fp23.fp23_head(T,NPU,head,weights,name,x)
                np.testing.assert_array_equal(scores,head(x))
                self.assertEqual(scores.shape,(width,51866))
                self.assertEqual(scores.argmax(1).tolist(),[31]*width)
                scores[:,31] = -np.inf
                self.assertEqual(scores.argmax(1).tolist(),[32]*width)

    def test_prepare_runs_actual_layouts_and_preserves_non_fp16_paths(self):
        class Matrix(Tensor):
            def is_contiguous(self): return self.flags.c_contiguous
            def contiguous(self): return np.ascontiguousarray(self).view(Matrix)
            def t(self): return self.T
            def numel(self): return self.size
            def element_size(self): return self.itemsize
            @property
            def device(self): return "cpu"
        def sample(shape,**kw):
            def unbind(axis):
                return [NS(clone=lambda i=i:NS(index=i,shape=shape[1:])) for i in range(shape[0])]
            return NS(half=lambda:NS(to=lambda device:NS(shape=shape,unbind=unbind)))
        def pad(w,extra):
            return np.pad(w,((0,extra[-1]),(0,0))).view(Matrix)
        acc=NS(config=NS(allow_internal_format=False),synchronize=lambda:None)
        fake=NS(npu=acc,nn=NS(functional=NS(pad=pad)),randn=sample,float16=np.float16,
                Generator=lambda **kw:NS(manual_seed=lambda seed:seed),inference_mode=nullcontext)
        head=NS(weight=np.ones((322,1280),dtype=np.float16).view(Matrix),bias=None)
        engine=NS(torch=fake,model=NS(proj_out=head))
        module=NS(weight=object(),bias=object())
        att=NS(q_proj=module,out_proj=module)
        decoder=NS(layers=[NS(self_attn=att,encoder_attn=att)]*32)
        row=tuple(("c19",i,None) for i in range(6))
        cube={b:[row]*32 for b in range(1,17)}
        nz={b:[[("nz",i,None) for i in range(6)]]*32 for b in range(1,9)}
        widths=[]
        def probe(t,x,functions,keep=None,before=None):
            b=x[0].shape[0]
            self.assertEqual(acc.config.allow_internal_format,b<=8)
            if keep:
                self.assertEqual(len({id(v) for v in x}),96)
                self.assertEqual(x[0].shape,(b,1,1280))
                self.assertEqual(keep,"nz" if b<=8 else "nd")
                for name,fn in functions.items():
                    actual=fn()
                    self.assertEqual(actual,[(i,"c19" if name=="base" else keep) for i in range(96)])
                return choice(keep),b
            self.assertEqual(before,b)
            self.assertEqual("nz" in functions,b<=8)
            widths.append(b)
            return choice("kn"),None
        stats={}
        cast=NS(npu_format_cast=lambda x,fmt:x)
        with patch.object(fp23,"fp23_probe",probe):
            policy=fp23.FP23(engine,decoder,cube,nz,stats,cast,lambda t,x,op:(x.index,op[0]))
        self.assertEqual(widths,list(range(1,17)))
        self.assertFalse(acc.config.allow_internal_format)
        self.assertEqual(set(policy.weights),{"kn"})
        self.assertGreaterEqual(stats["fp23"]["prepare_ms"],0)
        self.assertEqual(stats["fp23"]["kept_bytes"],640*1280*2)
        for view in policy.views.values():
            for projected in view:
                for index in (0,4,5):
                    self.assertIs(projected[index],row[index])

    def test_warm_check_covers_all_layers_and_rejects_only_mismatched_arm(self):
        def run(t,x,row):
            return row[1](x) if row[0]=="c19" else (x+row[1]).view(Tensor)
        x = np.ones((1,4),dtype=np.float32).view(Tensor)
        for bad_layer,bad_head in ((False,False),(True,False),(False,True)):
            with self.subTest(bad_layer=bad_layer,bad_head=bad_head):
                slot = NS(b=1,phase="capture_warmup",proj=Head(np.ones((3,4),dtype=x.dtype)))
                policy = fp23.FP23.__new__(fp23.FP23)
                policy.t,policy.npu,policy.linear = T,NPU,run
                policy.weights = dict(align=slot.proj.weight.copy())
                if bad_head: policy.weights["align"][2,3] += 1
                policy.checks = {}
                row = (("qkv",0),("nd",1),("nd",2),("nd",3),("fc1",0),("fc2",0))
                policy.cube = {1:[row]*32}
                policy.views = {1:[row]*32}
                if bad_layer:
                    policy.views[1][-1] = row[:3]+(("nd",9),)+row[4:]
                info = dict(checked=False,head=choice("align"),outq=choice("nd"))
                policy.result = dict(captures=[0]*17,widths={"1":info})
                checked = policy.rows(slot)
                for layer in checked:
                    for j in (1,2,3):
                        np.testing.assert_array_equal(run(T,x,layer[j]),x+j)
                self.assertEqual(len(policy.checks[1]),96)
                np.testing.assert_array_equal(policy.output(slot,x),slot.proj(x))
                self.assertEqual(info["outq"]["active"],"base" if bad_layer else "nd")
                self.assertEqual(info["head"]["active"],"base" if bad_head else "align")
                slot.phase = "capture_record"
                self.assertIs(policy.rows(slot),policy.cube[1] if bad_layer else policy.views[1])
                self.assertEqual(policy.result["captures"][1],1)
                np.testing.assert_array_equal(policy.output(slot,x),slot.proj(x))


class Assembly(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        target = Path(tmp.name)
        cls.files = build.render(SERVICE)
        for name,data in cls.files.items():
            (target/name).write_bytes(data)
        cls.lib = load(target/base.HELPER)
        cls.srv = load(target/base.SERVICE)

    def test_pair_and_baseline(self):
        self.assertEqual(self.srv.helper().FP23,build.VARIANT)
        self.assertNotIn(b"age36",self.files[base.HELPER])
        self.assertNotIn(base.QUEUE.encode(),self.files[base.HELPER])
        with self.assertRaisesRegex(self.lib.Invalid,"variant_unavailable"):
            self.lib.recipe(self.lib.RC21,build.VARIANT)
        if SERVICE and base.digest(SERVICE.read_bytes()).startswith("52677599"):
            self.assertTrue(hasattr(self.srv,"reuse_build"))
            self.assertIn(b"session(owner,pair)",self.files[base.SERVICE])

    def cube_report(self):
        widths = {}
        for b in range(1,17):
            outq,head=choice("nd",b==1),choice("align",b in (2,3))
            if b==1:outq.update(warm_equal=True,active="nd")
            if b in (2,3):head.update(warm_equal=b==2,active="align" if b==2 else "base")
            options=head["options"]
            for name in (("kn","nz") if b<=8 else ("kn",)):
                options[name]=dict(wins=0,exact=False,us=120)
            widths[str(b)]=dict(outq=outq,head=head,checked=True)
        metadata=dict(widths=widths,vocab=51866,padded=52160,prepare_ms=1234.0,kept_bytes=52160*1280*2,
                      captures=[0,16,15,14,13,12,11,1,9,1,7,1,5,1,1,1,1])
        cube=dict(fp23=metadata,captures=109,q21=dict(replays=[0,4,6,3]+[0]*5),
                  wide22=dict(replays=[0]*9+[7]+[0]*7))
        return cube

    def test_preserves_wide_graph_checks(self):
        verify=self.lib.verify_kernel
        def add_plan(report,variant,compiled):
            report["cube19"].update(captures=109,fp23=self.cube_report()["fp23"])
            return verify(report,variant,compiled)
        with patch.object(original_tests,"tool",self.lib), patch.object(original_tests,"WIDE",build.VARIANT), \
                patch.object(self.lib,"verify_kernel",add_plan):
            original_tests.Recipes("test_wide_replays").test_wide_replays()

    def test_observed_steps_distinguish_selection_from_use(self):
        cube=self.cube_report()
        receipt=self.lib.fp23_record(dict(cube19=cube))
        self.assertEqual((receipt["outq_steps"],receipt["head_steps"],receipt["changed_steps"],
                          receipt["total_steps"]),(4,6,10,20))
        for key in ("bad_capture","forged_warm","inexact"):
            broken=deepcopy(cube)
            meta=broken["fp23"]
            if key=="bad_capture":meta["captures"][1]-=1
            if key=="forged_warm":meta["widths"]["3"]["head"]["active"]="align"
            if key=="inexact":meta["widths"]["1"]["outq"]["options"]["nd"]["exact"]=False
            with self.assertRaises(self.lib.Invalid):
                self.lib.fp23_record(dict(cube19=broken))

    def test_full_private_assembly(self):
        if ORIGIN is None:
            self.skipTest("pass --app for the RC3 application copy")
        lib=self.lib
        with tempfile.TemporaryDirectory() as tmp:
            app=Path(tmp).resolve()/"app"
            lib.stage_app(ORIGIN,app,lib.BUILTIN_PIPE)
            report=lib.configure_variant(app,build.VARIANT,lib.BUILTIN_PIPE)
            self.assertEqual(report["app_sha256"],build.APP)
            self.assertEqual(set(report["files"]),{"live812/settings812.json",build.EXTRA,
                                                   lib.LIVE_MANIFEST,"release.json","SHA256SUMS"})
            self.assertEqual(lib.sha(app/build.EXTRA),build.AFTER)
            self.assertEqual(lib.sha(ORIGIN/build.EXTRA),build.BEFORE)
            self.assertEqual(lib.sha(app/base.QUEUE),lib.sha(ORIGIN/base.QUEUE))
            compile((app/build.EXTRA).read_bytes(),build.EXTRA,"exec")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app",type=Path)
    parser.add_argument("--service",type=Path)
    opts,args=parser.parse_known_args()
    ORIGIN=opts.app.resolve(strict=True) if opts.app else None
    SERVICE=opts.service
    unittest.main(argv=[sys.argv[0],*args])
