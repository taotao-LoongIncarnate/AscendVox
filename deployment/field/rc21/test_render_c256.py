"""Host checks for the isolated C256 candidate. No CANN, weights or recordings.

Run with --app /verified/rc3/app for a full staging, imports, folding,
slot checks and synthetic ELF gate tests. Add --kernels to run the scalar
C++ tests against that same application copy in a separate process.
"""
from types import SimpleNamespace as NS
import argparse
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import render_c256 as renderer
import native_short144_b3 as control
import test_native_short144_b3 as original

ORIGIN = SERVICE = None
KERNELS = False
base = renderer.base
SLOTS = [0,16,15,14,13,12,11,1,9,1,7,1,5,1,1,1,1]


def load(path):
    spec = importlib.util.spec_from_file_location("_test256_"+path.stem,path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def acoustic():
    # 44 irregular absolute representatives carrying 1288 original keys.
    rnd = np.random.default_rng(1579)
    inside = np.sort(rnd.choice(np.arange(206,1494),size=44,replace=False))
    mass = rnd.uniform(.2,2,size=44)
    return (np.r_[0:206,inside,1494:1500].astype("<i8"),
            np.r_[np.ones(206),mass*1288/mass.sum(),np.ones(6)].astype("<f4"))


def evidence():
    positions,mass = acoustic()
    prior = np.log(mass).astype("<f2")
    att = dict(frames=256,encoder_widths=16,mass_sum=float(mass.astype("d").sum()),
               position_sha256=base.digest(positions.tobytes()),mass_sha256=base.digest(mass.tobytes()),
               encoder_prior_sha256=base.digest((prior*8).tobytes()),decoder_prior_sha256=base.digest(prior.tobytes()))
    widths = {str(b):dict(attention778=dict(kernel="d778P256",frames=256,scratch_bytes=7864320),
                          count793=dict(P=int(b==8))) for b in range(6,17)}
    compact = dict(method="fa_batch_256",method22="registered-weighted-256",encoder_frames=256,decoder_frames=256,
                   positions=[206,44,6],positions22=positions.tolist(),weights22=mass.tolist(),static11=dict(widths=widths))
    checks = {key:dict(relative_rms=.001,max_abs=.005) for key in ("fa","d778P256","d802P256","xca256")}
    observed = dict(layers=[32,32],projection=51866,captures=SLOTS[:],cross_views=109*64,cross_buffers=16*64,
                    cross_bytes=136*41943040,guarded=24,scratch_bytes_per_graph=7864320,checks=checks,rows_before_ready=3)
    dk = dict(frames=256,probes256={str(b):dict(cross="dk" if b<3 else "ifa",us=dict(dk=7,ifa=8),rms=.002)
                                    for b in range(1,9)},
              checks={f"b{b}_l{i}":dict(relative_rms=.002,max_abs=.006) for b in (1,2,*range(9,17)) for i in (0,15,31)})
    move = dict(tables=15,checked_planes256=64,rows=5,cross_bytes=5*41943040,bytes=5*43000000)
    trials = [dict(m=m,no_mask=0.) for m in range(6,16)]
    trials += [dict(n=n,arm=a,isolation=[[0,.5],[0,.6]]) for n in (6,8,10,12,16)
               for a in (("J",) if n in (6,10) else ("H","D","J"))]
    fold = dict(uses={"D_10_8":1},checks=trials,compiled="fold",arm="D",ready=list(range(3,16)))
    pipe = dict(plain256=[0]*8+[1]+[0]*8,fold802=fold,guarded256_exit=24,poll19=11)
    return dict(state="stopping",compact8=compact,registration=dict(selected=dict(attention=att)),
                c256=observed,checked19=186,compact_checks={str(b):133 for b in range(1,17)},dkernel8=dk,
                cube19=dict(captures=109,q21=dict(replays=[0,6]+[0]*7),wide22=dict(replays=[0]*9+[3]+[0]*7)),
                movek9=move,over18=pipe,stats=dict(batches=2,batch_8=1,batch_10=1))


class Receipt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        root = Path(temp.name)
        for name,code in renderer.render(SERVICE).items():
            (root/name).write_bytes(code)
        cls.lib = load(root/base.HELPER)
        cls.service = load(root/base.SERVICE)

    def test_baseline_and_explicit_variant(self):
        lib = self.lib
        self.assertEqual(self.service.helper().C256,renderer.VARIANT)
        args = ["--registered","dir","--expect-id","lv3-"+"0"*64,"--calibration","cal","--run","out"]
        self.assertEqual(self.service.parse(args).variant,"pipe20-vec40")
        self.assertEqual(self.service.parse(args+["--variant",lib.C256]).variant,lib.C256)
        for variant in control.VARIANTS:
            self.assertEqual(lib.recipe(lib.RC21,variant),control.recipe(control.RC21,variant))
        for variant in control.BUILTIN_APPS:
            self.assertEqual(lib.recipe(lib.BUILTIN_PIPE,variant),control.recipe(control.BUILTIN_PIPE,variant))
        with self.assertRaisesRegex(lib.Invalid,"variant_unavailable"):
            lib.recipe(lib.RC21,lib.C256)
        with self.assertRaisesRegex(ValueError,"unreviewed DirectKit"):
            renderer.verify(HERE/"c256_patch.py")
        with self.assertRaisesRegex(ValueError,"unreviewed standalone service"):
            renderer.render(HERE/"c256_patch.py")

    def test_plan_has_its_own_graph_key_and_preserves_other_fields(self):
        lib = self.lib
        plan = dict(profile="short144",version="large-v3-native-v2-c256",frames=[256],calibration="same",route=lib.ROUTE)
        fixed = dict(check="files_only",parity=8,warm=16,fc1=20,calibrated=False,device_verified=False)
        old = dict(plan,frames=[288],version="large-v3-native-v2")
        files = dict(plan,**fixed,graph_key=lib.identity(plan),sources=renderer.SOURCES)
        baseline = dict(old,**fixed,graph_key=lib.identity(old),sources=lib.BUILTIN_PIPE.sources)
        lib.c256_plan(files,baseline)
        for bad in (dict(files,graph_key=baseline["graph_key"]),dict(files,frames=[288]),
                    dict(files,calibration="other")):
            with self.assertRaises(lib.Invalid):
                lib.c256_plan(bad,baseline)
        with self.assertRaisesRegex(lib.Invalid,"control"):
            lib.c256_plan(files,dict(baseline,calibration="wrong"))

    def test_replayed_batches_count_only_measured_work(self):
        lib = self.lib
        report = evidence()
        result = lib.c256_record(report,dict(outputs={"build802/lib802.so":"fold"}))
        self.assertEqual((result["step_rows"],result["logical_cross_read_bytes"]),(33,33*41943040))
        self.assertEqual([result[k] for k in ("full_batches","mix778_batches","mixed_batches","folded_pairs",
                                               "physical_rows","moved_rows","cross_copy_bytes","xca_steps")],
                         [1,1,1,2,16,2,83886080,9])
        report.update(state="ready",stats={})
        report["over18"]["fold802"]["uses"].clear()
        report["over18"]["plain256"]=[0]*17
        report["compact8"]["static11"]["widths"]["8"]["count793"]["P"]=0
        report["over18"].pop("guarded256_exit")
        report["cube19"]["q21"]["replays"]=[0]*9
        report["cube19"]["wide22"]["replays"]=[0]*17
        self.assertFalse(lib.c256_record(report,dict(outputs={"build802/lib802.so":"fold"}))["observed"])

    def test_trace_matches_real_preview_lengths_and_batches(self):
        raw=dict(failures={},requests=18,stage_count=18,packed_previews=4)
        events=[(32000,False,True)]*8+[(16000,True,False),(32000,False,False)]*2+[(48000,False,False)]*6
        rows=[dict(i=i,error=None,batch_id=1+(i>=8),graph_width=8 if i<8 else 10,
                   encoder_rows=8,packed=8<=i<12) for i in range(18)]
        verify=self.lib.c256_trace
        self.assertEqual(verify(events,rows,raw,evidence()),
                         dict(trace_verified=True,trace_rows=18,encoder_positions=4096,decoder_positions=4608))
        self.assertFalse(verify(events,rows,dict(raw,stage_count=17),evidence())["trace_verified"])
        later = [dict(r,batch_id=r["batch_id"]+13) for r in rows]
        self.assertTrue(verify(events,later,raw,dict(evidence(),batch_offset=13))["trace_verified"])
        with self.assertRaisesRegex(self.lib.Invalid,"trace"):
            verify(events,later,raw,dict(evidence(),batch_offset=14))
        for bad in ((32000,False,True),(32001,False,False)):
            with self.assertRaisesRegex(self.lib.Invalid,"request"):
                verify(events[:8]+[bad]+events[9:],rows,raw,evidence())
        with self.assertRaisesRegex(self.lib.Invalid,"batch"):
            verify(events,rows[:-1]+[dict(rows[-1],encoder_rows=7)],raw,evidence())
        wrong=evidence()
        wrong["over18"]["fold802"]["uses"]={"D_9_7":1}
        with self.assertRaisesRegex(self.lib.Invalid,"trace"):
            verify(events,rows,raw,wrong)

    def test_reject_stale_or_incomplete_evidence(self):
        lib = self.lib
        cases = [
            ("compact8","positions22",206,205), ("compact8","weights22",230,0.),
            ("compact8","encoder_frames",288), ("compact8","decoder_frames",288),
            ("compact8","static11","widths","13","attention778","kernel","d778P"),
            ("c256","captures",7,0), ("c256","layers",1,4), ("c256","projection",51200),
            ("c256","checks","d802P256","relative_rms",.1), ("c256","cross_bytes",136*47185920),
            ("dkernel8","frames",288), ("dkernel8","checks","b16_l31","max_abs",.08),
            ("movek9","checked_planes256",63), ("movek9","cross_bytes",5*47185920),
            ("over18","guarded256_exit",23), ("over18","plain256",2,1),
            ("over18","fold802","checks",-1,"isolation",1,0,.05),
            ("over18","fold802","uses","D_10_8",2),
        ]
        for case in cases:
            with self.subTest(case=case):
                report=evidence()
                cursor=report
                for key in case[:-2]: cursor=cursor[key]
                cursor[case[-2]]=case[-1]
                with self.assertRaises(lib.Invalid):
                    lib.c256_record(report,dict(outputs={"build802/lib802.so":"fold"}))

    def test_preserves_replay_and_wide_checks(self):
        lib = self.lib
        old = lib.verify_kernel
        def extended(report,variant,build):
            extra=evidence()
            report["cube19"]["captures"]=109
            report["ascend_c"]["sa.asc"]=report["cube19"]["wide22"]["sa_asc_sha256"]=sa
            report["registration"].update(extra.pop("registration"))
            extra.pop("cube19")
            extra["over18"]["poll19"] = report["over18"]["poll19"]
            report.update(extra)
            build["outputs"]["build802/lib802.so"]="fold"
            return old(report,variant,build)
        sa=renderer.PINS["live812/"+lib.V+"sa.asc"][1]
        with patch.object(original,"tool",lib),patch.object(original,"WIDE",lib.C256),\
                patch.object(lib,"verify_kernel",extended):
            original.Recipes("test_wide_replays").test_wide_replays()


def elf_fixture(kind,symbols,extras):
    """Inert parser inputs only. All symbol bytes are zero. No code is loaded."""
    host = kind==3
    head = 120 if kind!=1 else 64
    strings = b"\0"
    sym = bytearray()
    for i,name in enumerate(symbols):
        sym.extend(struct.pack("<IBBHQQ",len(strings),0x12,0,1,head+4*i,4))
        strings += name.encode("ascii")+b"\0"
    sections = [(".text",1,bytes(4*len(symbols))),(".dynsym" if host else ".symtab",11 if host else 2,sym),
                (".strtab",3,strings)]+extras
    names = b"\0"+b"".join(k.encode()+b"\0" for k,_,_ in sections)+b".shstrtab\0"
    sections.append((".shstrtab",3,names))
    raw = bytearray(head)
    table = bytearray(64)
    for name,k,data in sections:
        link,entry=(3,24) if k in (2,11) else (0,0)
        table.extend(struct.pack("<IIQQQQIIQQ",names.index(name.encode()+b"\0"),k,6 if name==".text" else 0,
                                 len(raw),len(raw),len(data),link,0,1,entry))
        raw.extend(data)
    struct.pack_into("<16sHHIQQQIHHHHHH",raw,0,b"\x7fELF\x02\x01\x01",kind,183 if host else 0x1029,1,0,
                     64,len(raw),0,64,56,int(kind!=1),64,len(sections)+1,len(sections))
    if kind!=1:
        struct.pack_into("<IIQQQQQQ",raw,64,1,5,0,0,0,len(raw),len(raw),1)
    return bytes(raw+table)


def mix_fixture(unit,modes):
    names = ["d"+unit+m+"256" for m in modes]
    device = [n+"_mix_"+k for n in names for k in ("aic","aiv")]
    extras = [(".ascend.meta."+n,7,bytes.fromhex("01000400040000000300040001000200")) for n in device]
    extras += [("__CCE_KernelArgSize",1,struct.pack("<I",64)*len(device)),(".ascend.meta",1,b"TESTTEST")]
    exports = ["launch"+unit+"_256",*("__device_stub__"+n for n in names)]
    return elf_fixture(3,exports,[("__aicore_rel_binary",1,elf_fixture(1,device,extras)),
                                  (".aicore_binary",1,elf_fixture(2,device,extras)),(".ascend.meta",1,b"TEST")])


class Application(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not ORIGIN:
            raise unittest.SkipTest("pass --app for a complete RC3 copy")
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        cls.app = root/"app"
        cls.live = cls.app/"live812"
        cls.lib_path = root/base.HELPER
        cls.lib_path.write_bytes(renderer.render(SERVICE)[base.HELPER])
        lib = cls.lib = load(cls.lib_path)
        lib.stage_app(ORIGIN,cls.app,lib.BUILTIN_PIPE)
        cls.changes = lib.configure_variant(cls.app,lib.C256,lib.BUILTIN_PIPE)
        cls.fold = load(cls.live/"fold802.py")
        cls.transport = load(cls.live/"transport812.py")
        cls.enc_opt = load(cls.live/lib.V/"enc_opt.py")
        cls.runtime = load(cls.live/"c288/engine/b2_serve/runtime18.py")

    def test_all_inventories_and_service_binding(self):
        lib = self.lib
        files = self.changes["files"]
        self.assertEqual(set(files),set(renderer.PINS)|{renderer.SETTINGS,renderer.MANIFEST,"release.json","SHA256SUMS"})
        self.assertEqual(self.changes["app_sha256"],renderer.APP)
        for path,(old,new) in renderer.PINS.items():
            self.assertEqual(lib.sha(ORIGIN/path),old)
            self.assertEqual(lib.sha(self.app/path),new)
            if path.endswith(".py"):
                compile((self.app/path).read_bytes(),path,"exec")
        v = self.live/lib.V
        self.assertIn(lib.sha(v/"sa.asc"),(v/"extra.py").read_text())
        self.assertIn(lib.sha(self.live/"attn778.asc"),(v/"enc_opt.py").read_text())
        sig = lib.verify_copy(self.app,renderer.APP,renderer.SOURCES)
        self.assertEqual(sig[0][lib.LIVE_MANIFEST],renderer.SOURCES)
        lib.verify_copy(ORIGIN,lib.BUILTIN_PIPE.app,lib.BUILTIN_PIPE.sources)
        with self.assertRaisesRegex(lib.Invalid,"wrong_inventory"):
            lib.verify_copy(self.app,lib.BUILTIN_PIPE.app,lib.BUILTIN_PIPE.sources)

    def test_files_only_plan_from_staged_owner(self):
        with patch.object(sys,"path",[str(self.app),*sys.path]):
            import performance
            from live812 import calibration812
        ctx=NS(key="model-id",snapshot=dict(weights_sha256="reg-weight"),
               plan=dict(masks=[],prompt_digest="prompt"),geom=performance.ABI,
               spec=dict(suppress=[],prompts={"en":[]},geometry={"depth":32},vocab=51866))
        data=NS(digest="calibration",warm=range(16),fc1=range(20))
        card=dict(files={"tokenizer.json":"reg-tokenizer"})
        with patch.object(performance,"Binding",return_value=ctx),patch.object(performance,"reasons",return_value=[]),\
                patch.object(calibration812,"load",return_value=data):
            def plan(profile):
                owner=performance.Performance(card,self.app/"snap",self.app.parent/"run",self.live,profile)
                return dict(owner.files_only(),sources=renderer.SOURCES)
            files=plan("short144")
            fast=plan("fast")
        self.assertEqual(fast["frames"],[672,1056,1500])
        self.assertEqual(fast["version"],"large-v3-native-v2")
        self.assertEqual(files["route"],self.lib.ROUTE)
        self.lib.c256_plan(files)
        with self.assertRaises(self.lib.Invalid):
            self.lib.c256_plan(fast)

    def test_all_slot_views_and_scratch_ranges(self):
        # Sparse host descriptors model 109 graph captures without allocating
        # the 5.3 GiB of actual cross tensors. The scalar test exercises probe.
        next_ptr=iter(range(2**30,2**44,2**26))
        projection=NS(weight=NS(shape=(51866,1280)),out_features=51866)
        def tensor(shape,owner=None):
            ptr=next(next_ptr) if owner is None else owner.data_ptr()
            return NS(shape=shape,data_ptr=lambda:ptr,numel=lambda:int(np.prod(shape)),element_size=lambda:2,
                      is_contiguous=lambda:True)
        def slot(b,parent=None):
            def pair(n,i,j):
                owner=parent.slots[i][j] if parent else NS(keys=None,values=None)
                return NS(keys=tensor((b,20,n,64),owner.keys),values=tensor((b,20,n,64),owner.values))
            slots=[(None,pair(272,i,1),pair(256,i,2)) for i in range(32)]
            def addresses():
                return tuple(v.data_ptr() for j in (1,2) for row in slots for v in (row[j].keys,row[j].values))
            return NS(b=b,p=4,proj=projection,length=272,stats=dict(frames=256,prefill_checks=133),slots=slots,
                graph19=object(),graph10=object(),addresses=addresses,kv_ptrs=addresses(),penc=tensor((b,256,1280)))
        def scratch():
            n=20*3*128*256
            return NS(s=256,mode=3,entries=n,guarded=lambda:True,score=tensor((n,)),prob=tensor((n,)))
        widths=range(1,17)
        roots={b:slot(b) for b in widths}
        for b,root in roots.items():
            root.children={n:slot(n,root) for n in (1,2,3,4,5,6,8,10,12) if n<b}
        key=lambda b:("pair",b,256,1280)
        graph={key(b):(None,None,None,tensor((b,256,1280))) for b in widths}
        ctrl=NS(keep778={key(b):scratch() for b in range(6,17)},sub795={key(b):"P" for b in range(6,17)})
        fold=NS(graphs=dict.fromkeys(range(3,16)),ops={b:scratch() for b in range(3,16)})
        front=NS(key=key,enc=NS(graphs=graph),ctrl=ctrl,fold802=fold,
                 graphs={b:(None,tensor((b,256,1280))) for b in widths})
        model=NS(encoder=NS(layers=range(32)),decoder=NS(layers=range(32)))
        engine=NS(model=NS(model=model,proj_out=projection),vocab=range(51866),slots=roots)
        info=dict(movek9=dict(checked_planes256=64,rows=0))
        with patch.object(self.transport,"c256_probe",return_value={}):
            ready=self.transport.c256_ready(engine,NS(front=front),info)
            self.assertEqual((ready["cross_views"],ready["captures"],ready["cross_bytes"],ready["guarded"]),
                             (6976,SLOTS,5704253440,24))
            child=roots[16].children[12].slots[31][2]
            with patch.object(child,"values",roots[15].slots[31][2].values),self.assertRaisesRegex(RuntimeError,"ownership"):
                self.transport.c256_ready(engine,NS(front=front),info)
            with patch.object(roots[16].children[12],"proj",object()),self.assertRaisesRegex(RuntimeError,"ownership"):
                self.transport.c256_ready(engine,NS(front=front),info)
            with patch.object(fold.ops[15],"prob",ctrl.keep778[key(6)].score),self.assertRaisesRegex(RuntimeError,"scratch alias"):
                self.transport.c256_ready(engine,NS(front=front),info)
            with patch.object(fold.ops[3],"guarded",return_value=False),self.assertRaisesRegex(RuntimeError,"guard"):
                self.transport.c256_ready(engine,NS(front=front),info)

    def test_calibration_uses_full_fit_and_exact_256_plan(self):
        class Host(np.ndarray):
            def contiguous(self):return np.ascontiguousarray(self).view(Host)
            def numpy(self):return np.asarray(self)
            def double(self):return self.astype("d")
            def diff(self):return np.diff(self)
            @property
            def device(self):return NS(type="cpu")
        t = NS(Tensor=Host,long=np.int64,float32=np.float32,float16=np.float16,
               equal=np.array_equal,isfinite=np.isfinite,arange=lambda n,device:np.arange(n))
        with patch.object(sys,"path",[str(self.app),*sys.path]):
            from models.whisper import fit,operators
            import performance
        for mod in (fit,operators,performance):
            self.assertTrue(Path(mod.__file__).is_relative_to(self.app))
        self.assertEqual(performance.SHORT_ABI,fit.SHORT_ABI)
        self.assertEqual(operators.SHORT,(20,64,256))
        self.assertEqual(operators.FULL,(20,64,1500))
        for b in range(1,17):
            needs=operators.requirements("short144",b)
            self.assertEqual(len(needs),7)
            for item in needs:
                self.assertEqual(item.layout,(20,64,256))
                self.assertIsNotNone(operators.catalog().resolve(item,"910B3","fp16"))
        fake = NS(count=128,parts={},_solve=lambda n:n)
        self.assertEqual(fit.PositionFit.solve(fake),44)
        fake.count=127
        with self.assertRaises(ValueError):
            fit.PositionFit.solve(fake)
        pos,w=acoustic()
        params=dict(positions=pos,mass=w,q21=np.ones((31,2,1280),"f"),boost20=np.ones((32,1280),"e"),
                    gain19=np.full((32,5120),96,"e"))
        params={k:v.view(Host) for k,v in params.items()}
        with patch.dict(sys.modules,{"torch":t}):
            fit._check(params,True)
            stamp=fit.fingerprints(params)
            for item in stamp.values():item["dtype"]="torch."+item["dtype"]
            receipt=dict(parameters=stamp,algorithm=fit.SHORT_ABI,utterances=20,tokens=80)
            loaded=dict(encoder_layers=32,decoder_layers=32,projection=51866)
            reg,data=evidence()["registration"],evidence()["c256"]
            self.lib.c256_fit(reg,receipt,loaded,data)
            with self.assertRaises(self.lib.Invalid):
                self.lib.c256_fit(reg,dict(receipt,algorithm=fit.FIT_ABI),loaded,data)
            with self.assertRaises(self.lib.Invalid):
                self.lib.c256_fit(reg,receipt,dict(loaded,projection=51868),data)
            for key,at,val in (("positions",205,208),("positions",-6,1493),("mass",110,0),("mass",220,100.)):
                changed={**params,key:params[key].copy()}
                changed[key][at]=val
                with self.assertRaises(ValueError):
                    fit._check(changed,True)

    def test_readback_all_widths_and_both_log_units(self):
        import math
        with patch.object(sys,"path",[str(self.app),*sys.path]):
            import performance
        class Tensor(np.ndarray):
            def contiguous(self):return np.ascontiguousarray(self).view(Tensor)
            def numpy(self):return np.asarray(self)
            def double(self):return self.astype("d")
            def cpu(self):return self
            def detach(self):return self
            def view(self,*shape):return self.reshape(shape)
            def expand(self,*shape):return np.broadcast_to(self,shape).view(Tensor)
            def expand_as(self,x):return self.expand(*x.shape)
            def copy_(self,x):self[:]=x
            def new_tensor(self,x):return np.asarray(x,dtype=self.dtype).view(Tensor)
        def attention(width,weights):
            like=NS(size=lambda dim:width,new_zeros=lambda shape:np.zeros(shape,"e").view(Tensor))
            return self.enc_opt.Mass(None,None,like,"fa_batch_256",weights)
        t=NS(tensor=lambda vals,dtype,device:np.array(vals,dtype).view(Tensor),
             float16=np.float16,equal=np.array_equal)
        pos,mass=acoustic()
        params=dict(positions=pos.view(Tensor),mass=mass.view(Tensor))
        prior=np.array([math.log(w) for w in mass],"e")
        dec=np.tile(prior,(1,20,1,1)).view(Tensor)
        enc=NS(index8=params["positions"],mass8={b:attention(b,mass) for b in range(1,17)})
        engine=NS(torch=t,_encoder_opt=enc,_mass9=dec)
        self.assertEqual(performance.verify_attention(engine,params),evidence()["registration"]["selected"]["attention"])
        with self.assertRaisesRegex(ValueError,"requires per-model"):
            attention(1,None)
        for wrong in (dec,enc.mass8[16].bias):
            wrong[-1,19,0,248]+=1
            with self.assertRaisesRegex(ValueError,"prior"):
                performance.verify_attention(engine,params)
            wrong[-1,19,0,248]-=1

    def test_capture_route_replay_counts_only_plain_P(self):
        # Exercise the staged policy, including FC1 and G18 alternatives.
        def graph():
            return (NS(replay=lambda:None),None,NS(copy_=lambda x:None),object())
        def key(b):
            return ("pair",b,256,1280)
        widths=range(1,17)
        enc=NS(graphs={key(b):graph() for b in widths},variant="pair",meta={"calls":0,"replays":0})
        enc.orig11=lambda z:enc.graphs[key(z.size(0))][3]
        choices={b:b%2==0 for b in widths}
        policy=NS(enc=enc,request=True,ask18=True,choice=choices,switch793="A",
                  alt={key(b):graph() for b in widths if choices[b]},alt18={key(b):graph() for b in widths if b%3==0},
                  meta={"widths":{str(b):dict(count793={"A":0,"P":0},group18={"replays":0}) for b in widths}},
                  banks793={},sub795={})
        for b in range(6,17):
            base_graph=self.enc_opt.selected_bank(policy,key(b))[key(b)]
            policy.banks793[key(b)]={"A":base_graph,"P":graph()}
            policy.sub795[key(b)]="A"
        enc.graph_body=lambda z:self.enc_opt.Policy11.replay(policy,z)
        front=NS(ctrl=policy,enc=enc,pending=None,key=key,meta={"plain256":[0]*17},lead801=NS(ticket=None))
        pipe=NS(front=front,startup783="W_stage",pending=None)
        with patch.dict(sys.modules,{"enc_opt":self.enc_opt}):
            self.runtime.Queue18.select783(pipe)
        for b in widths:
            z=NS(size=lambda dim:b,shape=(b,256,1280))
            out=self.runtime.Front18.run_body(front,z,None)
            self.assertIs(out,self.enc_opt.selected_bank(policy,key(b))[key(b)][3])
            if b>=6:
                self.assertIs(out,policy.banks793[key(b)]["P"][3])
        self.assertEqual(front.meta["plain256"],[0]+[1]*16)
        paired=object()
        front.fold802=NS(run=lambda z,items:paired)
        self.assertIs(self.runtime.Front18.run_body(front,z,None),paired)
        self.assertEqual(front.meta["plain256"],[0]+[1]*16)
        self.assertEqual([policy.meta["widths"][str(b)]["count793"]["P"] for b in widths],[0]*5+[1]*11)

    def test_preview_preserves_audible_and_ending_rows(self):
        p,mass=acoustic()
        bias=(8*np.log(mass)).astype("e")
        fold=self.fold
        layout=fold.Layout(bias,p)
        self.assertEqual((fold.S,fold.H),(256,128))
        for sec,exact in ((1,54),(2,102)):
            selected,inverse,pse=layout.sub[sec]
            np.testing.assert_array_equal(selected[:exact],np.arange(exact))
            np.testing.assert_array_equal(selected[-6:],np.arange(250,256))
            np.testing.assert_array_equal(inverse[selected],np.arange(128))
            self.assertTrue((np.diff(inverse)>=0).all())
            recovered=np.bincount(inverse,weights=np.exp(bias.astype("d")/8))
            np.testing.assert_allclose(np.exp(pse.astype("d")/8),recovered,rtol=.0025)
        for n in range(1,17):
            sizes=([1,16000,16001,32000,32001,64000,1,32000]*2)[:n]
            pairs=fold.plan(sizes,"D")
            src=np.full((n,256),-1,dtype=np.int64)
            rev=src.copy()
            masks=np.full((n,2,256),np.nan,dtype="e")
            physical=layout.fill(sizes,pairs,src,rev,masks)
            self.assertEqual(physical,n-len(pairs))
            self.assertGreaterEqual(physical,min(n,6))
            restored=src[:physical].reshape(-1)[rev]
            np.testing.assert_array_equal(restored//256,np.broadcast_to(np.arange(n)[:,None],(n,256)))
            for row,pair in enumerate(pairs):
                for i,item in enumerate(pair):
                    self.assertLessEqual(sizes[item],32000)
                    target=slice(i*128,(i+1)*128)
                    self.assertTrue(np.isfinite(masks[row,i,target]).all())
                    self.assertTrue(np.isneginf(masks[row,1-i,target]).all())
            for item in set(range(n))-set(i for p0 in pairs for i in p0):
                np.testing.assert_array_equal(restored[item],np.arange(256)+item*256)
            self.assertFalse(np.isnan(masks[:physical]).any())
            self.assertTrue(np.isnan(masks[physical:]).all())

    def test_both_mix_gates_and_different_sa_symbols(self):
        # No app build receipt or executable file is produced by these
        # isolated ELF-parser fixtures. They live outside the staged app.
        with tempfile.TemporaryDirectory() as temp,patch.object(sys,"path",[str(self.live),*sys.path]):
            live = Path(temp).resolve()
            (live/"elfcheck.py").write_bytes((self.live/"elfcheck.py").read_bytes())
            sa = live/self.lib.V/"sa.so"
            sa.parent.mkdir(parents=True)
            symbols = ["decode_launch","decode12","pre16_launch","xca256_launch","movek9_256_launch"]
            sa.write_bytes(elf_fixture(3,symbols,[("__aicore_rel_binary",1,b"X"),(".aicore_binary",1,b"X")]))
            for unit,folder,modes in (("778","p778","TNKPLMSU"),("802","build802","P")):
                gate=load(self.live/("gate"+unit+".py"))
                out=live/folder
                out.mkdir()
                so=out/("lib"+unit+".so")
                log=out/"compile.log"
                log.write_text("unknown kernel info")
                with self.assertRaisesRegex(RuntimeError,"unknown kernelInfo"):
                    gate.check(out)
                log.write_text("parser fixture")
                so.write_bytes(mix_fixture(unit,modes+"X"))
                with self.assertRaises(RuntimeError):
                    gate.check(out)
                so.write_bytes(mix_fixture(unit,modes))
                gate.check(out)
            self.lib.c256_gates(live)
            sa.write_bytes(sa.read_bytes().replace(b"xca256_launch",b"xca288_launch"))
            with self.assertRaisesRegex(self.lib.Invalid,"wrong_c256_sa_abi"):
                self.lib.c256_gates(live)
            sa.write_bytes(sa.read_bytes().replace(b"xca288_launch",b"xca256_launch"))
            proof=live/"build802/gate802.json"
            changed=json.loads(proof.read_bytes())
            changed["evidence"]["metadata"].clear()
            proof.write_text(json.dumps(changed))
            with self.assertRaisesRegex(self.lib.Invalid,"wrong_c256_mix_gate"):
                self.lib.c256_gates(live)

    def test_scalar_kernels(self):
        if not KERNELS:
            self.skipTest("pass --kernels to run C++ scalar tests")
        subprocess.run([sys.executable,"-IB",str(HERE/"test_c256_kernels.py"),str(self.app),"-v"],
                       check=True,timeout=115)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app",type=Path)
    parser.add_argument("--service",type=Path)
    parser.add_argument("--kernels",action="store_true")
    opts,args=parser.parse_known_args()
    ORIGIN=opts.app.resolve(strict=True) if opts.app else None
    SERVICE=opts.service
    KERNELS=opts.kernels
    unittest.main(argv=[sys.argv[0],*args])
