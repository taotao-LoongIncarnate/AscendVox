"""Local regression tests for the high-throughput registration boundary.

Standard library only. Test cards are in-memory contract fixtures. They bypass
neither model_registry.verify nor native startup in any service entry point.
"""
import contextlib
import json
import math
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import tempfile
import unittest
from unittest import mock
import wave

sys.dont_write_bytecode = True
APP = Path(__file__).resolve().parents[1]/"app"
sys.path.insert(0, str(APP))
from model_shape import ABI, identity
import fast807
from live812.c288.engine.b2_round2.v11.enc_opt import selected_bank
from live812.calibration812 import load
import performance as perf
import performance_check as pc
import registered_rank as rank


def wav(root, i, n=32000):
    path = root/f"w{i}.wav"
    with wave.open(str(path), "wb") as f:
        f.setparams((1,2,16000,0,"NONE","NONE"))
        f.writeframes(i.to_bytes(2,"little")*2+bytes(2*n-4))
    return path


def new_card(snap):
    files = {"model.safetensors": "e"*64,"tokenizer.json": "f"*64}
    for name in files:
        (snap/name).write_bytes(b"metadata unit-test fixture only")
    return dict(model_id="lv3-"+"a"*64,files=files,tensor_schema_sha256="3"*64,
                elements=0,tensor_count=0,spec=dict(vocab=51866,geometry=asdict(ABI),
                eos=50257,first=[220,50257],suppress=[12,50258],space=220,
                tied=True,lexical_extensions=False,prompts={"fr":[50258,50265,50360,50364]}))


def order(path, n=10, *, lang="fr", ext="wav"):
    rows=[dict(path=f"w{i}.{ext}", language=lang, request_id=f"request{i}") for i in range(1,n+1)]
    path.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")
    return path


class ModelBoundary(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name).resolve()
        self.snap=self.root/"reg"/"snap"
        self.snap.mkdir(parents=True)
        self.card=new_card(self.snap)
        self.cal=self.root/"cal"
        self.cal.mkdir()
        self.rows=[]
        for i in range(1,45):
            p=wav(self.cal,i,32000 if i<=24 else 64001)
            self.rows.append(json.dumps({"language":"fr","audio":p.name}))
        self.write()
        self.addCleanup(load.cache_clear)

    def write(self):
        (self.cal/"manifest.jsonl").write_text("\n".join(self.rows)+"\n",encoding="utf-8")

    def plan(self, name="short144", **kw):
        return perf.Performance(self.card,self.snap,self.root/"run",self.cal,name,**kw)

    def test_graph_identity_and_fresh_calibration(self):
        a=self.plan()
        keys = [a.plan["graph_key"], self.plan("fast").plan["graph_key"],
                self.plan(fallback=True).plan["graph_key"]]
        self.assertEqual(keys[0],self.plan().plan["graph_key"])
        self.assertEqual((a.route,self.plan("fast").route),("W_stage,D","DHI"))
        self.assertFalse(a.files_only()["device_verified"])
        self.card["files"]["model.safetensors"]="1"*64
        keys.append(self.plan().plan["graph_key"])
        self.card["spec"]["suppress"].append(13)
        keys.append(self.plan().plan["graph_key"])
        self.card["spec"]["prompts"]["fr"][1]+=1
        keys.append(self.plan().plan["graph_key"])
        wav(self.cal,1,32100)
        b=self.plan()
        self.assertNotEqual(a.data.digest,b.data.digest)
        keys.append(b.plan["graph_key"])
        self.assertEqual(len(keys),len(set(keys)))
        self.assertFalse((self.root/"run").exists())

    def test_prefill_and_incremental_log_mass(self):
        import runpy
        root=APP/"live812/c288/engine/b2_round2/v11"
        with mock.patch.dict(sys.modules,{"torch_npu":NS(),"b2_fast":NS(FastStep=object)}):
            prior=runpy.run_path(str(root/"extra.py"))["_decoder_log_mass"]
        # The pinned branch still supplies the exact original FP16 constants.
        fixed=prior(NS())
        self.assertEqual(len(fixed),288)
        self.assertAlmostEqual(sum(map(math.exp,fixed)),1500,places=2)
        raw=[1.]*206+[1288./76]*76+[1.]*6
        owner=NS(registration=NS(values=mock.Mock(return_value={"mass":NS(tolist=lambda:raw)})))
        self.assertEqual(prior(owner),list(map(math.log,raw)))
        owner.registration.values.assert_called_once_with(owner,"short144")
        raw[-1]=0.
        with self.assertRaisesRegex(ValueError,"decoder mass"):
            prior(owner)

    def test_exclusive_and_wrong_owner(self):
        a,b=self.plan(),self.plan("fast")
        with a.scope():
            with self.assertRaisesRegex(ValueError,"clean worker"), b.scope():
                self.fail("a second model ran inside the owner")
            self.assertIs(perf.active(),a)
            with self.assertRaisesRegex(ValueError,"wrong native owner"):
                a.values(object(),"short144")
            with self.assertRaises(ValueError):
                a.data_for(self.cal/"w1.wav")
        self.assertIsNone(perf.active())
        a.owner=object()
        with self.assertRaises(ValueError),a.scope():
            self.fail("reusing a loaded owner")

    def test_bad_model_is_not_forced_into_native_code(self):
        self.assertEqual(perf.reasons(self.card),[])
        old=self.card["spec"].copy()
        self.card["spec"]["vocab"]=51868
        self.assertFalse(perf.reasons(self.card))
        for key, value in (("vocab",51867),("lexical_extensions",True),("tied",False),
                           ("space",30),("eos",23)):
            self.card["spec"]=dict(old,**{key:value})
            self.assertTrue(perf.reasons(self.card))
            for name in ("short144","fast"):
                with self.assertRaisesRegex(ValueError,"ABI unavailable"):
                    self.plan(name)

    def test_malformed_calibration(self):
        row=self.rows[0]
        for bad in (self.rows[1],row.replace("fr","de"),row.replace("w1.wav","../reg/snap/model.safetensors")):
            self.rows[0]=bad
            self.write()
            with self.assertRaises(ValueError):
                self.plan()
        self.rows[0]=row
        self.write()
        wav(self.cal,1,32000).write_bytes(wav(self.cal,0).read_bytes())
        with self.assertRaisesRegex(ValueError,"constant"):
            self.plan()

    def test_data_separation(self):
        a=self.plan()
        order(self.cal/"order",1)
        with self.assertRaisesRegex(ValueError,"overlap"):
            pc.samples(self.cal/"order",a)
        wav(self.root,1,35325)
        pool=pc.samples(order(self.root/"order",1),a)
        self.assertEqual(len(pool),1)
        self.assertEqual(pool[0][1],"fr")

    def test_rank_eligibility(self):
        path=self.root/"order"
        def eligible(n,**kw):
            return fast807.eligible([order(path,n,**kw)],self.card["model_id"],["fr"])
        self.assertTrue(eligible(10))
        self.assertFalse(eligible(9))
        self.assertFalse(eligible(10,lang="en"))
        self.assertFalse(eligible(10,ext="pcm"))

    def test_native_tensor_ownership(self):
        a=self.plan()
        engine=NS(snapshot=a.ctx.snapshot)
        data=object()
        a.result={"parameters":"original"}
        a.params={"parameters":data}
        with a.scope(), mock.patch("core.quantization.fingerprints",return_value="original") as stamp:
            a.owner=engine
            self.assertIs(a.values(engine,"short144"),a.params)
            with self.assertRaises(ValueError):
                a.values(engine,"fast")
            stamp.return_value="replacement"
            with self.assertRaises(ValueError):
                a.values(engine,"short144")
            stamp.return_value="original"
            engine.snapshot=dict(engine.snapshot,weights_sha256="other")
            with self.assertRaises(ValueError):
                a.values(engine,"short144")
        with self.assertRaises(ValueError):
            a.values(engine,"short144")


class Dispatch(unittest.TestCase):
    def test_every_measured_graph_can_be_selected(self):
        for width in range(1,17):
            key=("pair",width,288,1280)
            for fc,group,expected in ((True,True,"both"),(True,False,"fc"),
                                      (False,True,"both"),(False,False,"orig")):
                policy=NS(choice={width:fc},enc=NS(graphs={key:"orig"}),alt={key:"fc"},
                          alt18={key:"both"} if group else {})
                self.assertEqual(selected_bank(policy,key)[key],expected)

    def test_context_restoration(self):
        module=NS(MODEL="original")
        with self.assertRaises(RuntimeError):
            with rank._bindings(module,MODEL="fresh"):
                self.assertEqual(module.MODEL,"fresh")
                raise RuntimeError("simulated startup failure")
        self.assertEqual(module.MODEL,"original")
        with self.assertRaises(AttributeError),rank._bindings(module,MODEL="other",unknown=99):
            self.fail("unrecognized binding")
        self.assertEqual(module.MODEL,"original")


class Verification(unittest.TestCase):
    def test_full_batch_comparison_requires_matching_inputs_and_actual_use(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            (folder/"outputs").mkdir()
            def write(name, value):
                (folder/name).write_text(json.dumps(value)+"\n",encoding="utf8")
            b=NS(key="fine", sha="own", plan={"graph_key":"graph"}, data=NS(digest="clips"), denied=set())
            pair={"model_id":"fine","weights_sha256":"own","graph_key":"graph",
                  "calibration_key":"fresh","profile":"fast"}
            order=dict(count=1,failed=0,empty=0,begin=10**9,finish=2*10**9,valid_audio_s=2.,
                       elapsed_s=1.,complete_x=2.,engine807=dict(choice="DHI",order_calls=30,
                       encoder_fc1={"calibration":"proof"}))
            summary=dict(model="fine",weights_sha256="own",calibration_key="fresh",orders=[order],
                         stopped_cleanly=True,new_calibration=True,source_calibration="clips",
                         start_ns=0,ready_ns=1,end_ns=2*10**9)
            write("summary.json",summary)
            write("performance-ready.json",dict(**pair,route="DHI",native_ready=True,calibration_inputs="clips"))
            write("performance-calibration.json",dict(**pair,inputs="clips",parameters={"fc1":{"sha256":"proof"}}))
            write("loaded.json",dict(model_id="fine",probe_sha256="readback",device="npu"))
            output=dict(request_id="x",language="fr",samples=32000,index=0,ok=True,eos=True,
                        text="deux",tokens=[1],pcm_sha256="raw")
            def run(**changes):
                write("outputs/000.jsonl",dict(output,**changes))
                return pc.compare_order(b,[("x","fr",32000,{32000:(None,"raw")})],folder,0,
                                        {0:("un",(2,))},{"x":["un"]},"readback")
            result=run()
            self.assertEqual(result["batch_x"],2.)
            self.assertEqual(result["cold_first_order_x"],1.)
            self.assertEqual(result["by_language"]["fr"]["wer_percent"],100)
            self.assertEqual(result["by_language"]["fr"]["native_wer_percent"],0)
            for change in (dict(index=1),dict(eos=False),dict(tokens=[]),dict(text=" "),
                           dict(language="en"),dict(pcm_sha256="wrong"),dict(request_id="y")):
                with self.assertRaises(ValueError):run(**change)
            for changed in (dict(model="old"),dict(calibration_key="old"),
                            dict(orders=[dict(order,complete_x=20)])):
                write("summary.json",dict(summary,**changed))
                with self.assertRaises(ValueError):run()
            order["engine807"]["order_calls"]=0
            write("summary.json",summary)
            with self.assertRaisesRegex(ValueError,"DHI"):run()

    def test_scheduling_and_draft(self):
        events=pc.schedule([32000,35533,64000],144,30)
        self.assertEqual(len({r[1:3] for r in events}),144)
        self.assertEqual(events,sorted(events))
        self.assertEqual(events,pc.schedule([32000,35533,64000],144,30))
        self.assertNotEqual(events,pc.schedule([32000,35533,64000],144,30,seed=1224))
        event=(3.,0,0,3,0,48000,False,True)
        h=[(2,20000,1.,[1]),(3,16000,2.,list(range(16))),(3,32000,3.01,[4])]
        self.assertEqual(pc.prior(h,event),list(range(12)))
        self.assertEqual(pc.prior(h[-1:],event),[])

    def test_response(self):
        bound=NS(key="new",denied={0},route="W_stage,D")
        data=dict(request_id="id",port773=3120,language="ha",pcm_sha256="abc",model_id="new",
                  preview804=False,ok=True,eos=True,truncated=False,text="word",tokens=[1,2],
                  token_count=2,tokens9=[1,2],accepted9=1,fold802=["D",6,1,-1],new_shape=False,
                  wide22=True,cube19=True,w10=True,over18={"mode":"fast"})
        def check(**updates):
            return pc.check_response(dict(data,**updates),"id",3120,"ha","abc",True,[1],bound)
        self.assertEqual(check(),[1,2])
        for change in (dict(accepted9=2),dict(fold802=["A",6,1,-1]),dict(fold802=["D",6,1,0]),
                       dict(preview804=True),dict(text=" "),dict(tokens=[1,0],tokens9=[1,0]),
                       dict(model_id="old"),dict(language="ig"),dict(eos=False),dict(new_shape=True)):
            with self.assertRaises(ValueError):
                check(**change)

    def test_window_outliers_and_missing_finals(self):
        events=pc.schedule([40400],4,60)
        pool=[("example","ha",40400,None)]
        def reply(x):
            return (x[0]+.1,x[0],None,("result",(2,)),True,False)
        rows=list(map(reply,events))
        def measures():
            return pc.metrics(events,rows,pool,60,{0:("result",(2,))},{"example":["result"]})
        result=measures()
        self.assertTrue(result["timing_pass"])
        self.assertEqual(result["paired_pass"],2)
        self.assertEqual(result["by_language"]["ha"]["wer_percent"],0)
        for j,x in enumerate(events):
            if x[0]>=30 and x[1]==1 and x[6]:
                rows[j]=(x[0]+.121,*rows[j][1:])
        self.assertEqual(measures()["paired_pass"],1)
        for j,x in enumerate(events):
            if x[7]:
                rows[j]=(x[0]+.2,x[0],"http_422",None,False,False)
        result=measures()
        self.assertFalse(result["timing_pass"])
        self.assertEqual(result["by_language"]["ha"]["missing_clips"],1)
        self.assertNotIn("wer_percent",result["by_language"]["ha"])


if __name__=="__main__":
    unittest.main()
