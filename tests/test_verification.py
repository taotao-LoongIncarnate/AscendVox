"""Try to obtain false acceptance from mismatched inputs, weights or runtime evidence."""
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import wave

ROOT=Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i=sys.argv.index("--stage")
    ROOT=Path(sys.argv[i+1]).resolve(strict=True)
    del sys.argv[i:i+2]
sys.path.insert(0,str(ROOT/"app"))
import offline752
from calibration import audio,apply,check_binding,executed,all_hits
from core.graph import runtime_key
from offline.planner import plan
from select_backend import check_load, check_output, choose, inputs, read_selection


class Verification(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.order=self.root/"order.jsonl"
        self.clip=self.root/"clip.wav"
        self.pcm=bytes(range(64))*50
        self.pin=sha256(self.pcm).hexdigest()
        self.write(self.pcm)
        self.use(self.pin.upper())

    def write(self,pcm):
        with wave.open(str(self.clip),"wb") as out:
            out.setparams((1,2,16000,0,"NONE","NONE"))
            out.writeframes(pcm)

    def use(self,pin):
        self.order.write_text(json.dumps(dict(request_id="a",path="clip.wav",language="en",
                                               pcm_sha256=pin))+"\n",encoding="utf8")

    def test_reject_same_size_substitution_between_routing_and_execution(self):
        rows,tasks=offline752.ingest(self.order,["en"])
        self.assertEqual(inputs(self.order,["en"]),[(0,"a","en",1600,self.pin)])
        self.write(self.pcm[::-1])
        with self.assertRaisesRegex(ValueError,"pcm_digest_changed"):
            offline752.read_request(*tasks[0])
        self.assertEqual(rows[0]["pcm_sha256"],sha256(self.pcm[::-1]).hexdigest())
        with self.assertRaisesRegex(ValueError,"pcm_digest_changed"):
            list(audio(self.order,["en"]))
        with self.assertRaisesRegex(ValueError,"pcm_digest_changed"):
            inputs(self.order,["en"])

    def test_batch_planner_honors_digest_and_keeps_row_error(self):
        owner=NS(LANGS=["en"],signature=lambda fp:os.fstat(fp.fileno()).st_size,
                 check_wave=lambda f:f.getnframes(),arrange=lambda rows,by_language:(rows,[]),
                 Row=lambda *args:args)
        for pin,message in [(self.pin,None),("0"*64,"pcm_digest_changed"),("bad","invalid_pcm_sha256")]:
            self.use(pin)
            rows,order,widths,items=plan(owner,self.order,False,1)
            self.assertEqual(len(order),int(message is None))
            if message:self.assertEqual(rows[0]["error"],message)

    def test_evidence_covers_the_exact_samples_not_just_length(self):
        target=inputs(self.order,["en"])[0]
        row=dict(index=0,request_id="a",language="en",samples=1600,pcm_sha256=self.pin,
                 ok=True,error=None,eos=True,text="word",tokens=[391])
        self.assertEqual(check_output(row,target),target)
        for mismatch in (dict(pcm_sha256="a"*64),dict(index=False),dict(samples=1600.0),
                         dict(text="  "),dict(tokens=[True]),dict(error="timeout"),dict(eos=False)):
            with self.assertRaises(ValueError):
                check_output(dict(row,**mismatch),target)

    def test_cannot_relabel_cpu_receipts_as_npu_or_edit_execution_plan(self):
        runtime=dict(code_sha256="a"*64)
        p=dict(model_id="m",device="cpu",engine="eager",dtype="float16",threads=1)
        code=runtime_key("whisper",p,runtime)
        meta=dict(cache_key=code,model="m",runtime=runtime,execution_plan=p)
        load=dict(cache_key=code,model_id="m",device="cpu",dtype="float16",probes=5,parameters_checked=167)
        (self.root/"loaded.json").write_text(json.dumps(load))
        (self.root/"metadata.json").write_text(json.dumps(meta))
        self.assertEqual(check_load(self.root,"m","cpu"),load)
        with self.assertRaisesRegex(ValueError,"receipt"):
            check_load(self.root,"m","910B3")
        p["threads"]=2
        (self.root/"metadata.json").write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError,"receipt"):
            check_load(self.root,"m","cpu")

    def test_cannot_win_by_changing_summary_or_reference(self):
        def trial(times):
            return dict(hot_s=times,median_s=median(times),total_s=sum(times),eligible=True,
                        equal=True,output_sha256="b"*64,model_id="m")
        baseline=trial([3.,3.,3.])
        candidate=trial([2.,2.,2.])
        self.assertEqual(choose(dict(native=baseline,direct=candidate)),"direct")
        with self.assertRaisesRegex(ValueError,"calibrated"):
            choose(dict(native=baseline,calibrated=candidate))
        active=dict(candidate,calibrated=True,layers=[0],status="accepted")
        self.assertEqual(choose(dict(native=baseline,calibrated=active)),"calibrated")
        for layers in ([],[1,1],[True],[-1],[32]):
            with self.assertRaises(ValueError):
                choose(dict(native=baseline,calibrated=dict(active,layers=layers)))
        for bad in (dict(median_s=1.),dict(total_s=1.),dict(output_sha256="c"*64),dict(model_id="n"),
                    dict(hot_s=[0.,1.,2.]),dict(hot_s=[float("inf")]*3),dict(equal=False)):
            with self.assertRaises(ValueError):
                choose(dict(native=baseline,direct=dict(candidate,**bad)))

    def test_selection_is_bounded_and_hashes_decoded_bytes(self):
        p=self.root/"selection.json"
        raw=b'{"schema":1}'
        p.write_bytes(raw)
        pin=sha256(raw).hexdigest()
        self.assertEqual(read_selection(p,pin),{"schema":1})
        with self.assertRaises(ValueError):
            read_selection(p,"0"*64)
        link=self.root/"other.json"
        link.symlink_to(p)
        with self.assertRaises(ValueError):
            read_selection(link,pin)
        for bad in (b'{"schema":1,"schema":2}',b'{}'+b' '*(4<<20)):
            p.write_bytes(bad)
            with self.assertRaises(ValueError):
                read_selection(p,sha256(bad).hexdigest())

    def test_bound_calibration_is_a_snapshot_not_a_live_counter(self):
        loaded=dict(model_id="wsp-"+"1"*64,cache_key="c"*64)
        context=NS(loaded=dict(loaded),key=loaded["model_id"],run=self.root,runtime={},
                   cache_key=loaded["cache_key"],plan=dict(engine="eager",weights_sha256="f"*64,graph_key="a"*64))
        state=dict(active=True,status="int8",sha256=self.pin,fingerprint="d"*64,selected_layers=[1,2],
                   hits=0,bypassed=0,fallback_count=0,install_ms=1.25)
        with patch("calib813.install",return_value=state):
            current=apply(context,object(),profile=self.root,pin=self.pin)
        current["hits"]=4
        current["selected_layers"].clear()
        self.assertEqual(context.loaded["calibration"]["hits"],0)
        self.assertEqual(context.loaded["calibration"]["selected_layers"],[1,2])
        evidence=dict(bound_model=context.loaded,plain_eager=False)
        check_binding(self.root,evidence,loaded,calibrated=True)
        for bad in (dict(plain_eager=True),dict(bound_model=loaded),
                    dict(bound_model=dict(context.loaded,cache_key="d"*64))):
            with self.assertRaises(ValueError):
                check_binding(self.root,dict(evidence,**bad),loaded,calibrated=True)
        with self.assertRaises(ValueError):
            check_binding(self.root,evidence,loaded,calibrated=False)
        (self.root/"applied.json").write_text(json.dumps(current))
        with self.assertRaises(ValueError):
            check_binding(self.root,evidence,loaded,calibrated=True)

    def test_calibration_must_cover_every_call(self):
        state=dict(active=True,status="int8",sha256=self.pin,fingerprint="d"*64,selected_layers=[1,2],
                   hits=0,bypassed=0,fallback_count=0,install_ms=1.25)
        (self.root/"applied.json").write_text(json.dumps(state))
        end=dict(state,hits=4)
        final=self.root/"calibration-final.json"
        final.write_text(json.dumps(end))
        self.assertTrue(executed(self.root,self.pin,4,[1,2]))
        self.assertFalse(executed(self.root,self.pin,4,[0,2]))
        self.assertFalse(executed(self.root,"e"*64,4,[1,2]))
        self.assertFalse(all_hits(dict(state,hits=True),self.pin,1))
        for bad in (None,[],0,"int8"):
            self.assertFalse(all_hits(bad,self.pin,1))
        self.assertFalse(all_hits(state,self.pin,False))
        for mutation in (dict(active=False),dict(status="native"),dict(hits=3),dict(hits=5),
                         dict(selected_layers=[]),dict(selected_layers=[1,3]),dict(sha256="c"*64),
                         dict(bypassed=1),dict(fallback_count=1),dict(fingerprint="9"*64)):
            final.write_text(json.dumps(dict(end,**mutation)))
            self.assertFalse(executed(self.root,self.pin,4,[1,2]),mutation)

    def test_no_layer_win_is_a_valid_but_ineligible_trial(self):
        installed=dict(active=False,status="native",reason="no_layer_win",selected_layers=[],sha256=self.pin)
        receipt=dict(model_id="m")
        (self.root/"applied.json").write_text(json.dumps(installed))
        (self.root/"calibration-final.json").write_text(json.dumps(dict(active=False,status="native",selected_layers=[])))
        check_binding(self.root,dict(bound_model=dict(receipt,calibration=installed),plain_eager=False),
                      receipt,calibrated=True)
        self.assertFalse(executed(self.root,self.pin,2,[]))


if __name__=="__main__":
    unittest.main(verbosity=2)
