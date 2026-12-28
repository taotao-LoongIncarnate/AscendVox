"""Measure actual EOS checks, bounded tails, plan identity and conservative selection."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import math
import random
from types import SimpleNamespace as NS
import statistics
import sys
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i=sys.argv.index("--stage")
    ROOT=Path(sys.argv[i+1]).resolve(strict=True)
    del sys.argv[i:i+2]
APP=ROOT/"app"
sys.path.insert(0,str(APP))
import av_paths
from models.whisper.greedy import INTERVALS,DecoderWork,bind_interval,check_work
from models.whisper.shape import identity
from offline.selection import candidates,choose_batch,combine,experiments,resolve_batch


def plan(w,k,limit=16):
    result=dict(engine="eager",batch_size=w,max_tokens=limit)
    bind_interval(result,k)
    return result


def row(length, samples=9, eos=True):
    return dict(tokens=[1]*length,samples=samples,eos=eos)


def trial_grid():
    r=dict(model_id="wsp-"+"0"*64,scope="offline_eager_batch",schema=3,device="cpu",
           app=sha256((APP/"SHA256SUMS").read_bytes()).hexdigest(),widths=[1,2],
           repeats=2,requests=5,eos_intervals=[1,2,4],trials={},selected="2x2")
    for (key,w,k),t in zip(experiments(r["widths"],r["eos_intervals"]),[10.,9.9,10.2,9.,8.5,8.9],strict=True):
        work=DecoderWork(plan(w,k))
        for _ in range(r["repeats"]+1):
            work.replay([row(4,samples=i) for i in [3,1,2,1,5]])
        r["trials"][key]=dict(model_id=r["model_id"],cache_key=identity(key),output_sha256="a"*64,
                    decoder_work=work.summary(),eligible=True,equal=True,
                    hot_s=[t]*4,warmup_s=[3.,4.],median_s=t,total_s=4*t)
    return r


class OperatorSelection(unittest.TestCase):
    def sample(self, device="910B3", schema=4):
        from offline.accelerate import profiles
        r = trial_grid()
        modes = profiles(device,schema)
        r.update(schema=schema, device=device, operator_candidates=list(modes))
        data = {}
        for i, name in enumerate(modes):
            item = data[name] = deepcopy(r["trials"][r["selected"]])
            if name != "control":
                item.update(cache_key=identity(name))
                self.set_times(item, [7. - i*(.28 if schema == 6 else .6)]*4)
        r["operators"] = dict(selected=list(modes)[-1], trials=data)
        return r, data

    @staticmethod
    def set_times(item, times):
        item.update(hot_s=times, total_s=math.fsum(times), median_s=statistics.median(times))

    def test_immutable_profiles_and_signed_reuse(self):
        from offline.accelerate import flags, profiles
        for device, step in (("cpu","static"), ("910B3","graph")):
            r, data = self.sample(device)
            a = NS(task="offline", device=device, registered=Path(r["model_id"]))
            self.assertEqual(resolve_batch(a,r), data["packed-"+step]["cache_key"])
            self.assertEqual((a.selected_width, a.eos_interval, a.encoder_attention, a.decoder_mode),
                             (2, 2, "packed", step))
            self.assertEqual(flags(profiles(device)["packed-"+step]),
                             ["--encoder-attention","packed","--decoder-mode",step])
            self.assertEqual(flags(profiles(device)["control"]), [])
            with self.assertRaises(ValueError):
                resolve_batch(NS(task="online", device=device, registered=a.registered),r)

    def test_component_gains_in_both_directions(self):
        from offline.accelerate import choose
        r, data = self.sample()
        for k in ("fused", "fused-graph"):
            data[k] = dict(eligible=False,reason="worker_failure")
        self.set_times(data["packed"], [5.]*4)
        self.set_times(data["graph"], [6.]*4)
        item = data["packed-graph"]
        for times in ([2.,2.,4.95,4.95],[6.,6.,1.,1.],[4.95]*4):
            self.set_times(item, list(times))
            self.assertEqual(choose(r,data),"packed")
        self.set_times(item,[4.]*4)
        self.assertEqual(choose(r,data),"packed-graph")
        data["graph"] = dict(eligible=False,reason="text_or_token_mismatch")
        self.assertEqual(choose(r,data),"packed")
        data["packed"] = dict(eligible=False,reason="worker_failure")
        self.assertEqual(choose(r,data),"control")

    def test_forged_operator_stage_or_device(self):
        from offline.accelerate import resolve
        for f in (lambda r,t:t.pop("packed"),lambda r,t:r["operator_candidates"].reverse(),
                  lambda r,t:t["graph"].update(cache_key=t["control"]["cache_key"]),
                  lambda r,t:t["control"].update(cache_key=identity("wrong")),
                  lambda r,t:t["graph"]["decoder_work"].update(tail_steps=-1),
                  lambda r,t:t["graph"].update(warmup_s=[True,1.]),
                  lambda r,t:t["fused"].update(output_sha256=identity("wrong")),
                  lambda r,t:r["operators"].update(selected="graph"),
                  lambda r,t:r.update(device="cpu")):
            r, data = self.sample()
            f(r,data)
            with self.subTest(f=f),self.assertRaises(ValueError):
                resolve(r)

    def test_prefill_graph_needs_its_own_gain_and_unmodified_grid(self):
        from offline.accelerate import profiles, choose, flags
        sys.path.insert(0,str(ROOT/"tools"))
        from whisper_eval.tuning import operator_grid
        r, data = self.sample(schema=5)
        modes = profiles("910B3", 5)
        self.assertEqual(list(modes.items()), list(operator_grid("910B3", 5).items()))
        self.assertEqual(len(modes),9)
        self.assertEqual(flags(modes["fused-prefill-graph"]), ["--encoder-attention", "fused",
                         "--decoder-mode", "prefill-graph"])
        self.assertEqual(modes["fused-graph"], ("fused","graph"))
        a = NS(task="offline", device="910B3", registered=Path(r["model_id"]))
        self.assertEqual(resolve_batch(a,r),data["packed-prefill-graph"]["cache_key"])
        self.assertEqual((a.encoder_attention, a.decoder_mode), ("packed","prefill-graph"))
        # Make prefill-only the unambiguous runner-up, and the others ineligible.
        for k in ("packed", "packed-graph", "packed-prefill-graph"):
            data[k] = dict(eligible=False, reason="text_or_token_mismatch")
        self.set_times(data["fused-graph"], [3.0]*4)
        self.set_times(data["prefill-graph"], [3.2]*4)
        self.set_times(data["fused-prefill-graph"], [2.,2.,2.96,2.96])
        self.assertEqual(choose(r,data),"fused-graph")
        self.set_times(data["fused-prefill-graph"], [2.,2.,2.9,2.9])
        self.assertEqual(choose(r,data),"fused-prefill-graph")
        data["fused-graph"] = dict(eligible=False,reason="worker_failure")
        self.assertEqual(choose(r,data),"prefill-graph")
        for fn in (profiles, operator_grid):
            with self.assertRaises(ValueError):
                fn("cpu",5)
        for mutate in (lambda item: item.update(schema=4),
                       lambda item: item["operator_candidates"].pop(),
                       lambda item: item["operators"]["trials"].pop("prefill-graph"),
                       lambda item: item["operators"]["trials"]["prefill-graph"].update(output_sha256=identity(0))):
            original, _ = self.sample(schema=5)
            mutate(original)
            with self.assertRaises(ValueError):
                resolve_batch(a, original)

    def test_extended_grid_separates_layout_step_and_cross_gains(self):
        from offline.accelerate import profiles, choose
        sys.path.insert(0,str(ROOT/"tools"))
        from whisper_eval.tuning import operator_grid, operator_decision
        r, data = self.sample(schema=6)
        modes = profiles("910B3", 6)
        self.assertEqual(list(modes.items()),list(operator_grid("910B3",6).items()))
        self.assertEqual(list(modes.items())[:9],list(profiles("910B3",5).items()))
        self.assertEqual(len(modes),20)
        self.assertEqual(set(modes.values()),{(x,y) for x in (None,"packed","fused","packed-nd","fused-nd")
                                              for y in (None,"graph","prefill-graph","cross-graph")})
        expected = "packed-nd-cross-graph"
        self.assertEqual(choose(r,data),expected)
        a = NS(task="offline", device="910B3", registered=Path(r["model_id"]))
        self.assertEqual(resolve_batch(a,r),data[expected]["cache_key"])
        self.assertEqual((a.encoder_attention,a.decoder_mode),("packed-nd","cross-graph"))
        for predecessor in ("packed-cross-graph","packed-nd-prefill-graph","packed-nd-graph",
                            "packed-nd","cross-graph"):
            competitor = deepcopy(data)
            t = data[expected]["hot_s"][0]
            self.set_times(competitor[predecessor],[t*2,t*2,t*1.01,t*1.01])
            for block in (False,True):
                if block:
                    competitor[predecessor] = dict(eligible=False, reason="worker_failure")
                choice = choose(r,competitor)
                self.assertNotEqual(choice,expected)
                self.assertEqual(choice,operator_decision(competitor,modes,r["trials"][r["selected"]]))
        for fn in (profiles, operator_grid):
            with self.assertRaises(ValueError):
                fn("cpu",6)
        r["schema"]=5
        with self.assertRaises(ValueError):
            resolve_batch(a,r)

    def test_signed_operator_grid_through_cli_dispatch(self):
        """The offline resolver is downstream of the shared selection reader."""
        from tempfile import TemporaryDirectory
        import json
        from select_backend import resolve
        from offline.accelerate import profiles
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "selection.json"
            for schema in (6,5,4):
                r,data = self.sample(schema=schema)
                block = json.dumps(r).encode()
                path.write_bytes(block)
                a = NS(task="offline", engine="auto", device=r["device"], registered=Path(r["model_id"]),
                       selection=path, selection_sha256=sha256(block).hexdigest())
                name = r["operators"]["selected"]
                self.assertEqual(resolve(a),data[name]["cache_key"])
                self.assertEqual((a.engine, a.selected_width, a.eos_interval),("eager",2,2))
                self.assertEqual((a.encoder_attention,a.decoder_mode),profiles(a.device,schema)[name])
                a.task = "online"
                with self.assertRaises(ValueError):
                    resolve(a)
                a.task = "offline"
                path.write_bytes(block+b" ")
                with self.assertRaises(ValueError):
                    resolve(a)
            for version in (7,0,True,6.0):
                block=json.dumps(dict(r,schema=version)).encode()
                path.write_bytes(block)
                a.selection_sha256=sha256(block).hexdigest()
                with self.assertRaises(ValueError):
                    resolve(a)

    def test_alternate_ranking_matches_runtime(self):
        from offline.accelerate import choose
        sys.path.insert(0,str(ROOT/"tools"))
        from whisper_eval.tuning import operator_grid, operator_decision
        rng=random.Random(20261226)
        for device,schema in (("910B3",6),("910B3",5),("910B3",4),("cpu",4)):
            r,data=self.sample(device,schema)
            modes=operator_grid(device,schema)
            self.assertEqual(list(modes),r["operator_candidates"])
            for _ in range(128):
                for k in modes:
                    self.set_times(data[k],[rng.randrange(1,11) for _ in range(4)])
                self.assertEqual(choose(r,data),operator_decision(data,modes,r["trials"][r["selected"]]))


class Polling(unittest.TestCase):
    def test_live_work_requires_actual_physical_widths_and_eos_counts(self):
        from models.whisper.greedy import check_online
        p = plan(4,4)
        proof = DecoderWork(p)
        proof.add([row(1),row(4)],observed=(4,8,2))
        proof.add([row(7)],observed=(4,8,2))
        item = dict(execution_plan=p,calls=3,decoder_work=proof.summary(),physical_widths={"2":1,"1":1})
        check_online(item)
        for k,v in {"host_eos_checks":3,"rows":4,"tail_steps":7,"limit":12,"interval":2,"batches":4,
                    "valid_row_steps":False}.items():
            with self.subTest(k=k), self.assertRaises(ValueError):
                check_online(dict(item,decoder_work=dict(proof.summary(),**{k:v})))
        p["decoder_trial"]={}
        item["fixed_decoder"]=dict(slots={str(k):dict(live=dict(steps=7,prefill_calls=1)) for k in (1,2)})
        check_online(item)
        item["fixed_decoder"]["slots"]["1"]["live"]["steps"] = 6
        item["fixed_decoder"]["slots"]["2"]["live"]["steps"] = 8
        with self.assertRaisesRegex(ValueError,"fixed decoder"):
            check_online(item)


    def test_joint_explicit_serial_control(self):
        self.assertEqual(candidates([1,4,2],4,4,joint=True),[1,2,4])
        self.assertEqual(candidates([1],4,4,joint=True),[1])
        self.assertEqual(candidates([2,4],4,4,joint=True),[1,2,4])
        for bad in [[1,1],[2,1,2],[1,5],[0,1],[],[True],[1,"auto"]]:
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                candidates(bad,4,4,joint=True)
        with self.assertRaises(ValueError):
            candidates([1,2],4,4)

    def test_identity_and_limits(self):
        self.assertNotIn("eos_interval",plan(1,None))
        self.assertEqual(len({plan(1,k)["graph_key"] for k in INTERVALS}),len(INTERVALS))
        self.assertEqual(plan(1,4)["graph_key"],identity(dict(engine="eager",batch_size=1,
                                                                max_tokens=16,eos_interval=4)))
        for invalid in [False,True,0,3,17,4.0,"2"]:
            with self.assertRaises(ValueError):
                plan(1,invalid)
        with self.assertRaises(ValueError):
            plan(1,8,7)
        with self.assertRaises(ValueError):
            bind_interval(dict(engine="direct",max_tokens=16),4)

    def test_measured_batch_and_incomplete_tail(self):
        work=DecoderWork(plan(3,4,11))
        rows=[row(1),row(4),row(5)]
        for wrong in (None, [4,8,2], (4.,8,2), (4,7,2), (4,8,1), (2,8,2)):
            with self.assertRaises(ValueError):
                work.add(rows,observed=wrong)
        work.add(rows,observed=(4,8,2))
        self.assertEqual(work.summary(),dict(interval=4,limit=11,batches=1,rows=3,decoder_steps=8,
                         host_eos_checks=2,tail_steps=2,row_steps=24,valid_row_steps=13,tail_row_steps=6))
        work.add([row(11,eos=False)],observed=(4,11,2))
        self.assertEqual(work.summary()["host_eos_checks"],4)
        check_work(work.summary(),width=3,interval=4,requests=4,orders=1)
        for bad in ([row(11)],[],[row(9,eos=False)],[row(1)]*4):
            with self.assertRaises(ValueError):
                work.add(bad,observed=(4,11,2))

    def test_stable_duration_replay(self):
        rng=random.Random(450)
        for i in range(650):
            w=rng.randint(1,8)
            k=rng.choice(INTERVALS)
            n=rng.randint(w,30)
            cap=rng.randint(max(k,4),256)
            rows=[row(rng.randint(1,cap-1),rng.randint(1,4)) for _ in range(n)]
            ref=DecoderWork(plan(w,k,cap))
            recorded=DecoderWork(plan(w,k,cap))
            ordered=rows if w==1 else sorted(rows,key=lambda r:-r["samples"])
            for _ in range(2):
                ref.replay(rows)
                for j in range(0,n,w):
                    batch=ordered[j:j+w]
                    end=max(len(r["tokens"])+1 for r in batch)
                    steps=next((s for s in range(k,cap+1,k) if s>=end),cap)
                    recorded.add(batch,observed=(k,steps,steps//k))
            self.assertEqual(ref.summary(),recorded.summary())
            check_work(recorded.summary(),width=w,interval=k,requests=n,orders=2)

    def test_promotion_needs_both_width_and_interval_control(self):
        r=trial_grid()
        self.assertEqual(choose_batch(r),"2x2")
        options=NS(task="offline",device="cpu",registered=Path(r["model_id"]))
        self.assertEqual(resolve_batch(options,r),identity("2x2"))
        self.assertEqual((options.selected_width,options.eos_interval,options.engine),(2,2,"eager"))
        for times in ([8.91]*4,[9.1,9.1,7.,7.],[7.,7.,10.,10.]):
            r["trials"]["2x2"].update(hot_s=times,median_s=statistics.median(times),total_s=math.fsum(times))
            self.assertEqual(choose_batch(r),"2x1")
        r=trial_grid()
        r["trials"]["2x1"]=dict(eligible=False,reason="worker_failure")
        self.assertEqual(choose_batch(r),"1x1")

    def test_tampering_and_partial_sweeps(self):
        r=trial_grid()
        for intervals in ([],[1,2],[2,4],[1,4,2],[1,True,2],[1,2,3]):
            with self.assertRaises(ValueError):
                choose_batch(dict(r,eos_intervals=intervals))
        for field in ("interval","limit","row_steps","batches","rows","valid_row_steps",
                      "decoder_steps","host_eos_checks","tail_steps","tail_row_steps"):
            bad=deepcopy(r)
            bad["trials"]["2x2"]["decoder_work"][field]+=1
            with self.subTest(field=field),self.assertRaises(ValueError):
                choose_batch(bad)
        key=r["trials"]["1x1"]
        other=deepcopy(key)
        other["decoder_work"]["rows"]-=1
        with self.assertRaises(ValueError):
            combine([key,other])
        r["trials"]["2x2"]["cache_key"]=key["cache_key"]
        with self.assertRaises(ValueError):
            choose_batch(r)

    def test_actual_torch_decode_calls(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires PyTorch CPU")
        sys.path.insert(0,str(APP/"kit/app/fullserve157"))
        from _full157.whisper_backend import Backend

        def run(k,cap,stops):
            backend=object.__new__(Backend)
            backend.args=NS(max_tokens=cap,check_every=k,no_cache=False)
            backend.torch=torch
            backend.device="cpu"
            backend.eos=0
            backend.suppress=[3]
            backend.first=[0]
            submitted=[]
            inspected=[]
            def decoder(**kwargs):
                submitted.append(kwargs["input_ids"].tolist())
                logits=torch.zeros(len(stops),1,4)
                logits[:,0,3]=100
                for i,start in enumerate(stops):
                    logits[i,0,0 if len(submitted)==start else 1]=9
                return NS(last_hidden_state=logits,past_key_values=())
            backend.model=NS(model=NS(decoder=decoder),proj_out=lambda x:x)
            real=torch.Tensor.item
            def readback(self,*a):
                inspected.append(len(submitted))
                return real(self,*a)
            with patch.object(torch.Tensor,"item",readback):
                answer=backend.decode(None,[[1,2]]*len(stops))
            self.assertEqual(inspected,list(range(k,len(submitted)+1,k)))
            self.assertEqual(backend._eos_work,(k,len(submitted),len(inspected)))
            for n,inputs in enumerate(submitted[1:],start=1):
                for i,stop in enumerate(stops):
                    self.assertEqual(inputs[i],[int(n<stop)])
            DecoderWork(plan(len(stops),k,cap)).add([dict(tokens=t,eos=done) for t,done in answer],
                                                   observed=backend._eos_work)
            return answer

        for stops in ([2,3,5],[2,7,11],[2,13,20],[16,16,16]):
            reference=run(1,17,stops)
            for k in INTERVALS[1:]:
                self.assertEqual(run(k,17,stops),reference)


if __name__=="__main__":
    unittest.main(verbosity=2)
