"""Exercise offline trial ordering, conservative promotion and selection reuse."""
import copy
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    index = sys.argv.index("--stage")
    ROOT = Path(sys.argv[index+1]).resolve(strict=True)
    del sys.argv[index:index+2]
sys.path.insert(0, str(ROOT/"app"))
import av_paths
from offline.selection import candidates, choose_batch, check_trial, combine
from select_backend import resolve


def trial(times, width=1):
    return dict(eligible=True, equal=True, hot_s=times, warmup_s=[3.,4.],
                model_id="wsp-"+"a"*64, cache_key=str(width)*64, output_sha256="f"*64,
                median_s=statistics.median(times), total_s=math.fsum(times))


def report():
    b=trial([5.,5.,5.,5.])
    return dict(schema=2, device="cpu", app=sha256((ROOT/"app/SHA256SUMS").read_bytes()).hexdigest(),
                model_id=b["model_id"], widths=[1,2,4], requests=5, repeats=2, selected="2",
                scope="offline_eager_batch",
                trials={"1":b, "2":trial([4.,4.,4.,4.],2), "4":trial([4.,4.,5.01,5.],4)})


class Tuning(unittest.TestCase):
    def test_no_implicit_oversize_or_duplicate_candidates(self):
        self.assertEqual(candidates(None,5,16), [1,2,4,5])
        self.assertEqual(candidates(None,7,1),[1])
        self.assertEqual(candidates([3,2],7,1),[1,2,3])
        self.assertEqual(candidates(None,1000,16),[1,2,4,8,16])
        for option in [[],[0],[1],[6],[True],[2,2],["auto"]]:
            with self.assertRaises(ValueError):
                candidates(option,5,16)

    def test_timing_totals_are_portable_and_still_exact(self):
        # Plain sum changed from left-fold to compensated in CPython 3.12.
        # These four representable durations distinguish the two totals.
        left, right = trial([.1, .1]), trial([.1, .3])
        left["warmup_s"] = right["warmup_s"] = 3.
        item = combine([left, right])
        self.assertEqual(item["total_s"], .6)
        r = report()
        r.update(widths=[1], trials={"1":item}, selected="1")
        self.assertEqual(choose_batch(r),"1")
        item["total_s"] = math.nextafter(.6, math.inf)
        with self.assertRaisesRegex(ValueError,"trial evidence"):
            choose_batch(r)

    def test_both_directions_and_margin_are_required(self):
        r=report()
        self.assertEqual(choose_batch(r),"2")
        for times in ([4.,4.,5.,5.],[5.,5.,2.,2.],[4.95]*4,[4.,5.,5.,4.],[5.1]*4):
            r["trials"]["2"]=trial(list(times),2)
            self.assertEqual(choose_batch(r),"1")
        r["trials"]["4"]=trial([3.5]*4,4)
        self.assertEqual(choose_batch(r),"4")
        r["trials"]["4"]=dict(eligible=False,reason="text_or_token_mismatch")
        self.assertEqual(choose_batch(r),"1")

    def test_reject_relabelled_or_unpaired_timings(self):
        for update in [dict(equal=False),dict(hot_s=[4.]),dict(eligible=1),dict(cache_key="x"),
                       dict(total_s=100),dict(output_sha256="a"*64),dict(model_id="x"),
                       dict(warmup_s=[0,1]),dict(hot_s=[1,2,math.inf,1]),dict(hot_s=[True]*4)]:
            r=report()
            r["trials"]["2"].update(update)
            with self.assertRaises(ValueError):
                choose_batch(r)
        for update in (dict(widths=[True,2,4]),dict(widths=[1,2,3]),dict(repeats=3),dict(requests=2)):
            with self.assertRaises(ValueError):
                choose_batch(dict(report(),**update))
        r=report()
        r["trials"]["1"]=dict(eligible=False)
        with self.assertRaises(ValueError):
            choose_batch(r)

    def test_failure_and_nondeterminism_exclude_one_candidate(self):
        entry=dict(trial([1.,2.]),warmup_s=6.)
        self.assertEqual(combine([entry,entry])["hot_s"],[1.,2.,1.,2.])
        for other in (dict(failure=2),dict(entry,equal=False),dict(entry,output_sha256="a"*64)):
            self.assertFalse(combine([entry,other])["eligible"])
        with self.assertRaises(ValueError):
            combine([entry,dict(entry,cache_key="c"*64)])

    def test_exclusively_offline_and_signed_for_this_model_and_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"selection.json"
            r=report()
            name=Path(tmp)/r["model_id"]
            def select(obj,**overrides):
                p.write_text(json.dumps(obj))
                opts=dict(task="offline",engine="auto",registered=name,selection=p,device="cpu",
                          selection_sha256=sha256(p.read_bytes()).hexdigest())
                a=NS(**dict(opts,**overrides))
                return resolve(a),a
            key,a=select(r)
            self.assertEqual((key,a.engine,a.selected_width),("2"*64,"eager",2))
            for args in (dict(task="online"),dict(task="verify-model"),dict(registered=Path(tmp)/"other"),
                         dict(device="910B3"),dict(selection_sha256="0"*64)):
                with self.assertRaises(ValueError):
                    select(r,**args)
            for bad in (dict(selected="4"),dict(scope="online"),dict(app="c"*64),dict(schema=2.0)):
                with self.assertRaises(ValueError):
                    select(dict(r,**bad))

    def test_verify_physical_widths_after_tail_and_timing_chain(self):
        plan=dict(engine="eager",batch_size=2,batch_request=2)
        summary=dict(model="w",plain_eager=True,engine="eager",execution_plan=plan,ready_ns=4,
                     orders=[dict(begin=5,finish=10,policy="duration",success_samples=3),
                             dict(begin=11,finish=15,policy="duration",success_samples=3)],
                     exit_ns=15,physical_widths={"1":2,"2":2},calls=6)
        receipts={"summary.json":summary,"metadata.json":dict(execution_plan=plan)}
        with patch("offline.selection.score",return_value=({},[])), \
                patch("offline.selection.load",side_effect=lambda p:receipts[p.name]):
            def check():
                check_trial(ROOT,"w",2,[(0,"x","fr",1)]*3,1,None,"cpu")
            check()
            for bad in [dict(physical_widths={"1":6}),dict(calls=4),dict(ready_ns=11),
                        dict(exit_ns=12),dict(plain_eager=False),dict(model="other")]:
                receipts["summary.json"]=dict(summary,**bad)
                with self.assertRaises(ValueError):
                    check()
            receipts["summary.json"]=copy.deepcopy(summary)
            receipts["summary.json"]["orders"][1]["begin"]=6
            with self.assertRaises(ValueError):
                check()


if __name__=="__main__":
    unittest.main(verbosity=2)
