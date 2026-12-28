"""Run the packaged entry point under -IBS against a local Direct protocol fixture."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave

TOOLS = Path(__file__).resolve().parents[1] / "tools"
ID = "wsp-" + "a"*64

DIRECT = r'''
import hashlib, json, os, sys, time
started=time.monotonic_ns()
from pathlib import Path
home = Path(os.environ["ASCENDVOX_HOME"])
case = os.environ["TEST_CASE"]
arg = lambda k: sys.argv[sys.argv.index(k)+1]
dump = lambda p,d: p.write_text(json.dumps(d))
manifest = Path(arg("--manifest"))
order = list(map(json.loads, manifest.read_bytes().splitlines()))
mid = arg("--expect-id")
assert Path(arg("--registered")).name == mid
name = ("prepare" if sys.argv[1] == "prepare-short" else "fitted" if "--short-profile" in sys.argv
        else "graded" if "--short-window" in sys.argv else "ordinary")
with (home/"calls").open("a") as f:
    f.write(name+"\n")
result = dict(ok=True, model_id=mid, release_id="local-test")
if name=="prepare":
    assert len(order)==4
    digest = hashlib.sha256("".join(row["pcm_sha256"] for row in order).encode()).hexdigest()
    folder = home/"fit here"
    folder.mkdir()
    path = folder/"short-profile.json"
    dump(path, dict(model_id=mid, teacher_rows=4, method="position_fit4_v1", calibration_sha256=digest))
    pin = hashlib.sha256(path.read_bytes()).hexdigest()
    result.update(run=str(folder),short_profile=str(path),short_profile_sha256=pin,
                  calibration_sha256=digest if case!="wrongfit" else "c"*64,teacher_rows=4)
else:
    requested = int(arg("--short-batch-size")) if "--short-batch-size" in sys.argv else None
    assert name != "ordinary" or requested is None
    width = min(requested or 8,len(order)) if name!="ordinary" else len(order)
    preview = case.startswith("prefix")
    sizes = [16000,32000,48000,64000,16000,32000,48000,48001] if preview else [16000]*len(order)
    assert len(order)==len(sizes)
    if preview:
        for i,(row,n) in enumerate(zip(order,sizes)):
            assert row["request_id"]==f"{i//4}-{n}"
            if i not in (3,7):
                part = Path(row["path"]).read_bytes()
                assert part == bytes([4+i//4,0])*n and hashlib.sha256(part).hexdigest()==row["pcm_sha256"]
    run = home/"runs"/("20261226-122000-batch-"+name[0]*6+f"{width:02d}")
    folder = run/"batch"
    output = folder/"outputs/000.jsonl"
    output.parent.mkdir(parents=True)
    (run/"pinned.jsonl").write_bytes(manifest.read_bytes())
    print(f"物理卡 1，运行记录保存在 {run}",file=sys.stderr)
    broken = name=="fitted" and case=="partial"
    bad_prefix = name=="graded" and case in ("prefix-eos","prefix-missing")
    lost_final = name=="fitted" and case=="prefix-missing"
    with output.open("w") as f:
        for i, row in enumerate(order):
            if i and broken:
                break
            if preview and i not in (3,7):
                if bad_prefix and i==1 and case=="prefix-missing":
                    continue
                failed = bad_prefix and i==1
                text = " " if not i else "preview only"
                f.write(json.dumps(dict(row,index=i,samples=sizes[i],eos=not failed,ok=not failed,
                                        error="no_eos" if failed else None,text=text))+"\n")
                continue
            if lost_final and i==7:
                continue
            text = ["hello"]*([200,20][i//4 if preview else min(1,i)])
            if not preview and (name,i) in (("graded",1),("fitted",0)):
                text[0]="oops"
            if case=="ordinary-missed" and name=="ordinary" and i:
                text[0]="oops"
            if case=="empty" and name=="ordinary" and i:
                text=[]
            f.write(json.dumps(dict(row,index=i,samples=sizes[i],eos=not broken,ok=True,error=None,text=" ".join(text)))+"\n")
    if broken or bad_prefix or lost_final:
        sys.exit(2)
    frontend = "full" if name=="ordinary" else "npu-dft"
    plan = dict(model_id=mid,device="910B3",batch_size=width,eager_frontend=frontend,engine="eager")
    batches,tail=divmod(len(order),width)
    physical={str(width):batches}
    if tail:
        physical[str(tail)]=1
    if name!="ordinary":
        result.update(short_window=True,physical_widths=dict(physical))
        if case=="bad-tail" and width==2:
            result["physical_widths"].pop("1")
        plan["short_window"]=dict(method="graded_5_2_v1")
    if name=="fitted":
        pin=arg("--short-profile-sha256")
        assert hashlib.sha256(Path(arg("--short-profile")).read_bytes()).hexdigest()==pin
        result["short_profile_sha256"]=pin
        plan["short_window"]=dict(method="position_fit4_v1",profile_sha256=pin if case!="badplan" else "0"*64)
    elapsed = {"ordinary":10000000,"graded":2500000,"fitted":5000000}[name] // (requested or 1)
    timing = dict(begin=5,finish=5+elapsed,elapsed_s=elapsed/1e9,all_complete=True,count=len(order),failed=0,no_eos=0,
                  success_samples=sum(sizes),sample_count=sum(sizes))
    dump(folder/"summary.json",dict(model=mid,execution_plan=plan,calls=len(order),stopped_cleanly=True,
                                    physical_widths=physical,orders=[timing]))
    result.update(run=str(folder),output=str(output),count=len(order),batch_size=width,frontend=frontend,tuned=False)
    if "--repeat-orders" in sys.argv:
        assert arg("--repeat-orders")=="4"
        times={"ordinary":[35,30,110,25],"graded":[1,100,12,80],"fitted":[80,16,10,50]}[name]
        summary=json.loads((folder/"summary.json").read_text())
        physical={k:4*v for k,v in physical.items()}
        start,ready=started,started+10000
        orders,files=[],[]
        begin=ready+1000
        for i,us in enumerate(times):
            path=output.with_name(f"{i:03d}.jsonl")
            if i:
                path.write_bytes(output.read_bytes())
            if i==2 and case=="steady-drift" and name=="fitted":
                path.write_bytes(path.read_bytes().replace(b"hello",b"other",1))
            files.append(str(path))
            item=dict(timing,number=i,begin=begin,finish=begin+us*1000,elapsed_s=us/1e6)
            if not i:
                item["cold_s"]=(item["finish"]-start)/1e9
            if i==3 and case=="steady-clock" and name=="ordinary":
                item["begin"]=ready
                item["elapsed_s"]=(item["finish"]-ready)/1e9
            orders.append(item)
            begin=item["finish"]+1000
        summary.update(physical_widths=physical,calls=4*len(order),orders=orders,
                       start_ns=start,ready_ns=ready,exit_ns=begin)
        dump(folder/"summary.json",summary)
        result.update(repeat_orders=4,physical_widths=dict(physical),outputs=files,calls=summary["calls"],
                      output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),load_s=(ready-start)/1e9,
                      order_elapsed_s=[r["elapsed_s"] for r in orders],cold_first_order_s=orders[0]["cold_s"])
        if case=="steady-tail" and name=="fitted":
            result["physical_widths"].pop("1")
print(json.dumps(result))
'''


def dump(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class Tune(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name).resolve()
        kit = self.work / "mock kit"
        (kit / "tools").mkdir(parents=True)
        for name in ("tune_short.py", "regional_score.py"):
            shutil.copy(TOOLS / name, kit / "tools")
        (kit / "start.sh").write_text('exec "$TEST_PY" -IBS "$(dirname "$0")/fake.py" "$@"\n')
        (kit / "fake.py").write_text(DIRECT)
        model = self.work / ID
        model.mkdir()
        (model / "model.json").write_text("{}")
        rows = []
        for i in range(6):
            path = self.work / f"audio {i}.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", "NONE"))
                wav.writeframes(bytes([i, 0])*16000)
            rows.append(dict(path=path.name,request_id=str(i),language="en"))
        dump(self.work/"train", rows[:4])
        dump(self.work/"valid", rows[4:])
        dump(self.work/"refs", [dict(request_id="4", reference="hello "*200, group="GH"),
                                 dict(request_id="5", reference="hello "*20)])
        self.argv = [sys.executable,"-IBS",str(kit/"tools/tune_short.py"),"--registered",str(model),"--expect-id",ID,
                     "--calibration-manifest","train","--manifest","valid","--references","refs","--output","my report"]

    def check(self, case="", code=0, extra=()):
        result = subprocess.run([*self.argv,*extra],cwd=self.work, text=True, timeout=20, capture_output=True,
                                env=dict(os.environ, ASCENDVOX_HOME=str(self.work), TEST_CASE=case, TEST_PY=sys.executable))
        self.assertEqual(result.returncode,code,result.stderr)
        self.assertNotIn("Traceback",result.stderr)
        if code==2:
            self.assertFalse((self.work/"calls").exists())
            return
        receipt = json.loads(result.stdout)
        raw = Path(receipt["report"]).read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), receipt["report_sha256"])
        report = json.loads(raw)
        self.assertNotIn("hello",result.stdout+json.dumps(report))
        return report

    def test_representative_selection_protects_the_whole_holdout(self):
        rows=list(map(json.loads,(self.work/"train").read_bytes().splitlines()))
        for i in (6,7,8):
            (self.work/f"train{i}.pcm").write_bytes(bytes([i,0])*16000)
            rows.append(dict(path=f"train{i}.pcm",request_id=str(i),language="en"))
        flags=("--calibration-selection","representative")
        dump(self.work/"train",[*rows,dict(path="audio 4.wav",request_id="other",language="en")])
        self.check(code=2,extra=flags)
        # The first four rows contain silence. Only the new selector skips it.
        self.argv[-1]="new report"
        dump(self.work/"train",rows)
        data=self.check(extra=flags)
        self.assertEqual(data["calibration_selection"]["distinct_non_silent"],6)
        self.assertEqual(data["calibration_selection"]["selected_seconds"],[1.]*4)
        profile=json.loads(Path(data["prepare"]["short_profile"]).read_bytes())
        self.assertEqual(data["calibration_sha256"],profile["calibration_sha256"])

    def test_critical_miss_eliminates_only_that_complete_route(self):
        # The fastest arm misses one labelled word. WER alone allows it.
        dump(self.work/"refs",[dict(request_id="4",reference="hello "*200),
                              dict(request_id="5",reference="hello "*20,critical_phrases=["hello "*20])])
        data=self.check("ordinary-missed",extra=("--widths","2","--max-wer-increase-pp","10"))
        self.assertEqual(data["selected"],"fitted-b2")
        for name in ("graded-b2","ordinary"):
            self.assertFalse(data["arms"][name]["eligible"])
            self.assertEqual(data["arms"][name]["critical_missed"],1)
        self.assertEqual(data["arms"]["fitted-b2"]["languages"]["en"]["critical_matched"],1)

    def test_invalid_critical_phrase_precedes_device_use(self):
        dump(self.work/"refs",[dict(request_id="4",reference="hello",critical_phrases=["999"]),
                              dict(request_id="5",reference="hello")])
        self.check(code=2)

    def with_prefixes(self, case, overlap=False, extra=()):
        for i,n in ((4,64000),(5,48001)):
            with wave.open(str(self.work / f"audio {i}.wav"), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", "NONE"))
                data = bytes([i, 0])*n
                wav.writeframes(bytes(32000)+data[32000:] if overlap else data)
        return self.check(case, code=2 if overlap else 0, extra=("--check-prefixes",*extra))

    def test_prefix_eos_gate_is_independent_of_final_quality(self):
        result = self.with_prefixes("prefix-eos")
        self.assertEqual(result["selected"], "fitted")
        self.assertEqual((result["records"],result["prefix_check"]["submitted_records"]), (2,8))
        bad = result["arms"]["graded"]
        self.assertEqual((bad["groups"]["all"]["word_errors"],bad["groups"]["GH"]["word_errors"]), (0,0))
        self.assertEqual(bad["prefixes"], dict(records=6,failed=1,missing=0,no_eos=1,empty=1,first_failed="0-32000"))
        good = result["arms"]["fitted"]
        self.assertEqual(good["prefixes"]["empty"],1)
        self.assertAlmostEqual(good["hot_audio_x"]*good["hot_order_s"],result["prefix_check"]["submitted_audio_s"])
        argv = shlex.split(result["reuse_command"])
        order = Path(argv[argv.index("--manifest")+1])
        self.assertEqual([json.loads(s)["request_id"] for s in order.read_text().splitlines()], ["4","5"])
        self.assertEqual(list((self.work/"my report").rglob("*.pcm")), [])

    def test_prefix_failure_and_missing_final_have_separate_denominators(self):
        result = self.with_prefixes("prefix-missing")
        self.assertEqual(result["selected"], "ordinary")
        self.assertEqual(result["arms"]["graded"]["prefixes"]["missing"], 1)
        self.assertEqual(result["arms"]["graded"]["prefixes"]["first_missing"], "0-32000")
        self.assertEqual(result["arms"]["graded"]["groups"]["all"]["missing"], 0)
        self.assertEqual(result["arms"]["fitted"]["prefixes"]["missing"], 0)
        self.assertEqual(result["arms"]["fitted"]["groups"]["all"]["missing"], 1)

    def test_calibration_must_not_match_a_checked_prefix(self):
        self.with_prefixes("prefix-overlap", overlap=True)

    def test_prefixes_do_not_inflate_reusable_width(self):
        r = self.with_prefixes("prefix",extra=("--widths","8","16","32"))
        self.assertEqual((r["requested_widths"],r["widths"]),([8,16,32],[2]))
        self.assertEqual(r["selected"],"graded-b2")
        self.assertEqual(r["arms"]["graded-b2"]["physical_widths"],{"2":4})
        self.assertEqual(shlex.split(r["reuse_command"])[-2:],["--short-batch-size","2"])
        self.assertEqual((self.work/"calls").read_text().split(), ["prepare","ordinary","graded","fitted"])

    def multilingual(self, count):
        dump(self.work/"valid",[dict(request_id=str(i),language="yo" if i==1 else "en",path=f"audio {4+i%2}.wav")
                                for i in range(count)])
        dump(self.work/"refs",[dict(request_id=str(i),reference="hello "*(20 if i else 200)) for i in range(count)])

    def test_widths_reuse_fit_charge_once_and_check_each_language(self):
        self.multilingual(33)
        result = self.check(extra=("--widths","8","16","32","8"))
        self.assertEqual((self.work/"calls").read_text().split(),["prepare","ordinary"]+["graded","fitted"]*3)
        self.assertEqual(result["selected"],"fitted-b32")
        rejected = result["arms"]["graded-b32"]
        self.assertEqual((rejected["over_limit"],rejected["over_language_limit"]),([],["yo"]))
        winner = result["arms"]["fitted-b32"]
        self.assertEqual(winner["physical_widths"],{"32":1,"1":1})
        self.assertAlmostEqual(winner["one_call_including_fit_s"],winner["wall_s"]+result["prepare"]["wall_s"])
        cmd = shlex.split(result["reuse_command"])
        self.assertIn(result["prepare"]["short_profile_sha256"],cmd)
        self.assertEqual(cmd[-2:],["--short-batch-size","32"])

    def test_unverified_tail_cannot_win(self):
        self.multilingual(3)
        r = self.check("bad-tail",extra=("--widths","1","2"))
        self.assertIn("error",r["arms"]["fitted-b2"])
        self.assertEqual(r["selected"],"fitted-b1")

    def test_steady_uses_three_following_orders_and_charges_fit_once(self):
        data=self.check(extra=("--objective","steady","--max-wer-increase-pp","10"))
        self.assertEqual((data["repeat_orders"],data["selection_metric"],data["selected"]),(4,"steady_order_s","fitted"))
        self.assertEqual(data["quality_tie_percent"],1)
        self.assertIn(data["fastest"],data["arms"])
        self.assertEqual((self.work/"calls").read_text().split(),["prepare","ordinary","graded","fitted"])
        fitted=data["arms"]["fitted"]
        self.assertGreater(fitted["first_order_s"],data["arms"]["graded"]["first_order_s"])
        self.assertAlmostEqual(fitted["steady_order_s"],16/1e6)
        self.assertAlmostEqual(fitted["steady_orders"]["saved_s"],14/1e6)
        self.assertLess(fitted["first_order_s"]+fitted["load_s"],fitted["cold_first_order_s"])
        self.assertLessEqual(fitted["cold_first_order_s"],fitted["first_output_s"])
        self.assertAlmostEqual(fitted["first_output_including_fit_s"],fitted["first_output_s"]+data["prepare"]["wall_s"])
        self.assertAlmostEqual(fitted["steady_audio_x"]*fitted["steady_order_s"],data["audio_s"])
        self.assertAlmostEqual(fitted["wall_audio_x"]*fitted["wall_s"],4*data["audio_s"])
        self.assertEqual(sum(g["clips"] for g in fitted["groups"].values()),2)
        self.assertNotIn("--repeat-orders",shlex.split(data["reuse_command"]))

    def test_steady_rejects_an_intermediate_output_drift(self):
        data=self.check("steady-drift",extra=("--objective","steady"))
        self.assertEqual(data["selected"],"ordinary")
        self.assertIn("error",data["arms"]["fitted"])

    def test_steady_rejects_a_wrong_tail_on_winning_width(self):
        self.multilingual(3)
        data=self.check("steady-tail",extra=("--objective","steady","--widths","2"))
        self.assertEqual(data["selected"],"ordinary")
        self.assertIn("error",data["arms"]["fitted-b2"])

    def test_steady_needs_a_valid_baseline_clock(self):
        data=self.check("steady-clock",1,extra=("--objective","steady"))
        self.assertIsNone(data["reuse_command"])

    def test_steady_prefixes_count_once_and_keep_reuse_to_finals(self):
        data=self.with_prefixes("prefix",extra=("--objective","steady","--widths","8"))
        self.assertEqual(data["selected"],"fitted-b2")
        arm=data["arms"][data["selected"]]
        self.assertEqual(arm["physical_widths"],{"2":16})
        self.assertEqual(arm["prefixes"]["records"],6)
        self.assertEqual(arm["prefixes"]["empty"],1)
        self.assertAlmostEqual(arm["steady_audio_x"]*arm["steady_order_s"],data["prefix_check"]["submitted_audio_s"])
        self.assertEqual(len((self.work/"my report/validation.jsonl").read_text().splitlines()),2)
        self.assertNotIn("--repeat-orders",data["reuse_command"])

    def test_quality_tie_keeps_only_eligible_routes_inside_the_time_window(self):
        import runpy
        choice = runpy.run_path(str(TOOLS/"tune_short.py"))["quality_choice"]
        arms = {k: dict(steady_order_s=t, eligible=ok,
                        groups={"NG": {"word_errors": 2}, "GH": {"word_errors": errors}})
                for k, t, errors, ok in (("fast",100,8,True), ("fitted",101,6,True),
                                         ("over",101.01,2,True), ("failed",100,0,False))}
        self.assertEqual(choice(arms, "fast", "steady", 1.0), "fitted")
        self.assertEqual(choice(arms, "fast", "steady", 0.0), "fast")
        self.assertIsNone(choice(arms, None, "steady", 1.0))
        arms["fitted"]["groups"]["GH"]["word_errors"]=8
        self.assertEqual(choice(arms, "fast", "steady", 1.0), "fast")
        for p in ("-1","101","nan"):
            self.check(code=2,extra=("--quality-tie-percent",p))

    def test_width_limits(self):
        for width in ("0","33"):
            self.check(code=2,extra=("--widths","1",width))

    def test_wall_cost_can_change_the_choice(self):
        import runpy
        choose = runpy.run_path(str(TOOLS/"tune_short.py"))["choose"]
        arms = {name: {"hot_order_s": hot, "wall_s": wall,
                       "groups": {"all": {"words": 20, "clips": 2, "word_errors": 2}}}
                for name, hot, wall in (("ordinary", 5, 10), ("graded", 1, 11), ("fitted", 2, 9))}
        for mode, expected in (("hot", "graded"), ("call", "fitted"), ("first-use", "ordinary")):
            self.assertEqual(choose(arms, 0, 35, 5, mode), expected)
        report=self.check(extra=("--objective", "first-use"))
        self.assertEqual(report["selection_metric"], "one_call_including_fit_s")
        self.assertEqual(report["selected"], min((k for k,v in report["arms"].items() if v["eligible"]),
                         key=lambda k: report["arms"][k]["one_call_including_fit_s"]))

    def test_group_ceiling_and_command(self):
        result = self.check()
        self.assertEqual((self.work/"calls").read_text().split(), ["prepare","ordinary","graded","fitted"])
        self.assertEqual(result["selected"], "fitted")
        self.assertEqual(result["arms"]["graded"]["over_limit"], ["all"])
        self.assertNotIn("widths",result)
        self.assertNotIn("languages",result["arms"]["fitted"])
        self.assertNotIn("--short-batch-size",result["reuse_command"])
        self.assertEqual(result["arms"]["fitted"]["groups"]["GH"]["wer_delta_pp"], 0.5)
        self.assertEqual(shlex.split(result["reuse_command"])[-1],result["prepare"]["short_profile_sha256"])
        self.assertGreater(result["arms"]["fitted"]["hot_orders"]["to_repay_search"], 0)

    def test_threshold(self):
        self.assertEqual(self.check(extra=["--max-wer-increase-pp","5"])["selected"], "graded")

    def test_failed_and_missing_are_counted(self):
        r = self.check("partial")
        self.assertEqual(r["selected"],"ordinary")
        g = r["arms"]["fitted"]["groups"]
        self.assertEqual((g["GH"]["failed_received"],g["all"]["missing"]),(1,1))
        self.assertEqual(sum(x["word_errors"] for x in g.values()),220)

    def test_no_baseline_no_recommendation(self):
        self.assertIsNone(self.check("empty",1)["reuse_command"])

    def test_bad_plan(self):
        self.assertEqual(self.check("badplan")["selected"], "ordinary")

    def test_bad_fit_does_not_run_fitted_arm(self):
        self.assertEqual(self.check("wrongfit")["selected"], "ordinary")
        self.assertEqual((self.work/"calls").read_text().split(), ["prepare","ordinary","graded"])

    def test_same_pcm_another_container(self):
        (self.work/"dup.pcm").write_bytes(bytes(32000))
        dump(self.work/"valid", [dict(request_id="4",language="en",path="dup.pcm"),
                                 dict(request_id="5",language="en",path="audio 5.wav")])
        self.check(code=2)

    def test_missing_labels_rejected_before_execution(self):
        dump(self.work/"refs", [dict(request_id="4", reference="hello")])
        self.check(code=2)


if __name__=="__main__":
    unittest.main()
