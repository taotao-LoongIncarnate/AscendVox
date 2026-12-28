"""CPU-only synthetic Direct receipts and a shell argument recorder, no device or listener."""
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import auto_live as live
import native_series as series
import resume_native

FIELD = ROOT / "deployment/field/rc21"
WIDE, PIPE = live.VARIANTS
MODEL = "lv3-" + "0" * 64
NINE = [32,64,96,112,128,136,144,152,160]
TEN = [*NINE[:-1],156,160]


def args(**overrides):
    data = dict(lanes=[96, 112, 128, 144], seconds=120, seed=47, confirm_seed=[53],
                max_wer=None, max_wer_rise_pp=.5, plan=False, expect_id=MODEL)
    return NS(**dict(data, **overrides))


def sample(n=96, variant=WIDE, seed=47, passed=True):
    # Unequal group sizes catch accidental averaging of native language WERs.
    first = dict(n=30*n, p95_ms=112, over=0)
    final = dict(n=30*n, p95_ms=134, over=0)
    by_language = {"en": dict(clips=1, finals=15*n, native_errors=18, reference_words=190, errors_equal_clip=18.95),
                   "pcm": dict(clips=1, finals=15*n, native_errors=2, reference_words=10, errors_equal_clip=2.05)}
    result = dict(stage="completed", lanes=n, variant=variant, seed=seed, seconds=120,
                  check_only=False, reference_device="npu", kernel_verified=True,
                  accelerated_replays_observed=True, owner_check="ok", accounting_check="ok",
                  backend_drain_checked=True, drained=True, service_exit=0, failed_requests=0,
                  planned=90*n, requests=90*n, reused=90*n, unique_inputs=2,
                  first=first, first_nonempty=dict(first), final=final, first_without_observed_text=0,
                  visible_first=dict(passed=True, missing=0, planned=30*n, observed=30*n, p95_ms=113),
                  timing_pass=passed, visible_windows_pass=passed, paired_pass=4 if passed else 3,
                  paired_total=4, audit_exit=0 if passed else 2, replay_exit=0 if passed else 2,
                  lane_summary=dict(p95_pass=n, total=n, incomplete=0, under_20=0,
                      worst_observed_p95_ms=dict(first=118, first_nonempty=120, final=199)),
                  quality=dict(clips_without_success=0, planned_finals=30*n, valid_finals=30*n,
                               unique_inputs=2, wer=dict(reference_units=200, percent=10.5)),
                  quality_by_language=by_language)
    return result


class Screening(unittest.TestCase):
    def probes(self, plan, first, second, floor=0):
        trials = []
        def measure(n,seed):
            passed = n <= {47:first,53:second}[seed]
            trials.append(dict(variant=live.C256,lanes=n,seed=seed,passed=passed))
            return passed
        series.screen(plan,measure,floor)
        calls = [(t["lanes"],t["seed"]) for t in trials]
        self.assertEqual(calls[0],(plan["lanes"][-1],47))
        self.assertEqual(len(set(calls)),len(calls))
        self.assertTrue(all(n > floor and n in plan["lanes"] for n,_ in calls))
        split = next((i for i,(_,s) in enumerate(calls) if s==53),len(calls))
        self.assertLessEqual(split,plan["max_screen_trials"])
        self.assertLessEqual(len(calls),plan["max_trials"])
        winners = series.best(trials,plan)
        if second >= first:
            self.assertEqual([t["lanes"] for t in winners],[first,first] if first>floor else [])
        if winners:
            self.assertEqual([t["seed"] for t in winners],[47,53])
            self.assertLessEqual(winners[0]["lanes"],min(first,second))
        return calls

    def test_prefer_top_neighbours_then_confirm_or_really_step_down(self):
        for grid in (NINE,TEN):
            p = live._plan(args(lanes=grid,shared_owner=True,native_positions=256))
            upper = [(160,47),(152,47)] + ([(156,47)] if grid==TEN else [])
            self.assertEqual(self.probes(p,152,152),upper+[(152,53)])
            self.assertEqual(self.probes(p,152,144),upper+[(152,53),(144,47),(144,53)])
            if grid == TEN:
                self.assertEqual(self.probes(p,156,156),upper+[(156,53)])

    def test_confirmed_incumbent_keeps_smaller_challenger_search(self):
        p = live._plan(args(lanes=NINE,shared_owner=True,native_positions=256))
        self.assertEqual(self.probes(p,136,136,floor=136),[(160,47),(144,47)])
        self.assertEqual(self.probes(p,152,152,floor=136),[(160,47),(144,47),(152,47),(152,53)])
        self.assertEqual(self.probes(p,160,152,floor=152),[(160,47),(160,53)])
        self.assertEqual(p["lanes"],NINE)

    def test_shared_screen_all_monotone_cutoffs_within_original_budget(self):
        for size in range(1,129):
            grid = list(range(2,2*size+1,2))
            p = live._plan(args(lanes=grid,shared_owner=True,native_positions=256))
            for limit in [0,*grid]:
                self.probes(p,limit,limit)
        for grid in (NINE,TEN):
            p = live._plan(args(lanes=grid,shared_owner=True,native_positions=256))
            for first in [0,*grid]:
                for second in [0,*grid]:
                    self.probes(p,first,second)

    def test_expand_only_confirmed_anchor_and_each_upper_step(self):
        opts = dict(shared_owner=True, native_positions=256)
        new = live._plan(args(lanes=None, **opts))
        old = live._plan(args(lanes=TEN, **opts))
        levels = [164,168,172,176]
        self.assertEqual(new["lanes"], [*TEN,*levels])
        self.assertEqual(new["max_trials"], old["max_trials"])
        self.assertEqual(new["max_expansion_trials"], 6)

        def replay(plan, first, second):
            rows = []
            def measure(n,s):
                valid = n <= {47:first,53:second}[s]
                rows.append(dict(variant=live.C256,lanes=n,seed=s,passed=valid))
                return valid
            series.screen(plan, measure, variant=live.C256)
            self.assertLessEqual(len(rows), plan["max_trials"])
            calls = [(r["lanes"],r["seed"]) for r in rows]
            self.assertEqual(len(calls), len(set(calls)))
            return calls, [r["lanes"] for r in series.best(rows,plan)]

        counts = []
        for first in [0,*new["lanes"]]:
            for second in [0,*new["lanes"]]:
                calls, winners = replay(new, first, second)
                if min(first,second) < 160:
                    self.assertEqual((calls,winners), replay(old,first,second))
                else:
                    counts.append(len(calls))
                    self.assertEqual(winners,[min(first,second)]*2)
                    self.assertEqual(calls[:3],[(160,47),(160,53),(168,47)])
        self.assertEqual((len(counts),sum(counts),max(counts)),(25,138,8))
        # Supplying the same list explicitly preserves highest-first screening.
        explicit = live._plan(args(lanes=new["lanes"], **opts))
        self.assertEqual(replay(explicit,176,176)[0],[(176,47),(176,53)])

    def test_upper_search_cannot_promote_single_seed_or_other_variant(self):
        opts = dict(lanes=None, shared_owner=True, native_positions=None)
        plan = live._plan(args(**opts,confirm_seed=[53,67]))
        for variant in plan["variants"]:
            rows = []
            def measure(n,s):
                valid = (n,s) != (172,67)
                rows.append(dict(variant=variant,lanes=n,seed=s,passed=valid))
                return valid
            series.screen(plan,measure,variant=variant)
            choice = series.best(rows,plan)
            self.assertEqual([v["lanes"] for v in choice],
                             [168 if variant==live.C256 else 160]*3)
            self.assertEqual(len(rows),9 if variant==live.C256 else 3)
            self.assertFalse(any(r["lanes"]==176 for r in rows))
        for count in (1,2,3):
            single = live._plan(args(lanes=None,shared_owner=True,native_positions=256,
                                     confirm_seed=list(range(51,51+count))))
            calls = []
            series.screen(single,lambda n,s: calls.append((n,s)) is None,variant=live.C256)
            self.assertEqual(len(calls),4*(1+count))
            self.assertLessEqual(len(calls),single["max_trials"])

    def test_resume_preserves_anchor_only_for_an_expanded_search(self):
        for lanes in (None, TEN, [*TEN,164,168,172,176]):
            opts = dict(shared_owner=True,native_positions=None)
            plan = live._plan(args(lanes=lanes, **opts))
            with tempfile.TemporaryDirectory() as folder:
                f = Path(folder)/"native"
                f.mkdir()
                (f/"search.json").write_text(json.dumps(dict(plan=plan,calibration="fit")))
                source = args(lanes=None, **opts, quick=False, resume_from=Path(folder))
                resume_native.configure(source)
                self.assertEqual(live._plan(source),plan)
                source.native_positions = 288
                narrow = live._plan(source)
                self.assertEqual(narrow.get("max_expansion_trials",0),0)

    def test_headroom_is_measured_at_the_slowest_lane_or_window(self):
        data = sample()
        self.assertTrue(live.assess(data)["passed"])
        self.assertFalse(live.assess(data, headroom=5)["passed"])
        data["lane_summary"]["worst_observed_p95_ms"] = dict(first=114,first_nonempty=114,final=190)
        self.assertTrue(live.assess(data,headroom=5)["passed"])
        data.update(windows=[dict(first=dict(p95_ms=110),final=dict(p95_ms=192))])
        result = live.assess(data,headroom=5)
        self.assertEqual(result["reasons"],["insufficient_p95_headroom"])
        self.assertAlmostEqual(result["p95_headroom_pct"],4.)

    def test_c256_replay_is_bound_to_global_batch_ids(self):
        before = (11,[0,4]+[0]*15,{"D_8_7":7})
        after = (14,[0,5]+[0]*15,{"D_8_7":7,"D_9_8":2})
        report = series.c256_interval(before,after)
        self.assertEqual(report["batch_offset"],11)
        self.assertEqual(series.c256_counts(report),(3,[0,1]+[0]*15,{"D_9_8":2}))
        with self.assertRaisesRegex(ValueError,"inconsistent"):
            series.c256_interval(after,before)
        with self.assertRaisesRegex(ValueError,"inconsistent"):
            series.c256_interval(before,(15,*after[1:]))

    def test_resident_sweep_requires_complete_seed_set_per_variant(self):
        p = live._plan(args(shared_owner=True))
        self.assertEqual(p["strategy"],"shared_owner")
        self.assertEqual((p["interrupted_retries"], p["max_starts_with_retry"]), (0,2))
        trials = []
        def measure(n,seed):
            passed = n <= (128 if seed==47 else 112)
            trials.append(live.assess(sample(n,WIDE,seed,passed)))
            return passed
        series.screen(p,measure)
        self.assertEqual([(x["lanes"],x["seed"]) for x in trials],
                         [(144,47),(112,47),(128,47),(128,53),(112,53)])
        self.assertEqual([r["seed"] for r in series.best(trials,p)],[47,53])
        self.assertEqual(series.best(trials,p)[0]["lanes"],112)
        trials[-1]["variant"] = PIPE
        self.assertFalse(series.best(trials,p))

    def test_single_confirmation_miss_and_lower_load(self):
        p = live._plan(args(shared_owner=True,lanes=[96,144]))
        tried=[]
        def measure(n,seed):
            tried.append((n,seed))
            return n<144 or seed==47
        series.screen(p,measure)
        self.assertEqual(tried,[(144,47),(144,53),(96,47),(96,53)])
        p["confirm_seed"]=[]
        tried.clear()
        series.screen(p,measure)
        self.assertEqual(tried,[(144,47)])

    def test_plan_has_no_path_or_import_requirements(self):
        api = runpy.run_path(str(ROOT / "tools/auto_live.py"))
        result = api["execute"](args(plan=True, expect_id=None))
        self.assertEqual(result["status"], "planned")
        self.assertIsNone(result["launch_file"])
        self.assertIsNone(result["selection"])
        self.assertEqual(result["plan"]["max_screen_trials"], 6)
        self.assertEqual(result["plan"]["max_stepdown_trials"], 3)
        self.assertEqual(result["plan"]["max_trials"], 10)
        self.assertEqual(live.execute(args(expect_id="wsp-"+"1"*64))["status"], "ineligible")
        self.assertEqual(live.execute(args(seconds=30))["status"], "ineligible")
        for change in (dict(lanes=[96,95]), dict(confirm_seed=[47]), dict(max_wer=float("nan"))):
            with self.assertRaises(ValueError):
                live.execute(args(plan=True, **change))

    def test_every_observed_lane_and_visible_window_must_pass(self):
        r = sample()
        checked = live.assess(r)
        self.assertTrue(checked["passed"])
        self.assertFalse(checked["absolute_wer_checked"])
        self.assertEqual(checked["native_wer_percent"], 10)
        self.assertEqual(checked["first_p95_ms"], 113)
        self.assertEqual(checked["worst_first_p95_ms"], 120)
        self.assertIn("relative_wer", live.assess(r, max_wer_rise_pp=.49)["reasons"])
        self.assertIn("absolute_wer", live.assess(r, max_wer=10.49)["reasons"])
        for keys, value in [(("visible_windows_pass",), False), (("simulation",), True),
                           (("first_nonempty","p95_ms"), 121), (("final","p95_ms"), 201),
                           (("visible_first","missing"), 1), (("lane_summary","p95_pass"), 95),
                           (("lane_summary","under_20"), 1), (("lane_summary","incomplete"), 1),
                           (("lane_summary","worst_observed_p95_ms","final"), 200.001),
                           (("reference_device",), "cpu"), (("failed_requests",), 1),
                           (("quality_by_language","pcm","native_errors"), None),
                           (("quality","wer","percent"), None), (("quality","clips_without_success"), 1)]:
            with self.subTest(keys=keys):
                r = sample()
                target = r
                for key in keys[:-1]:
                    target = target[key]
                target[keys[-1]] = value
                self.assertFalse(live.assess(r)["passed"])

    def test_small_group_and_language_regression_block_selection(self):
        r = sample()
        groups = {"calls":dict(clips=1, reference_words=10, native_errors=2, errors_equal_clip=3),
                  "read":dict(clips=1, reference_words=190, native_errors=18, errors_equal_clip=18)}
        self.assertEqual(live.assess(r, grouped=groups)["reasons"], ["group_wer"])
        r["quality_by_language"]["pcm"]["errors_equal_clip"] = 3
        r["quality_by_language"]["en"]["errors_equal_clip"] = 18
        self.assertEqual(live.assess(r)["reasons"], ["language_wer"])

    def test_bounded_probe_and_independent_confirmation(self):
        def probe(n, variant, seed):
            r = sample(n, variant, seed, n <= 112 or (n == 128 and variant == PIPE))
            if seed == 53:
                r["final"]["p95_ms"] = 170
            return live.assess(r)
        result = live.search(live._plan(args()), probe)
        self.assertEqual(result["status"], "selected")
        winner = result["selection"]
        self.assertEqual((winner["lanes"], winner["variant"], winner["seeds"]), (128, PIPE, [47, 53]))
        self.assertEqual(winner["final_p95_ms"], 170)
        self.assertLessEqual(len(result["trials"]), 7)
        self.assertEqual(result["trials"][0]["lanes"], 144)
        self.assertTrue(winner["confirmed"])

    def test_selected_replays_count_late_responses_separately_from_p95(self):
        def measure(n, variant, seed):
            raw = sample(n, variant, seed, n <= 112)
            raw["first"]["over"] = 7 if seed == 53 else 3
            raw["final"]["over"] = 1 if seed == 53 else 0
            return live.assess(raw)
        pick = live.search(live._plan(args()), measure)["selection"]
        self.assertEqual(pick["lanes"], 112)
        self.assertEqual(pick["replay_counts"], [
            dict(seed=seed, requests=10080, failed=0, late_first=first, late_final=last,
                 paired_pass=4, paired_total=4)
            for seed,first,last in ((47,3,0),(53,7,1))])

    def test_no_service_on_failed_confirmation(self):
        for lanes in ([144], [96,112,128,144]):
            plan = live._plan(args(lanes=lanes))
            result = live.search(plan, lambda n,v,s: live.assess(sample(n,v,s,s==47)))
            self.assertEqual(result["reason"], "confirmation_failed")
            self.assertIsNone(result["launch_file"])
            self.assertIsNone(result["selection"])
            self.assertLessEqual(len(result["trials"]), plan["max_trials"])
            if len(lanes) == 1:
                self.assertEqual(len(result["trials"]), 2)

    def test_reuse_lower_screen_if_confirmation_fails(self):
        plan = live._plan(args(confirm_seed=[53, 67]))
        result = live.search(plan, lambda n,v,s: live.assess(sample(n,v,s,n < 144 and (n < 128 or s != 67))))
        self.assertEqual(result["reason"], "confirmed_after_stepdown")
        self.assertEqual(result["failed_confirmation_lanes"], [128])
        self.assertEqual(result["selection"]["lanes"], 112)
        self.assertEqual([r["seed"] for r in result["trials"] if r["lanes"]==112], [47,53,67])

    def test_new_lower_trial_must_also_confirm(self):
        plan = live._plan(args())
        result = live.search(plan, lambda n,v,s: live.assess(sample(n,v,s,n < 144 or s==47)))
        self.assertEqual(result["selection"]["lanes"],128)
        self.assertEqual(result["selection"]["seeds"], [47,53])
        self.assertEqual([r["lanes"] for r in result["trials"]], [144,144,128,128])


class Wrapper(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="live 'order ")
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.a = a = args(native_dir=FIELD, launcher=root / "start.sh", registered=root / MODEL,
                           manifest=root / "order.jsonl", references=root / "labels.jsonl",
                           calibration_manifest=root / "fit.jsonl", out=root / "runs")
        a.launcher.write_text("printf '%s\\0' \"$@\"\n")
        self.lib = live._field(FIELD)
        a.registered.mkdir()
        self.lib.save(a.registered / "model.json", dict(model_id=MODEL, spec=dict(prompts={"en": [], "pcm": []}),
                    files={"model.safetensors":"1"*64}))
        with a.manifest.open("w") as stream, a.references.open("w") as labels, a.calibration_manifest.open("w") as fit:
            for i in range(46):
                p = root / f"row-{i}.wav"
                raw = bytes([i, 0, 0, 0]) * (33000 if i >= 26 else 16000)
                with wave.open(str(p), "wb") as out:
                    out.setparams((1,2,16000,0,"NONE","NONE"))
                    out.writeframes(raw)
                info = dict(request_id=f"row-{i}", language="en" if i != 1 else "pcm",
                            pcm_sha256=self.lib.digest(raw))
                print(json.dumps(dict(info, path=p.name)), file=stream if i < 2 else fit)
                if i < 2:
                    print(json.dumps(dict(info, reference="fixture", group=info["language"],
                                          critical_phrases=["fixture"], cluster=str(i))), file=labels)
        self.calls = []
        self.success = lambda cli: True

    def invoke(self, argv, log):
        a, lib = self.a, self.lib
        self.assertEqual(argv[:6], ["bash",str(a.launcher),"direct","python","--",str(a.native_dir / live.CLIENT)])
        cli = lib.parse(argv[6:])
        self.assertEqual(cli.references, a.references)
        self.assertEqual(cli.registered, a.registered)
        self.assertEqual(cli.expect_id, MODEL)
        self.assertEqual(cli.calibration_manifest, a.calibration_manifest)
        self.assertEqual(cli.native_run, self.calls[0].run / "native" if self.calls else None)
        self.assertTrue(all(set(e)=={"request_id","path","language"} and Path(e["path"]).is_file()
                            for e in live._lines(cli.manifest)))
        self.calls.append(cli)
        d = cli.run
        d.mkdir()
        for name in ("replay", "calibration", "audit"):
            (d / name).mkdir()
        native = cli.native_run
        if not native:
            native = d / "native"
            (native / "outputs").mkdir(parents=True)
            (native / "outputs/000.jsonl").write_bytes(b"fixture")
        lib.save(d / "calibration/calibration_data.json", dict(prepared_for=MODEL, sha256="c"*64))
        trace = d / "replay/events.jsonl"
        trace.write_bytes(b"fixture")
        r = sample(cli.lanes, cli.variant, cli.seed, self.success(cli))
        release = lib.BUILTIN_PIPE
        recipe = lib.recipe(release, cli.variant)
        r.update(model_id=MODEL, weights_sha256="1"*64, script_sha256=live._sha(a.native_dir / live.CLIENT),
                 route=lib.ROUTE, base_app_sha256=release.app, direct_sha256=release.direct,
                 validation_sha256=release.validation, release=release.name, app_sha256=recipe["app"],
                 sources_sha256=recipe["sources"], calibration_sha256="c"*64, trace_sha256=live._sha(trace),
                 native_sha256=live._sha(native / "outputs/000.jsonl"), schedule_sha256="a"*64)
        inputs = [(row["language"], 32000, row["pcm_sha256"]) for row in live._lines(a.manifest)]
        body = dict(r, simulation=False, reported_card="910B3", labels_sha256=live._sha(a.references),
                    inputs_sha256=lib.identity(inputs),
                    native=True, calibration_inputs="c"*64, by_language=r["quality_by_language"])
        audit = dict(quality=dict(overall=r["quality"]), visible_first=r["visible_first"],
                     visible_pass=r["visible_windows_pass"], invocation=dict(native_sha256=r["native_sha256"]))
        lib.save(d / "replay/replay.json", body)
        lib.save(d / "audit/review.json", audit)
        r.update(replay_sha256=live._sha(d / "replay/replay.json"), audit_sha256=live._sha(d / "audit/review.json"))
        lib.save(d / "result.json", r)
        return r["replay_exit"]

    def measure_owner(self,argv,log):
        """Synthetic RC3 control, finished service and two separately audited replays."""
        a, lib = self.a, self.lib
        variant, _, owner = argv[-3:]
        self.started.append(variant)
        log.write_text("物理卡 3，启动")
        owner.mkdir()
        release = lib.BUILTIN_PIPE
        model = dict(model_id=MODEL,weights_sha256="1"*64,route=lib.ROUTE,graph_key="graph")
        control = a.out/"native"
        if not control.exists():
            (control/"outputs").mkdir(parents=True)
            (control/"outputs/000.jsonl").write_bytes(b"fixture")
            (a.out/"native.log").write_text("control")
            loaded = dict(model_id=MODEL,probe_sha256="probe",device="npu")
            lib.save(control/"loaded.json",loaded)
            lib.save(control/"metadata.json",dict(runtime=dict(code_sha256=release.app)))
            lib.save(control/"summary.json",dict(model=MODEL,bound_model=loaded,stopped_cleanly=True,
                plain_eager=True,engine="eager",orders=[dict(count=2,policy="serial",failed=0)],
                execution_plan=dict(eager_frontend="full",weights_sha256="1"*64)))
        app = owner/"app/live812"
        app.mkdir(parents=True)
        shutil.copyfile(ROOT/"app/live812/calibration812.py",app/"calibration812.py")
        lib.save(app/"built812.json",{})
        cal = owner/"calibration"
        cal.mkdir()
        with (cal/"manifest.jsonl").open("w") as manifest:
            for i,row in enumerate(live._lines(a.calibration_manifest)):
                name = row["path"]
                shutil.copyfile(a.manifest.parent/name,cal/name)
                print(json.dumps(dict(audio=name,language=row["language"],sha256=lib.sha(cal/name))),file=manifest)
        load = runpy.run_path(str(app/"calibration812.py"))["load"]
        pin = load(cal/"manifest.jsonl",("en","pcm")).digest
        lib.save(cal/"calibration_data.json",dict(prepared_for=MODEL,sha256=pin))
        lib.save(owner/"files_only.log",dict(model,calibration=pin))
        self.calls = []
        points = []
        for i,seed in enumerate([a.seed,*a.confirm_seed],1):
            cell = owner/f"point-{i:02d}"
            native = self.calls[0].run/"native" if self.calls else None
            code = self.invoke(live._command(a,a.out/"replay-order.jsonl",cell,(max(a.lanes),variant,seed),native),log)
            replay, audit = cell/"replay",cell/"audit"
            raw = lib.read(replay/"replay.json")
            work = {key:raw[key] for key in ("seed","seconds","lanes","planned","schedule_sha256")}
            work.update(driver="threads")
            plan = dict(model,**work,labels=True,calibration_inputs=pin,native=True,native_sha256=raw["native_sha256"],
                        inputs_sha256=raw["inputs_sha256"],labels_sha256=raw["labels_sha256"],unique_inputs=2)
            clips = [dict(row,samples=32000) for row in live._lines(a.manifest)]
            (cell/"plan").mkdir()
            lib.save(cell/"plan/plan.json",dict(clips=clips,workload=work,labels_sha256=raw["labels_sha256"]))
            lib.save(cell/"plan.log",dict(plan,check="plan_only"))
            lib.save(replay/"plan.json",plan)
            raw.update(plan,owner=["run","cache","fit"],quality_approved=False,failures={},
                       server_counts=dict(admitted=raw["requests"],http_200=raw["requests"]))
            lib.save(replay/"replay.json",raw)
            lib.save(audit/"replay.json",raw)
            shutil.copyfile(replay/"events.jsonl",audit/"events.jsonl")
            lib.save(audit/"review.json",dict(lib.read(audit/"review.json"),binding=dict(probe_sha256="probe")))
            result = lib.read(cell/"result.json")
            result.update(script_sha256=lib.sha(Path(series.__file__)),shared_owner=True,run_id="run",
                          calibration_sha256=pin,replay_sha256=lib.sha(replay/"replay.json"),
                          audit_sha256=lib.sha(audit/"review.json"))
            lib.save(cell/"result.json",result)
            points.append(dict(lanes=raw["lanes"],seed=seed,code=code,sha256=lib.sha(cell/"result.json")))
        service = owner/"service"
        (service/"state/session").mkdir(parents=True)
        reg = dict(cache_key="cache",calibration_key="fit",calibration_inputs=pin,graph_key="graph")
        lib.save(service/"performance-ready.json",reg)
        lib.save(service/"performance-calibration.json",dict(model_id=MODEL,calibration_key="fit",inputs=pin,graph_key="graph"))
        lib.save(service/"metadata.json",dict(runtime=dict(libraries={})))
        lib.save(service/"loaded.json",dict(probe_sha256="probe"))
        lib.save(service/"exit.json",dict(drained=True,ready=True,route=lib.ROUTE))
        end = dict(state="stopping",run_id="run",backend_active=False,queue=0,outstanding=0,registration=reg,
                   shapes=dict(roots=[],graph_slots=0,bank_graphs=0),
                   stats={k:v*len(points) for k,v in raw["server_counts"].items()})
        lib.save(service/"state/session/summary.json",dict(final_health=end,state="service_stopped",run_id="run"))
        lib.save(owner/"result.json",dict(stage="completed",variant=variant,kernel_verified=True,
            model_id=MODEL,direct_sha256=release.direct,run_id="run",languages=["en","pcm"],service_exit=0,graph_key="graph",
            helper_sha256=lib.sha(a.native_dir/live.CLIENT),script_sha256=lib.sha(a.native_dir/live.SERVER),
            build_sha256=lib.sha(app/"built812.json"),graph_replays=3,calibration_sha256=pin,drained=True,points=points))
        return 0

    def shared(self,name,source=None):
        a = self.a
        self.started = []
        a.shared_owner, a.lanes = True,[144]
        root = a.launcher.parent/name
        root.mkdir()
        (root/"inspect.log").write_text("物理卡 3，检查")
        a.out = root
        a.resume_from = source
        if source:
            data = resume_native.link_inputs(a,source/"inputs")
        else:
            data = root/"inputs"
            data.mkdir()
            for path in (*root.parent.glob("row-*.wav"),a.manifest,a.references,a.calibration_manifest):
                path.rename(data/path.name)
        for key in ("manifest","references","calibration_manifest"):
            setattr(a,key,data/getattr(a,key).name)
        a.out = root/"native"
        run = runpy.run_path
        def scripts(path):
            module = run(path)
            if Path(path).name == "native_series.py":
                module["LIVE"]._invoke = self.measure_owner
            return module
        # No hardware calls. Original B1, plan, fit, owner, drain and scoring checks are exercised.
        with patch.object(live,"_field",return_value=self.lib), patch.object(runpy,"run_path",scripts), \
             patch.object(self.lib,"build_record",return_value=dict(outputs={})), \
             patch.object(self.lib,"verify_kernel",return_value=(1,2)):
            return live.execute(a)

    def legacy_source(self):
        # Use the deployed C256-capable service pair and synthetic old point receipts.
        self.a.native_dir = scripts = self.a.launcher.parent/"scripts"
        scripts.mkdir()
        for name,data in runpy.run_path(str(FIELD/"render_c256.py"))["render"]().items():
            (scripts/name).write_bytes(data)
        self.lib = live._field(scripts)
        self.shared("prior")
        old = self.a.out
        search = self.lib.read(old/"search.json")
        launcher,worker,server = resume_native.H25
        self.assertEqual(search["binding"]["server"],live.C256_SERVER_PIN)
        search["binding"].update(launcher=launcher,client=worker,server=server)
        self.lib.save(old/"search.json",search)
        owner = old/"owner-01"
        receipt = self.lib.read(owner/"result.json")
        receipt["script_sha256"] = server
        for i,point in enumerate(receipt["points"],1):
            path = owner/f"point-{i:02d}/result.json"
            self.lib.save(path,dict(self.lib.read(path),script_sha256=worker))
            point["sha256"] = self.lib.sha(path)
        self.lib.save(owner/"result.json",receipt)
        return old.parent

    def test_reuse_pre_expansion_owner_with_nested_earlier_receipt(self):
        old = self.legacy_source()
        self.shared("old-launcher",old)
        middle = self.a.out.parent
        search = self.a.out/"search.json"
        record = self.lib.read(search)
        for i,tag in enumerate(resume_native.BEFORE_EXPANSION):
            record["binding"].update(launcher=tag[0],client=tag[1],server=tag[2])
            self.lib.save(search,record)
            report = self.shared(f"continue-{i}",middle)
            self.assertEqual(report["launches"],0)
            self.assertEqual(report["selection"]["lanes"],144)
            binding = self.lib.read(self.a.out/"search.json")["binding"]
            self.assertEqual(binding["origins"],{WIDE:list(resume_native.H25)})
        record["binding"]["origins"][WIDE] = list(resume_native.NEXT1)
        self.lib.save(search,record)
        with self.assertRaisesRegex(ValueError,"different_native_search_inputs_build_or_card"):
            self.shared("unsupported-origin",middle)
        self.assertFalse(self.started)

    def test_legacy_workers_remain_pinned_across_mixed_continuations(self):
        old = self.legacy_source()
        search = old/"native/search.json"
        for name,tag in (("h25",resume_native.H25),("h33",resume_native.H33),("h45a",resume_native.H45A)):
            record = self.lib.read(search)
            record["binding"]["launcher"] = tag[0]
            self.lib.save(search,record)
            mixed = name != "h25"
            self.a.max_wer_rise_pp = .49 if mixed else .5
            result = self.shared(name,old)
            self.assertEqual(self.started,[PIPE] if mixed else [])
            binding = self.lib.read(self.a.out/"search.json")["binding"]
            self.assertEqual(binding["origins"],{WIDE:list(tag)})
            self.assertEqual(binding["client"],live._sha(Path(series.__file__)))
            again = self.shared(name+"-again",self.a.out.parent)
            self.assertEqual(again["launches"],0)
            self.assertEqual(again["selection"],result["selection"])
            self.assertEqual(len(again["trials"]),4 if mixed else 2)

    def test_reject_legacy_pin_mismatches_including_after_continuation(self):
        old = self.legacy_source()
        search = old/"native/search.json"
        record = self.lib.read(search)
        current = live._sha(Path(series.__file__))
        for i,change in enumerate([dict(client=current),dict(client="0"*64),dict(launcher="1"*64),
                                   dict(server=live.SERVER_PIN),dict(client=current,launcher=live._sha(self.a.launcher))]):
            self.lib.save(search,dict(record,binding=dict(record["binding"],**change)))
            with self.assertRaises(ValueError):
                self.shared(f"bad-{i}",old)
            self.assertEqual(self.started,[])
        self.lib.save(search,record)
        self.shared("new",old)
        search = self.a.out/"search.json"
        record = self.lib.read(search)
        record["binding"]["origins"][WIDE][1] = "0"*64
        self.lib.save(search,record)
        with self.assertRaises(ValueError):
            self.shared("bad-origin",self.a.out.parent)
        self.assertEqual(self.started,[])

    def test_regrade_complete_shared_owner_without_launch_or_copying_wav_and_trace(self):
        first = self.shared("prior")
        old = self.a.out.parent
        self.assertEqual(self.started,[WIDE])
        old_report = old/"native/report.json"
        original = old_report.read_bytes()
        result = self.shared("new",old)
        self.assertEqual(result["selection"],first["selection"])
        self.assertEqual([r["resumed"] for r in result["trials"]],[True,True])
        self.assertEqual((self.started,result["launches"],result["resume"]["measured"]),([],0,[]))
        self.assertEqual(result["resume"]["reused"][0]["points"],2)
        self.assertTrue(result["resume"]["baseline_reused"])
        self.assertEqual(old_report.read_bytes(),original)
        self.assertIn("--reuse-build",Path(result["launch_file"]).read_text())
        for path in ("inputs/row-2.wav","native/owner-01/point-02/replay/events.jsonl",
                     "native/native/outputs/000.jsonl","native/owner-01.log"):
            self.assertTrue((old/path).samefile(self.a.out.parent/path))
        self.assertFalse(old_report.samefile(self.a.out/"report.json"))
        repeated = self.shared("again",self.a.out.parent)
        self.assertEqual(repeated["selection"],first["selection"])
        self.assertEqual(repeated["launches"],0)

    def test_regrade_rejects_old_winner_and_measures_only_missing_variant(self):
        self.shared("prior")
        old = self.a.out.parent
        (old/"native/report.json").unlink()
        (old/"native/owner-02").mkdir()
        previous = old/"native/owner-02/result.pending"
        previous.write_text("{")
        self.a.max_wer_rise_pp = .49
        result = self.shared("new",old)
        self.assertEqual(self.started,[PIPE])
        self.assertEqual(result["resume"]["measured"],["owner-02"])
        self.assertEqual([r["resumed"] for r in result["trials"]],[True,True,False,False])
        self.assertEqual(result["launches"],1)
        self.assertEqual(result["status"],"review")
        self.assertIsNone(result["launch_file"])
        self.assertTrue(all("relative_wer" in row["reasons"] for row in result["trials"]))
        self.assertEqual(previous.read_text(),"{")

    def test_bad_shared_evidence_cannot_trigger_reuse_or_a_silent_retry(self):
        self.shared("prior")
        old = self.a.out.parent
        owner = old/"native/owner-01"
        for i,(path,data) in enumerate([
                (old/"inspect.log",b"no card"),(old/"native/owner-01.log","物理卡 2，启动".encode()),
                (old/"native/native/outputs/000.jsonl",b"changed"),
                (owner/"service/exit.json",b'{"drained":false}'),
                (owner/"service/performance-calibration.json",b'{"model_id":"other"}'),
                (owner/"calibration/row-2.wav",b"bad"),(owner/"point-01/audit/events.jsonl",b"bad"),
                (owner/"point-02/replay/events.jsonl",b"bad"),(self.a.launcher,b"other launcher")]):
            original = path.read_bytes()
            path.write_bytes(data)
            with self.subTest(path=path),self.assertRaises(ValueError):
                self.shared(f"new-{i}",old)
            self.assertEqual(self.started,[])
            path.write_bytes(original)

    def test_resume_and_explicit_service_command(self):
        with patch.object(live, "_invoke", self.invoke):
            report = live.execute(self.a)
            repeat = live.execute(self.a)
        self.assertEqual(report["launches"], 2)
        self.assertEqual(report["critical_phrases"]["requested_clips"],2)
        self.assertFalse(report["selection"]["critical_phrases_online_verified"])
        self.assertEqual(report["critical_phrases"]["reason"], "online_transcripts_not_retained")
        self.assertEqual(repeat["launches"], 0)
        self.assertEqual(len(self.calls), 2)
        script = Path(report["launch_file"])
        self.assertEqual(script.stat().st_mode & 0o777, 0o700)
        # The fake launcher only prints its positional arguments.
        launch = subprocess.check_output([script, "18101", "18102"]).decode().rstrip("\x00").split("\x00")
        self.assertEqual(launch[:4], ["direct", "python", "--", str(FIELD / live.SERVER)])
        parsed = runpy.run_path(str(FIELD / live.SERVER))["parse"](launch[4:])
        self.assertEqual(parsed.variant, WIDE)
        self.assertEqual(parsed.ports, [18101,18102])
        self.assertEqual(parsed.calibration, self.calls[-1].run / "calibration")
        self.assertFalse(parsed.run.exists())
        self.assertEqual(parsed.expect_id, MODEL)
        (self.calls[0].run / "replay/events.jsonl").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "evidence changed"):
            live.execute(self.a)

    def test_single_seed_bisection_selects_passing_calibration(self):
        self.a.confirm_seed = []
        self.success = lambda cli: cli.lanes <= 112
        with patch.object(live, "_invoke", self.invoke):
            result = live.execute(self.a)
        self.assertEqual(result["reason"], "single_trial")
        self.assertEqual(result["selection"]["lanes"], 112)
        self.assertFalse(result["selection"]["confirmed"])
        passing = next(q for q in self.calls if q.lanes == 112)
        self.assertIn(passing.run.name, Path(result["launch_file"]).read_text())
        self.assertNotEqual(passing.run, self.calls[-1].run)

    def test_interruption_leaves_original_trial_and_reuses_baseline(self):
        def interruption(argv, log):
            if self.calls:
                raise RuntimeError("interrupted")
            return self.invoke(argv,log)
        with patch.object(live,"_invoke",interruption), self.assertRaisesRegex(RuntimeError, "interrupted"):
            live.execute(self.a)
        with patch.object(live,"_invoke",self.invoke):
            result = live.execute(self.a)
        self.assertEqual(result["launches"], 1)
        self.assertEqual(result["total_attempts"], 3)
        self.assertEqual(self.calls[-1].run.name, "trial-03")

    def test_reconstruct_custom_group_from_counts_without_live_text(self):
        root, lib = self.a.out.parent, self.lib
        app = root / "app"
        pins = []
        for relative in ("benchmarks/replay.py", "evaluation/wer.py"):
            dest = app / relative
            dest.parent.mkdir(parents=True)
            dest.write_bytes((ROOT / relative).read_bytes())
            pins.append(live._sha(dest) + "  " + relative)
        listing = app / "SHA256SUMS"
        listing.write_text("\n".join(pins) + "\n")
        order, inputs, _, refs = live._orders(self.a, {"en","pcm"})
        schedule = runpy.run_path(str(ROOT / "benchmarks/replay.py"))["schedule"]
        events = schedule([32000,32000], 2, 120, 47)
        result = dict(lanes=2, seconds=120, seed=47, requests=len(events), app_sha256=live._sha(listing),
                      schedule_sha256=lib.digest(json.dumps(events).encode()))
        (root / "outputs").mkdir()
        with (root / "outputs/000.jsonl").open("w") as out:
            for i,(row,pin) in enumerate(zip(order,inputs,strict=True)):
                print(json.dumps(dict(ok=True,eos=True,request_id=row["request_id"],samples=pin[1],
                    pcm_sha256=pin[2],language=pin[0],text="fixture" if i==0 else "wrong")),file=out)
        (root / "replay").mkdir()
        with (root / "replay/events.jsonl").open("w") as out:
            for i,ev in enumerate(events):
                record = dict(i=i,error=None)
                if ev[-1]:
                    record.update(errors=int(ev[4]==0),ref_words=1)
                print(json.dumps(record),file=out)
        refs = [("group"+str(i), text, crit) for i,(_,text,crit) in enumerate(refs)]
        scored = live._group_counts(lib,root,root,(order,inputs,refs),result)
        self.assertEqual(scored["group0"]["errors_equal_clip"],1.)
        self.assertEqual(scored["group0"]["native_errors"],0)
        self.assertEqual(scored["group1"]["errors_equal_clip"],0.)
        self.assertEqual(scored["group1"]["native_errors"],1)

    def test_no_submission_for_mismatched_pcm(self):
        (self.a.out.parent / "row-1.wav").write_bytes((self.a.out.parent / "row-0.wav").read_bytes())
        with patch.object(live,"_invoke") as probe, self.assertRaisesRegex(ValueError, "PCM digest mismatch"):
            live.execute(self.a)
        probe.assert_not_called()


if __name__ == "__main__":
    unittest.main()
