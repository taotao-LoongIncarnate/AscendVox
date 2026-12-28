"""Drive the public sweep with a deterministic fake launcher. No device required."""
from argparse import Namespace
from pathlib import Path
import contextlib
import io
import json
import runpy
import tempfile
import unittest
from unittest.mock import patch
import wave

entry = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tools/sweep_short.py"))
parse = entry["parse"]
search = entry["search"]
Incomplete = entry["Incomplete"]
IDLE = (b"|  0  0  | 0000:81:00.0 | 0   0 / 0    24 / 65536 |\n"
        b"| No running processes found in NPU 0 |\n")


def args(*extra):
    return parse(["--registered", "reg", "--expect-id", "test", "--manifest", "m",
                  "--references", "labels", "--out", "out", "--lanes", "144", "152", "160",
                  "--wait-ms", "0", "1", "--max-wer", "8", "--max-wer-rise-pp", ".5", *extra])


class Sweep(unittest.TestCase):
    def test_turbo_pcm_binds_same_fitted_graph_and_runtime_to_both_owners(self):
        review = runpy.run_path(str(entry["REVIEWER"]))
        policy = dict(mode="both-pcm",pcm=True,snapshot=True,block_limit=40,repeat_guard=True)
        window = dict(method="position_fit4_v1",rows=256,profile_sha256="1"*64)
        engine = dict(batch_size=10,queue_capacity=48,turbo_graph=policy,preview_boost_ms=24,early_eos="dispatch")
        cfg = dict(engine=engine,per_port=50,driver="threads",ready_sha256=[],
                   reference_plan_sha256="serial",eager_plan_sha256="live",runtime_sha256=review["TURBO_PCM_RUNTIME"])
        b = dict(model_id="test",workers=2,lanes=200,batch_size=10,batch_wait_ms=0,
                 short_profile_sha256=window["profile_sha256"],short_repeat_guard=True,
                 early_eos=dict(mode="dispatch",verified=True), preview_boost_ms=24,preview_counts_verified=True,
                 turbo_graph=dict(policy=policy,verified=True))
        common = dict(model="test",bound_model=dict(device="npu",probe_sha256="test",cache_key="2"*64))
        ref = dict(batch_size=1,graph_key="serial",turbo_graph=policy,short_window=window,
                   short_repeat_guard="periodic_suffix_20_v1")
        files = {"batch/summary.json":dict(common,execution_plan=ref,stopped_cleanly=True)}
        shutdown = []
        for i,folder in enumerate(("live","live-2"),1):
            plan = dict(ref,**engine,device="910B3",eos_interval=4,graph_key="live",
                        encoder_trial=dict(mode="short-graph"),decoder_trial=dict(mode="vector-graph"),eager_frontend="npu-dft")
            ready = dict(common,pid=i,batch_size=10,batch_wait_ms=0,queue_capacity=48,execution_plan=plan)
            files[folder+"/ready.json"] = ready
            cfg["ready_sha256"].append(review["identity"](ready))
            record = dict(pid=i,fixed_decoder=dict(turbo_graph=dict(policy=policy)))
            files[folder+"/exit.json"] = record
            shutdown.append(dict(verified=True,turbo_graph=dict(policy=policy),exit_sha256=review["identity"](record)))
        def read(name,pin=None):
            if pin:
                self.assertEqual(pin,review["identity"](files[name]))
            return files[name]
        def settings():
            return review["settings"](read,b,cfg,dict(shutdown=shutdown))[0]
        self.assertEqual(review["graph_mode"](settings()), "direct-turbo-pcm")
        for target,change in ((cfg,dict(runtime_sha256="0"*64)), (policy,dict(pcm=False)),
                              (ref,dict(turbo_graph=dict(mode="both"))),
                              (shutdown[1],dict(turbo_graph=dict(policy=dict(mode="both"))))):
            with patch.dict(target,change), self.assertRaises(ValueError):
                settings()

    def test_select_review_binds_serial_both_owners_and_recorded_policy(self):
        for cap, n, queue in ((512,2048,96), (576,2048,96), (544,2176,112), (1024,4096,128)):
            with self.subTest(cap=cap,lanes=n):
                self.select_review(cap,n,queue)
                self.select_review(cap,n,queue,pcm16=True)
                self.select_review(cap,n,queue,pinned=True)

    def test_distil_pcm_review_binds_runtime_and_registered_family(self):
        self.select_review(128,448,48,distil=True)

    def test_queue_extension_binds_new_runtime_and_both_owners(self):
        for queue in (128,144,160,192):
            self.select_review(640,2496,queue,queue_kit=True)
        for flags in (dict(pinned=True),dict(pcm16=True),{}):
            with self.assertRaisesRegex(ValueError,"service options"):
                self.select_review(640,2496,144,**flags)
        with self.assertRaisesRegex(ValueError,"service options"):
            self.select_review(640,2496,176,queue_kit=True)

    def test_shared_pcm_kit_checks_family_and_vocabulary_even_below_the_wider_trial(self):
        for family in ("base","small","tiny-multi","base-multi","small-en","medium-en","medium","distil-medium"):
            self.select_review(128,448,48,family=family)
            self.select_review(320,960,64,family=family)

    def select_review(self,cap,n,queue,pcm16=False,distil=False,pinned=False,family=None,queue_kit=False):
        review = runpy.run_path(str(entry["REVIEWER"]))
        pinned = pinned or queue_kit
        policy = dict(mode="select-pcm",select="av_select51864",repeat_guard=False)
        window = dict(method="position_fit4_v1",rows=288,profile_sha256="1"*64)
        engine = dict(batch_size=32,batch_wait_ms=1,queue_capacity=queue,tiny_graph=policy)
        limits = dict(wide_listener_limit=cap+4,connections_per_port=cap,listener_transport="asyncio-http-v1")
        cfg = dict(limits,engine=engine,per_port=n//4,driver="quad-asyncio",ready_sha256=[],
                   reference_plan_sha256="serial",eager_plan_sha256="live")
        if cap>512:
            cfg["runtime_sha256"] = "05f2106c68b03a6b6112e3d86ec5578d1748faf54164392d9e2e067872d52976"
        if pcm16:
            policy.update(mode="select-pcm16",pcm16=True)
            cfg["runtime_sha256"] = review["PCM16_RUNTIME"]
        if pinned:
            policy.update(mode="select-pcm16-pin",family="tiny.en",pcm16=True,pinned_upload=True)
            cfg["runtime_sha256"] = review["QUEUE_RUNTIME" if queue_kit else "PINNED_RUNTIME"]
        if distil:
            policy.update(mode="distil-select-pcm16",family="distil-small.en",pcm16=True)
            cfg.update(driver="threads",runtime_sha256=review["DISTIL_RUNTIME"])
            cfg.pop("connections_per_port")
            engine.update(batch_size=8)
        if family:
            label = {"base":"base.en","small":"small","small-en":"small.en","medium":"medium",
                     "tiny-multi":"tiny","base-multi":"base","medium-en":"medium.en",
                     "distil-medium":"distil-medium.en"}[family]
            policy.update(mode=family+"-select-pcm16",family=label,pcm16=True,
                          select="av_select51864" if label.endswith(".en") else "av_select51865")
            cfg.update(runtime_sha256=review["FAMILY_RUNTIME"])
            if cap == 128:
                cfg.update(driver="threads")
                cfg.pop("connections_per_port")
            engine.update(batch_size=8)
        b = dict(limits,model_id="test",workers=2,lanes=n,batch_size=engine["batch_size"],batch_wait_ms=1,
                 short_profile_sha256=window["profile_sha256"],short_repeat_guard=False,
                 port_clocks_verified=True,tiny_graph=dict(policy=policy,verified=True))
        common = dict(model="test",bound_model=dict(device="npu",probe_sha256="test",cache_key="2"*64))
        ref = dict(batch_size=1,graph_key="serial",tiny_graph=policy,short_window=window)
        files = {"batch/summary.json":dict(common,execution_plan=ref,stopped_cleanly=True)}
        shutdown = []
        for i,folder in enumerate(("live","live-2"),1):
            plan = dict(engine,device="910B3",eos_interval=4,graph_key="live",short_window=window,
                        encoder_trial=dict(mode="short-graph"),decoder_trial=dict(mode="vector-graph"),eager_frontend="npu-dft")
            ready = dict(common,**limits,**engine,pid=i,ports=[i,i+2],execution_plan=plan)
            files[folder+"/ready.json"] = ready
            cfg["ready_sha256"].append(review["identity"](ready))
            exit_info = dict(limits,pid=i,ports=ready["ports"],peak_connections=[n//4]*2,
                             fixed_decoder=dict(tiny_graph=dict(policy=policy)))
            if pinned:
                exit_info.update(physical_widths={"32":5,"16":2},
                                 encoder_work=dict(graph=dict(pinned_uploads={"32":5,"16":2})))
            files[folder+"/exit.json"] = exit_info
            shutdown.append(dict(verified=True,peak_connections=[n//4]*2,tiny_graph=dict(policy=policy),
                                 exit_sha256=review["identity"](exit_info)))
        def read(name,pin=None):
            if pin:
                self.assertEqual(pin, review["identity"](files[name]))
            return files[name]
        def settings():
            return review["settings"](read,b,cfg,dict(shutdown=shutdown))[0]
        if pinned:
            self.assertEqual(review["graph_mode"](settings()),"direct-queue" if queue_kit else "direct-pinned")
            if queue_kit:
                for folder in ("live","live-2"):
                    with patch.dict(files[folder+"/ready.json"],queue_capacity=96),self.assertRaises(ValueError):
                        settings()
            for target,change in ((cfg,dict(runtime_sha256=review["PCM16_RUNTIME"])),
                                  (policy,dict(pinned_upload=False)),(policy,dict(mode="select-pcm16")),
                                  (policy,dict(family="distil-small.en"))):
                with patch.dict(target,change),self.assertRaises(ValueError):
                    settings()
            # Even a valid exit digest must prove a pinned upload for each batch.
            for i,folder in enumerate(("live","live-2")):
                receipt = files[folder+"/exit.json"]
                with patch.dict(receipt["encoder_work"]["graph"],pinned_uploads={"32":5,"16":1}), \
                     patch.dict(shutdown[i],exit_sha256=review["identity"](receipt)), self.assertRaisesRegex(ValueError,"uploads"):
                    settings()
            return
        if distil or family:
            self.assertEqual(review["graph_mode"](settings()),"direct-"+(family or "distil")+"-pcm")
            wrong_select = "av_select51864" if policy["select"]=="av_select51865" else "av_select51865"
            for target,change in ((cfg,dict(runtime_sha256=review["PCM16_RUNTIME"])),
                                  (policy,dict(pcm16=False)),(policy,dict(family="tiny.en")),
                                  (policy,dict(select=wrong_select)),
                                  (ref,dict(tiny_graph=dict(mode="select-pcm16"))),
                                  (shutdown[1],dict(tiny_graph=dict(policy=dict(mode="select-pcm16"))))):
                with patch.dict(target,change), self.assertRaises(ValueError):
                    settings()
            return
        expected = "direct-pcm16" if pcm16 else "direct-capacity" if cap>512 else "direct-select"
        self.assertEqual(review["graph_mode"](settings()),expected)
        if pcm16:
            self.assertEqual(settings()["runtime_sha256"],review["PCM16_RUNTIME"])
            with patch.dict(policy,pcm16=False),self.assertRaises(ValueError):
                settings()
        if cap>512 or pcm16:
            with patch.dict(cfg,runtime_sha256="0"*64),self.assertRaises(ValueError):
                settings()
        else:
            with patch.dict(cfg,runtime_sha256=review["CAPACITY_RUNTIME"]):
                self.assertEqual(review["graph_mode"](settings()),"direct-capacity")
        for target,change in ((policy,dict(select="wrong")),(b,dict(port_clocks_verified=False)),
                              (ref,dict(tiny_graph=dict(mode="live-pcm"))),
                              (shutdown[1],dict(tiny_graph=dict(policy=dict(mode="live-pcm"))))):
            with patch.dict(target,change),self.assertRaises(ValueError):
                settings()

    def test_quick_high_grid_keeps_host_review_and_extra_queues_are_optional(self):
        a = args()
        a.lanes = [2048,2112,2176]
        a.direct_mode = "direct-capacity"
        a.batch_sizes = [32]
        for size in (96,112,128):
            a.queue_capacity = size
            entry["validate_grid"](Namespace(error=self.fail),a)
            self.assertEqual(a.connections,544)
        with tempfile.TemporaryDirectory() as tmp:
            a.out = Path(tmp)
            def run(argv,receipt,log):
                self.assertEqual(argv[2],entry["REVIEWER"])
                receipt.write_text("{}")
                return Namespace(returncode=0)
            invoke=entry["invoke"]
            with patch.dict(invoke.__globals__,run_direct=run):
                invoke(a,"compare",["recommend-short","--json"])
                a.direct_mode = "direct-pcm16"
                entry["validate_grid"](Namespace(error=self.fail),a)
                invoke(a,"compare-pcm16",["recommend-short","--json"])
                a.direct_mode = "direct-queue"
                for size in (144,160,192):
                    a.queue_capacity = size
                    entry["validate_grid"](Namespace(error=self.fail),a)
                invoke(a,"compare-queue",["recommend-short","--json"])
                a.direct_mode = "direct-pinned"
                with self.assertRaisesRegex(AssertionError,"queue capacity"):
                    entry["validate_grid"](Namespace(error=self.fail),a)
                a.direct_mode = "direct-turbo-pcm"
                invoke(a,"compare-turbo",["recommend-short","--json"])
                for tag in ("base","small"):
                    a.direct_mode = "direct-"+tag+"-pcm"
                    invoke(a,"compare-"+tag,["recommend-short","--json"])
        a.direct_mode = "direct-select"
        a.lanes = [2048]
        with self.assertRaisesRegex(AssertionError,"queue capacity"):
            entry["validate_grid"](Namespace(error=self.fail),a)

    def test_prompt_wise_replay_applies_to_each_seed_and_uses_recording_weights(self):
        reviewer=runpy.run_path(str(entry["REVIEWER"]))
        allowed = dict(en=dict(words=200,clips=20,limit=0.5),yo=dict(words=10,clips=1,limit=0.5))
        q=dict(by_prompt_language=dict(
               en=dict(clips=20,reference_words=200,finals=8000,errors_equal_clip=0,wer_percent=0),
               yo=dict(clips=1,reference_words=10,finals=80,errors_equal_clip=0.1,wer_percent=1)),
               overall=dict(clips=21,reference_words=210,finals=8080,errors_equal_clip=0.1))
        scores=reviewer["language_scores"](q,allowed)
        self.assertEqual(scores["yo"]["wer_percent"],1)
        def read(path,index,*,prompt_budgets):
            self.assertEqual(prompt_budgets,allowed)
            seed=path
            row=dict(input=index,lanes=128,config=dict(workers=2,batch_size=8),failed=0,driver="threads",
                     paired_pass=4,paired_total=4,physical_pass=16,physical_total=16,
                     p95_pass=True,all_on_time=True,under_20=False,quality_gap=None,
                     wer_percent=.048 if index==2 else 0,wer_rise_pp=0.0,
                     by_language=scores if index==2 else dict(yo=dict(wer_percent=0,limit=.5)),
                     worst_lane_p95_ms=dict(first=90,final=110),worst_window_p95_ms=dict(first=84,final=124))
            return ("model","build","labels","serial",120,seed), dict(seed=seed,seconds=120),row,path
        compare=reviewer["compare"]
        with patch.dict(compare.__globals__,collect=read):
            result=compare([1,2],.5,required_seeds=[1,2],prompt_budgets=allowed)["groups"][0]
        self.assertIsNone(result["suggestion"])
        self.assertIn("language_wer",result["runs"][1]["excluded"])
        q["overall"]["errors_equal_clip"]=0
        with self.assertRaisesRegex(ValueError,"prompt totals"):
            reviewer["language_scores"](q,allowed)
        a=args()
        a.prompt_budgets=allowed
        def call(argv,receipt,log):
            self.assertEqual(argv[2],entry["REVIEWER"])
            self.assertEqual(json.loads(argv[argv.index("--prompt-budgets")+1]),allowed)
            receipt.write_text("{}")
            return Namespace(returncode=0)
        with tempfile.TemporaryDirectory() as work, patch.dict(entry["invoke"].__globals__,run_direct=call):
            a.out=Path(work)
            entry["invoke"](a,"compare",["recommend-short","--json"])

    def test_wait_for_idle_counters_before_spending_the_only_retry(self):
        idle = entry["idle_for_retry"]
        self.assertTrue(idle(IDLE))
        self.assertFalse(idle(IDLE.replace(b"| 0   0", b"| 7   0")))
        self.assertFalse(idle(IDLE.replace(b"24 / 65536", b"100 / 500")))
        self.assertFalse(idle(IDLE.splitlines()[0]))
        self.assertFalse(idle(IDLE.splitlines()[1]))

    def test_only_retry_before_direct_has_started_a_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            script=folder/"test.sh"
            script.write_text('echo "AscendVox 未完成。设备仍在忙或显存占用已达 20%。" >&2\n'
                              'if [ "$1" = called ]; then echo "物理卡 0，运行记录保存在 /run" >&2; fi\n'
                              'if [ "$1" = data ]; then echo done; fi\nexit 2\n')
            with patch("subprocess.check_output",return_value=IDLE) as idle:
                for mode in ("called","data","first"):
                    log=folder/(mode+".log")
                    rc=entry["run_direct"](["bash",script,mode],folder/(mode+".json"),log)
                    self.assertEqual(rc.returncode,2)
                    self.assertEqual(log.with_suffix(".busy.log").is_file(),mode=="first")
                self.assertEqual(idle.call_count,1)

    def test_wait_for_previous_post_run_audit_before_first_start(self):
        import os, fcntl
        with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,ASCENDVOX_HOME=tmp):
            folder=Path(tmp)
            log=folder/"first.log"
            script=folder/"first.sh"
            script.write_text('if [ -f "$1" ]; then echo ready; exit 0; fi\n'
                              'echo "AscendVox 未完成。本目录有命令正在执行。请等待该命令完成。" >&2\nexit 2\n')
            with (folder/"control.lock").open("wb") as owner:
                fcntl.flock(owner,fcntl.LOCK_EX)
                with patch("time.sleep",side_effect=lambda _:owner.close()) as waited, \
                        patch("subprocess.check_output",return_value=IDLE):
                    r=entry["run_direct"](["bash",script,folder/"first.busy.log"],folder/"out",log)
                waited.assert_called_once()
            self.assertEqual(r.returncode,0)
            self.assertEqual((folder/"out").read_text(),"ready\n")

    def test_replay_only_contenders_with_independent_seeds(self):
        choose = runpy.run_path(str(entry["REVIEWER"]))["choose"]
        for params in (["--confirm-seed","1217"],["--confirm-seed","-1217"],
                       ["--confirm-seed","12","--confirm-seed","12"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                args(*params)
        a = args("--confirm-seed","3141","--confirm-seed","1579")
        runs, trials = [], []
        def launch(opts,label,cmd):
            if cmd[0]=="recommend-short":
                self.assertEqual(cmd[cmd.index("--require-seeds")+1],"1217,3141,1579")
                group=dict(runs=runs, required_seeds=[1217,1579,3141])
                choose(group,8,0.5,False)
                return int(group["suggestion"] is None), dict(incomplete=[], duplicate_inputs=[], groups=[group])
            def number(key):
                return int(cmd[cmd.index("--"+key)+1])
            n, w, seed = number("lanes"), number("batch-wait-ms"), number("seed")
            trials.append((w,n,seed))
            fail = (w,n,seed) == (0,160,3141)
            config = dict(workers=2,batch_size=8,batch_wait_ms=w,queue_capacity=48,
                          connections_per_port=64,repeat_guard=False,early_eos=None,fitted=False)
            runs.append(dict(input=len(trials),lanes=n,seed=seed,config=config,failed=0,
                             paired_pass=4,paired_total=4,physical_pass=16,physical_total=16,
                             p95_pass=not fail,all_on_time=False,under_20=False,quality_gap=None,
                             wer_percent=7,wer_rise_pp=0,worst_lane_p95_ms=dict(first=125 if fail else 90+w,final=110),
                             worst_window_p95_ms=dict(first=84,final=124)))
            return int(fail), dict(ok=not fail,model_id="test",lanes=n,workers=2,batch_size=8,batch_wait_ms=w,
                                   seconds=300,seed=seed,run=str(Path(label).resolve()))
        result=search(a,launch)
        self.assertEqual(trials,[(w,n,1217) for w in (0,1) for n in (144,152,160)]+
                         [(0,160,3141),(1,160,3141),(1,160,1579)])
        self.assertEqual(result["suggestion"]["inputs"],[6,8,9])
        self.assertEqual(result["comparison"]["groups"][0]["pending"],[])
        self.assertEqual(runs[2]["excluded"],["missing_seeds","repeat_disagrees"])

    def test_representative_fit_separates_all_candidates_from_the_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for i in range(6):
                p = root/f"{i}.wav"
                with wave.open(str(p), "wb") as dst:
                    dst.setparams((1, 2, 16000, 0, "NONE", ""))
                    dst.writeframes(bytes([i+1, 0]) * 32000)
                rows.append(json.dumps(dict(path=p.name))+"\n")
            a = args("--calibration-manifest", str(root/"fit"), "--calibration-selection", "representative")
            a.manifest = root/"jobs"
            a.calibration_manifest.write_text("".join(rows[:5]))
            a.manifest.write_text(rows[4])
            def call(opt, label, cmd):
                self.assertEqual(cmd[cmd.index("--calibration-selection")+1], "representative")
                return 0, dict(model_id="test", teacher_rows=4, short_profile=str(root/"f"),
                               short_profile_sha256="a"*64, calibration_selection={"method":"representative"})
            with self.assertRaisesRegex(Incomplete, "outside"):
                entry["prepare"](a,call)
            a.manifest.write_text(rows[5])
            entry["prepare"](a,call)
            self.assertEqual(a.short_profile,root/"f")

    def test_fit_one_time_and_skip_only_the_congested_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for i in range(5):
                p = root/f"{i}.wav"
                with wave.open(str(p), "wb") as dst:
                    dst.setparams((1, 2, 16000, 0, "NONE", ""))
                    dst.writeframes(bytes([i, 0]) * 32000)
                rows.append(json.dumps(dict(path=p.name))+"\n")
            a = args("--all-on-time", "--preview-boost-ms", "24", "--early-eos", "dispatch", "--short-repeat-guard",
                     "--calibration-manifest", str(root/"fit"), "--baseline-run", str(root/"base"))
            a.manifest = root/"jobs"
            a.calibration_manifest.write_text("".join(rows[:4]))
            a.manifest.write_text(rows[4])
            calls, trials = [], []
            def launch(opts, label, cmd):
                calls.append(cmd[0])
                if cmd[0] == "prepare-short":
                    return 0, dict(model_id="test", teacher_rows=4, short_profile=str(root/"f"),
                                   short_profile_sha256="a"*64)
                if cmd[0] == "benchmark-short":
                    def read(s):
                        return cmd[cmd.index(s)+1]
                    n = int(read("--lanes"))
                    w = int(read("--batch-wait-ms"))
                    self.assertEqual(read("--short-profile-sha256"), "a"*64)
                    self.assertEqual(read("--early-eos"), "dispatch")
                    self.assertEqual(read("--preview-boost-ms"), "24")
                    self.assertIn("--short-repeat-guard", cmd)
                    trials.append((w, n))
                    ok = (w, n) != (0, 152)
                    return int(not ok), dict(ok=ok, model_id="test", lanes=n, workers=2,
                                            batch_size=8, batch_wait_ms=w, seconds=300,
                                            seed=1217, run=str(root/label))
                self.assertEqual(cmd[0], "recommend-short")
                self.assertIn("--all-on-time", cmd)
                self.assertEqual(Path(cmd[cmd.index("--baseline-run")+1]), root/"base")
                w, n = trials[-1]
                row = dict(input=len(trials), lanes=n, excluded=["window_miss"] if (w,n)==(0,152) else [])
                return 0, dict(incomplete=[], duplicate_inputs=[], groups=[
                    dict(runs=[row], suggestion=dict(lanes=144 if not w else n))])
            report = search(a, launch)
            self.assertEqual(trials, [(0,144), (0,152), (1,144), (1,152), (1,160)])
            self.assertEqual(report["suggestion"]["lanes"], 160)
            self.assertEqual(calls, ["prepare-short"]+["benchmark-short", "recommend-short"]*5)
            a.manifest.write_text(rows[0])
            with self.assertRaises(Incomplete):
                search(a, launch)
            self.assertEqual(len(calls), 11)

    def test_no_device_for_plan(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            code = entry["main"](["--registered", "m", "--expect-id", "id", "--manifest", "missing",
                "--references", "missing", "--out", "out", "--lanes", "384", "512",
                "--max-wer", "8", "--max-wer-rise-pp", ".5", "--plan"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out.getvalue())["connections_per_port"], 128)
        with contextlib.redirect_stderr(io.StringIO()):
            for opt in (["--seconds","30"], ["--min-p95-headroom-pct","nan"], ["--min-p95-headroom-pct","100"], ["--short-profile","file"], ["--workers","1"],
                        ["--batch-sizes","0"], ["--max-wer","nan"], ["--lanes","8","4"]):
                with self.subTest(opt=opt), self.assertRaises(SystemExit):
                    args(*opt)

    def test_pick_minimum_connection_limit_for_largest_load(self):
        for n, cap in ((256,64), (512,128), (516,192), (768,192), (772,256), (1024,256)):
            with self.subTest(lanes=n):
                self.assertEqual(args("--lanes", "128", str(n)).connections, cap)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            args("--lanes", "1028")

    def test_wrong_model_stops_search(self):
        with self.assertRaises(Incomplete):
            search(args(), lambda *x: (0, dict(ok=True, model_id="another")))

    def test_serial_references_are_local_to_fresh_calls_in_one_search_and_seed(self):
        from unittest.mock import Mock, patch
        a = args("--confirm-seed","13")
        live = []
        seen = []
        def response(cmd, *, historical=False):
            def number(option):
                return int(cmd[cmd.index(option)+1])
            seed, n = number("--seed"), number("--lanes")
            source = str(a.out / ("historical" if historical else f"owner-{len(seen)}"))
            rec = dict(ok=True, model_id="test", run=source, lanes=n, workers=2, seconds=300, seed=seed,
                       batch_size=number("--batch-size"), batch_wait_ms=number("--batch-wait-ms"))
            if historical:
                # A previous search may advertise support too. Its B1 must not seed this one.
                rec["serial_reference"] = dict(source=source, sha256="c"*64, reused=False)
            else:
                prior = cmd[cmd.index("--serial-source")+1] if "--serial-source" in cmd else None
                pin = cmd[cmd.index("--serial-sha256")+1] if prior else "a"*64 if seed==1217 else "b"*64
                live.append((seed,prior,pin))
                if mode != "legacy":
                    rec["serial_reference"] = dict(source=prior or source, sha256=pin, reused=bool(prior))
                    if prior and mode=="changed":
                        rec["serial_reference"]["sha256"]="d"*64
            seen.append(dict(input=len(seen)+1, lanes=n, seed=seed, excluded=[]))
            return rec

        def launch(argv, *, stdout, **kwargs):
            stdout.write(json.dumps(response(argv)).encode())
            return Mock(returncode=0)

        def call(opts,label,cmd):
            if cmd[0]=="recommend-short":
                group = dict(runs=seen, suggestion={}, required_seeds=[13,1217])
                return 0, dict(incomplete=[],duplicate_inputs=[],groups=[group])
            if label=="run-001":
                return 0, response(cmd,historical=True)
            return entry["invoke"](opts,label,cmd)

        def strategy(opts,measure,steps):
            for i,seed in enumerate((1217,1217,13,1217,13,1217)):
                review = measure(8 if i<3 else 10,i%2,144+4*i,seed)
            return review

        with tempfile.TemporaryDirectory() as tmp, patch.object(entry["subprocess"],"run",side_effect=launch):
            for mode in ("fitted","graded","legacy","changed"):
                seen.clear()
                live.clear()
                a.out = Path(tmp)/mode
                a.out.mkdir()
                if mode=="changed":
                    with self.assertRaisesRegex(Incomplete,"different serial reference"):
                        search(a,call,strategy=strategy)
                    continue
                self.assertEqual(len(search(a,call,strategy=strategy)["tested"]),6)
                self.assertFalse(hasattr(a,"_serial_sources"))
                sources = [None,None,*[str(a.out/f"owner-{i}") for i in (1,2,1)]]
                self.assertEqual([source for _,source,_ in live], [None]*5 if mode=="legacy" else sources)
                self.assertEqual([pin for _,_,pin in live], [code*64 for code in "ababa"])


if __name__ == "__main__":
    unittest.main()
