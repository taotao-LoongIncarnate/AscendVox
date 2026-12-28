"""Direct model routing, independent fit data and adaptive capacity. No device is required."""
from pathlib import Path
from unittest.mock import patch
import contextlib
import io
import json
import runpy
import subprocess
import tempfile
import unittest
import wave

T = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tools/auto_whisper.py"))
CHOOSE = runpy.run_path(str(T["SWEEP"]["REVIEWER"]))["choose"]


class Automatic(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="Model's test ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.audio = self.root/"wav"
        self.audio.mkdir()
        self.launcher = self.root/"local command.sh"
        self.launcher.touch()
        self.model = self.root/"model"
        self.model.mkdir()
        self.geometry = dict(d_model=1280,encoder_layers=32,decoder_layers=32,num_mel_bins=128)
        (self.model/"config.json").write_text(json.dumps(self.geometry))
        self.new_audio(0)

    def new_audio(self, index, sec=2):
        with wave.open(str(self.audio/f"{index}.wav"),"wb") as f:
            f.setparams((1,2,16000,0,"NONE","NONE"))
            f.writeframes(bytes([index+1,0,0,0])*8000*sec)

    def args(self,*extra):
        return T["options"]([str(self.model),str(self.audio),"--language","en",
                             "--out",str(self.root/"out"),"--launcher",str(self.launcher),*extra])

    def test_known_direct_startup_failures_reach_the_caller_without_private_log_text(self):
        sweep = T["SWEEP"]
        def fail(a):
            a.out = self.root
            sweep["invoke"](a, "baseline", ["batch"])
        stdout,stderr = io.StringIO(),io.StringIO()
        self.launcher.write_text("echo 'private-log-text' >&2\n"
                                 "echo 'AscendVox 未完成。安装至少需要 3 GiB 可写空间，模型与结果另计。' >&2\n"
                                 "exit 2\n")
        with patch.dict(T["main"].__globals__, execute=fail), contextlib.redirect_stdout(stdout), \
                contextlib.redirect_stderr(stderr):
            code = T["main"]([str(self.model),str(self.audio),"--launcher",str(self.launcher)])
        self.assertEqual(code,2)
        receipt = json.loads(stdout.getvalue())
        self.assertEqual((receipt["event"],receipt["status"],receipt["stage"],receipt["reason"]),
                         ("tuning","incomplete","baseline","install_space"))
        self.assertIn("3 GiB", receipt["action"])
        self.assertNotIn("private-log-text",stdout.getvalue()+stderr.getvalue())
        log = self.root/"baseline.log"
        self.assertIn("private-log-text",log.read_text())
        log.write_text("设备仍在忙或显存占用已达 20%。\n")
        self.assertEqual(sweep["startup_error"]("check",log).receipt["reason"],"resource_busy")
        log.write_text("other failure")
        self.assertIsNone(sweep["startup_error"]("check",log))

    def test_resume_preview_selects_general_only_and_leaves_old_output_untouched(self):
        old = self.root / "old"
        (old/"short").mkdir(parents=True)
        flags = ["--resume-from",str(old),"--plan"]
        result = T["execute"](self.args(*flags))
        self.assertEqual(result["route"],"general")
        self.assertEqual(result["resume"],dict(source=str(old),reused=[],measured=[]))
        self.assertFalse((self.root/"out").exists())
        self.assertEqual(list((old/"short").iterdir()), [])
        for extra in (["--mode","batch"],["--route","native"],["--out",str(old/"new")]):
            with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
                self.args(*flags,*extra)

    def test_native_resume_preview_inherits_workload_but_grades_with_current_limits(self):
        for i in range(1,56):
            self.new_audio(i,5 if i>35 else 2)
        old = self.root/"old"
        (old/"native").mkdir(parents=True)
        search = old/"native/search.json"
        plan = dict(strategy="shared_owner",lanes=[144,152],seconds=90,seed=11,confirm_seed=[13],
                    variants=["pipe20-vec40-wide16-c256"],max_wer_rise_pp=5)
        search.write_text(json.dumps(dict(plan=plan,calibration=str(old/"inputs/fit-native.jsonl"))))
        flags = ["--resume-from",str(old),"--plan","--max-wer-rise-pp","0.1"]
        report = T["execute"](self.args(*flags))
        self.assertEqual(report["route"],"native")
        for key in ("lanes","seconds","seed","confirm_seed","variants"):
            self.assertEqual(report["plan"][key],plan[key])
        self.assertEqual(report["plan"]["max_wer_rise_pp"],.1)
        self.assertIn("native_teacher_indices",report["input"])
        self.assertFalse(report["resume"]["reused"])
        self.assertFalse((self.root/"out").exists())
        for extra in (["--fresh-owner"],["--route","general"],["--mode","batch"],["--seed","1"],
                      ["--seconds","120"],["--quick"],["--lanes","152"],["--out",str(old/"new")]):
            with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
                self.args(*flags,*extra)

    def test_native_resume_compares_new_recordings_and_keeps_new_tables(self):
        link = runpy.run_path(str(T["HERE"]/"resume_native.py"))["link_inputs"]
        a = self.args()
        a.resume_from = self.root/"old"
        a.resume_from.mkdir()
        a.out.mkdir()
        original = a.resume_from/"inputs"
        staged = self.root/"staged"
        for dest in (original,staged):
            T["AUDIO"]["prepare"](self.audio,dest,workload="live",language="en",prefer_native=True)
        current = link(a,staged)
        self.assertFalse((original/"order.jsonl").samefile(current/"order.jsonl"))
        item = next((original/"audio").glob("*.wav")).relative_to(original)
        self.assertTrue((original/item).samefile(current/item))
        (staged/item).write_bytes(b"changed")
        a.out = self.root/"another"
        a.out.mkdir()
        with self.assertRaisesRegex(ValueError,"changed native recordings"):
            link(a,staged)

    def test_resume_rechecks_failed_replays_ignores_incomplete_and_requires_same_workload(self):
        mod = runpy.run_path(str(Path(T["__file__"]).with_name("resume_short.py")))
        old = self.root/"old"
        prior = old/"short/graded"
        prior.mkdir(parents=True)
        (old/"inspect.json").write_text(json.dumps(dict(model_id="m")))
        a = self.args("--resume-from",str(old))
        a.out.mkdir()
        a.expect_id = "m"
        a.manifest = a.out/"order.jsonl"
        a.manifest.write_text(json.dumps(dict(request_id="x", language="en",path=str(self.audio/"0.wav"),
                                             pcm_sha256="1"*64))+"\n")
        a.references = a.out/"labels.jsonl"
        a.references.write_bytes(b"label")
        a.short_repeat_guard = False
        a.queue_capacity,a.connections = 48,64
        a.short_profile_sha256 = a.early_eos = a.preview_boost_ms = None
        base = self.root/"runs/current/batch"
        run = self.root/"runs/original"
        for work in (base,run/"batch"):
            work.mkdir(parents=True)
            (work/"metadata.json").write_text(json.dumps(dict(runtime=dict(code_sha256="same"))))
        (run/"replay").mkdir()
        (a.out/"baseline.log").write_text("物理卡 3，已完成")
        calls = []
        def call(a, label, cmd):
            calls.append(label)
            return 0,dict(run=str(base),release_id="rc3")
        resume = mod["Resume"](a,call)
        resume(a,"baseline",["batch"])
        (run/"replay/plan.json").write_text(json.dumps(dict(input_sha256=resume.input_hash,
            labels_sha256=mod["sha256"](a.references.read_bytes()).hexdigest())))
        a.out = a.out/"graded"
        a.out.mkdir()
        params = dict(lanes=176,seconds=300,workers=2,batch_size=8,batch_wait_ms=0,seed=1579)
        cmd = ["benchmark-short"]
        for k,v in params.items():
            cmd.extend(["--"+k.replace("_","-"),str(v)])
        b = dict(params,model_id="m",run=str(run),short_repeat_guard=False,short_profile_sha256=None)
        (run/"benchmark.json").write_text(json.dumps(b))
        rec = dict(b,ok=False,release_id="rc3")
        (prior/"run-001.json").write_text("{")
        (prior/"run-002.json").write_text(json.dumps(rec))
        (prior/"run-002.log").write_text("物理卡 3，已完成")
        row = dict(config=dict(queue_capacity=48,connections_per_port=64,early_eos=None),p95_pass=False)
        with patch.dict(mod["REVIEW"],collect=lambda p,i:(None,None,row,"trace")):
            resume.labels_hash = mod["sha256"](a.references.read_bytes()).hexdigest()
            resume.card = 2
            self.assertIsNone(resume.previous(a,cmd))
            resume.card = 3
            resume.labels_hash = "2"*64
            self.assertIsNone(resume.previous(a,cmd))
            resume.labels_hash = mod["sha256"](a.references.read_bytes()).hexdigest()
            a.direct_mode = "direct-tiny"
            self.assertIsNone(resume.previous(a,cmd))
            row["config"]["tiny_graph"] = "live-pcm"
            self.assertIsNotNone(resume.previous(a,cmd))
            a.direct_mode = "direct-select"
            self.assertIsNone(resume.previous(a,cmd))
            row["config"]["tiny_graph"] = "select-pcm"
            self.assertIsNotNone(resume.previous(a,cmd))
            a.direct_mode, a.connections = "direct-capacity", 576
            self.assertIsNone(resume.previous(a,cmd))
            row["config"]["connections_per_port"] = 576
            self.assertIsNotNone(resume.previous(a,cmd))
            a.direct_mode = "direct-pcm16"
            self.assertIsNone(resume.previous(a,cmd))
            with patch.dict(row["config"],tiny_graph="select-pcm16",runtime_sha256=mod["REVIEW"]["PCM16_RUNTIME"]):
                self.assertIsNotNone(resume.previous(a,cmd))
                a.direct_mode = "direct-capacity"
                self.assertIsNone(resume.previous(a,cmd))
            a.direct_mode = "direct-pinned"
            self.assertIsNone(resume.previous(a,cmd))
            with patch.dict(row["config"],tiny_graph="select-pcm16-pin",runtime_sha256=mod["REVIEW"]["PINNED_RUNTIME"]):
                self.assertIsNotNone(resume.previous(a,cmd))
                a.direct_mode = "direct-queue"
                self.assertIsNone(resume.previous(a,cmd))
                a.queue_capacity = 144
                row["config"].update(runtime_sha256=mod["REVIEW"]["QUEUE_RUNTIME"],queue_capacity=144)
                self.assertIsNotNone(resume.previous(a,cmd))
                a.queue_capacity = 160
                self.assertIsNone(resume.previous(a,cmd))
                a.queue_capacity = 48
                a.direct_mode = "direct-pcm16"
                self.assertIsNone(resume.previous(a,cmd))
            a.direct_mode = "direct-capacity"
            a.connections = 608
            self.assertIsNone(resume.previous(a,cmd))
            a.connections = row["config"]["connections_per_port"] = 64
            with patch.dict(row["config"],tiny_graph="small-select-pcm16",short_frames=288,
                            runtime_sha256=mod["REVIEW"]["FAMILY_RUNTIME"]):
                a.direct_mode = "direct-small-pcm"
                self.assertIsNotNone(resume.previous(a,cmd))
                a.direct_mode = "direct-base-pcm"
                self.assertIsNone(resume.previous(a,cmd))
            a.direct_mode = "direct-tiny"
            self.assertIsNone(resume.previous(a,cmd))
            a.direct_mode = "direct-wide"
            self.assertIsNone(resume.previous(a,cmd))
            del row["config"]["tiny_graph"]
            a.direct_mode = "direct-turbo-pcm"
            row["config"].update(turbo_graph="both-pcm",short_frames=256,fitted=True)
            self.assertIsNone(resume.previous(a,cmd))
            row["config"]["runtime_sha256"] = mod["REVIEW"]["TURBO_PCM_RUNTIME"]
            self.assertIsNotNone(resume.previous(a,cmd))
            a.direct_mode = "direct-turbo"
            self.assertIsNone(resume.previous(a,cmd))
            for key in ("runtime_sha256","turbo_graph","short_frames","fitted"):
                del row["config"][key]
            # Switching to the graded arm must use the freshly screened RC3 kit.
            a.direct_mode = "direct"
            resume.baseline["release_id"] = "other"
            self.assertIsNone(resume.previous(a,cmd))
            (a.out/"check.log").write_text("物理卡 3，已完成")
            resume(a,"check",["batch"])
            resume.labels_hash = None
            self.assertEqual(resume(a,"run-001",cmd[:-1]+["3141"])[0],0)
            self.assertEqual(resume(a,"run-002",cmd),(1,rec))
            self.assertIsNone(resume.previous(a,cmd))
        self.assertEqual(calls,["baseline","check","run-001"])
        self.assertEqual(resume.report["measured"],["graded/run-001"])
        self.assertEqual(resume.report["reused"][0]["previous"],"run-002")
        self.assertEqual((prior/"run-001.json").read_text(),"{")
        self.assertEqual(json.loads((a.out/"run-002.json").read_bytes()),rec)

    def test_requesting_over_1024_uses_a_separate_direct_kit(self):
        self.geometry.update(d_model=384,encoder_layers=4,decoder_layers=4,num_mel_bins=80)
        (self.model/"config.json").write_text(json.dumps(self.geometry))
        for i in range(1,9):
            self.new_audio(i,2)
        for top,mode in ((1024,"direct"), (1028,"direct-wide"),(1344,"direct-wide"),(2048,"direct-wide")):
            with self.subTest(top=top):
                a = self.args("--mode","live","--route","general","--lanes","960",str(top),"--plan")
                result = T["execute"](a)
                self.assertEqual(result["direct_mode"], mode)
                self.assertEqual(result["lanes"][-1], top)
                self.assertFalse(result["device_test_requested"])
        with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
            self.args("--lanes","2052")

    def tiny_hint(self,a):
        a.preview = dict(is_multilingual=False,vocab_size=51864,missing=[],source_format="hf-safetensors")
        a.expect_id = a.registered = a.adapter_result = a.hf_layout = None
        return self.geometry, ["en"]

    def family_registration(self, small):
        # Header-only fixture. The actual Direct inspection is simulated separately.
        d, depth = (768,12) if small else (512,6)
        self.geometry = dict(d_model=d,encoder_layers=depth,decoder_layers=depth,num_mel_bins=80,
                             encoder_attention_heads=d//64,decoder_attention_heads=d//64,
                             encoder_ffn_dim=4*d,decoder_ffn_dim=4*d)
        self.model = self.root/("wsp-"+("a" if small else "b")*64)
        snap = self.model/"snapshot"
        snap.mkdir(parents=True)
        registry = T["MODEL"]["REG"]
        for key in (*registry.AUX,registry.WEIGHTS):
            (snap/key).touch()
        spec = dict(geometry=self.geometry,vocab=51865 if small else 51864,tied=True,multilingual=small,
                    prompts={"en":[50258,50259,50359,50363]} if small else {"en":[50257,50362]})
        (self.model/"model.json").write_text(json.dumps(dict(model_id=self.model.name,spec=spec)))

    def test_pcm16_layouts_route_before_and_after_inspection(self):
        layouts = [
            ("tiny-multi","tiny",6,4,4), ("base","base.en",8,6,6), ("base-multi","base",8,6,6),
            ("small-en","small.en",12,12,12), ("small","small",12,12,12),
            ("medium-en","medium.en",16,24,24), ("medium","medium",16,24,24),
            ("distil-medium","distil-medium.en",16,24,2),
        ]
        select = T["SHORT"]["family_mode"]
        kits = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tools"/"wide_direct.py"))
        self.assertEqual(set(T["SHORT"]["FAMILY_START"]), set(T["SWEEP"]["FAMILY_MODES"]))
        self.assertEqual(len(T["SWEEP"]["FAMILY_MODES"]), len(layouts))
        for tag,family,h,enc,dec in layouts:
            multi = not family.endswith(".en")
            width, prompt = (51865,4) if multi else (51864,2)
            geometry = dict(num_mel_bins=80,d_model=64*h,encoder_layers=enc,decoder_layers=dec,
                            encoder_attention_heads=h,decoder_attention_heads=h)
            prompts = ["en","yo"] if multi else ["en"]
            plan = dict(operators=dict(logits=[64*h,width]),context=dict(prompt=prompt),max_tokens=256)
            mode = "direct-"+tag+"-pcm"
            with self.subTest(family=family):
                self.assertEqual(select(geometry,multi,prompts,vocab=width),mode)
                self.assertEqual(select(geometry,multi,prompts,plan=plan),mode)
                self.assertEqual(kits["MODES"][mode],("family",{"ASCENDVOX_TINY_GRAPH":tag+"-select-pcm16"}))
                self.assertIsNone(select(geometry,multi,prompts,vocab=width-1))
                self.assertIsNone(select(geometry,multi,[],plan=plan))
                self.assertIsNone(select(geometry,multi,prompts,plan=dict(plan,max_tokens=448)))
                for field in geometry:
                    changed = dict(geometry)
                    changed[field] += 1
                    self.assertIsNone(select(changed,multi,prompts,vocab=width))
        self.assertIsNone(select(geometry,False,["yo"],vocab=51864))

    def test_family_registration_plans_are_read_only_and_keep_the_original_resume_release(self):
        def plan(*flags):
            return T["execute"](self.args("--plan",*flags))
        for i in range(1,11):
            self.new_audio(i)
        media = self.root/"Optimize/family.pyz"
        media.parent.mkdir()
        old = self.root/"prior"
        (old/"short").mkdir(parents=True)
        for small,mode in ((False,"direct-base-pcm"),(True,"direct-small-pcm")):
            self.family_registration(small)
            self.assertEqual(plan()["direct_mode"],"direct")
            with self.assertRaisesRegex(ValueError,"family.pyz"):
                plan("--live-graph","family-pcm")
            media.touch()
            automatic = plan()
            self.assertEqual((automatic["direct_mode"],automatic["model_id"]),(mode,self.model.name))
            self.assertEqual(automatic["defaults"]["fit"],256 if small else 288)
            self.assertEqual(automatic["defaults"]["batch"],8 if small else 12)
            self.assertEqual(automatic["first_trial"],224 if small else 512)
            self.assertFalse(automatic["device_test_requested"] or automatic["source"]["weights_verified"])
            self.assertEqual(plan("--live-graph","standard")["direct_mode"],"direct")
            high = plan("--live-graph","family-pcm","--lanes","128","2048")
            self.assertEqual((high["direct_mode"],high["defaults"]["connections_per_port"]),(mode,512))
            for release,expected in (("2026.12.27-rc3","direct"),("direct-lab-a40b69a38c51",mode)):
                (old/"short/baseline.json").write_text(json.dumps(dict(release_id=release)))
                self.assertEqual(plan("--resume-from",str(old))["direct_mode"],expected)
            meta = json.loads((self.model/"model.json").read_bytes())
            meta["spec"]["vocab"] = 51864 if small else 51865
            (self.model/"model.json").write_text(json.dumps(meta))
            self.assertEqual(plan()["direct_mode"],"direct")
            with self.assertRaisesRegex(ValueError,"supported 80-bin model"):
                plan("--live-graph","family-pcm")
            media.unlink()
        self.assertFalse((self.root/"out").exists())

    def test_family_pcm_checks_the_actual_registration_before_using_a_preview(self):
        self.family_registration(True)
        (self.root/"Optimize").mkdir()
        (self.root/"Optimize/family.pyz").touch()
        plan = dict(operators=dict(logits=[768,51865]),context=dict(prompt=4),max_tokens=256)
        def wrong(a,label,cmd):
            self.assertEqual(label,"inspect")
            return 0,dict(model_id=self.model.name,geometry=self.geometry,multilingual=True,prompts={"en":[]},
                          performance=dict(profiles=[],blocked_by=[]),plan=plan,
                          operator_trials=[dict(mode="short-graph",eligible=True)])
        for index,change in enumerate((dict(context=dict(prompt=2)),dict(max_tokens=128),
                                       dict(operators=dict(logits=[768,51864])))):
            a = self.args("--live-graph","family-pcm")
            a.out = self.root/str(index)
            with patch.dict(plan,change),self.assertRaisesRegex(ValueError,"matching projection and prompt"):
                T["execute"](a,wrong)

    def test_distil_requires_english_twelve_heads_and_separate_kit(self):
        self.geometry.update(d_model=768,encoder_layers=12,decoder_layers=4,num_mel_bins=80,
                             encoder_attention_heads=12,decoder_attention_heads=12)
        for i in range(1,11):
            self.new_audio(i)
        def preview(*opts):
            with patch.dict(T["MODEL"],hint=self.tiny_hint):
                return T["execute"](self.args("--live-graph","distil-pcm","--plan",*opts))
        with self.assertRaisesRegex(ValueError,"distil.pyz"):
            preview()
        (self.root/"Optimize").mkdir()
        (self.root/"Optimize/distil.pyz").touch()
        selected = preview("--lanes","384","448","480","512")
        self.assertEqual((selected["direct_mode"],selected["first_trial"]),("direct-distil-pcm",512))
        self.assertEqual((selected["defaults"]["batch"],selected["defaults"]["queue"]),(8,48))
        with patch.dict(T["MODEL"],hint=self.tiny_hint):
            automatic = T["execute"](self.args("--mode","live","--plan"))
            capped = T["execute"](self.args("--mode","live","--plan","--lanes","384"))
            ordinary = T["execute"](self.args("--mode","live","--plan","--live-graph","standard"))
            self.assertEqual(automatic["direct_mode"],"direct-distil-pcm")
            self.assertEqual((automatic["first_trial"],automatic["defaults"]["batch"]),(640,12))
            intermediate = T["execute"](self.args("--mode","live","--plan","--lanes","512","576"))
            self.assertEqual((intermediate["first_trial"],intermediate["defaults"]["batch"]),(576,10))
            self.assertEqual((capped["direct_mode"],ordinary["direct_mode"]),("direct","direct"))
        for changed in (dict(d_model=384),dict(encoder_attention_heads=6),dict(decoder_attention_heads=6),
                        dict(encoder_layers=4),dict(decoder_layers=2),dict(decoder_layers=12)):
            with patch.dict(self.geometry,changed), self.assertRaisesRegex(ValueError,"Distil-small.en"):
                preview()
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.args("--live-graph","distil-pcm","--lanes","1028")

    def test_tiny_en_automatic_capacity_requires_exact_shape_and_included_extension(self):
        self.geometry.update(d_model=384,encoder_layers=4,decoder_layers=4,num_mel_bins=80,
                             encoder_attention_heads=6,decoder_attention_heads=6)
        for i in range(1,11):
            self.new_audio(i)
        def preview(*opts):
            with patch.dict(T["MODEL"],hint=self.tiny_hint):
                return T["execute"](self.args("--mode","live","--plan",*opts))
        self.assertEqual(preview()["lanes"][-1],1024)
        (self.root/"Optimize").mkdir()
        (self.root/"Optimize/wide.pyz").touch()
        result=preview()
        self.assertEqual((result["first_trial"],result["lanes"][-1],result["direct_mode"]),
                         (1920,1920,"direct-tiny"))
        self.assertEqual((result["defaults"]["batch"],result["defaults"]["queue"]),(32,80))
        custom = preview("--lanes","1536","1792")["defaults"]
        self.assertEqual((custom["batch"],custom["queue"]),(26,64))
        self.assertEqual(preview("--lanes","1024","1280")["direct_mode"],"direct-tiny")
        self.assertEqual(preview("--lanes","1024")["direct_mode"],"direct")
        self.assertEqual(preview("--lanes","1344","--live-graph","standard")["direct_mode"],"direct-wide")
        self.assertEqual(preview("--live-graph","standard")["lanes"][-1],1024)
        self.assertEqual(preview("--lanes","128","256")["lanes"],[128,256])
        with self.assertRaisesRegex(ValueError,"select.pyz"):
            preview("--live-graph","select")
        (self.root/"Optimize/select.pyz").touch()
        with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
            preview("--lanes","2176")
        (self.root/"Optimize/capacity.pyz").touch()
        for n,cap in ((2052,544),(2176,544),(2180,576),(3072,768),(4096,1024)):
            high = preview("--lanes","2048",str(n))
            self.assertEqual((high["direct_mode"],high["first_trial"]),("direct-capacity",n))
            self.assertEqual(high["defaults"]["connections_per_port"],cap)
            self.assertEqual((high["defaults"]["batch"],high["defaults"]["queue"]),(32,128))
        self.assertEqual(preview("--lanes","2176","--live-graph","select")["direct_mode"],"direct-capacity")
        for opts in (("2050",),("2046","2176"),("4100",),("2176","--live-graph","standard"),
                     ("2176","--route","native"),("2176","--docker-kit","missing","--card","0")):
            with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
                preview("--lanes",*opts)
        automatic = preview()
        self.assertEqual((automatic["direct_mode"],automatic["first_trial"]),("direct-select",2048))
        self.assertEqual(preview("--lanes","2048")["direct_mode"],"direct-select")
        self.assertEqual(preview("--lanes","1920")["direct_mode"],"direct-tiny")
        self.assertEqual(preview("--lanes","1024")["direct_mode"],"direct")
        self.assertEqual(preview("--live-graph","standard")["first_trial"],1024)
        result = preview("--live-graph","select")
        self.assertEqual((result["first_trial"],result["lanes"][-3:],result["direct_mode"]),
                         (2048,[1920,1984,2048],"direct-select"))
        self.assertEqual((result["defaults"]["batch"],result["defaults"]["queue"]),(32,96))
        self.assertEqual(preview("--live-graph","select","--lanes","1024")["first_trial"],1024)
        for vocab, multi, prompts in ((51865,False,["en"]),(51864,True,["en"]),(51864,False,["fr"])):
            self.assertFalse(T["SHORT"]["select_matches"](self.geometry,multi,prompts,vocab))
        self.geometry["encoder_attention_heads"] = 8
        self.assertEqual(preview()["direct_mode"],"direct")
        with self.assertRaisesRegex(ValueError,"Tiny.en"):
            preview("--lanes","2176")
        with self.assertRaisesRegex(ValueError,"Tiny.en"):
            preview("--live-graph","select")
        self.assertFalse((self.root/"out").exists())

    def test_pcm16_prefers_eligible_tiny_and_preserves_explicit_and_resumed_settings(self):
        self.geometry.update(d_model=384,encoder_layers=4,decoder_layers=4,num_mel_bins=80,
                             encoder_attention_heads=6,decoder_attention_heads=6)
        def preview(*opts):
            with patch.dict(T["MODEL"],hint=self.tiny_hint):
                return T["execute"](self.args("--plan",*opts))
        directory = self.root/"Optimize"
        directory.mkdir()
        with self.assertRaisesRegex(ValueError,"pcm16.pyz"):
            preview("--live-graph","pcm16")
        (directory/"pcm16.pyz").touch()
        planned = preview()
        self.assertEqual((planned["direct_mode"],planned["first_trial"]),("direct-pcm16",2176))
        self.assertEqual(planned["lanes"][-5:],[2048,2112,2176,2240,2304])
        self.assertEqual(planned["defaults"]["connections_per_port"],576)
        self.assertEqual((planned["defaults"]["batch"],planned["defaults"]["queue"]),(32,128))
        for n,cap in ((1924,512),(2048,512),(2176,544),(2180,576),(4096,1024)):
            plan = preview("--lanes",str(n))
            self.assertEqual((plan["direct_mode"],plan["first_trial"]),("direct-pcm16",n))
            self.assertEqual(plan["defaults"]["connections_per_port"],cap)
        for name in ("wide","select","capacity"):
            (directory/(name+".pyz")).touch()
        self.assertEqual(preview("--lanes","1920")["direct_mode"],"direct-tiny")
        self.assertEqual(preview("--lanes","1024")["direct_mode"],"direct")
        self.assertEqual(preview("--lanes","1024","--live-graph","pcm16")["direct_mode"],"direct-pcm16")
        self.assertEqual(preview("--live-graph","select")["direct_mode"],"direct-select")
        self.assertEqual(preview("--live-graph","select","--lanes","2176")["direct_mode"],"direct-capacity")
        self.assertEqual(preview("--live-graph","standard")["first_trial"],1024)
        with self.assertRaisesRegex(ValueError,"pinned.pyz"):
            preview("--live-graph","pinned")
        (directory/"pinned.pyz").touch()
        plan = preview("--live-graph","pinned")
        self.assertEqual((plan["direct_mode"],plan["first_trial"]),("direct-pinned",2432))
        self.assertEqual(preview()["direct_mode"],"direct-pinned")
        self.assertEqual(preview("--lanes","2240")["direct_mode"],"direct-pcm16")
        self.assertEqual(preview("--lanes","2304")["direct_mode"],"direct-pinned")
        self.assertEqual(plan["lanes"][-5:],[2304,2368,2432,2496,2560])
        self.assertEqual(plan["defaults"]["connections_per_port"],640)
        plan = preview("--live-graph","pinned","--lanes","2176","2432")
        self.assertEqual((plan["direct_mode"],plan["defaults"]["connections_per_port"]),("direct-pinned",608))
        self.assertEqual(preview("--live-graph","pcm16")["direct_mode"],"direct-pcm16")
        old = self.root/"old"
        (old/"short").mkdir(parents=True)
        for release,mode,extra in (("39ba471786ff","direct-select",()),
                                   ("3104347af75c","direct-capacity",("--lanes","2048","2176")),
                                   ("774d33b8697f","direct-pcm16",()),
                                   ("23f2b5bfa08a","direct-pinned",())):
            (old/"short/baseline.json").write_text(json.dumps(dict(release_id="direct-lab-"+release)))
            plan = preview("--resume-from",str(old),*extra)
            self.assertEqual(plan["direct_mode"],mode)
        self.geometry["encoder_attention_heads"]=8
        self.assertEqual(preview()["direct_mode"],"direct")
        with self.assertRaisesRegex(ValueError,"Tiny.en"):
            preview("--live-graph","pcm16")
        with self.assertRaisesRegex(ValueError,"Tiny.en"):
            preview("--live-graph","pinned")
        for extra in (("--mode","batch"),("--route","native"),("--docker-kit","--card","0")):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                self.args("--live-graph","pcm16",*extra)
        self.assertFalse((self.root/"out").exists())

    def test_queue_extension_only_when_requested_on_tiny(self):
        self.geometry.update(d_model=384,encoder_layers=4,decoder_layers=4,num_mel_bins=80,
                             encoder_attention_heads=6,decoder_attention_heads=6)
        def preview(*opts):
            with patch.dict(T["MODEL"],hint=self.tiny_hint):
                return T["execute"](self.args("--plan",*opts))
        directory = self.root/"Optimize"
        directory.mkdir()
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            preview("--live-queue","144")
        (directory/"queue.pyz").touch()
        self.assertEqual(preview()["direct_mode"],"direct")
        for cap in (128,144,160,192):
            plan = preview("--live-queue",str(cap),"--lanes","2496")
            self.assertEqual((plan["direct_mode"],plan["defaults"]["queue"]),("direct-queue",cap))
            self.assertNotIn("queue_probe", plan["defaults"])
        (directory/"pinned.pyz").touch()
        self.assertEqual(preview()["direct_mode"],"direct-pinned")
        plan = preview("--live-queue","auto","--live-graph","pinned")
        self.assertEqual((plan["first_trial"],plan["defaults"]["queue"],plan["defaults"]["queue_probe"]),(2432,128,144))
        self.assertNotIn("queue_probe",preview("--live-queue","auto","--quick")["defaults"])
        for opts in (("176",),("160","--live-graph","pcm16"),("144","--mode","batch"),("192","--route","native")):
            with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
                preview("--live-queue",*opts)
        self.geometry["encoder_attention_heads"] = 8
        with self.assertRaisesRegex(ValueError,"Tiny.en"):
            preview("--live-queue","144")

    def test_extended_search_checks_the_nearby_loads_then_bisects(self):
        from argparse import Namespace
        for start, mode, limit, order in ((192, "direct-turbo",184,[192,188,184]),
                                          (192, "direct-turbo",192,[192,208]),
                                          (1280,"direct-wide",1280,[1280,1344])):
            steps=[]
            grid = T["SHORT"]["grid"](160) if start==192 else [128,512,1024,1152,1216,1280,1344]
            a = Namespace(lanes=grid,start=start,direct_mode=mode,batch_sizes=[10],wait_ms=[0],
                          seed=1,confirm_seed=[],quick=False)
            def record(width, wait, n, seed):
                steps.append(dict(lanes=n,accepted=n<=limit))
            T["SHORT"]["adaptive"](a,record,steps)
            self.assertEqual([s["lanes"] for s in steps],order)

    def test_turbo_extension_requires_matching_shape_media_and_fit(self):
        self.geometry.update(decoder_layers=4,encoder_attention_heads=20,decoder_attention_heads=20,
                             is_multilingual=True)
        (self.model/"config.json").write_text(json.dumps(self.geometry))
        for i in range(1,11):
            self.new_audio(i)
        flags = ["--mode","live","--plan","--lanes","160","176","192"]
        def hint(a):
            a.preview = {"is_multilingual":True}
            a.expect_id = a.registered = a.adapter_result = None
            return self.geometry, ["en"]
        def preview(*opts):
            with patch.dict(T["MODEL"], hint=hint):
                return T["execute"](self.args(*flags,*opts))
        (self.root/"Optimize").mkdir()
        medium = self.root/"Optimize/wide.pyz"
        medium.touch()
        pcm = ("--live-graph","turbo-pcm")
        with self.assertRaisesRegex(ValueError,"turbo.pyz"):
            preview(*pcm)
        (self.root/"Optimize/turbo.pyz").touch()
        self.assertEqual(preview(*pcm)["direct_mode"],"direct")
        self.assertEqual(preview()["direct_mode"],"direct")
        self.new_audio(11)
        with patch.dict(T["MODEL"], hint=hint):
            pcm_plan = T["execute"](self.args("--plan",*pcm))
        self.assertEqual((pcm_plan["first_trial"], pcm_plan["direct_mode"]),(200,"direct-turbo-pcm"))
        self.assertIn(200, pcm_plan["lanes"])
        self.assertEqual((pcm_plan["defaults"]["batch"],pcm_plan["defaults"]["preview_boost_ms"]),(10,24))
        with patch.dict(T["MODEL"],hint=hint):
            def plan(*args):
                return T["execute"](self.args("--plan",*args))
            auto = plan()
            self.assertEqual((auto["direct_mode"],auto["first_trial"]),("direct-turbo-pcm",200))
            self.assertEqual(plan("--lanes","192","200")["direct_mode"],"direct-turbo-pcm")
            self.assertEqual(plan("--lanes","192")["direct_mode"],"direct-turbo")
            old = self.root/"previous"
            (old/"short").mkdir(parents=True)
            for release,mode in (("direct-lab-05fa4798c5c7","direct-turbo"),
                                 ("direct-lab-908055b26f3b","direct-turbo-pcm"),
                                 ("2026.12.27-rc3","direct")):
                (old/"short/baseline.json").write_text(json.dumps(dict(release_id=release)))
                self.assertEqual(plan("--resume-from",str(old))["direct_mode"],mode)
            (self.root/"Optimize/turbo.pyz").unlink()
            self.assertEqual(plan()["direct_mode"],"direct-turbo")
            (self.root/"Optimize/turbo.pyz").touch()
        for extra in (("--mode","batch"),("--route","native"),("--docker-kit","--card","0"),("--lanes","1028")):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                self.args(*pcm,*extra)
        self.assertEqual(preview("--live-graph","standard")["direct_mode"],"direct")
        medium.unlink()
        self.assertEqual(preview()["direct_mode"],"direct")
        medium.touch()
        # An incomplete metadata-only folder cannot establish attention head counts.
        self.assertEqual(T["execute"](self.args(*flags))["direct_mode"],"direct")
        report = preview()
        self.assertEqual(report["direct_mode"],"direct-turbo")
        self.assertEqual((report["first_trial"],report["defaults"]["batch"],report["defaults"]["preview_boost_ms"]),
                         (192,10,24))
        self.geometry.update(decoder_layers=6)
        (self.model/"config.json").write_text(json.dumps(self.geometry))
        self.assertEqual(preview()["direct_mode"],"direct")
        with self.assertRaisesRegex(ValueError,"Turbo"):
            preview(*pcm)

    def test_join_short_fit_uses_only_explicit_native_live_previews(self):
        for i in range(1,88):
            self.new_audio(i)
        self.assertEqual(T["execute"](self.args("--mode","live","--plan"))["route"],"general")
        a = self.args("--join-short-fit","--plan")
        report = T["execute"](a)
        self.assertFalse(a.out.exists())
        self.assertEqual(report["route"],"native")
        original = report["input"]
        self.assertEqual((original["fit"],original["test"],original["native_long"]),(84,4,0))
        derived = original["derived_calibration"]
        self.assertEqual((derived["derived_fc1"],derived["fit_sources"]),(20,84))
        self.assertTrue(derived["experimental"])
        self.assertFalse(original["native_fit_ready"])
        for flags in (("--mode","batch"),("--route","general"),("--docker-kit",str(self.root/"kit"))):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.args("--join-short-fit",*flags)

    def test_existing_fit_partition_joins_only_for_native_live(self):
        for part in ("test","fit"):
            (self.audio/part).mkdir()
        for i in range(1,93):
            self.new_audio(i)
        for i in range(93):
            f=self.audio/f"{i}.wav"
            f.rename(self.audio/("fit" if i<84 else "test")/f.name)
        def preview(*flags):
            return T["execute"](self.args("--plan",*flags))
        measured = preview()
        self.assertEqual(measured["route"],"native")
        plan = measured["plan"]
        self.assertEqual(plan["lanes"][-8:],[144,152,156,160,164,168,172,176])
        self.assertEqual(plan["expand_after"],plan["first_trial"])
        self.assertEqual(plan["first_trial"],160)
        self.assertEqual(preview("--native-positions","256")["plan"]["max_trials"],8)
        for flags in (("--quick",),("--fresh-owner",),("--native-positions","288")):
            ordinary = preview(*flags)["plan"]
            self.assertNotIn("expand_after",ordinary)
            self.assertEqual(ordinary["lanes"][-4:],[144,152,156,160])
        manual = preview("--lanes","160","164","168","172","176")["plan"]
        self.assertNotIn("expand_after",manual)
        self.assertEqual(preview("--lanes","144","152")["plan"]["lanes"],[144,152])
        self.assertEqual((measured["input"]["test"],measured["input"]["fit"]),(9,84))
        derived = measured["input"]["derived_calibration"]
        self.assertTrue(derived["automatic"])
        explicit = preview("--join-short-fit")["input"]["derived_calibration"]
        self.assertFalse(explicit["automatic"])
        self.assertEqual(explicit["manifest_sha256"],derived["manifest_sha256"])
        for options in (("--route","general"),("--mode","batch"),("--lanes","512")):
            self.assertNotIn("derived_calibration",preview(*options)["input"])
        (self.audio/"fit/32.wav").unlink()
        # Exactly 2 seconds per recording. Two clips cannot cover a >4-second fit.
        fallback = preview()
        self.assertEqual(fallback["route"],"general")
        self.assertEqual(fallback["input"]["test"],9)
        self.assertNotIn("derived_calibration",fallback["input"])
        with self.assertRaisesRegex(ValueError,"need more independent"):
            preview("--join-short-fit")

    def test_automatic_disjoint_calibration(self):
        for i in range(1,56):
            self.new_audio(i,5 if i>35 else 2)
        for mode in ("live","batch"):
            a = self.args("--mode",mode,"--plan")
            report = T["execute"](a)
            self.assertFalse(a.out.exists())
            self.assertEqual(report["input"]["fit"],44)
            self.assertEqual(report["input"]["test"],12)
            self.assertTrue(report["input"]["native_fit_ready"])
            if mode=="live":
                self.assertEqual(report["route"],"native")
                self.assertEqual(report["plan"]["strategy"],"shared_owner")
                self.assertEqual(report["plan"]["max_starts_with_retry"],3)
                self.assertEqual(report["plan"]["variants"][0],"pipe20-vec40-wide16-c256")
                intact = T["execute"](self.args("--join-short-fit","--plan"))
                self.assertNotIn("derived_calibration",intact["input"])
                only = T["execute"](self.args("--native-positions","256","--plan"))
                self.assertEqual(only["plan"]["variants"],["pipe20-vec40-wide16-c256"])
                original = T["execute"](self.args("--native-positions","288","--plan"))
                self.assertEqual(original["plan"]["max_starts_with_retry"],2)
                picked = T["execute"](self.args("--native-representatives","--plan"))
                indices = picked["input"]["native_teacher_indices"]
                self.assertEqual([n % 4 for n in indices],[0,1,2,3])
                self.assertTrue(all(0<=n<20 for n in indices))
                old = T["execute"](self.args("--mode","live","--plan","--fresh-owner"))
                self.assertEqual(old["plan"]["strategy"],"highest_then_bisect")
            else:
                self.assertIn("dhi", report["routes"])

    def test_no_explicit_fallback_or_false_accuracy(self):
        with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            self.args("--mode","batch","--native-representatives")
        with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            self.args("--native-positions","256","--route","general")
        self.assertEqual(T["execute"](self.args("--plan","--route","native"))["status"],"ineligible")
        with self.assertRaisesRegex(ValueError,"requires labelled"):
            T["execute"](self.args("--max-wer","17","--plan"))
        self.assertEqual(T["execute"](self.args("--plan"))["route"],"general")

    def test_live_headroom_preview(self):
        preview = T["execute"](self.args("--plan","--min-p95-headroom-pct","5"))
        self.assertEqual(preview["min_p95_headroom_pct"],5)
        for flags in (["--min-p95-headroom-pct","100"],["--min-p95-headroom-pct","nan"],
                      ["--mode","batch","--min-p95-headroom-pct","1"]):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                self.args(*flags)

    def test_selected_tuning_hands_off_once_with_receipt_and_live_stdin(self):
        wav = str(self.audio/"0.wav")
        for options, target, route, tail in (
            (["--mode","batch","--objective","warm","--recordings",wav,wav,"--max-order","65","--tail","auto","--pyav"],
             ["transcribe","--reuse"], "batch", [wav,wav,"--out",str(self.root/"out/transcripts"),
                 "--language","en","--max-order","65","--tail","auto","--pyav"]),
            (["--mode","batch","--objective","warm","--first-order",wav,"--idle-seconds","45","--tail","exact"],
             ["resident"], "batch", [wav,"--idle-seconds","45","--tail","exact","--language","en"]),
            (["--mode","live","--start","--foreground"],
             ["serve","--reuse"], "general", ["--foreground"]),
            (["--mode","batch","--objective","warm","--recordings",wav,"--subtitles","both"],
             ["transcribe","--reuse"], "batch", [wav,"--out",str(self.root/"out/transcripts"),
                 "--language","en","--subtitles","both"]),
            (["--mode","live","--start","--try-wav",wav],
             ["serve","--reuse"], "general", ["--try-wav",wav,"--language","en"]),
            (["--mode","batch","--objective","warm","--api","--pyav"],
             ["api"], "batch", ["--pyav","--language","en"]),
            (["--mode","batch","--objective","warm","--api","--port","0","--max-audio-seconds","600","--warmup",wav,
              "--max-batch","32","--wait-ms","6","--capacity","48"],
             ["api"], "batch", ["--port","0","--max-audio-seconds","600","--warmup",wav,
                                "--max-batch","32","--wait-ms","6.0","--capacity","48","--language","en"]),
            (["--mode","batch","--objective","warm","--pool","--warmup",wav,
              "--max-batch","32","--wait-ms","6","--capacity","48"],
             ["pool"], "batch", ["--warmup",wav,"--max-batch","32","--wait-ms","6.0","--capacity","48","--language","en"]),
        ):
            a = self.args(*options)
            report = dict(backend="direct",status="selected",command="reuse",reason="confirmed",route=route,
                          selection=dict(route="dhi") if route=="batch" else dict(lanes=144))
            channel = io.StringIO()
            with patch.dict(T["main"].__globals__,options=lambda argv:a, execute=lambda args:report), \
                    patch("os.execvp",side_effect=SystemExit(0)) as call, \
                    contextlib.redirect_stdout(channel), contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit):
                T["main"]([])
            receipt = json.loads(channel.getvalue())
            self.assertEqual(receipt["event"],"tuning")
            self.assertEqual(receipt["route"],"dhi" if route=="batch" else route)
            call.assert_called_once_with("bash",["bash",str(self.launcher),*target,str(a.out),*tail])

    def test_api_flags(self):
        for flags in (["--api","--pool"],["--pool","--port","0"],["--api","--port","65536"],
                      ["--api","--max-audio-seconds","0"],["--pool","--max-audio-seconds","60"],
                      ["--api","--port","-1"],["--api","--max-batch","257"]):
            with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
                self.args("--mode","batch","--objective","warm",*flags)

    def test_media_switch_reaches_long_tuning_only_when_requested(self):
        def intercept(*args, **kwargs):
            self.assertTrue(kwargs["pyav"] and kwargs["from_long"])
            raise ValueError("reached long media input")
        with patch.dict(T["AUDIO"], prepare=intercept), self.assertRaisesRegex(ValueError, "reached long"):
            T["execute"](self.args("--mode","live","--plan","--from-long","--pyav"))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.args("--mode","live","--plan","--pyav")

    def test_recordings_are_separate_from_tuning_audio(self):
        extra=["--mode","batch","--objective","warm","--recordings",str(self.audio)]
        a=self.args(*extra,"--plan")
        report=T["execute"](a)
        self.assertEqual(report["recording_inputs"],1)
        self.assertEqual(report["transcription_dir"],str(a.out/"transcripts"))
        self.assertFalse(a.out.exists())
        for flags in (["--pool"],["--max-order","0"],["--out",str(self.audio/"out")]):
            with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
                self.args(*extra,*flags)

    def test_resident_preview_and_unavailable_sessions(self):
        wav = str(self.audio/"0.wav")
        a = self.args("--mode","batch","--objective","warm","--first-order",wav,"--plan")
        self.assertEqual(T["execute"](a)["status"],"planned")
        self.assertFalse(a.out.exists())
        for flags in (["--mode","batch","--first-order",wav],["--tail","reuse"],
                      ["--warmup",wav],["--pool"],["--pool","--mode","batch","--objective","warm","--wait-ms","nan"],
                      ["--pool","--mode","batch","--objective","warm","--capacity","8","--max-batch","9"],
                      ["--pool","--mode","batch","--objective","warm","--first-order",wav],
                      ["--mode","live","--try-wav",wav],
                      ["--mode","batch","--objective","warm","--first-order",wav,"--idle-seconds","0"]):
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.args(*flags)

    def test_docker_preview_and_explicit_language(self):
        (self.audio/"LICENSE").touch()
        a = self.args("--plan","--mode","batch","--docker-kit",str(self.root/"kit"),"--card","2")
        report = T["execute"](a)
        self.assertEqual(report["backend"],"docker")
        self.assertFalse(report["hardware_diagnostics_passed"] or a.out.exists())
        self.assertEqual(report["input"]["ignored_metadata_files"],1)
        folder = self.audio/"fr"
        folder.mkdir()
        (self.audio/"0.wav").rename(folder/"0.wav")
        a.languages=["en"]
        with self.assertRaisesRegex(ValueError, "unavailable language"):
            T["execute"](a)

    def test_preserve_region_for_unlabelled_comparisons(self):
        self.new_audio(1)
        source = self.audio/"input.csv"
        source.write_text("path,language,group\n0.wav,en,GH\n1.wav,en,NG\n")
        a = self.args()
        a.out.mkdir()
        temp = self.root/"inputs"
        data = T["AUDIO"]["prepare"](source,temp,workload="live",language=None,prefer_native=False)
        self.assertFalse(data["labelled"])
        a.references, a.manifest = None, temp/"order.jsonl"
        a.registered, a.expect_id = self.model, self.model.name
        def invoke(opt,label,cmd):
            out = self.root/"output"
            with out.open("w") as f:
                for item in T["AUDIO"]["rows"](a.manifest):
                    print(json.dumps(dict(item,text="hello")),file=f)
            return 0,dict(ok=True,model_id=a.expect_id,output=str(out),count=2)
        T["SHORT"]["full_reference"](a,invoke)
        self.assertEqual([i["group"]for i in T["AUDIO"]["rows"](a.references)],["GH","NG"])

    def test_language_budget_rejects_minority_regression_in_shared_group(self):
        a = self.args("--max-wer","12","--max-wer-rise-pp","0.5")
        a.references = self.root/"refs.jsonl"
        full, short = self.root/"full.jsonl", self.root/"short.jsonl"
        refs, outputs = [], []
        for i,(lang,n) in enumerate((("en",200), ("yo",10))):
            base = dict(request_id=f"test-{i}",pcm_sha256=str(i)*64)
            text = " ".join(["voice"]*n)
            refs.append(dict(base,group="region",language=lang,reference=text))
            outputs.append(dict(base,text=text))
        def write(f,rows):
            f.write_text("".join(json.dumps(r)+"\n" for r in rows))
        write(a.references,refs)
        write(full,outputs)
        outputs[1]["text"] = " ".join(["voice"]*9)
        write(short,outputs)
        a.registered, a.expect_id, a.manifest = self.model, "local", self.audio
        a.short_profile, a.short_repeat_guard, a.batch_sizes, a.absolute = None,False,[8],12
        def invoke(opt,label,cmd):
            target = full if label == "baseline" else short
            return 0,dict(ok=True,output=str(target),model_id="local",count=2,short_window=True)
        baseline = T["SHORT"]["full_reference"](a,invoke)
        self.assertEqual(baseline["prompt_budgets"]["yo"],dict(words=10,clips=1,full_wer=0,limit=0.5))
        run = {}
        self.assertEqual(T["SHORT"]["screen"](a,run,baseline,invoke),["language_wer"])
        self.assertLess(run["by_group"]["region"]["wer_percent"],.5)
        self.assertEqual(run["by_language"]["yo"]["wer_percent"],10)
        a.max_wer_rise_pp=20
        self.assertEqual(T["SHORT"]["prompt_budgets"](a,full)["yo"]["limit"],12)

    def test_graded_search_can_skip_a_confirmed_wide_load(self):
        short = T["SHORT"]
        self.assertIn(188,short["grid"](160))
        def search(margin):
            return short["challenger_lanes"]([1024,1280,1344],dict(lanes=1280,p95_headroom_pct=margin))
        self.assertEqual(search(5),[1344])
        self.assertEqual(search(35),[1344])
        self.assertEqual(search(4.99),[1280,1344])

    def test_confirmation_failure_retries_lower_load(self):
        report, runs = self.width_trial()
        self.assertEqual(report["selection"]["lanes"],128)
        self.assertEqual(report["selection"]["seeds"],[1579,3141])
        self.assertEqual(report["quality_basis"],"output_comparison_only")
        self.assertNotIn("wer_percent",report["selection"])
        self.assertEqual([x["lanes"] for x in runs],[160,176,160,96,128,128])
        subprocess.run(["bash","-n",report["launch_file"]],check=True)

    def test_queue_limited_miss_widens_then_confirms_with_new_seed(self):
        report,runs=self.width_trial(congestion=True)
        winner=report["selection"]
        self.assertEqual((winner["lanes"],winner["config"]["batch_size"],winner["seeds"]),(176,10,[1579,3141]))
        self.assertEqual([(x["config"]["batch_size"],x["lanes"],x["seed"]) for x in runs],
            [(8,160,1579),(8,176,1579),(8,160,3141),(10,176,1579),(10,176,3141)])
        self.assertIn("--batch-size 10",Path(report["launch_file"]).read_text())

    def test_wider_width_fails_quality_screen_keeps_previous_result(self):
        report,runs=self.width_trial(congestion=True,changed=True)
        self.assertEqual(report["selection"]["lanes"],160)
        self.assertEqual(len(runs),3)
        evidence=json.loads(Path(report["details"]).read_bytes())
        self.assertEqual(evidence["trials"][0]["wider_trial"]["excluded"],["group_error_increase"])

    def test_explicit_select_replays_neighbours_and_writes_matching_launch(self):
        self.geometry.update(d_model=384,encoder_layers=4,decoder_layers=4,num_mel_bins=80,
                             encoder_attention_heads=6,decoder_attention_heads=6)
        (self.root/"Optimize").mkdir()
        (self.root/"Optimize/select.pyz").touch()
        with patch.dict(T["MODEL"],hint=self.tiny_hint):
            report,runs = self.width_trial(select=True)
        self.assertEqual([(r["lanes"],r["seed"]) for r in runs],[(2048,1579),(1984,1579),(1984,3141)])
        self.assertEqual((report["direct_mode"],report["selection"]["lanes"]),("direct-select",1984))
        script = Path(report["launch_file"]).read_text()
        for text in ("direct-select up","--batch-size 32","--queue-capacity 96","--connections-per-port 512"):
            self.assertIn(text,script)
        for extra in (("--mode","batch"),("--route","native"),("--docker-kit","--card","0")):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                self.args("--live-graph","select",*extra)

    def test_registered_tiny_uses_selection_without_graph_flags(self):
        self.geometry.update(d_model=384,encoder_layers=4,decoder_layers=4,num_mel_bins=80,
                             encoder_attention_heads=6,decoder_attention_heads=6)
        (self.root/"Optimize").mkdir()
        (self.root/"Optimize/select.pyz").touch()
        with patch.dict(T["MODEL"],hint=self.tiny_hint):
            report,runs = self.width_trial(select="auto")
        self.assertEqual([(r["lanes"],r["seed"]) for r in runs],[(2048,1579),(1984,1579),(1984,3141)])
        self.assertEqual((report["direct_mode"],report["selection"]["lanes"]),("direct-select",1984))

    def test_capacity_confirmation_falls_back_to_same_kit_and_port_limit(self):
        self.geometry.update(d_model=384,encoder_layers=4,decoder_layers=4,num_mel_bins=80,
                             encoder_attention_heads=6,decoder_attention_heads=6)
        (self.root/"Optimize").mkdir()
        (self.root/"Optimize/capacity.pyz").touch()
        with patch.dict(T["MODEL"],hint=self.tiny_hint):
            report, runs = self.width_trial(select="capacity")
        self.assertEqual([(r["lanes"],r["seed"]) for r in runs],
                         [(2176,1579),(2304,1579),(2176,3141),(2048,1579),(2048,3141)])
        self.assertEqual((report["direct_mode"],report["selection"]["lanes"]),("direct-capacity",2048))
        self.assertEqual(report["selection"]["config"]["connections_per_port"],576)
        launch = Path(report["launch_file"]).read_text()
        for text in ("direct-capacity up","--batch-size 32","--queue-capacity 128","--connections-per-port 576"):
            self.assertIn(text,launch)

    def test_turbo_pcm_search_starts_at_200_and_reverts_to_plain_for_graded(self):
        self.geometry.update(decoder_layers=4,encoder_attention_heads=20,decoder_attention_heads=20)
        (self.root/"Optimize").mkdir()
        (self.root/"Optimize/turbo.pyz").touch()
        for i in range(1,12):
            self.new_audio(i)
        def hint(a):
            self.tiny_hint(a)
            a.preview.update(is_multilingual=True,vocab_size=51866)
            return self.geometry,["en"]
        with patch.dict(T["MODEL"],hint=hint):
            report, runs = self.width_trial(turbo=True)
        self.assertEqual([(r["lanes"],r["seed"]) for r in runs],[(200,1579),(208,1579),(200,3141),(208,1579)])
        self.assertEqual((report["direct_mode"],report["selection"]["lanes"]),("direct-turbo-pcm",200))
        details=json.loads(Path(report["details"]).read_bytes())
        self.assertEqual([t["direct_mode"] for t in details["trials"]],["direct-turbo-pcm","direct"])
        launch=Path(report["launch_file"]).read_text()
        for flag in ("direct-turbo-pcm up","--batch-size 10","--preview-boost-ms 24","--short-profile-sha256"):
            self.assertIn(flag,launch)

    def test_pcm16_automatic_confirmation_and_fallback_preserve_runtime_and_listener_limit(self):
        self.geometry.update(d_model=384,encoder_layers=4,decoder_layers=4,num_mel_bins=80,
                             encoder_attention_heads=6,decoder_attention_heads=6)
        (self.root/"Optimize").mkdir()
        (self.root/"Optimize/pcm16.pyz").touch()
        for i in range(1,12):
            self.new_audio(i)
        with patch.dict(T["MODEL"],hint=self.tiny_hint):
            report, runs = self.width_trial(select="pcm16")
        trials = json.loads(Path(report["details"]).read_bytes())["trials"]
        self.assertEqual(trials[0]["excluded"],["group_error_increase"])
        self.assertEqual([t["direct_mode"] for t in trials],["direct-pcm16","direct-pcm16"])
        self.assertEqual(report["selection"]["variant"],"graded")
        self.assertEqual([(r["lanes"],r["seed"]) for r in runs],
                         [(2176,1579),(2240,1579),(2176,3141),(2112,1579),(2048,1579),(2048,3141)])
        self.assertEqual((report["direct_mode"],report["selection"]["lanes"]),("direct-pcm16",2048))
        launch = Path(report["launch_file"]).read_text()
        for text in ("direct-pcm16 up","--batch-size 32","--queue-capacity 128","--connections-per-port 576"):
            self.assertIn(text,launch)

    def test_pinned_confirmations_keep_pinned_when_the_lower_lane_count_wins(self):
        self.geometry.update(d_model=384,encoder_layers=4,decoder_layers=4,num_mel_bins=80,
                             encoder_attention_heads=6,decoder_attention_heads=6)
        (self.root/"Optimize").mkdir()
        (self.root/"Optimize/pinned.pyz").touch()
        with patch.dict(T["MODEL"],hint=self.tiny_hint):
            report, runs = self.width_trial(select="pinned")
        self.assertEqual((report["direct_mode"],report["selection"]["lanes"]),("direct-pinned",2368))
        self.assertEqual([(r["lanes"],r["seed"]) for r in runs[-2:]],[(2368,1579),(2368,3141)])
        launch = Path(report["launch_file"]).read_text()
        for text in ("direct-pinned up","--batch-size 32","--queue-capacity 128","--connections-per-port 640"):
            self.assertIn(text,launch)

    def queue_trial(self, **options):
        self.geometry.update(d_model=384,encoder_layers=4,decoder_layers=4,num_mel_bins=80,
                             encoder_attention_heads=6,decoder_attention_heads=6)
        (self.root/"Optimize").mkdir()
        (self.root/"Optimize/queue.pyz").touch()
        with patch.dict(T["MODEL"],hint=self.tiny_hint):
            return self.width_trial(select="queue",**options)

    def test_rare_spill_replays_both_seeds_and_exports_only_the_winner(self):
        report, runs = self.queue_trial()
        trial = json.loads(Path(report["details"]).read_bytes())["trials"][0]
        self.assertEqual(trial["queue_trial"]["lanes"],2432)
        self.assertEqual([(r["lanes"],r["seed"]) for r in runs if r["config"]["queue_capacity"] == 144],
                         [(2432,1579),(2432,3141)])
        spill = runs[trial["queue_trial"]["input"]-1]
        self.assertIn("missing_finals",spill["excluded"])
        self.assertEqual((report["selection"]["lanes"],report["selection"]["config"]["queue_capacity"]),(2432,144))
        launch = Path(report["launch_file"]).read_text()
        self.assertIn("direct-queue up",launch)
        self.assertIn("--queue-capacity 144",launch)
        text = runpy.run_path(str(T["HERE"]/"tuning_report.py"))["explain"](self.root/"out",english=True)
        self.assertIn("Q128 · HTTP 429 × 3",text)
        self.assertIn("Selected queue per worker Q144",text)
        self.assertIn("Selected replays · requests 640000 · failed 0 · 30 s windows passed 8/8",text)
        self.assertIn("Late responses · first / final 4 / 1",text)
        chosen = report["selection"]["replay_counts"]
        self.assertEqual([c["seed"] for c in chosen],[1579,3141])
        self.assertEqual([c["failed"] for c in chosen],[0,0])
        probe = T["SHORT"]["queue_probe"]
        group = dict(runs=[spill],suggestion=None)
        self.assertIsNone(probe(group,20))
        for change in (dict(failed=4),dict(queue_peak=127),dict(events=29999),dict(paired_pass=1),
                       dict(excluded=["WER_above_limit"]),dict(worst_window_p95_ms=dict(final=191))):
            with patch.dict(spill,change):
                self.assertIsNone(probe(group,0))

    def test_bad_q144_confirmation_keeps_the_confirmed_q128_result(self):
        report, runs = self.queue_trial(changed=True)
        self.assertIn("WER_above_limit",runs[-1]["excluded"])
        self.assertEqual((report["selection"]["lanes"],report["selection"]["config"]["queue_capacity"]),(2368,128))
        self.assertIn("--queue-capacity 128", Path(report["launch_file"]).read_text())
        self.assertTrue(all(not c["failed"] and not c["late_first"] and not c["late_final"]
                            for c in report["selection"]["replay_counts"]))

    def test_mismatched_queue_receipt_cannot_supply_confirmation(self):
        original = CHOOSE
        def wrong(group,*args):
            original(group,*args)
            group["runs"][-1]["config"]["queue_capacity"] = 128
        with patch.dict(globals(),CHOOSE=wrong),self.assertRaisesRegex(T["SWEEP"]["Incomplete"],"queue"):
            self.queue_trial()
        self.assertFalse((self.root/"out/short/graded/start-selected.sh").exists())

    def test_registered_distil_auto_uses_both_seeds_and_reusable_launcher(self):
        self.geometry.update(d_model=768,encoder_layers=12,decoder_layers=4,num_mel_bins=80,
                             encoder_attention_heads=12,decoder_attention_heads=12)
        (self.root/"Optimize").mkdir()
        (self.root/"Optimize/distil.pyz").touch()
        with patch.dict(T["MODEL"],hint=self.tiny_hint):
            report,runs = self.width_trial(distil=True)
        self.assertEqual((report["direct_mode"],report["selection"]["lanes"]),("direct-distil-pcm",512))
        self.assertEqual([(r["lanes"],r["seed"]) for r in runs[-2:]],[(512,1579),(512,3141)])
        script=Path(report["launch_file"]).read_text()
        for option in ("direct-distil-pcm up","--batch-wait-ms 1","--connections-per-port 128"):
            self.assertIn(option,script)

    def test_family_confirmed_lower_winner_retains_graph_and_original_four_ports(self):
        (self.root/"Optimize").mkdir()
        (self.root/"Optimize/family.pyz").touch()
        self.family_registration(True)
        report,runs = self.width_trial(small=True)
        self.assertEqual((report["direct_mode"],report["selection"]["lanes"]),("direct-small-pcm",256))
        self.assertEqual({r["seed"] for r in runs if r["lanes"]==256},{1579,3141})
        script = Path(report["launch_file"]).read_text()
        for text in ("direct-small-pcm up","--connections-per-port 288",self.model.name):
            self.assertIn(text,script)

    def width_trial(self, congestion=False, changed=False, select=False, turbo=False, distil=False, small=False):
        if small:
            a = self.args("--mode","live","--lanes","128","256","1152")
        elif distil:
            a = self.args("--mode","live","--lanes","448","512")
        elif turbo:
            a = self.args("--lanes","192","200","208")
        elif select == "capacity":
            a = self.args("--mode","live","--lanes","1984","2048","2176","2304")
        elif select == "pinned":
            a = self.args("--mode","live")
        elif select == "queue":
            a = self.args("--live-queue","auto")
        elif select:
            a = self.args("--mode","live") if select in ("auto","pcm16") else self.args("--live-graph","select")
        else:
            a = self.args("--mode","live","--lanes","96","128","160","176")
        runs = []
        model = self.model.name if small else "unseen"
        def invoke(opt, label, cmd):
            if label == "register":
                return 0,dict(ok=True,registered=str(self.root/"unseen"),model_id="unseen")
            if label == "inspect":
                if small:
                    return 0,dict(model_id=model,geometry=self.geometry,multilingual=True,prompts={"en":[]},
                                  performance=dict(profiles=[],blocked_by=[]),
                                  plan=dict(operators=dict(logits=[768,51865]),context=dict(prompt=4),max_tokens=256),
                                  operator_trials=[dict(mode="short-graph",eligible=True)])
                return 0,dict(model_id="unseen",geometry=dict(self.geometry,decoder_layers=4),
                              prompts=dict(en=[]),performance=dict(profiles=[],blocked_by=[]),
                              plan=dict(operators=dict(logits=[768 if distil else 384,51864]),context=dict(prompt=4 if turbo else 2),max_tokens=256),
                              operator_trials=[dict(mode="short-graph",eligible=True)])
            if turbo:
                self.assertEqual(opt.direct_mode,"direct" if opt.out.name=="graded" else "direct-turbo-pcm")
            if label=="fit" and (turbo or select=="pcm16"):
                if turbo:
                    self.assertEqual(cmd[cmd.index("--short-frames")+1],"256")
                else:
                    self.assertNotIn("--short-frames",cmd)
                return 0,dict(model_id="unseen",teacher_rows=4,short_frames=256 if turbo else 288,
                              calibration_selection=dict(method="representative"),
                              short_profile=str(self.root/"fit"),short_profile_sha256="3"*64)
            if select:
                self.assertEqual(opt.direct_mode,{"capacity":"direct-capacity","pcm16":"direct-pcm16",
                                                  "pinned":"direct-pinned","queue":"direct-queue"}.get(select,"direct-select"))
            if cmd[0] == "batch":
                out = opt.out/"sample"
                items = list(T["AUDIO"]["rows"](opt.manifest))
                text = "different voice" if changed and label=="check-b10" else "one short voice"
                if select=="pcm16" and opt.out.name=="fitted":
                    text = "different voice"
                out.write_text("".join(json.dumps(dict(item,text=text))+"\n" for item in items))
                return 0,dict(ok=True,model_id=model,count=len(items),short_window=True,output=str(out))
            if cmd[0] == "recommend-short":
                group = dict(runs=runs[-int(label[-3:]):],required_seeds=[1579,3141])
                CHOOSE(group,.5,.5,False)
                return int(group["suggestion"] is None),dict(incomplete=[],duplicate_inputs=[],groups=[group])
            n,seed = (int(cmd[cmd.index(key)+1]) for key in ("--lanes","--seed"))
            width = int(cmd[cmd.index("--batch-size")+1])
            ok = (n<=160 or width>8) if congestion else n<= (160 if seed==1579 else 128)
            c = dict(workers=2,batch_size=width,batch_wait_ms=0,queue_capacity=48,
                     connections_per_port=64,repeat_guard=True,early_eos="dispatch",fitted=False)
            if small:
                self.assertEqual((opt.direct_mode,opt.connections),("direct-small-pcm",288))
                c.update(batch_wait_ms=1,connections_per_port=288,repeat_guard=False,early_eos=None,
                         tiny_graph="small-select-pcm16",short_frames=288,
                         runtime_sha256=runpy.run_path(str(T["SWEEP"]["REVIEWER"]))["FAMILY_RUNTIME"])
                ok = n <= 256
            if distil:
                self.assertEqual(opt.direct_mode,"direct-distil-pcm")
                c.update(batch_wait_ms=1,connections_per_port=128,repeat_guard=False,early_eos=None,
                         tiny_graph="distil-select-pcm16",short_frames=288,
                         runtime_sha256=runpy.run_path(str(T["SWEEP"]["REVIEWER"]))["DISTIL_RUNTIME"])
                ok = n <= 512
            if turbo and opt.out.name=="fitted":
                c.update(fitted=True,turbo_graph="both-pcm",preview_boost_ms=24,short_frames=256,
                         runtime_sha256=runpy.run_path(str(T["SWEEP"]["REVIEWER"]))["TURBO_PCM_RUNTIME"])
                ok = n<=200
            if select:
                high = select in ("capacity","pcm16")
                cap,queue = (576,128) if high else (512,96)
                ok = (n <= 2048 or n == 2176 and seed == 1579) if high else n <= 1984
                if select in ("pinned","queue"):
                    cap,queue = 640,opt.queue_capacity
                    ok = n <= 2368 or n == 2432 and (seed == 1579 or queue == 144)
                    c["runtime_sha256"] = runpy.run_path(str(T["SWEEP"]["REVIEWER"]))[select.upper()+"_RUNTIME"]
                for flag,expected in (("batch-size",32),("batch-wait-ms",1),("queue-capacity",queue),("connections-per-port",cap)):
                    self.assertEqual(cmd[cmd.index("--"+flag)+1],str(expected))
                c.update(batch_wait_ms=1,queue_capacity=queue,connections_per_port=cap,
                         repeat_guard=False,early_eos=None,tiny_graph="select-pcm")
                if select in ("pinned","queue"):
                    c["tiny_graph"] = "select-pcm16-pin"
                if select == "pcm16":
                    c.update(tiny_graph="select-pcm16",runtime_sha256=runpy.run_path(str(T["SWEEP"]["REVIEWER"]))["PCM16_RUNTIME"])
            runs.append(dict(input=int(label[-3:]),lanes=n,seed=seed,config=c,failed=0,
                       paired_pass=4,paired_total=4,physical_pass=16,physical_total=16,
                       p95_pass=ok,all_on_time=False,under_20=False,quality_gap=None,wer_percent=0.,
                       wer_rise_pp=0.,worst_lane_p95_ms=dict(first=110 if ok else 123.3,final=125),
                       full_batch_pct=12.7 if congestion else 0,queue_peak=18,
                       worst_window_p95_ms=dict(first=108,final=115)))
            if select == "queue":
                runs[-1].update(rejected_429=0,events=320000,late_first=2 if queue==144 else 0,
                                late_final=1 if queue==144 and seed==3141 else 0)
                if n == 2432 and seed == 3141 and queue == 128:
                    runs[-1].update(failed=3,rejected_429=3,queue_peak=128,paired_pass=3,physical_pass=14,
                                    quality_gap="missing_finals",worst_lane_p95_ms=dict(first=85,first_nonempty=88,final=105))
                if queue == 144 and seed == 3141 and changed:
                    runs[-1].update(wer_percent=2.,wer_rise_pp=2.)
            receipt = dict(ok=ok,model_id=model,lanes=n,workers=2,batch_size=width,batch_wait_ms=c["batch_wait_ms"],
                           seconds=120,seed=seed,run=str(opt.out/label),first=dict(p95_ms=102),final=dict(p95_ms=118))
            T["save"](opt.out/(label+".json"),receipt)
            return int(not ok),receipt

        return T["execute"](a,invoke), runs

    def test_registered_languages_before_trial(self):
        a = self.args("--mode","live")
        def invoke(opt,label,cmd):
            if label=="register":
                return 0,dict(ok=True,registered=str(self.root/"custom"),model_id="custom")
            self.assertEqual(label,"inspect")
            return 0,dict(model_id="custom",geometry=self.geometry,prompts=dict(es=[]),
                          performance=dict(profiles=[],blocked_by=[]),operator_trials=[])
        with self.assertRaisesRegex(ValueError,"language prompts"):
            T["execute"](a,invoke)


if __name__=="__main__":
    unittest.main()
