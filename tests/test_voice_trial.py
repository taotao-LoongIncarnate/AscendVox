"""Trial workflow and human-controlled launch. No network or accelerator."""
import csv
import json
from pathlib import Path
import runpy
import shlex
import tempfile
import unittest
import wave


ROOT = Path(__file__).resolve().parents[1]
trial = runpy.run_path(str(ROOT / "tools/voice_trial.py"))


class VoiceTrial(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name) / "lab's trial"
        self.base.mkdir()
        self.out = self.base / "out"
        self.source = self.base / "calls.csv"
        self.launcher = self.base / "start.sh"
        self.launcher.write_text("exit 99\n")
        self.args = ["--csv", str(self.source), "--out", str(self.out), "--launcher", str(self.launcher)]
        self.search = ["--lanes","32","64","--max-wer","10","--max-wer-rise-pp","1","--confirm-seed","23"]
        self.reg = dict(ok=True,model_id="test-id",registered=str(self.base / "test-id"))
        self.write()

    def write(self, fit=0):
        with self.source.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["path","language","role","reference","group","critical_phrases"])
            for i in range(fit+1):
                name = f"speech {i}.wav"
                with wave.open(str(self.base/name),"wb") as wav:
                    wav.setparams((1,2,16000,0,"NONE","NONE"))
                    wav.writeframes(bytes([i,0]) * 32000)
                w.writerow([name,"en","fit" if i else "test","call at five","calls",'["five"]'])

    def test_plan_reuses_grid_without_device_or_model(self):
        self.write(5)
        opts=trial["options"](["capacity",*self.args,*self.search,"--short-frames","256","--plan"])
        result,code=trial["execute"](opts)
        self.assertEqual((code, result["schedule"]["max_trials"]), (0,4))
        self.assertEqual(opts.calibration_selection,"representative")
        self.assertFalse(self.out.exists())

    def test_quality_pins_each_recording_and_scores_critical_words(self):
        calls=[]
        def invoke(a,name,cmd):
            calls.append(cmd[0])
            if name=="registration":
                return 0, self.reg
            self.assertEqual(a.expect_id, "test-id")
            output=a.out/"output.jsonl"
            record=json.loads(a.manifest.read_text())
            output.write_text(json.dumps(dict(record,text="call at six")))
            return 0, dict(ok=True, model_id=a.expect_id, count=1, output=str(output))
        opts=trial["options"](["quality",*self.args,"--model",str(self.base),"--max-wer","15"])
        result,code=trial["execute"](opts,invoke)
        self.assertEqual(calls, ["register","batch"])
        self.assertEqual(code,1)
        self.assertEqual(result["quality"]["groups_over_limit"],["calls"])
        s=result["quality"]["overall"]
        self.assertEqual((s["verified_audio"],s["word_errors"],s["critical_missed"]),(1,1,1))
        self.assertNotIn("call at", (self.out/"report.json").read_text())

    def test_reusable_launch_is_quoted_and_bound_to_receipt(self):
        profile=self.base/"profile with a $ sign"
        receipt=self.base/"registration.json"
        receipt.write_text(json.dumps(self.reg))
        opts=trial["options"](["capacity",*self.args,*self.search,"--registration",str(receipt),
                               "--short-profile",str(profile),"--short-profile-sha256","1"*64])
        self.out.mkdir()
        trial["register"](opts,None)
        config=dict(workers=2,batch_size=8,batch_wait_ms=1,queue_capacity=48,connections_per_port=64,
                    fitted=True,repeat_guard=True,early_eos="dispatch")
        expected=runpy.run_path(str(ROOT/"tools/recommend_short.py"))["up"](config)
        review=dict(suggestion=dict(inputs=[1],up_template=expected),
                    comparison=dict(groups=[dict(runs=[dict(input=1,config=config)])]))
        trial["save_launch"](opts,review)
        text=(self.out/"start-selected.sh").read_text()
        args=shlex.split(text.split("exec ")[1])
        self.assertEqual(args[:4],["bash",str(self.launcher),"direct","up"])
        self.assertEqual(args[args.index("--short-profile")+1],str(profile))
        self.assertEqual(args[args.index("--registered")+1],self.reg["registered"])
        (self.out/"start-selected.sh").unlink()
        config.update(tiny_graph="live-pcm",batch_size=26,connections_per_port=384,
                      early_eos=None,repeat_guard=False)
        review["suggestion"]["up_template"] = runpy.run_path(str(ROOT/"tools/recommend_short.py"))["up"](config)
        opts.direct_mode = "direct-wide"
        with self.assertRaises(trial["Problem"]):
            trial["save_launch"](opts,review)
        opts.direct_mode = "direct-tiny"
        trial["save_launch"](opts,review)
        args = shlex.split((self.out/"start-selected.sh").read_text().split("exec ")[1])
        self.assertEqual(args[:4],["bash",str(self.launcher),"direct-tiny","up"])
        self.assertEqual(args[args.index("--batch-size")+1],"26")


if __name__ == "__main__":
    unittest.main()
