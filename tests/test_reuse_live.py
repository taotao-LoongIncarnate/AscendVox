"""Exercise the customer's selected-service lifecycle without a device."""
import contextlib
import io
import json
from pathlib import Path
import runpy
import signal
import subprocess
from unittest.mock import patch
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

M = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tools/reuse_live.py"))


class Reuse(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix="reuse $ ")
        self.addCleanup(tmp.cleanup)
        self.root = p = Path(tmp.name).resolve()
        self.model = "wsp-"+"a"*64
        model = p/self.model
        model.mkdir()
        (model/"model.json").write_text(json.dumps(dict(spec=dict(prompts={"en":[] }))))
        self.audio = p/"trial.wav"
        with wave.open(str(self.audio),"wb") as f:
            f.setparams((1,2,16000,32000,"NONE","NONE"))
            f.writeframes(bytes(64000))
        self.config = dict(workers=2,batch_size=8,batch_wait_ms=0,queue_capacity=48,connections_per_port=64,
                           fitted=True,repeat_guard=True,early_eos="dispatch")
        choice = dict(lanes=160,seeds=[1579,3141],variant="fitted",config=self.config)
        self.report = dict(schema="ascendvox-optimize-v1",status="selected",backend="direct",route="general",
                           selection=choice,folder=str(p),model_id=self.model,registered=str(model),
                           command="exit 1")
        (p/"short/fitted").mkdir(parents=True)
        (p/"short/fitted/fit.json").write_text(json.dumps(dict(model_id=self.model,short_profile=str(p/"a b"),
                                                               short_profile_sha256="1"*64)))
        self.details = dict(status="selected", model_id=self.model, selection=choice)

    def command(self):
        (self.root/"report.json").write_text(json.dumps(self.report))
        work = "short" if self.report["route"] == "general" else "native"
        (self.root/work/"report.json").write_text(json.dumps(self.details))
        return M["selected"](self.root,self.audio,"en")[1]

    def test_handoff_only_retries_a_busy_preflight_not_a_started_service_or_request(self):
        idle = (b"|  0  0  | 0000:81:00.0 | 0   0 / 0    24 / 65536 |\n"
                b"| No running processes found in NPU 0 |\n")
        script = self.root/"handoff.sh"
        script.write_text('test "$1" = direct-select || exit 1\n'
                          'if test -e "$3"; then echo \'{"state":"ready"}\'; exit 0; fi\n'
                          'touch "$3"\necho "AscendVox 未完成。设备仍在忙或显存占用已达 20%。" >&2\n'
                          'if test "$4" = started; then echo "物理卡 0，运行记录保存在 /run" >&2; fi\nexit 2\n')
        busy = idle.replace(b"| 0   0", b"| 7   0")
        invoke = ["bash",str(script),"direct-select"]
        for call in (M["call"],M["attached_call"]):
            path = str(self.root/call.__name__)
            with patch("subprocess.check_output",side_effect=[busy,idle]) as check, \
                    patch("time.sleep") as wait, contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(call(invoke+["up",path,"initial"]),{"state":"ready"})
                self.assertEqual(check.call_count,2)
                wait.assert_called_once()
            for op,phase in (("up","started"),("request","initial"),("stop","initial")):
                with patch("subprocess.check_output") as probe, self.assertRaises(subprocess.CalledProcessError):
                    call(invoke+[op,path+op,phase])
                probe.assert_not_called()

    def test_short(self):
        cmd = self.command()
        plan = M["preview"](self.root)
        self.assertEqual((plan["listeners"], plan["lanes"], plan["config"]), (4,160,self.config))
        self.assertFalse(plan["device_test_requested"])
        self.assertEqual(cmd[2:4],["direct","up"])
        self.assertEqual(cmd[cmd.index("--short-profile")+1],str(self.root/"a b"))
        self.assertIn("--short-repeat-guard",cmd)
        self.assertIn(self.model,cmd)
        self.assertNotIn("exit 1",cmd)
        self.config.update(fitted=False, repeat_guard=False, early_eos=None)
        self.report["selection"]["variant"]="graded"
        cmd = self.command()
        self.assertNotIn("--short-profile",cmd)
        self.assertNotIn("--short-repeat-guard",cmd)

    def test_turbo_graph_profile_and_preview_are_reused_together(self):
        self.config.update(turbo_graph="both",batch_size=10,preview_boost_ms=24,short_frames=256)
        cmd = self.command()
        self.assertEqual(cmd[2:4],["direct-turbo","up"])
        self.assertEqual(cmd[cmd.index("--preview-boost-ms")+1],"24")
        self.assertEqual(cmd[cmd.index("--batch-size")+1],"10")
        self.assertIn("--short-profile-sha256",cmd)
        self.assertEqual(M["preview"](self.root)["direct_mode"],"direct-turbo")

    def test_turbo_pcm_reuse_requires_the_measured_release_and_fitted_variant(self):
        review = runpy.run_path(str(M["HERE"] / "recommend_short.py"))
        self.config.update(turbo_graph="both-pcm",batch_size=10,preview_boost_ms=24,short_frames=256,
                           runtime_sha256=review["TURBO_PCM_RUNTIME"])
        self.details["direct_mode"] = self.report["direct_mode"] = "direct-turbo-pcm"
        self.assertEqual(self.command()[2:4],["direct-turbo-pcm","up"])
        self.assertEqual(M["preview"](self.root)["direct_mode"],"direct-turbo-pcm")
        for target, change in ((self.config,dict(runtime_sha256="0"*64)), (self.config,dict(short_frames=288)),
                               (self.config,dict(turbo_graph="both")), (self.report,dict(direct_mode="direct-turbo")),
                               (self.details,dict(direct_mode="direct")), (self.report["selection"],dict(variant="graded"))):
            with patch.dict(target,change), self.assertRaises(ValueError):
                self.command()

    def test_tiny_graph_reuse_keeps_decoder_and_capacity(self):
        self.config.update(connections_per_port=384,batch_size=26,early_eos=None,repeat_guard=False,
                           queue_capacity=64,tiny_graph="live-pcm")
        cmd = self.command()
        self.assertEqual(cmd[2:4],["direct-tiny","up"])
        for label, expected in (("batch-size",26),("queue-capacity",64),("connections-per-port",384)):
            self.assertEqual(cmd[cmd.index("--"+label)+1],str(expected))
        self.assertEqual(M["preview"](self.root)["direct_mode"],"direct-tiny")
        self.config["tiny_graph"] = "pcm"
        with self.assertRaises(ValueError):
            self.command()

    def test_extension_reused_for_lower_winning_lane_count(self):
        # This job also screened a higher load. Its listener cap determines
        # the service transport, even if the selected load is below 1024.
        self.config.update(connections_per_port=384,batch_size=20,early_eos=None,repeat_guard=False)
        self.report["selection"]["lanes"]=1024
        cmd=self.command()
        self.assertEqual(cmd[2:4],["direct-wide","up"])
        self.assertEqual(cmd[cmd.index("--connections-per-port")+1],"384")
        self.assertEqual(M["preview"](self.root)["direct_mode"],"direct-wide")

    def test_select_keeps_its_own_service_for_trial_and_drain(self):
        self.config.update(tiny_graph="select-pcm",batch_size=32,connections_per_port=512,queue_capacity=96,
                           repeat_guard=False,early_eos=None)
        self.assertEqual(self.check_service()["requests"],4)
        self.assertEqual(self.calls,["up","status"]+4*["request"]+["status","stop"])
        self.assertEqual(set(self.modes),{"direct-select"})
        self.assertEqual(M["preview"](self.root)["direct_mode"],"direct-select")
        # The new runtime may also be measured at exactly the old 512/96 limits.
        with patch.dict(self.config,runtime_sha256="05f2106c68b03a6b6112e3d86ec5578d1748faf54164392d9e2e067872d52976"):
            self.assertEqual(self.command()[2],"direct-capacity")
        self.report["selection"]["lanes"] = 2048
        self.config["connections_per_port"] = 576
        self.assertEqual(self.check_service()["requests"],4)
        self.assertEqual(set(self.modes),{"direct-capacity"})
        self.assertEqual(self.calls,["up","status"]+4*["request"]+["status","stop"])
        self.assertEqual(M["preview"](self.root)["direct_mode"],"direct-capacity")
        cmd = self.command()
        self.assertEqual(cmd[cmd.index("--connections-per-port")+1],"576")
        self.config["connections_per_port"] = 513
        with self.assertRaises(ValueError):
            self.command()

    def test_distil_uses_same_four_port_kit_and_its_own_runtime(self):
        runtime = runpy.run_path(str(M["HERE"]/"recommend_short.py"))["DISTIL_RUNTIME"]
        self.details["direct_mode"] = self.report["direct_mode"] = "direct-distil-pcm"
        self.config.update(tiny_graph="distil-select-pcm16",runtime_sha256=runtime,batch_size=8,queue_capacity=48,
                           connections_per_port=128,short_frames=288,repeat_guard=False,early_eos=None)
        self.report["selection"]["lanes"] = 448
        self.assertEqual(self.check_service()["requests"],4)
        self.assertEqual(set(self.modes),{"direct-distil-pcm"})
        self.assertEqual(M["preview"](self.root)["direct_mode"],"direct-distil-pcm")
        for change in (dict(runtime_sha256="0"*64),dict(tiny_graph="select-pcm16"),dict(connections_per_port=512)):
            with patch.dict(self.config,change),self.assertRaises(ValueError):
                self.command()
        with patch.dict(self.report,direct_mode="direct"),self.assertRaises(ValueError):
            self.command()

    def test_family_kit_binds_live_preview_requests_and_drain_to_the_winning_graph(self):
        review = runpy.run_path(str(M["HERE"]/"recommend_short.py"))
        for model,other in (("base","small"),("small","base")):
            mode = "direct-"+model+"-pcm"
            self.details["direct_mode"] = self.report["direct_mode"] = mode
            self.config.update(tiny_graph=model+"-select-pcm16",runtime_sha256=review["FAMILY_RUNTIME"],
                               connections_per_port=320,short_frames=288,repeat_guard=False,early_eos=None)
            self.assertEqual(self.check_service()["requests"],4)
            self.assertEqual(set(self.modes),{mode})
            self.assertEqual(M["preview"](self.root)["direct_mode"],mode)
            self.assertEqual(self.calls,["up","status"]+4*["request"]+["status","stop"])
            for change in (dict(runtime_sha256=review["DISTIL_RUNTIME"]),dict(tiny_graph=other+"-select-pcm16"),
                           dict(connections_per_port=321),dict(repeat_guard=True),dict(preview_boost_ms=24),
                           dict(fitted=False),dict(fitted=False,short_frames=256)):
                with patch.dict(self.config,change),self.assertRaises(ValueError):
                    self.command()

    def test_pinned_drains_the_same_kit_when_a_lower_load_wins(self):
        runtime = runpy.run_path(str(M["HERE"]/"recommend_short.py"))["PINNED_RUNTIME"]
        self.details["direct_mode"] = self.report["direct_mode"] = "direct-pinned"
        self.config.update(tiny_graph="select-pcm16-pin",runtime_sha256=runtime,batch_size=32,queue_capacity=128,
                           connections_per_port=640,repeat_guard=False,early_eos=None)
        self.report["selection"]["lanes"] = 2176
        self.assertEqual(self.check_service()["requests"],4)
        self.assertEqual(set(self.modes),{"direct-pinned"})
        self.assertEqual(self.calls,["up","status"]+4*["request"]+["status","stop"])
        self.assertEqual(M["preview"](self.root)["direct_mode"],"direct-pinned")
        cmd = self.command()
        self.assertEqual(cmd[cmd.index("--connections-per-port")+1],"640")
        for change in (dict(runtime_sha256="0"*64),dict(tiny_graph="select-pcm16"),dict(connections_per_port=639)):
            with patch.dict(self.config,change),self.assertRaises(ValueError):
                self.command()
        with patch.dict(self.report,direct_mode="direct-pcm16"),self.assertRaises(ValueError):
            self.command()

    def test_extended_queue_never_reopens_the_old_pinned_service(self):
        reviewer = runpy.run_path(str(M["HERE"]/"recommend_short.py"))
        self.details["direct_mode"] = self.report["direct_mode"] = "direct-queue"
        self.config.update(tiny_graph="select-pcm16-pin",runtime_sha256=reviewer["QUEUE_RUNTIME"],batch_size=32,
                           connections_per_port=640,repeat_guard=False,early_eos=None)
        for queue in (128,144,160,192):
            self.config["queue_capacity"] = queue
            cmd = self.command()
            self.assertEqual((cmd[2],cmd[cmd.index("--queue-capacity")+1]),("direct-queue",str(queue)))
            self.assertEqual(M["preview"](self.root)["config"]["queue_capacity"],queue)
        self.assertEqual(self.check_service()["requests"],4)
        self.assertEqual(set(self.modes),{"direct-queue"})
        for change in (dict(queue_capacity=176),dict(runtime_sha256=reviewer["PINNED_RUNTIME"]),
                       dict(runtime_sha256=reviewer["PINNED_RUNTIME"],queue_capacity=128)):
            with patch.dict(self.config,change),self.assertRaises(ValueError):
                self.command()
        with patch.dict(self.report,direct_mode="direct-pinned"),self.assertRaises(ValueError):
            self.command()

    def test_pcm16_lower_winner_preserves_graph_build_ports_and_drain(self):
        runtime = runpy.run_path(str(M["HERE"]/"recommend_short.py"))["PCM16_RUNTIME"]
        self.details["direct_mode"] = self.report["direct_mode"] = "direct-pcm16"
        self.config.update(tiny_graph="select-pcm16",runtime_sha256=runtime,batch_size=32,queue_capacity=128,
                           connections_per_port=576,repeat_guard=False,early_eos=None)
        self.report["selection"]["lanes"] = 2048
        self.assertEqual(self.check_service()["requests"],4)
        self.assertEqual(set(self.modes),{"direct-pcm16"})
        self.assertEqual(self.calls,["up","status"]+4*["request"]+["status","stop"])
        self.assertEqual(M["preview"](self.root)["direct_mode"],"direct-pcm16")
        cmd = self.command()
        self.assertEqual(cmd[cmd.index("--connections-per-port")+1],"576")
        for change in (dict(runtime_sha256="0"*64),dict(tiny_graph="select-pcm"),dict(connections_per_port=513)):
            with patch.dict(self.config,change),self.assertRaises(ValueError):
                self.command()
        with patch.dict(self.report,direct_mode="direct-capacity"),self.assertRaises(ValueError):
            self.command()

    def test_listener_accepts_the_same_phone_audio_as_tuning(self):
        source = self.root/"call.pcma"
        source.write_bytes(bytes(range(256))*64)
        call = M["try_audio"](source,"pcma",self.root/"try.wav")
        with wave.open(str(call),"rb") as f:
            self.assertEqual((f.getframerate(),f.getnframes()),(16000,32768))
            self.assertTrue(any(f.readframes(32768)))
        source.write_bytes(bytes(15999))
        with self.assertRaisesRegex(ValueError,"2–4"):
            M["try_audio"](source,"pcmu",self.root/"bad.wav")

    def test_native(self):
        self.report["route"]="native"
        self.report["selection"].update(lanes=128,variant="pipe20-vec40")
        self.details["trials"]=[dict(passed=True,variant="pipe20-vec40",lanes=128,directory="trial-01"),
                                dict(passed=False,variant="pipe20-vec40",lanes=144,directory="trial-02")]
        (self.root/"native/trial-01/calibration").mkdir(parents=True)
        cmd = self.command()
        native = self.root/"native"
        before = set(native.iterdir())
        plan = M["preview"](self.root)
        self.assertEqual((plan["listeners"],plan["lanes"],plan["reuse_build"]), (2,128,False))
        self.assertEqual(before, set(native.iterdir()))
        self.assertEqual(cmd[2:5],["direct","python","--"])
        self.assertIn(str(self.root/"native/trial-01/calibration"),cmd)
        self.assertEqual(cmd[-4:],["--try-wav",str(self.audio),"--language","en"])

    def test_reject_mismatch(self):
        with self.assertRaisesRegex(ValueError,"language"):
            self.command()
            M["selected"](self.root,self.audio,"xx")
        self.details["model_id"]="other"
        with self.assertRaisesRegex(ValueError,"different service"):
            self.command()

    def check_service(self, fail=False, replaced=False):
        self.calls,self.modes=[],[]
        def invoke(args):
            op = args[3]
            self.modes.append(args[2])
            self.calls.append(op)
            if op=="request":
                if fail:
                    raise ValueError("bad input")
                return dict(listener=int(args[-1]),text="ok")
            run = "new" if replaced and self.calls.count("status")==2 else "own"
            return dict(run=run,model_id=self.model,ports=[1,2,3,4],state="stopped" if op=="stop" else "ready")
        return M["trial"](self.report,self.command(),self.audio,"en",invoke)

    def test_drain_all_ports(self):
        self.assertEqual(self.check_service()["requests"],4)
        self.assertEqual(self.calls,["up","status"]+4*["request"]+["status","stop"])
        with self.assertRaisesRegex(ValueError,"bad input"):
            self.check_service(fail=True)
        self.assertEqual(self.calls[-1],"stop")
        with self.assertRaisesRegex(ValueError,"changed"):
            self.check_service(replaced=True)
        self.assertNotIn("stop",self.calls)

    def test_foreground_finishes_startup_then_drains_only_its_own_service(self):
        self.config.update(connections_per_port=384,batch_size=26,early_eos=None,repeat_guard=False,
                           queue_capacity=64,tiny_graph="live-pcm")
        for replaced in (False, True):
            ops = []
            def invoke(args):
                op = args[3]
                ops.append(op)
                if op == "up":
                    signal.raise_signal(signal.SIGINT)
                run = "other" if replaced and ops.count("status")==2 else "ours"
                return dict(model_id=self.model, ports=[1,2,3,4], run=run,
                            state="stopped" if op=="stop" else "ready")
            before = signal.getsignal(signal.SIGINT)
            output = io.StringIO()
            expected = self.assertRaisesRegex(ValueError, "changed") if replaced else contextlib.nullcontext()
            with contextlib.redirect_stdout(output), expected:
                M["foreground"](self.report,self.command(),invoke)
            self.assertIs(signal.getsignal(signal.SIGINT),before)
            lines = [json.loads(x) for x in output.getvalue().splitlines()]
            self.assertEqual(lines[0]["direct_mode"],"direct-tiny")
            self.assertTrue(lines[0]["ready"])
            self.assertEqual(ops,["up","status","status"] + ([] if replaced else ["stop"]))
            if not replaced:
                self.assertTrue(lines[-1]["drained"])
                self.assertEqual(lines[-1]["run"],"ours")


if __name__=="__main__":
    unittest.main()
