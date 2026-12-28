"""Isolated offline launcher tests. No device, downloads or credentials."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/"deployment/customer"
sys.path.insert(0,str(SOURCE))
import avctl as av

ID="wsp-"+"a"*64


class Direct(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base=Path(folder.name).resolve()
        self.root=self.base/"verified kit"
        self.root.mkdir()
        self.home=av.private(self.base/"private")
        for name in ("start.sh","avctl.py"):
            shutil.copy(SOURCE/name,self.root/name)
        (self.root/av.KIT).write_bytes(b"This fixture must never run")
        self.info=dict(schema=av.VERSION,release_id="test-01",commit="b"*40,tree="c"*40,
                       arm_kit_sha256=av.sha(self.root/av.KIT),app_archive_sha256="e"*64,
                       app_inventory_sha256="f"*64)
        av.save(self.root/"RELEASE.json",self.info)
        self.manifest=self.root/"SHA256SUMS"
        self.manifest.write_text("".join(f"{av.sha(f)}  {f.name}\n" for f in sorted(self.root.iterdir())))
        self.env=dict(os.environ,ASCENDVOX_HOME=str(self.home),ASCENDVOX_PYTHON=sys.executable,
                      ASCENDVOX_RELEASE_SHA256=av.sha(self.manifest))

    def shell(self,*args,ok=True):
        result=subprocess.run(["bash",str(self.root/"start.sh"),*args],stdin=subprocess.DEVNULL,
                              env=self.env,cwd=self.base,capture_output=True,text=True,timeout=10)
        self.assertEqual(result.returncode,0 if ok else 2,result.stderr)
        if ok:
            data=json.loads(result.stdout)
            self.assertTrue(data["ok"])
            return data
        self.assertNotIn("Traceback",result.stderr)
        self.assertFalse(result.stdout)
        return result.stderr

    def test_no_install_for_verify_status_or_stop_without_owner(self):
        data=self.shell("verify")
        self.assertFalse(data["device_tested"])
        self.assertTrue(data["files_verified"])
        self.assertEqual(data["kit_sha256"],self.info["arm_kit_sha256"])
        self.assertEqual(self.shell("status")["state"],"stopped")
        self.assertEqual(self.shell("stop")["state"],"stopped")
        self.assertEqual(self.shell("history")["installations"],[])
        self.assertFalse((self.home/"versions").exists())
        self.assertFalse((self.home/"runs").exists())

    def test_local_tools_use_verified_kit_without_card_or_lock(self):
        for name,_ in av.LOCAL_TOOLS.values():
            path=self.root/name
            path.parent.mkdir(exist_ok=True)
            shutil.copy(ROOT/name,path)
        self.assertIn("离线版程序",self.shell("score","--help",ok=False))
        with self.manifest.open("a") as out:
            for name,_ in av.LOCAL_TOOLS.values():
                print(av.sha(self.root/name),name,sep="  ",file=out)
        self.env["ASCENDVOX_RELEASE_SHA256"]=av.sha(self.manifest)
        with av.lock(self.home):
            for action,flag in (("tune-short","--widths"),("score","--references"),("short-pool","--preview"),
                                ("recommend-short","--max-wer")):
                result=subprocess.run(["bash",str(self.root/"start.sh"),action,"--help"],cwd=self.base,
                                      env=self.env,capture_output=True,text=True,timeout=10)
                self.assertEqual(result.returncode,0,result.stderr)
                self.assertIn(flag,result.stdout)
        self.assertIn("省略 --start",self.shell("short-pool","--start=other",ok=False))
        (self.root/"tools/regional_score.py").write_text("raise SystemExit('wrong program')")
        self.assertIn("校验失败",self.shell("tune-short","--help",ok=False))

    def test_duplicate_model_arguments_cannot_override_identity(self):
        for args in (["--registered","one","--registered=two"],
                     ["--model=one","--model","two"],
                     ["--demo","--expect-id",ID,"--expect-id="+ID],
                     ["--model","example","--metadata","one","--metadata","two"],
                     ["--demo","--workers","2","--workers=1"],
                     ["--demo","--ports","0","0","--ports","1111","2222"]):
            with self.subTest(args=args):
                self.assertIn("只能提供一次",self.shell("up",*args,ok=False))

    def test_register_language_selection_and_original_weight_pin(self):
        codes=["en","ha","ig","pcm","yo"]
        pin="b"*64
        source=self.base/"customer model"
        source.mkdir()
        target=self.home/"models"/ID
        target.mkdir(parents=True)
        env=dict(WHISPER_REGISTRY=str(target.parent))
        receipt=dict(root=str(target),model_id=ID,languages=codes,verified_source_sha256=pin)
        args=av.parser().parse_args(["register","--model",str(source),"--languages",*reversed(codes),
                                     "--expect-sha256",pin,"--expect-id",ID])
        with patch.object(av,"available",return_value=7),patch.object(av,"installation",return_value=(self.root,env)), \
             patch.object(av,"command",return_value=receipt) as command:
            result=av.dispatch(args,self.home,self.info,self.root)
            self.assertEqual(result,dict(registered=str(target),model_id=ID,languages=codes,verified_source_sha256=pin))
            self.assertEqual(command.call_args.args[-1],
                             ["register","--registry",str(target.parent),"--source",source,"--languages",
                              *reversed(codes),"--expect-sha256",pin,"--expect-id",ID])
            options=av.parser().parse_args(["transcribe","--model",str(source),"test.wav",
                                            "--languages",*codes,"--language","pcm","--expect-sha256",pin])
            with patch.object(av,"transcribe",return_value={"files":{}}) as run:
                av.dispatch(options,self.home,self.info,self.root)
                self.assertEqual(run.call_args.args[-1],target)
                self.assertEqual(command.call_args.args[-1][-8:],["--languages",*codes,"--expect-sha256",pin])
            for change in (dict(languages=codes[:-1]),dict(verified_source_sha256="0"*64)):
                command.return_value=dict(receipt,**change)
                with self.assertRaises(av.Problem):
                    av.registration(args,self.root,env,self.home)

    def test_register_flags_are_unique_and_require_raw_model(self):
        for flags in ("--languages en","--expect-sha256 "+"b"*64):
            option=flags.split()[0]
            self.assertIn(option,self.shell("register","--demo",*flags.split(),ok=False))
            self.assertIn("只能提供一次",self.shell("register","--model","x",*flags.split(),*flags.split(),ok=False))
            self.assertIn(option,self.shell("up","--model","x",*flags.split(),ok=False))
        self.assertIn("--languages",self.shell("transcribe","--model","x","a.wav","--language","ha",
                                              "--languages","en","pcm",ok=False))
        self.assertIn("--languages",self.shell("transcribe","--registered","x","a.wav","--languages","en",ok=False))
        for code in ("", " pcm", "IG"):
            self.assertIn("--language",self.shell("transcribe","--registered","x","a.wav","--language",code,ok=False))
        for flags in ("--languages en en","--languages en,yo","--expect-sha256 bad"):
            self.assertIn(flags.split()[0],self.shell("register","--model","x",*flags.split(),ok=False))
        self.assertFalse((self.home/"runs").exists())

    def test_damaged_release_or_wrong_expected_digest(self):
        self.env["ASCENDVOX_RELEASE_SHA256"]="0"*64
        self.assertIn("摘要",self.shell("verify",ok=False))
        del self.env["ASCENDVOX_RELEASE_SHA256"]
        (self.root/av.KIT).write_bytes(b"untrusted")
        self.assertIn("校验失败",self.shell("verify",ok=False))

    def test_duplicate_name_parent_traversal_and_symlink(self):
        earlier=self.manifest.read_text()
        for extra in (earlier, "0"*64+"  ../outside\n","0"*64+"  /etc/f\n","0"*64+"  a//b\n"):
            self.manifest.write_text(earlier+extra)
            with self.assertRaises(av.Problem):
                av.release(self.root)
        self.manifest.write_text(earlier)
        original=self.root/av.KIT
        other=self.base/"alias"
        original.rename(other)
        original.symlink_to(other)
        self.shell("verify",ok=False)

    def test_home_fails_closed(self):
        for path in [str(self.root/"nested"),"relative",str(self.base),str(self.base/"colon:x")]:
            self.env["ASCENDVOX_HOME"]=path
            self.shell("status",ok=False)
        original=self.home.stat().st_mode
        self.home.chmod(0o755)
        with self.assertRaises(av.Problem):
            av.private(self.home)
        self.assertEqual(self.home.stat().st_mode & 0o777,0o755)
        self.home.chmod(original)
        with av.lock(self.home):
            with self.assertRaises(av.Problem),av.lock(self.home):
                self.fail("double lock")

    def test_file_transcription_passes_source_padding_and_independent_segments(self):
        run=self.home/"run"
        audio=self.home/"clip.wav"
        audio.write_bytes(b"stub")
        model=self.home/ID
        ordinary=["transcribe","--registered",str(model),"--expect-id",ID,str(audio),"--subtitles","none"]
        for extra,padding,task,width in [
                ([],"waveform","transcribe",1),
                (["--language","pcm","--feature-padding","faster_whisper","--task","translate","--no-context",
                  "--timestamp-mode","tokens","--batch-size","4"],"faster_whisper","translate",4)]:
            args=av.parser().parse_args(ordinary+extra)
            (run/"transcript").mkdir(parents=True,exist_ok=True)
            (run/"transcript/transcript.json").write_text("{}")
            with patch.object(av,"command") as execute:
                receipt=av.transcribe(args,self.root,{},run,model)
            flags=execute.call_args.args[5]
            self.assertEqual(receipt["task"],task)
            self.assertEqual(receipt["feature_padding"],padding)
            self.assertEqual(flags[flags.index("--feature-padding")+1],padding)
            self.assertEqual(flags[flags.index("--task")+1],task)
            self.assertEqual(flags[flags.index("--batch-size")+1],str(width))
            self.assertEqual("--no-context" in flags,width>1)
            self.assertEqual("--timestamp-mode" in flags,width>1)
            if width>1:
                self.assertEqual(flags[flags.index("--language")+1],"pcm")
            else:
                self.assertNotIn("--language",flags)
        with self.assertRaisesRegex(av.Problem,"--no-context"):
            av.dispatch(av.parser().parse_args(ordinary+["--batch-size","4"]),self.home,self.info,self.root)

    def test_explicit_cli_frontend_only_for_local_offline_inference(self):
        for action in ("offline","tune-batch"):
            args=av.parser().parse_args(["app","--frontend","npu-dft","--",action,"--help"])
            self.assertEqual(args.frontend,"npu-dft")
            self.assertEqual(args.args,["--",action,"--help"])
            av.offline_cli(args.args[1:],args.frontend)
        for action in ("fetch","online","register","doctor","python","verify-model"):
            with self.assertRaises(av.Problem):
                av.offline_cli([action],"npu-dft")
        self.assertIsNone(av.parser().parse_args(["app","--","help-registered"]).frontend)

    def test_importer_only_uses_explicit_local_assets(self):
        for row in ("fetch --list","fetch tiny.en --from-hub-cache /tmp/local --check","fetch tiny --metadata-only"):
            av.offline_cli(row.split())
        for row in ("fetch tiny --download","fetch tiny --download=true","online --registered x"):
            with self.subTest(row=row),self.assertRaises(av.Problem):
                av.offline_cli(row.split())

    def test_single_physical_device_idle_required(self):
        card="| 7 910B3 | OK | 36 |\n| 0 | 0000:00:00.0 | 0 0 / 0 3042 / 65536 |\n"
        empty="| No running processes found in NPU 7 |\n"
        self.assertEqual(av.card_from(card+empty),7)
        self.assertEqual(av.card_from(card.replace("| 0 | 0000","| 0  0 | 0000")+empty),7)
        for bad in (card,empty,card.replace("0.0 | 0","0.0 | 1")+empty,
                    card.replace("3042","64000")+empty,card.splitlines(True)[0]+empty,card*2+empty,card.replace("OK","Warning")+empty,
                    card.replace("B3","B2")+empty,card+empty.replace("7","1"),
                    card+empty+"| 7  0 | 11 | private |",card+empty*2):
            with self.subTest(bad=bad),self.assertRaises(av.Problem):
                av.card_from(bad)

    def test_settling_after_serial_command(self):
        card="| 7 910B3 | OK | 36 |\n| 0 | 0000:00:00.0 | 0 0 / 0 3042 / 65536 |\n"
        idle=card+"| No running processes found in NPU 7 |\n"
        active=card+"| 7  0 | 11 | private |"
        stale=idle.replace("0.0 | 0","0.0 | 6")
        other=idle.replace("7","1")
        for readings,sleeps,ok in (
                ([idle],0,True),([active,stale,idle],2,True),([stale]*6,5,False),
                ([active,other],1,False),([card],0,False),
                ([idle.replace("OK","Warning")],0,False),([active+idle],0,False)):
            replies=[Mock(returncode=0,stdout=text.encode()) for text in readings]
            with (self.subTest(sleeps=sleeps,ok=ok),patch.object(av,"sys",version_info=(3,11),platform="linux",
                    implementation=Mock()),patch.object(av.os,"uname",return_value=Mock(machine="aarch64")),
                  patch.dict(os.environ,ASCEND_HOME_PATH="/opt/cann"),
                  patch.object(av.shutil,"which",return_value="/bin/npu-smi"),
                  patch.object(av.time,"sleep") as wait, patch.object(av.sp,"run",side_effect=replies)as query):
                av.sys.implementation.name="cpython"
                if ok:
                    self.assertEqual(av.available(),7)
                else:
                    with self.assertRaises(av.Problem):
                        av.available()
                self.assertEqual(wait.call_count,sleeps)
                self.assertEqual(query.call_count,len(readings))

    def test_interrupted_launch_before_and_after_service_directory_creation(self):
        run=av.fresh(self.home/"runs","up")
        older=av.fresh(self.home/"runs","up")
        (older/"live").mkdir()
        av.cancel_launch(run)
        with self.assertRaises(FileExistsError):
            (run/"live").mkdir(exist_ok=False)
        self.assertTrue((run/"live/STOP").is_file())
        self.assertFalse((older/"live/STOP").exists())
        av.cancel_launch(older)
        self.assertTrue((older/"live/STOP").is_file())
        replaced=av.fresh(self.home/"runs","up")
        (replaced/"live").symlink_to(self.base)
        with self.assertRaises(av.Problem):
            av.cancel_launch(replaced)
        self.assertFalse((self.base/"STOP").exists())

    def test_source_alias_cannot_silently_change_weight_identity(self):
        asset=self.base/"customer model"
        asset.mkdir()
        alias=self.base/"external alias"
        alias.symlink_to(asset)
        self.assertEqual(av.local_asset(asset),asset)
        with self.assertRaises(av.Problem):
            av.local_asset(alias)
        (asset/"model.bin").write_bytes(b"fixture")
        with self.assertRaises(av.Problem):
            av.local_asset(alias/"model.bin")

    def test_local_environment_neutralizes_prior_runtime(self):
        with patch.dict(os.environ,dict(PYTHONPATH="other",WHISPER_REGISTRY="other",
                                        ASCENDVOX_CPU_ONLY="1",ASCENDVOX_EAGER_FRONTEND="npu-dft")):
            env=av.child_env()
            for name in ("PYTHONPATH","WHISPER_REGISTRY","ASCENDVOX_CPU_ONLY","ASCENDVOX_EAGER_FRONTEND"):
                self.assertNotIn(name,env)
            for name in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE","PYTHONDONTWRITEBYTECODE"):
                self.assertEqual(env[name],"1")

    def test_corrupt_install_cannot_be_reused(self):
        for name in ("app","validation","demo","opt","deployment","python"):
            (self.home/name).mkdir()
        file=self.home/"app/module.py"
        file.write_bytes(b"pass")
        old=av.inventory(self.home)
        mode=file.stat().st_mode
        file.chmod(mode ^ 0o100)
        self.assertNotEqual(old,av.inventory(self.home))
        file.chmod(mode)
        self.assertEqual(old,av.inventory(self.home))
        file.write_bytes(b"pass\n")
        self.assertNotEqual(old,av.inventory(self.home))
        (self.home/"demo/model").symlink_to(file)
        with self.assertRaises(av.Problem):
            av.inventory(self.home)

    def test_bad_boundaries_fail_before_access_to_device(self):
        with patch.object(av,"available",side_effect=AssertionError("device must not be used")):
            for row in ("up --demo --workers 2 --ports 8000 8001","up --demo --ports 8000 8000","up --demo --ports 0 8000","up --demo --batch-size 0",
                        "up --demo --queue-capacity 65","up --demo --batch-wait-ms -1",
                        "register --demo --metadata x","register --demo --expect-id bad"):
                with self.subTest(row=row),self.assertRaises(av.Problem):
                    av.dispatch(av.parser().parse_args(row.split()),self.home,self.info,self.root)

    def test_no_partial_publication_when_install_fails(self):
        run=av.fresh(self.home/"runs","install")
        with patch.object(av,"field_code",return_value={"unpack":lambda *a:False}),\
             patch.object(av.shutil,"disk_usage",return_value=type("D",(),dict(free=4<<30))()),\
             self.assertRaises(av.Problem):
            av.installation(self.home,self.root,self.info,run)
        self.assertFalse(list((self.home/"installs").glob("*.json")))

    def owned(self):
        run=av.fresh(self.home/"runs","up")
        live=av.private(run/"live")
        ready=dict(pid=21,model=ID,ports=[10805,10806],mode="eager",languages=["en"],
                   execution_plan=dict(device="910B3",model_id=ID))
        av.save(live/"ready.json",ready)
        item=dict(pid=21,model=ID,run=run.name,kit=self.info["arm_kit_sha256"],
                  ready_sha256=av.sha(live/"ready.json"),install="20261226-113000-aabbccddeeff1122-abcd1234")
        av.save(run/"owner.json",item)
        av.save(self.home/"active-service.json",item)
        return live,item,ready

    def test_stop_never_targets_replaced_receipt(self):
        live,item,ready=self.owned()
        self.assertEqual(av.active(self.home),item)
        av.save(live/"ready.json",dict(ready,pid=22))
        with self.assertRaises(av.Problem):
            av.stop(self.home,item)
        self.assertFalse((live/"STOP").exists())
        with self.assertRaises(av.Problem):
            av.stop(self.home,dict(item,run="../other"))
        self.assertFalse((self.home/"STOP").exists())

    def test_stop_uses_only_fresh_owned_marker(self):
        live,item,ready=self.owned()
        av.save(live/"exit.json",dict(ready,stopped_cleanly=True))
        self.assertIsNone(av.active(self.home))
        self.assertFalse((live/"STOP").exists())
        (live/"STOP").symlink_to(self.home/"unrelated")
        with self.assertRaises(av.Problem):
            av.stop(self.home,item)
        self.assertFalse((self.home/"unrelated").exists())

    def test_recover_retains_records_requires_absent_owner_and_idle_device(self):
        live,item,ready=self.owned()
        with patch.object(av,"available",return_value=3) as device:
            with patch.object(av.os,"kill",return_value=None) as probe,self.assertRaises(av.Problem):
                av.recover(self.home,item,live)
            probe.assert_called_once_with(item["pid"],0)
            device.assert_not_called()
            with patch.object(av.os,"kill",side_effect=PermissionError),self.assertRaises(av.Problem):
                av.recover(self.home,item,live)
            with patch.object(av.os,"kill",side_effect=ProcessLookupError):
                with self.assertRaises(av.Problem):
                    av.recover(self.home,item,self.home/"unrelated")
                with patch.object(av,"available",side_effect=av.Problem("busy")),self.assertRaises(av.Problem):
                    av.recover(self.home,item,live)
                self.assertEqual(av.active(self.home),item)
                result=av.recover(self.home,item,live)
                self.assertEqual(result["state"],"recovered")
                self.assertFalse(result["clean_exit_verified"])
                self.assertEqual(av.read(Path(result["archived"])),item)
                self.assertEqual(av.read(live/"ready.json"),ready)
                self.assertFalse((live/"STOP").exists())
                self.assertIsNone(av.active(self.home))
            device.assert_called_once_with()

    def short_plan(self,digest=None):
        window=dict(method="graded_5_2_v1",rows=288,npu_dft_frames=448,min_samples=16000,max_samples=64000)
        if digest:
            window.update(method="position_fit4_v1",profile_sha256=digest)
        return dict(dtype="float16",eager_frontend="npu-dft",short_window=window,
                    encoder_trial=dict(mode="short-graph",format_request="allow_internal_format=False"),
                    decoder_trial=dict(mode="vector-graph"),eos_interval=4)

    def test_fitted_256_pins_encoder_geometry_for_both_workers(self):
        from types import SimpleNamespace
        profile=self.base/"fitted-256.json"
        for schema in ("whisper-c256-v1","whisper-c256-lab-v1"):
            record=dict(schema=schema,model_id=ID,method="position_fit4_v1",teacher_rows=4,
                        calibration_sha256="c"*64,positions=list(range(206,250)),mass=[29.]*32+[30.]*12)
            profile.write_text(json.dumps(record))
            pin=av.sha(profile)
            args=SimpleNamespace(short_profile=profile,short_profile_sha256=pin)
            flags=av.short_flags(args,Path(ID))
            self.assertIn(pin,flags)
            self.assertEqual(args.short_frames,256)
            plan=self.short_plan(pin)
            with self.assertRaises(av.Problem):
                av.check_short_plan(plan,pin,frames=args.short_frames)
            plan["short_window"]["rows"]=256
            av.check_short_plan(plan,pin,frames=args.short_frames)
            with self.assertRaises(av.Problem):
                av.check_short_plan(plan,pin)
            profile.write_text(json.dumps(dict(record,schema="whisper-c288-v1")))
            with self.assertRaises(av.Problem):
                av.short_profile(profile,ID)

    def launch_pair(self,fail=None,profile=None,*,wide=False):
        root=self.home/"versions"/"20261226-113000-aabbccddeeff1122-abcd1234"
        script=root/"app/service_health.py"
        script.parent.mkdir(parents=True,exist_ok=True)
        script.write_text("pass")
        with av.zipfile.ZipFile(self.root/av.KIT,"w") as kit:
            kit.writestr("manifest.json",json.dumps({"app/service_health.py":av.sha(script)}))
        self.enterContext(patch.object(av,"ROOT",self.root))
        self.enterContext(patch.object(av.sp,"run",return_value=Mock(returncode=0)))
        flags=[] if not profile else ["--short-window","--short-profile",str(profile),"--short-profile-sha256",av.sha(profile)]
        if wide:
            flags=["--short-window","--connections-per-port","128"]
        args=av.parser().parse_args(["up","--demo","--workers","2",*flags])
        self.run_dir=av.fresh(self.home/"runs","up")
        self.children=[]
        def spawn(argv,**kw):
            live=Path(argv[-1])
            i=len(self.children)
            if i and fail=="interrupt":
                raise KeyboardInterrupt
            self.assertTrue(kw["start_new_session"])
            self.assertEqual(argv[argv.index("--ports")+1:argv.index("--ports")+3],["0","0"])
            ports=[10805+2*i,10806+2*i] if fail!="duplicate" else [10805,10806]
            plan=dict(device="910B3",model_id=ID,online_warmup="silence_all_widths_v1")
            if profile:
                self.assertEqual(argv[-6:-2],flags[1:])
                wrong=fail=="profile" or (fail=="peer" and i==1)
                plan.update(self.short_plan("0"*64 if wrong else av.sha(profile)))
            ready=dict(pid=100+i,model=ID,mode="eager",ports=ports,languages=["en"],batch_size=1,
                       batch_wait_ms=0,queue_capacity=48,execution_plan=plan)
            self.assertEqual(kw["env"].get("ASCENDVOX_DUAL_SHORT_CONNECTIONS"),"128" if wide else None)
            if wide:
                plan.update(self.short_plan())
                if not (fail=="limit" and i==1):
                    ready["wide_listener_limit"]=132
            av.save(av.private(live)/"ready.json",ready)
            child=Mock(pid=ready["pid"])
            child.poll.return_value=None
            self.children.append(child)
            return child
        with patch.object(av,"available",return_value=1) as idle,patch.object(av.sp,"Popen",side_effect=spawn):
            result=av.launch(self.home,self.info,root,{},self.run_dir,self.base/ID,args)
        idle.assert_called_once()
        return result

    def test_extended_connections_need_both_short_workers(self):
        with patch.dict(os.environ,ASCENDVOX_DUAL_SHORT_CONNECTIONS="128"):
            self.assertNotIn("ASCENDVOX_DUAL_SHORT_CONNECTIONS",av.child_env())
        for flags in (["--short-window"],["--workers","2"]):
            args=av.parser().parse_args(["up","--demo","--connections-per-port","128",*flags])
            with patch.object(av,"available",side_effect=AssertionError("device")),self.assertRaises(av.Problem):
                av.dispatch(args,self.home,self.info,self.root)
        with self.assertRaises(av.Problem):
            self.launch_pair(fail="limit",wide=True)
        self.assertFalse((self.home/"active-service.json").exists())
        self.assertTrue(all((self.run_dir/p/"STOP").exists() for p in ("live","live-2")))
        up=self.launch_pair(wide=True)
        status=av.dispatch(av.parser().parse_args(["status"]),self.home,self.info,self.root)
        for result in (up,status):
            self.assertEqual((result["connections_per_port"],result["wide_listener_limit"]),(128,132))

    def test_two_workers_require_the_pinned_fit_on_both_plans(self):
        profile=self.base/"profile with spaces.json"
        av.save(profile,dict(model_id=ID,method="position_fit4_v1",teacher_rows=4,calibration_sha256="c"*64,
                             schema="whisper-c288-v1",positions=list(range(206,282)),mass=[17.]*72+[16.]*4))
        for reason in ("profile","peer"):
            with self.assertRaises(av.Problem):
                self.launch_pair(fail=reason,profile=profile)
            self.assertFalse((self.home/"active-service.json").exists())
        result=self.launch_pair(profile=profile)
        status=av.dispatch(av.parser().parse_args(["status"]),self.home,self.info,self.root)
        for data in (result,status):
            self.assertEqual(data["workers"],2)
            self.assertEqual(data["short_profile_sha256"],av.sha(profile))

    def test_two_owners_four_ports_request_and_drain(self):
        result=self.launch_pair()
        record=av.active(self.home)
        members=av.owners(self.home,record,need_health=False)
        self.assertEqual(result["runs"],[str(p) for p,_ in members])
        status=av.dispatch(av.parser().parse_args(["status"]),self.home,self.info,self.root)
        self.assertEqual(status["ports"],[10805,10806,10807,10808])
        self.assertEqual(status["workers"],2)
        audio=self.base/"clip.wav"
        with wave.open(str(audio),"wb") as f:
            f.setparams((1,2,16000,0,"NONE","NONE"))
            f.writeframes(bytes(32000))
        with patch.object(av.http.client,"HTTPConnection") as client,patch.object(av.secrets,"token_hex",return_value="r"):
            reply=dict(request_id="local-r",language="en",ok=True,eos=True,mode="eager",text="yes",error=None,model_id=ID,
                       tokens=[1],pcm_sha256=av.hashlib.sha256(bytes(32000)).hexdigest())
            response=client.return_value.getresponse.return_value
            response.status=200
            response.read.return_value=json.dumps(reply).encode()
            send=["request",str(audio),"--language","en"]
            with self.assertRaisesRegex(av.Problem,"--expect-id"):
                av.dispatch(av.parser().parse_args(send+["--expect-id","lv3-"+"f"*64]),self.home,self.info,self.root)
            client.assert_not_called()
            for i,port in enumerate(status["ports"]):
                args=av.parser().parse_args(send+["--listener",str(i)]+(["--expect-id",ID] if i%2 else []))
                self.assertEqual(av.dispatch(args,self.home,self.info,self.root)["listener"],i)
                self.assertEqual(client.call_args.args,("127.0.0.1",port))
                self.assertEqual(client.return_value.request.call_args.kwargs["headers"]["X-Model-Id"],ID)
            del reply["model_id"]
            for bad in ([],reply,dict(reply,model_id="lv3-"+"f"*64)):
                response.read.return_value=json.dumps(bad).encode()
                with self.assertRaisesRegex(av.Problem,"模型 ID"):
                    av.from_listener(self.home,record,audio,"en",0)
        def closed(_):
            for path,ready in members:
                self.assertTrue((path/"STOP").exists())
                av.save(path/"exit.json",dict(ready,stopped_cleanly=True))
        with patch.object(av,"missing_owner",return_value=False),patch.object(av.time,"sleep",side_effect=closed):
            self.assertEqual(av.stop(self.home,record)["state"],"stopped")
        self.assertIsNone(av.active(self.home))

    def test_failed_or_interrupted_double_launch_never_published(self):
        for reason,error in (("interrupt",KeyboardInterrupt),("duplicate",av.Problem)):
            with self.assertRaises(error):
                self.launch_pair(reason)
            for p in ("live","live-2"):
                self.assertTrue((self.run_dir/p/"STOP").is_file())
            for child in self.children:
                child.wait.assert_called_once()
            self.assertIsNone(av.active(self.home))

    def test_missing_peer_drains_survivor_then_recovers_only_when_idle(self):
        self.launch_pair()
        record=av.active(self.home)
        (a,first),(b,second)=av.owners(self.home,record,need_health=False)
        av.save(b/"ready.json",dict(second,pid=900))
        with self.assertRaises(av.Problem):
            av.stop(self.home,record)
        self.assertFalse((a/"STOP").exists())
        av.save(b/"ready.json",second)
        def closed(_):
            self.assertTrue((a/"STOP").exists())
            self.assertFalse((b/"STOP").exists())
            av.save(a/"exit.json",dict(first,stopped_cleanly=True))
        with patch.object(av,"missing_owner",side_effect=lambda pid:pid==second["pid"]), \
             patch.object(av.time,"sleep",side_effect=closed),self.assertRaisesRegex(av.Problem,"recover"):
            av.stop(self.home,record)
        self.assertEqual(av.active(self.home),record)
        with self.assertRaises(av.Problem):
            av.dispatch(av.parser().parse_args(["status"]),self.home,self.info,self.root)
        with patch.object(av,"missing_owner",return_value=True),patch.object(av,"available",return_value=1) as idle:
            with self.assertRaises(av.Problem):
                av.recover(self.home,record,b)
            self.assertEqual(av.recover(self.home,record,a)["state"],"recovered")
            idle.assert_called_once()
        self.assertIsNone(av.active(self.home))

    def test_interpreter_content_and_cann_path_bound(self):
        interpreter=Path(sys.executable).resolve()
        receipt=dict(interpreter=str(interpreter),interpreter_sha256=av.sha(interpreter),cann=str(self.base))
        with patch.dict(os.environ,ASCEND_HOME_PATH=str(self.base)):
            av.check_python(receipt)
            for k in receipt:
                with self.subTest(k=k),self.assertRaises(av.Problem):
                    av.check_python(dict(receipt,**{k:"different"}))

    def batch_fixture(self):
        root=self.base/"install"
        work=self.base/"private data"
        for path in (root/"app",root/"validation",work/"review",work/"tuning"):
            path.mkdir(parents=True)
        for p in ("app","validation"):
            (root/p/"SHA256SUMS").write_text("inventory-"+p)
        pin=work/"tuning/selection.json"
        av.save(pin,dict(schema=6))
        selection=dict(sha256=av.sha(pin),cache_key="5"*64,pcm_overlap=False,batch_size="16",
                       raw_tuning=dict(calls=48,orders=6,owners=2))
        binding=dict(model_id=ID,device="npu",route="registered_eager",eager_frontend="npu-dft",batch_size=16)
        review=work/"review/comparison.json"
        report=dict(plan_id="p",issues=[],quality=dict(passes_frozen_limits=True,baseline_violations=[],violations=[]),
                    text_verification=dict(status="verified"),
                    candidate=dict(binding=binding,invocation=dict(selection=selection)))
        av.save(review,report)
        receipt=work/"acceptance.json"
        acc=dict(schema="whisper-local-acceptance-v1",device="910B3",profile="tune-extended",model_id=ID,
                 ok=True,issues=[],cpu_functional_only=False,text_verified=True,tuning_text=dict(matched=48,orders=6,owners=2),
                 app_sha256=av.sha(root/"app/SHA256SUMS"),bundle_sha256=av.sha(root/"validation/SHA256SUMS"),
                 frontend="npu-dft",candidate=dict(batch_size=16),plan_id="p",comparison_sha256=av.sha(review))
        av.save(receipt,acc)
        return root,receipt,review,pin,selection,report,acc

    def test_batch_pins_model_device_inputs_and_raw_selection(self):
        root,receipt,review,path,selection,report,acc=self.batch_fixture()
        pin=av.sha(receipt)
        chosen=av.accepted_batch(root,ID,receipt,pin)
        self.assertEqual(chosen,("npu-dft",path,selection))
        for bad in (dict(model_id="wsp-"+"d"*64),dict(ok=False),dict(issues=["missing"]),dict(text_verified=False),
                    dict(device="cpu"),dict(cpu_functional_only=True),dict(profile="auto"),dict(frontend="compact"),
                    dict(plan_id="other"),dict(tuning_text=dict(matched=0)),dict(candidate=dict(batch_size=1)),
                    dict(tuning_text=dict(matched=1,orders=6,owners=2)),
                    dict(tuning_text=dict(matched=48,orders=6,owners=True)),
                    dict(app_sha256="8"*64),dict(bundle_sha256="9"*64)):
            av.save(receipt,dict(acc,**bad))
            with self.subTest(bad=bad),self.assertRaises(av.Problem):
                av.accepted_batch(root,ID,receipt,av.sha(receipt))
        av.save(receipt,acc)
        for file in (path,receipt,review,root/"app/SHA256SUMS",root/"validation/SHA256SUMS"):
            raw=file.read_bytes()
            file.write_bytes(raw+b" ")
            with self.subTest(file=file.name),self.assertRaises(av.Problem):
                av.accepted_batch(root,ID,receipt,pin)
            file.write_bytes(raw)
        selection["pcm_overlap"]=True
        av.save(review,report)
        av.save(receipt,dict(acc,comparison_sha256=av.sha(review)))
        with self.assertRaises(av.Problem):
            av.accepted_batch(root,ID,receipt,av.sha(receipt))

    def test_batch_accepted_and_auto_modes_are_exclusive(self):
        root,receipt,review,pin,selection,report,acc=self.batch_fixture()
        manifest=self.base/"orders.jsonl"
        manifest.write_text("{}")
        for tuned in (True,False):
            flags=["--acceptance",str(receipt),"--acceptance-sha256",av.sha(receipt)] if tuned else []
            args=av.parser().parse_args(["batch","--demo","--manifest",str(manifest),*flags])
            with patch.object(av,"bind_order",return_value=["inputs"]) as bind, \
                 patch.object(av,"command") as run,patch.object(av,"confirm_batch") as verify:
                av.batch(args,root,{},self.home,self.base/ID)
            env=run.call_args.args[2]
            argv=run.call_args.args[5]
            self.assertEqual(env["ASCENDVOX_EAGER_FRONTEND"],"npu-dft" if tuned else "full")
            self.assertEqual(argv[0],"offline")
            self.assertIn(self.home/"pinned.jsonl",argv)
            bind.assert_called_once_with(root/"app",manifest,self.home/"pinned.jsonl")
            self.assertEqual(verify.call_args.args[-2],selection if tuned else None)
            self.assertEqual(verify.call_args.args[-1],["inputs"])
            if tuned:
                self.assertEqual(argv[-4:],["--selection",pin,"--selection-sha256",av.sha(pin)])
                self.assertNotIn("--engine",argv)
                self.assertNotIn("--batch-size",argv)
            else:
                self.assertEqual(argv[-4:],["--engine","eager","--batch-size","auto"])
                self.assertNotIn("--selection",argv)
        for flags in (["--acceptance-sha256",av.sha(receipt)],["--acceptance",str(receipt)],
                      ["--acceptance",str(receipt),"--acceptance-sha256",""]):
            args=av.parser().parse_args(["batch","--demo","--manifest",str(manifest),*flags])
            with patch.object(av,"available",side_effect=AssertionError("device")),self.assertRaises(av.Problem):
                av.dispatch(args,self.home,self.info,self.base)

    def short_fixture(self):
        app=ROOT/"app" if (ROOT/"app/offline/ingest.py").is_file() else ROOT
        (self.root/"app/offline").mkdir(parents=True)
        shutil.copy(app/"offline/ingest.py",self.root/"app/offline")
        model=self.base/ID
        model.mkdir()
        av.save(model/"model.json",dict(model_id=ID,spec=dict(prompts={"en":[],"pcm":[]})))
        manifest=self.base/"orders.jsonl"
        return model,manifest

    def test_wide_clients_follow_listener_and_descriptor_budgets(self):
        import resource
        flags=["benchmark-short","--registered","model","--expect-id",ID,"--manifest","order","--workers","2"]
        p=av.parser()
        with patch.object(resource,"getrlimit",return_value=(1024,4096)):
            for cap,n,driver in ((64,256,"threads"),(128,512,"threads"),(192,768,"threads"),
                                 (256,896,"threads"),(256,1024,"dual-threads")):
                args=p.parse_args(flags+["--connections-per-port",str(cap),"--lanes",str(n)])
                self.assertEqual(av.short_driver(args),driver)
        args=p.parse_args(flags+["--connections-per-port","192","--lanes","768"])
        with patch.object(resource,"getrlimit",return_value=(600,4096)):
            self.assertEqual(av.short_driver(args),"dual-threads")
        with patch.object(resource,"getrlimit",return_value=(384,4096)),self.assertRaises(av.Problem):
            av.short_driver(args)
        ready=dict(wide_listener_limit=196,execution_plan=dict(short_window={}))
        members=[(self.home,ready),(self.root,dict(ready))]
        self.assertEqual(av.group_info(members)["connections_per_port"],192)
        members[1][1]["wide_listener_limit"]=260
        with self.assertRaises(av.Problem):
            av.group_info(members)

    def test_short_benchmark_zero_wait_execution_plan(self):
        model,manifest=self.short_fixture()
        args=av.parser().parse_args(["benchmark-short","--registered",str(model),"--expect-id",ID,
                                    "--manifest",str(manifest),"--batch-wait-ms","0"])
        run=self.base/"report"
        folder=run/"replay"
        folder.mkdir(parents=True)
        # A zero wait is deliberately absent in the owner's graph and replay.
        plan=dict(driver="threads",lanes=args.lanes,owners=args.workers,seconds=args.seconds,
                  seed=args.seed,labels_sha256=None,model_sha256=av.hashlib.sha256(json.dumps(ID).encode()).hexdigest(),
                  engine=dict(batch_size=args.batch_size,queue_capacity=args.queue_capacity))
        av.save(folder/"summary.json",dict(plan=plan,quality=dict(overall={}),
                total=dict(queue={},backend={},expired_previews=0),eligible_audio_seconds_per_s=1.0))
        av.save(run/"audit.json",dict(clock_and_counts=True,same_client=True,same_protocol_build=True,
                same_runtime_build=True,dedicated_counts_verified=True,driver_failed=False,failed=0,
                summary_sha256=av.sha(folder/"summary.json"),paired_pass=1,paired_total=1,
                physical_pass=4,physical_total=4,per_lane=dict(timing_pass=args.lanes,visible_timing_pass=args.lanes)))
        result=av.bench_result(run,ID,args,None,0)
        self.assertEqual(result["batch_wait_ms"],0)
        self.assertTrue(result["latency_targets_met"])
        args.batch_wait_ms=1
        with self.assertRaises(av.Problem):
            av.bench_result(run,ID,args,None,0)

    def test_short_recommendation_respects_quality_and_repeated_failures(self):
        import runpy
        pick=runpy.run_path(str(ROOT/"tools/recommend_short.py"))["choose"]
        def result(i,lanes,errors=5.0,failed=0,width=4):
            config=dict(workers=2,batch_size=width,batch_wait_ms=0,queue_capacity=48,
                        connections_per_port=64,repeat_guard=False,early_eos=None,fitted=False)
            return dict(input=i,lanes=lanes,config=config,failed=failed,
                        paired_pass=4,paired_total=4,physical_pass=16,physical_total=16,
                        p95_pass=not failed,all_on_time=False,under_20=False,quality_gap=None,
                        wer_percent=errors,wer_rise_pp=0.0,worst_lane_p95_ms=dict(first=90,final=110),
                        worst_window_p95_ms=dict(first=84,final=124))
        group=dict(runs=[result(1,16),result(2,32),result(3,32,failed=1),result(4,64),
                         result(5,64,errors=9.0,width=8)])
        pick(group,8.0,None,False)
        self.assertEqual(group["suggestion"]["inputs"],[1])
        self.assertIn("--batch-wait-ms 0",group["suggestion"]["up_template"])
        self.assertIn("repeat_disagrees",group["runs"][1]["excluded"])
        self.assertIn("lower_load_failed",group["runs"][3]["excluded"])
        for budget,strict in ((None,False),(8.0,True)):
            pick(group,budget,None,strict)
            self.assertIsNone(group["suggestion"])

        runs=[result(1,144),result(2,152),result(3,156)]
        runs[0]["worst_lane_p95_ms"]["first"] = 114
        runs[1]["worst_window_p95_ms"]["final"] = 190.01
        runs[2]["worst_lane_p95_ms"]["first"] = 119
        group=dict(runs=runs)
        pick(group,8.0,None,False)
        self.assertEqual(group["suggestion"]["lanes"],156)
        pick(group,8.0,None,False,5)
        self.assertEqual(group["suggestion"]["lanes"],144)
        self.assertEqual(group["highest_p95_lanes"],156)
        self.assertIn("insufficient_p95_headroom",runs[1]["excluded"])

        # A short window can harm the serial result before batching has any effect.
        measured=result(1,144,errors=25.98)
        measured.update(wer_rise_pp=0.46,baseline_rise_pp=3.57)
        group=dict(runs=[measured])
        pick(group,30.0,0.5,False)
        self.assertIsNone(group["suggestion"])
        self.assertEqual(measured["excluded"],["baseline_WER_rise_above_limit"])
        pick(group,30.0,3.57,False)
        self.assertEqual(group["suggestion"]["lanes"],144)

    def test_recommend_short_requires_paired_seeds_and_keeps_failures(self):
        import argparse, runpy
        api=runpy.run_path(str(ROOT/"tools/recommend_short.py"))
        compare, parse=api["compare"], api["seeds"]
        for text in ("0", "1,1", "0,x", "1,"):
            self.assertRaises(argparse.ArgumentTypeError,parse,text)
        def read(path,index):
            seed,seconds,lanes,width,driver,errors=path
            key=("model","build","labels","serial",seconds,seed)
            config=dict(workers=2,batch_size=width,batch_wait_ms=0,queue_capacity=64,
                        connections_per_port=256,repeat_guard=False,early_eos=None,fitted=False)
            row=dict(input=index,lanes=lanes,config=config,failed=0,driver=driver,
                     paired_pass=4,paired_total=4,physical_pass=16,physical_total=16,
                     p95_pass=True,all_on_time=True,under_20=False,quality_gap=None,
                     wer_percent=errors,wer_rise_pp=0.0,worst_lane_p95_ms=dict(first=90+errors,final=110),
                     worst_window_p95_ms=dict(first=84,final=124))
            return key,dict(seed=seed,seconds=seconds),row,path
        with patch.dict(compare.__globals__,collect=read):
            def recommend(*files):
                return compare(files,8.0,required_seeds=parse("2,1"))["groups"][0]
            a=(1,300,144,8,"threads",4)
            b=(2,*a[1:-1],6)
            self.assertEqual(len(compare([a,b],8.0)["groups"]),2)
            for other in (a,(2,600,*b[2:]),(2,300,148,*b[3:]),(2,300,144,12,*b[4:]),
                          (2,300,144,8,"dual-threads",6)):
                split=recommend(a,other)
                self.assertIsNone(split["suggestion"])
                self.assertEqual(split["runs"][0]["missing_seeds"],[2])
            winner=recommend((1,300,128,*a[3:]),a,b)["suggestion"]
            self.assertEqual(winner["inputs"],[2,3])
            self.assertEqual(winner["seeds"],[1,2])
            self.assertEqual(winner["worst_wer_percent"],6)
            self.assertEqual(winner["worst_lane_p95_ms"]["first"],96)
            for bad in ((1,*a[1:-1],9),(3,*a[1:-1],9),(1,300,128,8,"threads",9)):
                self.assertIsNone(recommend(a,b,bad)["suggestion"])

    def test_baseline_comparison_requires_matching_model_and_labels(self):
        import runpy
        from unittest.mock import patch
        compare=runpy.run_path(str(ROOT/"tools/recommend_short.py"))["compare"]
        def read(path,index):
            self.assertIn(path,("base","other","unlabelled"))
            key=("model","build",path,"serial",300,123)
            return key,{},dict(serial_wer_percent=None if path=="unlabelled" else 5.0,
                               quality_gap=None, config=dict(short_frames=288, fitted=False)), "trace"
        with patch.dict(compare.__globals__,collect=read):
            for path in ("base","unlabelled"):
                data=compare(["other"],8.0,0.5,baseline=path)
                self.assertFalse(data["groups"])
                self.assertEqual(data["incomplete"][0]["input"],1 if path=="base" else "baseline")

    def test_short_benchmark_uses_its_own_receipts_and_always_drains(self):
        model,manifest=self.short_fixture()
        wav=self.base/"speech.wav"
        with wave.open(str(wav),"wb") as f:
            f.setparams((1,2,16000,0,"NONE","NONE"))
            f.writeframes(bytes(64000))
        manifest.write_text(json.dumps(dict(request_id="s",language="en",path=wav.name)))
        refs=self.base/"labels.jsonl"
        refs.write_text(json.dumps(dict(request_id="s",reference="hello")))
        kit=self.root/"validation/tools"
        kit.mkdir(parents=True)
        for file in ("replay_whisper_prefix.py","audit_whisper_prefix.py"):
            (kit/file).touch()
        flags=["benchmark-short","--registered",str(model),"--expect-id",ID,"--manifest",str(manifest),
               "--workers","2","--short-repeat-guard","--references",str(refs)]
        for extra in (["--lanes","6"],["--seconds","31"],["--lanes","260"],["--short-profile","test"],
                      ["--connections-per-port","128","--lanes","516"]):
            with patch.object(av,"available",side_effect=AssertionError("device")),self.assertRaises(av.Problem):
                av.dispatch(av.parser().parse_args(flags+extra),self.home,self.info,self.root)
        def launch(home,info,root,env,run,model,cfg):
            self.assertIn("-up-",run.name)
            av.save(run/"owner.json",dict(run=run.name,pid=123))
        for rc,wide in ((2,False),(0,False),(0,True)):
            args=av.parser().parse_args(flags+(["--connections-per-port","128","--lanes","512"] if wide else []))
            with (patch.object(av,"available",return_value=4),
                  patch.object(av,"installation",return_value=(self.root,{})),
                  patch.object(av,"command") as serial,patch.object(av,"confirm_batch") as verify,
                  patch.object(av,"launch",side_effect=launch),patch.object(av,"stop") as stop,
                  patch.object(av.sp,"run",return_value=Mock(returncode=rc)) as invoke,
                  patch.object(av,"bench_result",return_value={"done":True}) as audit):
                if rc:
                    with self.assertRaises(av.Problem):
                        av.dispatch(args,self.home,self.info,self.root)
                    audit.assert_not_called()
                else:
                    out=av.dispatch(args,self.home,self.info,self.root)
                    self.assertTrue(out["done"])
                    self.assertEqual(audit.call_args.args[-2],av.sha(refs))
                    self.assertEqual(invoke.call_count,2)
                cmd=serial.call_args.args[-1]
                self.assertEqual(cmd[cmd.index("--batch-size")+1],"1")
                self.assertIn("--short-repeat-guard",cmd)
                self.assertTrue(verify.call_args.kwargs["short_repeat_guard"])
                replay=invoke.call_args_list[0].args[0]
                run=invoke.call_args_list[0].kwargs["cwd"]
                self.assertEqual(replay.count("--owner"),2)
                self.assertEqual("--connections-per-port" in replay,wide)
                if wide:
                    self.assertEqual(replay[replay.index("--connections-per-port")+1],"128")
                    self.assertEqual(replay[replay.index("--lanes")+1],"512")
                self.assertIn("--stop",replay)
                self.assertIn(run/"live-2",replay)
                self.assertIn(run/"batch",replay)
                self.assertIn(run/"pinned.jsonl",replay)
                self.assertIn(refs,replay)
                stop.assert_called_once_with(self.home,dict(run=run.name,pid=123))


    def test_reapply_short_report_on_another_manifest(self):
        model,manifest=self.short_fixture()
        path=self.base/"my report.json"
        profile=self.base/"model fit.json"
        args=["batch","--registered",str(model),"--expect-id",ID,"--manifest",str(manifest),
              "--tuning-report",str(path)]
        def load(release="test-01",*more):
            box=av.parser().parse_args([*args,"--tuning-sha256",pin,*more])
            name=av.tuned_order(box,release)
            return name,box
        for name in ("ordinary","graded","fitted-b19"):
            arm=dict(exit_code=0,eligible=True,release_id="test-01",batch_size=8)
            prep=dict(release_id="test-01",short_profile=str(profile),short_profile_sha256="d"*64)
            if name=="fitted-b19":
                arm.update(route="fitted",width=19,profile_sha256="d"*64)
            report=dict(schema="ascendvox-tune-short-v1",model_id=ID,selected=name,prepare=prep,
                        arms={name:arm},reuse_command="ignored input")
            av.save(path,report)
            pin=av.sha(path)
            selected,box=load()
            self.assertEqual((selected,box.short_window),(name,name!="ordinary"))
            self.assertEqual(box.short_batch_size,{"ordinary":None,"graded":8,"fitted-b19":19}[name])
            self.assertEqual(box.short_profile,profile if name=="fitted-b19" else None)
        for flags in [("test-02",),("test-01","--short-window")]:
            with self.assertRaises(av.Problem):
                load(*flags)
        arm["eligible"]=False
        av.save(path,report)
        with self.assertRaises(av.Problem):
            load()
        pin=av.sha(path)
        with self.assertRaises(av.Problem):
            load()

    def test_representative_fit_pins_the_same_four_after_reordering(self):
        model,manifest=self.short_fixture()
        args=av.parser().parse_args(["prepare-short","--registered",str(model),"--expect-id",ID,
                                    "--manifest",str(manifest),"--calibration-selection","representative"])
        rows=[]
        for i in range(7):
            path=self.base/f"cal {i}.wav"
            with wave.open(str(path),"wb") as f:
                f.setparams((1,2,16000,0,"NONE","NONE"))
                f.writeframes(bytes([i,0])*(16000+1000*i))
            rows.append(dict(request_id=str(i),language="en",path=path.name))
        rows.append(dict(rows[-1],request_id="duplicate"))
        def fit(python,app,env,run,label,argv,**kwargs):
            frozen=list(map(json.loads,argv[-3].read_bytes().splitlines()))
            pins=[r["pcm_sha256"] for r in frozen]
            self.assertEqual(len(pins),4)
            self.assertEqual(pins,sorted(set(pins)))
            self.assertNotIn("0",[r["request_id"] for r in frozen])
            av.save(av.private(argv[-1])/"short-profile.json",dict(model_id=ID,method="position_fit4_v1",
                    schema="whisper-c288-v1",positions=list(range(206,282)),mass=[17.]*72+[16.]*4,
                    teacher_rows=4,calibration_sha256=av.hashlib.sha256("".join(pins).encode()).hexdigest()))
        def prepare(items):
            manifest.write_text("\n".join(map(json.dumps,items)))
            return av.prepare_short(args,self.root,{},av.fresh(self.home/"runs","fit"),model)
        with patch.object(av,"ROOT",ROOT),patch.object(av,"command",side_effect=fit) as call:
            for bad in (rows[:4],[*rows,dict(rows[-1],request_id="bad",language="xyz")]):
                with self.assertRaises(av.Problem):
                    prepare(bad)
            call.assert_not_called()
            a,b=prepare(rows),prepare(reversed(rows))
        self.assertEqual(a["calibration_sha256"],b["calibration_sha256"])
        self.assertEqual(a["calibration_selection"],b["calibration_selection"])
        self.assertEqual(a["calibration_selection"]["distinct_non_silent"],6)

    def test_prepare_short_and_reuse_bind_first_four_distinct_pcm_in_order(self):
        model,manifest=self.short_fixture()
        base=["--registered",str(model),"--expect-id",ID,"--manifest",str(manifest)]
        args=av.parser().parse_args(["prepare-short",*base])
        rows=[]
        pins=[]
        for i,n in enumerate((16000,32000,48000,64000)):
            path=self.base/f"clip {i}.wav"
            pcm=bytes([i,0])*n
            with wave.open(str(path),"wb") as f:
                f.setparams((1,2,16000,0,"NONE","NONE"))
                f.writeframes(pcm)
            rows.append(dict(request_id=str(i),language="en" if i%2 else "pcm",path=path.name))
            pins.append(av.hashlib.sha256(pcm).hexdigest())
        calibration=av.hashlib.sha256("".join(pins).encode("ascii")).hexdigest()
        def order(items):
            manifest.write_text("\n".join(map(json.dumps,items)))
        def produce(python,app,env,run,label,argv,**kwargs):
            self.assertEqual(argv,["prepare-short","--registered",model,"--expect-id",ID,
                                   "--manifest",run/"pinned.jsonl","--run",run/"fit"])
            self.assertFalse(argv[-1].exists())
            frozen=list(map(json.loads,argv[-3].read_bytes().splitlines()))
            self.assertEqual(frozen,[dict(r,path=str(self.base/r["path"]),pcm_sha256=p) for r,p in zip(rows,pins)])
            av.save(av.private(argv[-1])/"short-profile.json",dict(model_id=ID,method="position_fit4_v1",
                                                                  schema="whisper-c288-v1",positions=list(range(206,282)),
                                                                  mass=[17.]*72+[16.]*4,
                                                                  teacher_rows=4,calibration_sha256=calibration))
        with patch.object(av,"available",return_value=1),patch.object(av,"installation",return_value=(self.root,{})), \
             patch.object(av,"command",side_effect=produce) as run:
            for bad in (rows[:3],[*rows[:3],dict(rows[3],path=rows[0]["path"]),rows[3]],
                        [*rows[:3],dict(rows[3],pcm_sha256="0"*64)]):
                order(bad)
                with self.assertRaises(av.Problem):
                    av.dispatch(args,self.home,self.info,self.root)
            run.assert_not_called()
            order([*rows,dict(request_id="5",language="en",path="unread.wav")])
            result=av.dispatch(args,self.home,self.info,self.root)
        path=Path(result["short_profile"])
        digest=result["short_profile_sha256"]
        self.assertEqual((digest,result["calibration_sha256"]),(av.sha(path),calibration))
        self.assertTrue(path.is_relative_to(self.home/"runs"))
        order(rows)
        profile=["--short-profile",str(path),"--short-profile-sha256",digest]
        batch=av.parser().parse_args(["batch",*base,"--short-window",*profile])
        with patch.object(av,"command") as launch,patch.object(av,"confirm_batch") as verify:
            av.batch(batch,self.root,{},av.fresh(self.home/"runs","batch"),model)
            self.assertEqual(launch.call_args.args[-1][-4:],profile)
            self.assertEqual(verify.call_args.kwargs["short_profile_sha256"],digest)
            valid=av.read(path)
            for invalid in (dict(model_id="wsp-"+"1"*64),dict(teacher_rows=3),dict(method="other"),
                            dict(calibration_sha256="1"*64)):
                av.save(path,dict(valid,**invalid))
                with self.assertRaises(av.Problem):
                    av.short_profile(path,ID,calibration=calibration)
            with self.assertRaises(av.Problem):
                av.batch(batch,self.root,{},av.fresh(self.home/"runs","batch"),model)
            launch.assert_called_once()
        link=self.base/"shortcut.json"
        link.symlink_to(path)
        with self.assertRaises(av.Problem):
            av.short_profile(link,ID,expected=av.sha(path))
        path.write_text(json.dumps(dict(valid,mass=[float("nan")])))
        with self.assertRaises(ValueError):
            av.short_profile(path,ID,expected=av.sha(path))

    def test_profile_options_require_short_mode_and_digest(self):
        profile=["--short-profile","my.json","--short-profile-sha256","c"*64]
        for base in (["up","--demo"],["batch","--demo","--manifest","jobs"]):
            for flags in (profile,["--short-window",*profile[:2]],["--short-window",*profile[2:]],
                          ["--short-window",*profile[:-1],"bad"]):
                args=av.parser().parse_args([*base,*flags])
                with patch.object(av,"available",side_effect=AssertionError("device")),self.assertRaisesRegex(av.Problem,"short-profile"):
                    av.dispatch(args,self.home,self.info,self.root)

    def test_short_only_flags_cannot_change_other_routes(self):
        for base in (["up","--demo"],["batch","--demo","--manifest","jobs"]):
            extras=[["--short-repeat-guard"]]
            if base[0]=="batch":
                extras.append(["--short-batch-size","16"])
            for extra in extras:
                args=av.parser().parse_args([*base,*extra])
                with patch.object(av,"available",side_effect=AssertionError("device")),self.assertRaisesRegex(av.Problem,"short-window"):
                    av.dispatch(args,self.home,self.info,self.root)

    def test_short_window_checks_audio_and_languages_before_inference(self):
        model,manifest=self.short_fixture()
        flags=["batch","--registered",str(model),"--manifest",str(manifest),"--short-window"]
        for extra in (["--acceptance","x"],["--acceptance-sha256","a"*64]):
            args=av.parser().parse_args(flags+extra)
            with patch.object(av,"available",side_effect=AssertionError("device")),self.assertRaisesRegex(av.Problem,"short-window"):
                av.dispatch(args,self.home,self.info,self.root)
        def submit(records):
            rows=[]
            for i,(n,language) in enumerate(records):
                path=self.base/f"{i}.wav"
                with wave.open(str(path),"wb") as f:
                    f.setparams((1,2,16000,0,"NONE","NONE"))
                    f.writeframes(bytes(n*2))
                rows.append(json.dumps(dict(request_id=str(i),language=language,path=path.name)))
            manifest.write_text("\n".join(rows))
            av.batch(av.parser().parse_args(flags),self.root,{},av.fresh(self.home/"runs","batch"),model)
        with patch.object(av,"command") as run,patch.object(av,"confirm_batch") as verify:
            for n,language in ((15999,"en"),(64001,"pcm"),(32000,"fr")):
                with self.assertRaises(av.Problem):
                    submit([(n,language)])
            run.assert_not_called()
            submit([(16000,"en"),(64000,"pcm")])
            self.assertEqual(run.call_args.args[2]["ASCENDVOX_EAGER_FRONTEND"],"npu-dft")
            self.assertEqual(run.call_args.args[-1][-12:],["--engine","eager","--batch-size","2",
                             "--encoder-attention","short-graph","--decoder-mode","vector-graph","--eos-interval","4",
                             "--short-positions","graded"])
            self.assertIs(verify.call_args.kwargs["short_window"],True)
            flags.extend(["--short-batch-size","16","--short-repeat-guard"])
            submit([(22000,"en")]*19)
            passed=run.call_args.args[-1]
            self.assertIn("--short-repeat-guard",passed)
            self.assertEqual(passed[passed.index("--batch-size")+1],"16")
            self.assertEqual(verify.call_args.kwargs["short_batch_size"],16)
            self.assertIs(verify.call_args.kwargs["short_repeat_guard"],True)
            submit([(22000,"en")]*3)
            passed=run.call_args.args[-1]
            self.assertEqual(passed[passed.index("--batch-size")+1],"3")
            plan=self.short_plan()
            with self.assertRaises(av.Problem):
                av.check_short_plan(plan,guard=True)
            plan["short_repeat_guard"]="periodic_suffix_20_v1"
            av.check_short_plan(plan,guard=True)
            with self.assertRaises(av.Problem):
                av.check_short_plan(plan)

    def test_short_window_reconciles_tail_and_eos(self):
        folder=self.base/"batch"
        (folder/"outputs").mkdir(parents=True)
        sizes={"8":1,"1":1}
        plan=dict(model_id=ID,device="910B3",engine="eager",batch_request=8,batch_size=8,**self.short_plan())
        av.save(folder/"metadata.json",dict(model=ID,execution_plan=plan))
        order=dict(all_complete=True,failed=0,no_eos=0,count=9,sample_count=144000,success_samples=144000,
                   depth=8,policy="duration")
        summary=dict(model=ID,engine="eager",execution_plan=plan,stopped_cleanly=True,calls=9,orders=[order],
                     plain_eager=True,physical_widths=sizes,
                     encoder_work=dict(mode="short-graph",physical_rows=9,format_request="allow_internal_format=False",
                                       batches=sizes,graph=dict(replays=sizes)),
                     frontend=dict(mode="npu-dft",compact_rows=9,rows=9,prepared_rows=0,computed_frames=448*9),
                     fixed_decoder=dict(mode="vector-graph",failed=False,
                         slots={k:dict(live=dict(prefix_replays=1,replays=3)) for k in sizes}),
                     decoder_work=dict(interval=4,rows=9,batches=2,decoder_steps=8,row_steps=36,host_eos_checks=2))
        signed=[(i,str(i),"en",16000,"a"*64) for i in range(9)]
        rows=[dict(index=i,request_id=rid,language=lang,samples=n,pcm_sha256=pin,ok=True,eos=True,error=None,text="ok")
              for i,rid,lang,n,pin in signed]
        def verify(digest=None,**changes):
            av.save(folder/"summary.json",dict(summary,**changes))
            (folder/"outputs/000.jsonl").write_text("\n".join(map(json.dumps,rows)))
            return av.confirm_batch(folder,ID,"npu-dft",None,signed,short_window=True,short_profile_sha256=digest)
        self.assertEqual(verify()["physical_widths"],sizes)
        with self.assertRaises(av.Problem):
            verify("c"*64)
        plan.update(self.short_plan("c"*64))
        av.save(folder/"metadata.json",dict(model=ID,execution_plan=plan))
        self.assertEqual(verify("c"*64)["short_profile_sha256"],"c"*64)
        for mismatch in (None,"d"*64):
            with self.assertRaises(av.Problem):
                verify(mismatch)
        plan.update(self.short_plan())
        av.save(folder/"metadata.json",dict(model=ID,execution_plan=plan))
        for change in (dict(physical_widths={"8":2}),dict(orders=[dict(order,no_eos=1)]),
                       dict(execution_plan=dict(plan,eos_interval=1)),
                       dict(decoder_work=dict(summary["decoder_work"],row_steps=40)),
                       dict(frontend=dict(summary["frontend"],computed_frames=3000*9))):
            with self.assertRaises(av.Problem):
                verify(**change)
        rows[-1]["eos"]=False
        with self.assertRaises(av.Problem):
            verify()

    def test_repeat_orders_pins_one_manifest_in_one_process(self):
        model,manifest=self.short_fixture()
        with wave.open(str(self.base/"one.wav"),"wb") as sink:
            sink.setparams((1,2,16000,0,"NONE","NONE"))
            sink.writeframes(bytes(32000))
        manifest.write_text(json.dumps(dict(request_id="one",language="pcm",path="one.wav")))
        for n,extra in ((1,[]),(2,["--repeat-orders","2"]),(5,["--repeat-orders","5","--short-window"])):
            args=av.parser().parse_args(["batch","--registered",str(model),"--manifest",str(manifest),*extra])
            folder=av.fresh(self.home/"runs","batch")
            with patch.object(av,"command") as launch,patch.object(av,"confirm_batch") as verify:
                av.batch(args,self.root,{},folder,model)
                launch.assert_called_once()
                flags=launch.call_args.args[-1]
                self.assertEqual([flags[i+1] for i,k in enumerate(flags) if k=="--manifest"],
                                 [folder/"pinned.jsonl"]*n)
                self.assertEqual(verify.call_args.kwargs["repeat_orders"],n)
        for value in ("0","6"):
            self.assertIn("repeat-orders",self.shell("batch","--demo","--manifest",manifest,
                          "--repeat-orders",value,ok=False))

    def test_repeat_short_reconciles_every_tail_and_output(self):
        folder=self.base/"repeated"
        outputs=folder/"outputs"
        outputs.mkdir(parents=True)
        signed=[(i,str(i),"en",n,"a"*64) for i,n in enumerate((16000,48000,32000))]
        rows=[dict(index=i,request_id=rid,language=code,samples=n,pcm_sha256=pin,ok=True,eos=True,
                   error=None,text="ok" if i else "",tokens=[i] if i else []) for i,rid,code,n,pin in signed]
        plan=dict(model_id=ID,device="910B3",engine="eager",batch_request=2,batch_size=2,**self.short_plan())
        av.save(folder/"metadata.json",dict(model=ID,execution_plan=plan))
        sizes={"2":2,"1":2}
        summary=dict(model=ID,engine="eager",execution_plan=plan,stopped_cleanly=True,calls=6,orders=[],
                     start_ns=1,ready_ns=4,exit_ns=52,physical_widths=sizes,plain_eager=True,
                     frontend=dict(mode="npu-dft",rows=6,compact_rows=6,prepared_rows=0,computed_frames=448*6),
                     encoder_work=dict(mode="short-graph",physical_rows=6,format_request="allow_internal_format=False",
                                       batches=sizes,graph=dict(replays=sizes)),
                     fixed_decoder=dict(mode="vector-graph",failed=False,
                                        slots={k:dict(live=dict(prefix_replays=v,replays=3*v)) for k,v in sizes.items()}),
                     decoder_work=dict(interval=4,rows=6,batches=4,decoder_steps=16,row_steps=24,host_eos_checks=4))
        for i,b in enumerate((5,30)):
            order=dict(number=i,depth=2,policy="duration",all_complete=True,count=3,failed=0,no_eos=0,
                       sample_count=96000,success_samples=96000,empty=1,tokens=2,begin=b,scheduled=b+1,
                       last_received=b+12,finish=b+14,elapsed_s=14/1e9)
            if not i:
                order["cold_s"]=(b+14-summary["start_ns"])/1e9
            summary["orders"].append(order)
            trace=dict(summary=order,fields=["index","submit","accepted","start","end","collect","code"],
                       rows=[[1,b+2,b+4,b+4,b+5,b+6,200],[2,b+3,b+4,b+4,b+5,b+7,200],
                             [0,b+8,b+9,b+9,b+10,b+11,200]])
            av.save(outputs/f"{i:03d}.trace.json",trace)
            (outputs/f"{i:03d}.jsonl").write_text("\n".join(map(json.dumps,rows))+"\n")
        av.save(folder/"summary.json",summary)
        def confirm():
            return av.confirm_batch(folder,ID,"npu-dft",None,signed,short_window=True,short_batch_size=2,
                                    repeat_orders=2)
        result=confirm()
        self.assertEqual((result["calls"],result["count"],result["physical_widths"]),(6,3,sizes))
        self.assertEqual(result["output_sha256"],av.sha(outputs/"001.jsonl"))
        wrong=dict(summary,physical_widths={"2":3})
        for item in (wrong,dict(summary,orders=[summary["orders"][0],dict(order,failed=1)])):
            av.save(folder/"summary.json",item)
            with self.assertRaises(av.Problem):
                confirm()
        av.save(folder/"summary.json",summary)
        bad=trace["rows"][-1]
        av.save(outputs/"001.trace.json",dict(trace,rows=trace["rows"][:-1]+[[*bad[:2],b+4,*bad[3:]]]))
        with self.assertRaises(av.Problem):
            confirm()
        av.save(outputs/"001.trace.json",trace)
        for change in (dict(text="drift"),dict(tokens=[4]),dict(pcm_sha256="b"*64),dict(eos=False)):
            changed=[rows[0],dict(rows[1],**change),rows[2]]
            (outputs/"001.jsonl").write_text("\n".join(map(json.dumps,changed))+"\n")
            with self.assertRaisesRegex(av.Problem,"首单"):
                confirm()

    def test_batch_freezes_original_pcm_with_no_path_ambiguity(self):
        import hashlib
        app=ROOT/"app" if (ROOT/"app/offline/ingest.py").is_file() else ROOT
        audio=self.base/"audio with spaces.wav"
        pcm=b"\x03\x00"*3200
        with wave.open(str(audio),"wb") as f:
            f.setparams((1,2,16000,0,"NONE","NONE"))
            f.writeframes(pcm)
        pin=hashlib.sha256(pcm).hexdigest()
        item=dict(request_id="a",language="en",path=audio.name,pcm_sha256=pin.upper())
        src=self.base/"order.jsonl"
        out=self.home/"pinned.jsonl"
        src.write_text(json.dumps(item))
        self.assertEqual(av.bind_order(app,src,out),[(0,"a","en",3200,pin)])
        self.assertEqual(json.loads(out.read_text()),dict(item,path=str(audio),pcm_sha256=pin))
        for i,data in enumerate(("",json.dumps(item)+"\n"+json.dumps(item),
                                 json.dumps(dict(item,pcm_sha256="0"*64)),
                                 '{"path":"a","path":"b","language":"en","request_id":"a"}')):
            src.write_text(data)
            with self.subTest(i=i),self.assertRaises(av.Problem):
                av.bind_order(app,src,self.home/f"bad-{i}")

    def test_batch_complete_order_readback_fails_closed(self):
        folder=self.base/"run"
        (folder/"outputs").mkdir(parents=True)
        path=folder/"outputs/000.jsonl"
        order=dict(all_complete=True,failed=0,no_eos=0,count=1,sample_count=16000,success_samples=16000)
        plan=dict(batch_size=16,eager_frontend="npu-dft",device="910B3",model_id=ID)
        summary=dict(model=ID,engine="eager",execution_plan=plan,orders=[order],stopped_cleanly=True,calls=1)
        row=dict(ok=True,eos=True,error=None,samples=16000,text="test",index=0,
                 request_id="item",language="en",pcm_sha256="9"*64)
        av.save(folder/"metadata.json",dict(cache_key="a"*64))
        av.save(folder/"summary.json",summary)
        path.write_text(json.dumps(row)+"\n")
        selected=dict(cache_key="a"*64,batch_size="16")
        def check():
            return av.confirm_batch(folder,ID,"npu-dft",selected,[(0,"item","en",16000,"9"*64)])
        self.assertEqual(check()["count"],1)
        self.assertNotIn("text",check())
        for changes in (dict(ok=False),dict(eos=False),dict(samples=1),dict(index=1),dict(error="bad"),
                        dict(request_id="other"),dict(language="zh"),dict(pcm_sha256="4"*64)):
            path.write_text(json.dumps(dict(row,**changes))+"\n")
            with self.subTest(changes=changes),self.assertRaises(av.Problem):
                check()
        path.write_text(json.dumps(row)+"\n")
        for changes in (dict(model="wrong"),dict(calls=2),dict(stopped_cleanly=False),
                        dict(execution_plan=dict(plan,device="cpu")),dict(orders=[dict(order,no_eos=1)])):
            av.save(folder/"summary.json",dict(summary,**changes))
            with self.subTest(changes=changes),self.assertRaises(av.Problem):
                check()
        av.save(folder/"summary.json",summary)
        av.save(folder/"metadata.json",dict(cache_key="f"*64))
        with self.assertRaises(av.Problem):
            check()

    def test_stream_example_replaces_previews_and_keeps_text_opt_in(self):
        import contextlib
        import importlib.machinery
        import io
        import runpy
        from types import SimpleNamespace as Object

        class Row:
            words=()

            def __init__(self,i):
                self.id=i
                self.start=i/10
                self.end=(i+1)/10

            @property
            def text(self):
                if not show:
                    raise AssertionError("unrequested text")
                return str(self.id)

        class Driver:
            device="npu"
            max_length=448
            preview_rounds=4
            preview_exhaustions=1

            def __init__(self,*args,**kw):
                self.i=0

            def __enter__(self):
                return self

            def __exit__(self,*args):
                pass

            def stream(self,**kw):
                assert ("preview_interval" in kw)==preview
                if preview:
                    assert kw["first_preview_interval"]==1.2 and kw["max_preview_tokens"]==48
                return self

            def feed(self,chunk,*,start_sample):
                assert len(chunk)==1600 and start_sample==self.i*1600
                self.i+=1
                pending=([11],[11],[12],[13],[])[self.i-1]
                return Object(samples=self.i*1600,final=False,committed=(Row(1),) if self.i==4 else (),
                              preview=[Row(k) for k in pending] if preview else ())

            def flush(self,*,end_sample):
                assert end_sample==8000
                return Object(samples=end_sample,final=True,committed=(Row(2),),preview=())

        spec=importlib.machinery.ModuleSpec("faster_whisper",None,origin=str(self.base/"faster_whisper/__init__.py"))
        fw=Object(__version__="0+ascendvox",__spec__=spec,WhisperModel=Driver,
                  iter_audio=lambda *args,**kw:[[0]*1600]*5)
        cli=runpy.run_path(str(ROOT/"examples/stream_once.py"))["main"]
        for show in (True,False):
            for preview in (True,False):
                argv=["test","--registered","x","--expect-id",ID,"--audio","wave","--language","en","--device","npu"]
                argv+=(["--preview"] if preview else [])+(["--show-text"] if show else [])
                out=io.StringIO()
                with patch.dict(sys.modules,{"faster_whisper":fw}),patch.dict(os.environ,PYTHONPATH=str(self.base)), \
                     patch.object(sys,"argv",argv),contextlib.redirect_stdout(out):
                    cli()
                events=[json.loads(x) for x in out.getvalue().splitlines()]
                summary=events.pop()
                self.assertEqual(summary["segments"],2)
                self.assertEqual(summary["samples"],8000)
                self.assertEqual(bool(events),show)
                if show:
                    self.assertEqual([s["id"] for e in events for s in e["append"]],[1,2])
                    self.assertEqual([e["replace_preview"] for e in events],
                                     [["11"],["12"],["13"],[],[]] if preview else [[],[]])
                    self.assertTrue(events[-1]["final"])

    def test_early_delivery_checks_mode_and_rejects_wrong_owner(self):
        for flags in ([],["--short-window"],["--batch-size","4"]):
            args=av.parser().parse_args(["up","--demo","--early-eos","dispatch",*flags])
            with patch.object(av,"available",side_effect=AssertionError("device")),self.assertRaisesRegex(av.Problem,"early-eos"):
                av.dispatch(args,self.home,self.info,self.base)
        args=av.parser().parse_args(["up","--demo","--short-window","--batch-size","4","--early-eos","shadow"])
        plan=dict(online_warmup="silence_all_widths_v1",**self.short_plan())
        r=dict(ports=[10001,10002],batch_size=4,queue_capacity=48,batch_wait_ms=0,execution_plan=plan)
        with self.assertRaises(av.Problem):
            av.confirm_launch(args,r)
        p=dict(r,execution_plan=dict(plan,early_eos="shadow"))
        av.confirm_launch(args,p)
        self.assertEqual(av.group_info([("a",p)])["early_eos"],"shadow")
        with self.assertRaises(av.Problem):
            av.group_info([("a",p),("b",r)])

    def test_preview_priority_bound_to_both_owners(self):
        args=av.parser().parse_args(["up","--demo","--short-window","--batch-size","4",
                                     "--batch-wait-ms","1","--preview-boost-ms","24"])
        plan=dict(online_warmup="silence_all_widths_v1",**self.short_plan())
        r=dict(ports=[10805,10806],batch_size=4,queue_capacity=48,batch_wait_ms=1,execution_plan=plan)
        with self.assertRaises(av.Problem):
            av.confirm_launch(args,r)
        p=dict(r,execution_plan=dict(plan,preview_boost_ms=24))
        av.confirm_launch(args,p)
        self.assertEqual(av.group_info([("a",p)])["preview_boost_ms"],24)
        with self.assertRaises(av.Problem):
            av.group_info([("a",p),("b",r)])

    def test_short_server_checks_live_plan_and_duration(self):
        args=av.parser().parse_args(["up","--demo","--short-window","--batch-size","4","--batch-wait-ms","1"])
        plan=dict(online_warmup="silence_all_widths_v1",**self.short_plan())
        ready=dict(ports=[10805,10806],batch_size=4,queue_capacity=48,batch_wait_ms=1,
                   execution_plan=plan,languages=["en"])
        av.confirm_launch(args,ready)
        with self.assertRaises(av.Problem):
            av.confirm_launch(args,dict(ready,execution_plan=dict(plan,short_window={})))
        wav=self.base/"long.wav"
        with wave.open(str(wav),"wb") as fp:
            fp.setparams((1,2,16000,0,"NONE","NONE"))
            fp.writeframes(bytes(2*64001))
        with patch.object(av,"verify_owner",return_value=(self.base,ready)),self.assertRaisesRegex(av.Problem,"1–4"):
            av.from_listener(self.home,{"short_window":True},wav,"en",0)

    def test_start_confirms_layout_warmup_and_bound_ports(self):
        args=av.parser().parse_args(["up","--demo","--fast","--ports","10805","10806"])
        plan=dict(online_warmup="silence_all_widths_v1",encoder_trial=dict(mode="fused-nd"),
                  decoder_trial=dict(mode="prefill-graph"),eos_interval=4,eager_frontend="npu-dft",
                  encoder_attention="torch_npu.npu_fused_infer_attention_score")
        ready=dict(ports=[10805,10806],batch_size=args.batch_size,queue_capacity=args.queue_capacity,
                   batch_wait_ms=args.batch_wait_ms,execution_plan=plan)
        av.confirm_launch(args,ready)
        with self.assertRaises(av.Problem):
            av.confirm_launch(args,dict(ready,ports=[10806,10805]))
        args.ports=[0,0]
        av.confirm_launch(args,ready)
        for ports in ([0,0],[10805,10805],[10805],[True,10806],[10805,65536]):
            with self.subTest(ports=ports),self.assertRaises(av.Problem):
                av.confirm_launch(args,dict(ready,ports=ports))
        for field,value in (("encoder_trial",dict(mode="fused")),("online_warmup",True),
                            ("eos_interval",1),("decoder_trial",dict(mode="step-graph"))):
            with self.subTest(field=field),self.assertRaises(av.Problem):
                av.confirm_launch(args,dict(ready,execution_plan=dict(plan,**{field:value})))

    def test_exec_retains_operation_lock_for_entire_command(self):
        script=self.base/"try lock.py"
        (self.base/"app").mkdir()
        (self.base/"app/faster_whisper.py").write_text("sdk = 37")
        (self.base/"faster_whisper.py").write_text("raise RuntimeError('unexpected shadow')")
        script.write_text("import sys,os,fcntl\nfrom pathlib import Path\n"
                          "import faster_whisper as sdk\nassert sdk.sdk==37 and sys.flags.safe_path\n"
                          "f=(Path(sys.argv[1])/'control.lock').open('rb')\n"
                          "try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)\n"
                          "except BlockingIOError: sys.exit(0)\n"
                          "sys.exit(7)\n")
        python=self.base/"python/bin"
        python.mkdir(parents=True)
        (python/"python").symlink_to(sys.executable)
        source=f"""import sys,os
from pathlib import Path
sys.path.insert(0,{str(SOURCE)!r})
import avctl as av
home=Path({str(self.home)!r})
base=Path({str(self.base)!r})
av.available=lambda:1
av.installation=lambda *args:(base,os.environ.copy())
with av.lock(home) as fd:
 av.dispatch(av.parser().parse_args(["python","--",{str(script)!r},str(home)]),home,dict(),base,fd)
"""
        child=subprocess.run([sys.executable,"-IBS","-c",source],capture_output=True,timeout=12)
        self.assertEqual(child.returncode,0,child.stderr)
        with av.lock(self.home):
            pass

    def test_invalid_wav_rejected_before_upload(self):
        p=self.base/"speech.wav"
        with wave.open(str(p),"wb") as stream:
            stream.setparams((1,2,8000,0,"NONE","NONE"))
            stream.writeframes(b"\0\0"*8000)
        live,item,ready=self.owned()
        with patch.object(av,"verify_owner",return_value=(live,ready)),\
             patch.object(av.http.client,"HTTPConnection",side_effect=AssertionError("network")),\
             self.assertRaises(av.Problem):
            av.from_listener(self.home,item,p,"en",1)


if __name__=="__main__":
    unittest.main()
