"""Small, data-only checks for the offline kit. No installed packages or network."""
import hashlib
import json
import io
from contextlib import redirect_stdout
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"tools"))
from deployment.field import probe, run, demo
import build_field_kit as build
import build_field_notebook as nb


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Field(unittest.TestCase):
    def test_reject_path_escape_before_writing(self):
        for invalid in ("", "/host/file", "../bad","./bad", "a/../b", "a//b", "D:/file", "a\\b"):
            with self.subTest(invalid=invalid),self.assertRaisesRegex(ValueError,"unsafe member"):
                run.safe(invalid)

    def test_reject_substitution_extras_or_missing_application(self):
        files = {"app/SHA256SUMS":b"manifest","app/asr.py":b"pass\n"}
        pins = json.dumps({n:digest(b) for n,b in files.items()}).encode()
        for fault in ("none","missing","extra","changed","pins"):
            with self.subTest(fault=fault),tempfile.TemporaryDirectory() as td:
                out=Path(td)
                z=out/"fixture.pyz"
                with zipfile.ZipFile(z,"x") as archive:
                    archive.writestr("manifest.json",b"{}" if fault=="pins" else pins)
                    archive.writestr("__main__.py",b"pass")
                    for name,data in files.items():
                        if fault=="missing" and name.endswith(".py"):
                            continue
                        archive.writestr(name,b"substitute" if fault=="changed" else data)
                    if fault=="extra":
                        archive.writestr("untrusted","exec")
                with patch.object(run,"PIN",digest(pins)),patch.object(run,"RUNTIME",digest(b"manifest")):
                    if fault=="none":
                        self.assertFalse(run.unpack(z,out))
                        self.assertEqual((out/"app/asr.py").read_bytes(),b"pass\n")
                        with self.assertRaises(FileExistsError):
                            run.unpack(z,out)
                    else:
                        with self.assertRaises(ValueError):
                            run.unpack(z,out)

    def test_validation_shares_application_and_checks_the_unpacked_inventory(self):
        import build_validation as validation
        from accept_whisper import check_bundle
        data={"app/SHA256SUMS":b"inventory","app/asr.py":b"code",
              "tools/accept_whisper.py":b"pass","tools/whisper_bench.py":b"pass",
              "tools/whisper_eval/paired_quality.py":b"pass"}
        files={k:digest(v) for k,v in data.items() if k.startswith("app/")}
        with tempfile.TemporaryDirectory() as td,patch.object(validation,"collect",return_value=data):
            root=Path(td)
            received={}
            build.add_validation(received.__setitem__,files,root)
            self.assertFalse(any(k.startswith("validation/app/") for k in received))
            with self.assertRaisesRegex(ValueError,"application differ"):
                build.add_validation(self.fail,dict(files,unexpected="no",**{"app/extra":digest(b"")}),root)
            for name,blob in {**received,**{"validation/"+k:v for k,v in data.items() if k.startswith("app/")}}.items():
                dest=root/name
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_bytes(blob)
            self.assertEqual(check_bundle(root/"validation"),digest(received["validation/SHA256SUMS"]))
            (root/"validation/app/asr.py").write_bytes(b"modified")
            with self.assertRaises(ValueError):
                check_bundle(root/"validation")

    def test_accept_rejects_application_overrides_and_preserves_nonzero_verdict(self):
        from contextlib import redirect_stderr
        with redirect_stderr(io.StringIO()), patch.object(run,"unpack") as unpack:
            for flags in (["--app","/path"],["--app=/path"]):
                with self.assertRaises(SystemExit):
                    run.accept(flags)
            unpack.assert_not_called()
        def fixture(archive,root):
            (root/"app").mkdir()
            (root/"app/item").write_bytes(b"ok")
            (root/"validation/tools").mkdir(parents=True)
            (root/"validation/tools/accept_whisper.py").write_bytes(b"pass")
            return False
        def child(command,*,env,stdin):
            self.assertEqual(command[1],"-IBu")
            self.assertEqual((command[2].parents[1]/"app/item").read_bytes(),b"ok")
            self.assertNotIn("PYTHONPATH",env)
            self.assertNotIn("PYTHONHOME",env)
            self.assertNotIn("ASCENDVOX_CPU_ONLY",env)
            self.assertEqual(command[3:],["--device","910B3","--strict"])
            return subprocess.CompletedProcess(command,2)
        with patch.object(sys,"argv",[__file__]),patch.object(run,"unpack",side_effect=fixture), \
                patch.dict(os.environ,{"PYTHONPATH":"/stale","PYTHONHOME":"bad","ASCENDVOX_CPU_ONLY":"1"}), \
                patch.object(run.subprocess,"run",side_effect=child):
            self.assertEqual(run.main(["accept","--device","910B3","--strict"]),2)

    def test_arm_validation_uses_private_site_and_only_named_toolkit_directories(self):
        def build_private(folder):
            (folder/"lib/python3.11/site-packages").mkdir(parents=True)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td).resolve()
            site=root/"opt/whisper/site"
            (site/"_ascend").mkdir(parents=True)
            home=root/"CANN"
            folders=[home/"python/site-packages",home/"opp/built-in/op_impl/ai_core/tbe"]
            for p in folders:
                p.mkdir(parents=True)
            env={"PYTHONPATH":"/foreign","ASCEND_HOME_PATH":str(home),"LD_LIBRARY_PATH":"/driver"}
            with patch.object(run.platform,"machine",return_value="aarch64"), \
                    patch.object(run.sys,"version_info",(3,11,14)),patch.object(run.sys,"platform","linux"), \
                    patch.object(run,"unpack_site",return_value=site), \
                    patch("venv.EnvBuilder.create",side_effect=build_private):
                with self.assertRaisesRegex(ValueError,"initialize CANN"):
                    run.acceptance_python(root,"910B3",{})
                self.assertEqual(run.acceptance_python(root,"910B3",env),root/"python/bin/python")
                private=root/"python/lib/python3.11/site-packages/ascendvox.pth"
                self.assertEqual(private.read_text().splitlines(),list(map(str,[site,site/"_ascend",*folders])))
                self.assertNotIn("PYTHONPATH",env)
                self.assertTrue(env["LD_LIBRARY_PATH"].endswith(":/driver"))
                with self.assertRaisesRegex(ValueError,"unsupported runtime"):
                    with patch.object(run,"unpack_site",return_value=site/"bad\nimport anything"):
                        run.acceptance_python(root,"cpu",{})

    def test_probe_limits_the_exported_environment(self):
        sample = subprocess.CompletedProcess([],0,stdout=b"Ascend910B3 device serial SHOULD-STAY-PRIVATE\n")
        with patch.dict(os.environ,{"API_KEY":"SHOULD-STAY-PRIVATE"}),\
                patch.object(probe.shutil,"which",return_value="/private/path"),\
                patch.object(probe.subprocess,"run",return_value=sample),\
                patch.object(probe,"version",return_value=None):
            data = probe.probe()
        self.assertEqual(data["cards"],["910B3"])
        self.assertEqual(data["status"],"missing_torch_npu_stack")
        self.assertNotIn("SHOULD-STAY-PRIVATE",json.dumps(data))
        self.assertNotIn("/private",json.dumps(data))

    def test_no_false_success_on_timeout_crash_or_missing_proof(self):
        for outcome,expected in ((subprocess.TimeoutExpired([],30),"timeout"),
                (subprocess.CompletedProcess([],1,stdout=b"RESULT {}"),"device_probe_failed"),
                (subprocess.CompletedProcess([],0,stdout=b"trace"),"device_probe_failed")):
            inventory=dict(packages={"torch":"2.9","torch-npu":"2.9"})
            with patch.object(probe,"inventory",return_value=inventory),\
                    patch.object(probe.subprocess,"run",side_effect=[outcome]):
                self.assertEqual(probe.probe()["status"],expected)

    def test_probe_rejects_incomplete_or_unexpected_success_details(self):
        good=dict(status="pass",device_count=1,fp16_matmul=True,card="910B3",memory_mib=4096)
        for result in (good,dict(status="pass"),dict(good,fp16_matmul=1),dict(good,device_count=True),
                       dict(good,device_count=2),dict(good,details="not exported"),[]):
            run_result=subprocess.CompletedProcess([],0,stdout=b"RESULT "+json.dumps(result).encode()+b"\n")
            with self.subTest(result=result),patch.object(probe,"inventory",return_value=dict(
                    packages={"torch":"2.9","torch-npu":"2.9"})),patch.object(
                    probe.subprocess,"run",return_value=run_result):
                report=probe.probe()
                self.assertEqual(report["status"],"pass" if result is good else "device_probe_failed")
                self.assertNotIn("details",report)

    def test_reject_existing_output_and_partial_input(self):
        with tempfile.TemporaryDirectory() as path:
            with self.assertRaises(FileExistsError):
                run.main(["--output",path])
            with patch.object(sys,"stderr"),self.assertRaises(SystemExit):
                run.main(["--model",path])
            for args in (["--batch-size","0"],["--batch-size","21"],["--check","--batch-size","2"]):
                with patch.object(sys,"stderr"),self.assertRaises(SystemExit):
                    run.main(args)

    def test_demo_never_packages_user_files(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            pins={}
            for name in ("model.bin","config.json","tokenizer.json","vocabulary.txt"):
                (root/name).write_bytes(b"sample")
                pins[name]=dict(bytes=6,sha256=digest(b"sample"))
            entry=dict(files=pins,license="mit",revision="3"*40)
            lock=dict(models={build.DEMO_REPO:entry})
            def construct():
                out={}
                with patch.object(build,"speech",return_value=(b"synthetic","a"*64,16000)):
                    build.add_demo(out.__setitem__,root,lock)
                return out
            out=construct()
            self.assertEqual(len(out["demo/order.jsonl"].splitlines()),4)
            self.assertEqual(json.loads(out["demo/source.json"])["repo"],build.DEMO_REPO)
            (root/"private").touch()
            with self.assertRaises(ValueError):construct()
            (root/"private").unlink()
            (root/"model.bin").write_bytes(b"spoof!")
            with self.assertRaises(ValueError):construct()
            (root/"model.bin").unlink()
            (root/"model.bin").symlink_to(root/"config.json")
            with self.assertRaises(ValueError):construct()
            with self.assertRaises(ValueError):build.speech("slt","unreviewed")

    def test_diagnostic_counts_do_not_export_text(self):
        references=[dict(reference="same example",request_id=f"demo-{i}",samples=16000,
                         pcm_sha256=digest(bytes([i]))) for i in range(4)]
        rows=[dict(ref,language="en",ok=True,eos=True,text="same example") for ref in references]
        def score():
            return demo.score(dict(speech="flite",references=references),rows,str.split,
                              lambda left,right: int(left!=right))
        result=score()
        self.assertTrue(result["passed"])
        self.assertNotIn("example",json.dumps(result))
        rows[0]["text"]="different"
        rows[1]["text"]="different"
        self.assertFalse(score()["passed"])
        for bad in (dict(samples=5),dict(text=" "),dict(eos=False),dict(pcm_sha256="f"*64),
                    dict(request_id="demo-0"),dict(language="de")):
            original=rows[-1]
            rows[-1]=dict(original,**bad)
            with self.assertRaises(ValueError):score()
            rows[-1]=original
        rows.pop()
        with self.assertRaises(ValueError):score()

    def test_notebook_hashes_local_kit_before_running(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"local.pyz"
            pins=json.dumps({"app/SHA256SUMS":digest(b"files")}).encode()
            with zipfile.ZipFile(path,"x") as z:
                z.writestr("manifest.json",pins)
                z.writestr("__main__.py","PIN="+repr(digest(pins)))
                z.writestr("app/SHA256SUMS",b"files")
            record=nb.inspect(path,False)
            self.assertEqual(record,["local.pyz",digest(path.read_bytes())])
            with self.assertRaises(ValueError):nb.inspect(path,True)
            document=nb.notebook(dict(host=record),"910B3")
            self.assertEqual(document["cells"][1]["outputs"],[])
            code="".join(document["cells"][1]["source"])
            self.assertNotIn("://",code)
            scope={}
            with patch.object(subprocess,"Popen",side_effect=AssertionError),redirect_stdout(io.StringIO()):
                exec(compile(code,"<field-notebook>","exec"),scope)
                scope["verify_file"](path,record[1])
                path.write_bytes(b"changed")
                with self.assertRaises(ValueError):scope["verify_file"](path,record[1])


if __name__=="__main__":
    unittest.main(verbosity=2)
