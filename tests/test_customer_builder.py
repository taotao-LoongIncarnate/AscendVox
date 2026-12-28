"""Byte-level tests for the two offline distribution archives."""
import hashlib
import io
import json
import os
import subprocess
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import build_customer as build
from regional_score import score


class Distribution(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name).resolve()

    def test_deterministic_and_read_back_with_standard_tar(self):
        external=self.root/"image"
        external.write_bytes(b"binary payload\0"*22000)
        inputs={"start.sh":b"echo valid","docker/image.tar":external,"docs/README.md":"手册".encode()}
        a,b=self.root/"a.tar",self.root/"b.tar"
        one=build.archive(a,"DirectKit",inputs)
        two=build.archive(b,"DirectKit",dict(reversed(list(inputs.items()))))
        self.assertEqual(a.read_bytes(),b.read_bytes())
        self.assertEqual(one,two)
        self.assertEqual(one["bytes"],a.stat().st_size)
        with tarfile.open(a) as reader:
            manifest=reader.extractfile("DirectKit/SHA256SUMS").read()
            self.assertEqual(one["inventory_sha256"],hashlib.sha256(manifest).hexdigest())
            self.assertEqual(reader.getmember("DirectKit/start.sh").mode,0o755)
            self.assertEqual(reader.getmember("DirectKit/docker/image.tar").mode,0o644)
            self.assertEqual(reader.extractfile("DirectKit/docker/image.tar").read(),external.read_bytes())
        with self.assertRaises(FileExistsError):
            build.archive(a,"DirectKit",inputs)

    def test_bad_member_or_link(self):
        for name in ("","..","/abs","./x","x/../y","a//b","x y","a\\b","bad\n","../../outside","SHA256SUMS"):
            with self.subTest(name=name),self.assertRaises(ValueError):
                build.listing({name:b"payload"})
        p=self.root/"file"
        p.write_bytes(b"x")
        (self.root/"link").symlink_to(p)
        with self.assertRaises(ValueError):
            build.listing({"file":self.root/"link"})

    def test_archive_under_a_different_root_or_tampered_data_fails(self):
        payload={"code":b"expected"}
        f=self.root/"in.tar"
        item=build.archive(f,"DockerKit",payload)
        expected,_=build.listing(payload)
        expected["SHA256SUMS"]=item["inventory_sha256"]
        with self.assertRaises(ValueError):
            build.readback(f,"DirectKit",expected)
        data=f.read_bytes()
        self.assertEqual(data.count(b"expected"),1)
        f.write_bytes(data.replace(b"expected",b"adjusted"))
        with self.assertRaises(ValueError):
            build.readback(f,"DockerKit",expected)

    def test_duplicate_names_modes_and_missing_items_rejected(self):
        for inputs,mode in ((["item","item"],0o644),(["item"],0o777),([],0o644)):
            f=self.root/"bad.tar"
            with tarfile.open(f,"w") as a:
                for key in inputs:
                    row=tarfile.TarInfo("DirectKit/"+key)
                    row.size=1
                    row.mode=mode
                    a.addfile(row,io.BytesIO(b"x"))
            with self.subTest(inputs=inputs,mode=mode),self.assertRaises(ValueError):
                build.readback(f,"DirectKit",{"item":hashlib.sha256(b"x").hexdigest()})

    def test_field_receipts_use_exactly_the_standalone_tools(self):
        for problem in ("","missing","different","unlisted"):
            files={"app/SHA256SUMS":b"inventory","app/service_health.py":b"probe",
                   "tools/accept_whisper.py":b"offline","tools/check_online_release.py":b"online"}
            kit=self.root/(problem+".pyz")
            contents={k if k.startswith("app/") else "validation/"+k:v for k,v in files.items()}
            contents.update({"validation/SHA256SUMS":build.build_validation.inventory(files),
                             "dependencies.tar.gz":b"layer","demo/source.json":b"{}",
                             "demo/model/model.bin":b"fixture"})
            if problem=="missing":
                del contents["demo/model/model.bin"]
            if problem=="different":
                contents["validation/tools/check_online_release.py"]=b"extra"
            with zipfile.ZipFile(kit,"x") as out:
                for name,value in contents.items():
                    out.writestr(name,value)
                out.writestr("manifest.json",json.dumps(build.listing(contents)[0]))
                out.writestr("__main__.py",b"raise RuntimeError")
                if problem=="unlisted":
                    out.writestr("unwanted",b"private")
            if problem:
                with self.subTest(problem=problem),self.assertRaises(ValueError):
                    build.check_field(kit,files)
            else:
                build.check_field(kit,files)

    def test_customer_manuals_resolve_links_without_checkout(self):
        files=build.documents()
        self.assertIn("deployment/image/cann-arm64.json",files)
        self.assertIn("deployment/nvidia/price-template.json",files)
        self.assertIn(b"](whisper-import.md)",files["docs/customer-direct.md"])
        text=b"[app](../tools/x.py) [p](field.md#foo) [h](#bar) [upstream](https://example.org)"
        actual=build.local_manual("docs/d.md",text,files)
        self.assertIn(b"`tools/x.py`",actual)
        self.assertNotIn(b"](../tools/",actual)
        self.assertTrue(actual.endswith(text[text.index(b"[p]"):]))
        with self.assertRaises(ValueError):
            build.local_manual("README.md",b"[outside](../other)",files)

    def test_single_launcher_reuses_both_kits_and_preserves_arguments_and_stdin(self):
        script=self.root/"ascendvox.sh"
        entry=b'read -r word\necho "$1|$2|$word|$ASCENDVOX_RELEASE_SHA256"\n'
        pins={}
        for name,files in (("DirectKit",{"start.sh":entry,"avctl.py":b""}),("DockerKit",{"docker.sh":entry})):
            pins[name]=build.archive(self.root/(name+".tar"),name,files)
        script.write_bytes(build.launcher("v1",pins))
        home=self.root/"installation root"
        for kind in build.KITS:
            cmd=["bash",str(script),kind[:-3].lower(),"batch","a file"]
            env=dict(PATH=os.environ["PATH"],ASCENDVOX_KIT_HOME=str(home),ASCENDVOX_PYTHON=sys.executable)
            for trial in range(2):
                with self.subTest(kind=kind,trial=trial):
                    r=subprocess.run(cmd,env=env,input=b"audio\n",capture_output=True)
                    self.assertEqual(r.returncode,0,r.stderr)
                    self.assertEqual(r.stdout.decode().strip(),"batch|a file|audio|"+pins[kind]["inventory_sha256"])
                if not trial:
                    (self.root/(kind+".tar")).unlink()
            (home/"v1"/kind/("start.sh" if kind=="DirectKit" else "docker.sh")).write_bytes(b"exit 0")
            self.assertEqual(subprocess.run(cmd,env=env,capture_output=True).returncode,2)

    def test_regional_score_preserves_marks_and_counts_missing_and_failed_rows(self):
        refs=self.root/"refs.jsonl"
        out=self.root/"output.jsonl"
        refs.write_text("".join(json.dumps(dict(request_id=str(i),group=g,reference=r))+"\n"
                                for i,(g,r) in enumerate([("GH","Ɛ ô Ɔ"),("GH","ɛ"),("NG","ẹ̀ mi")])))
        out.write_text('{"request_id":"2","text":"ẹ̀ mi","eos":false}\n'
                       '{"request_id":"0","text":"ɛ o\u0302 ɔ"}\n')
        report=score(refs,out)
        gh,ng=(report["groups"][key] for key in ("GH","NG"))
        self.assertEqual((gh["missing"],gh["word_errors"],gh["words"],gh["character_errors"]),(1,1,4,1))
        self.assertEqual((ng["failed"],ng["word_errors"],ng["words"]),(1,2,2))

    def test_launcher_plan_routes_one_transcript_without_side_effects(self):
        """Run real Bash and both dispatch paths, replacing only the machine facts."""
        script=self.root/"ascendvox.sh"
        entry=b'printf "%s\\n" "$@"\n'
        pins={name:build.archive(self.root/(name+".tar"),name,files)
              for name,files in (("DirectKit",{"start.sh":entry,"avctl.py":b""}),("DockerKit",{"docker.sh":entry}))}
        data=build.launcher("v2",pins).decode()
        home=self.root/"private kits"
        sample=["/srv/local model","/tmp/a file","--language","en","--word-timestamps"]
        env=dict(PATH=os.environ["PATH"],ASCENDVOX_KIT_HOME=str(home),ASCENDVOX_PYTHON=sys.executable)
        def launch(*args):
            return subprocess.run(["bash",str(script),*args],env=env,capture_output=True,text=True)
        for cards,target in [(0,None),(1,"direct"),(2,"docker")]:
            mock=(f'    return recommendations(os.environ,found,{{m:item[3] for m,item in KIT.items()}},'
                  f'linux_arm=True, boards=[("910B3","OK")]*{cards},python=True,toolkit=True,'
                  'docker_python=True,docker_binary=True,driver=True)\n')
            script.write_text(data.replace("    boards=None\n",mock))
            result=launch("plan","--json")
            self.assertEqual(result.returncode,0,result.stderr)
            info=json.loads(result.stdout)
            self.assertEqual(info["suggested_mode"],target)
            self.assertFalse(info["idle_checked"] or info["inventory_verified"] or info["daemon_checked"])
            if cards<=1:
                self.assertFalse(home.exists())
            result=launch("transcribe",*sample)
            if target is None:
                self.assertEqual(result.returncode,2)
                self.assertFalse(home.exists())
            else:
                self.assertEqual(result.returncode,0,result.stderr)
                self.assertEqual(result.stdout.splitlines(),["transcribe"]+(["--model"] if cards==1 else [])+sample)
        self.assertEqual(launch("transcribe","relative","/absolute").returncode,2)
        self.assertEqual(launch("plan","unexpected").returncode,2)
        env["ASCENDVOX_RELEASE_SHA256"]=pins["DirectKit"]["inventory_sha256"]
        self.assertIsNone(json.loads(launch("plan","--json").stdout)["suggested_mode"])


    def test_smi_can_resolve_driver_in_a_fresh_shell(self):
        kit=self.root/"DirectKit.tar"
        entry=b'printf "%s" "${LD_LIBRARY_PATH:-empty}"\n'
        pins={"DirectKit":build.archive(kit,"DirectKit",{"start.sh":entry,"avctl.py":b""}),
              "DockerKit":build.archive(self.root/"DockerKit.tar","DockerKit",{"docker.sh":entry})}
        script=self.root/"ascendvox.sh"
        data=build.launcher("v3",pins).decode()
        script.write_text(data.replace('os.uname().machine=="aarch64"', 'True')
                             .replace('python=direct,toolkit=cann','python=True,toolkit=True'))
        smi=self.root/"npu-smi"
        smi.write_text('#!/bin/sh\n[ "$LD_LIBRARY_PATH" = "$EXPECTED" ] || exit 127\n'
                       'echo "| 7 910B3 | OK |"\n')
        smi.chmod(0o700)
        prefix="/usr/local/Ascend/driver/lib64"
        paths=f"{prefix}/common:{prefix}/driver:{prefix}"
        for prior in ("","/site/lib"):
            env=dict(PATH=str(self.root)+":"+os.environ["PATH"],ASCENDVOX_PYTHON=sys.executable,
                     ASCENDVOX_KIT_HOME=str(self.root/"private"),EXPECTED=paths+(":"+prior if prior else ""))
            if prior:
                env["LD_LIBRARY_PATH"]=prior
            cmd=["bash",str(script)]
            r=subprocess.check_output([*cmd,"plan","--json"],env=env)
            self.assertEqual(json.loads(r)["suggested_mode"],"direct")
            out=subprocess.check_output([*cmd,"transcribe","/model","/audio"],env=env,stderr=subprocess.PIPE)
            self.assertEqual(out.decode(),prior or "empty")

    def test_bad_revision(self):
        self.assertEqual(build.identify("2026.12.26-rc1","a"*40,"b"*40)["schema"],build.SCHEMA)
        for version,rev,tree in (("release","a"*7,"b"*40),("a/b","a"*40,"b"*40),("v1","a"*40,"Z"*40)):
            with self.assertRaises(ValueError):
                build.identify(version,rev,tree)


if __name__=="__main__":
    unittest.main()
