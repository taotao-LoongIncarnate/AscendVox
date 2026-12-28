"""Locked public names and publication safety. All protocol fixtures are in memory."""
import argparse
import contextlib
from hashlib import sha1, sha256
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock
import urllib.error
import urllib.request

cli = argparse.ArgumentParser(add_help=False)
cli.add_argument("--stage", type=Path, default=Path(__file__).resolve().parents[1])
flags, args = cli.parse_known_args()
sys.path.insert(0, str(flags.stage / "app"))
import av_paths
from models.whisper import sources as api

URL = "https://huggingface.co/openai/whisper-tiny/resolve/" + "a"*40 + "/config.json"
DATA = b"example data"


def pin(data):
    return {"sha256":sha256(data).hexdigest(), "bytes":len(data)}


class Response(io.BytesIO):
    def __init__(self, data=DATA, *, status=200, url=URL, **headers):
        super().__init__(data)
        self.status, self.url, self.headers = status, url, headers

    def geturl(self):
        return self.url


class Source(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dest = self.root / "model.bin"
        self.net = Mock()
        self.plan = dict(repo="Systran/faster-whisper-tiny",revision="3"*40,metadata_only=False,
                         bytes=len(DATA),files={"model.bin":pin(DATA)})
        self.enterContext(patch.dict(os.environ,{},clear=True))

    def test_protect_runtime_before_staging_or_download(self):
        from models.whisper import registry
        link = self.root / "alias"
        link.symlink_to(av_paths.APP, target_is_directory=True)
        with patch.object(api, "plan", return_value=self.plan), patch.object(api, "_fetch") as fetch:
            for root in (av_paths.APP, link):
                target = root / "forbidden-test-output"
                for field in ("output_dir", "cache_dir"):
                    with self.subTest(root=root, field=field), self.assertRaisesRegex(ValueError, "outside"):
                        api.materialize("tiny", local_files_only=False, **{field:target})
                # Both register() and merge_adapter() publish via this function.
                with self.assertRaisesRegex(ValueError, "outside"):
                    registry._publish(None, target, None)
                self.assertFalse(target.exists())
            fetch.assert_not_called()

    def test_catalog(self):
        repos, aliases = api.catalog()
        self.assertEqual(len(repos),35)
        self.assertEqual(set(api.available_models()),{
            "tiny","tiny.en","base","base.en","small","small.en","medium","medium.en","large",
            "large-v1","large-v2","large-v3","turbo","large-v3-turbo","distil-small.en",
            "distil-medium.en","distil-large-v2","distil-large-v3","distil-large-v3.5"})
        self.assertEqual(aliases["large"],"Systran/faster-whisper-large-v3")
        self.assertEqual(aliases["turbo"],aliases["large-v3-turbo"])
        self.assertEqual(len(set(aliases.values())),17)
        for key in repos:
            full = api.plan(key)
            self.assertTrue(full["bytes"] > 32<<20)
            self.assertEqual({"model.bin"} if key in aliases.values() else {"model.safetensors"},
                             set(full["files"]) & api.WEIGHTS)
            meta = api.plan(key,full["revision"],True)
            self.assertFalse(api.WEIGHTS & set(meta["files"]))
            self.assertEqual(meta["bytes"],sum(f["bytes"] for f in meta["files"].values()))
            self.assertLess(meta["bytes"],full["bytes"])

    def test_naijavox_requires_the_full_repo_and_both_processor_files(self):
        name="Axiveri/NaijaVox-2.0"
        full=api.plan(name,"22b94de94e59419cc9d6e25e6eaeceb1f1c42d00")
        self.assertEqual((full["license"],full["bytes"]),("apache-2.0",3091071353))
        self.assertEqual(full["files"]["model.safetensors"]["sha256"],
                         "7d026e7088605bf2cfa35c8e00985ab4284f6a02ef29e80c2d2465556a6309f7")
        self.assertEqual(set(api.plan(name,metadata_only=True)["files"]),{"config.json","generation_config.json",
                         "tokenizer.json","tokenizer_config.json","preprocessor_config.json","processor_config.json"})
        for other in ("NaijaVox-2.0","naijavox","Axiveri/NaijaVox"):
            with self.assertRaises(ValueError):
                api.plan(other)
        for change in ("alias","files","owner"):
            lock=json.loads(api.LOCK.read_bytes())
            if change=="alias": lock["aliases"]["naijavox"]=name
            if change=="files": lock["models"][name]["files"]=lock["models"]["openai/whisper-tiny"]["files"]
            if change=="owner": lock["models"]["Axiveri/unpinned"]=lock["models"]["openai/whisper-tiny"]
            with patch.object(api,"load",return_value=lock),self.assertRaises(ValueError):
                api.catalog()

    @unittest.skipUnless(os.name=="posix","local Hub snapshots require POSIX directory descriptors")
    def test_naijavox_hub_cache_and_python_download_share_all_seven_pins(self):
        name="Axiveri/NaijaVox-2.0"
        lock=json.loads(api.LOCK.read_bytes())
        entry=lock["models"][name]
        hub=self.root/"hub"
        snapshot=hub/"models--Axiveri--NaijaVox-2.0"/"snapshots"/entry["revision"]
        snapshot.mkdir(parents=True)
        for filename in entry["files"]:
            content=filename.encode()
            entry["files"][filename]=pin(content)
            (snapshot/filename).write_bytes(content)
        (snapshot/"README.md").write_bytes(b"ignored")
        target=self.root/"export"
        with patch.object(api,"load",return_value=lock),patch.object(urllib.request,"build_opener",side_effect=AssertionError):
            out=io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(api.main([name,"--from-hub-cache",str(hub),"--check"]),0)
            self.assertTrue(json.loads(out.getvalue())["verified"])
            self.assertEqual(api.download_model(name,target,True,hub_cache=hub),str(target))
            self.assertEqual({p.name for p in target.iterdir()},set(entry["files"]))
            self.assertEqual(api.download_model(name,target,True),str(target))
            (snapshot/"processor_config.json").write_bytes(b"x"*len("processor_config.json"))
            with self.assertRaisesRegex(ValueError,"processor_config.json"):
                api.download_model(name,target,True,hub_cache=hub)
            (target/"tokenizer_config.json").unlink()
            with self.assertRaisesRegex(ValueError,"dedicated checkpoint"):
                api.download_model(name,target,True)

    def test_plan_is_offline_and_private(self):
        with patch.object(urllib.request,"build_opener",side_effect=AssertionError):
            for command in (["--list"],["tiny"],["openai/whisper-tiny","--metadata-only"]):
                f = io.StringIO()
                with contextlib.redirect_stdout(f):
                    self.assertEqual(api.main(command),0)
                self.assertFalse(json.loads(f.getvalue()).get("verified"))
            for fake in ("../../private","openai/whisper-small.git","large-v4","https://hf.co/local",""):
                with self.assertRaises(ValueError):
                    api.download_model(fake)
            for invalid in ("main","a"*40,"short"):
                with self.assertRaises(ValueError):
                    api.download_model("tiny",revision=invalid)
            with self.assertRaises(ValueError):
                api.download_model("tiny",use_auth_token=True)
            for k in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE","ASCENDVOX_OFFLINE"):
                with patch.dict(os.environ,{k:"YeS"}), self.assertRaises(FileNotFoundError):
                    api.download_model("tiny",cache_dir=self.root)
            with self.assertRaises(FileNotFoundError):
                api.resolve_model("tiny",download_root=self.root)
        self.assertFalse(list(self.root.iterdir()))

    def test_malformed_lock(self):
        for changed in ("sha","key","revision","boolean","extra","alias","untrusted","script","missing"):
            lock=json.loads(api.LOCK.read_bytes())
            repo="openai/whisper-tiny"
            entry=lock["models"][repo]
            cfg=entry["files"]["config.json"]
            if changed=="sha":cfg["sha256"]="a"*63
            if changed=="key":entry["files"]["../weights"]=cfg
            if changed=="revision":entry["revision"]="main"
            if changed=="boolean":cfg["bytes"]=True
            if changed=="extra":entry["cookie"]="private"
            if changed=="alias":lock["aliases"]["tiny"]=["repo"]
            if changed=="untrusted":lock["models"]["other/checkpoint"]=entry
            if changed=="script":entry["files"]["custom.py"]=cfg
            if changed=="missing":del entry["files"]["tokenizer.json"]
            with patch.object(api,"load",return_value=lock),self.assertRaises(ValueError,msg=changed):
                api.catalog()

    def test_unsafe_redirect(self):
        for bad in ("http://hf.co/path","https://user@hf.co/file","https://huggingface.co.other/",
                    "https://evilhf.co/","file:///etc/hosts","https://hf.co:444/","https://hf.co/a#foo"):
            with self.assertRaises(ValueError):
                api._HubRedirect().redirect_request(urllib.request.Request(URL),None,302,"",{},bad)
        good="https://cas-bridge.xethub.hf.co/signed/path?test=value"
        api.trusted_url(good)
        self.net.open.return_value=Response(url="https://other.net/file")
        with self.assertRaises(ValueError):
            api._fetch(URL,self.dest,pin(DATA),self.net,10)

    def test_resume_and_servers_ignoring_ranges(self):
        for resume in (True,False):
            self.dest.unlink(missing_ok=True)
            responses=[Response(DATA[:4]),Response(DATA[4:],status=206,
                       **{"Content-Range":"bytes 4-11/12","Content-Length":"8"}) if resume else Response()]
            self.net.open.side_effect=responses
            api._fetch(URL,self.dest,pin(DATA),self.net,10)
            self.assertEqual(self.dest.read_bytes(),DATA)
            self.assertEqual(self.net.open.call_args.args[0].get_header("Range"),"bytes=4-")
            self.assertFalse(self.net.open.call_args.args[0].has_header("Authorization"))

    def test_reject_transfer_corruption(self):
        for response in (Response(DATA+b"!"),Response(b"z"*len(DATA)),Response(status=206),
                         Response(**{"Content-Length":"-1"}),Response(**{"Content-Encoding":"gzip"}),
                         Response(status=204),Response(status=206,**{"Content-Range":"bytes 1-11/12"})):
            self.dest.unlink(missing_ok=True)
            self.net.open.return_value=response
            with self.assertRaises(ValueError):
                api._fetch(URL,self.dest,pin(DATA),self.net,5)

    def test_network_failure_never_echoes_signed_url(self):
        self.net.open.side_effect=urllib.error.HTTPError(URL+"?private",403,"secret",{},io.BytesIO())
        with self.assertRaisesRegex(ValueError,"HTTP 403") as failure:
            api._fetch(URL,self.dest,pin(DATA),self.net,5)
        self.assertNotIn("secret",str(failure.exception))
        self.assertNotIn("?private",str(failure.exception))
        self.assertEqual(self.net.open.call_count,1)
        self.net.open.reset_mock()
        self.net.open.side_effect=OSError("private")
        with self.assertRaisesRegex(ValueError,"OSError"):
            api._fetch(URL,self.dest,pin(DATA),self.net,5)
        self.assertEqual(self.net.open.call_count,3)

    def test_cache_verify_every_byte_and_reject_extras(self):
        self.net.open.return_value=Response()
        with patch.object(api,"plan",return_value=self.plan), patch.object(urllib.request,"build_opener",return_value=self.net):
            dest = Path(api.download_model("tiny",cache_dir=self.root))
            self.assertEqual(self.net.open.call_count,1)
            self.assertEqual(dest,api.materialize("tiny",cache_dir=self.root))
            (dest/"extra").touch()
            with self.assertRaises(ValueError):api.download_model("tiny",cache_dir=self.root)
            (dest/"extra").unlink()
            (dest/"model.bin").write_bytes(DATA.upper())
            with self.assertRaises(ValueError):api.download_model("tiny",cache_dir=self.root)
            (dest/"model.bin").unlink()
            self.dest.write_bytes(DATA)
            (dest/"model.bin").symlink_to(self.dest)
            with self.assertRaises(ValueError):api.materialize("tiny",cache_dir=self.root)
            self.assertEqual(self.net.open.call_count,1)

    def test_publication_race_and_failed_cleanup(self):
        dest=self.root/"export"
        for rival in (None,b"other",DATA):
            def raced(*args,**kwargs):
                if rival is not None:
                    dest.mkdir()
                    (dest/"model.bin").write_bytes(rival)
                return Response(DATA if rival else b"x"*len(DATA))
            self.net.open.side_effect=raced
            with patch.object(api,"plan",return_value=self.plan),patch.object(urllib.request,"build_opener",return_value=self.net):
                if rival==DATA:
                    self.assertEqual(api.download_model("tiny",output_dir=dest),str(dest))
                else:
                    with self.assertRaises(ValueError):api.download_model("tiny",output_dir=dest)
            self.assertFalse(list(self.root.glob(".whisper-source-*")))
            if rival is None:
                self.assertFalse(dest.exists())
            else:
                self.assertEqual((dest/"model.bin").read_bytes(),rival)
                (dest/"model.bin").unlink()
                dest.rmdir()

    def test_custom_and_pinned_roots_are_distinct(self):
        local=self.root/"tiny"
        local.mkdir()
        (local/"config.json").touch()
        with patch.object(api,"materialize",side_effect=AssertionError):
            self.assertEqual(api.resolve_model("tiny",download_root=self.root),local)
            self.assertEqual(api.resolve_model(local),local)
            self.assertEqual(api.resolve_model("anonymous",files={}),Path("anonymous"))
            registration=self.root/("wsp-"+"1"*64)
            self.assertEqual(api.resolve_model(registration),registration)
            with self.assertRaises(ValueError):api.resolve_model(local,revision="main")
            with self.assertRaises(ValueError):api.resolve_model("../escape",download_root=self.root)
        (self.root/"openai").symlink_to(self.root.parent)
        with self.assertRaises(ValueError):api.materialize("openai/whisper-tiny",cache_dir=self.root)


class OpenAIPairing(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.cache=self.root/"cache"
        self.enterContext(patch.dict(os.environ,{"WHISPER_MODEL_CACHE":str(self.cache)},clear=True))
        self.enterContext(patch.object(urllib.request,"build_opener",side_effect=AssertionError("network access")))
        self.file=self.root/"weights"/"renamed.pt"
        self.file.parent.mkdir()
        self.file.write_bytes(DATA)
        self.source=api.plan("openai/whisper-tiny.en",metadata_only=True)
        self.location=api.cache_path(self.source)

    def candidate(self):
        from models.whisper import torch_zip
        self.enterContext(patch.object(api,"OPENAI_PT",{"tiny.en":pin(DATA)["sha256"]}))
        lock=json.loads(api.LOCK.read_bytes())
        files=lock["models"][self.source["repo"]]["files"]
        self.location.mkdir(parents=True)
        for name in self.source["files"]:
            raw=name.encode()
            files[name]=pin(raw)
            (self.location/name).write_bytes(raw)
        self.enterContext(patch.object(api,"load",return_value=lock))
        return self.enterContext(patch.object(torch_zip,"inspect",return_value=SimpleNamespace()))

    def cli(self,*args):
        out=io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(api.main(["--for-openai-pt",str(self.file),*args]),0)
        return json.loads(out.getvalue())

    def test_released_hashes_select_only_matching_pinned_metadata(self):
        self.assertEqual(len(api.OPENAI_PT),12)
        self.assertEqual(len(set(api.OPENAI_PT.values())),12)
        expected={k for k in api.catalog()[0] if k.startswith("openai/")}
        for name,sha in api.OPENAI_PT.items():
            self.assertRegex(sha,"^[a-f0-9]{64}$")
            with patch.object(api,"digest",return_value=sha):
                plan=self.cli()
            self.assertEqual(plan["openai_pt"]["checkpoint"],name)
            self.assertEqual(plan["repo"],"openai/whisper-"+("large" if name=="large-v1" else name))
            expected.remove(plan["repo"])
            self.assertTrue(plan["metadata_only"])
            self.assertFalse(plan["verified"])
            self.assertFalse(set(plan["files"])&api.WEIGHTS)
        self.assertFalse(expected or self.cache.exists())

    def test_no_fallback_for_unknown_archives_shards_or_changed_files(self):
        for args in ([],["--download"],["--check"],["tiny.en"],["--list"]):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit) as error:
                self.cli(*args)
            self.assertEqual(error.exception.code,2)
        self.assertFalse(self.cache.exists())
        for name in ("fake.bin","tiny-00001-of-00002.pt","adapter.safetensors"):
            other=self.file.parent/name
            other.write_bytes(DATA)
            with self.assertRaisesRegex(ValueError,"regular local"):
                api.identify_openai_pt(other)
        link=self.root/"link.pt"
        link.symlink_to(self.file)
        with self.assertRaisesRegex(ValueError,"regular local"):
            api.identify_openai_pt(link)
        def mutate(file):
            file.write_bytes(DATA+b"!")
            return api.OPENAI_PT["tiny"]
        with patch.object(api,"digest",side_effect=mutate),self.assertRaisesRegex(ValueError,"changed"):
            api.identify_openai_pt(self.file)

    def test_pairing_and_independent_pin_are_bound_through_publication(self):
        from models.whisper import registry
        inspect=self.candidate()
        proof=self.cli("--check")
        self.assertTrue(proof["verified"])
        self.assertEqual(proof["path"],str(self.location))
        self.assertEqual(proof["openai_pt"]["archive_sha256"],pin(DATA)["sha256"])
        def prepare(pool=None):
            return registry._prepare(self.file,pool,None,None,None,None,None)
        with self.assertRaisesRegex(ValueError,"outside paired metadata"):
            prepare(self.location/"pool")
        inspect.reset_mock()
        imp,_,unchanged=prepare()
        inspect.assert_called_once_with(self.location,None,weights=self.file)
        self.assertTrue(unchanged())
        self.assertEqual(imp.openai_pt,dict(proof["openai_pt"],metadata_source="pinned_cache",metadata_verified=True))
        self.assertEqual(registry._source_pin(imp,None),pin(DATA)["sha256"])
        with self.assertRaisesRegex(ValueError,"SHA256 mismatch"):
            registry._source_pin(imp,"0"*64)
        self.file.write_bytes(DATA.upper())
        self.assertFalse(unchanged())
        with self.assertRaisesRegex(ValueError,"unknown OpenAI"):
            prepare()
        self.file.write_bytes(DATA)
        _,_,unchanged=prepare()
        meta=self.location/"config.json"
        meta.write_bytes(meta.read_bytes().upper())
        self.assertFalse(unchanged())
        with self.assertRaisesRegex(ValueError,"cached checkpoint mismatch"):
            prepare()
        meta.write_bytes(meta.name.encode())
        def swap(*args,**kwargs):
            meta.write_bytes(b"swapped")
            return SimpleNamespace()
        inspect.side_effect=swap
        with self.assertRaisesRegex(ValueError,"changed during inspection"):
            prepare()

    def test_download_selects_public_sidecars_only_and_never_sends_input_name_or_pin(self):
        self.candidate()
        urls=[]
        def write(url,file,expected,opener,timeout):
            urls.append(url)
            file.write_bytes(file.name.encode())
            self.assertEqual(pin(file.read_bytes()),expected)
        with patch.object(urllib.request,"build_opener",return_value=Mock()),patch.object(api,"_fetch",side_effect=write):
            proof=self.cli("--download","--output",str(self.root/"export"))
        self.assertTrue(proof["verified"] and proof["metadata_only"])
        prefix="https://huggingface.co/openai/whisper-tiny.en/resolve/"+self.source["revision"]+"/"
        self.assertCountEqual(urls,[prefix+name for name in self.source["files"]])
        self.assertEqual(list(self.file.parent.iterdir()),[self.file])
        self.assertEqual(self.file.read_bytes(),DATA)

    def test_never_supersede_partial_explicit_or_mixed_inputs(self):
        from models.whisper import registry
        inspect=self.candidate()
        with self.assertRaisesRegex(ValueError,"supply matching"):
            registry.plan_import(self.file,metadata_root=self.file.parent)
        for name in ("vocab.json","config.json","generation_config.json","merges.txt",
                     "gpt2.tiktoken","multilingual.tiktoken","mel_filters.npz",
                     "other.pt","other.bin","unsafe.py","adapter_config.json"):
            item=self.file.parent/name
            item.write_bytes(DATA)
            with self.subTest(name=name),self.assertRaises(ValueError):
                registry.plan_import(self.file)
            item.unlink()
        extra=self.location/"other.pt"
        extra.write_bytes(DATA)
        with self.assertRaisesRegex(ValueError,"dedicated checkpoint"):
            registry.plan_import(self.file)
        extra.unlink()
        other=self.location.rename(self.location.with_name("stale-metadata"))
        with self.assertRaisesRegex(ValueError,"missing pinned metadata"):
            registry.plan_import(self.file)
        self.location.symlink_to(other,target_is_directory=True)
        with self.assertRaisesRegex(ValueError,"missing pinned metadata"):
            registry.plan_import(self.file)
        inspect.assert_not_called()


@unittest.skipUnless(os.name=="posix","local Hub snapshots require POSIX directory descriptors")
class HubCache(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.hub=self.root/"hub"
        self.repo=self.hub/"models--Systran--faster-whisper-tiny"
        self.blobs=self.repo/"blobs"
        self.blobs.mkdir(parents=True)
        self.snapshot=self.repo/"snapshots"/("3"*40)
        self.snapshot.mkdir(parents=True)
        self.destination=self.root/"final"
        self.content={"model.bin":DATA,"config.json":b'{"test":1}',"tokenizer.json":b'{"test":2}'}
        self.source=dict(repo="Systran/faster-whisper-tiny",revision=self.snapshot.name,
                         files={k:pin(v) for k,v in self.content.items()},
                         bytes=sum(map(len,self.content.values())))
        self.model=self.snapshot/"model.bin"
        self.weight_blob=self.blobs/sha256(DATA).hexdigest()
        self.weight_blob.write_bytes(DATA)
        self.model.symlink_to("../../blobs/"+self.weight_blob.name)
        raw=self.content["config.json"]
        self.git_blob=self.blobs/sha1(f"blob {len(raw)}\0".encode()+raw,usedforsecurity=False).hexdigest()
        self.git_blob.write_bytes(raw)
        (self.snapshot/"config.json").symlink_to("../../blobs/"+self.git_blob.name)
        (self.snapshot/"tokenizer.json").write_bytes(self.content["tokenizer.json"])
        self.enterContext(patch.dict(os.environ,{"HF_HUB_OFFLINE":"1"},clear=True))
        self.original_plan=api.plan
        self.enterContext(patch.object(api,"plan",return_value=self.source))
        self.enterContext(patch.object(urllib.request,"build_opener",side_effect=AssertionError("network access")))

    def export(self,**overrides):
        options=dict(hub_cache=self.hub,output_dir=self.destination)
        return api.materialize("tiny",**(options|overrides))

    def unchanged_output(self):
        self.assertFalse(self.destination.exists())
        self.assertFalse(list(self.root.glob(".whisper-source-*")))

    def test_explicit_check_and_materialization_only_use_pins(self):
        # Real Hub snapshots can contain other frameworks, cards or incomplete downloads.
        # None of them may be selected, copied or followed.
        (self.snapshot/"unrequested.bin").symlink_to("/missing")
        (self.snapshot/"custom.py").write_text("raise AssertionError")
        with patch.object(tempfile,"TemporaryDirectory",side_effect=AssertionError("check attempted writes")):
            checked=api.verify_hub_cache("tiny",self.hub)
        self.assertEqual(checked,dict(self.source,verified=True,source="hub_cache",materialized=False))
        self.unchanged_output()
        target=self.export()
        self.assertEqual(target,self.export())
        self.assertEqual(api.download_model("tiny",target,True,hub_cache=self.hub),str(target))
        self.assertEqual({p.name:p.read_bytes() for p in target.iterdir()},self.content)
        for p in target.iterdir():
            self.assertFalse(p.is_symlink() or p.samefile(self.snapshot/p.name))
        self.weight_blob.write_bytes(DATA.upper())
        with self.assertRaisesRegex(ValueError,"SHA256"):
            self.export()
        self.assertEqual((target/"model.bin").read_bytes(),DATA)
        self.weight_blob.write_bytes(DATA)
        (target/"model.bin").write_bytes(DATA.upper())
        with self.assertRaisesRegex(ValueError,"cached checkpoint mismatch"):
            self.export()
        self.assertEqual((target/"model.bin").read_bytes(),DATA.upper())

    def test_metadata_only_omits_weight_and_keeps_output_distinct(self):
        (self.snapshot/"vocabulary.txt").write_bytes(b"vocab")
        self.model.unlink()
        self.model.symlink_to("/must-not-read")
        key=self.source["repo"]
        files=self.source["files"]|{"vocabulary.txt":pin(b"vocab")}
        lock={"schema":1,"aliases":{"tiny":key},
              "models":{key:dict(revision=self.snapshot.name,files=files,license="mit")}}
        with patch.object(api,"plan",self.original_plan),patch.object(api,"load",return_value=lock):
            with self.assertRaisesRegex(ValueError,"exact locked revision"):
                self.export(revision="1"*40)
            self.unchanged_output()
            options=dict(hub_cache=self.hub,cache_dir=self.destination,revision=self.snapshot.name)
            result=api.materialize("tiny",metadata_only=True,**options)
            self.assertEqual(result,self.destination/key/(self.snapshot.name+"-metadata"))
            self.assertEqual({p.name for p in result.iterdir()},set(files)-{"model.bin"})
            with self.assertRaisesRegex(ValueError,"relative link"):
                api.materialize("tiny",**options)
            self.assertEqual(list(result.parent.iterdir()),[result])

    def test_check_never_reads_other_revisions_or_repairs_a_broken_snapshot(self):
        self.model.unlink()
        other=self.repo/"snapshots"/("1"*40)
        other.mkdir()
        (other/"model.bin").write_bytes(DATA)
        (self.repo/"refs").mkdir()
        (self.repo/"refs/main").write_text(other.name)
        with self.assertRaisesRegex(FileNotFoundError,"missing snapshot entry: model.bin"):
            self.export()
        self.model.symlink_to("../../blobs/"+self.weight_blob.name)
        self.weight_blob.unlink()
        with self.assertRaisesRegex(FileNotFoundError,"missing linked blob: model.bin"):
            self.export()
        self.unchanged_output()

    def test_reject_untrusted_link_targets_and_nonregular_files(self):
        for link in (str(self.weight_blob),"../../blobs/"+("a"*64),"../../blobs/"+("z"*40),
                     "../../../other/blobs/"+self.weight_blob.name,"../blobs/"+self.weight_blob.name,
                     "../../blobs/../blobs/"+self.weight_blob.name):
            self.model.unlink()
            self.model.symlink_to(link)
            with self.subTest(link=link),self.assertRaises(ValueError):
                self.export()
            self.unchanged_output()
        self.model.unlink()
        self.model.symlink_to("../../blobs/"+self.weight_blob.name)
        external=self.weight_blob.rename(self.root/"outside")
        self.weight_blob.symlink_to(external)
        with self.assertRaisesRegex(ValueError,"regular Hub"):
            self.export()
        self.weight_blob.unlink()
        os.mkfifo(self.weight_blob)
        with self.assertRaisesRegex(ValueError,"regular Hub"):
            self.export()
        self.unchanged_output()

    def test_reject_every_linked_directory_component(self):
        for folder in (self.hub,self.repo,self.blobs,self.snapshot.parent,self.snapshot):
            moved=folder.rename(self.root/"another")
            folder.symlink_to(moved,target_is_directory=True)
            with self.subTest(folder=folder.name),self.assertRaises((OSError,ValueError)):
                self.export()
            folder.unlink()
            moved.rename(folder)
            self.unchanged_output()

    def test_reject_blob_mispairing_size_content_and_inflight_changes(self):
        # One equally-sized file, valid as an independent Git object, from a different input.
        tokenizer=self.snapshot/"tokenizer.json"
        tokenizer.unlink()
        tokenizer.symlink_to("../../blobs/"+self.git_blob.name)
        with self.assertRaisesRegex(ValueError,"SHA256 or size mismatch: tokenizer.json"):
            self.export()
        tokenizer.unlink()
        tokenizer.write_bytes(self.content["tokenizer.json"])
        config=self.snapshot/"config.json"
        config.unlink()
        different=self.blobs/("4"*40)
        different.write_bytes(self.git_blob.read_bytes())
        config.symlink_to("../../blobs/"+different.name)
        with self.assertRaisesRegex(ValueError,"Git blob name"):
            self.export()
        config.unlink()
        config.symlink_to("../../blobs/"+self.git_blob.name)
        for damaged in (DATA[:-1],DATA+b"!",DATA.upper()):
            self.weight_blob.write_bytes(damaged)
            with self.subTest(size=len(damaged)),self.assertRaises(ValueError):
                self.export()
            self.unchanged_output()
        self.weight_blob.write_bytes(DATA)
        transfer=api._hub_file
        for replace in (self.model,self.weight_blob):
            def mutate(*args):
                transfer(*args)
                if args[1]=="model.bin":
                    replace.unlink()
                    if replace==self.model:
                        replace.symlink_to("../../blobs/"+self.weight_blob.name)
                    else:
                        replace.write_bytes(DATA)
            with patch.object(api,"_hub_file",side_effect=mutate),self.assertRaisesRegex(ValueError,"changed"):
                self.export()
            self.unchanged_output()

    def test_replacing_snapshot_is_rejected_but_unrelated_cache_activity_is_ok(self):
        transfer=api._hub_file
        def add_sibling(*args):
            transfer(*args)
            if args[1]=="model.bin":
                (self.blobs/"unrelated.incomplete").write_bytes(b"partial")
                (self.hub/"another").mkdir()
        with patch.object(api,"_hub_file",side_effect=add_sibling):
            self.assertTrue(api.verify_hub_cache("tiny",self.hub)["verified"])
        self.unchanged_output()
        def replace(*args):
            transfer(*args)
            if args[1]=="model.bin":
                self.snapshot.rename(self.repo/"old")
                self.snapshot.mkdir()
        with patch.object(api,"_hub_file",side_effect=replace),self.assertRaisesRegex(ValueError,"changed"):
            self.export()
        self.unchanged_output()

    def test_hub_is_read_only_and_never_enables_downloads(self):
        for relative in ("",".","hub"):
            with self.assertRaisesRegex(ValueError,"absolute"):
                self.export(hub_cache=relative)
        with self.assertRaisesRegex(ValueError,"outside the input"):
            self.export(output_dir=self.hub/"another")
        with self.assertRaisesRegex(ValueError,"outside"):
            self.export(output_dir=av_paths.APP/"not-allowed")
        with self.assertRaisesRegex(ValueError,"cannot combine"):
            self.export(local_files_only=False)
        with self.assertRaisesRegex(ValueError,"local_files_only=True"):
            api.download_model("tiny",output_dir=self.destination,hub_cache=self.hub)
        with self.assertRaisesRegex(ValueError,"credentials"):
            api.download_model("tiny",self.destination,True,use_auth_token=True,hub_cache=self.hub)
        args=["tiny","--from-hub-cache",str(self.hub)]
        for options in (["--download"],["--check","--cache-dir",str(self.root)],["--list"]):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit) as failure:
                api.main(args+options)
            self.assertEqual(failure.exception.code,2)
        self.unchanged_output()
        for extra,copy in ((["--check"],False),(["--output",str(self.destination)],True)):
            output=io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(api.main(args+extra),0)
            proof=json.loads(output.getvalue())
            self.assertTrue(proof["verified"])
            self.assertEqual(proof["materialized"],copy)
            self.assertEqual(proof["source"],"hub_cache")
            self.assertEqual(self.destination.exists(),copy)


if __name__=="__main__":
    unittest.main(argv=[sys.argv[0],*args])
