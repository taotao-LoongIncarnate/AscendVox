"""Local model and optimize front ends, using synthetic files and no installed runtime."""
import argparse
from dataclasses import asdict
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import struct
import tempfile
import unittest
from unittest.mock import patch
import wave
import zipfile


AUTO = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tools/auto_whisper.py"))
MODEL = AUTO["MODEL"]
PREVIEW = MODEL["PREVIEW"]
GEOM = PREVIEW["Shape"](d_model=4, encoder_layers=1, decoder_layers=1, encoder_attention_heads=1,
                        decoder_attention_heads=1, encoder_ffn_dim=8, decoder_ffn_dim=8, num_mel_bins=80)
KEY = "wsp-" + "3"*64


def arguments(model, out, *extra, register=False):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    MODEL["add_options"](parser)
    args = MODEL["finish"](parser, parser.parse_args(list(map(str, [model, "--out", out, "--launcher", __file__, *extra]))))
    args.register = register
    return args


def put(path, data):
    path.write_text(json.dumps(data))


def torch_shard(path, parts):
    """Serialize just dense half tensors as a data-only ZIP fixture without torch."""
    def text(value):
        return b"X"+struct.pack("<I", len(value))+value.encode("ascii")
    def number(value):
        return b"J"+struct.pack("<i",value)
    def dims(values):
        return b"("+b"".join(map(number,values))+b"t"
    with zipfile.ZipFile(path,"w") as z:
        index = bytearray(b"\x80\x02}(")
        for i,(name,(shape,data)) in enumerate(parts.items()):
            strides = [math.prod(shape[j+1:]) for j in range(len(shape))]
            index.extend(text(name)+b"ctorch._utils\n_rebuild_tensor_v2\n(("+text("storage")+
                         b"ctorch\nHalfStorage\n"+text(str(i))+text("cpu")+number(math.prod(shape))+
                         b"tQK\0"+dims(shape)+dims(strides)+b"\x89ccollections\nOrderedDict\n)RtR")
            z.writestr(f"archive/data/{i}",data)
        z.writestr("archive/data.pkl",index+b"u.")
        z.writestr("archive/version",b"3\n")


def export(root, tensors, count=1, torch=False, dtype="F16"):
    """Split the same named, row-major tensor bytes across HF containers."""
    prefix,suffix = ("pytorch_model",".bin") if torch else ("model",".safetensors")
    mapping = {}
    for i in range(count):
        label = f"-{i+1:05}-of-{count:05}" if count>1 else ""
        path = root/(prefix+label+suffix)
        parts = {k:tensors[k] for k in list(tensors)[i::count]}
        mapping.update(dict.fromkeys(parts,path.name))
        if torch:
            torch_shard(path,parts)
            continue
        header,offset = {},0
        for name,(shape,data) in parts.items():
            header[name] = dict(shape=shape, dtype=dtype, data_offsets=[offset,offset+len(data)])
            offset += len(data)
        raw = json.dumps(header).encode()
        raw += b" "*(-len(raw)%8)
        with path.open("wb") as file:
            file.write(struct.pack("<Q",len(raw))+raw)
            for _,data in parts.values():
                file.write(data)
    if count>1:
        total = sum(len(data) for _,data in tensors.values())
        put(root/(prefix+suffix+".index.json"),dict(weight_map=mapping,metadata=dict(total_size=total)))


TARGET = "model.encoder.layers.0.self_attn.q_proj"


def lora_export(folder, width, *, direction=1, alpha=2, torch=False, declared=None):
    """Dense rank-two PEFT fixture. Powers of two keep the reference update exact in FP32."""
    folder.mkdir(exist_ok=True)
    put(folder/"adapter_config.json",dict(peft_type="LORA", task_type="SEQ_2_SEQ_LM", r=2,
        lora_alpha=alpha, target_modules=[TARGET], base_model_name_or_path=declared))
    tensors = {}
    for role,shape,values in (
            ("A",(2,width),[(i%5-2)/16 for i in range(2*width)]),
            ("B",(width,2),[direction*(i%3-1)/8 for i in range(2*width)])):
        key = f"base_model.model.{TARGET}.lora_{role}.weight"
        tensors[key] = shape, struct.pack(f"<{len(values)}e",*values)
    if torch:
        torch_shard(folder/"adapter_model.bin",tensors)
    else:
        export(folder,tensors)
        (folder/"model.safetensors").replace(folder/"adapter_model.safetensors")
    return list(tensors.values())


class Entry(unittest.TestCase):
    def test_paired_quick_transcribe_and_service_bind_the_verified_registration(self):
        quick=runpy.run_path(str(AUTO["HERE"]/"quick_model.py"))
        audio=self.root/"sample voice.wav"
        audio.write_bytes(b"example")
        root=self.root/"registered"/KEY
        adapter=self.root/"adapter"
        adapter.mkdir()
        def onboard(args):
            self.assertTrue(args.register)
            self.assertEqual((args.metadata,args.adapter),(self.meta,self.root/"adapter"))
            self.assertEqual(args.model,self.model)
            return dict(model_id=KEY,registered=str(root))
        for action,command,initial,rest in (
            ("serve","up",[],["--workers","2"]),
            ("transcribe","transcribe",[str(audio)],["--language","en","--word-timestamps","--beam-size","2"])):
            with patch("os.execvp",side_effect=SystemExit(0)) as call,self.assertRaises(SystemExit):
                quick["run"]([action,str(self.model),*initial,"--adapter",str(adapter),"--metadata",str(self.meta),
                              "--launcher",__file__,"--out",str(self.out),*rest],onboard=onboard)
            call.assert_called_once_with("bash",["bash",str(Path(__file__).resolve()),"direct",command,
                                                 "--registered",str(root),"--expect-id",KEY,*initial,*rest])

    def test_quick_preview_keeps_weights_and_device_unopened(self):
        quick=runpy.run_path(str(AUTO["HERE"]/"quick_model.py"))
        export(self.model,self.tensors,count=2)
        with patch("os.execvp") as call,patch("builtins.print") as emit:
            rc=quick["run"](["serve",str(self.model),"--metadata",str(self.meta),"--plan","--out",str(self.out)])
        reply=json.loads(emit.call_args.args[0])
        self.assertEqual((rc,reply["status"],reply["action"]),(0,"preview","serve"))
        self.assertFalse(self.out.exists() or reply["device_verified"] or reply["weights_verified"])
        call.assert_not_called()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="Whisper's model ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model, self.meta, self.out = [self.root/name for name in ("checkpoint-50","metadata","out")]
        self.model.mkdir()
        self.meta.mkdir()
        self.args = lambda *args,**kwargs: arguments(self.model,self.out,"--metadata",self.meta,*args,**kwargs)
        self.cfg = dict(asdict(GEOM), model_type="whisper", vocab_size=51864, eos_token_id=50256)
        put(self.model/"config.json", self.cfg)
        put(self.meta/"tokenizer.json",dict(model=dict(type="BPE"),added_tokens=[]))
        put(self.meta/"preprocessor_config.json", dict(feature_size=80))
        self.tensors = {k:(shape,bytes(2*math.prod(shape))) for k,shape in GEOM.tensors(51864,True).items()}

    def trainer(self):
        for name in ("trainer_state.json","training_args.bin","optimizer.pt","scheduler.pt",
                     "rng_state_2.pth","scaler.pt"):
            (self.model/name).write_bytes(b"invalid, ignored training state")

    def hub(self, count=1, torch=False):
        export(self.model,self.tensors,count,torch=torch)
        return self.snapshot(*self.model.iterdir(), *self.meta.iterdir())

    def snapshot(self, *files):
        repo = self.root/"models--org--fine-tuned.example"
        folder = repo/"snapshots"/("1"*40)
        folder.mkdir(parents=True)
        (repo/"blobs").mkdir()
        for path in files:
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if path.suffix not in (".safetensors",".bin"):
                digest = digest[:40]
            (repo/"blobs"/digest).write_bytes(data)
            (folder/path.name).symlink_to("../../blobs/"+digest)
        return folder

    def test_hub_pytorch_shards_use_logical_names_and_validate_index(self):
        folder = self.hub(3,torch=True)
        source = MODEL["onboard"](arguments(folder,self.out))["source"]
        detail = source.pop("hf_assembly")
        ordinary = MODEL["onboard"](self.args())["source"]
        ordinary.pop("hf_assembly")
        self.assertEqual(source,ordinary)
        self.assertEqual((source["source_format"],detail["weight_files"]),("hf-torch-zip",3))
        self.assertFalse(self.out.exists())
        index = folder/"pytorch_model.bin.index.json"
        shard = next(folder.glob("*.bin"))
        (folder/"pytorch_model.bin").symlink_to(os.readlink(shard))
        with self.assertRaisesRegex(ValueError,"conflicting single and sharded PyTorch"):
            MODEL["onboard"](arguments(folder,self.out))
        (folder/"pytorch_model.bin").unlink()
        doc = json.loads(index.read_bytes())
        doc["metadata"]["total_size"] += 1
        put(index.resolve(),doc)
        with self.assertRaisesRegex(ValueError,"total_size"):
            MODEL["onboard"](arguments(folder,self.out))
        shard.unlink()
        with self.assertRaisesRegex(ValueError,"weight map"):
            MODEL["onboard"](arguments(folder,self.out))

    def test_hub_shards_have_identical_preview_and_regular_registration_view(self):
        folder = self.hub(3)
        ordinary = MODEL["onboard"](self.args())["source"]
        with patch("os.link",side_effect=AssertionError),patch.object(MODEL["REG"],"digest",side_effect=AssertionError):
            source = MODEL["onboard"](arguments(folder,self.out))["source"]
        self.assertFalse(self.out.exists())
        self.assertEqual(source.pop("hf_assembly")["hub_blob_links"],len(list(folder.iterdir())))
        ordinary.pop("hf_assembly")
        self.assertEqual(source,ordinary)
        with self.assertRaisesRegex(ValueError,"regular local file"):
            MODEL["REG"].safetensor_table(folder)
        self.out.mkdir()
        for same_volume in (True,False):
            a = arguments(folder,self.out)
            MODEL["hint"](a)
            link = os.link if same_volume else OSError(errno.EXDEV,"cross-volume")
            with patch("os.link",side_effect=link),PREVIEW["registration_input"](a) as (stage,meta):
                self.assertIsNone(meta)
                self.assertEqual(a.preview["hf_assembly"]["hardlinked_weight_files"],3 if same_volume else 0)
                table,_ = MODEL["REG"].safetensor_table(stage)
                self.assertEqual(set(table),set(self.tensors))
                for path in folder.iterdir():
                    self.assertTrue(path.is_symlink())
                    self.assertFalse((stage/path.name).is_symlink())
                    self.assertEqual(path.read_bytes(),(stage/path.name).read_bytes())
            self.assertFalse(stage.exists())

    def test_hub_cache_hit_checks_actual_weight_even_with_pinned_blob_name(self):
        folder = self.hub()
        (folder/"pytorch_model.bin").touch()
        home,calls = self.root/"direct",[]
        home.mkdir(mode=0o700)
        invoke = self.fake_direct(home,calls)
        weight = (folder/"model.safetensors").resolve()
        def run(name):
            args = arguments(folder,self.root/name,"--expect-sha256",weight.name,register=True)
            return MODEL["onboard"](args,invoke)["source"]["base_registration_reused"]
        with patch.dict(os.environ,{"ASCENDVOX_HOME":str(home)}):
            self.assertFalse(run("first"))
            (folder/"pytorch_model.bin").write_bytes(b"other framework changed")
            self.assertTrue(run("again"))
            self.assertEqual(calls,["register","inspect","inspect"])
            weight.write_bytes(weight.read_bytes()[:-1]+b"1")
            with self.assertRaisesRegex(ValueError,"SHA256 mismatch"):
                run("changed")

    def test_hub_full_export_does_not_probe_sibling_formats_or_hidden_entries(self):
        folder = self.hub(2)
        selected = sorted(p.name for p in folder.iterdir())
        ignored = ["pytorch_model.bin","pytorch_model.bin.index.json","pytorch_model-00001-of-00002.bin",
                   "flax_model.msgpack","tf_model.h5","encoder.onnx","README.md","normalizer.json",
                   "special_tokens_map.json"]
        for name in ignored+[".gitattributes"]:
            (folder/name).symlink_to("../../blobs/"+"f"*64)  # Missing, and not required.
        for name in ("onnx",".cache"):
            (folder/name).mkdir()
            (folder/name/"model.onnx").touch()
        ignored.append("onnx")
        avoid = {folder/name for name in ignored+[".cache",".gitattributes"]}
        def guard(method):
            def checked(path,*args,**kwargs):
                self.assertNotIn(Path(path),avoid)
                return method(path,*args,**kwargs)
            return checked
        a = arguments(folder,self.out)
        self.out.mkdir()
        with patch.object(Path,"stat",guard(Path.stat)),patch.object(Path,"iterdir",guard(Path.iterdir)), \
                patch.object(Path,"open",guard(Path.open)),patch("os.readlink",guard(os.readlink)):
            MODEL["hint"](a)
            detail = a.preview["hf_assembly"]
            self.assertEqual(detail["hub_selected_files"],selected)
            self.assertEqual(detail["hub_ignored_entries"],sorted(ignored))
            self.assertEqual(detail["hub_hidden_entries"],2)
            with PREVIEW["registration_input"](a) as (stage,_):
                self.assertEqual(sorted(p.name for p in stage.iterdir()),selected)
                self.assertEqual(set(MODEL["REG"].safetensor_table(stage)[0]),set(self.tensors))

    def test_hub_full_export_never_falls_back_and_other_layouts_stay_strict(self):
        folder = self.hub(2)
        shard = next(folder.glob("*.safetensors"))
        for name in ("model.safetensors","pytorch_model.bin"):
            (folder/name).symlink_to(os.readlink(shard))
        with self.assertRaisesRegex(ValueError,"conflicting single and sharded"):
            MODEL["onboard"](arguments(folder,self.out))
        (folder/"model.safetensors").unlink()
        (folder/"training_args.bin").touch()
        with self.assertRaisesRegex(ValueError,"exactly one full HF checkpoint"):
            MODEL["onboard"](arguments(folder,self.out))
        (folder/"training_args.bin").unlink()
        shard.unlink()
        with self.assertRaisesRegex(ValueError,"missing shard"):
            MODEL["onboard"](arguments(folder,self.out))
        for p in self.meta.iterdir():
            p.rename(self.model/p.name)
        (self.model/"pytorch_model.bin").touch()
        with self.assertRaisesRegex(ValueError,"isolate one model export"):
            MODEL["onboard"](arguments(self.model,self.out))

    def test_hub_missing_sidecar_and_ambiguous_weights(self):
        folder = self.hub(2)
        (folder/"tokenizer.json").unlink()
        self.assertEqual(MODEL["onboard"](arguments(folder,self.out))["status"],"needs_input")
        args = arguments(folder,self.out,"--metadata",self.meta)
        source = MODEL["onboard"](args)["source"]
        self.assertEqual(source["hf_assembly"]["paired_metadata"],["tokenizer.json"])
        self.assertEqual(source["missing"],[])
        (folder/"pytorch_model.bin").symlink_to(os.readlink(next(folder.glob("*.safetensors"))))
        with self.assertRaisesRegex(ValueError,"exactly one full HF checkpoint"):
            MODEL["onboard"](args)

    def test_hub_rejects_escapes_and_rechecks_source_before_staging(self):
        folder = self.hub()
        link = folder/"config.json"
        blob = link.resolve()
        a = arguments(folder,self.out)
        MODEL["hint"](a)
        target = os.readlink(link)
        for bad in (str(blob),target+"/../"+blob.name,"../../refs/main","../../blobs/"+"d"*64,
                    "../../../models--elsewhere/blobs/"+blob.name):
            link.unlink()
            link.symlink_to(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                MODEL["onboard"](arguments(folder,self.out))
        alias = blob.with_name("c"*40)
        alias.symlink_to(blob)
        link.unlink()
        link.symlink_to("../../blobs/"+alias.name)
        with self.assertRaisesRegex(ValueError,"linked Hub blob"):
            MODEL["onboard"](arguments(folder,self.out))
        alias.unlink()
        alias.write_bytes(blob.read_bytes())
        with self.assertRaisesRegex(ValueError,"changed since preview"),PREVIEW["registration_input"](a):
            self.fail()
        (folder/"modeling.py").symlink_to(target)
        with self.assertRaisesRegex(ValueError,"unsupported files"):
            MODEL["onboard"](arguments(folder,self.out))
        (folder/"modeling.py").unlink()
        blobs = blob.parent
        moved = blobs.rename(self.root/"another-repo-blobs")
        blobs.symlink_to(moved)
        with self.assertRaisesRegex(ValueError,"own blobs directory"):
            MODEL["onboard"](arguments(folder,self.out))
        blobs.unlink()
        moved.rename(blobs)
        folder = folder.rename(folder.with_name("main"))
        with self.assertRaisesRegex(ValueError,"40-hex-commit"):
            MODEL["onboard"](arguments(folder,self.out))

    def test_shards_and_trainer_read_only_then_private_registration(self):
        self.trainer()
        for torch in (False,True):
            with self.subTest(torch=torch):
                export(self.model,self.tensors,3,torch)
                def inputs():
                    return {p:p.read_bytes() for folder in (self.model,self.meta) for p in folder.iterdir()}
                before = inputs()
                with patch("pickle.load",side_effect=AssertionError),patch("pickle.loads",side_effect=AssertionError):
                    reply = MODEL["onboard"](self.args())
                self.assertEqual(reply["status"],"preview")
                self.assertFalse(reply["device_verified"] or reply["weights_verified"] or self.out.exists())
                source = reply["source"]
                self.assertEqual(source["languages"],["en"])
                self.assertEqual(source["hf_assembly"]["weight_files"],3)
                self.assertEqual(source["source_weight_files"],3)
                self.assertEqual(len(source["hf_assembly"]["ignored_training_files"]),6)
                self.assertEqual(source["hf_assembly"]["paired_metadata"],["preprocessor_config.json","tokenizer.json"])
                self.assertEqual(source["source_format"],"hf-torch-zip" if torch else "hf-safetensors")
                with self.assertRaisesRegex(ValueError,"one weight file"):
                    MODEL["onboard"](self.args("--expect-sha256","a"*64))
                def invoke(a, label, cmd):
                    if label == "register":
                        self.assertEqual(cmd[:2],["register","--model"])
                        self.assertEqual(cmd[3:],["--expect-id",KEY])
                        stage = cmd[2]
                        self.assertEqual(stage.parent,self.out)
                        self.assertEqual(stage.stat().st_mode&0o777,0o700)
                        expected = {p.name:data for p,data in before.items()
                                    if not PREVIEW["TRAINING_STATE"].fullmatch(p.name)}
                        self.assertEqual({p.name:p.read_bytes() for p in stage.iterdir()}, expected)
                        self.assertEqual(sum(map(len,expected.values())),source["hf_assembly"]["max_temporary_bytes"])
                        self.assertEqual(a.preview["hf_assembly"]["hardlinked_weight_files"],3)
                        for part in stage.iterdir():
                            if part.suffix in {".bin",".safetensors"}:
                                self.assertTrue(part.samefile(self.model/part.name))
                        return 0,dict(ok=True, registered=str(self.root/KEY), model_id=KEY)
                    self.assertEqual(label,"inspect")
                    self.assertEqual(list(self.out.glob(".hf-*")),[])
                    return 0,dict(model_id=KEY,geometry=asdict(GEOM),prompts={"en":[]},operator_trials=[],
                                  performance=dict(profiles=[],blocked_by=[]),plan=dict(weights_sha256="4"*64))
                result = MODEL["onboard"](self.args("--expect-base-id",KEY,register=True),invoke)
                self.assertTrue(result["weights_verified"])
                self.assertFalse(result["performance_measured"])
                self.assertEqual(before, inputs())
                self.assertTrue(all(p.stat().st_nlink==1 for p in before))
                for path in list(before):
                    if path.name.endswith((".safetensors",".index.json")):
                        path.unlink()
                self.out = self.root/"next"

    def test_private_staging_failure_and_changed_source(self):
        export(self.model,self.tensors)
        a = self.args(register=True)
        MODEL["hint"](a)
        (self.meta/"tokenizer.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError,"changed since preview"):
            with PREVIEW["registration_input"](a):
                self.fail("changed tokenizer used")
        put(self.meta/"tokenizer.json",dict(model=dict(type="BPE"),added_tokens=[]))
        with self.assertRaisesRegex(ValueError,"registration failed"):
            MODEL["onboard"](a,lambda *args:(1,{}))
        self.assertEqual(list(self.out.iterdir()),[])

    def test_cross_volume_copy_when_hardlinks_unavailable(self):
        export(self.model,self.tensors,2)
        args = self.args(register=True)
        MODEL["hint"](args)
        self.out.mkdir()
        with patch("os.link",side_effect=OSError(errno.EXDEV,"cross-volume")):
            with PREVIEW["registration_input"](args) as (stage,_):
                detail = args.preview["hf_assembly"]
                self.assertEqual(detail["hardlinked_weight_files"],0)
                self.assertEqual(detail["copied_bytes"],detail["max_temporary_bytes"])
                for shard in self.model.glob("*.safetensors"):
                    self.assertEqual((stage/shard.name).read_bytes(),shard.read_bytes())
                    self.assertFalse((stage/shard.name).samefile(shard))
        self.assertEqual(list(self.out.iterdir()),[])

    def test_source_pin_requires_receipt_and_single_weight(self):
        export(self.model,self.tensors,dtype="BF16")
        pin = "1"*64
        args = self.args("--expect-sha256",pin,register=True)
        def invoke(a,label,cmd):
            self.assertEqual(label,"register")
            self.assertEqual(cmd[-2:],["--expect-sha256",pin])
            self.assertEqual(a.preview["weight_transform"],"round_to_fp16")
            return 0,dict(ok=True,registered=str(self.root/KEY),model_id=KEY,verified_source_sha256="2"*64)
        with self.assertRaisesRegex(ValueError,"digest not confirmed"):
            MODEL["onboard"](args,invoke)
        self.assertEqual(list(self.out.iterdir()),[])

    def test_split_rejects_mixed_files_or_conflicting_metadata(self):
        export(self.model,self.tensors)
        put(self.meta/"config.json",self.cfg)
        self.assertEqual(MODEL["onboard"](self.args())["status"],"preview")
        put(self.meta/"config.json",dict(self.cfg,d_model=8))
        with self.assertRaisesRegex(ValueError,"conflicting HF metadata"):
            MODEL["onboard"](self.args())
        (self.meta/"config.json").unlink()
        for folder,name in ((self.meta,"model.safetensors"),(self.meta,"adapter_config.json"),
                            (self.meta,"pytorch_model.bin.index.json"),(self.model,"model.bin"),
                            (self.model,"processor.py"),(self.model,"adapter_model.safetensors"),
                            (self.model,"other.pt"),(self.model,"optimizer.pt"),(self.model,"pytorch_model.bin")):
            with self.subTest(name=name),self.assertRaises(ValueError):
                (folder/name).touch()
                MODEL["onboard"](self.args())
            (folder/name).unlink()
        (self.model/"optimizer.pt").symlink_to(self.model/"model.safetensors")
        (self.model/"trainer_state.json").touch()
        with self.assertRaisesRegex(ValueError,"regular local file"):
            MODEL["onboard"](self.args())
        self.assertFalse(self.out.exists())

    def test_missing_and_misassigned_shards(self):
        export(self.model,self.tensors,2)
        shard = next(self.model.glob("*.safetensors"))
        with self.assertRaisesRegex(ValueError,"not a standalone model"):
            MODEL["onboard"](arguments(shard,self.out))
        p = self.model/"model.safetensors.index.json"
        doc = json.loads(p.read_bytes())
        idx = doc["weight_map"]
        first,second = list(idx)[0],list(idx)[-1]
        idx[first],idx[second] = idx[second],idx[first]
        put(p,doc)
        with self.assertRaisesRegex(ValueError,"misassigned"):
            MODEL["onboard"](self.args())
        shard.unlink()
        with self.assertRaisesRegex(ValueError,"missing shard"):
            MODEL["onboard"](self.args())

    def test_missing_metadata_and_docker_boundary(self):
        self.trainer()
        export(self.model,self.tensors)
        args = arguments(self.model,self.out)
        result = MODEL["onboard"](args)
        self.assertEqual(result["status"],"needs_input")
        self.assertEqual(len(result["source"]["missing"]),2)
        (self.model/"config.json").unlink()
        self.assertEqual(len(MODEL["onboard"](args)["source"]["missing"]),3)
        put(self.model/"config.json",self.cfg)
        args.register = True
        with self.assertRaisesRegex(ValueError,"missing model inputs"):
            MODEL["onboard"](args)
        self.assertFalse(self.out.exists())
        args.docker_kit = self.root/"kit"
        with self.assertRaisesRegex(ValueError,"use Direct"):
            MODEL["onboard"](args)

    def test_single_file_rejects_second_export_and_conflicting_sides(self):
        export(self.model,self.tensors)
        args = arguments(self.model/"model.safetensors",self.out,"--metadata",self.meta)
        with self.assertRaisesRegex(ValueError,"isolate"):
            MODEL["onboard"](args)
        (self.model/"config.json").rename(self.meta/"config.json")
        self.assertEqual(MODEL["onboard"](args)["status"],"preview")
        (self.meta/"model.bin").touch()
        with self.assertRaisesRegex(ValueError,"isolate"):
            MODEL["onboard"](args)

    def test_optimize_plan_reuses_preview(self):
        export(self.model,self.tensors,2)
        folder = self.root/"adapter"
        lora_export(folder,4)
        audio = self.root/"audio"
        audio.mkdir()
        with wave.open(str(audio/"sample.wav"),"wb") as out:
            out.setparams((1,2,16000,0,"NONE","NONE"))
            out.writeframes(bytes(64000))
        args = AUTO["options"]([str(self.model),str(audio),"--metadata",str(self.meta),"--adapter",str(folder),
                                "--plan","--out",str(self.out)])
        result = AUTO["execute"](args)
        self.assertEqual(result["source"]["hf_assembly"]["weight_files"],2)
        self.assertEqual(result["source"]["adapter"]["targets"],1)
        self.assertFalse(result["source"]["adapter_verified"])
        self.assertFalse(result["device_test_requested"] or self.out.exists())

    def fake_direct(self, home, calls, registry="models"):
        target = home/registry/KEY
        def invoke(a,label,cmd):
            calls.append(label)
            if label=="register":
                target.mkdir(parents=True,exist_ok=True)
                (target/"model.json").touch()
                return 0,dict(ok=True,registered=str(target),model_id=KEY,verified_source_sha256=a.expect_sha256)
            self.assertEqual(cmd[cmd.index("--registered")+1],target)
            self.assertEqual(cmd[cmd.index("--expect-id")+1],KEY)
            return 0,dict(model_id=KEY,geometry=asdict(GEOM),prompts={"en":[]},operator_trials=[],
                          performance=dict(profiles=[],blocked_by=[]),plan=dict(weights_sha256="4"*64))
        return invoke

    def test_model_store_can_use_another_volume_without_moving_runtime_or_tuning(self):
        export(self.model,self.tensors,2)
        self.trainer()
        store = self.root/"fast volume"
        default = self.root/"home"
        calls = []
        def invoke(a, label, command):
            if label=="register":
                self.assertEqual(command[:3],["app","--","register"])
                self.assertEqual(command[command.index("--registry")+1],store/"models")
                self.assertEqual(command[command.index("--languages")+1],"en")
            rc, reply = self.fake_direct(store,calls)(a,label,command)
            if label=="register":
                reply["root"] = reply.pop("registered")
            return rc,reply
        def run(register):
            args=self.args("--model-store",store,"--languages","en",register=register)
            return MODEL["onboard"](args,invoke)
        with patch.dict(os.environ,{"ASCENDVOX_HOME":str(default)}):
            run(False)
            self.assertFalse(store.exists())
            first=run(True)
            self.assertEqual(store.stat().st_mode & 0o777,0o700)
            self.assertEqual(Path(first["registered"]),store/"models"/KEY)
            self.assertFalse(first["source"]["base_registration_reused"])
            self.out=self.root/"again"
            again=run(True)
            self.assertTrue(again["source"]["base_registration_reused"])
            self.assertEqual(again["registered"],first["registered"])
            self.assertEqual(calls,["register","inspect","inspect"])
            self.assertFalse(default.exists())

    def test_reuse_requires_identical_sources_and_rechecks_registration(self):
        export(self.model,self.tensors,2)
        self.trainer()
        home = self.root/"custom"
        home.mkdir(mode=0o700)
        calls = []
        invoke = self.fake_direct(home,calls)
        def run(*extra):
            self.out = self.root/str(len(calls))
            calls.append("start")
            return MODEL["onboard"](self.args(*extra,register=True),invoke)["source"]
        with patch.dict(os.environ,{"ASCENDVOX_HOME":str(home)}):
            self.assertFalse(run()["base_registration_reused"])
            (self.model/"optimizer.pt").write_bytes(b"new optimizer state")
            with patch("os.link",side_effect=AssertionError("no staging on hit")):
                second = run("--expect-base-id",KEY)
            self.assertTrue(second["base_registration_reused"])
            self.assertEqual(second["hf_assembly"]["copied_bytes"],0)
            self.assertEqual(calls,["start","register","inspect","start","inspect"])
            shard = next(self.model.glob("*.safetensors"))
            original = shard.stat()
            data = shard.read_bytes()
            shard.write_bytes(data[:-1]+b"1")
            os.utime(shard,ns=(original.st_atime_ns,original.st_mtime_ns))
            self.assertFalse(run()["base_registration_reused"])
            (self.meta/"tokenizer.json").write_text((self.meta/"tokenizer.json").read_text()+" ")
            self.assertFalse(run()["base_registration_reused"])
            self.assertFalse(run("--languages","en")["base_registration_reused"])
            (home/"models"/KEY/"model.json").unlink()
            self.assertFalse(run()["base_registration_reused"])
            with self.assertRaisesRegex(ValueError,"wrong base model"):
                run("--expect-base-id","wsp-"+"8"*64)

    def test_default_home_and_existing_single_file_pin_read_once(self):
        export(self.model,self.tensors)
        for p in self.meta.iterdir():
            p.rename(self.model/p.name)
        weight = self.model/"model.safetensors"
        pin = hashlib.sha256(weight.read_bytes()).hexdigest()
        home = self.root/".local/share/ascendvox"
        home.mkdir(mode=0o700,parents=True)
        calls = []
        invoke = self.fake_direct(home,calls)
        def run(name):
            opts = arguments(self.model,self.root/name,"--expect-sha256",pin,register=True)
            return MODEL["onboard"](opts,invoke)["source"]["base_registration_reused"]
        with patch.dict(os.environ,{"HOME":str(self.root)},clear=True), \
                patch.object(MODEL["REG"],"digest",wraps=MODEL["REG"].digest) as digest:
            self.assertFalse(run("first"))
            self.assertNotIn(weight,[call.args[0] for call in digest.call_args_list])
            self.assertTrue(run("second"))
            self.assertEqual(sum(call.args[0]==weight for call in digest.call_args_list),1)
            stamps = MODEL["REG"].source_stamp(self.model)
            with patch.object(MODEL["REG"],"source_stamp",side_effect=[stamps,OSError("unavailable")]):
                self.assertFalse(run("unavailable"))
            weight.write_bytes(weight.read_bytes()[:-1]+b"1")
            with self.assertRaisesRegex(ValueError,"SHA256 mismatch"):
                run("changed")
            self.assertEqual(calls,["register","inspect","inspect","register","inspect"])

    def test_recover_one_matching_registration_before_publication(self):
        export(self.model,self.tensors)
        for path in self.meta.iterdir():
            path.rename(self.model/path.name)
        home = self.root/"direct"
        home.mkdir(mode=0o700)
        target = home/"models"/KEY
        snap = target/"snapshot"
        snap.mkdir(parents=True)
        for name in (*MODEL["REG"].AUX,MODEL["REG"].WEIGHTS):
            (snap/name).touch()
        spec = dict(geometry=asdict(GEOM),vocab=51864,tied=True,multilingual=False,prompts={"en":[]})
        put(target/"model.json",dict(model_id=KEY,spec=spec))
        pin = hashlib.sha256((self.model/"model.safetensors").read_bytes()).hexdigest()
        index = home/"source-index-v1"
        calls = []
        direct = self.fake_direct(home,calls)
        def invoke(a,label,cmd):
            if label=="check-source":
                calls.append(label)
                self.assertEqual(cmd,["app","--","register","--verify-only","--source",self.model,
                                      "--expect-id",KEY,"--expect-sha256",pin,"--languages","en"])
                if a.out.name=="different":
                    (a.out/"check-source.log").write_text("Cannot register model: "+MODEL["REG"].MISMATCH)
                    raise AUTO["SWEEP"]["Incomplete"]("different model")
                if a.out.name=="busy":
                    raise AUTO["SWEEP"]["Incomplete"]("busy")
                return 0,dict(model_id=KEY,check="source_only",weights_verified=True,
                              published=False,verified_source_sha256=pin)
            if label=="inspect" and a.out.name=="bad":
                return 1,{}
            if label=="inspect" and a.out.name=="changed":
                with (self.model/"tokenizer.json").open("ab") as stream:
                    stream.write(b" ")
            return direct(a,label,cmd)
        def run(name,*extra):
            calls.clear()
            a = arguments(self.model,self.root/name,"--expect-sha256",pin,"--languages","en",*extra,register=True)
            return MODEL["onboard"](a,invoke)["source"]
        with patch.dict(os.environ,{"ASCENDVOX_HOME":str(home)}):
            with self.assertRaisesRegex(AUTO["SWEEP"]["Incomplete"],"busy"):
                run("busy")
            with self.assertRaisesRegex(ValueError,"verify the selected"):
                run("bad")
            with self.assertRaisesRegex(ValueError,"changed during inspection"):
                run("changed")
            self.assertFalse(index.exists())
            first = run("first")
            self.assertTrue(first["base_registration_recovered"] and first["base_registration_reused"])
            self.assertEqual(calls,["check-source","inspect"])
            entry, = index.glob("*.json")
            self.assertEqual(json.loads(entry.read_bytes()),dict(source_sha256=entry.stem,model_id=KEY))
            with patch.object(Path,"iterdir",autospec=True,side_effect=Path.iterdir) as scan:
                self.assertTrue(run("again")["base_registration_reused"])
            self.assertNotIn(home/"models",[call.args[0] for call in scan.call_args_list])
            self.assertEqual(calls,["inspect"])
            entry.unlink()
            self.assertFalse(run("different")["base_registration_reused"])
            self.assertEqual(calls,["check-source","register","inspect"])
            entry.unlink()
            self.assertFalse(run("explicit","--expect-base-id",KEY)["base_registration_reused"])
            self.assertEqual(calls,["register","inspect"])

    def test_recover_never_infers_languages_or_chooses_between_fine_tunes(self):
        home = self.root/"direct"
        a = arguments(self.model,self.root/"new")
        a.hf_layout = None
        languages = ["de","en","es","fr","zh"]
        a.preview = dict(source_format="hf-safetensors",geometry=asdict(GEOM),vocab_size=51866,
                         projection_tied=True,is_multilingual=True,languages=languages+["zu"])
        for digit in "12":
            target = home/("lv3-"+digit*64)
            snap = target/"snapshot"
            snap.mkdir(parents=True)
            for name in (*MODEL["REG"].AUX,MODEL["REG"].WEIGHTS):
                (snap/name).touch()
            spec = dict(geometry=asdict(GEOM),vocab=51866,tied=True,prompts=dict.fromkeys(languages,[]))
            put(target/"model.json",dict(model_id=target.name,spec=spec))
            if digit=="1":
                self.assertIsNone(MODEL["matching_base"](a,home))
                a.languages = a.preview["languages"] = languages
                self.assertEqual(MODEL["matching_base"](a,home),target)
        self.assertIsNone(MODEL["matching_base"](a,home))

    def test_same_importer_across_launcher_updates(self):
        export(self.model,self.tensors)
        home = self.root/"custom"
        home.mkdir(mode=0o700)
        calls = []
        invoke = self.fake_direct(home,calls)
        with patch.dict(os.environ,{"ASCENDVOX_HOME":str(home)}):
            launcher = self.root/"start.sh"
            for i, (pin, reuse) in enumerate([("a",False),("a",True),("b",False)]):
                launcher.write_text(f"# version {i}")
                self.out = self.root/str(i)
                a = self.args("--importer",pin*64,register=True)
                a.launcher = launcher
                result = MODEL["onboard"](a,invoke)
                self.assertIs(result["source"]["base_registration_reused"],reuse)
        self.assertEqual(calls,["register","inspect","inspect","register","inspect"])

    def test_index_failure_does_not_block_and_failed_inspection_is_not_cached(self):
        export(self.model,self.tensors)
        calls = []
        home = self.root/"direct"
        home.mkdir(mode=0o700)
        invoke = self.fake_direct(home,calls)
        index = home/"source-index-v1"
        with patch.dict(os.environ,{"ASCENDVOX_HOME":str(home)}):
            def failed(a,label,cmd):
                return (1,{}) if label=="inspect" else invoke(a,label,cmd)
            with self.assertRaisesRegex(ValueError,"could not verify"):
                MODEL["onboard"](self.args(register=True),failed)
            self.assertFalse(index.exists())
            self.out = self.root/"changed"
            def changed(a,label,cmd):
                if label=="register":
                    (self.meta/"tokenizer.json").write_bytes(b"{}")
                return invoke(a,label,cmd)
            with self.assertRaisesRegex(ValueError,"changed during registration"):
                MODEL["onboard"](self.args(register=True),changed)
            self.assertFalse(index.exists())
            put(self.meta/"tokenizer.json",dict(model=dict(type="BPE"),added_tokens=[]))
            self.out = self.root/"unavailable"
            index.touch()
            self.assertTrue(MODEL["onboard"](self.args(register=True),invoke)["weights_verified"])

    def test_lora_offline_compatibility_and_standalone_diagnostic(self):
        export(self.model,self.tensors)
        folder = self.root/"adapter"
        lora_export(folder,4)
        self.assertEqual(MODEL["onboard"](arguments(folder,self.out))["status"],"needs_input")
        result = MODEL["onboard"](self.args("--adapter",folder))
        detail = result["source"]["adapter"]
        self.assertEqual((detail["targets"],detail["rank"],detail["source_dtypes"]),(1,2,{"F16":2}))
        self.assertFalse(result["source"]["adapter_verified"] or self.out.exists())
        config = folder/"adapter_config.json"
        valid = json.loads(config.read_bytes())
        for changes in (dict(r=3),dict(target_modules=["lm_head"]),dict(use_dora=True),
                        dict(base_model_name_or_path="openai/whisper-tiny.en"),dict(bias="lora_only")):
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                put(config,dict(valid,**changes))
                MODEL["onboard"](self.args("--adapter",folder,register=True),invoke=self.fail)
        self.assertFalse(self.out.exists())

    def test_lora_language_subset_cannot_change_base_geometry(self):
        folder = self.root/"adapter"
        model = PREVIEW["describe"](PREVIEW["Shape"](384,4,4,6,6,1536,1536,80),51865,True)
        model.update(is_multilingual=True,languages=["en"])
        lora_export(folder,384,torch=True,declared="openai/whisper-tiny")
        args = self.args("--adapter",folder)
        self.assertEqual(PREVIEW["adapter_preview"](args,model)["adapter_format"],"torch-zip")
        lora_export(folder,384,torch=True,declared="openai/whisper-tiny.en")
        with self.assertRaisesRegex(ValueError,"declared OpenAI base differs"):
            PREVIEW["adapter_preview"](args,model)
        self.assertEqual(PREVIEW["adapter_preview"](args,{})["check"],"defer_to_registration")

    def test_lora_trainer_keeps_only_two_files(self):
        export(self.model,self.tensors)
        folder = self.root/"checkpoint-200"
        lora_export(folder,4)
        files = {p.name:p.read_bytes() for p in folder.iterdir()}
        (folder/"optimizer.pt").write_bytes(b"not a torch file")
        args = self.args("--adapter",folder)
        with self.assertRaisesRegex(ValueError,"ambiguous training"):
            MODEL["hint"](args)
        (folder/"trainer_state.json").touch()
        (folder/"rng_state_1.pth").touch()
        MODEL["hint"](args)
        self.assertEqual(len(args.preview["adapter"]["ignored_training_files"]),3)
        self.assertEqual(args.preview["adapter"]["temporary_bytes"],sum(map(len,files.values())))
        args.out.mkdir()
        with PREVIEW["adapter_input"](args) as stage:
            self.assertEqual({p.name:p.read_bytes() for p in stage.iterdir()},files)
        self.assertEqual(list(args.out.iterdir()),[])
        for name in ("tokenizer.json","other.safetensors","other.py","adapter_model.bin"):
            with self.subTest(name=name),self.assertRaises(ValueError):
                (folder/name).touch()
                MODEL["hint"](args)
            (folder/name).unlink()
        lora_export(folder,4,direction=-1)
        with self.assertRaisesRegex(ValueError,"changed since preview"):
            with PREVIEW["adapter_input"](args):
                self.fail("adapter was replaced")

    def test_lora_index_only_after_successful_inspection(self):
        export(self.model,self.tensors)
        folder,home = self.root/"adapter",self.root/"direct"
        lora_export(folder,4)
        home.mkdir(mode=0o700)
        calls = []
        base = self.fake_direct(home,calls)
        result_id = "wsp-"+"7"*64
        adapter_id = "lora-"+"4"*64
        proof = dict(base_id=KEY,adapter_id=adapter_id,adapter_sha256="5"*64,targets=1,
                     adapter_format="safetensors",training_base_provenance_verified=False)
        def invoke(a,label,cmd):
            if label=="register":
                return base(a,label,cmd)
            calls.append(label)
            if label=="check-adapter":
                self.assertIn("--check",cmd)
                return 0,dict(proof,merged=False,check="structure_and_file_digests")
            if label=="merge-adapter":
                self.assertEqual(cmd[cmd.index("--expect-adapter-id")+1],adapter_id)
                root = cmd[cmd.index("--registry")+1]/result_id
                self.assertEqual(root.parent,home/"adapted-models")
                root.mkdir(parents=True,exist_ok=True)
                (root/"model.json").touch()
                return 0,dict(proof,model_id=result_id,root=str(root),changed=True,merged=True,
                              weights_sha256="8"*64,numeric_changes=8,signed_zero_changes=0,
                              weight_transform="merge",warnings=[])
            self.assertEqual(cmd[cmd.index("--expect-id")+1],result_id)
            if a.out.name=="fail":
                return 1,{}
            if a.out.name=="replace":
                lora_export(folder,4,direction=-1)
            pin = "9"*64 if a.out.name=="mismatch" else "8"*64
            return 0,dict(model_id=result_id,geometry=asdict(GEOM),prompts={"en":[]},operator_trials=[],
                          performance=dict(profiles=[],blocked_by=[]),plan=dict(weights_sha256=pin))
        def run(name):
            self.out = self.root/name
            calls.clear()
            return MODEL["onboard"](self.args("--adapter",folder,register=True),invoke)
        with patch.dict(os.environ,{"ASCENDVOX_HOME":str(home)}):
            with self.assertRaisesRegex(ValueError,"verify the selected"):
                run("fail")
            self.assertFalse((home/"adapter-index-v1").exists())
            first = run("first")
            self.assertFalse(first["adapter"]["registration_reused"])
            again = run("again")
            self.assertTrue(again["adapter"]["registration_reused"])
            self.assertEqual(calls,["check-adapter","inspect"])
            self.assertEqual(again["registered"],first["registered"])
            with self.assertRaisesRegex(ValueError,"already includes"):
                MODEL["onboard"](arguments(again["registered"],self.root/"double","--adapter",folder))
            with self.assertRaisesRegex(ValueError,"different merged weights"):
                run("mismatch")
            with self.assertRaisesRegex(ValueError,"changed during registration"):
                run("replace")

    def test_old_local_adapter_receipt(self):
        folder = self.root/"older"
        model = folder/"adapted"/KEY
        model.mkdir(parents=True)
        self.assertFalse(MODEL["already_adapted"](model))
        put(folder/"merge-adapter.json",dict(merged=True,model_id=KEY,root=str(model)))
        self.assertTrue(MODEL["already_adapted"](model))
        self.assertFalse(MODEL["already_adapted"](model.parent/("wsp-"+"1"*64)))

    def ct2_fixture(self):
        ct = PREVIEW["ct2"]
        model = self.model/"model.bin"
        # One genuine CT2 v6 scalar. Only the expansion into a full model is mocked.
        model.write_bytes(ct.PREAMBLE.pack(6,12,b"WhisperSpec\0",3,1)+
                          struct.pack("<H2sBBIbI",2,b"x\0",0,1,1,0,0))
        cfg = dict(self.cfg, vocab_size=51865, tie_word_embeddings=True)
        params = {k:ct.Tensor(model,0,"F16",None,shape) for k,shape in GEOM.tensors(51865,True).items()}
        words = list(map(str,range(51865)))
        words[50256:50261] = ["","<|endoftext|>","<|startoftranscript|>","<|en|>","<|fr|>"]
        put(self.model/"vocabulary.json",words)
        put(self.model/"config.json",dict(lang_ids=[50260]))
        tok = self.meta/"tokenizer.json"
        put(tok,dict(model=dict(type="BPE",vocab={word:i for i,word in enumerate(words)})))
        pin = hashlib.sha256(tok.read_bytes()).hexdigest()
        extra = ["--ct2-tokenizer",tok,"--expect-tokenizer-sha256",pin]
        return words, extra, patch.object(ct,"unpack",return_value=(cfg,params))

    def test_ct2_id_map_lang_ids_and_pinned_tokenizer(self):
        words,extra,unpack = self.ct2_fixture()
        with unpack:
            self.assertEqual(MODEL["onboard"](arguments(self.model,self.out))["status"],"needs_input")
            result = MODEL["onboard"](arguments(self.model,self.out,*extra))
            self.assertEqual(result["source"]["languages"],["fr"])
            self.assertTrue(result["source"]["tokenizer_ids_checked"])
            self.assertFalse(result["weights_verified"])
            with self.assertRaisesRegex(ValueError,"unavailable"):
                MODEL["onboard"](arguments(self.model,self.out,*extra,"--languages","en"))
            with self.assertRaisesRegex(ValueError,"SHA256 mismatch"):
                MODEL["onboard"](arguments(self.model,self.out,*extra[:-1],"0"*64))
            words[0],words[1] = words[1],words[0]
            put(self.model/"vocabulary.json",words)
            with self.assertRaisesRegex(ValueError,"tokenizer IDs differ"):
                MODEL["onboard"](arguments(self.model,self.out,*extra))
            put(self.model/"config.json",dict(lang_ids=[50260,50260]))
            with self.assertRaisesRegex(ValueError,"invalid CT2 language"):
                MODEL["onboard"](arguments(self.model,self.out,*extra))

    def test_hub_ct2_vocabulary_tokenizer_and_reuse(self):
        words,extra,unpack = self.ct2_fixture()
        folder = self.snapshot(*self.model.iterdir(),self.meta/"tokenizer.json")
        (folder/"README.md").symlink_to("../../blobs/"+"0"*40)
        home,calls = self.root/"direct",[]
        home.mkdir(mode=0o700)
        invoke = self.fake_direct(home,calls)
        def check(*opts):
            return MODEL["onboard"](arguments(folder,self.out,*opts))["source"]
        def run(name):
            pin = (folder/"model.bin").resolve().name
            a = arguments(folder,self.root/name,"--expect-sha256",pin,register=True)
            return MODEL["onboard"](a,invoke)["source"]["base_registration_reused"]
        with unpack,patch.dict(os.environ,{"ASCENDVOX_HOME":str(home)}):
            source = check()
            self.assertEqual((source["source_format"],source["languages"]),("ctranslate2-v6",["fr"]))
            self.assertTrue(source["tokenizer_ids_checked"])
            self.assertFalse(self.out.exists())
            with self.assertRaisesRegex(ValueError,"cannot override"):
                check(*extra)
            self.assertFalse(run("first"))
            self.assertTrue(run("again"))
            self.assertEqual(calls,["register","inspect","inspect"])
            put((folder/"config.json").resolve(),dict(lang_ids=[50259]))
            self.assertFalse(run("changed"))
            (folder/"vocabulary.txt").write_text("\n".join(words)+"\n")
            with self.assertRaisesRegex(ValueError,"one vocabulary"):
                check()
            (folder/"vocabulary.json").unlink()
            self.assertEqual(check()["languages"],["en"])
            (folder/"vocabulary.txt").unlink()
            self.assertIn("CT2 vocabulary.txt or vocabulary.json",check()["missing"])
            for name in ("pytorch_model.bin","extra.safetensors.part","Tokenizer.json","custom.py"):
                (folder/name).touch()
                with self.subTest(name=name),self.assertRaisesRegex(ValueError,"mixed or unsupported"):
                    check()
                (folder/name).unlink()

    def test_ct2_pinned_tokenizer_in_private_store_binds_only_selected_files(self):
        _,extra,unpack = self.ct2_fixture()
        hub = self.snapshot(*self.model.iterdir())
        store, tok = self.root/"my store", extra[1]
        calls = []
        def invoke(a,label,cmd):
            calls.append(label)
            target = store/"models"/KEY
            if label=="register":
                self.assertEqual(cmd[cmd.index("--registry")+1],store/"models")
                self.assertEqual(cmd[cmd.index("--ct2-tokenizer")+1],tok)
                target.mkdir(parents=True,exist_ok=True)
                (target/"model.json").touch()
                return 0,dict(root=str(target),model_id=KEY,verified_source_sha256=a.expect_sha256)
            self.assertEqual(label,"inspect")
            if a.out.name=="during":
                tok.write_bytes(tok.read_bytes()+b" ")
            return self.fake_direct(store,[])(a,label,cmd)

        def run(name,token_pin=None,weight_pin=None):
            calls.clear()
            opts = [*extra[:-1],token_pin or extra[-1],"--model-store",store]
            if weight_pin:
                opts += ["--expect-sha256",weight_pin]
            a = arguments(hub,self.root/name,*opts,register=True)
            return MODEL["onboard"](a,invoke)["source"]

        weight = MODEL["REG"].digest((hub/"model.bin").resolve())
        with unpack:
            first = run("first")
            self.assertFalse(first["base_registration_reused"])
            self.assertEqual(calls,["register","inspect"])
            (self.meta/"unrelated.bin").write_bytes(b"other model")
            result = run("repeat",weight_pin=weight)
            self.assertEqual(calls,["inspect"])
            self.assertTrue(result["base_registration_reused"])
            self.assertEqual(result["hf_assembly"]["hardlinked_weight_files"],0)
            self.assertEqual(result["hf_assembly"]["copied_bytes"],0)
            with self.assertRaisesRegex(ValueError,"changed during inspection"):
                run("during")
            with self.assertRaisesRegex(ValueError,"tokenizer SHA256 mismatch"):
                run("stale")
            self.assertFalse(calls)
            # An equally valid but byte-distinct tokenizer must not hit the old index.
            different = MODEL["REG"].digest(tok)
            self.assertFalse(run("new",different)["base_registration_reused"])
            self.assertEqual(calls,["register","inspect"])
            self.assertTrue(run("repeat-new",different)["base_registration_reused"])
            self.assertEqual(calls,["inspect"])
            self.assertEqual(len(list((store/"source-index-v1").glob("*.json"))),2)

    def test_ct2_existing_directory_needs_source_replay_before_indexing(self):
        _,extra,unpack = self.ct2_fixture()
        store = self.root/"store"
        target = store/"models"/KEY
        snap = target/"snapshot"
        store.mkdir(mode=0o700)
        snap.mkdir(parents=True)
        for name in (*MODEL["REG"].AUX,MODEL["REG"].WEIGHTS):
            (snap/name).touch()
        spec = dict(geometry=asdict(GEOM),vocab=51865,tied=True,multilingual=True,prompts={"fr":[]})
        put(target/"model.json",dict(model_id=KEY,spec=spec))
        calls = []
        def invoke(a,label,cmd):
            calls.append(label)
            if label=="check-source":
                self.assertEqual(cmd,["app","--","register","--verify-only","--source",self.model,
                                      "--expect-id",KEY,*extra])
                return 0,dict(model_id=KEY,check="source_only",weights_verified=True,
                              published=False,verified_source_sha256=None)
            self.assertEqual(label,"inspect")
            return self.fake_direct(store,[])(a,label,cmd)
        def run(name):
            calls.clear()
            args = arguments(self.model,self.root/name,"--model-store",store,*extra,register=True)
            return MODEL["onboard"](args,invoke)["source"]
        with unpack:
            recovered = run("recovered")
            self.assertTrue(recovered["base_registration_reused"] and recovered["base_registration_recovered"])
            self.assertEqual(calls,["check-source","inspect"])
            self.assertTrue(run("indexed")["base_registration_reused"])
            self.assertEqual(calls,["inspect"])

    def test_hub_ct2_external_pin_uses_regular_files_and_output_local_registry(self):
        _,extra,unpack = self.ct2_fixture()
        folder = self.snapshot(*self.model.iterdir())
        calls,stages = [],[]
        def invoke(a,label,cmd):
            if label=="register":
                self.assertEqual(cmd[:4],["app","--","register","--source"])
                stage = cmd[4]
                stages.append(stage)
                self.assertEqual(cmd[5:],["--registry",a.out/"registry",*extra])
                self.assertEqual({p.name for p in stage.iterdir()},{p.name for p in folder.iterdir()})
                self.assertTrue(all(p.is_file() and not p.is_symlink() for p in stage.iterdir()))
                return 0,dict(root=str(a.out/"registry"/KEY),model_id=KEY)
            return self.fake_direct(a.out,calls,"registry")(a,label,cmd)
        with unpack:
            self.assertEqual(MODEL["onboard"](arguments(folder,self.out))["status"],"needs_input")
            with self.assertRaisesRegex(ValueError,"SHA256 mismatch"):
                MODEL["onboard"](arguments(folder,self.out,*extra[:-1],"0"*64))
            for out in (self.out,self.root/"again"):
                source = MODEL["onboard"](arguments(folder,out,*extra,register=True),invoke)["source"]
                self.assertEqual(source["tokenizer"],"pinned_external")
                self.assertFalse(source["base_registration_reused"])
            self.assertEqual(len(stages),2)
            self.assertFalse(any(stage.exists() for stage in stages))
            (folder/"model.bin").resolve().write_bytes(b"truncated")
            with self.assertRaisesRegex(ValueError,"truncated CT2"):
                MODEL["onboard"](arguments(folder,self.out,*extra))


if __name__ == "__main__":
    unittest.main()
