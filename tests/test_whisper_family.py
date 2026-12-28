"""Whisper geometry and native dispatch boundaries, standard library only."""
import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
# Importers already selected a source tree or a staged runtime. Changing their
# search order here can silently test the working tree in place of the bundle.
if __name__ == "__main__":
    cli = argparse.ArgumentParser(add_help=False)
    cli.add_argument("--stage", type=Path)
    flags, args = cli.parse_known_args()
    sys.path.insert(0, str(flags.stage / "app" if flags.stage else ROOT))
from models.whisper.operators import blockers, fc1_trial
from models.whisper import registry
from models.whisper.registry import describe, SAFE_ID, timing_heads
from models.whisper.shape import ABI, Shape, execution_plan, identity


def geometry(width, encoder, decoder=None, mels=80):
    return Shape(width, encoder, decoder or encoder, width//64, width//64,
                 width*4, width*4, mels)


def card(g, english=False, vocab=51866):
    spec = dict(geometry=asdict(g), vocab=vocab, tied=True, space=220,
                eos=50256 if english else 50257, first=[220], suppress=[],
                prompts={"en": [50257, 50362] if english else [50258, 50259, 50360, 50364]},
                lexical_extensions=[])
    if english:
        spec["multilingual"] = False
    return describe(spec, g, {"model.safetensors": "b"*64})


class Geometry(unittest.TestCase):
    def test_whisper_processor_layouts(self):
        from models.whisper.input_files import model_files
        proc=dict(feature_extractor_type="WhisperFeatureExtractor",feature_size=80,
                  sampling_rate=16000,hop_length=160,n_fft=400,chunk_length=30)
        doc=dict(processor_class="WhisperProcessor",feature_extractor=proc)
        with model_files({"processor_config.json":registry.canonical(doc)}) as root:
            notices=[]
            self.assertEqual(registry.read_hf_processor(root,notices),proc)
            self.assertEqual(notices,["whisper_processor_feature_extractor"])
            flat=root/"preprocessor_config.json"
            self.assertFalse(flat.exists())
            flat.write_bytes(registry.canonical(dict(proc,dither=0.0)))
            self.assertEqual(registry.read_hf_processor(root),dict(proc,dither=0.0))
            flat.write_bytes(registry.canonical(dict(proc,sampling_rate=8000)))
            with self.assertRaisesRegex(ValueError,"conflicting"):
                registry.read_hf_processor(root)
            flat.write_bytes(registry.canonical(proc))
            for invalid in (dict(doc,processor_class="Other"),dict(doc,feature_extractor=None),
                            dict(doc,feature_extractor=dict(proc,auto_map={"x":"unsafe"}))):
                (root/"processor_config.json").write_bytes(registry.canonical(invalid))
                with self.assertRaises(ValueError):
                    registry.read_hf_processor(root)

    def test_alignment_table_from_fine_tune_and_conflicts(self):
        g=geometry(384,4)
        def table(a,b):
            return registry.alignment_table(a,b,g,True,51865)
        heads=[[0,2],[2,4]]
        chosen=dict(alignment_heads=heads)
        self.assertIsNone(table({},dict(alignment_heads=[])))
        self.assertEqual(table(chosen,{}),heads)
        self.assertEqual(table({},chosen),heads)
        self.assertEqual(table(chosen,chosen),heads)
        for bad in ([[4,1]],[[0,6]],False,[[0,2],[2,4.0]]):
            with self.assertRaises(ValueError):
                table(dict(alignment_heads=bad),{})
        with self.assertRaisesRegex(ValueError,"conflicting"):
            table(chosen,dict(alignment_heads=[[0,1]]))
        def summary(merges):
            return registry.metadata_summary({"generation_config.json":{},
                    "tokenizer.json":{"model":{"merges":merges}}},g)
        self.assertEqual(summary(["Ġ t","Ġ a"]),summary([["Ġ","t"],["Ġ","a"]]))
        self.assertNotEqual(summary(["Ġ t","Ġ a"]),summary(["Ġ a","Ġ t"]))
        self.assertEqual(summary([])["alignment_head_count"],12)

    def test_bpe_sidecar_order_and_representation(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)/"merges.txt"
            path.write_bytes("#version: 0.2\r\nĠ t\r\nĠ a\r\n".encode())
            registry.check_merge_file(path,["Ġ t","Ġ a"])
            registry.check_merge_file(path,[["Ġ","t"],["Ġ","a"]])
            for mismatch in (["Ġ a","Ġ t"],["Ġ a"],["Ġ t","Ġ b"],[]):
                with self.assertRaisesRegex(ValueError,"BPE merge"):
                    registry.check_merge_file(path,mismatch)

    def test_distilled_english_rejects_unknown_head_tables(self):
        student=geometry(768,12,4)
        teacher=geometry(768,12)
        old=[[6,6],[7,0],[7,3],[7,8],[8,2],[8,5],[8,7],[9,0],[9,4],[9,8],
             [9,10],[10,0],[10,1],[10,2],[10,3],[10,6],[10,11],[11,2],[11,4]]
        notices=[]
        self.assertEqual(timing_heads(teacher,old,False,51864,notices),old)
        self.assertEqual(notices,[])
        actual=timing_heads(student,old,False,51864,notices)
        self.assertEqual(actual,[[layer,head] for layer in (2,3) for head in range(12)])
        self.assertEqual(len(notices),1)
        self.assertEqual(timing_heads(student,actual,False,51864,notices),actual)
        self.assertEqual(len(notices),1)
        for heads in (old[:-1],old+[[2,1]],[[1,0],[1,0]],[[1,12]],[[True,1]],[[6,2]],False):
            with self.assertRaises(ValueError):
                timing_heads(student,heads,False,51864)
        for geom,multi,vocab in ((student,True,51864),(student,False,51865),
                                 (geometry(768,12,2),False,51864)):
            with self.assertRaises(ValueError):
                timing_heads(geom,old,multi,vocab)

    def test_whisper_geometries_and_actual_tensor_shapes(self):
        cases = [(384,4,4,80,"tiny"), (512,6,6,80,"base"), (768,12,12,80,"small"),
                 (1024,24,24,80,"medium"), (1280,32,32,80,"large-v1/v2"),
                 (1280,32,32,128,"large-v3"), (1280,32,4,128,"large-v3-turbo"),
                 (768,12,4,80,"small-decoder-4"), (1024,24,2,80,"medium-decoder-2"),
                 (1280,32,2,80,"large-v1/v2-decoder-2"), (1280,32,2,128,"large-v3-decoder-2")]
        for width, enc, dec, mels, family in cases:
            with self.subTest(family=family):
                g = geometry(width, enc, dec, mels)
                self.assertEqual(g, Shape.parse(dict(model_type="whisper", **asdict(g))))
                self.assertEqual(g.family(), family)
                tensors = g.tensors(51866)
                self.assertEqual(tensors["model.encoder.conv1.weight"], (width,mels,3))
                self.assertEqual(tensors[f"model.decoder.layers.{dec-1}.fc2.weight"], (width,width*4))
                self.assertNotIn(f"model.decoder.layers.{dec}.fc2.weight", tensors)
                self.assertNotIn("proj_out.weight", tensors)
                self.assertEqual(g.tensors(51866,False)["proj_out.weight"], (51866,width))
                rec = card(g)
                plan = execution_plan(rec)
                self.assertTrue(SAFE_ID.fullmatch(rec["model_id"]))
                self.assertEqual(plan["cache"]["cross"], [dec,2,1,width//64,1500,64])
                self.assertEqual(plan["graphs"]["encoder_input"], [1,mels,3000])
                self.assertEqual(plan["operators"]["encoder_fc1"], [width,width*4])
                candidate=fc1_trial(g,"910B3")
                self.assertTrue(candidate["eligible"])
                self.assertFalse(candidate["device_verified"])
                self.assertTrue(candidate["needs_calibration"])
                self.assertEqual(candidate["input"],[1,1500,width])
                self.assertEqual(plan["engine"], "direct" if g==ABI else "eager")
                self.assertEqual(execution_plan(rec, "cpu")["engine"], "eager")
                for name in ("short144","fast"):
                    self.assertEqual(bool(blockers(rec,name)), g!=ABI)
                if g!=ABI:
                    self.assertIn("native_geometry_mismatch",plan["selection"])
                    with self.assertRaisesRegex(ValueError, "ABI incompatible"):
                        execution_plan(rec,engine="direct")

    def test_dynamic_fc1_admission_does_not_widen_native_profiles(self):
        for g in (geometry(64,2,1), geometry(384,4,7), geometry(768,12,4,128),
                  replace(ABI,decoder_ffn_dim=1024), replace(ABI,max_source_positions=750),
                  replace(ABI,encoder_layers=33),replace(ABI,encoder_attention_heads=16)):
            trial=fc1_trial(g,"910B3")
            self.assertFalse(trial["eligible"])
            self.assertTrue(trial["blocked_by"])
        for g in (geometry(768,12,4),geometry(1280,32,2,128),geometry(512,6)):
            self.assertTrue(fc1_trial(g,"910B3")["eligible"])
            for profile in ("fast","short144","direct"):
                self.assertTrue(blockers(card(g),profile))
        self.assertFalse(fc1_trial(ABI,"cuda")["eligible"])
        self.assertTrue(fc1_trial(geometry(64,2,1),"cpu")["eligible"])

    def test_english_prompt_lengths_and_owner_isolation(self):
        g = geometry(384,4)
        en = card(g,True,51864)
        multi = card(g,False,51865)
        a,b = map(execution_plan,(en,multi))
        self.assertEqual((a["context"]["prompt"],b["context"]["prompt"]), (2,4))
        self.assertEqual(a["cache"]["self"][-2],258)
        self.assertNotEqual(a["graph_key"],b["graph_key"])
        self.assertIn("native_prompt_mismatch",a["selection"])
        self.assertTrue(en["model_id"].startswith("wsp-"))
        self.assertTrue(blockers(card(ABI,True), "fast"))

    def test_cpu_float32_reference_has_a_separate_graph(self):
        rec=card(geometry(384,4))
        narrow=execution_plan(rec,"cpu")
        wide=execution_plan(rec,"cpu",compute_type="float32")
        self.assertEqual(narrow["dtype"],"float16")
        self.assertEqual(wide["dtype"],"float32")
        self.assertEqual(wide["cpu_reference"],"fp16_storage_float32_compute")
        self.assertEqual(wide["model_id"],narrow["model_id"])
        self.assertNotEqual(wide["graph_key"],narrow["graph_key"])
        device_wide=execution_plan(rec,"910B3","eager",compute_type="float32")
        self.assertEqual(device_wide["npu_reference"],wide["cpu_reference"])
        self.assertNotIn("cpu_reference",device_wide)
        self.assertNotEqual(device_wide["graph_key"],wide["graph_key"])
        self.assertNotEqual(device_wide["graph_key"],execution_plan(rec,"910B3","eager")["graph_key"])
        for device,engine,dtype in (("cpu","direct","float32"),("910B3","direct","float32"),
                                    ("910B3","auto","float32"),
                                    ("cpu","eager","int8"),("910B3","auto","bfloat16")):
            with self.assertRaises(ValueError):
                execution_plan(rec,device,engine,compute_type=dtype)

    def test_invalid_and_ambiguous_configs(self):
        for changes in (dict(d_model=0),dict(encoder_attention_heads=False),dict(encoder_layers=1.0),
                        dict(encoder_layers=65),dict(num_mel_bins=96),dict(max_source_positions=1499),
                        dict(decoder_attention_heads=19),dict(encoder_attention_heads=11),dict(d_model=3),
                        dict(scale_embedding=True),dict(num_hidden_layers=4),dict(decoder_layers=-1),
                        dict(activation_function="silu"),dict(max_target_positions=4),dict(model_type="other")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                Shape.parse(dict(model_type="whisper",**asdict(ABI)) | changes)

    def test_native_identity_remains_content_addressed(self):
        d = card(ABI)
        name = d.pop("model_id")
        self.assertEqual(name, "lv3-"+identity(d))
        self.assertNotEqual(card(replace(ABI,decoder_layers=4))["model_id"], name)
        self.assertEqual(execution_plan(card(ABI))["tiling"]["shape"]["dec_depth"],32)


class Standalone(unittest.TestCase):
    """Exercise file routing and publication boundaries without torch or tokenizers."""
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name).resolve()
        self.meta=self.root/"metadata"
        self.meta.mkdir()
        self.file=self.root/"weights"/"model.safetensors"
        self.file.parent.mkdir()
        self.out=self.root/"registered"
        g=Shape(4,1,1,1,1,16,16,80)
        spec=card(g,True,51864)["spec"]
        fields={key:{} for key in registry.AUX}
        fields["tokenizer.json"]={"model":{"merges":["a b"]}}
        for key,obj in fields.items():
            (self.meta/key).write_text(json.dumps(obj))
        # No tokenizer dependency in this suite. The CPU reference test uses
        # actual HF and CT2 metadata, IDs, tensors and inference.
        self.metadata=self.enterContext(patch.object(registry,"read_metadata",return_value=(fields,spec,g)))
        # Only the block conversion needs NumPy for these synthetic, already-F16 tensors.
        self.enterContext(patch.object(registry,"convert_block",side_effect=lambda raw,kind: raw))
        size=0
        header={}
        for name,shape in g.tensors(spec["vocab"]).items():
            end=size+2*math.prod(shape)
            header[name]=dict(dtype="F16",shape=shape,data_offsets=[size,end])
            size=end
        raw=json.dumps(header).encode()
        raw+=b" "*(-len(raw)%8)
        self.file.write_bytes(len(raw).to_bytes(8,"little")+raw+bytes(size))

    def publish(self,**kwargs):
        return registry.register(self.file,self.out,metadata_root=self.meta,**kwargs)

    def test_complete_shard_sets_and_optional_size(self):
        source=self.meta
        filename="voice-a.safetensors"
        self.file.rename(source/filename)
        header,offset=registry.tensor_header(source/filename)
        size=(source/filename).stat().st_size-offset
        index=source/registry.INDEX
        mapping={k:filename for k in header}
        for obj in ({"weight_map":mapping},{"weight_map":mapping,"metadata":{"total_size":size}},
                    {"weight_map":mapping,"metadata":{"owner":"sample"}}):
            index.write_text(json.dumps(obj))
            self.assertEqual(registry.probe(source)["files"],1)
        for malformed in (None,[],{},{"weight_map":mapping,"metadata":["a"]},
                          *({"weight_map":mapping,"metadata":{"total_size":s}}
                            for s in (False,None,0,-1,float(size),str(size),size+1))):
            index.write_text(json.dumps(malformed))
            with self.subTest(doc=type(malformed)),self.assertRaisesRegex(ValueError,"shard index"):
                registry.probe(source)
        for bad in ("model-00001-of-00002.safetensors","voice-00000-of-00001.safetensors"):
            (source/filename).rename(source/bad)
            index.write_text(json.dumps({"weight_map":dict.fromkeys(mapping,bad)}))
            with self.assertRaisesRegex(ValueError,"numbered safetensors"):
                registry.probe(source)
            (source/bad).rename(source/filename)
        registry.numbered_shards({"a-00001-of-00001.safetensors","b-00001-of-00002.safetensors",
                                   "b-00002-of-00002.safetensors","other.safetensors"})

    def test_shared_torch_storage_and_logical_sizes(self):
        parts={"a":("s",8,10),"alias":("s",8,10),"b":("t",8,10)}
        for size in (None,20,30):
            registry.check_shard_size(size,parts)
        with self.assertRaisesRegex(ValueError,"total_size"):
            registry.check_shard_size(25,parts)

    def test_explicit_verify_never_publishes_or_falls_back_to_source_only(self):
        sha=registry.digest(self.file)
        receipt=self.publish(expected=sha)
        key=receipt["model_id"]
        def verify(pool=None,expected_id=key):
            return registry.verify_import(self.file,pool,expected=sha,metadata_root=self.meta,expected_id=expected_id)
        with patch.object(registry,"_publish",side_effect=AssertionError), \
             patch.object(registry.tempfile,"mkdtemp",side_effect=AssertionError), \
             patch.object(Path,"mkdir",side_effect=AssertionError), \
             patch.object(registry,"emit",side_effect=AssertionError):
            status=dict(weights_verified=True,device_verified=False,published=False)
            self.assertEqual(verify(self.out),dict(receipt,check="source_and_registration",
                                                  registration_verified=True,**status))
            self.assertEqual(verify(),dict(receipt,root=None,check="source_only",registration_verified=False,**status))
            with self.assertRaisesRegex(ValueError,"different model"):
                verify(None,"wsp-"+"f"*64)
            for bad in (None,"","wsp-12","../"+key):
                with self.assertRaisesRegex(ValueError,"complete registered"):
                    verify(self.out,bad)
            missing=self.root/"absent"
            with self.assertRaisesRegex(ValueError,"required registration"):
                verify(missing)
            self.assertFalse(missing.exists())
            (self.out/key).rename(self.root/"elsewhere")
            with self.assertRaisesRegex(ValueError,"required registration"):
                verify(self.out)
            self.assertEqual(list(self.out.iterdir()),[])
            self.assertIsNone(verify()["root"])

    def test_verify_refuses_registration_replaced_during_source_read(self):
        key=self.publish()["model_id"]
        writer=registry.writer
        def change(*args):
            value=writer(*args)
            (self.out/key).rename(self.root/"elsewhere")
            return value
        with patch.object(registry,"writer",side_effect=change), \
             patch.object(registry,"_publish",side_effect=AssertionError), \
             self.assertRaisesRegex(ValueError,"expected an"):
            registry.verify_import(self.file,self.out,metadata_root=self.meta,expected_id=key)
        self.assertEqual(list(self.out.iterdir()),[])

    def test_pinned_replay_without_registry_writes(self):
        sha=registry.digest(self.file)
        first=self.publish(expected=sha)
        key=first["model_id"]
        # A new pool can publish with both pins on its first import.
        other=registry.register(self.file,self.root/"new",metadata_root=self.meta,expected=sha,expected_id=key)
        self.assertEqual(other,dict(first,root=str(self.root/"new"/key)))
        # Leave another, invalid registration nearby. No scanning, rewriting or repairing.
        (self.out/("wsp-"+"0"*64)).mkdir()
        with patch.object(registry.tempfile,"mkdtemp",side_effect=AssertionError), \
             patch.object(Path,"mkdir",side_effect=AssertionError), \
             patch.object(Path,"rename",side_effect=AssertionError), \
             patch.object(registry,"emit",side_effect=AssertionError), \
             patch.object(registry,"writer",wraps=registry.writer) as replay:
            self.assertEqual(self.publish(expected=sha,expected_id=key),first)
            self.assertEqual(self.publish(expected_id=key),dict(first,verified_source_sha256=None))
            self.assertEqual([c.args[0] for c in replay.call_args_list],[None,None])
        self.assertEqual(registry.verify(first["root"],key)[0]["files"][registry.WEIGHTS],
                         first["weights_sha256"])
        self.assertFalse(list(self.out.glob(".import-*")))

    def test_pinned_replay_verifies_both_pins_and_metadata(self):
        key=self.publish()["model_id"]
        self.enterContext(patch.object(registry.tempfile,"mkdtemp",side_effect=AssertionError))
        with self.assertRaisesRegex(ValueError,"SHA256 mismatch"):
            self.publish(expected_id=key,expected="0"*64)
        fields,spec,g=self.metadata.return_value
        for metadata,profile in ((dict(fields,**{"config.json":{"changed":True}}),spec),
                                 (fields,dict(spec,prompts={"en":[42]}))):
            def read(folder,*args,**kwargs):
                return (metadata,profile,g) if folder==self.meta else (fields,spec,g)
            with patch.object(registry,"read_metadata",side_effect=read), \
                 patch.object(registry,"writer",side_effect=AssertionError), \
                 self.assertRaisesRegex(ValueError,"different model"):
                self.publish(expected_id=key)
        self.file.write_bytes(self.file.read_bytes()[:-2]+b"\x00\x3c")
        with self.assertRaisesRegex(ValueError,"different model"):
            self.publish(expected_id=key,expected=registry.digest(self.file))
        (self.file.parent/"other.bin").touch()
        with self.assertRaisesRegex(ValueError,"mixed weights"):
            self.publish(expected_id=key)
        registry.verify(self.out/key,key)

    def test_pinned_replay_refuses_damaged_cached_registration(self):
        key=self.publish()["model_id"]
        self.enterContext(patch.object(registry.tempfile,"mkdtemp",side_effect=AssertionError))
        root=self.out/key
        weights=root/"snapshot"/registry.WEIGHTS
        for p,raw,why in ((weights,weights.read_bytes()[:-2]+b"\x00\x3c","registered model modified"),
                          (root/"model.json",b"{}","identity mismatch"),
                          (root/"snapshot"/"tokenizer.json",b"{}","non-canonical")):
            original=p.read_bytes()
            p.write_bytes(raw)
            with self.assertRaisesRegex(ValueError,why):
                self.publish(expected_id=key)
            self.assertEqual(p.read_bytes(),raw)
            p.write_bytes(original)
        (root/"extra").touch()
        with self.assertRaisesRegex(ValueError,"unexpected registry"):
            self.publish(expected_id=key)
        (root/"extra").unlink()
        for p in (weights,root):
            moved=p.rename(self.root/p.name)
            try:
                p.symlink_to(moved,target_is_directory=moved.is_dir())
            except OSError:
                self.skipTest("links not available")
            with self.assertRaisesRegex(ValueError,"terminal link|regular local"):
                self.publish(expected_id=key)
            moved.rename(self.root/"unlinked")
            with self.assertRaisesRegex(ValueError,"terminal link|regular local"):
                self.publish(expected_id=key)
            p.unlink()
            (self.root/"unlinked").rename(p)

    def test_pinned_replay_rechecks_source_and_registration(self):
        key=self.publish()["model_id"]
        original=registry.writer
        for file,where in ((self.meta/"tokenizer.json","source"),
                           (self.out/key/"snapshot"/"tokenizer.json","registration")):
            def change(*args):
                result=original(*args)
                replacement=self.root/"replacement"
                replacement.write_bytes(file.read_bytes())
                replacement.replace(file)
                return result
            with patch.object(registry,"writer",side_effect=change), \
                 self.assertRaisesRegex(ValueError,where+" changed"):
                self.publish(expected_id=key)
        registry.verify(self.out/key,key)

    def test_digest_and_file_writers_share_full_tensor_checks(self):
        spec={"tied":True}
        data=(bytes(4),(2,))
        parts={registry.LEX:data,"proj_out.weight":data}
        def read(tensor):
            yield tensor[0]
        dst=self.root/"canonical"
        sha=registry.writer(dst,parts,spec,read)
        self.assertEqual(sha,registry.digest(dst))
        self.assertEqual(sha,registry.writer(None,parts,spec,read))
        parts["proj_out.weight"]=(bytes(2)+b"\x00\x3c",(2,))
        with self.assertRaisesRegex(ValueError,"projection weights differ"):
            registry.writer(None,parts,spec,read)
        parts={"a":(bytes(2),(2,)),"b":(bytes(6),(2,))}
        for path in (None,self.root/"broken"):
            with self.assertRaisesRegex(ValueError,"tensor size mismatch: a"):
                registry.writer(path,parts,spec,read)

    def test_explicit_file_is_the_only_tensor_source(self):
        for name in ("model.safetensors","my-tuned.safetensors"):
            self.file=self.file.rename(self.file.with_name(name))
            imp=registry.plan_import(self.file,metadata_root=self.meta)
            self.assertEqual(imp.sources,{self.file})
            self.assertEqual({t[0] for t in imp.parts.values()},{self.file})
            info=registry.probe(self.file,metadata_root=self.meta)
            self.assertEqual(info["source_format"],"hf-safetensors")
            self.assertFalse(info["weights_verified"] or info["device_verified"])
            self.assertEqual(info["alignment_policy"],"last_half_decoder")
            self.assertEqual(info["source_weight_bytes"],self.file.stat().st_size)
        moved=self.file.rename(self.meta/"model.safetensors")
        self.assertEqual(registry.probe(moved),registry.probe(self.meta))
        self.assertEqual(registry.probe(moved,metadata_root=self.meta),registry.probe(self.meta))

    def test_explicit_file_accepts_nested_processor_in_one_directory(self):
        (self.meta/"preprocessor_config.json").unlink()
        nested=self.meta/"processor_config.json"
        proc=dict(feature_size=80,sampling_rate=16000,hop_length=160,n_fft=400,chunk_length=30)
        nested.write_bytes(registry.canonical(dict(processor_class="WhisperProcessor",feature_extractor=proc)))
        self.assertEqual(registry.probe(self.file,metadata_root=self.meta)["source_format"],"hf-safetensors")
        nested.rename(self.file.parent/nested.name)
        with self.assertRaisesRegex(ValueError,"conflicting local metadata"):
            registry.probe(self.file,metadata_root=self.meta)

    def test_explicit_ct2_file_not_metadata_sibling(self):
        from models.whisper import ct2
        binary=self.file.rename(self.file.with_name("model.bin"))
        (self.meta/"generation_config.json").unlink()
        with patch.object(ct2,"table",side_effect=ValueError("selected binary")) as read:
            with self.assertRaisesRegex(ValueError,"selected binary"):
                registry.plan_import(binary,metadata_root=self.meta)
            read.assert_called_once_with(binary)
            (self.meta/"model.bin").touch()
            with self.assertRaisesRegex(ValueError,"mixed weights"):
                registry.plan_import(binary,metadata_root=self.meta)
            self.assertEqual(read.call_count,1)

    def test_reject_competing_files_in_either_directory(self):
        for folder in (self.meta,self.file.parent):
            for name in ("model.safetensors.index.json","pytorch_model.bin.index.json","other.bin",
                         "other.safetensors","other.pt","other.ggml","unsafe.py","unsafe.pkl",
                         "adapter_config.json","adapter_model.safetensors"):
                with self.subTest(directory=folder.name,extra=name):
                    other=folder/name
                    other.touch()
                    with self.assertRaises(ValueError):
                        registry.probe(self.file,metadata_root=self.meta)
                    other.unlink()
        (self.file.parent/"config.json").touch()
        with self.assertRaisesRegex(ValueError,"conflicting local metadata"):
            registry.probe(self.file,metadata_root=self.meta)

    def test_reject_shards_missing_inputs_and_links(self):
        with self.assertRaisesRegex(ValueError,"metadata only"):
            registry.probe(self.meta)
        with self.assertRaisesRegex(ValueError,"supply matching"):
            registry.probe(self.file)
        with self.assertRaisesRegex(ValueError,"weight file"):
            registry.probe(self.meta/"config.json")
        for name in ("model-00001-of-00002.safetensors","pytorch_model-00001-of-00001.bin",
                     "model.safetensors.index.json"):
            self.file=self.file.rename(self.file.with_name(name))
            with self.assertRaisesRegex(ValueError,"shard"):
                registry.probe(self.file,metadata_root=self.meta)
        self.file=self.file.rename(self.file.with_name("model.safetensors"))
        link=self.root/"metadata-link"
        try:
            link.symlink_to(self.meta,target_is_directory=True)
        except OSError:
            self.skipTest("directory links not available")
        with self.assertRaisesRegex(ValueError,"terminal link"):
            registry.register(self.file,self.out,metadata_root=link)
        (self.meta/"vocab.json").symlink_to(self.meta/"config.json")
        with self.assertRaisesRegex(ValueError,"regular local"):
            registry.probe(self.file,metadata_root=self.meta)

    def test_source_changes_and_both_pins_before_publication(self):
        with self.assertRaisesRegex(ValueError,"SHA256"):
            self.publish(expected="0"*64)
        self.assertFalse(self.out.exists())
        with patch.object(registry,"writer",return_value="1"*64):
            with self.assertRaisesRegex(ValueError,"different model"):
                self.publish(expected_id="wsp-"+"0"*64)
        self.assertFalse(list(self.out.iterdir()))
        for item in (self.meta/"vocab.json",self.file.parent/"adapter_config.json",self.file.parent/"other.bin"):
            def mutate(*args):
                item.touch()
                return "2"*64
            with patch.object(registry,"writer",side_effect=mutate):
                with self.assertRaisesRegex(ValueError,"source changed"):
                    self.publish()
            self.assertFalse(list(self.out.iterdir()))
            item.unlink()


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0],*args])
