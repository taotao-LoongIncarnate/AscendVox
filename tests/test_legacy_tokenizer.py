"""Data-only tests for complete, ambiguous and conflicting Whisper tokenizer sidecars."""
import copy
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    n=sys.argv.index("--stage")
    ROOT=Path(sys.argv[n+1]).resolve(strict=True)
    del sys.argv[n:n+2]
sys.path.insert(0,str(ROOT/"app"))
import av_paths
from models.whisper import legacy_tokenizer as legacy, registry
from models.whisper.shape import identity

try:
    from tokenizers import Tokenizer
except ImportError:
    Tokenizer=None


class Legacy(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(TemporaryDirectory()))
        vocab={"a":0,"b":1,"ab":2}
        names=[legacy.EOT,legacy.SOT,legacy.NOTIME]+[f"<|{i//50}.{2*(i%50):02d}|>" for i in range(1501)]
        table=[[word,i<3] for i,word in enumerate(names)]
        # A tiny, independently controlled lexical table exercising the same validation paths.
        self.enterContext(patch.dict(legacy.LEXICAL,{3:(identity(vocab),{identity([["a","b"]])})}))
        self.enterContext(patch.dict(legacy.CONTROLS,{(3,len(table)):identity(table)}))
        names.append("extra")
        rows={str(i+3):dict(content=word,special=i<3,normalized=i>=3,
                            lstrip=False,rstrip=False,single_word=False) for i,word in enumerate(names)}
        roles=dict(bos_token=legacy.EOT,eos_token=legacy.EOT,unk_token=legacy.EOT)
        self.cfg=dict(**roles,add_prefix_space=False,tokenizer_class="WhisperTokenizer",added_tokens_decoder=rows)
        self.files={"tokenizer_config.json":self.cfg,"special_tokens_map.json":roles,
                    "vocab.json":{**vocab,legacy.EOT:3},
                    "added_tokens.json":{word:i+3 for i,word in enumerate(names) if i},
                    "merges.txt":"#version: 0.2\na b\n"}
        for name,value in self.files.items():
            self.put(name,value)

    def put(self,name,value):
        path=self.root/name
        path.write_bytes((value if isinstance(value,str) else json.dumps(value)).encode())
        return path

    def reject(self,name,value,hint):
        self.put(name,value)
        try:
            with self.assertRaisesRegex(ValueError,hint):
                registry.read_hf_tokenizer(self.root)
        finally:
            self.put(name,self.files[name])

    def test_incomplete_linked_or_ambiguous(self):
        for name,value in self.files.items():
            (self.root/name).unlink()
            with self.subTest(name=name),self.assertRaisesRegex(ValueError,"incomplete legacy"):
                registry.read_hf_tokenizer(self.root)
            self.put(name,value)
        other=self.put("Tokenizer.JSON",{})
        with self.assertRaisesRegex(ValueError,"ambiguous"):
            registry.read_hf_tokenizer(self.root)
        other.unlink()
        (self.root/"vocab.json").unlink()
        (self.root/"vocab.json").symlink_to(self.root/"added_tokens.json")
        with self.assertRaisesRegex(ValueError,"unsafe"):
            registry.read_hf_tokenizer(self.root)

    def test_modern_source_is_authoritative_even_on_error(self):
        path=self.put("tokenizer.json",{"version":"current"})
        receipt,notices={},[]
        with patch.object(legacy,"rebuild",side_effect=AssertionError("unexpected legacy fallback")):
            self.assertEqual(registry.read_hf_tokenizer(self.root,notices,receipt),{"version":"current"})
            self.assertFalse(receipt or notices)
            path.write_bytes(b"bad json")
            with self.assertRaises(ValueError):
                registry.read_hf_tokenizer(self.root)
            path.unlink()
            path.symlink_to(self.root/"missing")
            with self.assertRaisesRegex(ValueError,"unsafe"):
                registry.read_hf_tokenizer(self.root)

    def test_ambiguous_configuration(self):
        for field,value in (("auto_map",{"AutoTokenizer":"model.Code"}),("tokenizer_class","CustomTokenizer"),
                            ("tokenizer_file","other/tokenizer.json"),("trust_remote_code",True),
                            ("processor_class","CustomProcessor"),("add_bos_token",True),
                            ("split_special_tokens",True),("extra_special_tokens",{"audio":"x"})):
            with self.subTest(field=field):
                self.reject("tokenizer_config.json",{**self.cfg,field:value},"unsupported legacy")
        self.reject("tokenizer_config.json",dict(self.cfg,add_prefix_space=True),"leading whitespace")
        self.reject("tokenizer_config.json",dict(self.cfg,task="other"),"invalid legacy task")
        self.reject("tokenizer_config.json",dict(self.cfg,predict_timestamps=1),"invalid legacy task")
        self.reject("tokenizer_config.json",dict(self.cfg,added_tokens_decoder={}),"added_tokens_decoder")

    def test_missing_optional_dependencies_are_actionable(self):
        with patch.dict(sys.modules,{"tokenizers":None}),self.assertRaisesRegex(ValueError,"tokenizers package"):
            legacy.rebuild(self.root)
        self.put("tokenizer_config.json",dict(self.cfg,language="Chinese"))
        with patch.dict(sys.modules,{"transformers.models.whisper.tokenization_whisper":None}):
            with self.assertRaisesRegex(ValueError,"Transformers or matching tokenizer.json"):
                legacy.rebuild(self.root)

    def test_source_files_and_raw_identity(self):
        original=registry.source_stamp(self.root)
        self.assertEqual(set(original),set(legacy.FILES))
        self.put("merges.txt",self.files["merges.txt"].replace("\n","\r\n"))
        self.assertNotEqual(registry.source_stamp(self.root)["merges.txt"],original["merges.txt"])
        self.put("normalizer.json",{"colour":1})
        with self.assertRaisesRegex(ValueError,"spelling normalizer"):
            legacy.rebuild(self.root)
        self.put("normalizer.json",{"colour":"color"})
        self.put("vocab.json",'{"a":0,"a":1}')
        with self.assertRaisesRegex(ValueError,"duplicate"):
            legacy.rebuild(self.root)

    def test_lexical_table_and_merges(self):
        for text in ("a b\n","#version: 0.2\na b","#version: 0.2\na b\na b\n","#version: 0.2\nb a\n",
                     "#version: 0.2\na  b\n","#version: 0.2\nx y\n"):
            with self.subTest(text=text):
                self.reject("merges.txt",text,"legacy")
        for update in ({"a":1,"b":0},{"b":True},{"b":1.0}):
            self.reject("vocab.json",{**self.files["vocab.json"],**update},"lexical")

    def test_added_tokens_control_order_and_special_roles(self):
        name="added_tokens.json"
        added=self.files[name]
        self.reject(name,{**added,"extra":None},"token IDs")
        cfg=copy.deepcopy(self.cfg)
        rows=cfg["added_tokens_decoder"]
        rows["4"]["special"]=1
        self.reject("tokenizer_config.json",cfg,"descriptor")
        cfg=copy.deepcopy(self.cfg)
        rows=cfg["added_tokens_decoder"]
        rows["6"]["content"],rows["7"]["content"]=rows["7"]["content"],rows["6"]["content"]
        self.put(name,{**added,rows["6"]["content"]:6,rows["7"]["content"]:7})
        self.reject("tokenizer_config.json",cfg,"timestamp table")
        self.put(name,added)
        roles=self.files["special_tokens_map.json"]
        self.reject("special_tokens_map.json",dict(roles,bos_token=legacy.SOT),"bos_token")
        self.reject("special_tokens_map.json",dict(roles,extra="unknown"),"special_tokens_map")
        self.reject("special_tokens_map.json",dict(roles,eos_token={"content":legacy.EOT,"lstrip":True}),
                    "flags or IDs")
        self.reject("special_tokens_map.json",dict(roles,additional_special_tokens=[legacy.SOT]),"mismatch")
        self.reject("tokenizer_config.json",dict(self.cfg,additional_special_tokens=["extra"]),"flags or IDs")

    def older(self):
        cfg = {k:v for k,v in self.cfg.items() if k!="added_tokens_decoder"}
        cfg.update(pad_token=None,return_attention_mask=False)
        self.put("tokenizer_config.json",cfg)
        roles=dict(self.files["special_tokens_map.json"],
                   bos_token=dict(content=legacy.EOT,single_word=False,lstrip=False,rstrip=False,normalized=True),
                   pad_token=legacy.EOT,additional_special_tokens=[legacy.SOT,legacy.NOTIME])
        self.put("special_tokens_map.json",roles)
        return roles

    def test_old_role_list_requires_all_controls_and_no_custom_extensions(self):
        roles=self.older()
        with self.assertRaisesRegex(ValueError,"custom tokens require"):
            legacy.rebuild(self.root)
        self.put("added_tokens.json",{k:v for k,v in self.files["added_tokens.json"].items() if k!="extra"})
        self.put("special_tokens_map.json",dict(roles,additional_special_tokens=[legacy.SOT]))
        with self.assertRaisesRegex(ValueError,"timestamp table"):
            legacy.rebuild(self.root)
        self.put("special_tokens_map.json",dict(roles,bos_token=legacy.EOT))
        with self.assertRaisesRegex(ValueError,"end-of-text flags"):
            legacy.rebuild(self.root)

    @unittest.skipUnless(Tokenizer,"tokenizers required for backend reconstruction")
    def test_old_declared_end_token_flags_are_retained(self):
        self.older()
        self.put("added_tokens.json",{k:v for k,v in self.files["added_tokens.json"].items() if k!="extra"})
        notices,proof=[],{}
        data=registry.read_hf_tokenizer(self.root,notices,proof)
        self.assertEqual(proof["added_token_policy"],"standard_role_map")
        self.assertIn("legacy_added_tokens_from_complete_role_map",notices)
        self.assertTrue(data["added_tokens"][0]["normalized"])
        self.assertFalse(data["added_tokens"][1]["normalized"])
        self.assertEqual(Tokenizer.from_str(json.dumps(data)).encode("ab").ids,[4,5,2,3])

    @unittest.skipUnless(Tokenizer,"tokenizers required for backend reconstruction")
    def test_backend_stable_identity_and_lexical_extensions(self):
        notices,proof=[],{}
        data=registry.read_hf_tokenizer(self.root,notices,proof)
        self.assertEqual(notices,["rebuilt_legacy_whisper_tokenizer"])
        self.assertEqual(proof["prefix_ids"],[4,5])
        tk=Tokenizer.from_str(json.dumps(data))
        self.assertEqual(tk.encode("ab").ids,[4,5,2,3])
        self.assertEqual(tk.encode("extra",add_special_tokens=False).ids,[1507])
        self.assertEqual(tk.decode([1507]),"extra")
        self.assertEqual(proof["tokenizer_sha256"],hashlib.sha256(registry.canonical(data)+b"\n").hexdigest())
        self.put("merges.txt",self.files["merges.txt"].replace("\n","\r\n"))
        same,other=legacy.rebuild(self.root)
        self.assertEqual(data,same)
        self.assertNotEqual(proof["source_id"],other["source_id"])
        self.put("tokenizer_config.json",dict(self.cfg,predict_timestamps=True))
        different,new=legacy.rebuild(self.root)
        self.assertEqual(new["prefix_ids"],[4])
        self.assertNotEqual(proof["tokenizer_sha256"],new["tokenizer_sha256"])
        self.assertEqual(Tokenizer.from_str(json.dumps(different)).encode("ab").ids,[4,2,3])


if __name__=="__main__":
    unittest.main(verbosity=2)
