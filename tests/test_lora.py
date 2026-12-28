"""Data-only LoRA reader. Standard-library shape checks plus optional NumPy arithmetic."""
from collections import Counter
import json
import math
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    arg = sys.argv.index("--stage")
    ROOT = Path(sys.argv[arg+1]).resolve()
    del sys.argv[arg:arg+2]
sys.path.insert(0, str(ROOT/"app" if (ROOT/"app/models/whisper").exists() else ROOT))
from models.whisper import lora

try:
    import numpy as np
except ImportError:
    np = None


Q = "model.encoder.layers.0.self_attn.q_proj"
V = "model.decoder.layers.1.encoder_attn.v_proj"
CFG = dict(peft_type="LORA", r=2, lora_alpha=4, target_modules=["q_proj","v_proj"])


def cache(path, records):
    header, data = {}, bytearray()
    for key, dtype, dims, values in records:
        offset = len(data)
        if dtype == "BF16":
            for value in values:
                data.extend(struct.pack("<f", value)[2:])
        else:
            data.extend(struct.pack("<"+str(len(values))+{"F16":"e","F32":"f"}[dtype], *values))
        header[key] = dict(shape=dims,dtype=dtype,data_offsets=[offset, len(data)])
    text = json.dumps(header).encode()
    text += b" "*(-len(text)%8)
    path.write_bytes(struct.pack("<Q",len(text))+text+data)


class LoRA(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.src = self.path/"base"
        self.src.write_bytes(struct.pack("<6e", 1,2,3,4,5,6))
        self.parts = {m+".weight":(self.src,0,12,"F16",(2,3)) for m in (Q,V)}
        self.weights = self.path/lora.WEIGHTS
        self.rows = []
        for mod in (Q,V):
            pre = "base_model.model."+mod+".lora_"
            self.rows.extend([(pre+"A.weight","BF16",[2,3],[1,2,3,0,1,2]),
                              (pre+"B.weight","F32",[2,2],[0,1,2,0])])

    def test_scaling_and_family(self):
        self.assertEqual(lora.recipe(CFG, "tiny", True), lora.Setting(2,4,2))
        self.assertAlmostEqual(lora.recipe(dict(CFG,use_rslora=True),"base",False).scale,4/math.sqrt(2))
        labelled = dict(CFG,base_model_name_or_path="openai/whisper-tiny.en")
        lora.recipe(labelled,"tiny",False)
        for shape, multi in (("tiny",True),("small",False)):
            with self.assertRaises(ValueError):
                lora.recipe(labelled,shape,multi)

    def test_adapter_directory_boundaries(self):
        base = self.path/("wsp-"+"b"*64)
        base.mkdir()
        folder = self.path/"adapter"
        folder.mkdir()
        (folder/lora.CONFIG).write_text(json.dumps(CFG))
        cache(folder/lora.WEIGHTS, self.rows)
        with self.assertRaisesRegex(ValueError,"different model"):
            lora.merge_adapter(base,folder,check=True,expected_id="wsp-"+"a"*64)
        with self.assertRaisesRegex(ValueError,"registry"):
            lora.merge_adapter(base,folder)
        for unwanted in ("tokenizer.json","model.safetensors","adapter_model.bin","modeling.py"):
            extra = folder/unwanted
            extra.write_bytes(b"unused")
            with self.subTest(unwanted=unwanted), self.assertRaisesRegex(ValueError,"dedicated"):
                lora.merge_adapter(base,folder,check=True)
            extra.unlink()
        target = folder/lora.WEIGHTS
        target.rename(self.weights)
        try:
            target.symlink_to(self.weights)
        except OSError:
            self.skipTest("symlinks unavailable")
        with self.assertRaisesRegex(ValueError,"regular local file"):
            lora.merge_adapter(base,folder,check=True)

    def test_directory_registration_explains_incremental_input(self):
        from models.whisper.registry import plan_import
        (self.path/lora.CONFIG).write_text(json.dumps(CFG))
        with self.assertRaisesRegex(ValueError,"merge-adapter"):
            plan_import(self.path)

    def test_torch_adapter_exports_require_one_regular_weight_file(self):
        base = self.path/("wsp-"+"b"*64)
        base.mkdir()
        folder = self.path/"adapter"
        folder.mkdir()
        (folder/lora.CONFIG).write_text(json.dumps(CFG))
        for name in (None, "pytorch_model.bin", "adapter_model-00001-of-00002.bin"):
            if name:
                (folder/name).write_bytes(b"wrong name")
            with self.subTest(name=name), self.assertRaisesRegex(ValueError,"one adapter_model"):
                lora.merge_adapter(base,folder,check=True)
            if name:
                (folder/name).unlink()
        try:
            (folder/lora.TORCH_WEIGHTS).symlink_to(self.src)
        except OSError:
            self.skipTest("symlinks unavailable")
        with self.assertRaisesRegex(ValueError,"regular local file"):
            lora.merge_adapter(base,folder,check=True)

    def test_variants(self):
        for option in [dict(r=0), dict(r=True), dict(r=2.0), dict(lora_alpha=float("nan")),
                       dict(use_dora=True), dict(lora_bias=1), dict(target_parameters=["foo"]),
                       dict(use_qalora=True), dict(fan_in_fan_out=True), dict(lora_alpha=1e-99),
                       dict(modules_to_save=["proj_out"]),dict(auto_mapping={"base_model_class":"other"}),
                       dict(peft_type="ADALORA"),dict(trust_remote_code=True),
                       dict(bias=True), dict(bias="lora_only"), dict(lora_bias=True,init_lora_weights="gaussian"),
                       dict(layer_replication=[[1,2]]), dict(init_lora_weights="pissa")]:
            with self.subTest(option=option), self.assertRaises(ValueError):
                lora.recipe(dict(CFG,**option),"tiny",True)

    def test_required_modules(self):
        self.assertEqual(lora.targets(CFG,self.parts),{Q,V})
        self.assertEqual(lora.targets(dict(CFG,target_modules="all-linear"),self.parts),{Q,V})
        self.assertEqual(lora.targets(dict(CFG,target_modules=["self_attn.q_proj"],
                         layers_to_transform=[0]),self.parts),{Q})
        for option in (dict(target_modules=["proj_out"]),dict(target_modules=".*"),
                       dict(target_modules=["q_proj","other"]),dict(layers_to_transform=[2]),
                       dict(layers_to_transform=False), dict(layers_pattern="bad")):
            with self.subTest(option=option), self.assertRaises(ValueError):
                lora.targets(dict(CFG,**option),self.parts)

    def options(self, config):
        default = lora.recipe(config,"tiny",True)
        selected = lora.targets(config,self.parts)
        return lora.settings(config,selected,default)

    def test_layer_and_exclusion_resolution(self):
        config = dict(CFG,target_modules="all-linear",exclude_modules=["encoder_attn.v_proj"])
        self.assertEqual(lora.targets(config,self.parts),{Q})
        self.assertEqual(lora.targets(dict(CFG,exclude_modules=[Q]),self.parts),{V})
        other = "model.encoder.layers.1.self_attn.v_proj"
        self.parts[other+".weight"] = self.parts[Q+".weight"]
        by_layer = dict(CFG,target_modules=["v_proj"],layers_to_transform=[1])
        for pattern, group in (("layers",{V,other}), ("encoder.layers",{other}),
                               ([r"decoder\.layers"],{V}), (["decoder.layers","encoder.layers"],{V,other})):
            self.assertEqual(lora.targets(dict(by_layer,layers_pattern=pattern),self.parts),group)
        for option in (dict(exclude_modules="q_proj"),dict(exclude_modules=["q_proj","q_proj"]),
                       dict(exclude_modules=["k_proj"]),dict(exclude_modules=["q_proj","v_proj"]),
                       dict(exclude_modules=["v_proj"],layers_to_transform=[0,1]),
                       dict(target_modules="all-linear",layers_to_transform=[0]),
                       dict(layers_pattern=[]),dict(layers_pattern=["encoder.layers"]),
                       dict(layers_to_transform=[1],layers_pattern=[".*"]),
                       dict(layers_to_transform=[0],target_modules=[Q,V])):
            with self.subTest(option=option), self.assertRaises(ValueError):
                lora.targets(dict(CFG,**option),self.parts)

    def test_rank_and_alpha_patterns_resolve_independently(self):
        config = dict(CFG,rank_pattern={r"encoder\.layers\.0\.self_attn\.q_proj":1},
                      alpha_pattern={"^"+Q+"$":3.5,"encoder_attn.v_proj":8})
        settings = self.options(config)
        self.assertEqual(settings,{Q:(1,3.5,3.5),V:(2,8,4.)})
        config["use_rslora"] = True
        rs = self.options(config)
        self.assertEqual(rs[Q],(1,3.5,3.5))
        self.assertAlmostEqual(rs[V].scale,8/math.sqrt(2))
        self.assertEqual(self.options(dict(CFG,rank_pattern={"q_proj":8}))[Q],(8,4,.5))
        self.assertEqual(self.options(dict(CFG,rank_pattern={Q:4,"q_proj":4}))[Q],(4,4,1))

    def test_ambiguous_unsupported_and_empty_patterns(self):
        for key in ("rank_pattern","alpha_pattern"):
            for entry in ([],True,["q_proj"],{0:2},{"":2},{"v_proj.weight":2},{"*.q_proj":2},
                          {"^self_attn.q_proj":2},{"self.attn.q_proj":2},{"(?:q|v)_proj":2},
                          {"q_proj":0},{"q_proj":False},{"q_proj":"1"},{"q_proj":float("inf")},
                          {"q_proj":2,Q:3},{Q:3,"q_proj":2}):
                with self.subTest(key=key,entry=entry),self.assertRaises(ValueError):
                    self.options(dict(CFG,**{key:entry}))
            with self.assertRaisesRegex(ValueError,key):
                self.options(dict(CFG,exclude_modules=["q_proj"],**{key:{Q:1}}))
        for invalid in (1.0,1025,-1):
            with self.assertRaises(ValueError):
                self.options(dict(CFG,rank_pattern={V:invalid}))
        for invalid in (1e10,1e-100,float("nan"),None):
            with self.assertRaises(ValueError):
                self.options(dict(CFG,alpha_pattern={Q:invalid}))

    def test_receipt_reports_actual_settings_and_binding(self):
        default = lora.recipe(CFG,"tiny",True)
        first = lora.describe_settings(self.options(CFG),default)
        self.assertEqual((first["rank"],first["scale"]),(2,2))
        self.assertEqual(first["effective_settings"],[dict(rank=2,alpha=4,scale=2,targets=2)])
        varied = dict(CFG,rank_pattern={"q_proj":4,"v_proj":1})
        options = self.options(varied)
        proof = lora.describe_settings(options,default)
        self.assertIsNone(proof["rank"])
        self.assertIsNone(proof["scale"])
        self.assertEqual([s["rank"] for s in proof["effective_settings"]],[1,4])
        self.assertEqual(proof,lora.describe_settings(dict(reversed(options.items())),default))
        swapped = self.options(dict(CFG,rank_pattern={"q_proj":1,"v_proj":4}))
        other = lora.describe_settings(swapped,default)
        self.assertEqual(proof["effective_settings"],other["effective_settings"])
        self.assertNotEqual(proof["target_settings_sha256"],other["target_settings_sha256"])

    def read(self, rows, config=CFG):
        cache(self.weights,rows)
        return lora.matrices(self.weights, self.options(config), self.parts,
                             bias=config.get("bias","none"),lora_bias=config.get("lora_bias",False))

    def biases(self):
        other = "model.encoder.conv1.bias"
        for i,name in enumerate((Q+".bias",V+".bias",other)):
            self.parts[name]=(self.src,4*i,4,"F16",(2,))
        pre="base_model.model."
        full=[(pre+Q+".base_layer.bias","F32",[2],[11,12]),
              (pre+V+".base_layer.bias","BF16",[2],[13,14]),(pre+other,"F16",[2],[15,16])]
        extra=[(pre+Q+".lora_B.bias","F32",[2],[1,-1]),(pre+V+".lora_B.bias","BF16",[2],[2,-2])]
        return full,extra,other

    def test_complete_bias_sets_and_receipt(self):
        full,extra,other = self.biases()
        plain,_=self.read(self.rows)
        self.assertEqual(lora.bias_summary(plain),{})
        results=[]
        for replace,delta in ((True,False),(False,True),(True,True)):
            cfg=dict(CFG,bias="all" if replace else "none",lora_bias=delta)
            rows=self.rows+(full if replace else [])+(extra if delta else [])
            merged,counts=self.read(list(reversed(rows)),cfg)
            self.assertEqual(sum(counts.values()),len(rows))
            self.assertIsInstance(merged[Q+".bias"],lora.Bias)
            self.assertEqual(isinstance(merged[other],lora.Bias),replace)
            proof=lora.bias_summary(merged)
            self.assertEqual(proof["base_bias_tensors"],3*replace)
            self.assertEqual(proof["lora_bias_tensors"],2*delta)
            self.assertEqual(proof["bias"],cfg["bias"])
            self.assertIs(proof["lora_bias"],delta)
            self.assertEqual(proof["rank_one_policy"],"outer_product")
            self.assertEqual(proof,lora.bias_summary(dict(reversed(merged.items()))))
            results.append(proof["bias_targets_sha256"])
        self.assertEqual(len(set(results)),3)
        # The same optional outer prefix and adapter name must apply across
        # A/B matrices and B biases. The trained base bias has no adapter slot.
        rows=[(k.removeprefix("base_model.model.").replace("lora_A.","lora_A.default.")
               .replace("lora_B.","lora_B.default."),t,d,v) for k,t,d,v in self.rows+full+extra]
        alternate,_=self.read(rows,dict(CFG,bias="all",lora_bias=True))
        self.assertEqual(lora.bias_summary(alternate),proof)

    def test_bias_rejections(self):
        full,extra,other=self.biases()
        both=dict(CFG,bias="all",lora_bias=True)
        rows=self.rows+full+extra
        for index in range(len(self.rows),len(rows)):
            with self.subTest(omitted=rows[index][0]),self.assertRaisesRegex(ValueError,"bias"):
                self.read(rows[:index]+rows[index+1:],both)
            name,dtype,_,values=rows[index]
            wrong=rows.copy()
            wrong[index]=(name,dtype,[1,2],values)
            with self.subTest(shape=name),self.assertRaisesRegex(ValueError,"bias"):
                self.read(wrong,both)
        for cfg in (CFG,dict(CFG,bias="all"),dict(CFG,lora_bias=True)):
            with self.subTest(cfg=cfg),self.assertRaises(ValueError):
                self.read(rows,cfg)
        for original,substitute in ((".base_layer.bias",".bias"),(".lora_B.bias",".lora_A.bias"),
                                    (".lora_B.bias",".lora_B.default.bias"),("conv1.bias","conv2.bias"),
                                    (".base_layer.bias",".base_layer.default.bias")):
            wrong=[(k.replace(original,substitute),t,d,v) for k,t,d,v in rows]
            with self.subTest(name=substitute),self.assertRaises(ValueError):
                self.read(wrong,both)
        del self.parts[Q+".bias"]
        with self.assertRaisesRegex(ValueError,"base bias on every"):
            self.read(self.rows+extra,dict(CFG,lora_bias=True))
        # A projection without bias remains legal with bias=all.
        merged,_=self.read(self.rows+full[1:],dict(CFG,bias="all"))
        self.assertEqual(lora.bias_summary(merged)["base_bias_tensors"],2)

    @unittest.skipUnless(np is not None,"NumPy required for numeric import")
    def test_bias_replace_scale_and_round(self):
        full,extra,other=self.biases()
        cfg=dict(CFG,alpha_pattern={V:8})
        for replace,delta,wanted in ((True,False,(11,12,13,14,15,16)),(False,True,(3,0,11,-4,5,6)),
                                     (True,True,(13,10,21,6,15,16))):
            rows=self.rows+(full if replace else [])+(extra if delta else [])
            merged,_=self.read(rows,dict(cfg,bias="all" if replace else "none",lora_bias=delta))
            changes=Counter()
            got=b"".join(block for key in (Q+".bias",V+".bias",other)
                         for block in lora.merged_blocks(merged[key],changes=changes))
            self.assertEqual(got,struct.pack("<6e",*wanted))
            self.assertEqual(changes["numeric"],6 if replace else 4)
        both=dict(cfg,bias="all",lora_bias=True)
        full[0]=(*full[0][:3],[65536.,1.0004])
        extra[0]=(*extra[0][:3],[-16.,.0001])
        merged,_=self.read(self.rows+full+extra,both)
        bias=merged[Q+".bias"]
        self.assertEqual(b"".join(lora.merged_blocks(bias)),struct.pack("<2e",65504.,1.0006))
        with self.assertRaisesRegex(ValueError,"CRC"):
            list(lora.merged_blocks(bias._replace(delta=bias.delta._replace(crc=0))))
        for group in (full,extra):
            first=group[0]
            for x in (float("nan"),float("-inf"),1e10):
                group[0]=(*first[:3],[x,1.])
                merged,_=self.read(self.rows+full+extra,both)
                with self.assertRaisesRegex(ValueError,"non-finite|overflow"):
                    list(lora.merged_blocks(merged[Q+".bias"]))
            group[0]=first

    def test_per_target_shapes_are_mandatory(self):
        config = dict(CFG,rank_pattern={"q_proj":1},alpha_pattern={Q:3})
        with self.assertRaisesRegex(ValueError,"rank"):
            self.read(self.rows,config)
        a, b = self.rows[:2]
        first = (a[0],"F16",[1,3],[1,2,3])
        second = (b[0],"F32",[2,1],[2,4])
        with self.assertRaisesRegex(ValueError,"rank"):
            self.read([first,*self.rows[1:]],config)
        merged, _ = self.read([first,second,*self.rows[2:]],config)
        self.assertEqual(merged[Q+".weight"].scale,3.)
        self.assertEqual(merged[V+".weight"].scale,2.)
        if np is not None:
            def values(m):
                return struct.unpack("<6e",b"".join(lora.merged_blocks(merged[m+".weight"])))
            self.assertEqual(values(Q),(7,14,21,16,29,42))
            self.assertEqual(values(V),(1,4,7,8,13,18))

    def test_header_requires_consistent_pairs(self):
        merged, types = self.read(self.rows)
        self.assertEqual(types, {"BF16":2, "F32":2})
        self.assertTrue(all(isinstance(x,lora.Delta) for x in merged.values()))
        key,dtype,dims,data = self.rows[0]
        for bad in [self.rows[:-1],[(key,dtype,[3,2],data),*self.rows[1:]],
                    [(key.replace("lora_A.", "lora_C."),dtype,dims,data),*self.rows[1:]],
                    [(key.replace("A.weight","A.default.weight"),dtype,dims,data),*self.rows[1:]],
                    [(key.replace("q_proj","k_proj"),dtype,dims,data),*self.rows[1:]]]:
            with self.subTest(case=bad[0][0]), self.assertRaises(ValueError):
                self.read(bad)

    @unittest.skipUnless(np is not None, "NumPy required for numeric import")
    def test_merge_types_and_nonfinite(self):
        for dtype in ("F16","F32","BF16"):
            merged, _ = self.read([(key,dtype,shape,row) for key,_,shape,row in self.rows])
            data = b"".join(lora.merged_blocks(merged[Q+".weight"]))
            self.assertEqual(struct.unpack("<6e",data),(1,4,7,8,13,18))
        self.assertEqual(b"".join(lora.merged_blocks(self.parts[Q+".weight"])),self.src.read_bytes())
        inert = [(k,t,d,v if "lora_A" in k else [0.0]*len(v)) for k,t,d,v in self.rows]
        merged, _ = self.read(inert)
        self.assertEqual(b"".join(lora.merged_blocks(merged[Q+".weight"])),self.src.read_bytes())
        for value in (float("nan"),float("inf"),80000.):
            rows = self.rows.copy()
            key,k,shape,_ = rows[1]
            rows[1] = (key,k,shape,[value,1,2,0])
            with self.subTest(value=value), self.assertRaises(ValueError):
                merged, _ = self.read(rows)
                list(lora.merged_blocks(merged[Q+".weight"]))

    @unittest.skipUnless(np is not None, "NumPy required for numeric import")
    def test_signed_zero_changes_are_not_numeric_changes(self):
        self.src.write_bytes(struct.pack("<6e",-0.,0.,-0.,1.,-2.,-3.))
        inert = [(k,t,d,[1.0 if "lora_A" in k else 0.0]*len(v)) for k,t,d,v in self.rows]
        merged, _ = self.read(inert)
        changes = Counter()
        actual = b"".join(lora.merged_blocks(merged[Q+".weight"],changes=changes))
        self.assertEqual(actual, struct.pack("<6e",0.,0.,0.,1.,-2.,-3.))
        self.assertEqual(changes,{"numeric":0,"signed_zero":2})

    @unittest.skipUnless(np is not None, "NumPy required for numeric import")
    def test_rank_one_outer_and_legacy_registration_contract(self):
        self.src.write_bytes(struct.pack("<6e",*([-0.]*6)))
        a=np.array([[-1.,1.,-0.]],dtype="<f4")
        b=np.array([[0.],[-0.]],dtype="<f4")
        self.weights.write_bytes(a.tobytes()+b.tobytes())
        item=lora.Delta(self.parts[Q+".weight"],(self.weights,0,a.nbytes,"F32",a.shape),
                        (self.weights,a.nbytes,b.nbytes,"F32",b.shape),2.,(2,3))
        original=b @ a
        original*=np.float32(2.)
        original+=np.frombuffer(self.src.read_bytes(),dtype="<f2").reshape(2,3)
        self.assertEqual(b"".join(lora.merged_blocks(item)),original.astype("<f2").tobytes())
        changes=Counter()
        explicit=b"".join(lora.merged_blocks(item,rank_one_outer=True,changes=changes))
        self.assertEqual(explicit,struct.pack("<6e",-0.,0.,-0.,0.,-0.,0.))
        self.assertEqual(changes,{"numeric":0,"signed_zero":3})

    @unittest.skipUnless(np is not None, "NumPy required for numeric import")
    def test_tiles_and_truncated_inputs(self):
        rows, cols = 1025, 1024
        block = np.arange(rows*cols,dtype="i4").reshape(rows,cols)%32
        base = block.astype("<f2").tobytes()
        self.src.write_bytes(base)
        a = np.ones((1,cols),dtype="<f2")
        b = (np.arange(rows,dtype="i4")%16).astype("<f2").reshape(-1,1)
        self.weights.write_bytes(a.tobytes()+b.tobytes())
        m = lora.Delta((self.src,0,len(base),"F16",(rows,cols)),
                          (self.weights,0,a.nbytes,"F16",a.shape),
                          (self.weights,a.nbytes,b.nbytes,"F16",b.shape),1.,(rows,cols))
        changes = Counter()
        got = list(lora.merged_blocks(m,changes=changes))
        self.assertEqual(changes,dict(numeric=(rows-65)*cols,signed_zero=0))
        self.assertEqual(len(got),2)
        self.assertEqual(b"".join(got),(block + b).astype("<f2").tobytes())
        self.src.write_bytes(base[:-2])
        with self.assertRaises(ValueError):
            list(lora.merged_blocks(m))
        self.weights.write_bytes(a.tobytes())
        with self.assertRaises(ValueError):
            list(lora.merged_blocks(m))


if __name__ == "__main__":
    unittest.main(verbosity=2)
