"""Data-only tests of the HF bitsandbytes source contract. No Torch or model downloads."""
from __future__ import annotations

import io
import json
import math
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT=Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i=sys.argv.index("--stage")
    ROOT=Path(sys.argv[i+1]).resolve(strict=True)/"app"
    del sys.argv[i:i+2]
sys.path.insert(0,str(ROOT))
from models.whisper import bnb_weights as bnb,registry
from models.whisper.shape import Shape


CONFIG=dict(quant_method="bitsandbytes",load_in_4bit=True,bnb_4bit_quant_type="fp4")
INT8=dict(quant_method="bitsandbytes",load_in_8bit=True)
# FP4 E2M1 code ordering, including the two zero codes in this serialized table.
FP4=struct.pack("<16f",0,1/192,2/3,1,1/3,1/2,1/6,1/4,0,-1/192,-2/3,-1,-1/3,-1/2,-1/6,-1/4)


class Source(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(TemporaryDirectory()))
        self.key="model.encoder.layers.0.fc1.weight"
        self.options=bnb.options(CONFIG)
        self.spec={"tied":True,"vocab":51864}
        self.geom=Shape(64,1,1,4,4,128,128,80)
        self.shape=(3,64)

    def part(self,name,data,dtype,shape):
        path=self.root/(name+".data")
        path.write_bytes(b"pad"+data)
        return path,3,len(data),dtype,shape

    def entries(self,*,shape=None,state=None,nested=False):
        shape=shape or self.shape
        n=math.prod(shape)
        groups=(n+63)//64
        body=dict(quant_type="fp4",dtype="float16",blocksize=64,shape=shape)
        if nested:
            body.update(nested_dtype="float32",nested_offset=0.5,nested_blocksize=256)
        if isinstance(state,bytes):
            descriptor=state
        else:
            descriptor=json.dumps(dict(body,**(state or {}))).encode()
        result={
            self.key:self.part("packed",b"\x3b"*(n//2),"U8",(n//2,1)),
            self.key+".quant_map":self.part("table",FP4,"F32",(16,)),
            self.key+".absmax":self.part("scales",bytes(groups) if nested else struct.pack("<f",1)*groups,
                                         "U8" if nested else "F32",(groups,)),
            self.key+".quant_state.bitsandbytes__fp4":self.part("state",descriptor,"U8",(len(descriptor),)),
        }
        if nested:
            result[self.key+".nested_absmax"]=self.part("submax",bytes(4),"F32",(1,))
            result[self.key+".nested_quant_map"]=self.part("bad-subtable",bytes(1024),"F32",(256,))
        return result

    def rows(self,shape,*,raw=None,scales=None,format_code=0):
        name=self.key.removesuffix("weight")
        return {
            self.key:self.part("codes",raw if raw is not None else bytes([127])*math.prod(shape),"I8",shape),
            name+"SCB":self.part("SCB",struct.pack("<%df"%shape[0],*(scales or [1.]*shape[0])),"F32",(shape[0],)),
            name+"weight_format":self.part("format",bytes([format_code]),"U8",()),
        }

    def test_int8_requires_unambiguous_flags_without_master_weights(self):
        opts=bnb.options(dict(INT8,_load_in_8bit=True,load_in_4bit=False,llm_int8_threshold=0.5))
        self.assertEqual(opts,bnb.Options("int8",False,None,(),0.5))
        self.assertEqual(bnb.options(dict(quant_method="bitsandbytes",_load_in_8bit=True)).threshold,6.)
        for key,v in (("load_in_4bit",True),("_load_in_8bit",False),("load_in_8bit",1),("load_in_8bit",False),
                      ("llm_int8_has_fp16_weight",True),("llm_int8_enable_fp32_cpu_offload",True),
                      ("llm_int8_threshold",-1),("llm_int8_threshold",True),("llm_int8_threshold",math.nan),
                      ("bnb_4bit_compute_dtype","float16"),("bnb_4bit_quant_type","nf4"),
                      ("bnb_4bit_use_double_quant",True),("weight_format","row")):
            with self.subTest(key=key,v=v),self.assertRaises(ValueError):
                bnb.options(dict(INT8,**{key:v}))

    def test_int8_only_accepts_scalar_u8_row_tags(self):
        def header(name,dtype,shape,*,size=1,**kwargs):
            raw=json.dumps({name:dict(dtype=dtype,shape=shape,data_offsets=[0,size])}).encode()
            raw+=b" "*(-len(raw)%8)
            data=struct.pack("<Q",len(raw))+raw
            return registry.read_tensor_header(io.BytesIO(data),len(data)+size,**kwargs)
        tag="layer.weight_format"
        header(tag,"U8",[],bnb8=True)
        header(self.key,"I8",[3,48],size=144,bnb8=True)
        for opts in ({},{"bnb":True},{"mlx":True},{"bnb":True,"bnb8":True},{"mlx":True,"bnb8":True}):
            with self.subTest(opts=opts),self.assertRaises(ValueError):
                header(tag,"U8",[],**opts)
        for name,dtype,shape,size in ((tag,"U8",[1],1),(tag,"U8",[],2),("a","U8",[],1),
                                      ("a","U8",[2,1],2),(tag,"I8",[],1),("scale","F32",[],4)):
            with self.subTest(name=name,dtype=dtype),self.assertRaises(ValueError):
                header(name,dtype,shape,size=size,bnb8=True)

    def test_int8_codes_maxima_and_layout_are_all_required(self):
        opts=bnb.options(INT8)
        shape=(3,48)
        rows=self.rows(shape)
        matrix,state,split=bnb.row_matrix(rows,self.key,shape,opts)
        self.assertEqual(matrix.shape,shape)
        self.assertTrue(split)
        self.assertEqual(state,dict(shape=shape,dtype="int8",weight_format=0))
        self.assertFalse(rows)
        for name in self.rows(shape):
            entries=self.rows(shape)
            del entries[name]
            with self.assertRaisesRegex(ValueError,"missing"):
                bnb.row_matrix(entries,self.key,shape,opts)
        for suffix,dtype,dims in (("weight","U8",shape),("weight","I8",(48,3)),("weight_format","U8",(1,)),
                                  ("SCB","F32",(48,)),("SCB","F32",(3,1)),("SCB","F16",(3,))):
            entries=self.rows(shape)
            key=self.key.removesuffix("weight")+suffix
            entries[key]=(*entries[key][:3],dtype,dims)
            with self.subTest(suffix=suffix,dims=dims),self.assertRaisesRegex(ValueError,"incompatible"):
                bnb.row_matrix(entries,self.key,shape,opts)
        with self.assertRaisesRegex(ValueError,"row-major"):
            bnb.row_matrix(self.rows(shape,format_code=1),self.key,shape,opts)

    @unittest.skipIf(sys.flags.no_site,"CPU array tests")
    def test_int8_row_order_zero_and_multiplication_rounding(self):
        opts=bnb.options(INT8)
        shape=(3,4)
        raw=struct.pack("<12b",127,-82,0,-127,0,0,0,0,-127,0,127,0)
        entries=self.rows(shape,raw=raw,scales=[0.366871178150177,0.,.5])
        matrix,_,_=bnb.row_matrix(entries,self.key,shape,opts)
        result=b"".join(bnb.read_tensor(matrix))
        self.assertEqual(result,struct.pack("<12e",0.366871178150177,-0.2369384765625,0.,-0.366871178150177,
                                            0.,0.,0.,0.,-.5,0.,.5,0.))
        with self.assertRaisesRegex(ValueError,"trailing"):
            list(bnb.read_tensor(matrix._replace(value=(*matrix.value[:2],len(raw)+1,*matrix.value[3:]))))
        matrix.value[0].write_bytes(b"pad"+raw[:-1])
        with self.assertRaisesRegex(ValueError,"truncated"):
            list(bnb.read_tensor(matrix))

    @unittest.skipIf(sys.flags.no_site,"CPU array tests")
    def test_int8_invalid_scales_and_inconsistent_rows(self):
        opts=bnb.options(INT8)
        for value in (-1.,-0.,math.nan,math.inf,65505.):
            matrix,_,_=bnb.row_matrix(self.rows((1,2),scales=[value]),self.key,(1,2),opts)
            with self.subTest(value=value),self.assertRaisesRegex(ValueError,"row scales"):
                list(bnb.read_tensor(matrix))
        for row,value in (((0,1),0.),((126,0),1.),((0,0),1.),((127,-128),1.)):
            matrix,_,_=bnb.row_matrix(self.rows((1,2),raw=struct.pack("bb",*row),scales=[value]),self.key,(1,2),opts)
            with self.subTest(row=row),self.assertRaisesRegex(ValueError,"INT8 code"):
                list(bnb.read_tensor(matrix))
        shape=(4097,64)
        matrix,_,_=bnb.row_matrix(self.rows(shape),self.key,shape,opts)
        with matrix.value[0].open("r+b") as f:
            f.seek(-1,2)
            f.write(b"\x80")
        with self.assertRaisesRegex(ValueError,r"code -128: .*\.fc1\.weight row 4096"):
            list(bnb.read_tensor(matrix))

    @unittest.skipIf(sys.flags.no_site,"CPU array tests")
    def test_int8_per_row_receipt_and_mixed_layout_refusal(self):
        dims=self.geom.tensors(self.spec["vocab"])
        skip=tuple(k.removesuffix(".weight") for k in bnb.selection(dims,()) if k!=self.key)
        settings=bnb.options(INT8)._replace(skip=skip)
        entries={k:(self.root,0,2*math.prod(s),"F16",s) for k,s in dims.items() if k!=self.key}
        entries.update(self.rows(dims[self.key]))
        _,info=bnb.unpack(dict(entries),self.geom,self.spec,settings)
        self.assertEqual((info["matrices"],info["groups"],info["weight_format"]),(1,128,"row"))
        self.assertEqual(info["source_llm_int8_threshold"],6.)
        self.assertNotIn("source_compute_dtype",info)
        self.assertFalse(info["runtime_precision_verified"])
        self.assertEqual(info["scale_scope"],"output_row")
        with self.assertRaisesRegex(ValueError,"unexpected"):
            bnb.unpack({**entries,self.key+".absmax":entries[self.key]},self.geom,self.spec,settings)
        with self.assertRaisesRegex(ValueError,"incompatible"):
            bnb.unpack(dict(entries),self.geom,self.spec,self.options._replace(skip=skip))

    def test_config_rejects_conflicting_flags_storage_and_unknown_options(self):
        self.assertEqual(self.options,bnb.Options("fp4",False,"float32",()))
        self.assertTrue(bnb.options(dict(CONFIG,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True)).nested)
        for k,v in (("quant_method","gptq"),("load_in_4bit",1),("_load_in_4bit",False),
                    ("load_in_8bit",True),("bnb_4bit_quant_type",[]),("bnb_4bit_quant_type","int4"),
                    ("bnb_4bit_quant_storage","float16"),("bnb_4bit_compute_dtype","int8"),
                    ("bnb_4bit_use_double_quant",1),("llm_int8_enable_fp32_cpu_offload",True),
                    ("llm_int8_skip_modules",["fc2","fc2"]),("llm_int8_skip_modules","*"),
                    ("llm_int8_threshold",math.inf),("auto_map",True)):
            with self.subTest(k=k),self.assertRaises(ValueError):
                bnb.options(dict(CONFIG,**{k:v}))

    def test_exclusions_are_explicit_complete_paths_or_leaf_names(self):
        expected=self.geom.tensors(self.spec["vocab"])
        self.assertEqual(len(bnb.selection(expected,())),16)
        targets=bnb.selection(expected,("proj_out","model.encoder","fc1"))
        self.assertEqual(len(targets),9)
        self.assertTrue(all(k.startswith("model.decoder.") and ".fc1." not in k for k in targets))
        for skip in (("fc",),("model.encoder.layers.10",),("model",)):
            with self.assertRaises(ValueError):
                bnb.selection(expected,skip)

    def test_directory_dispatch_rejects_conflicts_before_loading_any_payload(self):
        config=self.root/"config.json"
        (self.root/registry.WEIGHTS).touch()
        for extras,reason in ((dict(quantization={"bits":4}),"mixed MLX"),
                              (dict(n_audio_ctx=1500),"mixed MLX"),
                              (dict(auto_map={"entry":"remote"}),"external code"),
                              (dict(trust_remote_code=True),"external code")):
            config.write_text(json.dumps(dict(quantization_config=CONFIG,**extras)))
            with self.subTest(extras=extras),self.assertRaisesRegex(ValueError,reason):
                registry.plan_import(self.root)
        config.write_text(json.dumps(dict(quantization_config=CONFIG)))
        for name in ("bad.NPZ","adapter_model.other","multilingual.tiktoken","extra.index.json",
                     "second.SAFETENSORS","vocabulary.txt"):
            path=self.root/name
            path.touch()
            with self.subTest(name=name),self.assertRaisesRegex(ValueError,"mixed or unsupported"):
                registry.plan_import(self.root)
            path.unlink()

    def test_large_flat_u8_inventories_are_scoped_to_this_layout(self):
        def header(kind,count,bnb_mode):
            width=1 if kind=="U8" else 2
            info={"x.weight":{"data_offsets":[0,width*count],"shape":[count,1],"dtype":kind}}
            raw=json.dumps(info).encode()
            raw+=b" "*(-len(raw)%8)
            data=struct.pack("<Q",len(raw))+raw
            return registry.read_tensor_header(io.BytesIO(data),len(data)+width*count,bnb=bnb_mode)
        header("U8",294912,True)
        for args in (("U8",16,False),("U8",1+(1<<24),True),("F16",294912,True),("I8",16,True)):
            with self.assertRaises(ValueError):
                header(*args)

    def test_every_parameter_must_have_an_exact_assignment(self):
        parts=self.entries()
        item,state,cross=bnb.matrix(parts,self.key,self.shape,self.options)
        self.assertTrue(cross)
        self.assertEqual(item.table,FP4)
        self.assertEqual(state["shape"],[3,64])
        self.assertFalse(parts)
        for name in self.entries():
            parts=self.entries()
            del parts[name]
            with self.assertRaises(ValueError):
                bnb.matrix(parts,self.key,self.shape,self.options)
        for suffix,dtype,shape in (("","F16",(96,1)),("","U8",(1,96)),(".absmax","F32",(2,)),
                                    (".quant_map","F32",(15,)),(".absmax","U8",(3,))):
            parts=self.entries()
            parts[self.key+suffix]=(*parts[self.key+suffix][:3],dtype,shape)
            with self.assertRaises(ValueError):
                bnb.matrix(parts,self.key,self.shape,self.options)
        for bad in ((66,36),(8,48),(3,48),(64,80)):
            with self.subTest(shape=bad),self.assertRaisesRegex(ValueError,"multiple of 64"):
                bnb.matrix(self.entries(shape=bad),self.key,bad,self.options)

    def test_quantization_descriptor_is_bounded_strict_json(self):
        for state in (dict(quant_type="nf4"),dict(blocksize=True),dict(blocksize=64.),dict(blocksize=32),
                      dict(shape=[3.,64]),dict(shape=[2,96]),dict(dtype="uint8"),dict(trust_remote_code=True),
                      b'{"a":1,"a":2}',b"0"*4097,b"not-json",b"["*1300+b"]"*1300):
            with self.subTest(state=str(state)[:50]),self.assertRaises(ValueError):
                bnb.matrix(self.entries(state=state),self.key,self.shape,self.options)
        for state in (dict(nested_offset=0.1),dict(nested_offset=-1),dict(nested_blocksize=128),dict(nested_dtype="float16")):
            with self.assertRaisesRegex(ValueError,"nested bitsandbytes state"):
                bnb.matrix(self.entries(state=state,nested=True),self.key,self.shape,self.options._replace(nested=True))

    def test_named_maps_must_match_actual_serialized_bytes(self):
        items=self.entries()
        items[self.key+".quant_map"][0].write_bytes(b"pad"+bytes(64))
        with self.assertRaisesRegex(ValueError,"codebook"):
            bnb.matrix(items,self.key,self.shape,self.options)
        with self.assertRaisesRegex(ValueError,"codebook"):
            bnb.matrix(self.entries(nested=True),self.key,self.shape,self.options._replace(nested=True))

    @unittest.skipIf(sys.flags.no_site,"CPU array tests")
    def test_upper_nibble_first_signed_zero_and_truncation(self):
        part,_,_=bnb.matrix(self.entries(),self.key,self.shape,self.options)
        scale=part.maxima[0]
        scale.write_bytes(b"pad"+struct.pack("<3f",1,.5,0))
        expected=b"".join(struct.pack("<ee",v,-v)*32 for v in (1.,.5,0.))
        self.assertEqual(b"".join(bnb.read_tensor(part)),expected)
        for value in (-1.,math.inf,math.nan):
            scale.write_bytes(b"pad"+struct.pack("<3f",1.,.5,value))
            with self.assertRaisesRegex(ValueError,"scales"):
                list(bnb.read_tensor(part))
        scale.write_bytes(b"pad"+bytes(11))
        with self.assertRaisesRegex(ValueError,"truncated"):
            list(bnb.read_tensor(part))
        scale.write_bytes(b"pad"+struct.pack("<3f",1.,1.,1.))
        part.value[0].write_bytes(b"pad"+bytes(95))
        with self.assertRaisesRegex(ValueError,"truncated"):
            list(bnb.read_tensor(part))

    @unittest.skipIf(sys.flags.no_site,"CPU array tests")
    def test_nested_scale_tail_and_float32_offset(self):
        import numpy as np
        part,_,_=bnb.matrix(self.entries(),self.key,self.shape,self.options)
        codes=bytes(range(256))+b"\0"
        table=np.linspace(-1,1,256,dtype="<f4").tobytes()
        groups=self.part("codes",codes,"U8",(257,))
        sub=self.part("sub",struct.pack("<ff",.25,.5),"F32",(2,))
        item=part._replace(maxima=groups,submax=sub,subtable=table,offset=.5)
        values=bnb.scales(item)
        self.assertEqual(values[[0,255,256]].tolist(),[.25,.75,0.])
        for x in (-.25,math.inf,math.nan):
            sub[0].write_bytes(b"pad"+struct.pack("<ff",.25,x))
            with self.assertRaisesRegex(ValueError,"nested bitsandbytes scales"):
                bnb.scales(item)

    @unittest.skipIf(sys.flags.no_site,"CPU array tests")
    def test_declared_bfloat16_rounding_and_fp16_overflow(self):
        import numpy as np
        code=np.frombuffer(FP4,dtype="<f4")
        for value,nearest in ((1+1/256,1.),(1+3/256,1.+2/128)):
            scales=np.array([value],dtype="<f4")
            self.assertEqual(bnb.dequantize(b"\x3b"*32,code,scales,"bfloat16"),struct.pack("<ee",nearest,-nearest)*32)
            self.assertEqual(bnb.dequantize(b"\x3b"*32,code,scales,"float16"),struct.pack("<ee",value,-value)*32)
        with self.assertRaisesRegex(ValueError,"invalid bitsandbytes block"):
            bnb.dequantize(b"\x3b"*31,code,scales,"float16")
        with self.assertRaisesRegex(ValueError,"overflowing"):
            bnb.dequantize(b"\x3b"*32,code,np.array([65536],dtype="<f4"),"float32")

    @unittest.skipIf(sys.flags.no_site,"CPU array tests")
    def test_complete_mixed_model_and_undeclared_or_orphan_tables(self):
        dims=self.geom.tensors(self.spec["vocab"])
        skip=tuple(k.removesuffix(".weight") for k in bnb.selection(dims,()) if k!=self.key)
        settings=self.options._replace(skip=skip)
        entries={k:(self.root,0,2*math.prod(s),"F16",s) for k,s in dims.items() if k!=self.key}
        entries.update(self.entries(shape=dims[self.key]))
        params,report=bnb.unpack(dict(entries),self.geom,self.spec,settings)
        self.assertEqual((report["matrices"],report["groups"],report["split_matrices"]),(1,128,1))
        self.assertEqual(set(params),set(dims))
        with self.assertRaisesRegex(ValueError,"unexpected"):
            bnb.unpack(dict(entries,orphan=entries[self.key]),self.geom,self.spec,settings)
        with self.assertRaisesRegex(ValueError,"incompatible"):
            bnb.unpack(dict(entries),self.geom,self.spec,self.options)


if __name__=="__main__":
    unittest.main(verbosity=2)
