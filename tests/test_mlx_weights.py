"""MLX import boundaries. No MLX, torch or network dependencies."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from compare_mlx_weights import original

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i+1]).resolve(strict=True)/"app"
    del sys.argv[i:i+2]
sys.path.insert(0,str(ROOT))
from models.whisper import mlx_weights as mlx, registry
from models.whisper.shape import Shape


def half(x):
    return struct.unpack("<e",struct.pack("<e",x))[0]


def table(geom,spec,file,quant):
    """An asymmetric, partially quantized MLX inventory. No giant embedding allocation."""
    entries = {}
    def add(name,dtype,shape):
        entries[name] = mlx.Storage(file,32,math.prod(shape)*(4 if dtype=="U32" else 2),dtype,shape)
    for key,shape in geom.tensors(spec["vocab"]).items():
        if key==mlx.POSITIONS:
            continue
        name = original(key)
        if quant and key.endswith(("embed_tokens.weight","fc1.weight")):
            rows,width = shape
            add(name,"U32",(rows,width*quant["bits"]//32))
            for suffix in (".scales",".biases"):
                add(name.removesuffix(".weight")+suffix,"F16",(rows,width//quant["group_size"]))
        elif len(shape)==3:
            add(name,"F16",(shape[0],shape[2],shape[1]))
        else:
            add(name,"F16",shape)
    return entries


class Import(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.file = self.root/"model.safetensors"
        self.geom = Shape(128,2,1,2,2,512,512,128)
        self.spec = dict(vocab=51866,tied=True)
        self.quant = mlx.quantizer(dict(bits=4,group_size=64))

    def test_closed_quantization_contract(self):
        for bits in (4,5,6,8):
            for group in (32,64,128):
                value = dict(bits=bits,group_size=group)
                self.assertEqual(mlx.quantizer(value),dict(value,mode="affine"))
        for value in (None,False,{},dict(bits=4),dict(self.quant,bits=4.0),dict(self.quant,group_size=True),
                      dict(self.quant,bits=7),dict(self.quant,group_size=48),dict(self.quant,mode="mxfp4"),
                      dict(self.quant,decoder=False)):
            with self.subTest(value=value),self.assertRaises(ValueError):
                mlx.quantizer(value)

    def test_compact_unaligned_header_is_mlx_only(self):
        def write(meta,dtype="U32",offsets=(0,4),trailer=b""):
            data=dict(__metadata__=meta,w=dict(shape=[1,1],dtype=dtype,data_offsets=offsets))
            header=json.dumps(data,separators=(",",":")).encode()
            if len(header)%8==0:
                header+=b" "
            self.file.write_bytes(struct.pack("<Q",len(header))+header+bytes(4)+trailer)
        for meta in (None,dict(format="mlx")):
            write(meta)
            self.assertEqual(mlx.storage(self.file)["w"].size,4)
            with self.assertRaises(ValueError):
                registry.tensor_header(self.file)
        for settings in (dict(meta=dict(format="pt")),dict(meta=None,dtype="I32"),dict(meta=None,dtype=[]),
                         dict(meta=None,offsets=(1,5)),dict(meta=None,offsets=(0,3)),dict(meta=None,trailer=b"x")):
            write(**settings)
            with self.subTest(settings=settings),self.assertRaises(ValueError):
                mlx.storage(self.file)

    def test_eot_in_added_tokens_is_mandatory_and_never_a_lexical_rank(self):
        lexical={"a":0,"b":1}
        eot="<|endoftext|>"
        for table in (lexical,lexical|{eot:2}):
            mlx.lexical_boundary(table,{2:eot},2)
            for added in ({},{1:eot},{2:"<|startoftranscript|>"}):
                with self.assertRaisesRegex(ValueError,"end-of-text"):
                    mlx.lexical_boundary(table,added,2)
        for table in ({"a":0,eot:1},lexical|{"c":2},lexical|{eot:3},{"a":0}):
            with self.assertRaisesRegex(ValueError,"end-of-text"):
                mlx.lexical_boundary(table,{2:eot},2)

    def test_rank_identity_does_not_imply_the_same_bpe_split(self):
        tokens = dict(a=1,b=2,c=3,ab=256,bc=257,abc=258)
        prefix = [["a","b"],["b","c"]]
        mlx.check_merges(tokens,prefix+[["ab","c"]])
        with self.assertRaisesRegex(ValueError,"split mismatch"):
            mlx.check_merges(tokens,prefix+[["a","bc"]])
        with self.assertRaisesRegex(ValueError,"rank mismatch"):
            mlx.check_merges(tokens,list(reversed(prefix)))

    def test_asymmetric_dimensions_and_packed_groups(self):
        for quant in (self.quant,None):
            items = table(self.geom,self.spec,self.file,quant)
            params = mlx.unpack(items,self.geom,self.spec,quant)
            self.assertEqual({k:t.shape for k,t in params.items()},self.geom.tensors(51866))
            self.assertEqual(params[mlx.POSITIONS].operation,"sinusoids")
            self.assertEqual(params["model.encoder.conv1.weight"].operation,"conv")
            self.assertEqual(sum(bool(t.affine) for t in params.values()),4 if quant else 0)
        top = "decoder.token_embedding."
        for name,dtype,shape in ((top+"scales","F16",(51866,1)),(top+"biases","F16",(1,)),
                                  (top+"weight","U32",(51866,15)),(top+"scales","U32",(51866,2)),
                                  ("encoder.conv1.weight","F16",(128,128,3)),
                                  ("decoder.positional_embedding","U32",(448,16))):
            items = table(self.geom,self.spec,self.file,self.quant)
            items[name] = items[name]._replace(shape=shape,dtype=dtype)
            with self.subTest(name=name),self.assertRaises(ValueError):
                mlx.unpack(items,self.geom,self.spec,self.quant)
        for key in (top+"biases","decoder.positional_embedding","decoder.blocks.0.mlp2.weight"):
            items = table(self.geom,self.spec,self.file,self.quant)
            del items[key]
            with self.subTest(key=key),self.assertRaises(ValueError):
                mlx.unpack(items,self.geom,self.spec,self.quant)
        items = table(self.geom,self.spec,self.file,None)
        items["encoder.positional_embedding"] = items["decoder.positional_embedding"]
        with self.assertRaisesRegex(ValueError,"unexpected"):
            mlx.unpack(items,self.geom,self.spec,None)
        with self.assertRaisesRegex(ValueError,"without packed"):
            mlx.unpack(table(self.geom,self.spec,self.file,None),self.geom,self.spec,self.quant)
        with self.assertRaisesRegex(ValueError,"unsupported packed"):
            mlx.unpack(table(self.geom,self.spec,self.file,self.quant),self.geom,self.spec,None)

    def test_single_file_index_covers_every_tensor(self):
        items = table(self.geom,self.spec,self.file,self.quant)
        target = self.root/registry.INDEX
        names = dict.fromkeys(items,self.file.name)
        meta = dict(total_size=sum(t.size for t in items.values()))
        def check(mapping,fields):
            target.write_text(json.dumps(dict(metadata=fields,weight_map=mapping)))
            mlx.index_check(json.loads(target.read_bytes()),items,self.geom,self.spec)
        check(names,meta)
        for mapping,fields in ((dict(names,extra=self.file.name),meta),(dict.fromkeys(names,"../x"),meta),
                               (names,dict(total_size=True)),(names,dict(meta,total_parameters=1)),
                               (names,dict(meta,total_parameters=True)),(names,dict(meta,extra=2)),(names,None)):
            with self.assertRaises(ValueError):
                check(mapping,fields)

    def shards(self):
        names=["model-%05d-of-00002.safetensors"%i for i in (1,2)]
        mapping=dict(zip(("a","b"),names))
        for key,name in mapping.items():
            record={key:dict(shape=[1],dtype="F16",data_offsets=[0,2]),"__metadata__":{"format":"mlx"}}
            raw=json.dumps(record,separators=(",",":")).encode()
            (self.root/name).write_bytes(struct.pack("<Q",len(raw))+raw+struct.pack("<e",float(ord(key))))
        index=self.root/registry.INDEX
        doc=dict(metadata=dict(total_size=4),weight_map=mapping)
        index.write_text(json.dumps(doc))
        return names,index,doc

    def test_strict_shard_assignment_and_locality(self):
        (a,b),index,doc=self.shards()
        files,manifest=mlx.layout(self.root)
        self.assertEqual(manifest,doc)
        self.assertEqual(files,{self.root/a,self.root/b})
        parts=mlx.tensors(files,manifest,self.geom,self.spec)
        self.assertEqual({k:v.file.name for k,v in parts.items()},doc["weight_map"])
        for mapping in (dict(a=b,b=a),dict(a=a,b=b,c=b)):
            with self.assertRaises(ValueError):
                mlx.tensors(files,dict(doc,weight_map=mapping),self.geom,self.spec)
        (self.root/b).write_bytes((self.root/a).read_bytes())
        with self.assertRaisesRegex(ValueError,"duplicate or misassigned"):
            mlx.tensors(files,manifest,self.geom,self.spec)
        for mapping,pattern in (
                ({},"invalid"),([],"invalid"),(dict(a=True),"unsafe"),({"":a},"unsafe"),
                (dict(a="/x.safetensors"),"unsafe"),(dict(a="../x.safetensors"),"unsafe"),
                (dict(a="adapter_model-00001-of-00001.safetensors"),"unsafe"),
                (dict(a=a),"incomplete"),(dict(a=a,b=b.replace("00002-of","00003-of")),"incomplete"),
                (dict(a=a,b=b,c=registry.WEIGHTS),"ambiguous"),
                (dict(a="x.safetensors",b="X.safetensors"),"ambiguous"),
                ({str(i):f"x{i}.safetensors" for i in range(257)},"oversized")):
            index.write_text(json.dumps(dict(doc,weight_map=mapping)))
            with self.subTest(pattern=pattern),self.assertRaisesRegex(ValueError,pattern):
                mlx.layout(self.root)
        index.write_text('{"metadata": {}, "weight_map": {"a":"a.safetensors","a":"b.safetensors"}}')
        with self.assertRaisesRegex(ValueError,"duplicate key"):
            mlx.layout(self.root)
        index.write_text(json.dumps(doc))
        (self.root/b).unlink()
        with self.assertRaisesRegex(ValueError,"regular local"):
            mlx.layout(self.root)
        (self.root/b).symlink_to(a)
        with self.assertRaisesRegex(ValueError,"regular local"):
            mlx.layout(self.root)
        index.rename(self.root/"file")
        index.symlink_to("file")
        with self.assertRaisesRegex(ValueError,"regular local"):
            mlx.layout(self.root)

    def test_paired_directory_guards_require_explicit_mlx_and_clean_inputs(self):
        (a,b),index,_=self.shards()
        meta=Path(self.enterContext(TemporaryDirectory()))
        (self.root/"config.json").write_text('{"model_type":"whisper","n_audio_ctx":1500}')
        with self.assertRaisesRegex(ValueError,"classic MLX"):
            registry.plan_import(self.root,metadata_root=meta)
        (self.root/"multilingual.tiktoken").touch()
        self.assertTrue(registry.metadata_source(self.root))
        with self.assertRaisesRegex(ValueError,"MLX Whisper requires --metadata"):
            registry.plan_import(self.root)
        for path in (index,self.root/a,self.root/b):
            with self.assertRaisesRegex(ValueError,"complete checkpoint directory"):
                registry.plan_import(path,metadata_root=meta)
        for folder in (self.root,meta):
            for name in (registry.WEIGHTS,"model.bin","adapter_config.json","bad.npz","bad.PY","bad.so",
                         "x.safetensors","other.index.json","vocabulary.txt","CONFIG.JSON"):
                file=folder/name
                file.touch()
                with self.subTest(name=name),self.assertRaisesRegex(ValueError,"mixed or unsupported"):
                    registry.plan_import(self.root,metadata_root=meta)
                file.unlink()
        for path in (self.root/"tokenizer.json",meta/"gpt2.tiktoken"):
            path.touch()
            with self.assertRaisesRegex(ValueError,"conflicting local"):
                registry.plan_import(self.root,metadata_root=meta)
            path.unlink()
        model=self.root/"model.json"
        model.touch()
        self.assertFalse(registry.metadata_source(self.root))
        model.unlink()
        link=meta/"link"
        link.symlink_to(self.root)
        self.assertFalse(registry.metadata_source(link))
        with self.assertRaisesRegex(ValueError,"classic MLX"):
            registry.register(link,meta/"output",metadata_root=meta)
        with self.assertRaisesRegex(ValueError,"separate"):
            registry.register(self.root,meta/"output",metadata_root=meta)

    def test_recheck_every_shard_index_and_paired_metadata_before_publish(self):
        (a,b),index,_=self.shards()
        meta=Path(self.enterContext(TemporaryDirectory()))
        paths=(self.root/"config.json",self.root/"multilingual.tiktoken",meta/"merges.txt",meta/"tokenizer.json")
        for path in paths:
            path.touch()
        with patch.object(registry,"plan_import",return_value=SimpleNamespace(metadata_guard=None)):
            for path in (*paths,index,self.root/a,self.root/b,meta/"bad.py"):
                _,_,stable=registry._prepare(self.root,None,None,meta,None,None,None)
                self.assertTrue(stable())
                path.write_bytes(b"changed")
                self.assertFalse(stable())

    def test_alignment_heads_must_match_the_chosen_decoder(self):
        self.file.write_bytes(struct.pack("<qqqq",0,0,0,1))
        item = mlx.Storage(self.file,0,32,"I64",(2,2))
        data = {"generation_config.json":{}}
        mlx.alignment(item,data,self.geom,self.spec,[])
        self.assertEqual(data["generation_config.json"]["alignment_heads"],[[0,0],[0,1]])
        data["generation_config.json"]["alignment_heads"] = [[0,1]]
        with self.assertRaisesRegex(ValueError,"alignment heads differ"):
            mlx.alignment(item,data,self.geom,self.spec,[])
        for raw in (struct.pack("<qqqq",0,0,1,1),bytes(32),bytes(29)):
            self.file.write_bytes(raw)
            with self.assertRaises(ValueError):
                mlx.alignment(item,data,self.geom,self.spec,[])

    @unittest.skipIf(sys.flags.no_site,"CPU array tests")
    def test_little_endian_codes_signed_scales_and_two_fp16_roundings(self):
        import numpy as np
        for bits in (4,5,6,8):
            for group in (32,64,128):
                codes = [((i*17+3)%(1<<bits)) for i in range(group*2)]
                word = sum(value<<(i*bits) for i,value in enumerate(codes))
                raw = word.to_bytes(group*2*bits//8,"little")
                scale = np.array([-.01,.013],dtype="<f2")
                bias = np.array([.03,-.4],dtype="<f2")
                expected = [half(half(q*float(scale[i//group]))+float(bias[i//group])) for i,q in enumerate(codes)]
                single = [half(q*float(scale[i//group])+float(bias[i//group])) for i,q in enumerate(codes)]
                self.assertNotEqual(expected,single)
                self.assertEqual(mlx.dequantize(raw,bits,group,scale,bias),struct.pack("<"+"e"*len(codes),*expected))

    @unittest.skipIf(sys.flags.no_site,"CPU array tests")
    def test_q4_oracle_senses_reversed_words_and_one_round(self):
        import numpy as np
        from check_mlx_q4 import checks, different, nibbles, reference
        words=np.array([0x76543210,0xfedcba98]*8,dtype="<u4").reshape(2,8)
        codes=nibbles(words)
        self.assertEqual(codes.shape,(2,64))
        self.assertEqual(codes[0].tolist(),list(range(16))*4)
        scale=np.array([-.01,.013],dtype="<f2")
        bias=np.array([.03,-.4],dtype="<f2")
        two,single=reference(codes,scale,bias)
        self.assertGreater(different(two,single),0)
        self.assertGreater(checks(codes,words,scale,bias,two),8)
        wrong=nibbles(words.byteswap())
        self.assertFalse(np.array_equal(codes,wrong))
        self.assertGreater(different(reference(wrong,scale,bias)[0],two),0)

    @unittest.skipIf(sys.flags.no_site,"CPU array tests")
    def test_unused_entries_can_overflow_but_selected_entries_cannot(self):
        import numpy as np
        for bits in (4,5):
            raw=bytes(64*bits//8)
            scales=np.array([-65504],dtype="<f2")
            biases=np.array([-0.],dtype="<f2")
            zeros=mlx.dequantize(raw,bits,64,scales,biases)
            self.assertEqual(zeros,struct.pack("<e",-0.)*64)
            with self.assertRaisesRegex(ValueError,"overflowing"):
                mlx.dequantize(bytes([2])+raw[1:],bits,64,scales,biases)
            for corrupt in (raw[:-1],raw+bytes(1)):
                with self.assertRaisesRegex(ValueError,"affine block"):
                    mlx.dequantize(corrupt,bits,64,scales,biases)

    @unittest.skipIf(sys.flags.no_site,"CPU array tests")
    def test_all_codes_and_affine_rounding_against_unpacked_numpy(self):
        import numpy as np
        rng=np.random.default_rng(812)
        for bits in (4,5,6,8):
            for group in (32,64,128):
                codes=np.arange(1<<bits,dtype="u1")
                values=np.resize(codes,(257,group))
                rng.shuffle(values,axis=0)
                lanes=np.unpackbits(values[...,None],axis=2,bitorder="little")[...,:bits]
                raw=np.packbits(lanes.reshape(-1),bitorder="little").tobytes()
                scales=rng.uniform(-.01,.01,len(values)).astype("<f2")
                scales[scales==0]=.001
                scales[:4]=[2**-24,-2**-24,2**-14,-2**-14]
                bias=rng.uniform(-.5,.5,len(values)).astype("<f2")
                bias[:4]=[0.,-0.,2**-24,-2**-24]
                expected=values.astype("<f2")*scales[:,None]+bias[:,None]
                self.assertEqual(mlx.dequantize(raw,bits,group,scales,bias),expected.tobytes())

    @unittest.skipIf(sys.flags.no_site,"CPU array tests")
    def test_split_affine_tables_reuse_offsets_only_within_the_same_file(self):
        codes=bytes([0x21])*32
        scales=struct.pack("<e",-.5)
        biases=struct.pack("<e",.75)
        expected=struct.pack("<ee",.25,-.25)*32
        for allocation in ("aaa","aab","aba","abb","abc"):
            buffers={k:bytearray(b"pad") for k in allocation}
            parts=[]
            for key,data,dtype,shape in zip(allocation,(codes,scales,biases),("U32","F16","F16"),((1,8),(1,1),(1,1))):
                parts.append(mlx.Storage(self.root/key,len(buffers[key]),len(data),dtype,shape))
                buffers[key].extend(data)
            for key,raw in buffers.items():
                (self.root/key).write_bytes(raw)
            value,scale,bias=parts
            item=mlx.Tensor(value,"affine",(4,64,scale,bias),(1,64))
            with self.subTest(allocation=allocation):
                self.assertEqual(b"".join(mlx.read_tensor(item)),expected)
                report=mlx.report(self.quant,{"x":item},sharded=True)
                self.assertEqual(report["negative_scales"],1)
                self.assertEqual(report["scales_sha256"],hashlib.sha256(scales).hexdigest())
                self.assertEqual(report["biases_sha256"],hashlib.sha256(biases).hexdigest())
        self.assertEqual(len({p.start for p in parts}),1)
        for part,invalid in ((value,codes[:-1]),(scale,b""),(scale,b"\0\0"),(bias,struct.pack("<e",math.nan))):
            part.file.write_bytes(b"pad"+invalid)
            with self.assertRaises(ValueError):
                list(mlx.read_tensor(item))
            if part is not value:
                with self.assertRaises(ValueError):
                    mlx.report(self.quant,{"x":item},sharded=True)
            part.file.write_bytes(buffers[part.file.name])

    @unittest.skipIf(sys.flags.no_site,"CPU array tests")
    def test_affine_groups_across_chunks_and_invalid_tables(self):
        import numpy as np
        groups = 4097
        raw = bytes([255])*(groups*64*5//8)
        scales = np.arange(1,groups+1,dtype="<f4").astype("<f2")/np.float16(2048)
        scales[0] = -.125
        biases = np.ones(groups,dtype="<f2")
        packed = mlx.Storage(self.file,3,len(raw),"U32",(groups,10))
        scale = mlx.Storage(self.file,3+len(raw),groups*2,"F16",(groups,1))
        bias = scale._replace(start=scale.start+scale.size)
        item = mlx.Tensor(packed,"affine",(5,64,scale,bias),(groups,64))
        def write():
            self.file.write_bytes(b"pad"+raw+scales.tobytes()+biases.tobytes())
        write()
        chunks = list(mlx.read_tensor(item))
        self.assertEqual(len(chunks),2)
        result = np.frombuffer(b"".join(chunks),dtype="<f2").reshape(groups,64)
        self.assertTrue((result==(scales*31+biases)[:,None]).all())
        report = mlx.report(mlx.quantizer(dict(bits=5,group_size=64)),{"sample":item})
        self.assertEqual((report["negative_scales"],report["groups"]),(1,groups))
        scales[-1] = 65504
        write()
        with self.assertRaisesRegex(ValueError,"overflowing"):
            list(mlx.read_tensor(item))
        for value in (0.,-0.,math.inf,math.nan):
            scales[-1] = value
            write()
            with self.assertRaises(ValueError):
                mlx.report(self.quant,{"test":item})
        scales[-1] = 1
        biases[-1] = math.inf
        write()
        with self.assertRaises(ValueError):
            list(mlx.read_tensor(item))

    @unittest.skipIf(sys.flags.no_site,"CPU array tests")
    def test_convolution_and_generated_position_boundaries(self):
        import numpy as np
        array = np.arange(129*3*4,dtype="<f2").reshape(129,3,4)
        self.file.write_bytes(array.tobytes())
        part = mlx.Storage(self.file,0,array.nbytes,"F16",array.shape)
        item = mlx.Tensor(part,"conv",None,(129,4,3))
        self.assertEqual(b"".join(mlx.read_tensor(item)),array.swapaxes(1,2).tobytes())
        pos = np.frombuffer(b"".join(mlx.sinusoids(1500,128)),dtype="<f2").reshape(1500,128)
        self.assertTrue((pos[0,:64]==0).all() and (pos[0,64:]==1).all())
        self.assertAlmostEqual(float(pos[-1,0]),math.sin(1499),delta=2**-11)
        self.assertAlmostEqual(float(pos[-1,63]),math.sin(1499/10000),delta=2**-11)


if __name__=="__main__":
    unittest.main(verbosity=2)
