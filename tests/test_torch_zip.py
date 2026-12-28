"""Offline tests for the data-only torch ZIP reader, with no torch runtime required."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT=Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i=sys.argv.index("--stage")
    ROOT=Path(sys.argv[i+1]).resolve(strict=True)/"app"
    del sys.argv[i:i+2]
sys.path.insert(0,str(ROOT))
from models.whisper import lora, torch_zip as tz


def text(s):
    b=s.encode()
    return b"X"+struct.pack("<I",len(b))+b


def descriptor(*,kind="HalfStorage",offset=0,strides=(3,1),location="cpu",count=6,dims=(2,3),storage="0"):
    # Hand-encode the subset emitted by the CPU exporter. These bytes are never unpickled.
    source=b"("+text("storage")+b"ctorch\n"+kind.encode()+b"\n"+text(storage)+text(location)+b"K"+bytes([count])+b"tQ"
    size=b"K"+bytes([dims[0]])+b"K"+bytes([dims[1]])+b"\x86"
    stride=b"K"+bytes([strides[0]])+b"K"+bytes([strides[1]])+b"\x86"
    return (b"ctorch._utils\n_rebuild_tensor_v2\n("+source+b"K"+bytes([offset])+size+stride+
            b"\x89ccollections\nOrderedDict\n)RtR")


def state(name="model.encoder.conv1.weight",**kwargs):
    return b"\x80\x02}("+text(name)+descriptor(**kwargs)+b"u."


class TorchZip(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root=Path(td.name)
        self.weight=self.root/"pytorch_model.bin"

    def export(self,table,raw=bytes(12),order=b"little",version=b"3\n",extra=None):
        with zipfile.ZipFile(self.weight,"w") as z:
            z.writestr("archive/data.pkl",table)
            z.writestr("archive/data/0",raw)
            z.writestr("archive/byteorder",order)
            z.writestr("archive/version",version)
            if extra:
                z.writestr("archive/"+extra,b"x")

    def test_valid_metadata_has_no_side_effects(self):
        self.export(state())
        key="model.encoder.conv1.weight"
        data=tz.archive(self.weight,None)[key]
        self.assertEqual(data[-1],(2,3))
        self.assertEqual(data[3],"F16")
        self.assertEqual(list(self.root.iterdir()),[self.weight])
        self.assertEqual(tz.openai_name("encoder.blocks.2.attn.query.bias"),
                         "model.encoder.layers.2.self_attn.q_proj.bias")
        self.assertEqual(tz.openai_name("decoder.blocks.12.cross_attn.key.weight"),
                         "model.decoder.layers.12.encoder_attn.k_proj.weight")
        self.assertEqual(tz.openai_name("encoder.positional_embedding"),"model.encoder.embed_positions.weight")

    def adapter(self, *, first=None, second=None, kind="BFloat16Storage", other="B"):
        name="model.encoder.layers.0.self_attn.q_proj"
        prefix="base_model.model."+name+".lora_"
        a=descriptor(kind=kind,strides=(1,2))
        b=descriptor(kind="FloatStorage",count=4,dims=(2,2),strides=(2,1),storage="1")
        data=b"\x80\x02}("+text(prefix+"A.weight")+a+text(prefix+other+".weight")+b+b"u."
        if first is None:
            first=b"".join(struct.pack("<f",n)[2:] for n in (1,0,2,1,3,2))
        if second is None:
            second=struct.pack("<4f",0,1,2,0)
        self.weight=self.root/lora.TORCH_WEIGHTS
        with zipfile.ZipFile(self.weight,"w") as z:
            for k,v in (("data.pkl",data),("data/0",first),("data/1",second),("version",b"3\n")):
                z.writestr("archive/"+k,v)
        base=self.root/"base"
        base.write_bytes(struct.pack("<6e",1,2,3,4,5,6))
        options={name:lora.Setting(2,4,2)}
        parts={name+".weight":(base,0,12,"F16",(2,3))}
        rows,types=lora.matrices(self.weight,options,parts,verify_crc=True)
        return rows[name+".weight"],types

    def test_adapter_rejects_other_objects_keys_and_wrong_crc(self):
        with self.assertRaisesRegex(ValueError,"unexpected adapter tensor"):
            self.adapter(other="C")
        with patch("pickle.load",side_effect=AssertionError("pickle.load")), \
             patch("pickle.loads",side_effect=AssertionError("pickle.loads")), \
             patch("pickle.Unpickler",side_effect=AssertionError("pickle.Unpickler")):
            change,types=self.adapter()
        self.assertEqual(types,{"BF16":1,"F32":1})
        self.assertTrue(change.a.transpose and not change.b.transpose)
        with self.weight.open("r+b") as f:
            f.seek(change.a.offset)
            f.write(b"\xff")
        with self.assertRaisesRegex(ValueError,"CRC"):
            lora.matrix_table(self.weight,verify_crc=True)
        for payload in (b"\x80\x02cunknown\nobject\n.",state(kind="IntStorage"),state(offset=2)):
            self.export(payload)
            with self.assertRaises(ValueError):
                lora.matrix_table(self.weight)
        self.weight.write_bytes(b"unframed pickle")
        with self.assertRaisesRegex(ValueError,"torch ZIP"):
            lora.matrix_table(self.weight)

    def test_adapter_merge_order_precision_and_crc(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("NumPy required for numeric import")
        def merged(change):
            return b"".join(lora.merged_blocks(change))
        change,_=self.adapter()
        self.assertEqual(struct.unpack("<6e",merged(change)),(1,4,7,8,13,18))
        # Casting either factor to F16 before multiplying would underflow or overflow.
        small=struct.pack("<6f",*([1e-8]*6))
        change,_=self.adapter(kind="FloatStorage",first=small,second=struct.pack("<4f",1e6,0,0,1e6))
        self.assertEqual(merged(change),struct.pack("<6e",*(x+.02 for x in range(1,7))))
        with self.weight.open("r+b") as f:
            f.seek(change.b.offset)
            f.write(b"\xff")
        with self.assertRaisesRegex(ValueError,"CRC"):
            merged(change)
        change,_=self.adapter(second=struct.pack("<4f",float("nan"),0,0,1))
        with self.assertRaisesRegex(ValueError,"non-finite"):
            merged(change)

    def test_reject_unsupported_values_and_executable_formats(self):
        for value in (state(kind="IntStorage"),state(location="disk"),state(offset=1),state(count=5),
                      state(strides=(0,1)),state()[:-2]+text("model.encoder.conv1.weight")+descriptor()+b"u.",
                      state()+b"extra",b"\x80\x02cunknown\nobject\n.",b"\x80\x02}b.",
                      b"\x80\x02}("+text("x")+b"X\x00\x00\x00\x00u."):
            with self.subTest(length=len(value)),self.assertRaises((ValueError,IndexError)):
                tz.dictionary(value)

    def test_byte_order_size_extra_files_and_openai_dimensions(self):
        for args in (dict(order=b"big"),dict(raw=b"short"),dict(version=b"2"),dict(extra="data/2"),
                     dict(extra="code/model.py"),dict(extra="../other"),dict(extra="constants.pkl")):
            self.export(state(),**args)
            with self.assertRaises(ValueError):
                tz.archive(self.weight,None)
        self.export(state())
        with self.assertRaisesRegex(ValueError,"OpenAI dimensions"):
            tz.archive(self.weight,{"n_vocab":51865})

    def test_exact_shard_set_is_mandatory(self):
        index=self.root/tz.INDEX
        parts=[f"pytorch_model-{i:05d}-of-00002.bin" for i in (1,2)]
        valid=dict(zip(("x","y"),parts))
        index.write_text(json.dumps(dict(weight_map=valid)))
        self.assertEqual(tz.weight_map(index,set(parts)),valid)
        for files in ({parts[0]},{"pytorch_model.bin"},{"../x.bin"},{"pytorch_model-00002-of-00001.bin"},
                      {parts[0],"pytorch_model-00002-of-00003.bin"}):
            index.write_text(json.dumps(dict(weight_map={str(i):k for i,k in enumerate(files)})))
            with self.assertRaises(ValueError):
                tz.weight_map(index,files)

    @unittest.skipIf(sys.flags.no_site, "numeric and CRC cases run in CPU suite")
    def test_column_major_and_crc(self):
        expected=struct.pack("<6e",1.,2.,3.,4.,5.,6.)
        for kind,fmt in (("FloatStorage","f"),("HalfStorage","e"),("BFloat16Storage","H")):
            numbers=[1.,4.,2.,5.,3.,6.]
            if fmt=="H":
                numbers=[int.from_bytes(struct.pack("<f",v)[2:],"little") for v in numbers]
            raw=struct.pack("<6"+fmt,*numbers)
            self.export(state(strides=(1,2),kind=kind),raw=raw)
            member=next(iter(tz.archive(self.weight,None).values()))
            self.assertEqual(b"".join(tz.blocks(member)),expected)
            with self.weight.open("r+b") as file:
                file.seek(member[1])
                file.write(bytes([raw[0]^1]))
            with self.assertRaisesRegex(ValueError,"CRC"):
                list(tz.blocks(member))

    @unittest.skipIf(sys.flags.no_site, "numeric and CRC cases run in CPU suite")
    def test_crc_in_streaming_order(self):
        data=struct.pack("<6e",*range(6))
        self.export(state(),data)
        member=next(iter(tz.archive(self.weight,None).values()))
        self.assertEqual(hashlib.sha256(b"".join(tz.blocks(member))).digest(),hashlib.sha256(data).digest())
        with self.weight.open("r+b") as file:
            file.seek(member[1])
            file.write(b"\x01")
        with self.assertRaisesRegex(ValueError,"CRC"):
            list(tz.blocks(member))


if __name__=="__main__":
    unittest.main(verbosity=2)
