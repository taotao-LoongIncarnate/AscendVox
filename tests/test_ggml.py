"""Tiny binary fixtures for the GGML layout and quantized Whisper import."""
import hashlib
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i+1]).resolve(strict=True)/"app"
    del sys.argv[i:i+2]
sys.path.insert(0,str(ROOT))
from models.whisper import ggml

try:
    import numpy as np
except ImportError:
    np = None


def ints(*values):
    return struct.pack(f"<{len(values)}i",*values)


def tensor(name, shape, tag, payload):
    return ints(len(shape),len(name),tag,*shape[::-1])+name.encode("ascii")+payload


class Format(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/"fixture.bin"
        self.expected = {"model.decoder.embed_tokens.weight":(4,32), "model.encoder.conv1.bias":(32,)}
        self.geom = SimpleNamespace(num_mel_bins=80, d_model=32, max_source_positions=1500,
                                    max_target_positions=448, encoder_attention_heads=1,
                                    decoder_attention_heads=1,encoder_layers=1,decoder_layers=1,
                                    tensors=lambda n,tied:dict(self.expected))
        self.spec = dict(eos=2,tied=True,vocab=4)
        self.tok = {"model":{"vocab":{"A":0,"Ġ":1}}}
        self.filters = bytes(80*201*4)
        # A zero bank may appear only in this fixture, after pin substitution.
        self.pin = hashlib.sha256(self.filters).hexdigest()
        self.head = b"lmgg"+ints(4,1500,32,1,1,448,32,1,1,80)
        self.bank = ints(80,201)+self.filters
        self.vocab = ints(2)+ints(1)+b"A"+ints(1)+b" "
        self.conv = tensor("encoder.conv1.bias",(32,1),0,bytes(128))
        self.embed = tensor("decoder.token_embedding.weight",(4,32),7,bytes(4*24))
        self.body = self.head+ints(1009)+self.bank+self.vocab+self.conv+self.embed

    def parse(self, blob, *, pin=True):
        self.path.write_bytes(blob)
        with patch.dict(ggml.MEL,{80:(self.pin,)} if pin else {}):
            return ggml.table(self.path,self.geom,self.spec,self.tok)

    def test_shapes_and_storage(self):
        found = self.parse(self.body)
        self.assertTrue(ggml.is_ggml(self.path))
        self.assertEqual(found["model.encoder.conv1.bias"][2:],(128,"F32",(32,)))
        self.assertEqual(found["model.decoder.embed_tokens.weight"][2:],(96,"Q5_1",(4,32)))
        for ftype,kind,length in ((0,0,512),(1,1,256),(2007,8,136),(2008,6,88),
                                  (2002,2,72),(2003,3,80),(2009,7,96)):
            mat = tensor("decoder.token_embedding.weight",(4,32),kind,bytes(length))
            found = self.parse(self.head+ints(ftype)+self.bank+self.vocab+mat+self.conv)
            self.assertEqual(found["model.decoder.embed_tokens.weight"][2],length)

    def test_reject_wrong_layout_and_trailing_bytes(self):
        for raw in (self.body[:-1], self.body+b"\xff", self.body+self.embed,
                    self.body.replace(self.conv,b""), self.head+ints(9)+self.body[48:],
                    self.body.replace(b"lmgg",b"ggml"), self.body[:4]+ints(5)+self.body[8:],
                    self.body[:-len(self.embed)]+ints(5,1,7), self.body[:-len(self.embed)]+ints(1,-1,7),
                    self.body[:-len(self.embed)]+ints(1,12,20),
                    self.body[:-len(self.embed)]+tensor("decoder.token_embedding.weight",(32,4),7,b""),
                    self.body[:-len(self.embed)]+tensor("decoder.token_embedding.weight",(4,32),8,bytes(136))):
            with self.assertRaises(ValueError):
                self.parse(raw)
        self.path.write_bytes(b"GGUF")
        with self.assertRaisesRegex(ValueError,"GGUF"):
            ggml.is_ggml(self.path)

    def test_frontend_identity(self):
        self.assertEqual(set(ggml.byte_alphabet().values()),set(range(256)))
        with self.assertRaisesRegex(ValueError,"Mel filters"):
            self.parse(self.body,pin=False)
        for vocab in (ints(-1), ints(2)+ints(1)+b"B"+ints(1)+b" ",
                      ints(2)+ints(2048), self.vocab[:-1]+b"A"):
            with self.assertRaisesRegex(ValueError,"token count|vocabulary"):
                self.parse(self.body.replace(self.vocab,vocab))

    def test_files_api_keeps_magic_and_rewinds_input(self):
        from io import BytesIO
        from models.whisper.input_files import model_files
        for name in ("ggml-tiny.en-q5_1.bin", "local.ggml"):
            stream = BytesIO(b"xy"+self.body)
            stream.seek(2)
            with model_files({name:stream}) as folder:
                self.assertEqual((folder/name).read_bytes(),self.body)
                self.assertEqual(stream.tell(),2)
            self.assertFalse(folder.exists())
        for name, data in [("../a.ggml",self.body),("ggml-tiny.bin",b"GGUF"),
                           ("local.ggml",b"PK\x03\x04"),("a/b.ggml",self.body)]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                with model_files({name:data}):
                    self.fail("invalid input accepted")

    @unittest.skipUnless(np is not None,"NumPy required for block arithmetic")
    def test_each_quantized_block(self):
        # Use asymmetric nibbles and a non-periodic fifth bit in both halves.
        q = [(13*i + i//3 + 7)%32 for i in range(32)]
        low = bytes((q[i]&15) | ((q[i+16]&15)<<4) for i in range(16))
        high = sum((v>>4)<<i for i,v in enumerate(q)).to_bytes(4,"little")
        signed = list(range(-16,16))
        for kind,extra,bias,levels in [
                ("Q4_0",low,0.,[(v&15)-8 for v in q]),
                ("Q4_1",low,-2.,[v&15 for v in q]),
                ("Q5_0",high+low,0.,[v-16 for v in q]),
                ("Q5_1",high+low,-2.,q),
                ("Q8_0",struct.pack("<32b",*signed),0.,signed)]:
            b = struct.pack("<e",.125)+(struct.pack("<e",bias) if bias else b"")+extra
            with self.subTest(kind=kind):
                values = ggml.dequantize(b*3,kind)
                self.assertEqual(values.dtype,np.float32)
                self.assertEqual(values.tolist(),[[v*.125+bias for v in levels]]*3)
                with self.assertRaises(ValueError):
                    ggml.dequantize(struct.pack("<e",float("nan"))+b[2:],kind)
                with self.assertRaises(ValueError):
                    ggml.dequantize(b[:-1],kind)

    @unittest.skipUnless(np is not None,"NumPy required for block arithmetic")
    def test_nonfinite_or_overflow_and_truncation(self):
        with self.assertRaisesRegex(ValueError,"minimum"):
            ggml.dequantize(struct.pack("<ee",1.,float("inf"))+bytes(20),"Q5_1")
        item = self.path,0,34,"Q8_0",(1,32)
        self.path.write_bytes(struct.pack("<e",32768.)+bytes([3])*32)
        with self.assertRaisesRegex(ValueError,"overflowing"):
            list(ggml.read_tensor(item))
        self.path.write_bytes(bytes(32))
        with self.assertRaisesRegex(ValueError,"truncated"):
            list(ggml.read_tensor(item))


if __name__=="__main__":
    unittest.main(verbosity=2)
