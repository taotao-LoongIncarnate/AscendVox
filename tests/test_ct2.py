"""Small CT2 binary fixtures. Never import native CT2 or PyTorch here."""
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i+1]).resolve(strict=True) / "app"
    del sys.argv[i:i+2]
sys.path.insert(0, str(ROOT))
from models.whisper.ct2 import table, read_tensor, read_vocabulary, unpack, quantization_report, tokenizer_data
from models.whisper.registry import decoder_bos, _ct2_pin, probe


def string(name):
    b = name.encode("ascii")+b"\0"
    return struct.pack("<H",len(b))+b


def binary(items,aliases=(),version=6):
    data = struct.pack("<I",version)+string("WhisperSpec")+struct.pack("<II",3,len(items))
    for name,shape,kind,raw in items:
        data += string(name)+struct.pack("<B",len(shape))
        data += struct.pack("<"+"I"*len(shape),*shape)+struct.pack("<BI",kind,len(raw))+raw
    return data+struct.pack("<I",len(aliases))+b"".join(string(a)+string(b) for a,b in aliases)


class CT2(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.file = Path(directory.name)/"model.bin"
        self.weight = ("x/weight",(2,3),1,bytes((1,2,3,255,254,253)))
        self.scale = ("x/weight_scale",(2,),0,struct.pack("<ff",2.,4.))

    def load(self, data):
        self.file.write_bytes(data)
        return table(self.file)

    def test_runtime_vocabulary_is_reloaded_after_timestamp_extension(self):
        from models.whisper import ct2
        folder=self.file.parent
        (folder/"config.json").write_text("{}")
        words=[str(i) for i in range(50256)]+["<|endoftext|>","<|startoftranscript|>"]
        stamps=[f"<|{i//50}.{(i%50)*2:02d}|>" for i in range(1501)]
        complete=words+stamps
        (folder/"vocabulary.json").write_text(json.dumps(complete))
        vocab={k:i for i,k in enumerate(complete)}
        cfg=dict(vocab_size=len(complete),num_mel_bins=80)
        for extended in (True,False):
            tk=Mock()
            tk.to_str.return_value='{"updated":true}'
            tk.get_vocab.side_effect=[{k:i for i,k in enumerate(words)},vocab] if extended else [vocab]
            with patch.object(ct2,"load_tokenizer",return_value=tk),patch.object(ct2,"normalize_metadata") as normalize:
                ct2.read_metadata(folder,None,cfg,tokdata={"updated":False})
                self.assertEqual(normalize.call_args.args[4],{"updated":extended})
                self.assertIs(normalize.call_args.kwargs["_tokenizer"],None if extended else tk)
                if extended:
                    tk.add_tokens.assert_called_once_with(stamps)
                else:
                    tk.add_tokens.assert_not_called()

    def test_empty_multilingual_token_preserves_every_subsequent_id(self):
        words=[str(i) for i in range(50256)]+["","<|endoftext|>","<|startoftranscript|>"]
        words[80]="a\u2028b"
        for ext in ("txt","json"):
            path=self.file.with_suffix("."+ext)
            for bad in (None, 0, 50257):
                sample=words.copy()
                if bad is not None:
                    sample[50256],sample[bad]=sample[bad],sample[50256]
                path.write_text(json.dumps(sample) if ext=="json" else "\n".join(sample)+"\n", encoding="utf8")
                if bad is None:
                    self.assertEqual(read_vocabulary(path,len(sample)),words)
                else:
                    with self.assertRaisesRegex(ValueError, "vocabulary"):
                        read_vocabulary(path,len(sample))

    def test_english_generation_bos_is_distinct_from_tokenizer_bos(self):
        en=dict(eos=50256,sot=50257,multilingual=False)
        for bos in (50256,50257):
            value=dict(bos_token_id=bos)
            self.assertEqual(decoder_bos(value,value,**en),bos)
        for x,y in ((50257,50256),(50255,50255),(True,1),(50256.0,50256)):
            with self.assertRaisesRegex(ValueError,"bos_token_id"):
                decoder_bos(dict(bos_token_id=x),dict(bos_token_id=y),**en)
        with self.assertRaisesRegex(ValueError,"bos_token_id"):
            decoder_bos(dict(bos_token_id=50258),{},eos=50257,sot=50258,multilingual=True)

    def test_alias_uses_the_original_scale_and_row_offset(self):
        data = binary([self.weight,self.scale],[("copy/weight","x/weight")])
        items = self.load(data)
        self.assertEqual(items["x/weight"],items["copy/weight"])
        row = items["copy/weight"].rows(1,2)
        self.assertEqual(row.shape,(1,3))
        self.assertEqual(row.scale,(items["x/weight"].scale[0]+4,1))
        self.assertEqual(row.offset,items["x/weight"].offset+3)

    def test_scale_report_counts_physical_groups_once_in_source_order(self):
        other = ("y/weight",(1,2,3),1,bytes(6))
        row_scale = ("y/weight_scale",(1,),0,struct.pack("<f",.125))
        fused = ("z/weight",(3,2),2,bytes(12))
        shared = ("z/weight_scale",(),0,struct.pack("<f",8.))
        items = self.load(binary([self.weight,other,fused,row_scale,shared,self.scale],
                                 [("copy/weight","x/weight")]))
        z = items["z/weight"]
        parts = {"x":items["x/weight"],"x_alias":items["copy/weight"],"y":items["y/weight"]}
        parts.update({i:z.rows(i,i+1) for i in range(3)})
        report = quantization_report(items,parts)
        self.assertEqual(report["I8"],dict(scope="output_row",source_tensors=2,scale_count=3,
            minimum=.125,maximum=4.,mapped_tensors=3,mapped_elements=18,
            scales_sha256=hashlib.sha256(row_scale[-1]+self.scale[-1]).hexdigest()))
        self.assertEqual(report["I16"],dict(scope="source_tensor",source_tensors=1,scale_count=1,
            minimum=8.,maximum=8.,mapped_tensors=3,mapped_elements=6,
            scales_sha256=hashlib.sha256(shared[-1]).hexdigest()))
        self.assertEqual(quantization_report({},{}),{})

    def test_invalid_or_truncated_scales_fail_during_probe(self):
        for number in (math.nan,-math.inf,math.inf,0.,-1.):
            items = self.load(binary([self.weight,("x/weight_scale",(2,),0,struct.pack("<ff",2,number))]))
            with self.subTest(number=number), self.assertRaisesRegex(ValueError,"scale"):
                quantization_report(items,items)
        item = self.load(binary([self.weight,self.scale]))["x/weight"]
        wrong = item._replace(scale=(item.scale[0],1))
        with self.assertRaisesRegex(ValueError,"scale count"):
            quantization_report({"x":wrong},{})
        self.file.write_bytes(self.file.read_bytes()[:item.scale[0]+7])
        with self.assertRaisesRegex(ValueError,"truncated"):
            quantization_report({"x":item},{})

    def test_ct2_external_tokenizer_pins_original_bytes_and_never_replaces_a_source(self):
        root = self.file.parent
        path = root/"donor"/"tokenizer.json"
        path.parent.mkdir()
        raw = b'{"model": {}}\n'
        path.write_bytes(raw)
        pin = hashlib.sha256(raw).hexdigest()
        external = _ct2_pin(path,pin)
        data, receipt = tokenizer_data(root,external)
        self.assertEqual(data,dict(model={}))
        self.assertEqual(receipt,dict(tokenizer_origin="pinned_external",tokenizer_sha256=pin,
                                     tokenizer_pin_verified=True))
        for value,sha in ((None,pin),(path,None),(path,"abc"),(path,pin.upper()),(self.file,pin)):
            with self.subTest(value=value), self.assertRaises(ValueError):
                _ct2_pin(value,sha)
        with self.assertRaisesRegex(ValueError,"missing CT2 tokenizer"):
            tokenizer_data(root)
        path.write_bytes(raw.rstrip())
        with self.assertRaisesRegex(ValueError,"SHA256 mismatch"):
            tokenizer_data(root,external)
        embedded = root/"tokenizer.json"
        embedded.write_bytes(raw)
        self.assertFalse(tokenizer_data(root)[1]["tokenizer_pin_verified"])
        with self.assertRaisesRegex(ValueError,"cannot override"):
            tokenizer_data(root,external)
        embedded.unlink()
        embedded.symlink_to(path)
        with self.assertRaises(ValueError):
            tokenizer_data(root)
        with self.assertRaises(ValueError):
            _ct2_pin(embedded,pin)
        with self.assertRaises(ValueError):
            tokenizer_data(root,external)
        embedded.unlink()
        (root/"Tokenizer.json").write_bytes(raw)
        with self.assertRaisesRegex(ValueError,"ambiguous"):
            tokenizer_data(root,external)

    def test_external_tokenizer_never_consumed_by_another_format_or_mixed_directory(self):
        root = self.file.parent
        path = root/"donor"/"tokenizer.json"
        path.parent.mkdir()
        path.write_bytes(b"{}")
        options = dict(ct2_tokenizer=path,expected_tokenizer_sha256=hashlib.sha256(b"{}").hexdigest())
        other = root/"model.safetensors"
        other.write_bytes(bytes(16))
        for p in (root,other):
            with self.assertRaisesRegex(ValueError,"CT2 model.bin"):
                probe(p,**options)
        self.file.write_bytes(bytes(16))
        with self.assertRaisesRegex(ValueError,"single CT2"):
            probe(root,**options)

    def test_truncated_invalid_or_duplicate_entries(self):
        data = binary([self.weight,self.scale])
        for bad in (data+b"x",data[:-1],data[:16],data[:3],binary([],version=7),
                    binary([self.weight,self.weight,self.scale]),binary([self.weight]),
                    binary([self.weight,("x/weight_scale",(1,),0,bytes(4))]),
                    binary([self.weight,("x/weight_scale",(2,),4,bytes(4))]),
                    binary([self.weight,self.scale],[("x/weight_scale","x/weight")]),
                    binary([self.weight,self.scale],[("a","x/weight"),("a","x/weight")]),
                    binary([("x",(2**32-1,),1,b"")]),binary([("x",(8,),0,bytes(4))]),
                    binary([("y",(1,),8,b"")]), binary([("x",(1,),4,b"xx")],[("x","x")]),
                    binary([("x",(1,),4,b"xx")],[("z","u")])):
            with self.subTest(count=len(bad)), self.assertRaises(ValueError):
                self.load(bad)

    def test_reject_unknown_or_malformed_scalar(self):
        for value in (("decoder/activation",(),1,b"\x02"),("decoder/activation",(1,),1,b"\x03")):
            with self.assertRaisesRegex(ValueError,"CT2"):
                unpack(self.load(binary([value])))

    @unittest.skipIf(sys.flags.no_site, "NumPy tensor checks run in the CPU suite")
    def test_exact_rowwise_and_scalar_conversion(self):
        qt = self.load(binary([self.weight,self.scale]))["x/weight"]
        self.assertEqual(struct.unpack("<6e",b"".join(read_tensor(qt))),(.5,1,1.5,-.25,-.5,-.75))
        self.assertEqual(struct.unpack("<3e",b"".join(read_tensor(qt.rows(1,2)))),(-.25,-.5,-.75))
        wt=("x/weight",(2,1),2,struct.pack("<hh",10,-16))
        qt=self.load(binary([wt,("x/weight_scale",(),0,struct.pack("<f",2.))]))["x/weight"]
        self.assertEqual(struct.unpack("<2e",b"".join(read_tensor(qt))),(5,-8))
        self.assertEqual(struct.unpack("<e",b"".join(read_tensor(qt.rows(1,2)))),(-8,))

    @unittest.skipIf(sys.flags.no_site, "NumPy tensor checks run in the CPU suite")
    def test_per_output_convolution_scales_cross_a_chunk_boundary(self):
        import numpy as np
        # The second chunk starts in the middle of a sliced source tensor.
        shape=(22,512,100)
        values=np.full(shape,32,dtype="i1")
        values[1]=0
        scales=np.arange(1,shape[0]+1,dtype="<f4")
        qt=self.load(binary([("x/weight",shape,1,values.tobytes()),
                            ("x/weight_scale",(shape[0],),0,scales.tobytes())]))["x/weight"]
        chunks=list(read_tensor(qt.rows(1,shape[0])))
        self.assertEqual(len(chunks),2)
        expected=(values[1:].astype("<f4")/scales[1:,None,None]).astype("<f2")
        self.assertEqual(b"".join(chunks),expected.tobytes())
        with self.assertRaisesRegex(ValueError,"scale count"):
            list(read_tensor(qt._replace(scale=(qt.scale[0],1))))

    @unittest.skipIf(sys.flags.no_site, "NumPy tensor checks run in the CPU suite")
    def test_do_not_publish_nonfinite_or_overflowing_weights(self):
        for scale in (math.nan,math.inf,0.,-1.,1e-7):
            items=self.load(binary([self.weight,("x/weight_scale",(2,),0,struct.pack("<ff",1,scale))]))
            with self.assertRaises(ValueError):
                list(read_tensor(items["x/weight"]))


if __name__=="__main__":
    unittest.main(verbosity=2)
