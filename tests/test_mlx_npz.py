"""Offline boundary checks for the data-only reader. Standard library only."""
from __future__ import annotations

import io
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import warnings
import zipfile
import zlib

ROOT=Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i=sys.argv.index("--stage")
    ROOT=Path(sys.argv[i+1]).resolve(strict=True)/"app"
    del sys.argv[i:i+2]
sys.path.insert(0,str(ROOT))
from models.whisper import mlx_npz as npz,registry


def array(data=bytes(4),dtype="<f2",shape="2, ",order="True"):
    # Match the compact header produced by mx.savez, including the final comma.
    header=("{'descr': '"+dtype+"', 'fortran_order': "+order+", 'shape': ("+shape+")}    \n").encode()
    return b"\x93NUMPY\x01\x00"+struct.pack("<H",len(header))+header+data


def container(members,*,compression=zipfile.ZIP_STORED,force=False,comment=b""):
    result=io.BytesIO()
    with warnings.catch_warnings(),zipfile.ZipFile(result,"w",compression=compression) as z:
        warnings.filterwarnings("ignore",message="Duplicate name: ",category=UserWarning)
        z.comment=comment
        for name,data in members:
            with z.open(name,"w",force_zip64=force) as stream:
                stream.write(data)
    return result.getvalue()


class Archive(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(TemporaryDirectory()))
        self.file=self.root/"weights.npz"
        self.key="decoder.blocks.2.attn.query.weight"
        self.name=self.key+".npy"
        self.members=[(self.name,array())]

    def parse(self,data):
        self.file.write_bytes(data)
        return npz.archive(self.file)

    def test_two_writer_dialects_and_force_zip64(self):
        members=[("x.weight.npy",array(b"\x12\x34\x56\x78","<u4","1, 1, ")),
                 ("x.scales.npy",array(shape="2, 1, ")),
                 ("y.bias.npy",array().replace(b"2, )}    ",b"2,), }   ")),
                 ("alignment_heads.npy",array(bytes(16),"<i8","1, 2","False"))]
        variants=[]
        for method in (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED):
            variants.extend(container(members,compression=method,force=force) for force in (True,False))
            with patch.object(zipfile,"ZIP64_LIMIT",50):
                variants.append(container(members,compression=method,force=True))
        for data in variants:
            with self.subTest(bytes=len(data)):
                values=self.parse(data)
                self.assertEqual(set(values),{name[:-4] for name,_ in members})
                self.assertEqual(values["x.scales"].shape,(2,1))
                self.assertEqual(values["alignment_heads"].dtype,"I64")
                for name,source in members:
                    part=values[name[:-4]]
                    with part.file.open("rb") as f:
                        f.seek(part.start)
                        self.assertEqual(f.read(part.size),source[-part.size:])
                    if part.file==self.file:
                        self.assertEqual(data[part.start:part.start+part.size],source[-part.size:])

    def test_npy_must_be_strictly_numeric_with_exact_contiguous_dimensions(self):
        raw=array()
        header=raw[10:-4]
        syntax=b"{'descr': object(), 'fortran_order': True, 'shape': (2, )}\n"
        invalid=[array(dtype="|O"),array(dtype=">f2"),array(dtype="<f4"),array(dtype="<i4"),
                 array(shape="2"),array(shape=""),array(shape="0, "),array(shape="-2, "),array(shape="1,1,1,2"),
                 array(shape="2,2",data=bytes(8)),array(shape="262145, ",data=bytes(524290)),array(order="1"),
                 raw+b"0",raw[:-1],raw[:5],raw[:6]+b"\x02\0"+raw[8:],raw[:8]+b"\xff\xff"+header,
                 raw[:8]+struct.pack("<H",len(syntax))+syntax+bytes(4)]
        for method in (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED):
            for i,member in enumerate(invalid):
                with self.subTest(i=i,method=method),self.assertRaises(ValueError):
                    self.parse(container([(self.name,member)],compression=method))

    def test_member_names_duplicates_symlinks_compression_and_foreign_files(self):
        link=zipfile.ZipInfo("y.npy")
        link.external_attr=0o120777<<16
        link.extra=b""
        extra=zipfile.ZipInfo("z.npy")
        extra.extra=b"UT\x01\0\0"
        for member in (self.name,"../x.npy","nested/x.npy","/x.npy","x.txt","x.npy.py",link,extra):
            with self.subTest(member=member),self.assertRaises(ValueError):
                self.parse(container([*self.members,(member,array())]))
        for data in (container(self.members,compression=zipfile.ZIP_BZIP2),
                     container([("../x.npy",array())],compression=zipfile.ZIP_DEFLATED),
                     container(self.members,comment=b"untrusted"),container([]),b"x"*128):
            with self.assertRaises(ValueError):
                self.parse(data)

    def test_deflate_boundaries_crc_and_expansion_limits(self):
        source=container(self.members,compression=zipfile.ZIP_DEFLATED)
        middle=source.index(b"PK\x01\x02")
        start=30+len(self.name)
        compressed=source[start:middle]
        # Keep the original unpacked size and CRC. A reader stopping after the
        # declared array must still reject surplus output or an unfinished stream.
        def replace(raw):
            result=bytearray(source[:start]+raw+source[middle:])
            struct.pack_into("<I",result,18,len(raw))
            struct.pack_into("<I",result,start+len(raw)+20,len(raw))
            struct.pack_into("<I",result,len(result)-6,start+len(raw))
            return result
        encoder=zlib.compressobj(wbits=-15)
        extra=encoder.compress(array()+b"x")+encoder.flush()
        for raw in (compressed[:-1],compressed+b"x",compressed+compressed,b"bad stream",extra):
            with self.subTest(n=len(raw)),self.assertRaisesRegex(ValueError,"DEFLATE"):
                self.parse(replace(raw))
        wrong=bytearray(source)
        wrong[14]^=1
        wrong[middle+16]^=1
        with self.assertRaisesRegex(ValueError,"CRC"):
            self.parse(wrong)
        large=container([("x.npy",array(bytes(8192),shape="4096, "))],compression=zipfile.ZIP_DEFLATED)
        for limit in ("MAX_MEMBER","MAX_ARCHIVE"):
            with patch.object(npz,limit,1024),self.assertRaisesRegex(ValueError,"oversized expanded"):
                self.parse(large)

    @unittest.skipIf(sys.flags.no_site,"NumPy writer")
    def test_numpy_deflate_and_mixed_members_round_trip(self):
        import numpy as np
        from models.whisper import mlx_weights as mlx
        data=np.tile(np.arange(4096,dtype="<f4").astype("<f2"),(513,1))
        conv=data[:3,:15].copy().reshape(3,3,5)
        np.savez_compressed(self.file,**{"one.weight":data,"conv.weight":conv})
        before=self.file.read_bytes()
        parts=npz.archive(self.file)
        weight=mlx.Tensor(parts["one.weight"],"copy",None,data.shape)
        self.assertEqual(b"".join(mlx.read_tensor(weight)),data.tobytes())
        item=mlx.Tensor(parts["conv.weight"],"conv",None,(3,5,3))
        self.assertEqual(b"".join(mlx.read_tensor(item)),conv.swapaxes(1,2).tobytes())
        self.assertEqual(self.file.read_bytes(),before)
        # The packed codes and one affine table are compressed independently.
        with zipfile.ZipFile(self.file,"w") as z:
            for name,value,method in (("w",np.full((2,4),0x11111111,dtype="<u4"),zipfile.ZIP_DEFLATED),
                                      ("s",np.array([[1],[-2]],dtype="<f2"),zipfile.ZIP_STORED),
                                      ("b",np.array([[2],[4]],dtype="<f2"),zipfile.ZIP_DEFLATED)):
                entry=zipfile.ZipInfo(name+".npy")
                entry.compress_type=method
                with z.open(entry,"w") as f:
                    np.save(f,value,allow_pickle=False)
        parts=npz.archive(self.file)
        packed=mlx.Tensor(parts["w"],"affine",(4,32,parts["s"],parts["b"]),(2,32))
        expected=np.repeat(np.array([3,2],dtype="<f2"),32)
        self.assertEqual(b"".join(mlx.read_tensor(packed)),expected.tobytes())
        self.assertEqual(mlx.report(dict(bits=4,group_size=32),{"m":packed})["negative_scales"],1)

    def test_mismatched_local_and_central_headers_and_crc(self):
        source=container(self.members,force=True)
        middle=source.index(b"PK\x01\x02")
        # Mutate local signature, flags, codec, CRC, filename, ZIP64 sizes, payload,
        # central offset, entry count, central length, and data boundary.
        for pos in (0,6,8,14,30,30+len(self.name)+4,middle-1,middle+42,-12,-10,-6):
            touched=bytearray(source)
            touched[pos]^=1
            with self.subTest(pos=pos),self.assertRaises(ValueError):
                self.parse(touched)
        with patch.object(zipfile,"ZIP64_LIMIT",50):
            large=container(self.members,force=True)
        for pos in (-98,-94,-74,-58,-34):
            touched=bytearray(large)
            touched[pos]^=1
            with self.subTest(zip64=pos),self.assertRaises(ValueError):
                self.parse(touched)
        with self.assertRaisesRegex(ValueError,"CRC"):
            self.parse(source[:middle-1]+bytes([source[middle-1]^1])+source[middle:])

    def test_names_are_explicit_and_rank_table_is_mandatory(self):
        self.file.write_bytes(container(self.members))
        meta=Path(self.enterContext(TemporaryDirectory()))
        (self.root/"config.json").write_text('{"model_type":"whisper","n_audio_ctx":1500}')
        with self.assertRaisesRegex(ValueError,"tiktoken"):
            registry.plan_import(self.file,metadata_root=meta)
        with self.assertRaisesRegex(ValueError,"--metadata"):
            registry.plan_import(self.root)
        (self.root/"multilingual.tiktoken").touch()
        self.assertTrue(registry.metadata_source(self.root))
        for name in ("weight.npz","WEIGHTS.NPZ","model.npz","weights.npy"):
            with self.subTest(name=name),self.assertRaises(ValueError):
                self.file.rename(self.root/name)
                try:
                    registry.plan_import(self.root/name,metadata_root=meta)
                finally:
                    (self.root/name).rename(self.file)
        for name in ("weights.safetensors","model.safetensors"):
            other=self.root/name
            other.touch()
            for path in (other,self.file,self.root):
                with self.subTest(path=path),self.assertRaisesRegex(ValueError,"mixed weights"):
                    registry.plan_import(path,metadata_root=meta)
            other.unlink()
        (self.root/"config.json").write_text('{"model_type":"whisper","n_audio_ctx":1500,"quantization":{}}')
        with self.assertRaisesRegex(ValueError,"affine quantizer"):
            registry.plan_import(self.root,metadata_root=meta)


if __name__=="__main__":
    unittest.main(verbosity=2)
