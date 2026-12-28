"""Bounded reader for numeric MLX Whisper NPZ, stored or raw DEFLATE."""
from __future__ import annotations

from contextlib import contextmanager
import math
from pathlib import Path
import re
import stat
import struct
from typing import NamedTuple
import zipfile
import zlib

from .shape import require


# The two writers use slightly different trailing commas and spacing. Do not
# evaluate a Python literal or dispatch through user-controlled NumPy dtypes.
HEADER = re.compile(
    rb"\{'descr': '<(f2|u4|i8)', 'fortran_order': (True|False), 'shape': "
    rb"\(((?:[1-9][0-9]{0,5}, *){1,3}(?:[1-9][0-9]{0,5})?)\),? *\} *\n")
TYPES = {b"f2":("F16",2),b"u4":("U32",4),b"i8":("I64",8)}
ARRAY = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.]{0,255}\.npy")


# The largest supported classic embedding (51,866 x 2,048 x FP16) fits in 256 MiB.
MAX_MEMBER = 256 << 20
MAX_ARCHIVE = 10 << 30


class Deflated(NamedTuple):
    """A read-only member address. Never reopen the central directory per tensor."""
    path: Path
    offset: int
    compressed: int
    length: int
    crc: int

    @contextmanager
    def open(self, mode):
        require(mode=="rb","MLX NPZ members are read-only")
        with self.path.open(mode) as file:
            yield Inflater(file,self)


class Inflater:
    """Sequential reads for one matrix or affine table. No extraction or unbounded flush."""
    def __init__(self,file,entry):
        file.seek(entry.offset)
        self.file,self.entry = file,entry
        self.left,self.pos,self.crc = entry.compressed,0,0
        self.codec = zlib.decompressobj(-15)

    def seek(self,position):
        # Readers skip the NPY header, then move forward in aligned blocks.
        require(self.pos<=position<=self.entry.length,"invalid MLX NPZ member offset")
        while self.pos<position:
            self.read(min(1<<20,position-self.pos))
        return self.pos

    def read(self,n):
        require(0<=n<=4<<20,"oversized MLX NPZ block")
        target = min(n,self.entry.length-self.pos)
        if not target:
            return b""
        last = self.pos+target==self.entry.length
        data = bytearray()
        while len(data)<target or (last and not self.codec.eof):
            block = self.codec.unconsumed_tail
            if not block and self.left:
                block = self.file.read(min(self.left,128<<10))
                require(block,"truncated MLX NPZ DEFLATE stream")
                self.left -= len(block)
            # One extra byte at the declared boundary detects hidden output.
            try:
                chunk = self.codec.decompress(block,target-len(data)+int(last))
            except zlib.error as exc:
                raise ValueError("invalid MLX NPZ DEFLATE stream") from exc
            require(chunk or block or self.codec.eof,"truncated MLX NPZ DEFLATE stream")
            data.extend(chunk)
            require(len(data)<=target and (not self.codec.eof or
                    (last and len(data)==target and not self.left and not self.codec.unused_data)),
                    "inconsistent MLX NPZ DEFLATE length")
        self.pos += target
        self.crc = zlib.crc32(data,self.crc)
        require(not last or self.crc==self.entry.crc,"MLX NPZ CRC mismatch")
        return bytes(data)


def directory(file):
    """Bound the central directory before zipfile allocates anything from its declared size."""
    size=file.seek(0,2)
    require(98<=size<=MAX_ARCHIVE,"invalid MLX NPZ size")
    file.seek(-98,2)
    raw=file.read(98)
    sig,disk,start,n,count,length,offset,comment=struct.unpack("<4s4H2LH",raw[-22:])
    require(sig==b"PK\x05\x06" and not (disk or start or comment) and n==count and
            0<n<=16384 and 46*n<=length<=340*n,"invalid MLX NPZ directory")
    if raw[-42:-38]==b"PK\x06\x07":
        # zipfile emits a ZIP64 end record for offsets over 2 GiB.
        _,disk,pointer,disks=struct.unpack("<4sLQL",raw[-42:-22])
        sig,limit,_,_,first,last,k,total,amount,actual=struct.unpack("<4sQ2H2L4Q",raw[:56])
        require(disk==first==last==0 and disks==1 and sig==b"PK\x06\x06" and limit==44 and k==total==n
                and amount==length and actual+amount==pointer==size-98 and min(actual,0xffffffff)==offset,
                "invalid MLX NPZ ZIP64 directory")
        offset=actual
    else:
        require(offset+length==size-22,"invalid MLX NPZ directory location")
    return count,offset


def location(file,entry):
    if entry.extra:
        values={12:(entry.header_offset,),20:(entry.file_size,entry.compress_size),
                28:(entry.file_size,entry.compress_size,entry.header_offset)}.get(len(entry.extra))
        require(values and entry.extra==struct.pack("<HH"+"Q"*len(values),1,8*len(values),*values),
                "unexpected MLX NPZ central metadata")
    file.seek(entry.header_offset)
    sig,_,flags,method,_,_,crc,stored,size,letters,extra=struct.unpack("<4s5H3L2H",file.read(30))
    length=entry.file_size
    require(sig==b"PK\x03\x04" and flags==0 and method==entry.compress_type and crc==entry.CRC and
            letters==len(entry.filename) and file.read(letters)==entry.filename.encode("ascii"),
            "inconsistent MLX NPZ local header")
    # Both NumPy and MLX may force ZIP64 in an individual local header.
    require((not extra and size==length and stored==entry.compress_size) or
            (extra==20 and size==stored==0xffffffff and file.read(20)==struct.pack("<HHQQ",1,16,length,entry.compress_size)),
            "invalid MLX NPZ local sizes")
    return file.tell()


def member(stream,file,position,length):
    from .mlx_weights import Storage
    prefix,count=struct.unpack("<8sH",stream.read(10))
    require(prefix==b"\x93NUMPY\x01\x00" and 0<count<=1024,"expected MLX NPY v1.0")
    match=HEADER.fullmatch(stream.read(count))
    require(match,"expected numeric little-endian MLX NPY array")
    kind,order,dimensions=match.groups()
    shape=tuple(int(x) for x in dimensions.rstrip(b" ,").split(b","))
    dtype,width=TYPES[kind]
    size=math.prod(shape)*width
    require(len(shape)<=3 and max(shape)<=262144 and size+count+10==length and
            (order==b"False" or sum(d>1 for d in shape)<=1),"invalid MLX NPY dimensions or column-major matrix")
    # Both readers validate CRC at EOF. Never unpickle or extract a member.
    while stream.read(1<<20):
        pass
    return Storage(file,position+count+10,size,dtype,shape)


def archive(path):
    result={}
    try:
        with path.open("rb") as file:
            count,start=directory(file)
            with zipfile.ZipFile(file) as z:
                entries=z.infolist()
                require(count==len(entries) and z.start_dir==start,"inconsistent MLX NPZ directory")
                require(sum(e.file_size for e in entries)<=MAX_ARCHIVE,"oversized expanded MLX NPZ archive")
                end=0
                for entry in sorted(entries,key=lambda row:row.header_offset):
                    name=entry.filename
                    key=name.removesuffix(".npy")
                    require(entry.header_offset==end and ARRAY.fullmatch(name) and key not in result and
                            name==entry.orig_filename and not entry.comment and not entry.flag_bits and
                            stat.S_IFMT(entry.external_attr>>16) in (0,stat.S_IFREG) and
                            entry.compress_type in (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED),
                            "expected contiguous stored or DEFLATE MLX NPZ tensor entries")
                    offset=location(file,entry)
                    end=offset+entry.compress_size
                    require(end<=start,"MLX NPZ data outside archive")
                    if entry.compress_type==zipfile.ZIP_DEFLATED:
                        require(entry.file_size<=MAX_MEMBER,"oversized expanded MLX NPZ member")
                        address=Deflated(path,offset,entry.compress_size,entry.file_size,entry.CRC)
                        result[key]=member(Inflater(file,address),address,0,entry.file_size)
                    else:
                        require(entry.file_size==entry.compress_size,"inconsistent stored MLX NPZ length")
                        with z.open(entry) as stream:
                            result[key]=member(stream,path,offset,entry.file_size)
                require(end==start,"unreferenced MLX NPZ data")
    except (zipfile.BadZipFile,zipfile.LargeZipFile,EOFError,struct.error,UnicodeError,
            OverflowError,NotImplementedError,IndexError) as exc:
        raise ValueError("invalid MLX NPZ archive or CRC mismatch") from exc
    return result
