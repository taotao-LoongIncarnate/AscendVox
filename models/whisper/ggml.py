"""Data-only reader for little-endian whisper.cpp GGML checkpoints.

Whisper stores OpenAI's dimensions, Mel coefficients, raw token bytes, then
unnested tensors with the innermost extent first. No model code is loaded.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import math
import struct

from .registry import (Import, SIZES, check_tensors, convert_block, pieces, read_metadata,
                       regfile)
from .shape import require
from .torch_zip import dimensions, openai_name

MAGIC = b"lmgg"
# These are file-level ftypes, not the per-tensor enum. The thousands digit
# identifies the version of the block layout. Unknown encodings must fail.
FORMATS = {0:"F32", 1:"F16", 1009:"Q5_1", 2009:"Q5_1", 2007:"Q8_0",
           2002:"Q4_0", 2003:"Q4_1", 2008:"Q5_0"}
TYPES = {0:"F32", 1:"F16", 2:"Q4_0", 3:"Q4_1", 6:"Q5_0", 7:"Q5_1", 8:"Q8_0"}
BLOCK_BYTES = {"Q4_0":18, "Q4_1":20, "Q5_0":22, "Q5_1":24, "Q8_0":34}
# SHA-256 of the official 201-bin float32 banks, row-major little endian,
# with either sign of the first zero. Never substitute our frontend for
# an unrecognised filter bank.
MEL = {
    80: ("4f2701b1d287d74a0dc9871026e9519d98cb76426615f2539b0d151a0ae4ec2e",
         "85818f156f7e189453901a515e4726d270d307f976e161cf9403e8caab405498"),
    128: ("2a5f9822897750e047c85dea37cc268d3be0ecfd23c28a5f10da129d99d05afe",
          "e399c2d72d2f7375e503c296d8453cefcc0c1e47a9c1a0a09e0d70f59c820f20"),
}


def is_ggml(path):
    with regfile(path).open("rb") as f:
        tag = f.read(4)
    require(tag != b"GGUF", "GGUF is not supported by the whisper.cpp GGML reader")
    return tag == MAGIC


def byte_alphabet():
    # GPT-2 ByteLevel maps printable bytes to themselves and remaining
    # bytes to successive Unicode code points starting at U+0100.
    literal = (*range(33,127), *range(161,173), *range(174,256))
    result = {chr(i):i for i in literal}
    other = (i for i in range(256) if i not in literal)
    result.update({chr(256+n):i for n,i in enumerate(other)})
    return result


def read(f, n):
    data = f.read(n)
    require(len(data) == n, "truncated GGML input")
    return data


def ints(f, n):
    return struct.unpack(f"<{n}i",read(f,4*n))


def check_vocabulary(f, tokenizer, spec):
    count, = ints(f,1)
    eos = spec["eos"]
    require(count == eos or (count == eos+1 and not spec.get("multilingual",True)),
            "unexpected GGML token count")
    vocabulary = tokenizer["model"]["vocab"]
    expected = {i:word for word,i in vocabulary.items()}
    alphabet = byte_alphabet()
    for i in range(count):
        n, = ints(f,1)
        require(0 <= n <= 1024 and i in expected and len(expected[i]) == n,
                f"GGML vocabulary length mismatch at ID {i}")
        try:
            raw = bytes(alphabet[ch] for ch in expected[i])
        except KeyError as exc:
            raise ValueError(f"invalid GGML ByteLevel entry at ID {i}") from exc
        require(read(f,n) == raw, f"GGML vocabulary mismatch at ID {i}")


def table(path, geom, spec, tokenizer):
    size = regfile(path).stat().st_size
    require(size <= 10<<30 and spec["tied"], "GGML needs a tied Whisper checkpoint up to 10 GiB")
    dims = dimensions(geom,spec)
    expected = geom.tensors(spec["vocab"],True)
    result = {}
    with path.open("rb") as f:
        require(read(f,4) == MAGIC, "wrong GGML magic")
        header = ints(f,10)
        fields = ("n_vocab","n_audio_ctx","n_audio_state","n_audio_head","n_audio_layer",
                  "n_text_ctx","n_text_state","n_text_head","n_text_layer","n_mels")
        require(header == tuple(dims[k] for k in fields), "GGML geometry differs from metadata")
        ftype, = ints(f,1)
        require(ftype in FORMATS, "unsupported GGML quantization or block version")
        matrix = FORMATS[ftype]
        mels = geom.num_mel_bins
        require(mels in MEL and ints(f,2)==(mels,201)
                and hashlib.sha256(read(f,mels*201*4)).hexdigest() in MEL[mels],
                "unsupported GGML Mel filters")
        check_vocabulary(f,tokenizer,spec)
        while f.tell() < size:
            rank, n, kind = ints(f,3)
            require(1<=rank<=3 and 0<n<=192 and kind in TYPES,"invalid GGML tensor header")
            shape = ints(f,rank)[::-1]
            name = read(f,n).decode("ascii")
            key = openai_name(name)
            require(key in expected and key not in result,"unexpected or repeated GGML tensor")
            if name in ("encoder.conv1.bias","encoder.conv2.bias") and shape == (geom.d_model,1):
                shape = shape[:1]
            require(shape==expected[key],"wrong GGML dimensions for "+key)
            dtype = TYPES[kind]
            required = matrix
            if len(shape)==1 or name.endswith(".positional_embedding"):
                required = "F32"
            elif len(shape)==3 and matrix in BLOCK_BYTES:
                required = "F16"
            require(dtype==required, "GGML storage differs from file type for "+key)
            if dtype in SIZES:
                length = math.prod(shape)*SIZES[dtype]
            else:
                require(len(shape)==2 and shape[-1]%32==0,"misaligned GGML quantized rows")
                length = math.prod(shape)//32*BLOCK_BYTES[dtype]
            offset = f.tell()
            require(0<length<=size-offset,"truncated GGML tensor")
            result[key] = path,offset,length,dtype,shape
            f.seek(length,1)
    check_tensors(result,geom,spec)
    return result


def dequantize(blocks, dtype):
    """Unpack contiguous rows of 32-element GGML blocks into FP32."""
    import numpy as np
    size = BLOCK_BYTES[dtype]
    require(len(blocks)>0 and len(blocks)%size==0,"incomplete GGML blocks")
    data = np.frombuffer(blocks,dtype="u1").reshape(-1,size)
    scale = data[:,:2].view("<f2").astype("<f4")
    require(np.isfinite(scale).all(),"invalid GGML scale")
    if dtype=="Q8_0":
        return data[:,2:].view("i1") * scale
    payload = data[:,-16:]
    values = np.concatenate((payload & 15, payload >> 4), axis=1)
    five = dtype in ("Q5_0","Q5_1")
    if five:
        high = np.unpackbits(data[:,-20:-16],axis=1,bitorder="little")
        values |= high << 4
    if dtype in ("Q4_1","Q5_1"):
        minimum = data[:,2:4].view("<f2").astype("<f4")
        require(np.isfinite(minimum).all(),"invalid GGML minimum")
        return values * scale + minimum
    return (values.astype("i1") - (16 if five else 8)) * scale


def read_tensor(item):
    path, start, length, kind, shape = item
    if kind in SIZES:
        yield from pieces(item)
        return
    size = BLOCK_BYTES[kind]
    require(math.prod(shape)*size == length*32, "invalid GGML block size")
    with path.open("rb") as f:
        f.seek(start)
        while length:
            raw = read(f,min(length,8192*size))
            length -= len(raw)
            values = dequantize(raw,kind)
            yield convert_block(values.astype("<f4",copy=False).tobytes(),"F32")


def inspect(root,languages,*,weights):
    require(not any(root.glob("*.py")) and not (root/"adapter_config.json").exists()
            and not (weights.parent/"adapter_config.json").exists(),
            "use GGML data with local metadata only, without model code or adapters")
    notices,legacy = [],{}
    metadata,spec,geom = read_metadata(root,languages,notices=notices,legacy=legacy)
    parts = table(weights,geom,spec,metadata["tokenizer.json"])
    hist = dict(Counter(item[-2] for item in parts.values()))
    return Import("whisper.cpp-ggml",metadata,spec,geom,parts,hist,read_tensor,{weights},tuple(notices),
                  legacy_tokenizer=legacy)
