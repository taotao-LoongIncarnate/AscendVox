"""Read every packed block with the separate gguf package, then check a registered snapshot."""
from __future__ import annotations

import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import struct
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--source",type=Path,required=True,help="trusted local whisper.cpp GGML export")
    parser.add_argument("--registered",type=Path,required=True,help="corresponding import")
    parser.add_argument("--expect-sha256",required=True)
    parser.add_argument("--expect-id",required=True)
    parser.add_argument("--stage",type=Path,default=Path(__file__).resolve().parents[1])
    flags = parser.parse_args()
    if not __debug__:
        parser.error("enable assertions")
    import gguf
    import numpy as np
    from safetensors import safe_open

    app = flags.stage/"app"
    sys.path.insert(0,str(app if (app/"models/whisper").exists() else flags.stage))
    from models.whisper.registry import verify
    from models.whisper.ggml import BLOCK_BYTES, dequantize
    from models.whisper.shape import digest
    from models.whisper.torch_zip import openai_name

    card, snapshot = verify(flags.registered, flags.expect_id)
    # Include formats absent from this particular file and both signs of
    # the symmetric scale. Keep the fields finite and the codes arbitrary.
    rng = np.random.default_rng(9658)
    for name, width in BLOCK_BYTES.items():
        raw = rng.integers(0,256,size=(513,width),dtype="u1")
        raw[:,:2] = (rng.uniform(-1,1,len(raw)).astype("<f2").view("u1").reshape(-1,2))
        if name.endswith("_1"):
            raw[:,2:4] = rng.uniform(-1,1,len(raw)).astype("<f2").view("u1").reshape(-1,2)
        expected = gguf.dequantize(raw,gguf.GGMLQuantizationType[name])
        assert np.array_equal(expected,dequantize(raw.tobytes(),name)),name
    assert digest(flags.source)==flags.expect_sha256
    count = different = 0
    checked = Counter()
    # Reparse the stream independently. Only the established OpenAI naming map
    # is shared with the importer. The oracle reads FP and quantized values.
    with safe_open(snapshot/"model.safetensors",framework="numpy") as f, flags.source.open("rb") as src:
        left = set(f.keys())
        assert src.read(4)==b"lmgg"
        src.seek(48)
        m,n = struct.unpack("<II",src.read(8))
        assert m in (80,128) and n==201
        src.seek(m*n*4,1)
        size, = struct.unpack("<I",src.read(4))
        assert 0 < size < 100_000
        for _ in range(size):
            length, = struct.unpack("<I",src.read(4))
            assert length<=1024
            src.seek(length,1)
        while header := src.read(12):
            rank,length,tag = struct.unpack("<III",header)
            assert 1<=rank<=3 and 1<=length<=192
            shape = struct.unpack("<"+"I"*rank,src.read(rank*4))[::-1]
            key = openai_name(src.read(length).decode("ascii"))
            left.remove(key)
            values = f.get_tensor(key).reshape(-1)
            assert values.dtype == np.float16 and values.size==int(np.prod(shape))
            kind = gguf.GGMLQuantizationType(tag)
            block, width = gguf.GGML_QUANT_SIZES[kind]
            assert values.size%block==0
            for i in range(0,values.size,1<<19):
                part = values[i:i+(1<<19)]
                raw = np.fromfile(src,dtype=np.uint8,count=part.size//block*width)
                assert raw.size*block==part.size*width
                expected = gguf.dequantize(raw,kind).astype("<f2").reshape(-1)
                assert part.shape==expected.shape
                different += int(np.count_nonzero(part.view("<u2") != expected.view("<u2")))
                count += part.size
            checked[kind.name] += 1
        assert not left and count==card["elements"]
    assert digest(flags.source)==flags.expect_sha256
    print(json.dumps(dict(gguf=version("gguf"),source_sha256=flags.expect_sha256,
                          model_id=card["model_id"],tensors=checked,elements=count,
                          different_fp16_values=different)))
    return int(different > 0)


if __name__=="__main__":
    raise SystemExit(main())
