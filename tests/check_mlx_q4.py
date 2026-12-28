"""Audit classic MLX Q4 and FP16 imports against separate local source files, with CPU MLX."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import struct
import sys

from compare_mlx_weights import compare, original


def nibbles(words):
    """Independent little-endian uint32 reference for the eight unsigned codes in one word."""
    import numpy as np
    assert words.dtype==np.dtype("<u4")
    return ((words[...,None]>>(4*np.arange(8,dtype="<u4")))&15).astype("u1").reshape(-1,64)


def reference(codes,scales,biases):
    """Evaluate in FP64, explicitly rounding the product and sum separately."""
    x=codes.astype("<f8")*scales.reshape(-1,1).astype("<f8")
    y=biases.reshape(-1,1).astype("<f8")
    two=(x.astype("<f2").astype("<f8")+y).astype("<f2")
    return two,(x+y).astype("<f2")


def checks(codes,words,scales,biases,target):
    """Check scalar reads across word, group and row boundaries independently of NumPy."""
    raw=memoryview(words).cast("B")
    s,b=scales.reshape(-1),biases.reshape(-1)
    def fp16(value):
        return struct.unpack("<e",struct.pack("<e",value))[0]
    points={0,1,7,8,31,32,63,64,codes.size-1,codes.size-8,words.shape[-1]*8-1,words.shape[-1]*8}
    for index in (s.argmin(),s.argmax()):
        points.update((64*int(index),64*int(index)+63))
    points={x for x in points if x<codes.size}
    for i in points:
        q=(raw[i//2]>>(4*(i%2)))&15
        assert q==codes.flat[i]
        value=fp16(q*float(s[i//64]))+float(b[i//64])
        assert struct.pack("<e",value)==target.flat[i].tobytes()
    return len(points)


def different(a,b):
    import numpy as np
    assert a.dtype==b.dtype==np.dtype("<f2") and a.shape==b.shape
    return int(np.count_nonzero(a.view("<u2")!=b.view("<u2")))


def inspect_matrix(mx,packed,scales,biases,stored,fp16):
    """Contrast differences in ingestion, in the supplied checkpoint and in re-quantization."""
    import numpy as np
    stats=Counter()
    errors={mode:Counter() for mode in ("fp16","fp32")}
    assert fp16.shape==stored.shape and fp16.dtype==stored.dtype==np.dtype("<f2")
    assert packed.shape==(len(fp16),fp16.shape[1]//8)
    assert scales.shape==biases.shape==(len(fp16),fp16.shape[1]//64)
    block=max(1,(1<<18)//fp16.shape[1])
    for start in range(0,len(fp16),block):
        rows=slice(start,start+block)
        src,scale,bias=packed[rows],scales[rows],biases[rows]
        actual=stored[rows].reshape(-1,64)
        codes=nibbles(src)
        predicted,single=reference(codes,scale,bias)
        stats.update(elements=int(codes.size),groups=len(codes),negative_scales=int((scale<0).sum()),
                     scalar_checks=checks(codes,src,scale,bias,actual),
                     import_different=different(predicted,actual),
                     single_round_different=different(single,actual),
                     reversed_word_different=different(predicted.reshape(-1,8)[:,::-1],actual.reshape(-1,8)))
        for mode,count in errors.items():
            values=mx.array(fp16[rows])
            if mode=="fp32":
                values=values.astype(mx.float32)
            q,s,b=mx.quantize(values,bits=4,group_size=64,mode="affine")
            mx.eval(q,s,b)
            q=np.asarray(q)
            # Compare at the source export's storage precision in both cases.
            s,b=np.asarray(s).astype("<f2"),np.asarray(b).astype("<f2")
            new=nibbles(q)
            delta=np.abs(new.astype("<i2")-codes)
            rebuilt,_=reference(new,s,b)
            diff=rebuilt.astype("<f8")-actual
            count.update(codes=int(np.count_nonzero(delta)),scales=different(s,scale),
                         biases=different(b,bias),stored=different(rebuilt,actual),
                         squared=float((diff*diff).sum()),energy=float((actual.astype("<f8")**2).sum()))
            count["max_code_delta"]=max(count["max_code_delta"],int(delta.max()))
            count["max_abs"]=max(count["max_abs"],float(np.abs(diff).max()))
    return dict(stats),errors


def audit(file,baseline,target,control):
    import mlx.core as mx
    import numpy as np
    from safetensors import safe_open
    mx.set_default_device(mx.cpu)
    count=Counter()
    modes={k:Counter() for k in ("fp16","fp32")}
    matrices={}
    with ExitStack() as stack:
        def read(path):
            return stack.enter_context(safe_open(path,framework="numpy"))
        src,base,dst,fp=map(read,(file,baseline,target,control))
        remaining=set(src.keys())
        for key in dst.keys():
            if key=="model.encoder.embed_positions.weight":
                assert different(dst.get_tensor(key),fp.get_tensor(key))==0
                continue
            name=original(key)
            remaining.remove(name)
            words=src.get_tensor(name)
            prior=base.get_tensor(name)
            if words.dtype!=np.dtype("<u4"):
                count["unpacked_source_elements"]+=words.size
                count["unpacked_source_different"]+=different(words,prior)
                continue
            scale,bias=[name.removesuffix("weight")+suffix for suffix in ("scales","biases")]
            remaining.remove(scale)
            remaining.remove(bias)
            row,trial=inspect_matrix(mx,words,src.get_tensor(scale),src.get_tensor(bias),dst.get_tensor(key),prior)
            count.update(row)
            matrices[key]=dict(**row,requantized={})
            for mode,values in trial.items():
                totals=modes[mode]
                for field,val in values.items():
                    if field.startswith("max_"):
                        totals[field]=max(totals[field],val)
                    else:
                        totals[field]+=val
                matrices[key]["requantized"][mode]=dict(values)
        assert remaining=={"alignment_heads"}
        assert base.get_tensor("alignment_heads").tolist()==src.get_tensor("alignment_heads").tolist()
    for values in modes.values():
        values["relative_l2"]=math.sqrt(values["squared"]/values["energy"]) if values["energy"] else None
    return dict(total=dict(count),requantized=modes,matrices=matrices)


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--stage",type=Path,default=Path(__file__).resolve().parents[1])
    for key in ("source","reference","metadata","registered","reference-registered"):
        parser.add_argument("--"+key,type=Path,required=True)
    for key in ("expect-id","expect-sha256","reference-id","reference-sha256"):
        parser.add_argument("--"+key,required=True)
    args=parser.parse_args()
    if not __debug__:
        parser.error("enable assertions")
    os.umask(0o077)
    os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0,str((args.stage/"app").resolve(strict=True)))
    import av_paths
    from models.whisper import registry
    from models.whisper.shape import canonical,digest

    def check(source,raw_sha,registered,key):
        plan=registry.plan_import(source,metadata_root=args.metadata)
        assert source.is_file() and digest(source)==raw_sha
        assert plan.format=="mlx-whisper-safetensors" and plan.mlx["tiktoken_verified"]
        card,snapshot=registry.verify(registered,key)
        assert plan.spec==card["spec"] and card["spec"]["tied"]
        assert all((snapshot/name).read_bytes()==canonical(data)+b"\n" for name,data in plan.metadata.items())
        if card["elements"]>100_000_000:
            parser.error("use Tiny or Base for this in-memory CPU comparison")
        return plan,card,snapshot

    q,card,target=check(args.source,args.expect_sha256,args.registered,args.expect_id)
    base,fp,control=check(args.reference,args.reference_sha256,args.reference_registered,args.reference_id)
    assert q.metadata==base.metadata and q.spec==base.spec and q.mlx["ranks_sha256"]==base.mlx["ranks_sha256"]
    assert all(card["files"][n]==fp["files"][n] for n in registry.AUX)
    quant=q.mlx["quantization"]
    assert (quant["bits"],quant["group_size"])==(4,64) and base.mlx["quantization"] is None
    results=audit(args.source,args.reference,target/registry.WEIGHTS,control/registry.WEIGHTS)
    results["q4"]=compare(args.source,target,args.reference)
    results["fp16"]=compare(args.reference,control,None)
    assert results["q4"]["generated_positions"]==results["fp16"]["generated_positions"]
    assert results["total"]["negative_scales"]==quant["negative_scales"]
    assert len(results["matrices"])==quant["matrices"] and results["total"]["groups"]==quant["groups"]
    assert results["total"]["elements"]+results["total"]["unpacked_source_elements"]==results["q4"]["stored_elements"]
    assert digest(args.source)==args.expect_sha256 and digest(args.reference)==args.reference_sha256
    assert registry.verify(args.registered,args.expect_id)[0]==card
    assert registry.verify(args.reference_registered,args.reference_id)[0]==fp
    results.update(source_sha256=args.expect_sha256,reference_sha256=args.reference_sha256,
                   model_id=card["model_id"],reference_id=fp["model_id"],metadata_equal=True,
                   rank_sha256=q.mlx["ranks_sha256"],quality_verified=False,device_verified=False)
    print(json.dumps(results,sort_keys=True,allow_nan=False))
    return int(bool(results["total"]["import_different"] or results["q4"]["stored_different_bits"]
                    or results["fp16"]["stored_different_bits"]))


if __name__=="__main__":
    raise SystemExit(main())
