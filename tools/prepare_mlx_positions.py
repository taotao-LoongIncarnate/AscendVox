"""Derive a separate registration using an explicitly requested MLX CPU position table."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import sys


def positions(shape):
    import mlx.core as mx
    import numpy as np
    if mx.__version__!="0.33.0":
        raise ValueError("use the audited MLX 0.33.0 CPU environment")
    mx.set_default_device(mx.cpu)
    length,width=shape
    step=-math.log(10000)/(width//2-1)
    inverse=mx.exp(mx.arange(width//2)*step)
    phase=mx.arange(length)[:,None]*inverse
    table=mx.concatenate([mx.sin(phase),mx.cos(phase)],axis=1).astype(mx.float16)
    values=np.asarray(table)
    if values.shape!=shape or values.dtype!=np.dtype("<f2") or not np.isfinite(values).all():
        raise ValueError("unexpected MLX CPU position table")
    return values.tobytes()


def derive(args):
    from models.whisper import registry
    from models.whisper.mlx_weights import POSITIONS
    from models.whisper.shape import canonical,load,require
    require(args.expect_output_id is None or registry.SAFE_ID.fullmatch(args.expect_output_id),
            "expected a complete output ID")
    root=registry.registration_path(args.registered,args.expect_id)
    before=registry._registration_stamp(root,args.expect_id)
    source=root/"snapshot"
    dest=args.registry.resolve()
    raw_source=args.source.resolve(strict=True)
    folder=raw_source.parent if raw_source.is_file() else raw_source
    require(not dest.is_relative_to(root) and not dest.is_relative_to(folder)
            and (args.metadata is None or not dest.is_relative_to(args.metadata.resolve())),
            "keep the output registry outside the approved registration and source files")
    # Prove the named base is the complete portable import of this exact MLX checkpoint.
    # A content-addressed registration alone cannot establish a file's original format.
    languages=sorted(load(root/"model.json")["spec"]["prompts"])
    proof=registry.verify_import(args.source,root.parent,languages,expected=args.expect_sha256,
                                 expected_id=args.expect_id,metadata_root=args.metadata)
    require(proof["source_format"] in ("mlx-whisper-safetensors","mlx-asr-safetensors","mlx-whisper-npz"),
            "expected the original MLX source of the registered model")
    base=registry.plan_import(source,languages)
    item=base.parts[POSITIONS]
    raw=positions(item[-1])
    sha=hashlib.sha256(raw).hexdigest()
    require(args.expect_positions_sha256 is None or args.expect_positions_sha256==sha,
            "MLX position table SHA256 mismatch")
    portable=b"".join(base.read(item))
    require(len(portable)==len(raw),"position tensor length mismatch")

    def read(part):
        if part is item:
            yield raw
        else:
            yield from base.read(part)

    def unchanged():
        return before==registry._registration_stamp(root,args.expect_id)

    variant=replace(base,format="registered-mlx-positions",read=read)
    require(unchanged(),"approved registration changed during replay")
    result=registry._publish(variant,dest,unchanged,expected=proof["weights_sha256"],
                             expected_id=args.expect_output_id)
    card,snapshot=registry.verify(result["root"],result["model_id"])
    require(card["spec"]==base.spec and all((snapshot/k).read_bytes()==canonical(v)+b"\n"
                                            for k,v in base.metadata.items()),"metadata changed")
    import numpy as np
    different=int(np.count_nonzero(np.frombuffer(portable,"<u2")!=np.frombuffer(raw,"<u2")))
    require((result["model_id"]==args.expect_id)==(different==0),"inconsistent registration identity")
    result.update(origin=proof,positions=dict(generator="mlx-0.33.0",device="cpu",sha256=sha,
                  portable_sha256=hashlib.sha256(portable).hexdigest(),elements=len(raw)//2,
                  different_fp16=different),quality_verified=False,device_verified=False)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--stage",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--source",type=Path,required=True,help="original MLX file or self-contained ASR directory")
    p.add_argument("--metadata",type=Path,help="matching HF metadata for classic MLX")
    p.add_argument("--expect-sha256",required=True,help="original MLX weight SHA256")
    p.add_argument("--registered",type=Path,required=True,help="existing portable registration")
    p.add_argument("--expect-id",required=True,help="approved portable ID")
    p.add_argument("--registry",type=Path,required=True,help="output model registry")
    p.add_argument("--expect-positions-sha256",help="optional pin for generated FP16 position bytes")
    p.add_argument("--expect-output-id",help="optional pin for the derived registration")
    args=p.parse_args()
    os.umask(0o077)
    os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0,str((args.stage/"app").resolve(strict=True)))
    import av_paths
    try:
        result=derive(args)
    except (ValueError,TypeError,KeyError,OSError,ImportError,RuntimeError) as error:
        p.error(str(error))
    print(json.dumps(result,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
