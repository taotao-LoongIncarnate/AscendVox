"""Offline, independent CPU comparison with Apple MLX. No model code is imported."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory


def original(key):
    """Map from the canonical schema back to MLX independently of the importer."""
    side,tail = key.removeprefix("model.").split(".",1)
    if tail=="embed_positions.weight":
        return side+".positional_embedding"
    if tail=="embed_tokens.weight":
        return side+".token_embedding.weight"
    if tail.startswith("conv"):
        return side+"."+tail
    if tail.startswith("layer_norm."):
        return side+(".ln_post." if side=="encoder" else ".ln.")+tail.split(".")[-1]
    number,field,attr = re.fullmatch(r"layers\.(\d+)\.(.+)\.(weight|bias)",tail).groups()
    names = dict(fc1="mlp1",fc2="mlp2",self_attn_layer_norm="attn_ln",
                 encoder_attn_layer_norm="cross_attn_ln",final_layer_norm="mlp_ln")
    if "." in field:
        attention,projection = field.split(".")
        block = dict(self_attn="attn",encoder_attn="cross_attn")[attention]
        part = dict(q_proj="query",k_proj="key",v_proj="value",out_proj="out")[projection]
        module = block+"."+part
    else:
        module = names[field]
    return f"{side}.blocks.{number}.{module}.{attr}"


def position_reference(mx,shape):
    length,width = shape
    step = -math.log(10000)/(width//2-1)
    phase = mx.arange(length)[:,None]*mx.exp(step*mx.arange(width//2))[None,:]
    return mx.concatenate([mx.sin(phase),mx.cos(phase)],axis=1).astype(mx.float16)


def compare(file,snapshot,reference):
    import mlx.core as mx
    import numpy as np
    from safetensors import safe_open
    mx.set_default_device(mx.cpu)
    config = json.loads((file.parent/"config.json").read_bytes())
    quant = config.get("quantization")
    failed = count = packed = changed = stored = 0
    maximum = peak = energy = loss = 0.
    positions = None
    with ExitStack() as stack:
        def opened(path):
            return stack.enter_context(safe_open(path,framework="numpy"))
        source = opened(file)
        target = opened(snapshot/"model.safetensors")
        base = opened(reference) if reference else None
        remaining = set(source.keys())
        if "alignment_heads" in remaining:
            heads = json.loads((snapshot/"generation_config.json").read_bytes())["alignment_heads"]
            assert source.get_tensor("alignment_heads").tolist()==heads
            remaining.remove("alignment_heads")
        for key in target.keys():
            actual = target.get_tensor(key)
            assert actual.dtype==np.dtype("<f2") and np.isfinite(actual).all()
            count += actual.size
            if key=="model.encoder.embed_positions.weight":
                expected = np.array(position_reference(mx,actual.shape))
                delta = actual.astype("<f8")-expected
                positions = dict(elements=actual.size,different_fp16=int(np.count_nonzero(
                                   actual.view("<u2")!=expected.view("<u2"))),
                                 max_abs=float(np.max(np.abs(delta))),
                                 relative_l2=float(np.linalg.norm(delta)/np.linalg.norm(expected.astype("<f8"))))
                # No encoder position tensor is stored. Small differences in exp/sin/cos across
                # math libraries must stay bounded and are reported separately from weight bits.
                assert positions["max_abs"]<=2**-11 and positions["relative_l2"]<1e-4
                continue
            name = original(key)
            remaining.remove(name)
            values = source.get_tensor(name)
            if values.dtype==np.dtype("<u4"):
                scale,bias = [name.removesuffix("weight")+suffix for suffix in ("scales","biases")]
                remaining.remove(scale)
                remaining.remove(bias)
                values = np.array(mx.dequantize(mx.array(values),mx.array(source.get_tensor(scale)),
                                  mx.array(source.get_tensor(bias)),group_size=quant["group_size"],
                                  bits=quant["bits"],mode="affine"))
                packed += 1
            unquantized = base.get_tensor(name) if base else None
            if values.ndim==3:
                values = values.swapaxes(-1,-2)
                if base:
                    unquantized = unquantized.swapaxes(-1,-2)
            assert values.shape==actual.shape and values.dtype==actual.dtype
            if base:
                assert unquantized.shape==actual.shape and unquantized.dtype==actual.dtype
            stored += actual.size
            failed += int(np.count_nonzero(values.view("<u2")!=actual.view("<u2")))
            for start in range(0,actual.size,1<<20):
                part = slice(start,start+(1<<20))
                observed = actual.reshape(-1)[part].astype("<f8")
                maximum = max(maximum,float(np.abs(observed-values.reshape(-1)[part]).max()))
                if base:
                    prior = unquantized.reshape(-1)[part].astype("<f8")
                    delta = np.abs(observed-prior)
                    changed += int(np.count_nonzero(delta))
                    peak = max(peak,float(delta.max()))
                    energy += float((prior*prior).sum())
                    loss += float((delta*delta).sum())
        assert not remaining and positions and stored+positions["elements"]==count
    residual = dict(changed=changed,max_abs=peak,relative_l2=math.sqrt(loss/energy)) if reference else None
    return dict(mlx=mx.__version__,device="cpu",elements=count,packed_matrices=packed,
                stored_elements=stored,stored_different_bits=failed,stored_max_abs=maximum,
                generated_positions=positions,quantization_loss=residual)


def transcribe(args,model_id):
    """Verify the installed Python entry point from the source input, with a fresh registry."""
    from faster_whisper import WhisperModel,decode_audio
    from models.whisper.shape import identity
    import torch
    torch.set_num_threads(1)
    audio = decode_audio(args.audio)
    assert 0<len(audio)<=480000
    with TemporaryDirectory(prefix="mlx-python-") as folder:
        with WhisperModel(args.source,metadata_root=args.metadata,registry=Path(folder)/"pool",
                          device="cpu",cpu_threads=1,expected_id=model_id,
                          expected_sha256=args.expect_sha256) as model:
            assert model.model_id==model_id and model.compute_type=="float16" and model.calibration is None
            segments,_ = model.transcribe(audio,language="en",beam_size=1,temperature=0.,max_new_tokens=96)
            tokens = [int(token) for segment in segments for token in segment.tokens]
            assert tokens
    return dict(samples=len(audio),language="en",tokens=len(tokens),token_sha256=identity(tokens),
                compute_type="float16",quality_verified=False,npu_verified=False)


def main():
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--stage",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--source",type=Path,required=True,help="MLX ASR directory or original MLX model.safetensors")
    p.add_argument("--metadata",type=Path,help="matching HF metadata for the original MLX layout")
    p.add_argument("--expect-sha256",required=True)
    p.add_argument("--expect-id")
    p.add_argument("--reference",type=Path,help="matching, unquantized MLX model.safetensors")
    p.add_argument("--reference-metadata",type=Path)
    p.add_argument("--reference-sha256")
    p.add_argument("--audio",type=Path,help="optional short English audio for a CPU SDK smoke test")
    args = p.parse_args()
    if not __debug__ or len(set(bool(v) for v in (args.reference,args.reference_metadata,args.reference_sha256)))!=1:
        p.error("enable assertions and pass either all three reference parameters or none")
    os.umask(0o077)
    os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    app = args.stage/"app"
    sys.path.insert(0,str(app.resolve(strict=True)))
    import av_paths
    from models.whisper import registry
    from models.whisper.shape import digest
    plan = registry.plan_import(args.source,metadata_root=args.metadata)
    assert plan.mlx and len(plan.sources)==1
    file, = plan.sources
    if sum(math.prod(t.shape) for t in plan.parts.values())>100_000_000:
        p.error("use Tiny or Base for this in-memory CPU reference")
    if args.reference:
        baseline = registry.plan_import(args.reference,metadata_root=args.reference_metadata)
        assert baseline.mlx and baseline.mlx["quantization"] is None
        assert baseline.spec==plan.spec and baseline.metadata==plan.metadata
        assert digest(args.reference)==args.reference_sha256
    with TemporaryDirectory(prefix="mlx-compare-") as folder:
        receipt = registry.register(args.source,Path(folder)/"pool",metadata_root=args.metadata,
                                    expected=args.expect_sha256,expected_id=args.expect_id)
        card,snapshot = registry.verify(receipt["root"],receipt["model_id"])
        assert receipt["mlx"]==plan.mlx and receipt["verified_source_sha256"]==digest(file)
        result = compare(file,snapshot,args.reference)
        assert card["elements"]==result["elements"] and receipt["mlx"]["runtime_precision_verified"] is False
        assert result["packed_matrices"]==(plan.mlx["quantization"] or {}).get("matrices",0)
        assert digest(file)==args.expect_sha256 and registry.verify(receipt["root"])[0]==card
        if args.reference:
            assert digest(args.reference)==args.reference_sha256
        selected = {k:receipt[k] for k in ("model_id","source_format","source_dtypes","weight_transform","mlx",
                                           "weights_sha256","verified_source_sha256","bpe_merges_sha256")}
    audio = transcribe(args,card["model_id"]) if args.audio and not result["stored_different_bits"] else None
    print(json.dumps(dict(receipt=selected,reference_sha256=args.reference_sha256,audio=audio,**result),
                     allow_nan=False,sort_keys=True))
    return int(result["stored_different_bits"]!=0)


if __name__=="__main__":
    raise SystemExit(main())
