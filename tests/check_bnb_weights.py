"""CPU cross-check of Transformers' own bitsandbytes Whisper exports. Local, pinned models only."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory


@contextmanager
def refused(reason):
    try:
        yield
    except ValueError as error:
        assert reason in str(error),str(error)
    else:
        raise AssertionError("expected rejection: "+reason)


@contextmanager
def modified(path,offset,data):
    """Edit only a temporary export. Preserve its exact contents after each negative case."""
    with path.open("r+b",buffering=0) as f:
        f.seek(offset)
        before=f.read(len(data))
        assert len(before)==len(data) and before!=data
        try:
            f.seek(offset)
            f.write(data)
            yield
        finally:
            f.seek(offset)
            f.write(before)


def negative(folder,pool,model_id,*,int8):
    from models.whisper import registry
    from models.whisper.shape import load
    before=registry._registration_stamp(pool/model_id,model_id)
    index=folder/registry.INDEX
    rows,_=registry.safetensor_table(folder,bnb=not int8,bnb8=int8)
    # Pick a real matrix whose codes and scales are in different files.
    def sidecar(name):
        return name.removesuffix("weight")+"SCB" if int8 else name+".absmax"
    kind="I8" if int8 else "U8"
    key=next(k for k,v in rows.items() if k.endswith(".weight") and v[3]==kind and rows[sidecar(k)][0]!=v[0])
    def change(name,value):
        path,start,size,*_=rows[name]
        assert path.parent==folder and size>=len(value)
        return modified(path,start,value)
    path,start,*_=rows[key]
    with path.open("rb") as f:
        f.seek(start)
        packed=f.read(min(rows[key][2],4096))
    if int8:
        with change(key.removesuffix("weight")+"weight_format",b"\1"),refused("row-major"):
            registry.probe(folder)
        with change(sidecar(key),struct.pack("<f",-1.)),refused("row scales"):
            registry.probe(folder)
        with change(key,b"\x80"),refused("code -128"):
            registry.verify_import(folder,pool,expected_id=model_id)
        with change(sidecar(key),bytes(4)),refused("codes and SCB"):
            registry.verify_import(folder,pool,expected_id=model_id)
        checks=["row_format","negative_scale","invalid_code","zero_scale"]
        i=next(i for i,b in enumerate(packed) if 1<=b<=125)
        changed=packed[i]^1
    else:
        with change(key+".quant_map",struct.pack("<f",math.inf)),refused("codebook"):
            registry.probe(folder)
        checks=["codebook"]
        if key+".nested_absmax" in rows:
            with change(key+".nested_quant_map",struct.pack("<f",math.inf)),refused("codebook"):
                registry.probe(folder)
            with change(key+".nested_absmax",struct.pack("<f",math.nan)),refused("nested bitsandbytes scales"):
                registry.probe(folder)
            checks.extend(["nested_codebook","nested_scales"])
        else:
            with change(key+".absmax",struct.pack("<f",-1)),refused("bitsandbytes scales"):
                registry.probe(folder)
            checks.append("negative_scale")
        # The two FP4 zero codes represent the same value. Perturb a nonzero
        # unit code so this test measures model identity, not equivalent encodings.
        nf4=key+".quant_state.bitsandbytes__nf4" in rows
        unit=(0,15) if nf4 else (3,11)
        i=next(i for i,b in enumerate(packed) if b>>4 in unit)
        changed=packed[i]^(16 if nf4 else 128)
    with modified(path,start+i,bytes([changed])),refused(registry.MISMATCH):
        registry.verify_import(folder,pool,expected_id=model_id)
    checks.append("packed_payload")
    initial=index.read_bytes()
    try:
        doc=load(index)
        doc["metadata"]["total_parameters"]+=1
        index.write_text(json.dumps(doc))
        with refused("parameter count"):
            registry.probe(folder)
        doc["metadata"]["total_parameters"]-=1
        mapping=doc["weight_map"]
        aux=sidecar(key)
        mapping[key],mapping[aux]=mapping[aux],mapping[key]
        index.write_text(json.dumps(doc))
        with refused("misassigned"):
            registry.probe(folder)
    finally:
        index.write_bytes(initial)
    assert before==registry._registration_stamp(pool/model_id,model_id)
    return checks+["parameter_count","wrong_shard"]


def compare(net,original,snapshot,receipt):
    """The oracle uses the original upstream modules, independently of the saved byte layout."""
    from bitsandbytes import functional as bf
    from bitsandbytes.nn import Linear4bit,Linear8bitLt
    from safetensors import safe_open
    import torch
    scales=hashlib.sha256()
    state=net.state_dict()
    count=errors=matrices=quantized=changed=groups=0
    peak=loss=energy=0.
    with safe_open(original/"model.safetensors",framework="pt") as source, \
            safe_open(snapshot/"model.safetensors",framework="pt") as target:
        assert set(source.keys())==set(target.keys())
        for key in sorted(target.keys()):
            actual=target.get_tensor(key)
            module=net.get_submodule(key.rsplit(".",1)[0])
            if key.endswith(".weight") and isinstance(module,(Linear4bit,Linear8bitLt)):
                if isinstance(module,Linear8bitLt):
                    values=module.weight.SCB
                    expected=bf.int8_vectorwise_dequant(module.weight.data,values).half()
                else:
                    qs=module.weight.quant_state
                    expected=bf.dequantize_4bit(module.weight.data,qs).half()
                    values=bf.dequantize_blockwise(qs.absmax,quant_state=qs.state2)+qs.offset if qs.nested else qs.absmax
                scales.update(values.numpy().tobytes())
                groups+=values.numel()
                matrices+=1
                quantized+=actual.numel()
                baseline=source.get_tensor(key).double()
                delta=baseline-actual.double()
                changed+=int((delta!=0).sum())
                peak=max(peak,float(delta.abs().max()))
                energy+=float(baseline.square().sum())
                loss+=float(delta.square().sum())
            else:
                expected=state[key].half()
            assert actual.shape==expected.shape and actual.dtype==expected.dtype
            errors+=int((actual.view(torch.int16)!=expected.view(torch.int16)).sum())
            count+=actual.numel()
    info=receipt["bitsandbytes"]
    assert matrices==info["matrices"] and groups==info["groups"] and scales.hexdigest()==info["scales_sha256"]
    assert errors==0 and count>quantized>0 and energy>0
    return dict(elements=count,different_fp16=errors,linear_elements=quantized,
                linear_quantization_loss=dict(changed=changed,max_abs=peak,relative_l2=math.sqrt(loss/energy)))


def int8_rows():
    from bitsandbytes import functional as bf
    from models.whisper import registry,bnb_weights
    from safetensors.torch import save_file
    import torch
    options=bnb_weights.options(dict(quant_method="bitsandbytes",load_in_8bit=True))
    generator=torch.Generator().manual_seed(720)
    results=[]
    for shape in ((3,48),(257,64),(4097,64)):
        source=torch.randn(shape,generator=generator).half()
        source[0].zero_()
        codes,scales,_=bf.int8_vectorwise_quant(source)
        assert float(scales[0])==0 and not bool(codes[0].any())
        members={"test.weight":codes,"test.SCB":scales,"test.weight_format":torch.tensor(0,dtype=torch.uint8)}
        with TemporaryDirectory(prefix="bnb-rows-") as temp:
            root=Path(temp)
            save_file(members,root/registry.WEIGHTS,metadata={"format":"pt"})
            inputs,_=registry.safetensor_table(root,bnb8=True)
            matrix,_,_=bnb_weights.row_matrix(inputs,"test.weight",shape,options)
            assert not inputs
            chunks=list(bnb_weights.read_tensor(matrix))
            expected=bf.int8_vectorwise_dequant(codes,scales).half().numpy().tobytes()
            assert b"".join(chunks)==expected
            results.append(dict(shape=shape,bytes=len(expected),chunks=len(chunks),groups=len(scales),
                                zero_rows=int((scales==0).sum()),different_fp16=0))
    # This deliberately constructed FP32 SCB detects premature scaling of
    # the maxima. It is separate from the original export above.
    codes=torch.tensor([[127,-82]],dtype=torch.int8)
    scale=torch.tensor([0.366871178150177],dtype=torch.float32)
    expected=bf.int8_vectorwise_dequant(codes,scale).half()
    reordered=(codes*(scale*(1/127))).half()
    assert float(expected[0,1])==-0.2369384765625 and float(reordered[0,1])==-0.23681640625
    return dict(rows=results,upstream=float(expected[0,1]),scale_first=float(reordered[0,1]))


def tails(args):
    from bitsandbytes import functional as bf
    from models.whisper import registry,bnb_weights
    from safetensors.torch import save_file
    import torch
    options=bnb_weights.Options(args.quant_type,args.double_quant,"float32",())
    generator=torch.Generator().manual_seed(418)
    results=[]
    key="test.weight"
    # Short nested scale blocks, including the reader's 4096-group boundary.
    for rows in (3,257,4097):
        shape=(rows,64)
        source=torch.randn(shape,generator=generator).to(getattr(torch,args.dtype))
        data,state=bf.quantize_4bit(source,quant_type=args.quant_type,compress_statistics=args.double_quant)
        members={key:data,**{key+"."+k:v for k,v in state.as_dict(packed=True).items()}}
        with TemporaryDirectory(prefix="bnb-tail-") as temp:
            root=Path(temp)
            save_file(members,root/registry.WEIGHTS,metadata={"format":"pt"})
            inputs,_=registry.safetensor_table(root,bnb=True)
            matrix,_,_=bnb_weights.matrix(inputs,key,shape,options)
            assert not inputs
            chunks=list(bnb_weights.read_tensor(matrix))
            expected=bf.dequantize_4bit(data,state).half().numpy().tobytes()
            assert b"".join(chunks)==expected
            results.append(dict(shape=shape,bytes=len(expected),chunks=len(chunks),
                                groups=state.absmax.numel(),different_fp16=0))
    # All NF4 codes are +1. The 8x48 payload has six whole 64-element
    # blocks, yet the CPU kernel can select the first scale for every row.
    shape=(8,48)
    opts=bnb_weights.Options("nf4",False,"float32",())
    with refused("multiple of 64"):
        bnb_weights.matrix({},key,shape,opts)
    scales=torch.arange(1,7,dtype=torch.float32)
    state=bf.QuantState(absmax=scales,shape=shape,dtype=torch.float16,blocksize=64,quant_type="nf4",
                        code=bf.get_4bit_type("nf4",device="cpu"))
    observed=bf.dequantize_4bit(torch.full((192,1),255,dtype=torch.uint8),state).reshape(-1)
    mismatch=int((observed!=scales.repeat_interleave(64)).sum())
    return dict(aligned=results,rejected_shape=shape,native_vs_flat_different=mismatch,
                native_first_value_per_block=observed[::64].tolist())


def sdk(source,pool,model_id,audio):
    from faster_whisper import WhisperModel,decode_audio
    from models.whisper.shape import identity
    import torch
    torch.set_num_threads(1)
    samples=decode_audio(audio)
    assert 0<len(samples)<=480000
    with WhisperModel(source,registry=pool,device="cpu",cpu_threads=1,expected_id=model_id) as model:
        assert model.model_id==model_id and model.compute_type=="float16"
        segments,_=model.transcribe(samples,language="en",beam_size=1,temperature=0.,max_new_tokens=96)
        tokens=[int(token) for segment in segments for token in segment.tokens]
        assert tokens
    return dict(samples=len(samples),tokens=len(tokens),token_sha256=identity(tokens))


def exercise(args,net,source,folder,pool,key):
    from models.whisper import registry
    from models.whisper.shape import digest
    # The small limit separates each Tiny packed linear matrix from at least one side table.
    split=key is not None
    net.save_pretrained(folder,safe_serialization=True,max_shard_size=65536 if split else "512MB")
    for sidecar in ("tokenizer.json","preprocessor_config.json"):
        shutil.copyfile(source/sidecar,folder/sidecar)
    path=folder if split else folder/registry.WEIGHTS
    pin=None if split else digest(path)
    plan=registry.probe(path)
    assert plan["source_format"]=="hf-bitsandbytes-safetensors" and plan["weight_transform"]=="dequantize_to_fp16"
    assert not plan["weights_verified"] and not plan["bitsandbytes"]["runtime_precision_verified"]
    assert (plan["files"]>1)==split and (plan["bitsandbytes"]["split_matrices"]>0)==split
    receipt=registry.register(path,pool,expected=pin,expected_id=key)
    key=receipt["model_id"]
    assert key!=args.expect_id and receipt["verified_source_sha256"]==pin
    card,snapshot=registry.verify(receipt["root"],key)
    ref=compare(net,source,snapshot,receipt)
    assert card["elements"]==ref["elements"]
    if split:
        ref["rejected"]=negative(folder,pool,key,int8=args.quant_type=="int8")
    proof=registry.verify_import(folder,pool,expected=pin,expected_id=key)
    assert proof["registration_verified"] and proof["weights_verified"] and not proof["published"]
    assert receipt["bitsandbytes"]==proof["bitsandbytes"]==plan["bitsandbytes"]
    if args.check_cli:
        command=[sys.executable,"-B",str(args.stage/"app/asr.py")]
        env=os.environ.copy()
        env.pop("PYTHONPATH",None)  # Drop any isolated reference packages from the importer.
        assert json.loads(subprocess.check_output([*command,"probe","--source",str(path)],env=env))==plan
        checked=json.loads(subprocess.check_output([*command,"register","--source",str(path),"--registry",str(pool),
                           "--verify-only","--expect-id",key,*(["--expect-sha256",pin] if pin else [])],env=env))
        assert checked==proof
    if args.audio:
        ref["audio"]=sdk(path,pool,key,args.audio)
    keep=("model_id","weights_sha256","source_format","source_dtypes","weight_transform","bitsandbytes",
          "verified_source_sha256","files")
    return dict(ref,**{k:receipt[k] for k in keep})


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--stage",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--registered",type=Path,required=True)
    p.add_argument("--expect-id",required=True)
    p.add_argument("--quant-type",choices=("nf4","fp4","int8"),required=True)
    p.add_argument("--double-quant",action="store_true")
    p.add_argument("--dtype",choices=("float16","float32","bfloat16"),default="float16")
    p.add_argument("--skip",action="append",default=[],help="additional layer name to leave unquantized")
    p.add_argument("--check-cli",action="store_true")
    p.add_argument("--audio",type=Path,help="one short English WAV for CPU SDK parity")
    args=p.parse_args()
    if args.quant_type=="int8" and args.double_quant:
        p.error("double quantization is available for 4-bit exports only")
    if not __debug__:
        p.error("enable assertions")
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",
                      HF_HUB_DISABLE_IMPLICIT_TOKEN="1",TOKENIZERS_PARALLELISM="false",
                      OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    def offline(event,params):
        if event in ("socket.connect","socket.getaddrinfo"):
            raise RuntimeError("offline comparison attempted network access")
    sys.addaudithook(offline)
    # Disable the optional remote GEMV plugin. Only the distribution's own CPU
    # quantizer and dequantizer are needed, and no package is installed here.
    sys.modules["kernels"]=None
    try:
        import accelerate,bitsandbytes,torch,transformers
        from transformers import BitsAndBytesConfig,WhisperForConditionalGeneration
    finally:
        # The packaged SDK has its own unrelated kernels module.
        del sys.modules["kernels"]
    assert bitsandbytes.__version__=="0.49.2"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path.insert(0,str((args.stage/"app").resolve(strict=True)))
    import av_paths
    from models.whisper import registry
    card,source=registry.verify(args.registered,args.expect_id)
    assert card["elements"]<=40_000_000
    skip=["proj_out",*args.skip] if args.skip else None
    if args.quant_type=="int8":
        options=BitsAndBytesConfig(load_in_8bit=True,llm_int8_skip_modules=skip)
        boundaries=int8_rows()
    else:
        options=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type=args.quant_type,
                                  llm_int8_skip_modules=skip,bnb_4bit_use_double_quant=args.double_quant)
        boundaries=tails(args)
    net=WhisperForConditionalGeneration.from_pretrained(source,local_files_only=True,use_safetensors=True,
            trust_remote_code=False,device_map={"":"cpu"},dtype=getattr(torch,args.dtype),quantization_config=options)
    data={}
    key=None
    with TemporaryDirectory(prefix="bnb-pool-") as pool:
        for variant in ("single","sharded"):
            with TemporaryDirectory(prefix="bnb-source-") as temp:
                result=exercise(args,net,source,Path(temp),Path(pool),key)
                data[variant]=result
                key=result["model_id"]
        assert len(list(Path(pool).iterdir()))==1
    assert all(data["single"][k]==data["sharded"][k] for k in
               ("model_id","weights_sha256","elements","different_fp16","linear_elements","linear_quantization_loss"))
    assert data["single"].get("audio")==data["sharded"].get("audio")
    assert registry.verify(args.registered,args.expect_id)[0]==card
    print(json.dumps(dict(data,tails=boundaries,base_id=args.expect_id,torch=torch.__version__,bitsandbytes=bitsandbytes.__version__,
                          accelerate=accelerate.__version__,transformers=transformers.__version__,cli=args.check_cli,
                          remote_gemv_plugin_disabled=True,local_reexport=True,third_party_export_verified=False,quality_verified=False,
                          device_verified=False),allow_nan=False,sort_keys=True))


if __name__=="__main__":
    main()
