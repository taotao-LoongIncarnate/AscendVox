"""Data-only Whisper import for bitsandbytes NF4, FP4 and LLM.int8 safetensors."""
from __future__ import annotations

from collections import Counter
import hashlib
import math
import re
import struct
from typing import NamedTuple

from . import registry as reg
from .shape import decode, digest, identity, load, require


# Validate the actual little-endian FP32 tables saved by the exporter. The
# format name alone does not establish their contents or the order of codes.
MAPS = {
    "nf4":"8501941daa1b8a90ad1bbfeb632e5101b5dddbc4bb52d6e55abcfd777e60c06a",
    "fp4":"b830bcf8857895e5676b8e2ce608a60bb8af9b3ce6270073e9de34814196f09c",
    "nested":"f038edd7b8f78ba3e22cb68ec675d983218a8618ca53223da0a6bb6ca77657f8",
}
FLOATS = ("float16","bfloat16","float32")
BLOCK = 64
NESTED = 256


class Options(NamedTuple):
    mode: str
    nested: bool
    compute: str | None
    skip: tuple
    threshold: int | float | None = None


class Packed(NamedTuple):
    value: tuple
    maxima: tuple
    submax: tuple | None
    table: bytes
    subtable: bytes | None
    offset: float | None
    dtype: str
    shape: tuple


class Int8Rows(NamedTuple):
    key: str
    value: tuple
    maxima: tuple
    shape: tuple


def options(config):
    known={"quant_method","_load_in_4bit","load_in_4bit","_load_in_8bit","load_in_8bit",
           "bnb_4bit_quant_type","bnb_4bit_use_double_quant","bnb_4bit_compute_dtype","bnb_4bit_quant_storage",
           "llm_int8_skip_modules","llm_int8_threshold","llm_int8_enable_fp32_cpu_offload","llm_int8_has_fp16_weight"}
    require(isinstance(config,dict) and set(config)<=known and config.get("quant_method")=="bitsandbytes",
            "unsupported bitsandbytes configuration")
    def enabled(name):
        flags=[config[k] for k in (name,"_"+name) if k in config]
        require(all(type(v) is bool for v in flags) and len(set(flags))<=1,
                "conflicting or invalid bitsandbytes flags: "+name)
        return bool(flags and flags[0])
    int8=enabled("load_in_8bit")
    require(enabled("load_in_4bit")!=int8 and all(config.get(k,False) is False for k in
            ("llm_int8_enable_fp32_cpu_offload","llm_int8_has_fp16_weight")),
            "expected exactly one bitsandbytes mode without offload or FP16 master weights")
    threshold=config.get("llm_int8_threshold",6.)
    require(type(threshold) in (int,float) and 0<=threshold<math.inf,"invalid INT8 threshold")
    mode=config.get("bnb_4bit_quant_type","fp4")
    nested=config.get("bnb_4bit_use_double_quant",False)
    compute=config.get("bnb_4bit_compute_dtype","float32")
    require(mode in ("nf4","fp4") and type(nested) is bool and compute in FLOATS and
            config.get("bnb_4bit_quant_storage","uint8")=="uint8","expected NF4 or FP4 with uint8 storage")
    skip=config.get("llm_int8_skip_modules")
    if skip is None:
        skip=[]
    require(isinstance(skip,list) and len(skip)<=2048 and
            all(isinstance(k,str) and 0<len(k)<=192 and re.fullmatch(r"\w+(?:\.\w+)*",k,re.ASCII) for k in skip)
            and len(set(skip))==len(skip),"invalid bitsandbytes module exclusions")
    if int8:
        # Transformers serializes these defaults even when 4-bit loading is
        # disabled. Do not infer an INT8 layout from a mixed description.
        require((mode,nested,compute)==("fp4",False,"float32"),"mixed bitsandbytes INT8 and 4-bit options")
        return Options("int8",False,None,tuple(sorted(skip)),threshold)
    return Options(mode,nested,compute,tuple(sorted(skip)))


def selection(expected,skip):
    linear={key for key,shape in expected.items() if ".layers." in key and len(shape)==2}
    selected=linear.copy()
    for pattern in skip:
        if pattern=="proj_out":
            continue
        matches={key for key in linear if (key.startswith(pattern+".") or key.split(".")[-2]==pattern)}
        require(matches,"use complete Whisper module paths or leaf names for bitsandbytes exclusions")
        selected-=matches
    require(selected,"no quantized Whisper linear matrices")
    return selected


def read_exact(part,limit):
    file,start,length,_,_=part
    require(0<length<=limit,"oversized bitsandbytes state")
    with file.open("rb") as f:
        f.seek(start)
        raw=f.read(length)
    require(len(raw)==length,"truncated bitsandbytes data")
    return raw


def row_matrix(items,key,shape,opts):
    require(opts.mode=="int8" and key.endswith(".weight"),"expected a bitsandbytes INT8 weight")
    prefix=key.removesuffix("weight")
    def take(name,dtype,dims):
        part=items.pop(prefix+name,None)
        require(part is not None and part[3:]==(dtype,dims),
                "missing or incompatible bitsandbytes INT8 tensor: "+prefix+name)
        return part
    value=take("weight","I8",shape)
    maxima=take("SCB","F32",(shape[0],))
    tag=take("weight_format","U8",())
    require(read_exact(tag,1)==b"\0","expected row-major bitsandbytes INT8 weight_format=0: "+key)
    state=dict(dtype="int8",shape=shape,weight_format=0)
    return Int8Rows(key,value,maxima,shape),state,len({value[0],maxima[0],tag[0]})>1


def row_scales(item):
    import numpy as np
    raw=read_exact(item.maxima,4*16384)
    values=np.frombuffer(raw,dtype="<f4")
    require(len(values)==item.shape[0],"wrong bitsandbytes INT8 row scale count: "+item.key)
    invalid=~np.isfinite(values)|np.signbit(values)|(values>65504)
    if invalid.any():
        raise ValueError(f"invalid bitsandbytes INT8 row scales (SCB): {item.key} row {invalid.argmax()}")
    return values


def read_rows(item):
    """Read complete output rows. The SCB side table stores maxima, not divisors."""
    import numpy as np
    values=row_scales(item)
    path,start,length,_,_=item.value
    width=item.shape[1]
    rows=max(1,(1<<18)//width)
    with path.open("rb") as f:
        f.seek(start)
        for off in range(0,len(values),rows):
            scale=values[off:off+rows]
            size=len(scale)*width
            raw=f.read(size)
            require(len(raw)==size,"truncated bitsandbytes INT8 matrix: "+item.key)
            codes=np.frombuffer(raw,dtype="i1").reshape(len(scale),width)
            invalid=(codes==-128).any(axis=1)
            if invalid.any():
                raise ValueError(f"unsupported bitsandbytes INT8 code -128: {item.key} row {off+invalid.argmax()}")
            maxima=np.abs(codes).max(axis=1)
            invalid=maxima!=np.where(scale==0,0,127)
            if invalid.any():
                raise ValueError(f"inconsistent bitsandbytes INT8 codes and SCB: {item.key} row {off+invalid.argmax()}")
            # Match int8_vectorwise_dequant. Scaling SCB first can change the
            # final FP16 rounding of a valid FP32 scale.
            block=(codes*scale[:,None])*np.float32(1/127)
            yield reg.convert_block(block.astype("<f4",copy=False).tobytes(),"F32")
            length-=size
        require(length==0,"trailing bitsandbytes INT8 data: "+item.key)


def table(part,name):
    raw=read_exact(part,1024)
    require(hashlib.sha256(raw).hexdigest()==MAPS[name],"different bitsandbytes codebook: "+name)
    return raw


def matrix(items,key,shape,opts):
    """Bind every descriptor to its own physical file, including scales on another shard."""
    count=math.prod(shape)
    # The native 0.49.2 CPU implementation can select a different scale
    # when a 64-element block straddles two rows, even if count % 64 == 0.
    require(shape[1]%BLOCK==0,"bitsandbytes linear input width must be a multiple of 64: "+key)
    groups=count//BLOCK
    paths=set()
    def take(suffix,dtype,dims):
        name=key+suffix
        part=items.pop(name,None)
        require(part is not None and part[3]==dtype and (dims is None or part[-1]==dims),
                "missing or incompatible bitsandbytes tensor: "+name)
        paths.add(part[0])
        return part
    value=take("","U8",(count//2,1))
    descriptor=take(".quant_state.bitsandbytes__"+opts.mode,"U8",None)
    require(len(descriptor[-1])==1,"expected a flat bitsandbytes state: "+key)
    try:
        state=decode(read_exact(descriptor,4096))
    except (ValueError,RecursionError) as error:
        raise ValueError("invalid bitsandbytes state JSON: "+key) from error
    fields={"quant_type","blocksize","dtype","shape"}
    if opts.nested:
        fields.update(("nested_blocksize","nested_dtype","nested_offset"))
    require(isinstance(state,dict) and set(state)==fields and state["quant_type"]==opts.mode and
            type(state["blocksize"]) is int and state["blocksize"]==BLOCK and state["dtype"] in FLOATS and
            state["shape"]==list(shape) and all(type(d) is int for d in state["shape"]),
            "inconsistent bitsandbytes quantization state: "+key)
    maxima=take(".absmax","U8" if opts.nested else "F32",(groups,))
    code=table(take(".quant_map","F32",(16,)),opts.mode)
    submax=subtable=offset=None
    if opts.nested:
        offset=state["nested_offset"]
        require(type(state["nested_blocksize"]) is int and state["nested_blocksize"]==NESTED and
                state["nested_dtype"]=="float32" and type(offset) in (float,int) and 0<=offset<=3.4e38 and
                struct.unpack("<f",struct.pack("<f",offset))[0]==offset,"invalid nested bitsandbytes state: "+key)
        submax=take(".nested_absmax","F32",((groups+NESTED-1)//NESTED,))
        subtable=table(take(".nested_quant_map","F32",(256,)),"nested")
    return Packed(value,maxima,submax,code,subtable,offset,state["dtype"],shape),state,len(paths)>1


def scales(item):
    """Bounded by the maximum supported Whisper linear matrix, 524288 groups."""
    import numpy as np
    raw=read_exact(item.maxima,2<<20)
    if item.submax is not None:
        source=np.frombuffer(raw,dtype="u1")
        code=np.frombuffer(item.subtable,dtype="<f4")
        maxima=np.frombuffer(read_exact(item.submax,8192),dtype="<f4")
        require(np.isfinite(maxima).all() and (maxima>=0).all(),"invalid nested bitsandbytes scales")
        with np.errstate(over="ignore",invalid="ignore"):
            values=code[source]*np.repeat(maxima,NESTED)[:len(source)]
            values+=np.float32(item.offset)
    else:
        values=np.frombuffer(raw,dtype="<f4")
    require(np.isfinite(values).all() and (values>=0).all(),"invalid reconstructed bitsandbytes scales")
    return values


def dequantize(raw,code,scale,dtype):
    import numpy as np
    require(0<len(raw) and len(scale)*BLOCK==2*len(raw) and len(code)==16 and dtype in FLOATS,
            "invalid bitsandbytes block")
    packed=np.frombuffer(raw,dtype="u1")
    # bitsandbytes stores the first coefficient in the high nibble.
    indices=np.stack((packed>>4,packed&15),axis=1).reshape(-1)
    values=code[indices]*np.repeat(scale,BLOCK)[:len(indices)]
    if dtype=="bfloat16":
        # Reproduce the declared BF16 intermediate before conversion to the
        # canonical FP16 snapshot. Round halfway values to the even code.
        u=values.view("<u4")
        rounded=((u+0x7fff+((u>>16)&1))>>16).astype("<u2")
        return reg.convert_block(rounded.tobytes(),"BF16")
    return reg.convert_block(values.tobytes(),"F32")


def read_tensor(item):
    if isinstance(item,Int8Rows):
        yield from read_rows(item)
        return
    if not isinstance(item,Packed):
        yield from reg.pieces(item)
        return
    import numpy as np
    code=np.frombuffer(item.table,dtype="<f4")
    values=scales(item)
    path,start,length,_,_=item.value
    with path.open("rb") as f:
        f.seek(start)
        for off in range(0,len(values),4096):
            scale=values[off:off+4096]
            size=min(length,len(scale)*BLOCK//2)
            raw=f.read(size)
            require(len(raw)==size,"truncated packed bitsandbytes weights")
            yield dequantize(raw,code,scale,item.dtype)
            length-=size
        require(length==0,"trailing bitsandbytes data")


def unpack(items,geometry,spec,opts):
    expected=geometry.tensors(spec["vocab"],spec["tied"])
    selected=selection(expected,opts.skip)
    if spec["tied"] and "proj_out.weight" in items:
        expected["proj_out.weight"]=expected[reg.LEX]
    params,states={},{}
    groups=zero=split=nested_tail=0
    signature=hashlib.sha256()
    int8=opts.mode=="int8"
    parse=row_matrix if int8 else matrix
    for key,shape in sorted(expected.items()):
        if key in selected:
            part,state,cross=parse(items,key,shape,opts)
            values=row_scales(part) if int8 else scales(part)
            signature.update(values.astype("<f4",copy=False).tobytes())
            states[key]=state
            params[key]=part
            groups+=len(values)
            zero+=int((values==0).sum())
            split+=cross
            nested_tail+=opts.nested and len(values)%NESTED!=0
        else:
            part=items.pop(key,None)
            require(part is not None and part[3] in reg.SIZES and part[-1]==shape,
                    "missing or incompatible unquantized Whisper tensor: "+key)
            params[key]=part
    require(not items,"unexpected bitsandbytes tensors: "+str(sorted(items)[:3])[:240])
    reg.check_tensors(params,geometry,spec)
    summary=dict(quant_type=opts.mode,
                 skip_modules=list(opts.skip),matrices=len(states),groups=groups,zero_scales=zero,
                 split_matrices=split,
                 state_dtypes=dict(Counter(s["dtype"] for s in states.values())),
                 states_sha256=identity(states),
                 scales_sha256=signature.hexdigest(),scale_digest_order="canonical_tensor_name",
                 snapshot_dtype="F16",runtime_precision_verified=False)
    if int8:
        summary.update(storage="int8",weight_format="row",scale_scope="output_row",
                       source_llm_int8_threshold=opts.threshold)
    else:
        summary.update(storage="uint8",source_compute_dtype=opts.compute,
                       double_quant=opts.nested,blocksize=BLOCK,nested_blocksize=NESTED if opts.nested else None,
                       partial_nested_blocks=nested_tail,codebook_sha256=MAPS[opts.mode],
                       nested_codebook_sha256=MAPS["nested"] if opts.nested else None)
    return params,summary


def clean_directory(root):
    for entry in root.iterdir():
        name=entry.name.lower()
        require(entry.suffix.lower() not in reg.UNSUPPORTED|{".npz",".tiktoken",".bin",".pt",".ggml",".gguf"} and
                (not name.endswith(".index.json") or entry.name==reg.INDEX) and
                (not name.endswith(".safetensors") or entry.suffix==".safetensors") and
                not name.startswith("adapter_model") and name not in ("adapter_config.json","vocabulary.json","vocabulary.txt"),
                "mixed or unsupported files in bitsandbytes export")


def inspect(root,config,languages,*,weights=None):
    opts=options(config["quantization_config"])
    require("n_audio_ctx" not in config and "quantization" not in config,"mixed MLX and bitsandbytes declarations")
    clean_directory(root)
    if weights is not None and weights.parent!=root:
        clean_directory(weights.parent)
    notices,legacy=[],{}
    cfg={k:v for k,v in config.items() if k!="quantization_config"}
    reg.check_code(cfg)
    proc=reg.read_hf_processor(root,notices)
    gen=load(root/"generation_config.json") if (root/"generation_config.json").exists() else {}
    tok=reg.read_hf_tokenizer(root,notices,legacy)
    data,spec,geom=reg.normalize_metadata(root,languages,cfg,proc,tok,gen,notices=notices)
    items,hist=reg.safetensor_table(root,weights=weights,bnb=opts.mode!="int8",bnb8=opts.mode=="int8")
    sources={part[0] for part in items.values()}
    params,summary=unpack(items,geom,spec,opts)
    summary["source_config_sha256"]=digest(root/"config.json")
    if (root/reg.INDEX).exists():
        index=root/reg.INDEX
        meta=load(index).get("metadata") or {}
        total=sum(math.prod(shape) for shape in geom.tensors(spec["vocab"],spec["tied"]).values())
        require("total_parameters" not in meta or (type(meta["total_parameters"]) is int and
                meta["total_parameters"]==total),"inconsistent bitsandbytes parameter count")
        summary["index_sha256"]=digest(index)
    return reg.Import("hf-bitsandbytes-safetensors",data,spec,geom,params,hist,read_tensor,sources,tuple(notices),
                      legacy_tokenizer=legacy,bitsandbytes=summary)
