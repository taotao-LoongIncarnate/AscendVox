"""Data-only decoder for dense Whisper state dictionaries in torch ZIP containers.

Parse a small vocabulary of pickle *instructions* symbolically. No unpickler,
imports from the stream, object construction callbacks, TorchScript or torch.load.
Only dense, whole-storage floating tensors are representable. Official
OpenAI files use column-major storage for a subset of their linear layers.
"""
from __future__ import annotations

from collections import Counter
import math
import pickletools
import re
import struct
from typing import NamedTuple
import zipfile
import zlib

from .shape import require
from .registry import Import, SIZES, check_shard_size, check_tensors, read_metadata, regfile, shard_index

INDEX="pytorch_model.bin.index.json"
SHARD=re.compile(r"pytorch_model-([0-9]{5})-of-([0-9]{5})\.bin")
OPENAI=re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,150}\.pt")
STORAGES={"torch FloatStorage":"F32","torch HalfStorage":"F16","torch BFloat16Storage":"BF16"}
REBUILD="torch._utils _rebuild_tensor_v2"
ORDERED="collections OrderedDict"
MARK=object()


class Symbol(NamedTuple):
    name:str


class Storage(NamedTuple):
    name:str
    kind:str
    count:int
    location:str


class Tensor(NamedTuple):
    storage:Storage
    dims:tuple
    transpose:bool=False


def storage(fields):
    require(type(fields) is tuple and len(fields)==5 and fields[0]=="storage", "invalid storage record")
    _,kind,name,location,count=fields
    require(type(kind) is Symbol and kind.name in STORAGES and type(name) is str and
            re.fullmatch("[0-9]{1,10}",name) and type(location) is str and
            re.fullmatch(r"cpu|(?:cuda|npu):[0-9]{1,3}",location) and
            type(count) is int and 0<count<=1<<30, "unsupported tensor storage")
    return Storage(name,STORAGES[kind.name],count,location)


def describe(symbol,args):
    require(type(symbol) is Symbol and type(args) is tuple,"unexpected object in state dictionary")
    if symbol.name==ORDERED:
        require(not args,"only empty OrderedDict constructors are supported")
        return {}
    require(symbol.name==REBUILD and len(args)==6,"unsupported object in state dictionary")
    src,offset,dims,strides,grad,hooks=args
    require(type(src) is Storage and type(offset) is int and offset==0 and type(grad) is bool and
            type(hooks) is dict and not hooks and type(dims) is tuple and type(strides) is tuple and
            1<=len(dims)<=4 and len(strides)==len(dims) and
            all(type(x) is int and 0<x<=262144 for x in dims) and
            all(type(x) is int for x in strides) and math.prod(dims)==src.count,
            "require a dense whole-storage tensor")
    normal=tuple(math.prod(dims[i+1:]) for i in range(len(dims)))
    transpose=strides!=normal
    require(not transpose or (len(dims)==2 and strides==(1,dims[0]) and src.count<=1<<25),
            "unsupported dense tensor layout")
    return Tensor(src,dims,transpose)


def dictionary(data):
    """Decode values into plain dictionaries and immutable local descriptors only."""
    stack=[]
    memo={}
    marks=[]
    def assign(target,items):
        require(type(target) is dict and not len(items)%2,"bad state dictionary")
        for i in range(0,len(items),2):
            k,v=items[i:i+2]
            require(type(k) is str and k not in target and v is not target and
                    type(v) in (int,dict,Tensor), "duplicate or invalid state dictionary entry")
            target[k]=v
    for n,(code,arg,pos) in enumerate(pickletools.genops(data)):
        op=code.name
        require(n<=300000 and len(stack)<=16384 and len(marks)<=16 and
                (n or op=="PROTO"),"state dictionary limits exceeded")
        if op=="PROTO":
            require(n==0 and 2<=arg<=5,"unsupported pickle protocol")
        elif op=="FRAME":
            require(0<=arg<=len(data)-pos-9,"invalid frame")
        elif op=="MARK":
            marks.append(len(stack))
            stack.append(MARK)
        elif op in ("BINPUT","LONG_BINPUT","MEMOIZE"):
            key=len(memo) if op=="MEMOIZE" else arg
            require(stack and stack[-1] is not MARK and key not in memo and 0<=key<65536,
                    "invalid memo entry")
            memo[key]=stack[-1]
        elif op in ("BINGET","LONG_BINGET"):
            require(arg in memo,"invalid memo reference")
            stack.append(memo[arg])
        elif op in ("BININT","BININT1","BININT2","LONG1"):
            require(0<=arg<=1<<30,"oversized integer")
            stack.append(arg)
        elif op in ("BINUNICODE","SHORT_BINUNICODE"):
            require(len(arg)<=1024,"oversized name")
            stack.append(arg)
        elif op in ("NEWTRUE","NEWFALSE"):
            stack.append(op=="NEWTRUE")
        elif op in ("GLOBAL","STACK_GLOBAL"):
            if op=="STACK_GLOBAL":
                name,module=stack.pop(),stack.pop()
                require(type(module) is str and type(name) is str,"invalid symbol")
                arg=module+" "+name
            require(arg in STORAGES or arg in (ORDERED,REBUILD),"unsupported state dictionary symbol")
            stack.append(Symbol(arg))
        elif op=="EMPTY_DICT":
            stack.append({})
        elif op=="EMPTY_TUPLE":
            stack.append(())
        elif op in ("TUPLE1","TUPLE2","TUPLE3"):
            size=int(op[-1])
            require(len(stack)>=size and (not marks or len(stack)-size>marks[-1]),"bad tensor tuple")
            stack[-size:]=[tuple(stack[-size:])]
        elif op in ("TUPLE","SETITEMS"):
            i=marks.pop()
            require(stack[i] is MARK,"unbalanced state dictionary")
            items=stack[i+1:]
            del stack[i:]
            if op=="TUPLE":
                require(len(items)<=8,"oversized tensor tuple")
                stack.append(tuple(items))
            else:
                assign(stack[-1],items)
        elif op=="SETITEM":
            v,k=stack.pop(),stack.pop()
            assign(stack[-1],(k,v))
        elif op=="BINPERSID":
            stack[-1]=storage(stack[-1])
        elif op=="REDUCE":
            args,symbol=stack.pop(),stack.pop()
            stack.append(describe(symbol,args))
        elif op=="BUILD":
            # nn.Module.state_dict() can attach a module-version lookup table.
            extra=stack.pop()
            require(type(stack[-1]) is dict and type(extra) is dict and set(extra)=={"_metadata"}
                    and type(extra["_metadata"]) is dict and all(type(v) is dict and set(v)=={"version"}
                    and type(v["version"]) is int for v in extra["_metadata"].values()),
                    "unsupported module metadata")
        elif op=="STOP":
            require(pos==len(data)-1 and not marks and len(stack)==1 and type(stack[0]) is dict
                    and stack[0],"incomplete state dictionary")
            return stack[0]
        else:
            raise ValueError("unsupported state dictionary opcode "+op)
    raise ValueError("missing state dictionary terminator")


def openai_name(name):
    match=re.fullmatch(r"(encoder|decoder)\.(.+)",name)
    require(match,"invalid OpenAI tensor name")
    side,tail=match.groups()
    prefix="model."+side+"."
    if tail=="positional_embedding":
        return prefix+"embed_positions.weight"
    if tail=="token_embedding.weight" and side=="decoder":
        return prefix+"embed_tokens.weight"
    if side=="encoder" and re.fullmatch(r"conv[12]\.(weight|bias)",tail):
        return prefix+tail
    norm="ln_post" if side=="encoder" else "ln"
    if tail in (norm+".weight",norm+".bias"):
        return prefix+"layer_norm."+tail.split(".")[-1]
    layer=re.fullmatch(r"blocks\.(0|[1-9][0-9]?)\.(.+)\.(weight|bias)",tail)
    require(layer,"unsupported OpenAI tensor name")
    number,part,suffix=layer.groups()
    fields={"mlp.0":"fc1","mlp.2":"fc2","mlp_ln":"final_layer_norm",
            "attn_ln":"self_attn_layer_norm","cross_attn_ln":"encoder_attn_layer_norm"}
    for attention,target in (("attn","self_attn"),("cross_attn","encoder_attn")):
        for key,value in (("query","q"),("key","k"),("value","v"),("out","out")):
            fields[attention+"."+key]=target+"."+value+"_proj"
    require(part in fields,"unsupported OpenAI block")
    return prefix+"layers."+number+"."+fields[part]+"."+suffix


def dimensions(geom,spec):
    return dict(n_mels=geom.num_mel_bins,n_vocab=spec["vocab"],n_audio_ctx=geom.max_source_positions,
                n_audio_state=geom.d_model,n_audio_head=geom.encoder_attention_heads,
                n_audio_layer=geom.encoder_layers,n_text_ctx=geom.max_target_positions,
                n_text_state=geom.d_model,n_text_head=geom.decoder_attention_heads,
                n_text_layer=geom.decoder_layers)


def archive(path,expected_dims,*,verify_crc=False):
    """Decode only symbolic dense tensors. Optional CRC checks stream each actual storage once."""
    try:
        return _archive(path,expected_dims,verify_crc)
    except (zipfile.BadZipFile,zipfile.LargeZipFile,IndexError,OverflowError,struct.error,
            UnicodeError,KeyError,TypeError,NotImplementedError,EOFError) as exc:
        raise ValueError("invalid torch ZIP state dictionary") from exc


def _archive(path,expected_dims,verify_crc):
    require(path.stat().st_size<=10<<30, "oversized checkpoint")
    result={}
    with zipfile.ZipFile(path) as z,path.open("rb") as file:
        info=z.infolist()
        require(2<=len(info)<=4096 and len(set(z.namelist()))==len(info),"invalid checkpoint inventory")
        prefix=info[0].filename.split("/")[0]+"/"
        require(re.fullmatch(r"[a-zA-Z0-9_.-]{1,160}/",prefix) and prefix not in ("./","../"),
                "invalid checkpoint root")
        entries={}
        for x in info:
            key=x.filename[len(prefix):]
            require(x.orig_filename==x.filename and x.filename.startswith(prefix) and
                    x.compress_type==zipfile.ZIP_STORED and x.compress_size==x.file_size and
                    not x.flag_bits&1 and (key=="data.pkl" or re.fullmatch("data/[0-9]{1,10}",key)
                    or (key in ("version","byteorder",".data/serialization_id",".format_version",
                                ".storage_alignment") and x.file_size<=128)), "unsupported torch ZIP member")
            entries[key]=x
        # The original OpenAI and older HF archives omit byteorder. Both are
        # little-endian. New archives with an explicit marker must match it.
        require("data.pkl" in entries and entries["data.pkl"].file_size<=4<<20 and
                "version" in entries and z.read(entries["version"]).strip()==b"3" and
                ("byteorder" not in entries or z.read(entries["byteorder"])==b"little"),
                "requires little-endian torch ZIP version 3")
        state=dictionary(z.read(entries["data.pkl"]))
        if expected_dims is not None:
            require(set(state)=={"dims","model_state_dict"} and state["dims"]==expected_dims and
                    type(state["model_state_dict"]) is dict, "OpenAI dimensions or checkpoint identity mismatch")
            state=state["model_state_dict"]
        seen={}
        for key,tensor in state.items():
            require(type(tensor) is Tensor,"non-tensor in model state")
            src=tensor.storage
            key=openai_name(key) if expected_dims is not None else key
            member="data/"+src.name
            first=member not in seen
            require(member in entries and seen.setdefault(member,src)==src and key not in result,
                    "missing or inconsistent storage alias")
            x=entries[member]
            require(x.file_size==src.count*SIZES[src.kind], "storage size mismatch")
            # zipfile also checks local names, overlap and encryption. Structural
            # probes skip payloads. Numeric readers always verify CRC on their own read.
            with z.open(x) as f:
                if verify_crc and first:
                    try:
                        while f.read(1<<20):
                            pass
                    except (zipfile.BadZipFile,EOFError) as exc:
                        raise ValueError("torch storage truncated or CRC mismatch") from exc
            file.seek(x.header_offset)
            header=file.read(30)
            require(header[:4]==b"PK\x03\x04" and header[8:10]==b"\0\0","invalid stored ZIP header")
            offset=x.header_offset+30+sum(struct.unpack_from("<HH",header,26))
            result[key]=(path,offset,x.file_size,src.kind,x.CRC,tensor.transpose,tensor.dims)
        require(set(seen)=={k for k in entries if k.startswith("data/")},"unreferenced storage")
    return result


def blocks(item):
    from .registry import convert_block
    path,start,length,kind,crc,transpose,dims=item
    checksum=0
    with path.open("rb") as f:
        f.seek(start)
        if transpose:
            import numpy as np
            data=f.read(length)
            require(len(data)==length and zlib.crc32(data)==crc,"torch matrix CRC mismatch")
            matrix=np.frombuffer(data,dtype="<u"+str(SIZES[kind])).reshape(dims,order="F")
            per=max(1,(4<<20)//(dims[1]*SIZES[kind]))
            for begin in range(0,dims[0],per):
                yield convert_block(matrix[begin:begin+per].tobytes(order="C"),kind)
            return
        while length:
            data=f.read(min(length,4<<20))
            require(data and len(data)%SIZES[kind]==0,"short torch storage read")
            checksum=zlib.crc32(data,checksum)
            length-=len(data)
            yield convert_block(data,kind)
    require(checksum==crc,"torch storage CRC mismatch")


def weight_map(path,files,*,with_size=False):
    index,total=shard_index(path)
    require(all(type(v) is str and SHARD.fullmatch(v)
            for v in index.values()) and set(index.values())==files and 1<=len(files)<=256,
            "invalid PyTorch weight map")
    require(files=={f"pytorch_model-{i:05d}-of-{len(files):05d}.bin" for i in range(1,len(files)+1)},
            "incomplete or noncanonical PyTorch shard set")
    return (index,total) if with_size else index


def inspect(root,languages,*,weights=None):
    require(not any(root.glob("*.py")) and not (root/"adapter_config.json").exists(),
            "remote code and unmerged adapters are unsupported")
    index=None
    if weights is None:
        files={p.name for p in root.iterdir() if p.suffix in (".bin",".pt")}
        require(files and not any(root.glob("*.safetensors*")), "mixed or empty torch source")
        if (root/INDEX).exists() or (root/INDEX).is_symlink():
            index,total=weight_map(root/INDEX,files,with_size=True)
        else:
            require(len(files)==1,"one .pt, pytorch_model.bin or a complete shard index required")
        paths={regfile(root/name) for name in files}
    else:
        # A standalone file is an explicit weight choice. The metadata folder
        # contributes no weights. Do not treat a member of a shard set as a model.
        require(not (weights.parent/INDEX).exists() and not (weights.parent/"adapter_config.json").exists(),
                "use the complete, merged checkpoint directory")
        paths={regfile(weights)}
    name=next(iter(paths)).name
    original=len(paths)==1 and OPENAI.fullmatch(name)
    require(original or index or name=="pytorch_model.bin","unrecognized torch checkpoint name")
    notices,legacy=[],{}
    metadata,spec,geom=read_metadata(root,languages,notices=notices,legacy=legacy)
    items={}
    for path in sorted(paths):
        tensors=archive(path,dimensions(geom,spec) if original else None)
        for key,value in tensors.items():
            require(key not in items and (index is None or index.get(key)==path.name),
                    "duplicate or misassigned torch tensor")
            items[key]=value
    require(index is None or items.keys()==index.keys(),"missing PyTorch shard contents")
    if index is not None:
        check_shard_size(total,items)
    check_tensors(items,geom,spec)
    return Import("openai-pt" if original else "hf-torch-zip",metadata,spec,geom,items,
                  dict(Counter(x[3] for x in items.values())),blocks,paths,tuple(notices),legacy_tokenizer=legacy)
