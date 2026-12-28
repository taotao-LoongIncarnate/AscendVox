"""Data-only MLX Whisper safetensors and NPZ. No MLX runtime or checkpoint code is loaded."""
from __future__ import annotations

import base64
from collections import Counter
from contextlib import ExitStack, contextmanager
import hashlib
import math
from pathlib import Path
import struct
from typing import NamedTuple

from .ggml import byte_alphabet
from .mlx_npz import Deflated
from .registry import (AUX, INDEX, LEX, MLX_FILES, MLX_NPZ, SHARD, SIDECARS, UNSUPPORTED, WEIGHTS, WEIGHT_SUFFIXES, Import,
                       check_tensors, convert_block, merge_pairs, normalize_metadata, numbered_shards, pieces, read_metadata,
                       read_hf_tokenizer, regfile, tensor_header, timing_heads)
from .shape import digest, identity, load, require
from .torch_zip import dimensions, openai_name


POSITIONS = "model.encoder.embed_positions.weight"
# Ordered language symbols from the pinned OpenAI tokenizers, excluding control tokens.
# Older English checkpoints retain <|iw|> in the position otherwise occupied by <|he|>.
LANGUAGES = {
    99: "61c1f215c763a0112094f815b72002c62e566eb1c84fd9ed4987bd7d8cddd78d",
    100: "877a6608129f43fad9645f5a975b1e42a1aa417aced0a4112945d1a7bf6081fe",
}
ENGLISH = "376a54a1645ccc4204752202776facad6b8caa1b6d2fc3d0f6de79aa7677b4b7"
# Complete token-ID maps AND ordered BPE splits -> tiktoken bytes. Large-v3
# stores EOT only in added_tokens. The older exports repeat it in the BPE map.
# tests/check_whisper_metadata.py reconstructs all three forms independently.
RANKS = {
    "5aab2cbe89c6f95c93689ddc74f6b3760f2936dba80c16fa61f2d68d0411b10c":
        (816730,"b34b360dbb493e781e479794586d661700670d65564001f23024971d1f2fa126"),
    "3331a1256437515552ac6066b075da53498a9d4839ced2c3c5acf73a3c9932fb":
        (835554,"306cd27f03c1a714eca7108e03d66b7dc042abe8c258b44c199a7ed9838dd930"),
    "8ec1e923a68011e471a90d7255e55d42597c4bdf0b45dd9a3e8a69e27370a0a9":
        (816730,"b34b360dbb493e781e479794586d661700670d65564001f23024971d1f2fa126"),
}


class Storage(NamedTuple):
    file: Path | Deflated
    start: int
    size: int
    dtype: str
    shape: tuple


class Tensor(NamedTuple):
    value: Storage | None
    operation: str
    affine: tuple | None
    shape: tuple


def quantizer(value):
    require(isinstance(value,dict) and set(value) in ({"group_size","bits"},{"group_size","bits","mode"})
            and value.get("mode","affine")=="affine", "expected an MLX affine quantizer")
    bits,group = value["bits"],value["group_size"]
    require(type(bits) is int and bits in (4,5,6,8) and type(group) is int and group in (32,64,128),
            "unsupported MLX bit width or group size")
    return dict(mode="affine",bits=bits,group_size=group)


def check_merges(tokens,merges):
    """Recover the next merge from lower tiktoken ranks, with a bounded work estimate."""
    require(sum(len(token)**2 for token in tokens)<=4<<20,"oversized MLX BPE table")
    for rank,pair in enumerate(merges,256):
        require(isinstance(pair,list) and len(pair)==2 and all(isinstance(x,str) and x for x in pair)
                and all(tokens.get(x,rank)<rank for x in pair) and tokens.get("".join(pair))==rank,
                f"MLX BPE rank mismatch at ID {rank}")
        # A token like abc can have two splits with precisely the same ID.
        # Merge the lowest earlier rank, keeping the leftmost match on ties.
        parts = list("".join(pair))
        while len(parts)>2:
            best,at = rank,None
            for i in range(len(parts)-1):
                previous = tokens.get(parts[i]+parts[i+1],rank)
                if previous<best:
                    best,at = previous,i
            require(at is not None,f"unreachable MLX BPE rank at ID {rank}")
            parts[at:at+2] = [parts[at]+parts[at+1]]
        require(parts==pair,f"MLX BPE split mismatch at ID {rank}")


def derive_ranks(tokens,merges,eos):
    """Prove each BPE split, then serialize the complete tiktoken byte table."""
    ordered = {i:k for k,i in tokens.items()}
    alphabet = byte_alphabet()
    require({ordered[i] for i in range(256)}==alphabet.keys(),"invalid MLX byte alphabet")
    check_merges(tokens,merges)
    expected = bytearray()
    for i in range(eos):
        text = ordered[i]
        require(len(text)<=1024 and bool(text)==(i!=50256) and all(c in alphabet for c in text),
                f"invalid MLX ByteLevel token at ID {i}")
        encoded = base64.b64encode(bytes(alphabet[c] for c in text)) or b"="
        expected.extend(encoded+b" "+str(i).encode("ascii")+b"\n")
    return len(expected),hashlib.sha256(expected).hexdigest()


def lexical_boundary(tokens,added,eos):
    """The first control ID is never a lexical rank, even if repeated in the BPE map."""
    eot="<|endoftext|>"
    require(added.get(eos)==eot and ((len(tokens)==eos and eot not in tokens)
            or (len(tokens)==eos+1 and tokens.get(eot)==eos)),
            "inconsistent MLX end-of-text boundary")


def vocabulary(tokenizer,spec,sidecar):
    """Match the tiktoken rank order to BPE, including the multilingual empty token."""
    eos = spec["eos"]
    multi = spec.get("multilingual",True)
    # EOT, SOT, language IDs, six decoder controls and the complete timestamp grid.
    count = spec["vocab"]-eos-2-6-1501
    require(eos==(50257 if multi else 50256) and count in ((99,100) if multi else (99,)),
            "unknown MLX Whisper token boundaries")
    tokens = tokenizer["model"]["vocab"]
    merges = merge_pairs(tokenizer["model"]["merges"])
    added = {row["id"]:row["content"] for row in tokenizer["added_tokens"]}
    lexical_boundary(tokens,added,eos)
    require(len(merges)==50000, "incomplete MLX BPE ranks")
    known = RANKS.get(identity([tokens,merges]))
    size,ranks = known or derive_ranks(tokens,merges,eos)
    if sidecar is not None:
        name = "multilingual.tiktoken" if multi else "gpt2.tiktoken"
        with regfile(sidecar).open("rb") as f:
            raw = f.read(size+1)
            require(sidecar.name==name and len(raw)==size and hashlib.sha256(raw).hexdigest()==ranks,
                    "MLX tiktoken ranks or bytes differ from HF metadata")
    languages = [added.get(i) for i in range(eos+2,eos+2+count)]
    signature = identity(languages)
    require(signature==LANGUAGES[count] or (not multi and signature==ENGLISH),
            "incompatible MLX language ID order")
    controls = ["<|translate|>","<|transcribe|>","<|startoflm|>","<|startofprev|>",
                "<|nospeech|>" if "<|nospeech|>" in added.values() else "<|nocaptions|>","<|notimestamps|>"]
    stamps = [f"<|{i//50}.{(i%50)*2:02d}|>" for i in range(1501)]
    layout = ["<|endoftext|>","<|startoftranscript|>",*languages,*controls,*stamps]
    require(all(added.get(eos+i)==text for i,text in enumerate(layout)),"incompatible MLX control token IDs")
    return ranks


def metadata(source,root,languages,notices,legacy=None):
    """The original export has OpenAI dimensions. MLX ASR ships the full HF metadata."""
    config = load(source/"config.json")
    require(isinstance(config,dict) and config.get("model_type")=="whisper","invalid MLX Whisper config")
    classic = "n_audio_ctx" in config
    tables = [p for p in source.iterdir() if p.suffix.lower()==".tiktoken"]
    quant = quantizer(config["quantization"]) if "quantization" in config else None
    if classic:
        require(root!=source,"MLX Whisper requires --metadata pointing to matching HF metadata")
        require(len(tables)==1,"expected one original MLX .tiktoken file")
        data,spec,geom = read_metadata(root,languages,notices=notices,legacy=legacy)
        dims = dimensions(geom,spec)
        require(set(config)==set(dims)|{"model_type"}|({"quantization"} if quant else set()) and
                all(type(config[k]) is int and config[k]==v for k,v in dims.items()),
                "MLX dimensions disagree with HF metadata")
    else:
        require(root==source and not tables,"use a self-contained MLX ASR directory")
        require(quant and quantizer(config.get("quantization_config"))==quant,
                "conflicting MLX quantization declarations")
        cfg = {k:v for k,v in config.items() if k not in ("quantization","quantization_config")}
        generation,proc = (load(source/k) for k in AUX[1:3])
        tok = read_hf_tokenizer(source,notices,legacy)
        data,spec,geom = normalize_metadata(source,languages,cfg,proc,tok,generation,notices=notices)
    require(spec["tied"],"MLX Whisper requires a tied output projection")
    ranks = vocabulary(data["tokenizer.json"],spec,tables[0] if classic else None)
    return classic,quant,data,spec,geom,ranks


def storage(file):
    header,start = tensor_header(file,mlx=True)
    result = {}
    for name,info in header.items():
        a,b = info["data_offsets"]
        result[name] = Storage(file,start+a,b-a,info["dtype"],tuple(info["shape"]))
    return result


def layout(source):
    """Only the declared local files may contribute tensors. Never follow an index outside this directory."""
    index = source/INDEX
    if not index.exists() and not index.is_symlink():
        files = {source/k for k in MLX_FILES if (source/k).exists() or (source/k).is_symlink()}
        require(len(files)==1,"expected one MLX weight file or a complete index, isolate mixed weights")
        return {regfile(files.pop())},None
    doc = load(regfile(index))
    require(isinstance(doc,dict) and set(doc)=={"metadata","weight_map"} and
            isinstance(doc["weight_map"],dict) and 0<len(doc["weight_map"])<=16384,"invalid MLX index")
    mapping = doc["weight_map"]
    require(all(0<len(k)<=256 and isinstance(v,str) and SHARD.fullmatch(v) and
                not v.lower().startswith("adapter_model") for k,v in mapping.items()),"unsafe MLX shard index")
    names = set(mapping.values())
    require(len(names)==len({n.lower() for n in names}) and len(names)<=256 and
            (names=={WEIGHTS} or WEIGHTS not in names),"ambiguous or oversized MLX shard set")
    numbered_shards(names)
    return {regfile(source/name) for name in names},doc


def index_check(doc,items,geom,spec):
    require(doc["weight_map"]=={name:item.file.name for name,item in items.items()},"inconsistent MLX index")
    meta = doc["metadata"]
    # The ASR exporter excludes the positional tables from its trainable count.
    total = sum(math.prod(shape) for name,shape in geom.tensors(spec["vocab"]).items()
                if not name.endswith(".embed_positions.weight"))
    require(isinstance(meta,dict) and set(meta)<={"total_size","total_parameters"} and
            type(meta.get("total_size")) is int and meta["total_size"]==sum(t.size for t in items.values())
            and type(meta.get("total_parameters",total)) is int and meta.get("total_parameters",total)==total,
            "inconsistent MLX index size or parameter count")


def tensors(files,doc,geom,spec):
    items = {}
    for file in sorted(files):
        for key,item in storage(file).items():
            require(key not in items and (doc is None or doc["weight_map"].get(key)==file.name),
                    "duplicate or misassigned MLX tensor: "+key[:128])
            items[key] = item
    if doc is not None:
        index_check(doc,items,geom,spec)
    return items


def alignment(item,data,geom,spec,notices):
    require(item is not None and item.dtype=="I64" and len(item.shape)==2 and item.shape[1]==2
            and item.shape[0]<=geom.decoder_layers*geom.decoder_attention_heads,"invalid MLX alignment head tensor")
    with item.file.open("rb") as f:
        f.seek(item.start)
        raw = f.read(item.size)
    require(len(raw)==item.size,"short MLX alignment read")
    heads = timing_heads(geom,[list(pair) for pair in struct.iter_unpack("<qq",raw)],
                         spec.get("multilingual",True),spec["vocab"],notices)
    generation = data["generation_config.json"]
    require(generation.get("alignment_heads",heads)==heads,"MLX and HF alignment heads differ")
    generation["alignment_heads"] = heads


def unpack(items,geom,spec,quant):
    expected = geom.tensors(spec["vocab"])
    params = {POSITIONS:Tensor(None,"sinusoids",None,expected[POSITIONS])}
    for name in sorted(items):
        if name.endswith((".scales",".biases")):
            continue
        value = items.pop(name)
        require(len(name)<=256 and ".mlp." not in name,"unexpected MLX parameter name")
        try:
            target = openai_name(name.replace(".mlp1.",".mlp.0.").replace(".mlp2.",".mlp.2."))
        except ValueError as error:
            raise ValueError("unknown MLX parameter: "+name) from error
        require(target in expected and target not in params,"unexpected or duplicate MLX tensor: "+name)
        shape = expected[target]
        if value.dtype=="U32":
            require(quant and len(shape)==2 and (target==LEX or ".layers." in target),
                    "unsupported packed MLX tensor: "+name)
            rows,cols = shape
            bits,group = quant["bits"],quant["group_size"]
            scale,bias = (items.pop(name[:-6]+suffix,None) for suffix in ("scales","biases"))
            require(cols%group==0 and value.shape==(rows,cols*bits//32) and
                    all(part and part.dtype=="F16" and part.shape==(rows,cols//group) for part in (scale,bias)),
                    "wrong packed MLX shape or affine tables: "+name)
            params[target] = Tensor(value,"affine",(bits,group,scale,bias),shape)
        else:
            conv = len(shape)==3
            original = (shape[0],shape[2],shape[1]) if conv else shape
            require(value.dtype=="F16" and value.shape==original,"wrong MLX floating tensor: "+name)
            params[target] = Tensor(value,"conv" if conv else "copy",None,shape)
    require(not items,"orphan MLX scales or biases")
    require(not quant or any(t.affine for t in params.values()),"MLX quantization declared without packed weights")
    check_tensors(params,geom,spec)
    return params


def read_half(src,part,count):
    import numpy as np
    if isinstance(part.file,Deflated):
        return np.frombuffer(src.read(2*count),dtype="<f2")
    return np.fromfile(src,"<f2",count)


def affine_tables(src,part,offset,count):
    import numpy as np
    src.seek(part.start+2*offset)
    values = read_half(src,part,count)
    require(len(values)==count and np.isfinite(values).all(),"non-finite or truncated MLX affine table")
    return values


@contextmanager
def streams(*parts):
    """At most three open files per matrix. A weight, its scales and its offsets can all live apart."""
    with ExitStack() as stack:
        handles = {p:stack.enter_context(p.open("rb")) for p in {s.file for s in parts}}
        yield tuple(handles[s.file] for s in parts)


def report(quant,params,*,sharded=False):
    """A signed scale multiplies unsigned codes. Count each output row's groups."""
    if quant is None:
        return None
    matrices = [params[k] for k in sorted(params) if params[k].affine]
    if not sharded:
        # Preserve historical single-file receipts. Shards have no global offset space.
        matrices.sort(key=lambda t:t.value.file.offset if isinstance(t.value.file,Deflated) else t.value.start)
    scales,biases = hashlib.sha256(),hashlib.sha256()
    groups = negative = 0
    for item in matrices:
        _,_,scale,bias = item.affine
        with streams(scale,bias) as (sf,bf):
            for off in range(0,scale.size//2,1<<19):
                count = min(1<<19,scale.size//2-off)
                values = affine_tables(sf,scale,off,count)
                require((values!=0).all(),"zero MLX affine scale")
                groups += count
                negative += int((values<0).sum())
                scales.update(values.tobytes())
                biases.update(affine_tables(bf,bias,off,count).tobytes())
    return dict(**quant,matrices=len(matrices),groups=groups,negative_scales=negative,
                scales_sha256=scales.hexdigest(),biases_sha256=biases.hexdigest())


def dequantize(raw,bits,group,scales,biases):
    """MLX affine rounds the FP16 product before the FP16 addition."""
    import numpy as np
    require(bits in (4,5,6,8) and group in (32,64,128) and
            8*len(raw)==bits*len(scales)*group and len(scales)==len(biases) and (scales!=0).all(),
            "invalid MLX affine block")
    packed = np.frombuffer(raw,dtype="u1")
    if bits==8:
        codes = packed
    elif bits==4:
        codes = np.stack((packed&15,packed>>4),axis=1)
    else:
        # A 5-byte or 3-byte block holds eight 5-bit or four 6-bit codes.
        # Each lane needs at most two adjacent bytes, including across uint32 boundaries.
        width = 8 if bits==5 else 4
        packed = packed.reshape(-1,width*bits//8)
        codes = np.empty((len(packed),width),dtype="u1")
        for lane in range(width):
            offset,shift = divmod(lane*bits,8)
            value = packed[:,offset]>>shift
            if shift+bits>8:
                value |= packed[:,offset+1]<<(8-shift)
            codes[:,lane] = value&((1<<bits)-1)
    codes = codes.reshape(-1,group)
    with np.errstate(over="ignore",invalid="ignore"):
        if bits<=5 and (1<<bits)<group:
            # Compute each possible FP16 result once per group. Unused codes may
            # overflow, so only validate the entries actually referenced by the file.
            table = scales[:,None]*np.arange(1<<bits,dtype="<f2")
            table += biases[:,None]
            values = table[np.arange(len(table))[:,None],codes]
        else:
            # The product of uint8 and FP16 is exact in FP32. Round before addition.
            values = np.multiply(codes,scales[:,None],dtype="<f4").astype("<f2")
            values += biases[:,None]
    require(np.isfinite(values).all(),"overflowing MLX dequantization")
    return values.tobytes()


def sinusoids(positions,width):
    """MLX omits this deterministic encoder buffer. The learned decoder table is always required."""
    import numpy as np
    half = width//2
    step = np.float32(-math.log(10000)/(half-1))
    inverse = np.exp((step*np.arange(half,dtype="<f4")).astype("<f8")).astype("<f4")
    for start in range(0,positions,128):
        phase = np.arange(start,min(start+128,positions),dtype="<f4")[:,None]*inverse
        phase = phase.astype("<f8")
        yield np.concatenate((np.sin(phase),np.cos(phase)),axis=1).astype("<f4").astype("<f2").tobytes()


def read_tensor(item):
    import numpy as np
    if item.operation=="sinusoids":
        yield from sinusoids(*item.shape)
    elif item.operation=="copy":
        yield from pieces(item.value)
    elif item.operation=="conv":
        # MLX [out,kernel,in] -> canonical [out,in,kernel].
        rows,cols,kernel = item.shape
        with item.value.file.open("rb") as f:
            f.seek(item.value.start)
            for start in range(0,rows,128):
                count = min(128,rows-start)*cols*kernel
                data = read_half(f,item.value,count)
                require(data.size==count,"truncated MLX convolution")
                yield convert_block(data.reshape(-1,kernel,cols).transpose(0,2,1).tobytes(),"F16")
    else:
        bits,group,scale,bias = item.affine
        block = (1<<18)//group
        with streams(item.value,scale,bias) as (f,sf,bf):
            for off in range(0,scale.size//2,block):
                count = min(block,scale.size//2-off)
                f.seek(item.value.start+off*group*bits//8)
                remaining = count*group*bits//8
                raw = f.read(remaining)
                require(len(raw)==remaining,"truncated packed MLX tensor")
                yield dequantize(raw,bits,group,affine_tables(sf,scale,off,count),affine_tables(bf,bias,off,count))


def inspect(path,root,languages):
    directory = path.is_dir()
    source = path if directory else regfile(path).parent
    files,doc = layout(source)
    require(directory or (path.name in MLX_FILES and files=={path}),"use a complete MLX directory for indexed weights")
    for folder in dict.fromkeys((source,root)):
        for entry in folder.iterdir():
            name = entry.name.lower()
            require(entry.suffix.lower() not in UNSUPPORTED and
                    (entry in files or entry.suffix.lower() not in WEIGHT_SUFFIXES|{".npz"})
                    and (not name.endswith(".index.json") or entry==source/INDEX)
                    and (name not in SIDECARS or name==entry.name)
                    and name not in {"adapter_config.json","vocabulary.json","vocabulary.txt"},
                    "mixed or unsupported files in MLX export")
            if root!=source:
                require((folder!=source or name not in SIDECARS or name=="config.json") and
                        (folder!=root or entry.suffix.lower()!=".tiktoken"),"conflicting local MLX metadata")
            if name in SIDECARS or entry.suffix.lower()==".tiktoken":
                regfile(entry)
    notices,legacy = [],{}
    classic,quant,data,spec,geom,ranks = metadata(source,root,languages,notices,legacy)
    npz = source/MLX_NPZ in files
    if npz:
        from . import mlx_npz
        require(classic and doc is None,"expected a standalone classic MLX Whisper archive")
        items = mlx_npz.archive(source/MLX_NPZ)
        methods = {"deflated" if isinstance(t.file,Deflated) else "stored" for t in items.values()}
    else:
        require(classic or doc is not None or files=={source/WEIGHTS},"expected MLX ASR model.safetensors")
        items = tensors(files,doc,geom,spec)
    hist = dict(Counter(t.dtype for t in items.values()))
    if classic or "alignment_heads" in items:
        alignment(items.pop("alignment_heads",None),data,geom,spec,notices)
    params = unpack(items,geom,spec,quant)
    sharded = len(files)>1
    details = dict(quantization=report(quant,params,sharded=sharded),source_config_sha256=digest(source/"config.json"),
                   metadata="external_hf" if classic else "bundled_hf",tiktoken_verified=classic,
                   ranks_sha256=ranks,generated_positions=POSITIONS,snapshot_dtype="F16",
                   runtime_precision_verified=False)
    if sharded:
        cross = sum(len({t.value.file,t.affine[2].file,t.affine[3].file})>1 for t in params.values() if t.affine)
        details["shards"] = dict(index_sha256=digest(source/INDEX),total_size=doc["metadata"]["total_size"],
                                 split_affine=cross,affine_digest_order="canonical_tensor_name")
    kind = "mlx-whisper-safetensors" if classic else "mlx-asr-safetensors"
    if npz:
        kind = "mlx-whisper-npz"
        details["npz"] = dict(npy_version="1.0",members=sum(hist.values()),
                              compression=next(iter(methods)) if len(methods)==1 else "mixed",crc32_verified=True)
    return Import(kind,
                  data,spec,geom,params,hist,read_tensor,files,tuple(notices),mlx=details,legacy_tokenizer=legacy)
