"""Data-only CTranslate2 WhisperSpec import into the normal local registry.

CT2 v6 serializes little-endian tensors, including fused self QKV and cross KV,
followed by aliases. The conversion keeps only file offsets and row scales in
memory. Integer weights are *dequantized*, not treated as native NPU operands.
"""
from collections import Counter
import hashlib
import math
import re
import struct
from typing import NamedTuple
from pathlib import Path

from .registry import (Import, LANG, SIZES, check_code, check_tensors, load_tokenizer, normalize_metadata,
                       pieces, regfile)
from .shape import Shape, decode, load, require

TYPES = ("F32", "I8", "I16", "I32", "F16", "BF16")
BYTES = dict(SIZES, I8=1, I16=2, I32=4)
PREAMBLE=struct.Struct("<IH12sII")


def preamble(raw):
    """The fixed CT2 WhisperSpec preamble ends before the first tensor descriptor."""
    require(len(raw)==PREAMBLE.size,"truncated CT2 preamble")
    version,length,name,revision,count=PREAMBLE.unpack(raw)
    require((version,length,name,revision)==(6,12,b"WhisperSpec\0",3),
            "expected CTranslate2 binary v6, WhisperSpec revision 3")
    require(0<count<=8192,"invalid CT2 variable count")
    return dict(version=version,specification="WhisperSpec",revision=revision,variables=count)


class Tensor(NamedTuple):
    file: Path
    offset: int
    dtype: str
    scale: tuple | None
    shape: tuple

    def rows(self, start, stop):
        require(len(self.shape) in (1, 2, 3) and 0 <= start < stop <= self.shape[0],
                "invalid fused CT2 tensor")
        step = BYTES[self.dtype] * math.prod(self.shape[1:])
        scale = self.scale
        if scale and self.dtype == "I8":
            scale = (scale[0] + 4*start, stop-start)
        return self._replace(offset=self.offset+step*start, scale=scale,
                             shape=(stop-start, *self.shape[1:]))


def table(path):
    """Read names and offsets only. No model code or CT2 installation required."""
    size = regfile(path).stat().st_size
    with path.open("rb") as f:
        def read(n):
            b = f.read(n)
            require(len(b) == n, "truncated CT2 model")
            return b

        def uint(n):
            return int.from_bytes(read(n), "little")

        def string():
            n = uint(2)
            require(1 < n <= 512, "invalid CT2 name length")
            raw = read(n)
            require(re.fullmatch(rb"[A-Za-z0-9_/]+\x00", raw), "invalid CT2 name")
            return raw[:-1].decode("ascii")

        count=preamble(read(PREAMBLE.size))["variables"]
        tensors = {}
        for _ in range(count):
            name, rank = string(), uint(1)
            require(name not in tensors and rank <= 3, "duplicate or invalid CT2 tensor: "+name)
            dims = tuple(uint(4) for _ in range(rank))
            index, length = uint(1), uint(4)
            require(all(0 < x <= 262144 for x in dims) and index < len(TYPES),
                    "invalid CT2 type or shape: "+name)
            dtype = TYPES[index]
            require(length == math.prod(dims)*BYTES[dtype] and f.tell()+length <= size,
                    "invalid CT2 tensor extent: "+name)
            tensors[name] = Tensor(path, f.tell(), dtype, None, dims)
            f.seek(length, 1)

        declared = set(tensors)
        for name, item in list(tensors.items()):
            if not item.shape or item.dtype not in ("I8","I16"):
                continue
            scale = tensors.pop(name+"_scale", None)
            expected = (item.shape[0],) if item.dtype == "I8" else ()
            require(name.endswith("/weight") and len(item.shape) >= 2 and
                    scale is not None and scale.dtype == "F32" and scale.shape == expected,
                    "invalid CT2 quantization: "+name)
            tensors[name] = item._replace(scale=(scale.offset, math.prod(scale.shape)))
        originals = set(tensors)
        count = uint(4)
        require(len(tensors)+count <= 8192, "invalid CT2 alias count")
        for _ in range(count):
            alias, source = string(), string()
            require(alias not in declared and source in originals and tensors[source].shape,
                    "invalid CT2 alias: "+alias)
            declared.add(alias)
            tensors[alias] = tensors[source]
        require(f.tell() == size, "trailing bytes in CT2 model")
    return tensors


def quantization_report(tensors, params):
    """Validate the stored denominators once per physical tensor, before QKV slicing."""
    physical = {t.offset:t for t in tensors.values() if t.scale is not None}
    result = {}
    for kind in ("I8", "I16"):
        packed = [t for t in physical.values() if t.dtype==kind]
        if not packed:
            continue
        checksum = hashlib.sha256()
        low, high, total = math.inf, 0., 0
        with packed[0].file.open("rb") as src:
            for item in sorted(packed,key=lambda t:t.scale[0]):
                off, count = item.scale
                require(count==(item.shape[0] if kind=="I8" else 1), "wrong CT2 scale count")
                src.seek(off)
                raw = src.read(4*count)
                require(len(raw)==4*count, "truncated CT2 scale table")
                for (value,) in struct.iter_unpack("<f",raw):
                    require(math.isfinite(value) and value>0, "nonpositive or invalid CT2 dequantization scale")
                    low, high = min(low,value), max(high,value)
                checksum.update(raw)
                total += count
        mapped = [t for t in params.values() if t.dtype==kind]
        result[kind] = dict(scope="output_row" if kind=="I8" else "source_tensor",
                            source_tensors=len(packed),scale_count=total,scales_sha256=checksum.hexdigest(),
                            minimum=low,maximum=high,mapped_tensors=len(mapped),
                            mapped_elements=sum(math.prod(t.shape) for t in mapped))
    return result


def read_tensor(item):
    """Yield contiguous FP16 in bounded chunks, including per-output-channel INT8."""
    if item.dtype in SIZES:
        yield from pieces((item.file, item.offset, math.prod(item.shape)*BYTES[item.dtype],
                           item.dtype, item.shape))
        return
    import numpy as np
    require(item.scale is not None and item.dtype in ("I8", "I16"), "unsupported CT2 precision")
    width = math.prod(item.shape[1:])
    chunk = max(1, (1 << 20) // width)
    dtype = "<i1" if item.dtype == "I8" else "<i2"
    with item.file.open("rb") as src:
        off, count = item.scale
        require(count==(item.shape[0] if item.dtype=="I8" else 1), "wrong CT2 scale count")
        src.seek(off)
        scales = np.fromfile(src, "<f4", count)
        require(len(scales) == count and np.isfinite(scales).all() and (scales > 0).all(),
                "nonpositive or invalid CT2 dequantization scale")
        src.seek(item.offset)
        for i in range(0, item.shape[0], chunk):
            n = min(chunk, item.shape[0]-i)
            raw = np.fromfile(src, dtype, n*width)
            require(raw.size == n*width, "short read of quantized CT2 weights")
            values = raw.reshape(n, width).astype("<f4")
            with np.errstate(over="ignore"):
                values /= scales[i:i+n, None] if item.dtype == "I8" else scales[0]
            require(np.isfinite(values).all() and np.max(np.abs(values)) <= 65504,
                    "overflowing CT2 weights")
            yield values.astype("<f2").tobytes()


def unpack(tensors):
    params = {}
    def take(name):
        require(name in tensors, "missing CT2 tensor: "+name)
        return tensors.pop(name)

    def scalar(name, kind, expected=None):
        item = take(name)
        require(item.dtype == kind and not item.shape, "invalid CT2 scalar: "+name)
        with item.file.open("rb") as f:
            f.seek(item.offset)
            value = int.from_bytes(f.read(BYTES[kind]), "little", signed=True)
        require(expected is None or value == expected, "incompatible CT2 configuration: "+name)
        return value

    def copy(source, target, norm=False):
        for attr, key in (("gamma","weight"),("beta","bias")) if norm else (
                ("weight","weight"),("bias","bias")):
            params[target+"."+key] = take(source+"/"+attr)

    def attention(source, target, cross=False):
        copy(source+"layer_norm", target+"_layer_norm", True)
        if cross:
            copy(source+"linear_0", target+".q_proj")
        copy(source+("linear_2" if cross else "linear_1"), target+".out_proj")
        projections = ("k", "v") if cross else ("q", "k", "v")
        for attr, shape in (("weight", (len(projections)*width, width)),
                            ("bias", (len(projections)*width,))):
            packed = take(source+("linear_1/" if cross else "linear_0/")+attr)
            require(packed.shape == shape, "bad fused CT2 attention shape: "+source)
            for i, letter in enumerate(projections):
                item = packed.rows(i*width, (i+1)*width)
                if letter == "k" and attr == "bias":
                    # The HF module has no K bias. Reject rather than drop any nonzero value.
                    require(item.dtype in SIZES, "invalid CT2 K bias")
                    with item.file.open("rb") as f:
                        f.seek(item.offset)
                        size = width*BYTES[item.dtype]
                        data = f.read(size)
                        require(len(data) == size and not any(data), "nonzero CT2 K bias")
                else:
                    params[f"{target}.{letter}_proj.{attr}"] = item

    for k, expected in {"activation":3, "pre_norm":1, "scale_embeddings":0,
                        "start_from_zero_embedding":0, "alibi":0, "scale_alibi":0,
                        "alibi_use_positive_positions":0}.items():
        if k in ("activation","pre_norm","scale_embeddings") or "decoder/"+k in tensors:
            scalar("decoder/"+k, "I8", expected)
    for k in ("decoder/alignment_layer","decoder/alignment_heads"):
        if k in tensors:
            scalar(k, "I16")
    embed = take("decoder/embeddings/weight")
    require(len(embed.shape) == 2, "bad CT2 token embedding")
    vocab, width = embed.shape
    params["model.decoder.embed_tokens.weight"] = embed
    projection = take("decoder/projection/weight")
    tied = projection == embed
    if not tied:
        params["proj_out.weight"] = projection
    copy("encoder/conv1", "model.encoder.conv1")
    copy("encoder/conv2", "model.encoder.conv2")
    conv = params["model.encoder.conv1.weight"]
    require(len(conv.shape)==3, "bad CT2 input convolution")
    cfg = dict(model_type="whisper", vocab_size=vocab, d_model=width, tie_word_embeddings=tied,
               num_mel_bins=conv.shape[1])
    for stack in ("encoder", "decoder"):
        positions = take(stack+"/position_encodings/encodings")
        require(len(positions.shape)==2, "bad CT2 positions")
        cfg["max_source_positions" if stack=="encoder" else "max_target_positions"] = positions.shape[0]
        cfg[stack+"_attention_heads"] = scalar(stack+"/num_heads", "I16")
        ids = {int(m[1]) for k in tensors if (m:=re.match(stack+r"/layer_(\d{1,2})/",k))}
        require(0 < len(ids) <= 64 and ids == set(range(len(ids))), "invalid CT2 "+stack+" layers")
        cfg[stack+"_layers"] = len(ids)
        dst = "model."+stack
        params[dst+".embed_positions.weight"] = positions
        copy(stack+"/layer_norm", dst+".layer_norm", True)
        for i in range(len(ids)):
            src, layer = f"{stack}/layer_{i}/", f"{dst}.layers.{i}."
            attention(src+"self_attention/", layer+"self_attn")
            if stack == "decoder":
                attention(src+"attention/", layer+"encoder_attn", True)
            copy(src+"ffn/linear_0", layer+"fc1")
            copy(src+"ffn/linear_1", layer+"fc2")
            copy(src+"ffn/layer_norm", layer+"final_layer_norm", True)
        fc = params[dst+".layers.0.fc1.bias"]
        require(len(fc.shape)==1, "invalid CT2 feed-forward bias")
        cfg[stack+"_ffn_dim"] = fc.shape[0]
    require(not tensors, "unrecognized CT2 parameters: "+str(sorted(tensors)[:3]))
    require(all(t.dtype in SIZES or t.scale is not None for t in params.values()),
            "CT2 tensors must be floating point or have explicit scales")
    Shape.parse(cfg)
    return cfg, params


def read_vocabulary(vocab_path, size):
    """CT2 stores one ID per line. The multilingual BPE has an empty entry at 50256."""
    require(vocab_path.stat().st_size <= 32 << 20, "CT2 vocabulary too large")
    if vocab_path.suffix==".json":
        vocabulary=load(vocab_path)
    else:
        # Keep other Unicode line separators inside the token, just like std::getline.
        vocabulary=vocab_path.read_text("utf8").removesuffix("\n").split("\n")
    require(isinstance(vocabulary,list) and len(vocabulary)==size and
            all(isinstance(word,str) and (word or (i==50256 and size>50257
                and vocabulary[50257]=="<|endoftext|>")) for i,word in enumerate(vocabulary))
            and len(set(vocabulary))==len(vocabulary), "invalid CT2 vocabulary")
    return vocabulary


def tokenizer_data(root, external=None):
    """Consume only the pinned file. A vocabulary cannot authenticate its BPE order."""
    path = root/"tokenizer.json"
    pin = None
    require(all(p==path for p in root.iterdir() if p.name.lower()=="tokenizer.json"),
            "ambiguous CT2 tokenizer.json name")
    if external is not None:
        require(not path.exists() and not path.is_symlink(), "cannot override an existing CT2 tokenizer.json")
        path, pin = external
    else:
        require(path.is_file(), "missing CT2 tokenizer.json, supply --ct2-tokenizer with --expect-tokenizer-sha256")
    with regfile(path).open("rb") as src:
        raw=src.read((32<<20)+1)
    require(0<len(raw)<=32<<20, "invalid CT2 tokenizer file size")
    digest=hashlib.sha256(raw).hexdigest()
    require(external is None or digest==pin, "original CT2 tokenizer SHA256 mismatch")
    data=decode(raw)
    require(isinstance(data,dict), "invalid CT2 tokenizer.json")
    return data,dict(tokenizer_origin="pinned_external" if external else "source",
                     tokenizer_sha256=digest,tokenizer_pin_verified=external is not None)


def read_metadata(root, languages, cfg, *, notices=None, tokdata=None):
    """Interpret CT2 sidecars against a geometry obtained from the selected binary."""
    conf = load(root/"config.json")
    check_code(conf)
    require(set(conf) <= {"lang_ids","alignment_heads","suppress_ids","suppress_ids_begin"},
            "unsupported CT2 configuration keys")
    files = [p for p in (root/"vocabulary.json", root/"vocabulary.txt") if p.exists()]
    require(len(files)==1, "provide exactly one CT2 vocabulary")
    vocab_path = regfile(files[0])
    vocabulary = read_vocabulary(vocab_path, cfg["vocab_size"])
    if tokdata is None:
        tokdata,_ = tokenizer_data(root)
    tokenizer = load_tokenizer(tokdata)
    tokens = tokenizer.get_vocab()
    n = len(tokens)
    if n < len(vocabulary):
        stamps = [f"<|{i//50}.{(i%50)*2:02d}|>" for i in range(1501)]
        require(vocabulary[n:] == stamps, "unrecognized CT2 vocabulary extension")
        tokenizer.add_tokens(stamps)
        import json
        tokdata = json.loads(tokenizer.to_str())
        tokens = tokenizer.get_vocab()
        tokenizer = None  # Recheck the actual serialized result after extending the vocabulary.
    require(tokens=={token:i for i,token in enumerate(vocabulary)},
            "CT2 vocabulary and tokenizer IDs differ")
    eos, sot = (tokens.get(k) for k in ("<|endoftext|>", "<|startoftranscript|>"))
    require(eos in (50256,50257) and sot == eos+1, "unknown CT2 Whisper tokenizer boundary")
    cfg = dict(cfg, eos_token_id=eos, decoder_start_token_id=sot, pad_token_id=eos)
    for name in ("suppress_ids","suppress_ids_begin"):
        require(conf.get(name) is None or isinstance(conf[name],list),"invalid CT2 "+name+" list")
    gen = dict(is_multilingual=eos==50257, suppress_tokens=conf.get("suppress_ids"),
               begin_suppress_tokens=conf.get("suppress_ids_begin"),
               alignment_heads=conf.get("alignment_heads"))
    ids = conf.get("lang_ids")
    if ids is None:
        ids=[]
    require(isinstance(ids,list) and all(type(i) is int and 0<=i<len(vocabulary) and
            LANG.fullmatch(vocabulary[i]) for i in ids) and len(ids)==len(set(ids)),
            "invalid CT2 language IDs")
    if ids and gen["is_multilingual"]:
        gen["lang_to_id"] = {vocabulary[i]:i for i in ids}
        if languages is None:
            languages = [LANG.fullmatch(vocabulary[i])[1] for i in ids]
        require(all(f"<|{code}|>" in gen["lang_to_id"] for code in languages),
                "language missing from CT2 config")
    pre = root/"preprocessor_config.json"
    proc = load(pre) if pre.exists() else dict(feature_size=cfg["num_mel_bins"],
        sampling_rate=16000, hop_length=160, n_fft=400, chunk_length=30)
    # Reuse the tokenizer constructed from this exact JSON. The shared validator
    # still compares every ID with the independently reconstructed vocabulary.
    return normalize_metadata(root,languages,cfg,proc,tokdata,gen,notices=notices,_tokenizer=tokenizer)


def inspect(root, languages, *, weights=None, external=None):
    path = root / "model.bin" if weights is None else weights
    require(path.name=="model.bin" and not any(root.glob("*.safetensors*")) and not any(root.glob("*.py"))
            and not any(root.glob("*.pt")) and set(root.glob("*.bin"))==({path} if path.parent==root else set())
            and not any((root/name).exists() for name in (
                "adapter_config.json","generation_config.json","pytorch_model.bin.index.json")),
            "mixed checkpoints or unsupported code in CT2 directory")
    tensors = table(path)
    cfg, params = unpack(tensors.copy())
    notices=[]
    tokdata, details = tokenizer_data(root,external)
    metadata,spec,geom = read_metadata(root,languages,cfg,notices=notices,tokdata=tokdata)
    check_tensors(params,geom,spec)
    hist = dict(Counter(t.dtype for t in params.values()))
    details.update(quantization=quantization_report(tensors,params),snapshot_dtype="F16",
                   runtime_precision_verified=False)
    return Import("ctranslate2-v6", metadata, spec, geom, params, hist, read_tensor, {path}, tuple(notices),
                  ct2=details)
