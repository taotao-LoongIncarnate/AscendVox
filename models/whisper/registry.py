"""Local Whisper registration. Never execute checkpoint code or unpickle weights."""
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import hashlib, math, os, re, tempfile, stat, shutil
from pathlib import Path
from core.paths import external_output
from . import legacy_tokenizer
from .shape import Shape, ABI, PROFILE_VERSION, require, load, decode, identity, digest, emit, canonical, native_blockers

WEIGHTS='model.safetensors'
INDEX=WEIGHTS+'.index.json'
MLX_NPZ='weights.npz'
MLX_FILES={WEIGHTS,'weights.safetensors',MLX_NPZ}
AUX=('config.json','generation_config.json','preprocessor_config.json','tokenizer.json')
SIZES={'F16':2,'F32':4,'BF16':2}
LEX='model.decoder.embed_tokens.weight'
LANG=re.compile(r'<\|([a-z]{2,3})\|>')
STAMP=re.compile(r'<\|(?:0|[1-9]|[12]\d|30)\.\d\d\|>')
SAFE_ID=re.compile(r'(?:lv3|wsp)-[0-9a-f]{64}')
SHARD=re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,159}\.safetensors')
WEIGHT_SUFFIXES={".bin",".safetensors",".pt",".ggml",".gguf"}
UNSUPPORTED={".py",".pyc",".pyd",".so",".dll",".pth",".ckpt",".pkl",".pickle",".onnx",".msgpack"}
SIDECARS={*AUX,*legacy_tokenizer.FILES,"processor_config.json","normalizer.json","vocabulary.json","vocabulary.txt"}
WATCHED=WEIGHT_SUFFIXES|UNSUPPORTED|{".json",".npz",".tiktoken"}
# Locked multilingual CT2 exports and Distil-Large-v2 omit the first merge.
# Report this only for the exact table. The source tokenizer must stay unchanged.
NO_SPACE_T=legacy_tokenizer.NO_SPACE_T


def regfile(p):
    require(p.is_file() and not p.is_symlink() and stat.S_ISREG(p.stat().st_mode),
            "expected a regular local file: "+p.name)
    return p

def check_code(c):
    require(isinstance(c,dict), "expected a JSON object")
    for k in ('auto_map','custom_pipelines','quantization','quantization_config','compression_config','trust_remote_code','peft_type',
              'adapter_config','adapter_type','_pre_quantization_dtype','quantization_method'):
        require(not c.get(k), "unsupported external code, adapter or quantization: "+k)

def bounded(i,n,field):
    require(type(i) is int and 0<=i<n, f"invalid {field} id")
    return i

def decoder_bos(cfg,gen,*,eos,sot,multilingual):
    """HF .en uses SOT as generation BOS but the GPT-2 tokenizer still uses EOT."""
    bos=cfg.get("bos_token_id",gen.get("bos_token_id",eos))
    permitted={eos}
    if not multilingual and (eos,sot)==(50256,50257):
        permitted.add(sot)
    require(type(bos) is int and bos in permitted and
            all(type(c.get("bos_token_id",bos)) is int and c.get("bos_token_id",bos)==bos
                for c in (cfg,gen)), "invalid bos_token_id")
    return bos

def read_hf_tokenizer(d,notices=None,legacy=None):
    path=d/"tokenizer.json"
    if path.exists() or path.is_symlink():
        return load(path)
    data,proof=legacy_tokenizer.rebuild(d)
    if legacy is not None:
        legacy.update(proof)
    if notices is not None:
        notices.append("rebuilt_legacy_whisper_tokenizer")
        if proof["added_token_policy"]=="standard_role_map":
            notices.append("legacy_added_tokens_from_complete_role_map")
    return data

_FEATURE_FIELDS={"feature_size","sampling_rate","hop_length","n_fft","chunk_length"}

def read_hf_processor(d,notices=None):
    """Read either HF layout. Keep the registered frontend in the original flat form."""
    path,flat=d/"processor_config.json",d/"preprocessor_config.json"
    if not path.exists() and not path.is_symlink():
        return load(flat)
    doc=load(path)
    check_code(doc)
    require(doc.get("processor_class")=="WhisperProcessor" and
            set(doc)<={"processor_class","feature_extractor"},"unsupported Whisper processor_config.json")
    if "feature_extractor" not in doc:
        return load(flat)
    proc=doc["feature_extractor"]
    check_code(proc)
    if flat.exists() or flat.is_symlink():
        old=load(flat)
        check_code(old)
        # Both must be complete. Validate one-sided optional fields downstream too.
        shared=old.keys() & proc.keys()
        require(_FEATURE_FIELDS<=shared and all(canonical(old[k])==canonical(proc[k]) for k in shared),
                "conflicting preprocessor_config.json and processor_config.json")
        proc={**old,**proc}
    require(proc.get("processor_class","WhisperProcessor")=="WhisperProcessor",
            "unexpected processor_class in Whisper feature extractor")
    if notices is not None:
        notices.append("whisper_processor_feature_extractor")
    return proc

def read_metadata(d,selected,*,notices=None,legacy=None):
    cfg,proc=load(d/"config.json"),read_hf_processor(d,notices)
    tokdata=read_hf_tokenizer(d,notices,legacy)
    gen=load(d/AUX[1]) if (d/AUX[1]).exists() else {}
    return normalize_metadata(d,selected,cfg,proc,tokdata,gen,notices=notices)

def timing_heads(geom,heads,multilingual,vocab,notices=None):
    """Normalize only the known stale Small.en teacher head table."""
    require(isinstance(heads,list) and 0<len(heads)<=geom.decoder_layers*geom.decoder_attention_heads
            and all(isinstance(x,list) and len(x)==2 and type(x[0]) is int and type(x[1]) is int
                    and x[0]>=0 and 0<=x[1]<geom.decoder_attention_heads for x in heads)
            and len({tuple(x) for x in heads})==len(heads),"invalid timing attention heads")
    if all(x[0]<geom.decoder_layers for x in heads):
        return heads
    # The official 12+4 checkpoint declares the exact 12+12 teacher table,
    # whose 19 layer indices are all outside the student's decoder.
    require(not multilingual and vocab==51864 and geom.family()=="small-decoder-4"
            and identity(heads)=="85c1ddf4959f408021eca0b85ce12f2b6d7e002fd2791aaa31f8c4c0d2fd3ce9",
            "invalid timing attention heads")
    if notices is not None:
        notices.append("small_en_teacher_heads_replaced_with_last_half_decoder_heads")
    return [[layer,head] for layer in range(geom.decoder_layers//2,geom.decoder_layers)
            for head in range(geom.decoder_attention_heads)]


def alignment_table(cfg,gen,geom,multilingual,vocab,notices=None):
    """Keep a fine-tune's model-level table when no generation table is supplied."""
    tables=[]
    for source in (cfg,gen):
        heads=source.get("alignment_heads")
        if heads is not None and heads!=[]:
            tables.append(heads)
    if not tables:
        return None
    require(len(tables)==1 or canonical(tables[0])==canonical(tables[1]),
            "conflicting alignment_heads in config.json and generation_config.json")
    return timing_heads(geom,tables[0],multilingual,vocab,notices)


def load_tokenizer(data):
    from tokenizers import Tokenizer
    try:
        return Tokenizer.from_str(canonical(data).decode())
    except Exception as error:
        # The extension raises a plain Exception for corrupt BPE data.
        raise ValueError("invalid local tokenizer.json, check vocabulary and BPE merges") from error


def merge_pairs(merges):
    # tokenizers accepts both space-joined strings and [left, right] pairs.
    return [m.split(" ") if isinstance(m,str) else m for m in merges]


def check_merge_file(path,merges):
    require(regfile(path).stat().st_size<=32<<20,"merges.txt too large")
    text=path.read_text("utf-8-sig").removesuffix("\n")
    lines=text.split("\n") if text else []
    if lines and lines[0]=="#version: 0.2":
        lines=lines[1:]
    require([s.split(" ") for s in lines]==merge_pairs(merges),
            "merges.txt and tokenizer.json disagree on BPE merge order or contents")


def normalize_metadata(d,selected,cfg,proc,tokdata,gen,*,notices=None,_tokenizer=None):
    """Apply one tokenizer, model and frontend contract to all source formats."""
    for obj in [cfg,proc,gen]: check_code(obj)
    geom=Shape.parse(cfg)
    n=cfg.get('vocab_size')
    require(type(n) is int and 51864<=n<=262144, 'invalid Whisper vocabulary size')
    tied=cfg.get('tie_word_embeddings',True)
    require(type(tied) is bool,'invalid tie_word_embeddings')
    # Only the processor properties used by the existing waveform path are persisted.
    pp=dict(feature_extractor_type="WhisperFeatureExtractor",feature_size=geom.num_mel_bins,
            sampling_rate=16000,hop_length=160,n_fft=400,chunk_length=30,
            n_samples=480000,nb_max_frames=geom.frames,padding_side="right",padding_value=0.0,
            return_attention_mask=False)
    for k,v in pp.items():
        if k=="return_attention_mask": continue
        require(proc.get(k,None if k in _FEATURE_FIELDS else v)==v,
                "preprocessor mismatch: "+k)
    require(not proc.get('dither') and not proc.get('do_normalize'),"unexpected preprocessing")
    require(isinstance(tokdata,dict) and isinstance(tokdata.get('model'),dict)
            and tokdata['model'].get('type')=='BPE' and isinstance(tokdata['model'].get('merges'),list)
            and isinstance(tokdata.get('decoder'),dict) and tokdata['decoder'].get('type')=='ByteLevel',
            "Whisper ByteLevel BPE tokenizer required")
    base=tokdata['model']['vocab']
    require(isinstance(base,dict) and all(type(i) is int for i in base.values()) and
            sorted(base.values())==list(range(len(base))),"non-contiguous BPE vocabulary")
    tokens=base.copy()
    special=set()
    added=set()
    for row in tokdata.get('added_tokens',[]):
        content=row["content"]
        i=bounded(row["id"],n,"added token")
        require(isinstance(content,str) and content and content not in added and type(row.get('special')) is bool,
                "duplicate/malformed added token")
        added.add(content)
        require(tokens.get(content,i)==i, "BPE token reassigned")
        tokens[content]=i
        if row['special']: special.add(i)
    require(len(tokens)==n and sorted(tokens.values())==list(range(n)), "tokenizer IDs do not match the projection")
    tk=load_tokenizer(tokdata) if _tokenizer is None else _tokenizer
    require(tk.get_vocab()==tokens and tk.get_vocab_size()==n,"tokenizer runtime vocabulary mismatch")
    def role(name):
        key="<|"+name+"|>"
        require(key in tokens and tokens[key] in special,"missing or non-special Whisper role: "+key)
        return tokens[key]
    eos=role("endoftext")
    sot=role("startoftranscript")
    no_time=role("notimestamps")
    start=role("startofprev")
    silence=[name for name in ("nospeech","nocaptions") if "<|"+name+"|>" in tokens]
    require(len(silence)==1,"expected one no-speech control token")
    silence_id=role(silence[0])
    # .en exports may retain language and task tokens in the tokenizer.
    # Prompt policy comes from generation metadata and the original GPT-2
    # boundary, never just the number of languages requested by the user.
    multilingual=gen.get("is_multilingual",cfg.get("is_multilingual",eos!=50256))
    require(type(multilingual) is bool and cfg.get("is_multilingual",multilingual) is multilingual,
            "inconsistent is_multilingual flags")
    require(multilingual or (not gen.get("lang_to_id") and not gen.get("task_to_id")),
            "English-only model has language or task mappings")
    if multilingual:
        task=role("transcribe")
        translate=role("translate")
    space=tokens.get("Ġ")
    require(type(space) is int and space not in special, "space token missing")
    time_ids={tokens.get("<|%d.%02d|>"%(i//50,(i%50)*2)) for i in range(1501)}
    require(None not in time_ids and len(time_ids)==1501,"invalid Whisper timestamps")
    lang_ids={m.group(1):i for k,i in tokens.items() if (m:=LANG.fullmatch(k)) and i in special}
    require(lang_ids or not multilingual, 'no special language tokens')
    for lang,i in (gen.get('lang_to_id') or {}).items():
        code=LANG.fullmatch(lang)
        require(code and type(i) is int and lang_ids.get(code.group(1))==i,"language prompt mismatch: "+lang[:60])
    for k,i in (gen.get('task_to_id') or {}).items():
        require(type(i) is int and {'transcribe':task,'translate':translate}.get(k)==i, "unexpected task mapping")
    available=sorted(lang_ids) if multilingual else ["en"]
    if selected is None: selected=available
    require(isinstance(selected,list) and selected and all(isinstance(l,str) and l in available for l in selected)
            and len(set(selected))==len(selected), "unsupported, duplicate or empty language selection")
    prompts=({l:[sot,lang_ids[l],task,no_time] for l in sorted(selected)} if multilingual
             else {"en":[sot,no_time]})
    bos=decoder_bos(cfg,gen,eos=eos,sot=sot,multilingual=multilingual)
    for c in (cfg,gen):
        for k,i in (('eos_token_id',eos),('decoder_start_token_id',sot),
                    ('no_timestamps_token_id',no_time),('prev_sot_token_id',start),
                    ('no_speech_token_id',silence_id)):
            if k in c:
                require(type(c[k]) is int and c[k]==i,"invalid "+k)
        if c.get("pad_token_id") is not None: bounded(c["pad_token_id"],n,"pad")
        forced=c.get('forced_decoder_ids') or []
        require(isinstance(forced,list), "invalid forced decoder prompt")
        seen=set()
        for pair in forced:
            require(isinstance(pair,list) and len(pair)==2 and type(pair[0]) is int and 1<=pair[0]<=3 and
                    pair[0] not in seen,"invalid forced prompt position")
            pos,i=pair
            seen.add(pos)
            if not multilingual:
                require(pos==1 and i==no_time,"unexpected English decoder prompt")
                continue
            require((pos==1 and (i is None or i in lang_ids.values())) or (pos==2 and i==task) or
                    (pos==3 and i==no_time), "forced prompt incompatible with transcription")
    for k in ['eos_token_id','decoder_start_token_id']: require(k in cfg,"missing "+k)
    if (d/'tokenizer_config.json').exists():
        meta=load(d/'tokenizer_config.json')
        check_code(meta)
        for k in ['bos_token','eos_token']:
            t=meta.get(k)
            if t is not None:
                require((t.get("content") if isinstance(t,dict) else t)=="<|endoftext|>","inconsistent tokenizer "+k)
        for k,v in (meta.get('added_tokens_decoder') or {}).items():
            require(k.isdecimal() and tokens.get(v.get('content'))==int(k),"tokenizer_config id mismatch")
    if (d/'added_tokens.json').exists():
        for k,v in load(d/'added_tokens.json').items():
            require(tokens.get(k)==v,"added_tokens.json mismatch")
    if (d/'vocab.json').exists():
        require(load(d/'vocab.json')==base,"vocab.json mismatch")
    if (d/'merges.txt').exists():
        check_merge_file(d/'merges.txt',tokdata['model']['merges'])
    def check_ids(name):
        a=gen.get(name,cfg.get(name)) or []
        require(isinstance(a,list), "invalid list "+name)
        return {bounded(i,n,name) for i in a}
    sup=check_ids('suppress_tokens')
    first=check_ids('begin_suppress_tokens')
    # Special controls and time stamps can never be transcribed. Ordinary extra BPE IDs can.
    locked_low=sorted(i for i in (special|time_ids) if i<eos)
    sup.update(locked_low)
    suppress=sorted(sup|((special | time_ids)-{eos}))
    alpha=sorted(set(range(eos+1,n))-set(suppress))
    require(eos not in suppress and len(set(suppress)|first|{eos,space}) < n,"impossible output mask")
    conf=dict(model_type="whisper",architectures=["WhisperForConditionalGeneration"],
              **asdict(geom),is_encoder_decoder=True,activation_function="gelu",scale_embedding=False,
              num_hidden_layers=geom.encoder_layers, vocab_size=n,tie_word_embeddings=tied,
              eos_token_id=eos,bos_token_id=bos,decoder_start_token_id=sot,
              pad_token_id=cfg.get('pad_token_id',eos), use_cache=True,torch_dtype="float16")
    # Canonical generation metadata must round-trip during registry verification.
    generation=dict(eos_token_id=eos,bos_token_id=bos,decoder_start_token_id=sot,pad_token_id=gen.get('pad_token_id',eos),
                    is_multilingual=multilingual,no_timestamps_token_id=no_time,prev_sot_token_id=start,return_timestamps=False,
                    suppress_tokens=sorted(sup), begin_suppress_tokens=sorted(first))
    if multilingual:
        generation.update(lang_to_id={'<|'+l+'|>':v for l,v in sorted(lang_ids.items())},
                          task_to_id={"transcribe":task,"translate":translate})
    heads=alignment_table(cfg,gen,geom,multilingual,n,notices)
    if heads is not None:
        generation['alignment_heads']=heads
    spec=dict(geometry=asdict(geom),vocab=n,tied=tied,prompts=prompts,space=space,
              eos=eos,first=sorted(first | {space,eos}), suppress=suppress,lexical_extensions=alpha)
    if locked_low: spec['special_below_eos']=locked_low
    if not multilingual: spec['multilingual']=False
    return dict(zip(AUX,(conf,generation,pp,tokdata))),spec,geom

def tensor_header(file,*,mlx=False,bnb=False,bnb8=False):
    size=file.stat().st_size
    with file.open('rb') as f:
        return read_tensor_header(f,size,mlx=mlx,bnb=bnb,bnb8=bnb8)

def read_tensor_header(stream,size,*,mlx=False,bnb=False,bnb8=False):
    """Validate the tensor directory against the complete file size, without reading any payload."""
    count=int.from_bytes(stream.read(8),'little')
    # MLX writes compact JSON headers without padding to the next 8-byte boundary.
    require(2<count<=16<<20 and (mlx or count%8==0) and 8+count<size,"invalid safetensors header")
    raw=stream.read(count)
    require(len(raw)==count,"truncated safetensors header")
    header=decode(raw)
    require(isinstance(header,dict),"invalid tensor table")
    meta=header.pop('__metadata__',{})
    require(sum(map(bool,(mlx,bnb,bnb8)))<=1,"conflicting safetensors layouts")
    if mlx:
        require(meta is None or meta=={"format":"mlx"},"expected MLX safetensors")
        sizes={"F16":2,"U32":4,"I64":8}
    else:
        require(isinstance(meta,dict) and meta.get('format','pt')=='pt' and
                all(isinstance(v,str) for v in meta.values()),"expected PyTorch safetensors")
        sizes=SIZES
        if bnb or bnb8:
            sizes={**SIZES,"U8":1}
            if bnb8:
                sizes["I8"]=1
    spans=[]
    for k,v in header.items():
        require(isinstance(v,dict) and set(v)=={'shape','dtype','data_offsets'} and
                isinstance(v["dtype"],str) and v['dtype'] in sizes,
                "unsupported tensor encoding: "+k)
        shape=v['shape']
        # A bitsandbytes linear matrix is stored as (rows * width / 2, 1)
        # bytes, with a vector of block scales. Original matrix dimensions
        # and every auxiliary count are checked again against the geometry.
        limit=262144
        if bnb and (v["dtype"]=="U8" or k.endswith(".absmax")):
            limit=(1<<24) if v["dtype"]=="U8" else (1<<19)
        if bnb8 and v["dtype"]=="U8":
            require(k.endswith(".weight_format") and shape==[],"invalid bitsandbytes INT8 format scalar: "+k)
        else:
            require(isinstance(shape,list) and 0<len(shape)<=4 and all(type(dim) is int and 0<dim<=limit for dim in shape),
                    "invalid tensor dimensions: "+k)
        bounds=v['data_offsets']
        require(isinstance(bounds,list) and len(bounds)==2 and all(type(x) is int for x in bounds),
                "invalid offsets: "+k)
        a,b=bounds
        require(0<=a<b and b-a==math.prod(shape)*sizes[v['dtype']], "invalid tensor span: "+k)
        spans.append((a,b,k))
    pos=0
    for a,b,k in sorted(spans):
        require(pos==a,"tensor overlap or gap: "+k)
        pos=b
    require(spans and pos+count+8==size,"truncated checkpoint or trailing data")
    return header,count+8

def shard_index(path):
    doc=load(regfile(path))
    require(isinstance(doc,dict) and isinstance(doc.get("weight_map"),dict) and doc["weight_map"],
            "expected a nonempty shard index weight_map")
    meta=doc.get("metadata")
    require(meta is None or isinstance(meta,dict),"invalid shard index metadata")
    if meta and "total_size" in meta:
        require(type(meta["total_size"]) is int and meta["total_size"]>0,"invalid shard index total_size")
    return doc["weight_map"],(meta or {}).get("total_size")

def check_shard_size(total,parts):
    if total is None:
        return
    # A PyTorch archive may store the tied projection only once. Some exporters
    # count that tensor twice while others count each physical storage once.
    physical=sum({(row[0],row[1]):row[2] for row in parts.values()}.values())
    logical=sum(row[2] for row in parts.values())
    require(total in (physical,logical),"shard index total_size does not match tensor bytes")

def numbered_shards(names):
    # The five-digit HF convention carries an additional completeness claim.
    # Preserve arbitrary safe filenames and independently numbered groups.
    groups={}
    for name in names:
        match=re.fullmatch(r"(.+)-([0-9]{5})-of-([0-9]{5})\.safetensors",name)
        if match:
            prefix,part,count=match.groups()
            groups.setdefault(prefix,[]).append((int(part),int(count)))
    for group in groups.values():
        n=len(group)
        require(sorted(group)==[(i,n) for i in range(1,n+1)],"incomplete or inconsistent numbered safetensors shards")

def safetensor_table(d,*,weights=None,bnb=False,bnb8=False):
    require(not any((d/x).exists() for x in ('adapter_config.json','adapter_model.bin','adapter_model.safetensors',
             'pytorch_model.bin','pytorch_model.bin.index.json')), "use a clean merged safetensors export without adapters/pickle")
    require(not any(d.glob("*.py")), "remote modeling code is not accepted")
    files={p.name for p in d.glob('*.safetensors')}
    if weights is not None:
        require(not (d/INDEX).exists() and files==({weights.name} if weights.parent==d else set()),
                "expected only the selected safetensors file and its metadata")
        files={weights.name}
        names=None
    elif (d/INDEX).exists() or (d/INDEX).is_symlink():
        names,total=shard_index(d/INDEX)
        require(all(isinstance(x,str) and SHARD.fullmatch(x) for x in names.values()),
                "unsafe sharded checkpoint")
        require(files==set(names.values()) and WEIGHTS not in files and len(files)<=256, "unreferenced or missing shard")
        if bnb or bnb8:
            require(len(names)<=16384 and len({f.lower() for f in files})==len(files),
                    "oversized or ambiguous bitsandbytes index")
        numbered_shards(files)
    else:
        require(files=={WEIGHTS}, "provide model.safetensors or one complete safetensors index")
        names=None
    mapping={}
    hist=Counter()
    for name in sorted(files):
        path=regfile(weights if weights is not None else d/name)
        header,start=tensor_header(path,bnb=bnb,bnb8=bnb8)
        if bnb or bnb8:
            require(len(mapping)+len(header)<=16384 and all(0<len(k)<=256 for k in header),
                    "oversized bitsandbytes tensor inventory")
        for key,val in header.items():
            require(key not in mapping and (names is None or names.get(key)==name),"duplicate or misassigned tensor "+key)
            a,b=val['data_offsets']
            mapping[key]=(path,start+a,b-a,val['dtype'],tuple(val['shape']))
            hist[val['dtype']]+=1
    if names is not None:
        require(names.keys()==mapping.keys(), "incomplete shard index")
        check_shard_size(total,mapping)
    return mapping,dict(hist)


def inventory(d,geom,spec,*,weights=None):
    mapping,hist=safetensor_table(d,weights=weights)
    check_tensors(mapping,geom,spec)
    return mapping,hist

def check_tensors(mapping,geom,spec):
    expected=geom.tensors(spec['vocab'],spec['tied'])
    if spec['tied'] and 'proj_out.weight' in mapping:
        expected['proj_out.weight']=expected[LEX]
    require(expected.keys()==mapping.keys(), "wrong tensor set, missing %s extra %s"%
            (sorted(expected.keys()-mapping.keys())[:3],sorted(mapping.keys()-expected.keys())[:3]))
    for k,dims in expected.items():
        require(dims==mapping[k][-1],"wrong shape "+k)

def convert_block(raw,kind):
    """Convert an aligned flat block to canonical finite little-endian FP16."""
    import numpy as np
    if kind=='F16':
        require(not ((np.frombuffer(raw,dtype='<u2')&0x7c00)==0x7c00).any(),"non-finite FP16 weights")
        return raw
    if kind=='BF16':
        a=(np.frombuffer(raw,dtype='<u2').astype('<u4')<<16).view('<f4')
    else:
        require(kind=='F32',"unknown floating-point storage")
        a=np.frombuffer(raw,dtype='<f4')
    require(np.isfinite(a).all() and np.max(np.abs(a))<=65504,"non-finite or overflowing FP16 weights")
    return a.astype('<f2').tobytes()

def pieces(item):
    p,start,length,kind,shape=item
    with p.open('rb') as f:
        f.seek(start)
        while length:
            raw=f.read(min(length,4<<20))
            require(raw and len(raw)%SIZES[kind]==0,"short tensor read")
            length-=len(raw)
            yield convert_block(raw,kind)

def writer(dst,mapping,spec,reader=pieces):
    """Stream the canonical FP16 checkpoint. A null destination computes only its digest."""
    head={'__metadata__':{'format':'pt'}}
    count=0
    for k in sorted(mapping):
        if k=="proj_out.weight" and spec['tied']: continue
        shape=mapping[k][-1]
        end=count+2*math.prod(shape)
        head[k]=dict(dtype="F16",shape=list(shape),data_offsets=[count,end])
        count=end
    raw=canonical(head)
    raw+=b" "*(-len(raw)%8)
    h=hashlib.sha256()
    compare_projection=spec['tied'] and 'proj_out.weight' in mapping
    embed=hashlib.sha256() if compare_projection else None
    written=0
    with (dst.open('xb') if dst is not None else nullcontext()) as out:
        def send(data):
            nonlocal written
            h.update(data)
            written+=len(data)
            if out is not None:
                require(out.write(data)==len(data),"short checkpoint write")
        send(len(raw).to_bytes(8,"little")+raw)
        for k in sorted(mapping):
            if k=='proj_out.weight' and spec['tied']: continue
            start=written
            for b in reader(mapping[k]):
                if k==LEX and embed is not None: embed.update(b)
                send(b)
            require(written-start==2*math.prod(mapping[k][-1]),"output tensor size mismatch: "+k)
        require(written==8+len(raw)+count and (out is None or out.tell()==written),
                "output checkpoint size mismatch")
    if compare_projection:
        projection=hashlib.sha256()
        for b in reader(mapping['proj_out.weight']): projection.update(b)
        require(embed.digest()==projection.digest(),"tied embedding and projection weights differ")
    return h.hexdigest()

def describe(spec,geom,pins):
    schema=geom.tensors(spec['vocab'],spec['tied'])
    r=dict(format=PROFILE_VERSION,files=pins,spec=spec,tensor_schema_sha256=identity(schema),
           tensor_count=len(schema),elements=sum(math.prod(v) for v in schema.values()))
    # Keep the byte identity of previously imported Large-v3 registrations.
    prefix='lv3-' if geom==ABI and spec.get("multilingual",True) else 'wsp-'
    r['model_id']=prefix+identity(r)
    return r


def metadata_summary(metadata,geometry,notices=()):
    heads=metadata['generation_config.json'].get("alignment_heads")
    fallback=(geometry.decoder_layers+1)//2*geometry.decoder_attention_heads
    merges=metadata["tokenizer.json"]["model"]["merges"]
    table=identity(merge_pairs(merges))
    warnings=list(notices)
    if table==NO_SPACE_T:
        warnings.append("source_bpe_without_leading_space_t_merge_preserved")
    return dict(warnings=warnings,bpe_merge_count=len(merges),bpe_merges_sha256=table,
                alignment_head_count=len(heads) if heads else fallback,
                alignment_policy="normalized_table" if heads else "last_half_decoder")


@dataclass
class Import:
    format: str
    metadata: dict
    spec: dict
    geometry: Shape
    parts: dict
    dtypes: dict
    read: object
    sources: set
    notices: tuple = ()
    ct2: dict | None = None
    mlx: dict | None = None
    openai_pt: dict | None = None
    metadata_guard: tuple | None = None
    legacy_tokenizer: dict | None = None
    bitsandbytes: dict | None = None

    def summary(self):
        why=native_blockers(self.spec,self.geometry)
        return dict(source_format=self.format,source_dtypes=self.dtypes,files=len(self.sources),
                    **({"ct2":self.ct2} if self.ct2 is not None else {}),
                    **({"mlx":self.mlx} if self.mlx is not None else {}),
                    **({"bitsandbytes":self.bitsandbytes} if self.bitsandbytes is not None else {}),
                    **({"openai_pt":self.openai_pt} if self.openai_pt is not None else {}),
                    **({"legacy_tokenizer":self.legacy_tokenizer} if self.legacy_tokenizer else {}),
                    **metadata_summary(self.metadata,self.geometry,self.notices),
                    geometry_family=self.geometry.family(),multilingual=self.spec.get("multilingual",True),
                    languages=sorted(self.spec["prompts"]),recommended="eager" if why else "direct",
                    weight_transform="dequantize_to_fp16" if {"I8","I16","U8","U32","Q4_0","Q4_1","Q5_0","Q5_1","Q8_0"}.intersection(self.dtypes)
                                     else "round_to_fp16" if {"F32","BF16"}.intersection(self.dtypes)
                                     else "native_fp16")


def _safetensors(root,languages,weights=None):
    cfg=load(root/"config.json")
    quant=cfg.get("quantization_config") if isinstance(cfg,dict) else None
    if isinstance(quant,dict) and quant.get("quant_method")=="bitsandbytes":
        from . import bnb_weights
        return bnb_weights.inspect(root,cfg,languages,weights=weights)
    if isinstance(cfg,dict) and ("n_audio_ctx" in cfg or cfg.get("quantization") is not None):
        from . import mlx_weights
        return mlx_weights.inspect(weights or root,root,languages)
    notices,legacy=[],{}
    metadata,spec,geom=read_metadata(root,languages,notices=notices,legacy=legacy)
    parts,hist=inventory(root,geom,spec,weights=weights)
    return Import("hf-safetensors",metadata,spec,geom,parts,hist,pieces,{p for p,*_ in parts.values()},tuple(notices),
                  legacy_tokenizer=legacy)


def _metadata_directory(folder):
    root=Path(folder).expanduser()
    require(root.is_dir() and not root.is_symlink(),"--metadata requires a local directory without a terminal link")
    return root.resolve(strict=True)


def metadata_source(path):
    """Allow a directory with external metadata only for an explicit classic MLX export."""
    path=Path(path).expanduser()
    return path.is_file() or (path.is_dir() and not path.is_symlink() and not SAFE_ID.fullmatch(path.name) and
            not (path/"model.json").is_file() and (path/"config.json").is_file() and
            any((path/k).is_file() for k in MLX_FILES|{INDEX}) and any(path.glob("*.tiktoken")))


def _cached_openai(file,languages):
    """Pair one known archive with a complete, independently pinned local metadata export."""
    from . import sources, torch_zip
    original=_stamp(file)
    archive=sources.identify_openai_pt(file)
    source=sources.plan(archive["metadata_repo"],archive["metadata_revision"],metadata_only=True)
    root=sources.cache_path(source)
    require(root.is_dir() and root.resolve(strict=True)==root,
            f"missing pinned metadata for OpenAI {archive['checkpoint']}, "
            "use fetch --for-openai-pt FILE with --from-hub-cache PATH or --download, or supply matching --metadata")
    before=_paired_stamp(root)
    sources.verify_directory(root,source)
    imp=torch_zip.inspect(root,languages,weights=file)
    require(original==_stamp(regfile(file)) and before==_paired_stamp(root),
            "archive or paired metadata changed during inspection")
    imp.openai_pt=dict(archive,metadata_source="pinned_cache",metadata_verified=True)
    imp.metadata_guard=(root,before)
    return imp


def _single_file(file,root,languages,external,*,automatic=False):
    """Keep the caller's exact weight file, even when metadata lives elsewhere."""
    from . import ct2, ggml, torch_zip
    require(not file.name.endswith(".index.json") and not re.search(r"-[0-9]+-of-[0-9]+\.",file.name),
            "a shard or index is not a standalone model, pass the complete checkpoint directory")
    require(file.suffix in WEIGHT_SUFFIXES or file.name==MLX_NPZ,
            "expected a local Whisper weight file, use --metadata for its matching metadata directory")
    mlx=file.name in MLX_FILES and any(file.parent.glob("*.tiktoken"))
    require(file.name!=MLX_NPZ or mlx,"pair MLX weights.npz with its config.json, original .tiktoken and --metadata")
    for folder in dict.fromkeys((file.parent,root)):
        for entry in sorted(folder.iterdir()):
            name=entry.name.lower()
            if entry!=file and (name in SIDECARS or entry.suffix.lower() in WATCHED):
                automatic=False
            require(name not in {"adapter_config.json","adapter_model.bin","adapter_model.safetensors"},
                    "LoRA adapter detected, use merge-adapter with a verified registered base")
            require(not name.endswith(".index.json"),"shard index present, pass the complete checkpoint directory")
            require(entry.suffix.lower() not in UNSUPPORTED, "unsupported code or checkpoint in file or metadata directory")
            require(entry==file or (entry.suffix.lower() not in WEIGHT_SUFFIXES and name!=MLX_NPZ),
                    "mixed weights, isolate the selected file and keep separate metadata free of weights")
            if folder!=root and mlx and name=="config.json":
                regfile(entry)
            elif folder!=root:
                require(name not in SIDECARS,"conflicting local metadata, choose one metadata directory")
            elif name in SIDECARS:
                regfile(entry)
    is_ggml=ggml.is_ggml(file)
    require(not is_ggml or file.suffix in (".bin",".ggml"),"GGML content requires a .bin or .ggml file")
    require(is_ggml or file.suffix not in (".ggml",".gguf"),"invalid or unsupported GGML file")
    is_ct2=file.name=="model.bin" and not is_ggml
    require(external is None or is_ct2, "--ct2-tokenizer requires a CT2 model.bin")
    require(is_ct2 or is_ggml or mlx or SHARD.fullmatch(file.name) or torch_zip.OPENAI.fullmatch(file.name)
            or file.name=="pytorch_model.bin","unknown checkpoint name, expected a complete Whisper export")
    if automatic and torch_zip.OPENAI.fullmatch(file.name):
        return _cached_openai(file,languages)
    missing=[] if (root/"config.json").is_file() else ["config.json"]
    if not is_ct2 and not any((root/k).is_file() for k in ("preprocessor_config.json","processor_config.json")):
        missing.append("preprocessor_config.json or processor_config.json")
    if not is_ct2 and not (root/"tokenizer.json").is_file() and not any((root/k).exists() for k in legacy_tokenizer.FILES):
        missing.append("tokenizer.json")
    kind="CT2" if is_ct2 else "HF"
    require(not missing,"missing "+kind+" files: "+", ".join(missing)+" (supply matching --metadata)")
    if is_ct2:
        return ct2.inspect(root,languages,weights=file,external=external)
    require(not any((root/name).exists() for name in ("vocabulary.txt","vocabulary.json")),
            "expected HF metadata, found a CT2 vocabulary")
    if mlx:
        from . import mlx_weights
        return mlx_weights.inspect(file,root,languages)
    if file.suffix==".safetensors":
        return _safetensors(root,languages,file)
    return (ggml if is_ggml else torch_zip).inspect(root,languages,weights=file)


def _ct2_pin(tokenizer,pin):
    if tokenizer is None and pin is None:
        return None
    require(tokenizer is not None and isinstance(pin,str) and re.fullmatch("[a-f0-9]{64}",pin),
            "supply --ct2-tokenizer and the trusted --expect-tokenizer-sha256 together")
    path=Path(tokenizer).expanduser()
    require(path.name=="tokenizer.json", "supply the original tokenizer.json for this CT2 export")
    return regfile(path).resolve(strict=True),pin


def plan_import(source,languages=None,*,metadata_root=None,ct2_tokenizer=None,expected_tokenizer_sha256=None):
    external=_ct2_pin(ct2_tokenizer,expected_tokenizer_sha256)
    source=Path(source).expanduser()
    if source.is_file():
        file=regfile(source).resolve(strict=True)
        root=_metadata_directory(metadata_root) if metadata_root is not None else file.parent
        return _single_file(file,root,languages,external,automatic=metadata_root is None)
    if metadata_root is not None:
        require(external is None and metadata_source(source),
                "--metadata is for standalone weights or a classic MLX Whisper directory")
        from . import mlx_weights
        return mlx_weights.inspect(source.resolve(strict=True),_metadata_directory(metadata_root),languages)
    source=source.resolve(strict=True)
    require(source.is_dir(),"expected a local Whisper model directory")
    require(not (source/"adapter_config.json").exists(),
            "LoRA adapter detected, use merge-adapter with a verified registered base")
    entries=list(source.iterdir())
    require(not any(p.suffix.lower() in UNSUPPORTED for p in entries),
            "unsupported code or checkpoint in model directory")
    require(not any(p.name.lower()==MLX_NPZ for p in entries),
            "isolate MLX weights.npz with config.json and .tiktoken, then supply --metadata")
    if (source/"config.json").is_file() and not any(p.suffix.lower() in WEIGHT_SUFFIXES for p in entries):
        raise ValueError("metadata only, supply complete local weights or fetch without --metadata-only")
    binaries=[p for p in entries if p.suffix.lower() in (".bin",".ggml",".gguf")]
    if external is not None:
        require([p for p in entries if p.suffix.lower() in WEIGHT_SUFFIXES]==[source/"model.bin"],
                "--ct2-tokenizer requires a single CT2 model.bin")
    if len(binaries)==1:
        from . import ggml
        if ggml.is_ggml(binaries[0]):
            require(external is None,"--ct2-tokenizer cannot be used with GGML")
            require(not any(source.glob("*.safetensors*")) and not any(source.glob("*.pt"))
                    and not (source/"pytorch_model.bin.index.json").exists(),"mixed GGML checkpoint")
            return ggml.inspect(source,languages,weights=binaries[0])
    require(not any(p.suffix.lower() in (".ggml",".gguf") for p in binaries),
            "expected a single, complete GGML checkpoint")
    if (source/"model.bin").exists():
        from .ct2 import inspect
        return inspect(source,languages,external=external)
    if any(source.glob("*.pt")) or any(source.glob("*.bin")) or (source/"pytorch_model.bin.index.json").exists():
        from .torch_zip import inspect
        return inspect(source,languages)
    return _safetensors(source,languages)

def probe(source,languages=None,*,metadata_root=None,ct2_tokenizer=None,expected_tokenizer_sha256=None):
    """Inspect headers and tokenizer without publishing a snapshot or opening a device."""
    imp=plan_import(source,languages,metadata_root=metadata_root,ct2_tokenizer=ct2_tokenizer,
                    expected_tokenizer_sha256=expected_tokenizer_sha256)
    spec,g=imp.spec,imp.geometry
    schema=g.tensors(spec["vocab"],spec["tied"])
    return dict(**imp.summary(),geometry=asdict(g),vocab_size=spec["vocab"],
                projection_tied=spec["tied"],tensor_count=len(schema),
                fp16_parameter_bytes=2*sum(map(math.prod,schema.values())),
                source_weight_bytes=sum(p.stat().st_size for p in imp.sources),
                native_blockers=native_blockers(spec,g),target_device="910B3",
                check="structure_only",weights_verified=False,device_verified=False)

def _stamp(path):
    s=path.stat()
    return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns

def _paired_stamp(root):
    require(root.resolve(strict=True)==root,"paired metadata changed path")
    return _stamp(root),source_stamp(root)

def source_stamp(source,metadata_root=None):
    if source.is_file():
        meta=_metadata_directory(metadata_root) if metadata_root is not None else source.parent
        return (_stamp(regfile(source)),source_stamp(meta),
                source_stamp(source.parent) if meta!=source.parent else None)
    if metadata_root is not None:
        return source_stamp(source),source_stamp(_metadata_directory(metadata_root))
    result={}
    for p in source.iterdir():
        if p.suffix.lower() in WATCHED or p.name.lower() in SIDECARS:
            result[p.name]=_stamp(regfile(p))
    return result

def _prepare(source,registry,languages,metadata_root,expected_id,ct2_tokenizer,expected_tokenizer_sha256):
    require(expected_id is None or (isinstance(expected_id,str) and SAFE_ID.fullmatch(expected_id)),
            "expected a complete registered model ID")
    source=Path(source).expanduser()
    if source.is_file(): regfile(source)
    require(metadata_root is None or metadata_source(source),
            "use --metadata with standalone weights or a classic MLX Whisper directory")
    source=source.resolve(strict=True)
    if registry is not None:
        registry=external_output(registry)
        require(not registry.is_relative_to(source),"keep registry outside the input model")
    if metadata_root is not None:
        metadata_root=_metadata_directory(metadata_root)
        require(registry is None or not registry.is_relative_to(metadata_root),
                "keep registry separate from the paired metadata")
    external=_ct2_pin(ct2_tokenizer,expected_tokenizer_sha256)
    def stamp():
        info=source_stamp(source,metadata_root)
        if external is None:
            return info
        # The external directory may be a separate model. Bind just the one selected file.
        return info,_stamp(regfile(external[0]))
    before=stamp()
    imp=plan_import(source,languages,metadata_root=metadata_root,ct2_tokenizer=external[0] if external else None,
                    expected_tokenizer_sha256=expected_tokenizer_sha256)
    if imp.metadata_guard is not None:
        paired,initial=imp.metadata_guard
        require(registry is None or not registry.is_relative_to(paired),"keep registry outside paired metadata")
        return imp,registry,lambda: before==stamp() and initial==_paired_stamp(paired)
    return imp,registry,lambda: before==stamp()

def register(source,registry,languages=None,expected=None,*,metadata_root=None,expected_id=None,
             ct2_tokenizer=None,expected_tokenizer_sha256=None):
    require(registry is not None,"register requires a registry")
    prepared=_prepare(source,registry,languages,metadata_root,expected_id,ct2_tokenizer,expected_tokenizer_sha256)
    return _publish(*prepared,expected,expected_id=expected_id)

def _source_pin(imp,expected):
    if imp.openai_pt is not None:
        pin=imp.openai_pt["archive_sha256"]
        require(expected is None or (isinstance(expected,str) and expected==pin),
                "original weights SHA256 mismatch (OpenAI .pt)")
        return pin
    if expected is not None:
        paths=imp.sources
        require(len(paths)==1 and isinstance(expected,str) and re.fullmatch('[a-f0-9]{64}',expected)
                and digest(next(iter(paths)))==expected,
                "original weights SHA256 mismatch (single-file only)")
    return expected

def _receipt(summary,target,card,expected):
    return dict(model_id=card["model_id"],root=str(target) if target is not None else None,
                **summary,tensors=card["tensor_count"],weights_sha256=card["files"][WEIGHTS],
                verified_source_sha256=expected)

MISMATCH="different model requested, verify weights, metadata and language selection"

def _replay(imp,target,expected_id,inputs_unchanged):
    """An explicit target must exist and survive independent verification throughout the replay."""
    if target is not None:
        require(target.is_symlink() or target.exists(),"required registration is missing")
        before=_registration_stamp(target,expected_id)
        current,_=verify(target,expected_id)
    pins={k:hashlib.sha256(canonical(v)+b"\n").hexdigest() for k,v in imp.metadata.items()}
    if target is not None:
        pins[WEIGHTS]=current["files"][WEIGHTS]
        require(describe(imp.spec,imp.geometry,pins)["model_id"]==expected_id,MISMATCH)
    reconstructed=writer(None,imp.parts,imp.spec,imp.read)
    require(inputs_unchanged(),"source changed during import")
    if target is not None:
        require(before==_registration_stamp(target,expected_id),"registration changed during import")
        require(reconstructed==pins[WEIGHTS],MISMATCH)
        return current
    pins[WEIGHTS]=reconstructed
    card=describe(imp.spec,imp.geometry,pins)
    require(card["model_id"]==expected_id,MISMATCH)
    return card

def verify_import(source,registry=None,languages=None,expected=None,*,metadata_root=None,expected_id,
                  ct2_tokenizer=None,expected_tokenizer_sha256=None):
    """Reconstruct a pinned ID without publication. Omit registry only for source-only checks."""
    require(expected_id is not None,"verification requires a complete registered model ID")
    imp,root,unchanged=_prepare(source,registry,languages,metadata_root,expected_id,ct2_tokenizer,
                                expected_tokenizer_sha256)
    target=root/expected_id if root is not None else None
    expected=_source_pin(imp,expected)
    card=_replay(imp,target,expected_id,unchanged)
    return dict(**_receipt(imp.summary(),target,card,expected),
                check="source_and_registration" if target is not None else "source_only",
                weights_verified=True,registration_verified=target is not None,
                published=False,device_verified=False)

def _publish(imp,registry,inputs_unchanged,expected=None,*,expected_id=None):
    """Publish a canonical snapshot only after checking the original input identities again."""
    registry=external_output(registry)
    summary=imp.summary()
    expected=_source_pin(imp,expected)
    if expected_id is not None:
        require(isinstance(expected_id,str) and SAFE_ID.fullmatch(expected_id),"invalid registered model ID")
        target=registry/expected_id
        if target.is_symlink() or target.exists():
            return _receipt(summary,target,_replay(imp,target,expected_id,inputs_unchanged),expected)
    metadata,spec,geom,parts=imp.metadata,imp.spec,imp.geometry,imp.parts
    registry.mkdir(parents=True,exist_ok=True,mode=0o700)
    work=Path(tempfile.mkdtemp(prefix=".import-",dir=registry))
    try:
        snap=work/'snapshot'
        snap.mkdir()
        for k,v in metadata.items(): emit(snap/k,v)
        pins={k:digest(snap/k) for k in metadata}
        pins[WEIGHTS]=writer(snap/WEIGHTS,parts,spec,imp.read)
        require(inputs_unchanged(),"source changed during import")
        card=describe(spec,geom,pins)
        require(expected_id is None or expected_id==card["model_id"],MISMATCH)
        emit(work/'model.json',card)
        target=registry/card['model_id']
        if not target.is_symlink() and not target.exists():
            try:
                work.rename(target)
            except OSError:
                if not target.exists(): raise
        if work.exists():
            current,_=verify(target)
            require(current==card,"different model already registered here")
        return _receipt(summary,target,card,expected)
    finally:
        if work.exists(): shutil.rmtree(work)

def registration_path(root,expected_id=None):
    # Retain the caller's key across every launcher, including child processes.
    # Resolving an alias first could silently substitute a different registration.
    original=Path(root).expanduser()
    requested=original.name
    require(SAFE_ID.fullmatch(requested) and original.is_dir() and not original.is_symlink()
            and not getattr(original,'is_junction',lambda:False)(),
            "expected an lv3-<sha256> or wsp-<sha256> directory without a terminal link")
    if expected_id is not None: require(expected_id==requested,"different model requested")
    resolved=original.resolve(strict=True)
    require(resolved.name==requested,"registered directory changed identity")
    return resolved

def _registration_files(root,expected_id):
    root=registration_path(root,expected_id)
    snap=root/'snapshot'
    require(not snap.is_symlink() and snap.is_dir() and {p.name for p in root.iterdir()}=={'snapshot','model.json'} and
            {p.name for p in snap.iterdir()}=={*AUX,WEIGHTS},'unexpected registry files')
    return root,snap

def _registration_stamp(root,expected_id):
    root,snap=_registration_files(root,expected_id)
    paths=(root,snap,regfile(root/"model.json"),*(regfile(snap/k) for k in (*AUX,WEIGHTS)))
    return tuple(_stamp(p) for p in paths)

def verify(root,expected_id=None):
    root,snap=_registration_files(root,expected_id)
    old=load(root/'model.json')
    require(isinstance(old,dict) and old.get("model_id")==root.name and isinstance(old.get("spec"),dict)
            and isinstance(old["spec"].get("prompts"),dict),"registry identity mismatch")
    # Derive runtime controls again, rather than trusting the supplied plan.
    meta,spec,geom=read_metadata(snap,sorted(old['spec']['prompts']))
    for k,v in meta.items():
        require((snap/k).read_bytes()==canonical(v)+b"\n","non-canonical model configuration: "+k)
    mapping,dtypes=inventory(snap,geom,spec)
    require(dtypes=={'F16':len(mapping)} and not ('proj_out.weight' in mapping and spec['tied']),"noncanonical storage")
    pins={k:digest(regfile(snap/k)) for k in (*AUX,WEIGHTS)}
    current=describe(spec,geom,pins)
    require(canonical(old)==canonical(current) and current['model_id']==root.name,"registered model modified")
    return current,snap
