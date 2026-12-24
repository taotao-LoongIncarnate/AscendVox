"""Strict local import of merged Hugging Face Whisper safetensors, no code deserialization."""
from collections import Counter
from dataclasses import asdict
import hashlib, math, os, re, tempfile, stat, shutil
from pathlib import Path
from model_shape import Shape, ABI, PROFILE_VERSION, require, load, decode, identity, digest, emit, canonical, execution_plan

WEIGHTS='model.safetensors'
INDEX=WEIGHTS+'.index.json'
AUX=('config.json','generation_config.json','preprocessor_config.json','tokenizer.json')
SIZES={'F16':2,'F32':4,'BF16':2}
LEX='model.decoder.embed_tokens.weight'
LANG=re.compile(r'<\|([a-z]{2,3})\|>')
STAMP=re.compile(r'<\|(?:0|[1-9]|[12]\d|30)\.\d\d\|>')
SAFE_ID=re.compile(r'lv3-[0-9a-f]{64}')
SHARD=re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,159}\.safetensors')
def regfile(p):
    require(p.is_file() and not p.is_symlink() and stat.S_ISREG(p.stat().st_mode),
            "expected a regular local file: "+p.name)
    return p

def check_code(c):
    require(isinstance(c,dict), "expected a JSON object")
    for k in ('auto_map','custom_pipelines','quantization_config','compression_config','trust_remote_code','peft_type',
              'adapter_config','adapter_type','_pre_quantization_dtype','quantization_method'):
        require(not c.get(k), "unsupported external code, adapter or quantization: "+k)

def bounded(i,n,field):
    require(type(i) is int and 0<=i<n, f"invalid {field} id")
    return i

def read_metadata(d,selected):
    cfg,proc,tokdata=(load(d/k) for k in ('config.json','preprocessor_config.json','tokenizer.json'))
    gen=load(d/AUX[1]) if (d/AUX[1]).exists() else {}
    for obj in [cfg,proc,gen]: check_code(obj)
    geom=Shape.parse(cfg)
    n=cfg.get('vocab_size')
    require(type(n) is int and 51866<=n<=262144, 'invalid Large-v3 vocabulary size')
    tied=cfg.get('tie_word_embeddings',True)
    require(type(tied) is bool,'invalid tie_word_embeddings')
    # Only the processor properties used by the existing waveform path are persisted.
    pp=dict(feature_extractor_type="WhisperFeatureExtractor",feature_size=geom.num_mel_bins,
            sampling_rate=16000,hop_length=160,n_fft=400,chunk_length=30,
            n_samples=480000,nb_max_frames=geom.frames,padding_side="right",padding_value=0.0,
            return_attention_mask=False)
    for k,v in pp.items():
        if k=="return_attention_mask": continue
        require(proc.get(k,None if k in ('feature_size','sampling_rate','hop_length','n_fft','chunk_length') else v)==v,
                "preprocessor mismatch: "+k)
    require(not proc.get('dither') and not proc.get('do_normalize'),"unexpected preprocessing")
    require(tokdata.get('model',{}).get('type')=='BPE' and tokdata.get('decoder',{}).get('type')=='ByteLevel',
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
    from tokenizers import Tokenizer
    tk=Tokenizer.from_str(canonical(tokdata).decode())
    require(tk.get_vocab()==tokens and tk.get_vocab_size()==n,"tokenizer runtime vocabulary mismatch")
    def role(name):
        key="<|"+name+"|>"
        require(key in tokens and tokens[key] in special,"missing or non-special Whisper role: "+key)
        return tokens[key]
    eos=role("endoftext")
    sot=role("startoftranscript")
    task=role("transcribe")
    no_time=role("notimestamps")
    start=role("startofprev")
    translate=role("translate")
    role("nospeech")
    space=tokens.get("Ġ")
    require(type(space) is int and space not in special, "space token missing")
    time_ids={tokens.get("<|%d.%02d|>"%(i//50,(i%50)*2)) for i in range(1501)}
    require(None not in time_ids and len(time_ids)==1501,"invalid Large-v3 timestamps")
    lang_ids={m.group(1):i for k,i in tokens.items() if (m:=LANG.fullmatch(k)) and i in special}
    require(lang_ids, 'no special language tokens')
    for lang,i in (gen.get('lang_to_id') or {}).items():
        code=LANG.fullmatch(lang)
        require(code and type(i) is int and lang_ids.get(code.group(1))==i,"language prompt mismatch: "+lang[:60])
    for k,i in (gen.get('task_to_id') or {}).items():
        require(type(i) is int and {'transcribe':task,'translate':translate}.get(k)==i, "unexpected task mapping")
    if selected is None: selected=sorted(lang_ids)
    require(isinstance(selected,list) and selected and all(isinstance(l,str) and l in lang_ids for l in selected)
            and len(set(selected))==len(selected), "unsupported, duplicate or empty language selection")
    prompts={l:[sot,lang_ids[l],task,no_time] for l in sorted(selected)}
    for c in (cfg,gen):
        for k,i in (('eos_token_id',eos),('bos_token_id',eos),('decoder_start_token_id',sot),
                    ('no_timestamps_token_id',no_time),('prev_sot_token_id',start)):
            if k in c:
                require(c[k]==i,"invalid "+k)
        if c.get("pad_token_id") is not None: bounded(c["pad_token_id"],n,"pad")
        forced=c.get('forced_decoder_ids') or []
        require(isinstance(forced,list), "invalid forced decoder prompt")
        seen=set()
        for pair in forced:
            require(isinstance(pair,list) and len(pair)==2 and type(pair[0]) is int and 1<=pair[0]<=3 and
                    pair[0] not in seen,"invalid forced prompt position")
            pos,i=pair
            seen.add(pos)
            require((pos==1 and (i is None or i in lang_ids.values())) or (pos==2 and i==task) or
                    (pos==3 and i==no_time), "forced prompt incompatible with transcription")
    for k in ['eos_token_id','decoder_start_token_id']: require(k in cfg,"missing "+k)
    require(gen.get("is_multilingual",True) is True, "require multilingual Whisper")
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
              eos_token_id=eos,bos_token_id=eos,decoder_start_token_id=sot,
              pad_token_id=cfg.get('pad_token_id',eos), use_cache=True,torch_dtype="float16")
    # The four-token prompt is always chosen explicitly by the caller, never auto-detected.
    generation=dict(eos_token_id=eos,bos_token_id=eos,decoder_start_token_id=sot,pad_token_id=gen.get('pad_token_id',eos),
                    is_multilingual=True,no_timestamps_token_id=no_time,prev_sot_token_id=start,return_timestamps=False,
                    lang_to_id={'<|'+l+'|>':v for l,v in sorted(lang_ids.items())},
                    task_to_id={"transcribe":task,"translate":translate},
                    suppress_tokens=sorted(sup), begin_suppress_tokens=sorted(first))
    if gen.get('alignment_heads'):
        heads=gen['alignment_heads']
        require(isinstance(heads,list) and len(heads)<=geom.decoder_layers*geom.decoder_attention_heads and all(
            isinstance(x,list) and len(x)==2 and type(x[0]) is int and type(x[1]) is int and
            0<=x[0]<geom.decoder_layers and 0<=x[1]<geom.decoder_attention_heads for x in heads)
            and len({tuple(x) for x in heads})==len(heads),"invalid timing attention heads")
        generation['alignment_heads']=heads
    spec=dict(geometry=asdict(geom),vocab=n,tied=tied,prompts=prompts,space=space,
              eos=eos,first=sorted(first | {space,eos}), suppress=suppress,lexical_extensions=alpha)
    if locked_low: spec['special_below_eos']=locked_low
    return dict(zip(AUX,(conf,generation,pp,tokdata))),spec,geom

def tensor_header(file):
    size=file.stat().st_size
    with file.open('rb') as f:
        count=int.from_bytes(f.read(8),'little')
        require(2<count<=16<<20 and count%8==0 and 8+count<size,"invalid safetensors header")
        header=decode(f.read(count))
    require(isinstance(header,dict),"invalid tensor table")
    meta=header.pop('__metadata__',{})
    require(isinstance(meta,dict) and meta.get('format','pt')=='pt' and
            all(isinstance(v,str) for v in meta.values()),"expected PyTorch safetensors")
    spans=[]
    for k,v in header.items():
        require(isinstance(v,dict) and set(v)=={'shape','dtype','data_offsets'} and v['dtype'] in SIZES,
                "unsupported tensor encoding: "+k)
        shape=v['shape']
        require(isinstance(shape,list) and 0<len(shape)<=4 and all(type(dim) is int and 0<dim<=262144 for dim in shape),
                "invalid tensor dimensions: "+k)
        bounds=v['data_offsets']
        require(isinstance(bounds,list) and len(bounds)==2 and all(type(x) is int for x in bounds),
                "invalid offsets: "+k)
        a,b=bounds
        require(0<=a<b and b-a==math.prod(shape)*SIZES[v['dtype']], "invalid tensor span: "+k)
        spans.append((a,b,k))
    pos=0
    for a,b,k in sorted(spans):
        require(pos==a,"tensor overlap or gap: "+k)
        pos=b
    require(spans and pos+count+8==size,"truncated checkpoint or trailing data")
    return header,count+8

def inventory(d,geom,spec):
    require(not any((d/x).exists() for x in ('adapter_config.json','adapter_model.bin','adapter_model.safetensors',
             'pytorch_model.bin','pytorch_model.bin.index.json')), "use a clean merged safetensors export without adapters/pickle")
    require(not any(d.glob("*.py")), "remote modeling code is not accepted")
    files={p.name for p in d.glob('*.safetensors')}
    if (d/INDEX).exists():
        names=load(d/INDEX).get('weight_map',{})
        require(isinstance(names,dict) and names and all(isinstance(x,str) and SHARD.fullmatch(x) for x in names.values()),
                "unsafe sharded checkpoint")
        require(files==set(names.values()) and WEIGHTS not in files and len(files)<=256, "unreferenced or missing shard")
    else:
        require(files=={WEIGHTS}, "provide model.safetensors or one complete safetensors index")
        names=None
    mapping={}
    hist=Counter()
    for name in sorted(files):
        path=regfile(d/name)
        header,start=tensor_header(path)
        for key,val in header.items():
            require(key not in mapping and (names is None or names.get(key)==name),"duplicate or misassigned tensor "+key)
            a,b=val['data_offsets']
            mapping[key]=(path,start+a,b-a,val['dtype'],tuple(val['shape']))
            hist[val['dtype']]+=1
    if names is not None: require(names.keys()==mapping.keys(), "incomplete shard index")
    expected=geom.tensors(spec['vocab'],spec['tied'])
    if spec['tied'] and 'proj_out.weight' in mapping:
        expected['proj_out.weight']=expected[LEX]
    require(expected.keys()==mapping.keys(), "wrong tensor set, missing %s extra %s"%
            (sorted(expected.keys()-mapping.keys())[:3],sorted(mapping.keys()-expected.keys())[:3]))
    for k,dims in expected.items():
        require(dims==mapping[k][-1],"wrong shape "+k)
    return mapping,dict(hist)

def pieces(item):
    import numpy as np
    p,start,length,kind,shape=item
    with p.open('rb') as f:
        f.seek(start)
        while length:
            raw=f.read(min(length,4<<20))
            require(raw and len(raw)%SIZES[kind]==0,"short tensor read")
            length-=len(raw)
            if kind=='F16':
                require(not ((np.frombuffer(raw,dtype='<u2')&0x7c00)==0x7c00).any(),"non-finite FP16 weights")
                yield raw
            else:
                if kind=='BF16':
                    a=(np.frombuffer(raw,dtype='<u2').astype('<u4')<<16).view('<f4')
                else:
                    a=np.frombuffer(raw,dtype='<f4')
                require(np.isfinite(a).all() and np.max(np.abs(a))<=65504,"non-finite or overflowing FP16 weights")
                yield a.astype('<f2').tobytes()

def writer(dst,mapping,spec):
    # Bounded memory, single canonical little-endian FP16 output even for sharded/mixed sources.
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
    with dst.open('xb') as out:
        def send(data):
            h.update(data)
            out.write(data)
        send(len(raw).to_bytes(8,"little")+raw)
        for k in sorted(mapping):
            if k=='proj_out.weight' and spec['tied']: continue
            if k==LEX: embed=hashlib.sha256()
            for b in pieces(mapping[k]):
                if k==LEX: embed.update(b)
                send(b)
        require(out.tell()==8+len(raw)+count,"output checkpoint size mismatch")
    if spec['tied'] and 'proj_out.weight' in mapping:
        projection=hashlib.sha256()
        for b in pieces(mapping['proj_out.weight']): projection.update(b)
        require(embed.digest()==projection.digest(),"tied embedding and projection weights differ")
    return h.hexdigest()

def describe(spec,geom,pins):
    schema=geom.tensors(spec['vocab'],spec['tied'])
    r=dict(format=PROFILE_VERSION,files=pins,spec=spec,tensor_schema_sha256=identity(schema),
           tensor_count=len(schema),elements=sum(math.prod(v) for v in schema.values()))
    r['model_id']='lv3-'+identity(r)
    return r

def register(source,registry,languages=None,expected=None):
    source=Path(source).resolve(strict=True)
    registry=Path(registry).resolve()
    require(source.is_dir() and not registry.is_relative_to(source),"keep registry outside the input model")
    metadata,spec,geom=read_metadata(source,languages)
    parts,hist=inventory(source,geom,spec)
    paths={p for p, *_ in parts.values()}
    before={p:p.stat() for p in paths}
    if expected:
        require(len(paths)==1 and re.fullmatch('[a-f0-9]{64}',expected) and digest(next(iter(paths)))==expected,
                "original weights SHA256 mismatch (single-file only)")
    registry.mkdir(parents=True,exist_ok=True,mode=0o700)
    work=Path(tempfile.mkdtemp(prefix=".import-",dir=registry))
    try:
        snap=work/'snapshot'
        snap.mkdir()
        for k,v in metadata.items(): emit(snap/k,v)
        pins={k:digest(snap/k) for k in metadata}
        pins[WEIGHTS]=writer(snap/WEIGHTS,parts,spec)
        for p,s in before.items():
            now=regfile(p).stat()
            require((s.st_size,s.st_mtime_ns,s.st_ino)==(now.st_size,now.st_mtime_ns,now.st_ino),
                    "source changed during import")
        card=describe(spec,geom,pins)
        emit(work/'model.json',card)
        target=registry/card['model_id']
        if target.exists():
            current,folder=verify(target)
            require(current==card,"different model already registered here")
        else:
            work.rename(target)
        return dict(model_id=card['model_id'],root=str(target),source_dtypes=hist,files=len(paths),
                    tensors=card['tensor_count'],weights_sha256=pins[WEIGHTS],languages=sorted(spec["prompts"]),
                    recommended=execution_plan(card)["engine"])
    finally:
        if work.exists(): shutil.rmtree(work)

def registration_path(root,expected_id=None):
    # Retain the caller's key across every launcher, including child processes.
    # Resolving an alias first could silently substitute a different registration.
    original=Path(root).expanduser()
    requested=original.name
    require(SAFE_ID.fullmatch(requested) and original.is_dir() and not original.is_symlink()
            and not getattr(original,'is_junction',lambda:False)(),
            "expected an lv3-<sha256> directory without a terminal link")
    if expected_id is not None: require(expected_id==requested,"different model requested")
    resolved=original.resolve(strict=True)
    require(resolved.name==requested,"registered directory changed identity")
    return resolved

def verify(root,expected_id=None):
    root=registration_path(root,expected_id)
    snap=root/'snapshot'
    require(not snap.is_symlink() and snap.is_dir() and {p.name for p in root.iterdir()}=={'snapshot','model.json'} and
            {p.name for p in snap.iterdir()}=={*AUX,WEIGHTS},'unexpected registry files')
    old=load(root/'model.json')
    require(old['model_id']==root.name,"registry identity mismatch")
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
