"""Offline input and planning only. No inference, calibration or answer files."""
from dataclasses import dataclass,replace
from pathlib import Path
import json,wave,hashlib,os
D=Path(__file__).resolve().parent
LANGS=("en","pcm","ha","ig","yo")
RATE=16000
LIMIT=30*RATE
B=200
CROSS={672:552,1056:840,1500:1200}
# Geometry with real P/C/B evidence. A resident owner must independently opt in.
EVIDENCE=frozenset({(552,672),(552,1056),(840,1056),(840,1500)})
PCM_LIMIT={672:(580-6)*320,1056:(980-6)*320,1500:LIMIT}
PROFILES=("native","rank19","rank19-ahead")
MODEL="7d026e7088605bf2cfa35c8e00985ab4284f6a02ef29e80c2d2465556a6309f7"
P34="45736ddcbdc62efd952e91915b7d0f9e4bbcb2a3285ae3955d3470fe046f8c5b"

def require(ok,why):
    if not ok: raise ValueError(why)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

@dataclass(frozen=True)
class Row:
    index:int
    wav:Path
    lang:str
    samples:int
    signature:tuple

def signature(fp):
    s=os.fstat(fp.fileno())
    return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns

def check_wave(w):
    require(w.getparams()[:3]==(1,2,RATE) and w.getcomptype()=="NONE","16 kHz mono PCM16 required")
    require(w.getnframes()>0,"empty WAV")
    return w.getnframes()

def unique(pairs):
    require(len(pairs)==len(dict(pairs)),"duplicate JSON field")
    return dict(pairs)

def read_inputs(manifest):
    manifest=Path(manifest).resolve(strict=True)
    rows=[]
    with manifest.open(encoding="utf-8-sig") as src:
        for i,line in enumerate(src):
            raw=json.loads(line,object_pairs_hook=unique)
            require(type(raw) is dict and set(raw)=={"wav","lang"},"supply only wav and lang")
            require(type(raw["wav"]) is str and raw["lang"] in LANGS,"unknown language or invalid path")
            wav=(manifest.parent/raw["wav"]).resolve(strict=True)
            require(wav.is_file(),"not a regular recording")
            with wav.open("rb") as fp,wave.open(fp,"rb") as w:
                rows.append(Row(i,wav,raw["lang"],check_wave(w),signature(fp)))
    require(rows,"no input")
    return tuple(rows)

def stream(row,split):
    """No path or order is used by a route decision. Revalidate before and after reading."""
    with row.wav.open("rb") as fp,wave.open(fp,"rb") as w:
        require(signature(fp)==row.signature and check_wave(w)==row.samples,"input changed since planning")
        count=0
        for offset,pcm in split(w):
            require(offset==count and type(pcm) is bytes and 0<len(pcm)<=2*LIMIT and len(pcm)%2==0,"broken PCM segment")
            count+=len(pcm)//2
            yield offset,pcm
        require(signature(fp)==row.signature and count==row.samples,"incomplete or replaced input")

@dataclass(frozen=True)
class Options:
    profile:str="native"
    max_inflight:int=200
    native_fallback:bool=False
    window:str="full"
    allow_split:bool=True
    def __post_init__(self):
        require(self.profile in PROFILES and self.window in ("full","guarded"),"unknown path")
        require(type(self.max_inflight) is int and self.max_inflight>=1,"invalid in-flight limit")
        require(type(self.native_fallback) is bool and type(self.allow_split) is bool,"invalid flags")
        if self.profile=="native":require(self.window=="full","native is full window only")

@dataclass(frozen=True)
class Capability:
    """Observed available roots and transitions from an already accepted runtime."""
    roots:frozenset=frozenset()
    pairs:frozenset=frozenset()
    private_budget:int=0
    def __post_init__(self):
        require(type(self.roots) is frozenset and self.roots<=CROSS.keys()
                and all(type(a) is int for a in self.roots),"unknown root")
        require(type(self.pairs) is frozenset and all(type(a) is type(b) is int and a in self.roots and b in self.roots
                for a,b in self.pairs),"unknown pair")
        require(type(self.private_budget) is int and self.private_budget>=0,"private allocation budget")

@dataclass(frozen=True)
class Job:
    start:int
    end:int
    encoder:int=0
    reason:str=""
    lead:bool=False
    @property
    def path(self):
        return "rank19" if self.encoder else "native"

def private_size(keys):
    return max(CROSS[k] for k in keys)*B*1280*2

def plan(rows,opt=Options(),cap=Capability()):
    """Partition contiguous original rows. A recording over 30 seconds remains a native recording."""
    require(rows and all(x.index==j and x.lang in LANGS and type(x.samples) is int and x.samples>0
                         for j,x in enumerate(rows)),"invalid request order or format")
    jobs=[]
    def native(i,why):
        require(opt.profile=="native" or opt.native_fallback,"native fallback not allowed: "+why)
        require(opt.allow_split or rows[i].samples<=LIMIT,"long recording requires segmentation")
        jobs.append(Job(i,i+1,reason=why))
    i=0
    while i<len(rows):
        if opt.profile=="native" or rows[i].samples>LIMIT or opt.max_inflight<B:
            native(i,"native_requested" if opt.profile=="native" else "long_recording" if rows[i].samples>LIMIT else "limit_below_200")
            i+=1
            continue
        j=i
        while j<len(rows) and j-i<B and rows[j].samples<=LIMIT:j+=1
        if j-i<B:
            for n in range(i,j):native(n,"incomplete_batch")
        else:
            length=max(x.samples for x in rows[i:j])
            size=1500 if opt.window=="full" else min(k for k,v in PCM_LIMIT.items() if length<=v)
            if size not in cap.roots:
                for n in range(i,j):native(n,"rank_root_unavailable")
            else:
                jobs.append(Job(i,j,size))
        i=j
    for i,q in enumerate(jobs):
        if not q.encoder:continue
        nxt=jobs[i+1].encoder if i+1<len(jobs) else 0
        if opt.profile!="rank19-ahead": reason="parent_requested"
        elif opt.max_inflight<2*B:reason="inflight_limit"
        elif not nxt:reason="no_adjacent_rank_batch"
        elif (q.encoder,nxt) not in cap.pairs or (CROSS[q.encoder],nxt) not in EVIDENCE:reason="transition_unverified"
        elif private_size((q.encoder,nxt))>cap.private_budget:reason="private_budget"
        else:reason=""
        jobs[i]=replace(q,lead=not reason,reason=reason)
    return tuple(jobs)
