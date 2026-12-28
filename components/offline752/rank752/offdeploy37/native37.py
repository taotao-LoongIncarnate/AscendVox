"""Use the frozen deploy22 long-recording splitter and exact CPU or NPU native backend."""
from contextlib import contextmanager
from functools import lru_cache
from types import SimpleNamespace as NS
from pathlib import Path
import hashlib,sys,tempfile
from ingest37 import D,MODEL,RATE,LIMIT,require,digest,stream

DEPLOY=D.parent/"deploy22"
SOURCE="7fa8d4e0accf185ac633c9f5fa71133574077b16a3ef55305e29e6ee4e76ab31"
PIN={"long22":"009ce0e0839cdac3b15963cf6c46cdddfdb3d162c6148f6e09b9e214490e4c90",
     "registry22":"1f1ad625e564ec2673b667fb77f18f30da5cf1ecf79639294649ded86df7ebc3",
     "routes22":"4a600cba2e1bb7113187cb8d53b3c80bd4c4865f7f7f3d3a199a0a063a42e037",
     "selection":"5eddcf5bddd953d0d272693acd6138b47dacc5c0c9c224878e678e51bf04be37"}

@lru_cache(maxsize=1)
def parent():
    for name,expected in PIN.items():
        path=DEPLOY/(name+".py")
        require(digest(path)==expected,"wrong deploy22 source "+name)
        if name in sys.modules:require(Path(sys.modules[name].__file__).resolve()==path,"module shadow "+name)
    sys.path.insert(0,str(DEPLOY))
    try:
        import long22
        require(long22.REPLAYS["rank19"][1]==SOURCE and long22.MODEL==MODEL,"unexpected parent")
        return long22
    finally:sys.path.remove(str(DEPLOY))

@contextmanager
def native_engine(model_dir,card="CPU"):
    """A clean native worker. A host with an existing P34 runtime injects a separate native engine."""
    require(card in ("CPU","910B2"),"unsupported device")
    require("whisper_backend" not in sys.modules,"use a clean process for standalone native initialization")
    long=parent()
    with tempfile.TemporaryDirectory(dir=D,prefix="native37_") as tmp:
        long.unpack("rank19",Path(tmp))
        src=Path(tmp)/"engine/l20_ready/app/asr_adaptation"
        sys.path.insert(0,str(src))
        try:
            from whisper_backend import Backend
            require(Path(sys.modules["whisper_backend"].__file__).resolve().parent==src,"backend shadow")
            opts=NS(card=card,threads=4,model_dir=Path(model_dir).resolve(strict=True),model="naijavox",
                    dtype="float16",ct2_dir=None,attention="eager",fp32_norm=False,graph=False,
                    short=False,max_tokens=256,no_cache=False,check_every=1,sync_stages=True)
            engine=Backend(opts)
            require(engine.snapshot["weights_sha256"]==MODEL,"weights differ")
            yield engine
        finally:sys.path.remove(str(src))

def recognize(row,engine,allow_split):
    long=parent()
    require(engine.snapshot["weights_sha256"]==MODEL,"native model")
    opt=engine.args
    require(opt.model=="naijavox" and opt.dtype=="float16" and not opt.short and opt.max_tokens==256
            and opt.check_every==1 and opt.attention=="eager" and not opt.graph and not opt.fp32_norm
            and not opt.no_cache and opt.ct2_dir is None,"not the deploy22 native configuration")
    require(allow_split or row.samples<=LIMIT,"recording exceeds 30 seconds")
    final=[]
    expected=0
    for start,pcm in stream(row,long.chunks):
        def answer():
            if allow_split:
                yield from long.decode(engine,pcm,start,row.lang)
            else:
                # Never run the parent's split retry when it was forbidden by the caller.
                class NoSplit:
                    def infer(self,items):
                        out,stats=engine.infer(items)
                        require(out[0]["eos"],"token limit requires segmentation")
                        return out,stats
                yield from long.decode(NoSplit(),pcm,start,row.lang)
        group=list(answer())
        for piece in group:
            first=round(piece["start_s"]*RATE)
            last=round(piece["end_s"]*RATE)
            require(first==expected and start<=first<last<=start+len(pcm)//2,"native boundary")
            payload=pcm[2*(first-start):2*(last-start)]
            require(piece["audio_sha256"]==hashlib.sha256(payload).hexdigest(),"native content")
            piece.update(begin_sample=first,end_sample=last,retry_split=len(group)>1)
            final.append(piece)
            expected=last
    require(expected==row.samples,"missing native samples")
    return dict(index=row.index,lang=row.lang,path="native_fp16",native_source=SOURCE,
                segmented=len(final)>1,independent_segments=len(final)>1,
                segmentation_reason=[k for k,on in (("over_30s",row.samples>LIMIT),
                      ("token_limit",any(y["retry_split"] for y in final))) if on],segments=final)
