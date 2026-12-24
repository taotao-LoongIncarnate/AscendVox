"""Connection-owned cumulative log-Mel. Job context moves with the admitted request, never a global ID lookup."""
import hashlib,os,re,threading,time
from contextvars import ContextVar
import stream762
from dataclasses import dataclass
from collections import Counter
from types import SimpleNamespace

current=ContextVar('current753',default=None)
FIELDS=('X-Session-Id','X-Utterance-Id','X-Chunk-Index','X-Final')
ID=re.compile(r'[a-zA-Z0-9._-]{1,96}')
IDX=re.compile(r'0|[1-9][0-9]{0,8}')

@dataclass(slots=True)
class Prefix:
    key:tuple
    index:int
    samples:int
    sha:str
    slot:int
    raw:object

def reusable(n):
    return max(0,(n-40)//640)*4

def advance(win,x,previous,retain):
    """Same four-FFT boundary as E366. Only the *unnormalized* complete columns persist."""
    from tile753 import tile
    f=win.orig
    t=f.t
    n=int(x.size)
    k=min(3000,((n+200+639)//640)*4)
    cut=reusable(previous.samples) if previous is not None else 0
    if cut and (previous.raw.shape!=(1,128,cut) or previous.raw.device.type!='cpu'
                or previous.raw.dtype!=t.float32):raise RuntimeError('invalid prior Mel')
    part=f.filters@tile(f,x,cut,k)
    part.clamp_min_(1.e-10).log10_()
    if cut:
        mel=t.empty((1,128,k),device='cpu',dtype=t.float32)
        mel[...,:cut].copy_(previous.raw)
        mel[...,cut:].copy_(part)
    else:
        mel=part
    m=reusable(n) if retain else 0
    state=mel[...,:m].clone(memory_format=t.contiguous_format) if m else None
    limit=mel.amax()-8.
    t.maximum(mel,limit,out=mel)
    mel.add_(4.).div_(4.)
    if k<3000:
        full=t.empty((1,128,3000),device='cpu',dtype=t.float32)
        full[...,:k].copy_(mel)
        full[...,k:].copy_(t.maximum(win.floor,limit).add_(4.).div_(4.))
        mel=full
    return SimpleNamespace(input_features=mel),state,cut,k

class Tx:
    def __init__(self,prev,fields,mode):
        self.prev=prev
        self.fields=fields
        self.mode=mode
        self.ok=self.called=False
        self.raw=None
        self.slot=-1
        self.ahead=False
        self.used=self.elapsed=self.check_ns=0

    def accept(self,pcm,lang):
        tick=time.monotonic_ns()
        if any(len(f)!=1 for f in self.fields):return 400,'bad_chunk_headers'
        sid,uid,j,final=(f[0]for f in self.fields)
        if not (ID.fullmatch(sid) and ID.fullmatch(uid) and IDX.fullmatch(j) and final in ('0','1')):
            return 400,'bad_chunk_headers'
        self.key=(sid,uid,lang)
        self.index=int(j);self.final=final=='1'
        self.samples=len(pcm)//2
        p=self.prev
        if not self.index:
            if p is not None and self.key[:2]==p.key[:2]:return 409,'chunk_order'
            self.prev=None
        else:
            if p is None or p.key!=self.key or p.index+1!=self.index:return 409,'chunk_order'
            if self.samples<p.samples or (self.samples==p.samples and not self.final):return 409,'chunk_length'
            if hashlib.sha256(memoryview(pcm)[:2*p.samples]).hexdigest()!=p.sha:return 409,'prefix_mismatch'
        self.check_ns=time.monotonic_ns()-tick

    def feature(self,win,x,plain):
        if self.called or x.size!=self.samples:raise RuntimeError('front ownership')
        self.called=True
        t=time.monotonic_ns()
        if self.mode=='mel':
            ret,self.raw,self.used,self.total=advance(win,x,self.prev,not self.final)
        else:
            self.total=min(3000,((self.samples+200+639)//640)*4)
            ret=plain(win,[x],sampling_rate=16000,return_tensors='pt',padding='max_length',truncation=False)
        self.elapsed=time.monotonic_ns()-t
        return ret

    def replied(self,out):
        if out.get('ok') and out.get('eos'):
            self.sha=out['pcm_sha256']
            self.ok=True

    def commit(self):
        if self.ok and self.called and not self.final:
            return Prefix(self.key,self.index,self.samples,self.sha,self.slot,self.raw)

def enter(promise,slot,prep):
    tx=getattr(promise,'stream753',None)
    stream762.enter(tx,slot)
    if tx is not None:
        tx.slot=slot
        tx.ahead=prep is not None
        if prep is None:return current.set(tx)

def leave(promise,tok):
    stream762.leave()
    if tok is not None:current.reset(tok)
    if hasattr(promise,'stream753'):del promise.stream753

def handler(base,counters):
    class Session(base):
        prior753=None
        def do_POST(self):
            saved,self.prior753=self.prior753,None
            fields=tuple(self.headers.get_all(k,[])for k in FIELDS)
            if not all(fields):
                counters.release(saved)
                del saved
                return super().do_POST()
            tx=Tx(saved,fields,counters.mode)
            token=current.set(tx)
            try:
                super().do_POST()
                if not self.close_connection and not self.server.closing:self.prior753=tx.commit()
            finally:
                current.reset(token)
                counters.record(saved,tx,self.prior753)
                tx.raw=tx.prev=None
        def respond(self,status,data,close=False):
            super().respond(status,data,close)
            tx=current.get()
            if tx is not None and status==200:tx.replied(data)
        def finish(self):
            try:super().finish()
            finally:
                counters.release(self.prior753)
                self.prior753=None
    return Session

def size(p):
    return p.raw.numel()*4 if p is not None and p.raw is not None else 0

class Totals:
    def __init__(self,mode):
        self.mode=mode
        self.lock=threading.Lock()
        self.stats=Counter(resident=0,bytes=0,peak_bytes=0)
    def release(self,old):
        if old is not None:
            with self.lock:
                self.stats['bytes']-=size(old)
                self.stats['resident']-=1
    def record(self,old,tx,new):
        with self.lock:
            c=self.stats
            c['bytes']+=size(new)-size(old)
            c['resident']+=int(new is not None)-int(old is not None)
            c['peak_bytes']=max(c['peak_bytes'],c['bytes'])
            c['marked']+=1
            if not tx.ok:c['failed']+=1
            if not tx.called:return
            c['steps']+=1
            c['features_ns']+=tx.elapsed
            c['prefix_ns']+=tx.check_ns
            c['final']+=tx.final
            c['ahead']+=tx.ahead
            c['reuse']+=int(tx.used!=0)
            c['columns']+=tx.total
            c['reused_columns']+=tx.used
            c['slot_change']+=int(tx.prev is not None and tx.slot!=tx.prev.slot)
    def read(self):
        with self.lock:return dict(self.stats)

def install(web,ready):
    mode=os.environ.get('ASR_STREAM753','off')
    if mode not in ('off','check','mel')or(mode!='off'and not ready):raise ValueError('ASR_STREAM753 mode/profile')
    counters=Totals(mode)
    if mode!='off':
        # Joint listeners are created after installation. Each handler belongs to a single socket.
        web.Handler=handler(web.Handler,counters)
    return counters
