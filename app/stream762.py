"""Preview-only reduction in the input of the K/V projections. No reuse of prior logits or hidden states."""
import ctypes as ct,os,threading,hashlib
from collections import Counter
from pathlib import Path
from time import monotonic_ns
from plan751 import acoustic

MODE=os.environ.get('ASR_STREAM762','off')
if MODE not in ('off','on'):raise ValueError('ASR_STREAM762=off|on')
FIRST769=os.environ.get('ASR_FIRST769','off')
if FIRST769 not in ('off','on'):raise ValueError('ASR_FIRST769=off|on')
first769=MODE=='on' and FIRST769=='on'
installed=False
active=MODE=='on'
local=threading.local()
totals=[Counter() for i in range(5)]
proof={}
def ready():
    if MODE=='on'and not installed:raise RuntimeError('missing S762 graphs')
    return dict(mode=MODE,eligible=('all_previews' if first769 else 'continuation'),first769=first769,slots=len(proof.get('slots',[])),middle=[256,1408,3])
def stats():return [dict(x) for x in totals]
def eligible(tx):
    if tx is None:return 'ordinary'
    if tx.final:return 'final'
    if not tx.index:
        if first769 and tx.prev is None and 0<tx.samples<=480000 and acoustic(tx.samples)+16<=224:
            return 'opening'
        return 'first'
    if tx.prev is None:return 'first'
    if (not 0<tx.samples<=480000 or tx.samples<=tx.prev.samples or
        acoustic(tx.samples)+16>224):return 'uncovered'
    return 'middle'

def enter(tx,slot):
    if installed:
        if getattr(local,'job',None)is not None:raise RuntimeError('nested stream lease')
        local.job=slot,eligible(tx)
def leave():
    if installed:local.job=None

def shrink(t,x):
    if x.shape!=(1,1500,1280)or x.dtype!=t.float16:raise ValueError('geometry')
    u=x[:,256:1408].reshape(1,384,3,1280).float().mean(2).to(x.dtype)
    # 256 + 384 representatives + 92 protected + 36 inaccessible padding.
    return t.cat((x[:,:256],u,x[:,1408:],x[:,:36]),dim=1)

def packed(t,x):
    return shrink(t,x).view(6,8,16,10,8,16).permute(0,3,1,4,2,5).contiguous()

def require(x,msg):
    if not x:raise RuntimeError('S762 '+msg)

class Reduced:
    def __init__(self,op,o,i,verify):
        f=o.f
        s=o.writer.s
        bank=o.writer.bank
        a=s.engine.acc
        t=s.engine.torch
        require(s.t208_row==i and s.stream is not None and f.h.shape==(1,1500,1280)
                and f.h.is_contiguous()and s.addresses()==s.kv_ptrs,'source')
        ptr=f.h.data_ptr()
        dest=tuple(o.writer.out)
        require(len(dest)==len(bank.ptrs)==32 and len(set(v for pair in dest for v in pair))==64,'K/V addresses')
        self.slot=i
        self.ptr=ptr
        count=0
        def build():
            nonlocal count
            x=packed(t,f.h)
            require(bank.valid(x)and x.numel()==768*1280 and x.storage_offset()==0,'compact A')
            ptr0=x.data_ptr()
            stream=a.current_stream().npu_stream
            for weights,kv in zip(bank.ptrs,dest,strict=True):
                require(op(stream,ptr0,*weights,*kv)==0,'P762 submission')
                count+=1
        a.synchronize()
        begin=monotonic_ns()
        self.graph=a.NPUGraph()
        with a.stream(s.stream):
            for _ in range(3):build()
        a.synchronize()
        with a.graph(self.graph,stream=s.stream):build()
        a.synchronize()
        require(count==128 and self.graph.pool()!=o.graph.pool(),'capture ownership')
        self.detail=dict(slot=i,launches=count,pool=str(self.graph.pool()),init_ns=monotonic_ns()-begin)
        # Parent oracle writes all 1,500 positions independently using identical representative rows.
        # The test never uses a customer recording or a prompt. Restore the old K/V before serving.
        if verify:
            import numpy as np
            with a.stream(s.stream):
                original=f.h.clone()
                x=(t.arange(1500*1280,dtype=t.int32).remainder(257).float()-128.).mul_(1./128).half().view(1,1500,1280).to(f.h.device)
                v=shrink(t,x)
                expanded=t.cat((v[:,:256],v[:,256:640].reshape(1,384,1,1280).expand(1,384,3,1280).contiguous().view(1,1152,1280),v[:,640:732]),dim=1)
                f.h.copy_(expanded)
                o.replay()
                def copies():
                    return [a0.cpu().contiguous().numpy() for row in o.writer.dst for a0 in (row.keys,row.values)]
                want=copies()
                for row in o.writer.dst:
                    row.keys.fill_(float('nan'));row.values.fill_(float('nan'))
                f.h.copy_(x)
                self.graph.replay()
                got=copies()
                differ=sum(int(np.count_nonzero(u.view('u2')!=w.view('u2')))for u,w in zip(want,got,strict=True))
                bad=sum(u.size-int(np.isfinite(u).sum())for u in got)
                self.detail.update(values=sum(u.size for u in got),diff=differ,bad=bad)
                require(bad==0 and differ==0,'physical scatter differs from expanded-input O '+str(self.detail))
                f.h.copy_(original)
                o.replay()
            a.synchronize()
    def launch(self,slot,o):
        task=getattr(local,'job',None)
        if task is None:return o.replay()
        where,role=task
        require(where==slot==self.slot and self.ptr==o.f.h.data_ptr(),'incorrect slot')
        use=active and role in ('middle','opening')
        if role=='opening':
            totals[slot]['reduced_first' if use else 'first']+=1
        else:
            totals[slot]['reduced' if use else role]+=1
        if use:self.graph.replay()
        else:o.replay()

def setup(family,root,log):
    global installed
    if MODE=='off':return
    require(not installed and os.environ.get('ASR_MODE616')=='ready'
            and os.environ.get('ASR_STREAM753')=='mel','joint ready + mel required')
    path=Path(root)/'librepeat762.so'
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    require((Path(root)/'built762.sha256').read_text().splitlines()[-1].split()[0]==digest,'library hash')
    lib=family.repeat762=ct.CDLL(str(path))
    op=lib.p762_launch
    op.argtypes=[ct.c_void_p]*7
    op.restype=ct.c_int
    rows=[]
    for i in range(5):
        o=family.producers[i]
        o.compact762=Reduced(op,o,i,i in (0,4))
        rows.append(o.compact762.detail)
    require(len(set(r['pool']for r in rows))==5,'pool alias')
    proof.update(slots=rows,digest=digest)
    log['stream762']=proof
    installed=True
