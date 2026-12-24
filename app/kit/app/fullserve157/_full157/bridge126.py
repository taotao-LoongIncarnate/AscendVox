"""P4 is a separate graph. No replacement of the P5 writer, model or audit methods."""
from contextlib import contextmanager
from threading import get_ident
from time import perf_counter_ns as now
from .memory52 import check as need
ARMS=('G',)
from .engine33 import InspectSlot,old
from .live32 import LiveSlot
from .position32 import PositionSlot

def ptr(x):return x.untyped_storage().data_ptr()
def layout(x):
    fmt=-1
    if x.device.type!='cpu':
        import torch_npu
        f=torch_npu.get_npu_format(x)
        v=getattr(f,'value',f)
        need(not isinstance(v,(bool,str,float)) and int(v) in (0,2),'physical format unsupported')
        fmt=int(v)
    return dict(shape=list(x.shape),stride=list(x.stride()),offset=x.storage_offset(),dtype=str(x.dtype),fmt=fmt)
def input_layout(x,dim):
    l=layout(x)
    need(l['shape']==[1,1500,dim] and l['stride']==[1500*dim,dim,1] and l['offset']==0 and
         l['dtype']=='torch.float16' and x.is_contiguous() and ptr(x)==x.data_ptr(),'encoder layout')
    return l
def layers(s,c=False):return (s.cache.cross_attention_cache if c else s.cache.self_attention_cache).layers
def valid(s):return all(s.cache.is_updated.get(i) is True for i in range(len(layers(s))))
def reset(s):
    for i in range(len(layers(s))):s.cache.is_updated[i]=False
def body(s,h,ids):
    reset(s)
    s.done.zero_()
    s.pos.fill_(4)
    for l in layers(s):
        l.keys.zero_()
        l.values.zero_()
    y=s.forward(ids,h,s.prefix_pos,s.prefix_mask)
    raw=s.unmasked
    need(valid(s),'cross flags on capture')
    s.tokens[3].copy_(s.choose(y,first=True))
    return y,raw

@contextmanager
def witness(s):
    log=[];old=[]
    def wrap(i,c,fn):
        def tap(k,v,cache_kwargs=None):
            n=1500 if c else 4
            need(k.shape==v.shape and k.shape[2]==n and s.live==4 and
                 s.engine.acc.current_stream()==s.stream,'cache update during capture')
            log.append((i,c))
            return fn(k,v,cache_kwargs)
        return tap
    try:
        for c in (False,True):
            for i,l in enumerate(layers(s,c)):
                old.append((l,l.update));l.update=wrap(i,c,l.update)
        yield log
    finally:
        for l,fn in old:l.update=fn

class Prefix:
    def stage(self,s,h,prm):
        need(s.device==h.device and input_layout(h,self.dim)==self.layout and ptr(h)!=ptr(self.h),'bad input binding')
        need(len(prm)==1 and len(prm[0])==4 and all(type(i)is int and 0<=i<s.proj.out_features for i in prm[0]),'bad prompt')
        self.h.copy_(h)
        self.ids.copy_(s.t.tensor(prm,dtype=s.t.long,device='cpu'))
    def run(self,s,h,prm):
        need(self.ready and self.owner==(get_ident(),id(s)) and self.stream==s.engine.acc.current_stream() and
             s.live==4 and not s.seen and 4 not in s.raw_graph and s.sealed,'owner or P4 drift')
        self.ready=False
        s.phase='prefill'
        self.stage(s,h,prm)
        reset(s)
        self.replay()
        for i in range(len(layers(s))):s.cache.is_updated[i]=True
        s.unmasked=self.raw
        s.stats['prefill_calls']+=1
        self.n+=1
        self.ready=True
        return self.post

class P4(old.FixedStep):
    def prefill(self,hs,prompts):
        if hasattr(self,'capture126'):
            need(self.capture126.route in ARMS,'route')
            if self.capture126.route=='G':return self.capture126.run(self,hs,prompts)
        return super().prefill(hs,prompts)
def adapt(cls):
    class Both(cls,P4):pass
    need([x for x in Both.__mro__ if 'prefill'in vars(x)]==[InspectSlot,PositionSlot,LiveSlot,P4,old.FixedStep],'prefill chain')
    return Both
