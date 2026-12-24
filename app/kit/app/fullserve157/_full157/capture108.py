import gc,inspect,time,math,os
from .ladder34 import Guard
import numpy as np
from .memory52 import *
from .engine33 import Engine,InspectSlot,PLAN,P,old,blob
from .ladder34 import validation,probe,checkpoint
from . import bindings108 as bb
from . import selfwrite40 as sw
from . import mask40 as mm
clock=time.perf_counter

def trace_stream(st):
    check(st is not None,'missing stream')
    raw=getattr(st,'npu_stream',None)
    return dict(py_id=id(st),handle=raw if type(raw) is int else None,description=str(st))
def alloc(t):
    z=t.untyped_storage()
    check(z.nbytes()>0 and z.data_ptr()>0,'storage')
    return [z.data_ptr(),z.nbytes()]
def bound(s,p):
    g,output=bb.graph(s,s._arm108[0],p)
    return dict(p=p,identity=id(g),pool=pool_id(g.pool()),raw=alloc(s.raw_graph[p]),post=alloc(output))
def allkv(s,cross=False):
    c=s.cache.cross_attention_cache if cross else s.cache.self_attention_cache
    return [x for layer in c.layers for x in (layer.keys,layer.values)]
def layout(s,role,n):
    check(list(s.bank)==list(s.raw_graph)==list(range(5,5+n)) and s.stats['captures']==n,'position map')
    sw.verify(s)
    state=[getattr(s,k) for k in ('input','pos','tokens','done','eos','suppress','first','prefix_pos','mask','prefix_mask','cross_marker')]
    state+=allkv(s)+allkv(s,True)
    bb.check(s,role)
    mm.verify(s,s.raw_graph[n+4],bb.graph(s,role,n+4)[1])
    if role=='F':state+=list(s._plan57.bufs)
    state+=list(mm.tables(s))
    a=[alloc(x) for x in state]
    grids=[bound(s,p) for p in range(5,5+n)]
    addresses=sorted(a+[v[k] for v in grids for k in ('raw','post')])
    check(all(x[0]+x[1]<=y[0] for x,y in zip(addresses,addresses[1:])),'mutable storage alias')
    check(len(set(x['identity'] for x in grids))==len(set(tuple(x['pool']) for x in grids))==n and
          len(set(len(x['pool']) for x in grids))==1,'pool alias')
    return dict(state=a,graphs=grids,stream=trace_stream(s.stream))
def build(e,hs,prm,role,log,with_p4):
    acc=e.acc
    width=e.budget
    check(width==128 and role in ('B','F'),'unregistered')
    s=InspectSlot(e,hs,4,width)
    e.current=s
    e.slots[(tuple(hs.shape),4)]=s
    bb.install(s,role,op=e._op108)
    s.tokens.zero_()
    s.prefill(hs,[prm])
    log.mark('pre_reset')
    acc.reset_peak_memory_stats()
    base=log.mark('prefill')
    convert=lambda m:dict(m,peak=m['peak_reserved'])
    guard=Guard(convert(base))
    prev=None
    for i in range(1,width+1):
        p=4+i
        m=log.mark('before_'+str(i))
        prior=guard.sample(convert(m),log.prep)
        reason=prior or guard.next(i-1,log.prep,120-log.prep)
        log.emit('legacy_decision',level=i,decision=reason,**guard.evidence())
        start=clock()
        direct,fn,ref,z=validation(s,p)
        binding=bound(s,p)
        log.emit('level',level=i,p=p,check=z,binding=binding)
        m=log.mark('validation_'+str(i))
        guard.sample(convert(m),log.prep)
        test=probe(s,p,direct,fn,ref) if checkpoint(i) else None
        log.emit('probe',level=i,observed=test,level_s=clock()-start)
        if p in (6,12):log.early108(p)
        m=log.mark('post_'+str(i))
        guard.sample(convert(m),log.prep)
        guard.seconds=max(guard.seconds,clock()-start)
        if test and i>=8:
            check(test['median']['graph']['total_ms']<test['median']['live']['total_ms'],'no synthetic gain')
        if i%8==0:
            x=layout(s,role,i)
            if prev is not None:check(prev['graphs']==x['graphs'][:-8] and prev['state']==x['state'] and
                prev['stream']==x['stream'],'binding drift')
            prev=x
            log.emit('block',level=i,p=p,layout=digest(enc(x)),stream=x['stream'],flush=True)
            log.mark('boundary_'+str(i),flush=True)
    s.sealed=True
    check(s.budget==s.stats['graph_budget']==width and s.sealed,'seal')
    log.emit('bindings',data=prev)
    if with_p4:log.mark('bank_only',flush=True)
    else:
        log.mark('frozen',flush=True)
        log.start=None
    return s,prev

