"""Joint new prompt and old incrementals, if ready at the same boundary. No gathering timer."""
from time import monotonic_ns as clock

def need(x,m):
    if not x:raise RuntimeError('I389 '+m)

class Skip:
    def run(self,h,mode):need(mode=='O','unexpected producer')

class FinishF:
    """Own a separate F body starting immediately after the slot's private O producer."""
    def __init__(self,s,o):
        from fuse349 import body
        from fusion249 import first249
        from _full157 import bridge126 as p4
        f=self.f=o.f
        t=s.engine.torch
        a=s.engine.acc
        self.graph=a.NPUGraph()
        a.synchronize()
        s.live=4
        s.seen=[]
        s.recording=True
        try:
            with a.stream(s.stream):
                f.graph.replay()
                v=f.raw.clone(),f.post.clone(),s.tokens[3].clone(),s.pos.clone(),s.done.clone()
                o.replay()
                def call():return body(s,f.h,f.ids,Skip(),f.writer349,p4,first249)
                for _ in range(3):call()
            a.synchronize()
            with a.graph(self.graph,stream=s.stream):self.post,self.raw=call()
            a.synchronize()
            with a.stream(s.stream):
                o.replay()
                self.graph.replay()
                outputs=self.raw,self.post,s.tokens[3],s.pos,s.done
                def same(x,y):
                    return x.dtype==y.dtype and x.shape==y.shape and t.equal(
                        x.reshape(-1).contiguous().view(t.uint8),y.reshape(-1).contiguous().view(t.uint8))
                need(all(same(x,y) for x,y in zip(v,outputs,strict=True)),'split F disagrees')
            a.synchronize()
        finally:s.recording=False
    def launch(self):
        f=self.f
        self.graph.replay()
        f.raw.copy_(self.raw)
        f.post.copy_(self.post)

def install(relay,ss,folder,log):
    from relay382 import Family
    import hashlib
    lib=folder/'libmixed382.so'
    t0=clock()
    family=relay.family389=Family(ss,relay,lib)
    t1=clock()
    from profile616 import active
    if active():
        from solo518 import capture
        relay.solo389=capture(FinishF,ss,family,log)
    else:
        relay.solo389=[FinishF(s,family.producers[i])for i,s in enumerate(ss)]
    pools=[str(z.graph.pool())for z in relay.solo389]
    need(len(set(pools+[x['pool']for x in family.stats]))==14,'pool alias')
    from metrics472 import Joins
    relay.events389=Joins()
    log['mix389']=dict(family=family.stats,finish_pools=pools,family_ns=t1-t0,finish_ns=clock()-t1,
        lib=hashlib.sha256(lib.read_bytes()).hexdigest(),split_tests=5)
    for s in ss:s.mix389=False

def enter(relay,row,s,h,prompt,stream,seq):
    start=clock()
    family=relay.family389
    guard=family.prepare(row,h,prompt)
    stream.synchronize()
    ready=clock()
    # An available owner accepts one fresh prompt. A last old row may end before owner selection.
    reply=relay.join389(row,seq,guard,start,ready)
    if reply is not None:return reply
    need(family.pending[row][0]is guard,'solo lease')
    at=clock()
    g=relay.solo389[row]
    g.launch()
    for i in range(32):s.cache.is_updated[i]=True
    s.unmasked=g.f.raw
    stream.synchronize()
    checked=clock()
    del family.pending[row]
    if hasattr(s,'audit241'):s.audit241.append((seq,'S'))
    relay.events389.append((seq,row,start,ready,at,checked,()))
    n,stop=relay.submit(row,seq,1)
    return n,stop,checked
