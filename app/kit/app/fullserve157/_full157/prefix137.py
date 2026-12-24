"""Derived only the P126 cardinality precondition. Reuse the original body, stage and replay."""
from .bridge126 import Prefix,need,get_ident,layers,valid,input_layout,now,witness,body,ptr
class BankPrefix(Prefix):
    def __init__(self,s,h,prm):
        self.ready=False
        self.owner=(get_ident(),id(s))
        self.stream=s.engine.acc.current_stream()
        self.n=0
        self.route=None
        self.dim=h.shape[-1]
        need(s.sealed and list(s.bank)==list(s.raw_graph)==list(range(5,133)) and s.p==4 and s.b==1 and s.length==260 and
             s.stats['captures']==128 and s.stats['prefill_calls']==1 and valid(s) and s.kv_ptrs==s.addresses() and
             len(layers(s))==len(layers(s,True))==len(s.decoder.layers) and not s.recording and s.engine.scores is None
             and all(l.is_initialized for c in (False,True)for l in layers(s,c)) and
             not getattr(s,'_writing40',False) and not hasattr(s,'_joint57'),'complete P5..132 first')
        t=s.t;acc=s.engine.acc
        need(s.device.type=='npu','capture mode')
        self.h=t.empty_like(h)
        self.ids=t.empty((1,4),dtype=t.long,device=s.device)
        self.layout=input_layout(self.h,self.dim)
        self.stage(s,h,[prm])
        s.live=4;s.seen=[];s.phase='capture_p4';s.recording=True
        started=now()
        try:
            self.graph=acc.NPUGraph()
            s.engine.sync()
            s.stream.wait_stream(self.stream)
            with witness(s) as order:
                with acc.stream(s.stream):
                    for _ in range(3):body(s,self.h,self.ids)
                self.stream.wait_stream(s.stream)
                s.engine.sync()
                warmed=now()
                with acc.graph(self.graph,stream=s.stream):
                    self.post,self.raw=body(s,self.h,self.ids)
                s.engine.sync()
            self.replay=self.graph.replay
            recorded=now()
        finally:s.recording=False
        need(order==[(i,c)for i in range(len(layers(s)))for c in (False,True)]*4,'cross/self update coverage')
        self.count=len(order)
        self.cost=dict(warm_ns=warmed-started,capture_ns=recorded-warmed)
        need(ptr(self.post)!=ptr(self.raw) and s.kv_ptrs==s.addresses(),'P4 alias')
        self.ready=True
