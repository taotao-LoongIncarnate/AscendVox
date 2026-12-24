"""Length policy is fixed before traffic. Each replay consumes one lane-local decision."""
from collections import Counter
from time import perf_counter_ns as tick
import hashlib,os,threading
from plan751 import FULL,PLANS,acoustic

MODES={'off':(),'512':(512,),'512,768':(512,768)}
SCOPES=('all','preview','final','auto')
def options(env):
    mode=env.get('ASR_ENC751','off')
    scope=env.get('ASR_SCOPE751','all')
    if mode not in MODES or scope not in SCOPES:raise ValueError('invalid E751 startup options')
    return MODES[mode],scope

def select(samples,preview,plans,scope):
    if not 0<samples<=480000 or not plans:return FULL
    if scope!='all' and scope!=('preview' if preview else 'final'):return FULL
    n=acoustic(samples)+16
    return next((w for w in plans if n<=PLANS[w].head),FULL)

def install(lane):
    plans,scope=options(os.environ)
    if not plans:return None
    if os.environ.get('ASR_FC1_730')!='direct' or os.environ.get('ASR_SCRATCH670')!='reuse':
        raise ValueError('E751 needs --encoder-fc1 direct --encoder-scratch reuse')
    return Selector(lane,plans,scope)

class Selector:
    def __init__(self,lane,plans,scope):
        from body751 import capture
        from lanes308 import memory
        self.lane=lane
        self.enc=lane._engine.enc
        self.plans,self.scope=plans,scope
        self.ready=False
        self.active=None
        self.counts=Counter()
        self.proof={}
        self.probes={}
        ref=lane.graph
        self.graphs={FULL:ref}
        t=ref.t
        if ref.stream!=lane.stream or ref.enc is not self.enc or not ref.ready:raise RuntimeError('wrong owner')
        start=tick()
        self.before=memory(t.npu)
        # Compare hidden states against each graph's own result before/after another
        # shape has overwritten the shared S/P. Outputs of different widths may differ.
        test=((t.arange(128*3000,dtype=t.int32)%149-74).float()/80).half().view(1,128,3000).to(ref.x.device)
        def probe(w):
            y=self.graphs[w](test).cpu().numpy()
            import numpy as np
            if not np.isfinite(y).all():raise ValueError('nonfinite synthetic hidden')
            digest=hashlib.sha256(y.tobytes()).hexdigest()
            if self.probes.setdefault(w,digest)!=digest:raise ValueError('replay drift after workspace reuse')
        probe(FULL)
        self.mode766=os.environ.get('ASR_REVISE766','off')
        if self.mode766 not in ('on','off'):raise ValueError('invalid ASR_REVISE766')
        for w in plans:
            t0=tick()
            g,detail=capture(lane,w)
            self.graphs[w]=g
            self.proof[w]=dict(init_ns=tick()-t0,graph_ns=g.cost_ns,checks=detail,
                               full_layers=10,middle_layers=22,after=memory(t.npu))
            probe(w)
        if self.mode766=='on' and 512 in plans:
            t0=tick()
            g,detail=capture(lane,512,True)
            self.graphs[-512]=g
            self.proof[-512]=dict(init_ns=tick()-t0,graph_ns=g.cost_ns,checks=detail,
                                full_layers=6,middle_layers=26,after=memory(t.npu))
            probe(-512)
        for w in (FULL,*plans[::-1],FULL):probe(w)
        if -512 in self.graphs:
            for w in (-512,512,FULL):probe(w)
        self.init_ns=tick()-start
        self.ready=True
        lane.metadata.update(enc751=dict(plans=plans,scope=scope,init_ns=self.init_ns))

    def transcribe(self,pcm,lang):
        if self.active is not None or not self.ready or self.lane.owner!=threading.get_ident():
            raise RuntimeError('concurrent or foreign E751 lane')
        n=len(pcm) if isinstance(pcm,(bytes,bytearray)) else memoryview(pcm).nbytes
        if n%2:raise ValueError('unaligned PCM16')
        engine=self.lane._engine
        preview=bool(getattr(self.lane,'preview751',getattr(getattr(engine,'context353',None),'preview',False)))
        if self.scope=='auto':
            width=automatic(n//2,lang,preview,self.plans)
        else:
            width=select(n//2,preview,self.plans,self.scope)
        if width==512 and preview and self.mode766=='on':
            width=-512
        self.active=(width,preview,getattr(engine,'ticket205',None))
        try:
            out=self.lane.backend.transcribe(pcm,lang)
            if self.active is not True:raise RuntimeError('missing encoder replay')
            return out
        finally:self.active=None

    def __call__(self,x):
        if not isinstance(self.active,tuple):raise RuntimeError('unexpected encoder replay')
        w,preview,ticket=self.active
        if ticket!=getattr(self.lane._engine,'ticket205',None):raise RuntimeError('changed owner ticket')
        self.active=True
        y=self.graphs[w](x)
        if w<0 and not preview:raise RuntimeError('preview graph used on final')
        self.counts[('revision' if w<0 else 'preview' if preview else 'final')+str(abs(w))]+=1
        return y

def evidence(lanes):
    if all(l.enc751 is None for l in lanes):return dict(mode='off')
    rows=[]
    addresses=set()
    pools=set()
    for l in lanes:
        s=l.enc751
        if not s.ready or s.active is not None or sum(s.counts.values())!=l._engine.enc_calls:
            raise RuntimeError('incomplete E751 lane')
        pts=[p for g in s.graphs.values()for p in g.ptr]+list(l.graph.workspace253.ptr)
        if len(set(pts))!=len(pts) or addresses.intersection(pts):raise RuntimeError('aliased storage')
        addresses.update(pts)
        ids=[g.graph.pool()for g in s.graphs.values()]
        for p in ids:
            key=tuple(p) if not isinstance(p,int)else (p,)
            if key in pools:raise RuntimeError('aliased graph pool')
            pools.add(key)
        rows.append(dict(totals=dict(s.counts),proof=s.proof,probes=s.probes,before=s.before,
                         init_ns=s.init_ns,pools=ids,scope=s.scope,plans=s.plans))
    return dict(rows=rows,depth=len(pools),scratch_added_bytes=0,addresses=len(addresses),
                same_synthetic_across_slots=all(r['probes']==rows[0]['probes'] for r in rows))


def automatic(samples,lang,preview,plans):
    # Never branch on a transcript, caller, input digest, test ID, or future length.
    if not preview and (lang not in ('en','pcm') or samples<=32000):
        return FULL
    return select(samples,preview,plans,'all')
