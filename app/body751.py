"""Full 730 F on layers 0..5,28..31; shape-specific I399 kernels on 6..27."""
from copy import copy
from plan751 import FIRST,LAST,FULL,PLANS
from grid751 import Grid
from reuse640 import need,separate

from model_shape import ABI, PROMPT, SLOTS
from kernel_layout import NATIVE as TILE
class Compact:
    def __init__(self,lane,w,revision=False):
        self.lo,self.hi=((FIRST-2,LAST+2) if revision else (FIRST,LAST))
        if revision and w!=512:raise RuntimeError('unexpected preview width')
        from attention175 import implementation
        base=lane.graph
        self.enc=enc=lane._engine.enc
        self.direct=base.direct692
        self.f=f=base.fused_owner207
        self.t=f.t
        self.p=PLANS[w]
        need(self.direct.base is f and self.direct is lane.factory211.op and base.alias640['arm']=='F'
             and base.alias640['mode']=='reuse' and base.alias640['attention']=='X20'
             and len(enc.layers)==len(f.params)==TILE.enc_depth and all(x is y for x,y in zip(enc.layers,f.layers))
             and all(l.self_attn.scaling==ABI.enc_head**-0.5 for l in enc.layers),'expected 730 F owner')
        # Preserve the original graph's capture counters. Share only the two explicitly
        # allocated buffers. Replay is serialized by the owning lane's NPU stream.
        self.ring=copy(base.workspace253)
        self.ring.calls=0
        self.outer=implementation('B',self.ring,self.t)
        self.inner=Grid(self.t,self.p,self.ring)

    def __call__(self,enc,x):
        need(enc is self.enc,'encoder owner changed')
        h=enc.layers[0].self_attn_layer_norm(x)
        for i,(layer,params) in enumerate(zip(enc.layers,self.f.params)):
            if i==self.lo:
                del h
                x,detail=self.p.compact(self.t,x)
                h=layer.self_attn_layer_norm(x)
            if i==self.hi:
                del h
                x=self.p.restore(self.t,x,detail)
                del detail
                h=layer.self_attn_layer_norm(x)
            if self.lo<=i<self.hi:
                m=layer.self_attn
                q,k,v=m.q_proj(h)*m.scaling,m.k_proj(h),m.v_proj(h)
                del h
                a=m.out_proj(self.inner.att(q,k,v))
                del q,k,v
                r,z=self.inner(x,a,params[0][1],0)
                del x,a
                b=layer.fc2(layer.activation_fn(layer.fc1(z)))
                del z
                x,h=self.inner(r,b,params[1][1],1)
            else:
                a=self.outer(layer.self_attn,hidden_states=h)[0]
                del h
                r,y=self.direct.step('F',i,x,a,self.ring)
                del x,a
                b=layer.fc2(y)
                del y
                x,h=self.f.op(r,b,params[1][1],1)
                separate(x,h,self.ring.s,self.ring.p,b)
            del r,b
        need(tuple(h.shape)==(1,FULL,1280),'decoder requires full encoder output')
        return h

def capture(lane,w,revision=False):
    from trunk182 import BodyGraph
    b=Compact(lane,w,revision)
    count=b.hi-b.lo
    ref=lane.graph
    # Startup is serialized by the parent. The CPU/MIX comparison is per model + geometry.
    cache=vars(lane.factory211).setdefault('_probes751',{})
    if w not in cache:cache[w]=b.inner.probes(b.f.params)
    b.inner.mc=b.inner.nc=0
    g=BodyGraph(b.enc,b.t,body=b)
    need((b.ring.calls,b.inner.mc,b.inner.nc)==(2*(32-count),2*count,4*count) and ref.workspace253.calls==64,
         'expected two complete encoder forwards')
    need(g.owner==ref.owner and g.stream==ref.stream and g.graph.pool()!=ref.graph.pool()
         and b.ring.ptr==ref.workspace253.ptr and ref.workspace253.s is b.ring.s
         and ref.workspace253.p is b.ring.p,'wrong graph ownership')
    g.compact751=b
    return g,cache[w]
