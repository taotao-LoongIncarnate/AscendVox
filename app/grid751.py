"""I399. Shape-specific middle stages with a dense QK/V mix, fixed mass, and fused residual LN."""
import ctypes as ct
from plan751 import FULL

from model_shape import ABI, PROMPT, SLOTS
from kernel_layout import NATIVE as TILE
class Grid:
    def __init__(self,t,p,ring):
        w=p.width
        from check751 import library
        so=library(w)
        self.lib=ct.CDLL(str(so))
        self.mix=getattr(self.lib,f'att{w}_launch')
        self.mix.argtypes=[ct.c_void_p]*7
        self.mix.restype=ct.c_int
        self.norm=getattr(self.lib,f'norm{w}_launch')
        self.norm.argtypes=[ct.c_void_p]*6+[ct.c_int]
        self.norm.restype=ct.c_int
        self.t,self.p,self.ring=t,p,ring
        self.shape=(1,w,TILE.hidden)
        assert ring.s.numel()>=40*128*w and ring.p.numel()==ring.s.numel()
        self.mc=self.nc=0
    def pointers(self,values,ln=False):
        assert self.t.is_inference_mode_enabled()
        for i,z in enumerate(values):
            shape=(2,TILE.hidden) if ln and i==2 else self.shape
            assert tuple(z.shape)==shape and self.ring.valid(z)
        return tuple(z.data_ptr() for z in values)
    def att(self,q,k,v):
        y=self.t.empty_like(q)
        a=(*self.pointers((q,k,v)),*self.ring.ptr,*self.pointers((y,)))
        assert len(set(a))==6
        if self.mix(self.t.npu.current_stream().npu_stream,*a): raise RuntimeError('MIX launch')
        self.mc+=1
        return y
    def __call__(self,x,z,wb,mode):
        r,y=self.t.empty_like(x),self.t.empty_like(x)
        a=self.pointers((x,z,wb,r,y),True)
        if self.norm(self.t.npu.current_stream().npu_stream,*a,mode):raise RuntimeError('LN launch')
        self.nc+=1
        return r,y
    def probes(self,params):
        # Check the static multiplicity and packed order. A partial tile cannot read the next head.
        import numpy as np
        p,t=self.p,self.t
        q=self.ring.s.new_zeros(self.shape)
        k,v=q.clone(),q.clone()
        v[:,p.head:p.head+p.blocks]=1.
        ref=(p.end-p.head)/FULL
        y=self.att(q,k,v).cpu().numpy().astype(np.float32)
        mass=float(abs(y-ref).max())
        assert mass<.002,(p,mass)
        rng=np.random.default_rng(399+p.width)
        cpu=[(rng.standard_normal(self.shape)*scale).astype('float16') for scale in (.125,1.,.3)]
        xs=[t.from_numpy(xx).to(q.device)for xx in cpu]
        a=self.att(*xs).cpu().numpy().reshape(p.width,TILE.heads,TILE.head_size).astype(np.float32)
        assert np.isfinite(a).all()
        dif=[]
        for h in (0,8,19):
            f,g,j=[b.reshape(p.width,TILE.heads,TILE.head_size)[:,h].astype(np.float32) for b in cpu]
            z=f@g.T
            z[:,p.head:p.head+p.blocks]+=p.bias
            prob=np.exp(z-z.max(1,keepdims=True))
            dif.append(float(abs((prob/prob.sum(1,keepdims=True))@j-a[:,h]).max()))
        assert max(dif)<.01,(p,dif)
        norm=[]
        for mode,(m,wb) in enumerate(params[0]):
            r,z=self(xs[1],xs[2],wb,mode)
            x=xs[1]+xs[2]
            if mode:x=t.clamp(x,min=-64504.,max=64504.)
            assert np.array_equal(x.cpu().numpy(),r.cpu().numpy())
            d=(m(x).float()-z.float()).abs().max().item()
            assert d<.01,d
            norm.append(d)
        return dict(mass=mass,attention_diff=dif,norm_diff=norm)

