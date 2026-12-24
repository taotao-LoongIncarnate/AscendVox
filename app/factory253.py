"""I264 full-window encoder only. One explicit process choice, no runtime routing or fallback.
Copy this module and the pinned tiles253.so beside factory207.py. Preserve E175 B on the outer owner.
"""
import ctypes as ct
import hashlib,os
from pathlib import Path
from functools import partial
from types import SimpleNamespace
from factory207 import Factory207
from fuse204 import fused
from attention175 import implementation
from trunk182 import check

LIB253='50da0e685303aae870477fa7d4171a4301174e9dd2aa6d26ff7794a3b1f38af8'
from model_shape import ABI, PROMPT, SLOTS
from kernel_layout import NATIVE as TILE
N253=TILE.attention_elements
SHAPE=(1,TILE.rows,TILE.hidden)

class Original253(Factory207):
    def audit253(self,graphs):
        check(all(g.fused_owner207 is self and not hasattr(g,'workspace253')for g in graphs),'unexpected workspace')
        return dict(mode='FIA0',graphs=len(graphs),scratch_bytes=0)

class Ring253:
    def __init__(self,t,ops,launch,device):
        self.t=t
        self.launch=launch
        self.fmt=ops.get_npu_format
        self.s=t.empty(TILE.attention_shape,device=device,dtype=t.float16)
        self.p=t.empty_like(self.s)
        self.ptr=(self.s.data_ptr(),self.p.data_ptr())
        self.calls=0
        check(self.ptr[0]!=self.ptr[1]and all(z.numel()==N253 and self.valid(z)for z in(self.s,self.p)),'scratch layout')

    def valid(self,x):
        return (x.device==self.s.device and x.device.type=='npu'and x.dtype==self.t.float16
                and x.is_contiguous()and self.fmt(x)in(0,2)and x.data_ptr()%32==0)

    def npu_fused_infer_attention_score(self,q,k,v,**kwargs):
        check(kwargs==dict(num_heads=TILE.heads,input_layout='BSH',scale=1.,inner_precise=0),'expected E175 B')
        check(all(tuple(x.shape)==SHAPE and self.valid(x)for x in(q,k,v)),'QKV layout')
        y=self.t.empty_like(q)
        a=(q.data_ptr(),k.data_ptr(),v.data_ptr(),*self.ptr,y.data_ptr())
        check(self.valid(y)and len(set(a))==6,'FA253 buffer alias')
        check(self.launch(self.t.npu.current_stream().npu_stream,*a,5)==0,'FA253D launch')
        self.calls+=1
        return (y,)

class Mixed253(Factory207):
    def __init__(self,enc,t,ops,proof):
        super().__init__(enc,t,ops,proof)
        self.ops=ops
        path=Path(__file__).resolve().with_name('tiles253.so')
        check(hashlib.sha256(path.read_bytes()).hexdigest()==LIB253,'FA253D library')
        self.lib=ct.CDLL(str(path))
        self.launch=self.lib.fa253_launch
        self.launch.argtypes=[ct.c_void_p]*7+[ct.c_int]
        self.launch.restype=ct.c_int

    def build(self,Graph,enc):
        check(len(enc.layers)==TILE.enc_depth and all(x is y for x,y in zip(enc.layers,self.layers))
              and enc.layer_norm is self.last,'model mismatch')
        check(self.t.is_inference_mode_enabled() and not enc.training,'capture in eval')
        # Allocate within this lane. BodyGraph orders the capture stream after the current stream.
        ring=Ring253(self.t,self.ops,self.launch,enc.conv1.weight.device)
        call=implementation('B',ring,self.t)
        # The model layers are shared. Give fused() a local view without rebinding any forward.
        view=SimpleNamespace(layers=tuple(SimpleNamespace(
            self_attn=partial(call,l.self_attn),self_attn_layer_norm=l.self_attn_layer_norm,
            fc1=l.fc1,activation_fn=l.activation_fn,fc2=l.fc2) for l in self.layers))
        def body(owner,x):
            check(owner is enc,'switched encoder')
            return fused(self.t,view,x,self.op,self.params)
        graph=Graph(enc,self.t,body=body)
        check(ring.calls==2*TILE.enc_depth,'expected one warmup and one capture of 32 layers')
        graph.fused_owner207=self
        graph.workspace253=ring
        return graph

    def audit253(self,graphs):
        addr=[p for g in graphs for p in g.workspace253.ptr]
        check(len(set(addr))==len(graphs)*2 and all(g.fused_owner207 is self for g in graphs),'cross-lane alias')
        check(all(g.workspace253.calls==2*TILE.enc_depth for g in graphs),'unexpected eager execution')
        return dict(mode='MIX',library=LIB253,graphs=len(graphs),private_buffers=len(set(addr)),
                    scratch_bytes=len(graphs)*4*N253,calls=[g.workspace253.calls for g in graphs])

def choose253():
    mode=os.environ['FA253_MODE']
    check(mode in ('FIA0','MIX'),'unknown FA253_MODE')
    return Mixed253 if mode=='MIX'else Original253

