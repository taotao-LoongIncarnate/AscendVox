"""Encoder-only FC1/GELU direct path. No row pairing, no changes to the model or to its FC2."""
from pathlib import Path
import ctypes as ct
from reuse640 import ONE,need,separate,norm640

def raw(t,ops,x,n):
    need(x.numel()==n and x.device.type=='npu'and x.dtype==t.float16 and x.is_contiguous()and
        x.data_ptr()%32==0 and x.untyped_storage().nbytes()-x.storage_offset()*2>=n*2 and
        ops.get_npu_format(x)in(0,2),'bad layout')
    return x.data_ptr()
MODES={'F':0,'P':2,'R':3}

from model_shape import ABI, PROMPT, SLOTS
from kernel_layout import NATIVE as TILE
class Direct:
    """One checked library per immutable X398 factory. No stream or scratch shared between lanes."""
    def __init__(self,base,library):
        from adapter398 import BINARY,X398
        self.base,self.t,self.ops=base,base.t,base.ops
        need(type(base)is X398 and BINARY=='67117953b8c8ceaf155e92345ef8d1392ad3f3b732f5e0ba1283962dd7bceb49'
             and self.t.npu.get_device_name(0)=='Ascend910B3','X20 B3 only')
        self.lib=ct.CDLL(str(Path(library).resolve(strict=True)))
        self.mid,self.up=self.lib.ln692_launch,self.lib.mlp692_launch
        for f in [self.mid,self.up]:
            f.argtypes=[ct.c_void_p]*6+[ct.c_int]
            f.restype=ct.c_int
    def prepare(self,owner,code):
        need(code in MODES and owner.layer_norm is self.base.last and len(owner.layers)==len(self.base.layers)==TILE.enc_depth
             and all(x is y for x,y in zip(owner.layers,self.base.layers)),'FP16 owner')
        need(not owner.training and owner.config.activation_function=='gelu','encoder GELU')
        return dict(arm=code,precision='FP16',attention='X20',fc1='native_weight',mode='reuse',
                    added_weight_bytes=0,fc1_ring_bytes=2*TILE.fc1_elements,per_lane_scratch_bytes=4*TILE.attention_elements)
    def step(self,code,i,x,a,ring,proof=None):
        t,ops,base=self.t,self.ops,self.base
        kind=MODES[code]
        f=base.layers[i].fc1
        wb=base.params[i][0][1]
        y=ring.s.view(-1)[:TILE.rows*TILE.ff].view(1,TILE.rows,TILE.ff)
        p=ring.p.view(-1)
        n=TILE.padded if kind>=2 else TILE.rows
        zsize=n*TILE.hidden
        r,z=p[:ONE].view_as(x),p[ONE:ONE+zsize].view(1,n,TILE.hidden)
        scratch=p[ONE+zsize:ONE+zsize+TILE.fc1_elements]
        stream=t.npu.current_stream().npu_stream
        if kind<2:r,z=norm640(t,ops,base.op.call,x,a,wb,ring.p)
        else:
            separate(x,a,wb,r,z)
            args=[raw(t,ops,v,N)for v,N in zip((x,a,wb,r,z),(ONE,ONE,2*TILE.hidden,ONE,zsize))]
            need(self.mid(stream,*args,kind)==0,'LN to panel')
        w=f.weight
        need(tuple(w.shape)==(TILE.ff,TILE.hidden)and tuple(f.bias.shape)==(TILE.ff,) and
             all(q.device==x.device for q in (a,wb,w,f.bias,y,scratch)),'FC1 operands')
        separate(r,z,w,f.bias,y,scratch)
        args=[raw(t,ops,v,N)for v,N in zip((z,w,f.bias,y,scratch),(zsize,TILE.ff*TILE.hidden,TILE.ff,TILE.rows*TILE.ff,TILE.fc1_elements))]
        need(self.up(stream,*args,4*kind)==0,'FC1 direct GELU')
        if proof is not None:proof.extend([r,z,y])
        return r,y
    def graph(self,arm,Graph,enc):
        info=self.prepare(enc,arm)
        from factory253 import Ring253
        from attention175 import implementation
        t=self.t
        need(t.is_inference_mode_enabled(),'capture only in inference mode')
        ring=Ring253(t,self.ops,self.base.launch,enc.conv1.weight.device)
        attention=implementation('B',ring,t)
        def body(owner,x):
            need(owner is enc,'owner changed')
            h=enc.layers[0].self_attn_layer_norm(x)
            for i,(l,p)in enumerate(zip(enc.layers,self.base.params)):
                a=attention(l.self_attn,hidden_states=h)[0]
                del h
                r,y=self.step(arm,i,x,a,ring)
                del x,a
                b=l.fc2(y)
                del y
                x,h=self.base.op(r,b,p[1][1],1)
                separate(x,h,ring.s,ring.p,b)
                del r,b
            return h
        g=Graph(enc,t,body=body)
        need(ring.calls==2*len(enc.layers),'MIX call count')
        g.fused_owner207=self.base
        g.workspace253=ring
        g.direct692=self
        g.alias640=info
        return g
