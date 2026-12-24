"""One contiguous QKV projection. Consume three disjoint regions via the unchanged self174 ABI."""
from contextlib import contextmanager
from types import FunctionType
import torch as t
import _body174 as d
from _full157.memory52 import check

from model_shape import ABI, PROMPT, SLOTS
from kernel_layout import NATIVE as TILE
def pack(decoder):
    params=[]
    for layer in decoder.layers:
        m=layer.self_attn
        q,k,v=m.q_proj,m.k_proj,m.v_proj
        check(all(x.weight.shape==(TILE.hidden,TILE.hidden) and x.weight.dtype==t.half for x in (q,k,v))
              and q.bias is not None and k.bias is None and v.bias is not None,'projection geometry')
        w=t.cat((q.weight,k.weight,v.weight),0).contiguous()
        b=t.cat((q.bias,t.zeros_like(q.bias),v.bias),0).contiguous()
        params.append((w,b))
    return tuple(params)

def verify(decoder,params):
    total=0
    for layer,(w,b) in zip(decoder.layers,params,strict=True):
        m=layer.self_attn
        for i,p in enumerate((m.q_proj,m.k_proj,m.v_proj)):
            j=slice(i*TILE.hidden,(i+1)*TILE.hidden)
            for a,u in ((w[j],p.weight),(b[j],p.bias if i!=1 else t.zeros_like(m.v_proj.bias))):
                check(t.equal(a.cpu().view(t.int16),u.cpu().view(t.int16)),'weight concatenation')
        total+=(w.numel()+b.numel())*w.element_size()
    return total

def regions(qkv):
    check(qkv.shape==(1,1,3*TILE.hidden) and qkv.dtype==t.half and qkv.is_contiguous()
          and qkv.storage_offset()==0 and qkv.data_ptr()%32==0,'packed geometry')
    p=qkv.data_ptr()
    stride=TILE.hidden*qkv.element_size()
    check(3*stride<=qkv.untyped_storage().nbytes(),'storage capacity')
    return (p,p+stride,p+2*stride)

class Packed:
    def __init__(self,original,params):
        self.original=original
        self.params=params

    def __call__(self,qkv,keys,values,pos,done):
        pp=regions(qkv)
        device=t.device('npu',t.npu.current_device())
        check(qkv.device==device and int(self.original.format(qkv)) in (0,2),'packed physical format')
        y=t.empty((1,1,TILE.hidden),dtype=t.half,device=qkv.device)
        ptr=list(pp)
        for i,x in enumerate((y,keys,values,pos,done)):
            shape=((1,1,TILE.hidden),(1,TILE.dec_heads,TILE.cache_length,TILE.head_size),(1,TILE.dec_heads,TILE.cache_length,TILE.head_size),(1,),(1,))[i]
            dtype=t.half if i<3 else (t.long if i==3 else t.bool)
            check(x.shape==shape and x.dtype==dtype and x.device==device and x.storage_offset()==0 and
                  x.is_contiguous() and x.data_ptr()%32==0,'kernel geometry')
            if i<3:check(int(self.original.format(x)) in (0,2),'kernel physical format')
            ptr.append(x.data_ptr())
        check(len(set(ptr))==8 and len({x.untyped_storage().data_ptr()for x in (qkv,y,keys,values,pos,done)})==6,'alias')
        check(self.original.call(t.npu.current_stream().npu_stream,*ptr)==0,'kernel submission')
        return y

def bind(s,m,op,i,trace):
    cache=d.p4.layers(s)[i]
    def call(hidden_states,key_value_states=None,past_key_values=None,attention_mask=None,
             layer_head_mask=None,output_attentions=False,cache_position=None,**kwargs):
        check(key_value_states is None and past_key_values is s.cache and cache_position is s.pos
              and not output_attentions and layer_head_mask is None and m.layer_idx==i
              and m.scaling==ABI.head**-0.5 and hidden_states.shape==(1,1,TILE.hidden),'wrong call')
        check(s.engine.acc.current_stream()==s.stream,'wrong stream')
        trace.append(i)
        qkv=t.nn.functional.linear(hidden_states,*op.params[i])
        value=op(qkv,cache.keys,cache.values,cache_position,s.done)
        return m.out_proj(value),None
    return call

@contextmanager
def patch(s,op):
    saved=[];trace=[]
    try:
        for i,l in enumerate(s.decoder.layers):
            m=l.self_attn
            check('forward' not in vars(m),'unexpected replacement')
            saved.append(m)
            m.forward=bind(s,m,op,i,trace)
        yield trace
    finally:
        for m in saved:del m.forward

class PackedGraph:
    # Same dynamic capture, warm-ups, stream, mask and output handling as D.
    __init__=FunctionType(d.Dynamic.__init__.__code__,dict(vars(d),patch=patch))


def capture(s,op,params=None):
    """Call once, in the owner's existing capture-only cross.select context."""
    from time import perf_counter
    start=perf_counter()
    if params is None:params=pack(s.decoder)
    s.engine.sync()
    pack_s=perf_counter()-start
    count=sum((w.numel()+b.numel())*w.element_size()for w,b in params)
    graph=PackedGraph(s,Packed(op,params))
    check(graph.op.params is params and len(params)==len(s.decoder.layers),'packed lifetime')
    return graph, dict(projection='QKV',packed_bytes=count,pack_s=pack_s,
                       packed_layers=len(params),k_bias='positive_zero')
