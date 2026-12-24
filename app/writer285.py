"""A pure layout operation for the fixed four-position self cache. Only during cold capture."""
from contextlib import contextmanager
from types import SimpleNamespace,FunctionType
import ctypes as ct

def need(ok,msg):
    if not ok:raise RuntimeError('P285 '+msg)

class Writer:
    def __init__(self,t,ops,lib):
        self.t=t
        self.ops=ops
        self.lib=ct.CDLL(str(lib.resolve(strict=True)))
        self.call=self.lib.heads285_launch
        self.call.argtypes=[ct.c_void_p]*9
        self.call.restype=ct.c_int
        self.count=0

    def __call__(self,q,k,v,page,row):
        t=self.t
        heads=[x.new_empty((1,20,4,64)) for x in (q,k,v)]
        tensors=[q,k,v,*heads,page.keys,page.values]
        ptr=[]
        for j,x in enumerate(tensors):
            shape=(1,4,1280)if j<3 else ((1,20,4,64)if j<6 else (1,20,260,64))
            need(x.shape==shape and x.device==q.device and x.device.type=='npu' and
                 x.dtype==t.half and x.is_contiguous() and x.data_ptr()%32==0 and
                 int(self.ops.get_npu_format(x))in(0,2)and
                 (j<6 or x.storage_offset()==row*20*260*64) and
                 x.untyped_storage().nbytes()>=(x.storage_offset()+x.numel())*2,
                 f'operand j={j} shape={tuple(x.shape)} dtype={x.dtype} fmt={int(self.ops.get_npu_format(x))} offset={x.storage_offset()} row={row} contiguous={x.is_contiguous()} align={x.data_ptr()%32}')
            ptr.append(x.data_ptr())
        need(len(set(ptr))==8 and self.call(t.npu.current_stream().npu_stream,*ptr)==0,'copy launch')
        self.count+=1
        return heads

def body(s,h,ids):
    # Identical to bridge126.body apart from removing the separate self-cache zero sweep.
    from _full157 import bridge126 as p4
    p4.reset(s)
    s.done.zero_()
    s.pos.fill_(4)
    y=s.forward(ids,h,s.prefix_pos,s.prefix_mask)
    raw=s.unmasked
    need(p4.valid(s),'cross flags')
    s.tokens[3].copy_(s.choose(y,first=True))
    return y,raw

@contextmanager
def bind(s,writer):
    from transformers.models.whisper.modeling_whisper import eager_attention_forward
    self_pages=list(s.cache.self_attention_cache.layers)
    dec=s.decoder
    row=s.t208_row
    need(s.b==1 and s.p==4 and s.length==260 and s.sealed and not s.recording and 0<=row<5
         and not dec.training and len(dec.layers)==len(self_pages)==32,'scope')
    order=[]
    saved=[]
    count=writer.count
    def one(m,i):
        page=self_pages[i]
        def call(hidden_states,key_value_states=None,past_key_values=None,attention_mask=None,
                 layer_head_mask=None,output_attentions=False,cache_position=None,**kw):
            need(s.recording and s.live==4 and not kw and i==len(order)%32 and
                 hidden_states.shape==(1,4,1280) and key_value_states is None and not output_attentions
                 and layer_head_mask is None and cache_position is s.prefix_pos and
                 past_key_values is s.cache and attention_mask.shape==(1,1,4,4),'self branch')
            order.append(i)
            # Keep all three HF projections, scaling in its original dtype, and the original eager arithmetic.
            q=m.q_proj(hidden_states)*m.scaling
            k=m.k_proj(hidden_states)
            v=m.v_proj(hidden_states)
            a,b,c=writer(q,k,v,page,row)
            y,w=eager_attention_forward(m,a,b,c,attention_mask,dropout=0.0,scaling=1.0,
                                        output_attentions=False,head_mask=None)
            return m.out_proj(y.reshape(1,4,-1).contiguous()),w
        return call
    try:
        for i,l in enumerate(dec.layers):
            m=l.self_attn
            need(m.layer_idx==i and not m.training and 'forward'not in vars(m) and
                 m.config._attn_implementation=='eager'and m.scaling==.125 and
                 m.k_proj.bias is None and (m.num_heads,m.head_dim)==(20,64),'projection contract')
            m.forward=one(m,i)
            saved.append(m)
        yield
        need(order==list(range(32))*4 and writer.count-count==128,'copy coverage')
    finally:
        for m in reversed(saved):del m.forward

def capture(d,s,h,pp,arm,writer):
    from body279 import scope
    from producer241 import Producer
    old=s.prefix241['O']
    bank=s.dynamic.op.bank
    fuse=s.dynamic.fuse249
    producer=Producer(old.bank241,s)
    # Keep original warmup, synchronization, mask, logits and replay implementation. No global patch.
    base=d.Prefix.__init__
    local=FunctionType(base.__code__,dict(base.__globals__,p4=SimpleNamespace(body=body)),
                       base.__name__,base.__defaults__,base.__closure__)
    class NewPrefix(d.Prefix):
        __init__=local
    with producer.capture('O'),scope(s,arm,fuse,bank),bind(s,writer):
        g=NewPrefix(s,h,pp)
    g.owner279=(bank,fuse)
    g.bank241=old.bank241
    g.writer285=writer
    return g
