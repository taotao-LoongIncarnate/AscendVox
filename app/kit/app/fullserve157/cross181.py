import contextlib,torch as t
from transformers.models.whisper import modeling_whisper as wh
from attention175 import require as check
from model_shape import ABI, PROMPT, SLOTS
from kernel_layout import NATIVE as TILE
class Cross:
    def __init__(self,decoder,op):
        self.original=wh.eager_attention_forward
        self.layers={layer.encoder_attn:i for i,layer in enumerate(decoder.layers)}
        self.calls=[0]*len(self.layers)
        self.op=op
    def attention(self,module,q,k,v,attention_mask,*args,**kw):
        if module not in self.layers or q.shape[2]!=1:
            return self.original(module,q,k,v,attention_mask,*args,**kw)
        check(not args and not module.training and attention_mask is None and
              kw.get('scaling')==1.0 and kw.get('dropout')==0 and kw.get('head_mask') is None
              and not kw.get('output_attentions'),'unsupported incremental attention')
        nh,dim=module.num_heads,module.head_dim
        check(q.shape==(1,nh,1,dim) and k.shape==v.shape==(1,nh,TILE.rows,dim) and
              q.dtype==k.dtype==v.dtype==t.float16 and q.device==k.device==v.device and
              all(y.is_contiguous() for y in (q,k,v)),'cross input layout')
        if q.device.type=='npu':check((nh,dim)==(TILE.dec_heads,TILE.head_size),'expected D64')
        self.calls[self.layers[module]]+=1
        # Whisper has already applied q_proj * scaling in FP16. K and V are the complete P4 cache.
        z=self.op(q,k,v,atten_mask=None,num_heads=nh,scale_value=1.0,input_layout='BNSD',inner_precise=0)
        check(z.shape==q.shape and z.dtype==q.dtype and z.device==q.device,'cross output')
        return z.transpose(1,2).contiguous(),None
    @contextlib.contextmanager
    def select(self,active):
        check(wh.eager_attention_forward is self.original,'concurrent attachment')
        if active:wh.eager_attention_forward=self.attention
        try:yield
        finally:wh.eager_attention_forward=self.original

