"""Encoder-only experiments. Never change the model config, attention masks or Q scaling."""
from contextlib import contextmanager
from attention175 import route,require
class Dense:
    def __init__(self,ops,choice):self.ops=ops;self.choice=choice
    def npu_fused_infer_attention_score(self,q,k,v,**kw):
        require(kw==dict(num_heads=20,input_layout='BSH',scale=1.,inner_precise=0),'attention contract')
        if self.choice=='T':
            seq=(1500,)
            xs=[a.view(1500,20,64)for a in (q,k,v)]
            z=self.ops.npu_fusion_attention(*xs,20,'TND',scale=1.,keep_prob=1.,gen_mask_parallel=False,
                        sync=True,actual_seq_qlen=seq,actual_seq_kvlen=seq)[0]
        elif self.choice=='S':
            xs=[a.view(1,1500,20,64)for a in (q,k,v)]
            z=self.ops.npu_fused_infer_attention_score(*xs,num_heads=20,input_layout='BSND',scale=1.,inner_precise=0)[0]
        else:raise ValueError(self.choice)
        return (z.view(1,1500,1280),)
def clip(t,x,alt):
    if alt:return t.nn.functional.hardtanh(x,-64504.,64504.)
    return t.clamp(x,min=-64504.,max=64504.)
def norm(ops,m,r,zero):
    # Preserve the first rounding explicitly. This addition is an identity on finite r.
    return ops.npu_add_layer_norm(r,zero,m.weight,m.bias,epsilon=m.eps,additional_output=True)[0]
@contextmanager
def strategy(t,ops,enc,choice,zero):
    require(choice in ('A','R','T','S','Z','H','HZ'),'unknown mode')
    live=[]
    def replace(m,fn):
        require('forward' not in vars(m) and not m.training,'override installed')
        m.forward=fn
        live.append(m)
    def layer(m):
        def hit(x,attention_mask,layer_head_mask=None,output_attentions=False):
            require(attention_mask is None and layer_head_mask is None and not output_attentions,'full eval')
            a=m.self_attn(hidden_states=m.self_attn_layer_norm(x))[0]
            r=x+a
            y=m.fc2(m.activation_fn(m.fc1(m.final_layer_norm(r))))
            return (clip(t,r+y,True),None)
        return hit
    with route(enc,'B',Dense(ops,choice)if choice in ('S','T')else ops,t):
        try:
            if 'Z' in choice:
                for m in [v for l in enc.layers for v in (l.self_attn_layer_norm,l.final_layer_norm)]+[enc.layer_norm]:
                    replace(m,lambda r,m=m:norm(ops,m,r,zero))
            if 'H' in choice:
                for m in enc.layers:replace(m,layer(m))
            yield
        finally:
            for m in reversed(live):del m.forward
