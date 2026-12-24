"""Encoder-only B1 full-window research adapters. No model-global attention config change."""
from contextlib import contextmanager
from types import MethodType

def require(ok,label):
    if not ok:raise ValueError(label)

def implementation(mode,ops,torch):
    def forward(m,hidden_states,key_value_states=None,past_key_values=None,attention_mask=None,
                layer_head_mask=None,output_attentions=False,cache_position=None,**kw):
        require(not kw and not output_attentions and key_value_states is None and past_key_values is None and
                layer_head_mask is None and attention_mask is None and cache_position is None and
                not m.training and not torch.is_grad_enabled(),'only unmasked encoder self-attention')
        h=hidden_states
        require(h.shape==(1,1500,1280) and h.dtype==torch.float16,'full FP16 1500')
        q=m.q_proj(h)*m.scaling
        k=m.k_proj(h)
        v=m.v_proj(h)
        if mode=='B':
            y=ops.npu_fused_infer_attention_score(q,k,v,num_heads=20,input_layout='BSH',
                                                   scale=1.,inner_precise=0)[0]
        else:
            a,b,c=[t.view(1,1500,20,64).transpose(1,2).contiguous()for t in (q,k,v)]
            y=torch.nn.functional.scaled_dot_product_attention(a,b,c,attn_mask=None,dropout_p=0.,
                is_causal=False,scale=1.).transpose(1,2).contiguous().view(1,1500,1280)
        require(y.shape==h.shape and y.dtype==q.dtype,'attention output')
        return m.out_proj(y),None
    return forward

@contextmanager
def route(enc,mode,ops,torch):
    require(mode in ('A','B','S'),'unknown mode')
    if mode=='A':
        yield
        return
    ms=[layer.self_attn for layer in enc.layers]
    require(len(ms)==len(set(ms))==32 and all(not m.training and m.num_heads==20 and m.head_dim==64 and
        m.scaling==.125 and 'forward' not in vars(m) and not m.is_causal for m in ms),'encoder B1')
    fn=implementation(mode,ops,torch)
    active=[]
    try:
        for m in ms:
            m.forward=MethodType(fn,m)
            active.append(m)
        yield
    finally:
        for m in active:del m.forward
