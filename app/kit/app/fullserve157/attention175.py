"""Encoder-only B1 full-window research adapters. No model-global attention config change."""
from contextlib import contextmanager
from types import MethodType

def require(ok,label):
    if not ok:raise ValueError(label)

from model_shape import ABI, PROMPT, SLOTS
from kernel_layout import NATIVE as TILE
def implementation(mode,ops,torch,*,tile=TILE,widths=(1,),projection=None):
    def forward(m,hidden_states,key_value_states=None,past_key_values=None,attention_mask=None,
                layer_head_mask=None,output_attentions=False,cache_position=None,**kw):
        require(not kw and not output_attentions and key_value_states is None and past_key_values is None and
                layer_head_mask is None and attention_mask is None and cache_position is None and
                not m.training and not torch.is_grad_enabled(),'only unmasked encoder self-attention')
        h=hidden_states
        batch=h.shape[0]
        require(batch in widths and h.shape==(batch,tile.rows,tile.hidden)
                and h.dtype==torch.float16,'full FP16 1500')
        if projection is None:
            q=m.q_proj(h)*m.scaling
            k=m.k_proj(h)
            v=m.v_proj(h)
        else:
            q,k,v=projection(m,h)
        if mode=='FA':
            # q has already been scaled. The encoder is dense, noncausal and
            # unmasked. Only the attention output is used during inference.
            y=ops.npu_fusion_attention(q,k,v,tile.heads,'BSH',scale=1.,keep_prob=1.,
                                       inner_precise=0,sparse_mode=0)[0]
        elif mode=='B':
            y=ops.npu_fused_infer_attention_score(q,k,v,num_heads=tile.heads,input_layout='BSH',
                                                   scale=1.,inner_precise=0)[0]
        else:
            a,b,c=[t.view(batch,tile.rows,tile.heads,tile.head_size).transpose(1,2).contiguous()for t in (q,k,v)]
            y=torch.nn.functional.scaled_dot_product_attention(a,b,c,attn_mask=None,dropout_p=0.,
                is_causal=False,scale=1.).transpose(1,2).contiguous().view(batch,tile.rows,tile.hidden)
        require(y.shape==h.shape and y.dtype==q.dtype and y.device==h.device,'attention output')
        return m.out_proj(y),None
    return forward

@contextmanager
def route(enc,mode,ops,torch):
    require(mode in ('A','B','S'),'unknown mode')
    if mode=='A':
        yield
        return
    ms=[layer.self_attn for layer in enc.layers]
    require(len(ms)==len(set(ms))==TILE.enc_depth and all(not m.training and m.num_heads==TILE.heads and m.head_dim==TILE.head_size and
        m.scaling==ABI.enc_head**-0.5 and 'forward' not in vars(m) and not m.is_causal for m in ms),'encoder B1')
    fn=implementation(mode,ops,torch)
    active=[]
    try:
        for m in ms:
            m.forward=MethodType(fn,m)
            active.append(m)
        yield
    finally:
        for m in active:del m.forward
