"""Capture-only P4 extension on a qualified slot. Neither the lane nor a model forward is hot-swapped."""
from contextlib import contextmanager

def need(q,why):
    if not q:raise RuntimeError('P279 '+why)

def sites(layer):
    # No self QKV repacking. K has no bias. Keep the original FC2 and all attention.
    return (layer.self_attn.out_proj,layer.encoder_attn.q_proj,layer.encoder_attn.out_proj,layer.fc1)

def flat(x):
    need(tuple(x.shape)==(1,4,1280) and x.is_contiguous(),'not one contiguous four-position operand')
    return x.view(4,1,1280)

def rn(op,x,y,j):
    r,h=op(flat(x),flat(y),j)
    return r.view_as(x),h.view_as(x)

def linear(bank,x,i,j):
    need(1<=j<=4,'projection role')
    return bank.apply(i,j,flat(x)).view(1,4,5120 if j==4 else 1280)

@contextmanager
def scope(s,arm,op,bank):
    """Attach in the same cold start thread inside producer.capture('O'), before a worker owns the slot."""
    need(arm in ('R','N','C','U'),'arm')
    norm=arm in ('N','U')
    project=arm in ('C','U')
    d=s.decoder
    need(d is op.decoder is bank.decoder and len(d.layers)==32 and not d.training and
         s.b==1 and s.p==4 and s.length==260 and s.sealed and not s.recording,'geometry or owner')
    installed=[];layers=[];calls=[];handoff=[]
    def patch(m,fn):
        need('forward' not in vars(m) and not m.training,'busy decoder or training')
        m.forward=fn
        installed.append(m)
    def projector(i,j):
        def apply(x):
            need(s.recording and s.live==4,'not P4')
            calls.append((i,j))
            return linear(bank,x,i,j)
        return apply
    def bind(layer,i):
        def run(hidden_states,attention_mask=None,encoder_hidden_states=None,encoder_attention_mask=None,
                layer_head_mask=None,cross_attn_layer_head_mask=None,past_key_values=None,
                output_attentions=False,use_cache=True,cache_position=None,**kw):
            x=hidden_states
            need(s.recording and s.live==4 and not kw and i==len(layers)%32 and
                 not output_attentions and layer_head_mask is None and cross_attn_layer_head_mask is None
                 and past_key_values is s.cache and cache_position is s.prefix_pos and
                 encoder_hidden_states.shape==(1,1500,1280) and x.shape==(1,4,1280),'decoder call')
            layers.append(i)
            if i:
                last,h=handoff.pop()
                need(x is last,'residual ownership')
            else:
                need(not handoff,'stale residual')
                h=layer.self_attn_layer_norm(x)
            y=layer.self_attn(hidden_states=h,past_key_values=past_key_values,attention_mask=attention_mask,
                layer_head_mask=layer_head_mask,output_attentions=output_attentions,cache_position=cache_position)[0]
            x,h=rn(op,x,y,3*i)
            y=layer.encoder_attn(hidden_states=h,key_value_states=encoder_hidden_states,
                attention_mask=encoder_attention_mask,layer_head_mask=cross_attn_layer_head_mask,
                past_key_values=past_key_values,output_attentions=output_attentions)[0]
            x,h=rn(op,x,y,3*i+1)
            x,h=rn(op,x,layer.fc2(layer.activation_fn(layer.fc1(h))),3*i+2)
            handoff.append((x,h))
            return (x,)
        return run
    def last(x):
        r,h=handoff.pop()
        need(x is r and len(layers)%32==0,'last residual')
        return h
    start=op.calls
    try:
        for i,l in enumerate(d.layers):
            if norm:patch(l,bind(l,i))
            if project:
                for j,m in enumerate(sites(l),1):
                    need(m.bias is not None,'bias required')
                    patch(m,projector(i,j))
        if norm:patch(d.layer_norm,last)
        yield
        need(not handoff and layers==list(range(32))*(4 if norm else 0) and
             calls==[(i,j) for i in range(32) for j in range(1,5)]*(4 if project else 0)
             and op.calls-start==(384 if norm else 0),'incomplete or reordered prefix')
    finally:
        for m in reversed(installed):del m.forward

def capture(d,s,h,pp,arm):
    from producer241 import Producer
    old=s.prefix241['O']
    producer=Producer(old.bank241,s)
    bank=s.dynamic.op.bank
    fuse=s.dynamic.fuse249
    need(old.s is s and s.engine.acc.get_device_name(0)=='Ascend910B3' and
         bank.params is s.dynamic.op.params,'binding')
    with producer.capture('O'),scope(s,arm,fuse,bank):
        g=d.Prefix(s,h,pp)
    g.bank241=old.bank241
    g.owner279=(bank,fuse)
    return g
