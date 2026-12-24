"""T-only independent K (no bias) and V (original bias) during sequential, private P4 capture.
The callable returned is exactly the parent's Prefix. No hooks survive capture.
"""
import torch as t
from contextlib import contextmanager

def need(ok,why):
    if not ok:raise ValueError('P4T '+why)

@contextmanager
def direct_writes(s,row,*,tiny=False):
    dst=list(s.cache.cross_attention_cache.layers)
    mods=[l.encoder_attn for l in s.decoder.layers]
    n=len(mods)
    heads,depth=mods[0].num_heads,mods[0].head_dim
    frames=dst[0].keys.shape[2]
    d=heads*depth
    dev=dst[0].keys.device
    if tiny:need(dev.type=='cpu','test fixture only')
    else:need((dev.type,n,heads,depth,frames)==('npu',32,20,64,1500),'target')
    ptrs=s.addresses()
    need(s.sealed and s.p==4 and s.b==1 and s.length==260 and not s.recording and
         type(row) is int and row in (0,1,2,3,4) and t.is_inference_mode_enabled() and
         not s.decoder.training and len(dst)==n and s.kv_ptrs==ptrs and len(set(ptrs))==4*n,
         'requires unserved slot')
    for i,(m,l) in enumerate(zip(mods,dst,strict=True)):
        need(m.layer_idx==i and (m.num_heads,m.head_dim)==(heads,depth) and
             m.k_proj.bias is None and m.v_proj.bias is not None and
             m.k_proj.weight.shape==m.v_proj.weight.shape==(d,d) and
             all(x.device==dev and x.dtype==t.float16 for x in (m.k_proj.weight,m.v_proj.weight,m.v_proj.bias))
             and all(x.is_contiguous() and x.storage_offset()==row*heads*frames*depth and x.shape==(1,heads,frames,depth)
                     and x.dtype==t.float16 and x.device==dev for x in (l.keys,l.values)),
             'decoder projections/cache geometry')
    trace=[]
    calls=[]
    def stage(mod,args,kw):
        need(s.live==4 and s.recording and mod is s.decoder and not args and kw['past_key_values'] is s.cache
             and kw['input_ids'].shape==(1,4) and kw['cache_position'] is s.prefix_pos and
             all(s.cache.is_updated.get(i) is False for i in range(n)) and s.addresses()==ptrs,'stale capture')
        h=kw['encoder_hidden_states']
        need(h.shape==(1,frames,d) and h.dtype==t.float16 and h.device==dev and h.is_contiguous(),'encoder')
        for m,l in zip(mods,dst):
            k=m.k_proj(h);v=m.v_proj(h)
            l.keys.copy_(k.view(1,frames,heads,depth).transpose(1,2))
            l.values.copy_(v.view(1,frames,heads,depth).transpose(1,2))
        for i in range(n):s.cache.is_updated[i]=True
        calls.append(1)
    def consumer(mod,args,kw):
        i=len(trace)%n
        need(mod is mods[i] and kw['past_key_values'] is s.cache and
             s.cache.is_updated[i] is True and kw['key_value_states'].shape==(1,frames,d),'consumer')
        trace.append(i)
    def proj(mod,args):
        need(len(trace)==len(calls)*n,'unexpected repeated projection')
    def no_update(*args,**kw):
        raise RuntimeError('unexpected second cross write')
    hooks=[];saved=[]
    try:
        hooks.append(s.decoder.register_forward_pre_hook(stage,with_kwargs=True))
        for m,l in zip(mods,dst):
            hooks.append(m.register_forward_pre_hook(consumer,with_kwargs=True))
            for mod in (m.k_proj,m.v_proj):hooks.append(mod.register_forward_pre_hook(proj))
            need('update' not in vars(l),'unexpected writer')
            l.update=no_update
            saved.append(l)
        yield
    finally:
        for l in saved:del l.update
        for hook in reversed(hooks):hook.remove()
    need(trace==list(range(n))*4 and len(calls)==4 and ptrs==s.addresses(),'capture count')


def layout(s,roots,slots,row):
    from cohort208 import verify
    need(type(row) is int and 0<=row<5 and len(slots)==5 and slots[row] is s,'physical slot')
    verify(roots,*slots)
    m=s.decoder.layers[0].self_attn
    strides=(m.num_heads*260*m.head_dim,m.num_heads*1500*m.head_dim)
    for planes,step in zip(roots,strides,strict=True):
        need(len(planes)==len(s.decoder.layers) and all(
            t0.stride(0)==step and t0.numel()==5*step and t0.element_size()==2
            for pair in planes for t0 in pair),'pitch')
    # cohort208.verify checks every layer's dtype, identity, offset and data_ptr against its root.
    return dict(row=row,self_bytes=2*strides[0],cross_bytes=2*strides[1])

def capture(d,s,h,initial,roots,slots,row,prompts,*,tiny=False,source=None):
    """Called by setup208 before owner promotion. The old private owner is still installed."""
    info=layout(s,roots,slots,row)
    e=s.engine
    if source is None:
        need(e.current is not None and e.current.engine is e,'missing private slot')
    else:
        need(source.engine.current is source and source.engine.enc_calls==0 and
             source.decoder is s.decoder and source.engine.model is e.model and source.cache is not s.cache and
             ((row==0 and source.engine is e and e.current is source) or
              (row>0 and source.engine is not e and e.current is None)),'compact reference ownership')
    need(e.enc_calls==0 and e.current is not s and
         e.eos in e.first and hasattr(s,'mask40') and not hasattr(s,'t208_row'),'slot setup')
    table={tuple(p):t.tensor([p],dtype=t.long,device=h.device)for p in prompts.values()}
    need(table and tuple(initial[0]) in table and all(a.shape==(1,4)for a in table.values()),'prompt shape')
    with direct_writes(s,row,tiny=tiny):
        g=d.Prefix(s,h,initial)
    need(layout(s,roots,slots,row)==info,'row drift')
    s.t208_row=row
    s.t208_ids=table
    s.t208_info=dict(info,prompts=len(table),cross_planes=2*len(s.decoder.layers),method='T')
    return g

def replay(s,h,prompt):
    """Stage the encoder output and resident prompt, replay once on the current worker stream."""
    from _full157 import bridge126
    p=s.p4
    ids=s.t208_ids[tuple(prompt)]
    need(p.s is s and h.shape==p.h.shape and h.device==ids.device==p.h.device and h.dtype==p.h.dtype
         and h.is_contiguous() and h.data_ptr()!=p.h.data_ptr(),'P4 source')
    s.live=4
    s.seen=[]
    p.h.copy_(h)
    p.ids.copy_(ids)
    bridge126.reset(s)
    p.graph.replay()
    if hasattr(s,'audit241'):
        a=s.prefix241
        need(p is a['F'],'expected F on each real prefill')
        s.audit241.append((s.engine.ticket205,'F'))
    for i in range(len(s.decoder.layers)):s.cache.is_updated[i]=True
    s.unmasked=p.raw
    return p.post

def probe(d,s,h,prompt):
    """Cold check on this row only. The unmodified slot provides the oracle."""
    for x in d.arrays(s,False)+d.arrays(s,True):x.fill_(float('nan'))
    s.pos.fill_(259)
    s.done.fill_(True)
    s.input.fill_(s.engine.eos)
    s.tokens[3].fill_(-1)
    s.p4.h.zero_()
    s.p4.ids.zero_()
    return replay(s,h,prompt)

def bind451(d,s,h,initial,roots,slots,row,prompts,*,tiny=False,source=None):
    """Called by setup208 before owner promotion. The old private owner is still installed."""
    info=layout(s,roots,slots,row)
    e=s.engine
    if source is None:
        need(e.current is not None and e.current.engine is e,'missing private slot')
    else:
        need(source.engine.current is source and source.engine.enc_calls==0 and
             source.decoder is s.decoder and source.engine.model is e.model and source.cache is not s.cache and
             ((row==0 and source.engine is e and e.current is source) or
              (row>0 and source.engine is not e and e.current is None)),'compact reference ownership')
    need(e.enc_calls==0 and e.current is not s and
         e.eos in e.first and hasattr(s,'mask40') and not hasattr(s,'t208_row'),'slot setup')
    table={tuple(p):t.tensor([p],dtype=t.long,device=h.device)for p in prompts.values()}
    need(table and tuple(initial[0]) in table and all(a.shape==(1,4)for a in table.values()),'prompt shape')
    s.t208_row=row
    s.t208_ids=table
    s.t208_info=dict(info,prompts=len(table),cross_planes=2*len(s.decoder.layers),method='F')

