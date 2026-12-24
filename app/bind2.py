"""Local P4 interface. Call once on two fresh B1 slots, before the first plant.
roots[cross][layer] is the pair (K,V), each [2,H,L,D]. No serving or kernel code.
"""
def need(x,why):
    if not x:raise ValueError(why)

def groups(s):
    return s.cache.self_attention_cache.layers,s.cache.cross_attention_cache.layers

def bind_pair(a,b):
    slots=(a,b)
    need(a.decoder is b.decoder and a.cache is not b.cache and a.device==b.device,'owners')
    need(all(s.b==1 and s.p==4 and s.length==260 and s.stats['frames']==1500 and
             not s.sealed and s.kv_ptrs is None and s.engine.dtype==s.t.float16 and
             s.cross_marker.dtype==s.t.float16 for s in slots),'fresh B1')
    roots=([],[])
    for c,blocks in enumerate(roots):
        for m,x,y in zip(a.decoder.layers,groups(a)[c],groups(b)[c],strict=True):
            attn=m.encoder_attn if c else m.self_attn
            need(x is not y and x.max_cache_len==y.max_cache_len==(1500 if c else 260)
                 and not x.is_initialized and not y.is_initialized,'private empty layers')
            shape=(2,attn.num_heads,x.max_cache_len,attn.head_dim)
            kv=tuple(a.cross_marker.new_empty(shape) for _ in range(2))
            blocks.append(kv)
            for i,l in enumerate((x,y)):
                l.max_batch_size,l.num_heads,l.head_dim=1,shape[1],shape[-1]
                l.dtype,l.device=kv[0].dtype,kv[0].device
                l.keys,l.values=(t.narrow(0,i,1) for t in kv)
                l.is_initialized=True
    verify(roots,a,b)
    return roots

def verify(roots,a,b):
    bases=set()
    for c,blocks in enumerate(roots):
        for kv,x,y in zip(blocks,groups(a)[c],groups(b)[c],strict=True):
            for z,u,v in zip(kv,(x.keys,x.values),(y.keys,y.values),strict=True):
                ptr=z.untyped_storage().data_ptr()
                n=z.numel()//2
                need(ptr not in bases and ptr==z.data_ptr() and z.is_contiguous()
                     and z.shape[0]==2 and z.storage_offset()==0,'root')
                bases.add(ptr)
                for i,t in enumerate((u,v)):
                    need(t.untyped_storage().data_ptr()==ptr and t.storage_offset()==i*n
                         and t.data_ptr()==ptr+i*n*z.element_size() and t.is_contiguous()
                         and t.shape==(1,*z.shape[1:]) and t.stride()==z.stride()
                         and t.dtype==z.dtype and t.device==z.device,'wrong row')
    for s in (a,b):
        if s.kv_ptrs is not None:need(s.addresses()==s.kv_ptrs,'P4 binding moved')
