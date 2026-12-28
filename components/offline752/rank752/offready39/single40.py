"""Optional serial tail using the already captured independent P34 B1. Never label this native."""
from types import SimpleNamespace as NS
from lock39 import MODEL, P34, check, sha
from ingest37 import LIMIT, stream
from native37 import parent
from resident37 import select

def root_for(e):
    root=e.slots.get(((1,1500,1280),4))
    check(root is not None and root.b==1 and root.p==4 and not root.children and not root.targets
          and root.graph is not None and root.pg is not None and not hasattr(root,'shared10')
          and len(root.slots)==32 and root.stats['prefill_checks']==133 and root.stats['capacity']==272
          and root.stats['prefill_variant']=='alias' and root.a.check_every==4 and root.a.max_tokens==256
          and root.stats['frames']==1500 and root.stats['kv_bytes']==290324480
          and tuple(root.penc.shape)==(1,1500,1280),'no independent dense B1')
    check(len(set(root.kv_ptrs))==128 and root.addresses()==root.kv_ptrs,'B1 KV pointers')
    intervals=[]
    for owner in (root,e._full200):
        tensors=[owner.penc]
        for layer,ss,cc in owner.slots:
            tensors.extend((ss.keys,ss.values,cc.keys,cc.values))
            if owner is root:
                check(layer.encoder_attn.head_dim==64 and ss.keys.shape==ss.values.shape==(1,20,272,64)
                      and cc.keys.shape==cc.values.shape==(1,20,1500,64),'not a full-width singleton')
        for plane in tensors:
            check(plane.is_contiguous() and plane.dtype==e.dtype,'unexpected KV layout')
            p=plane.data_ptr()
            intervals.append((p,p+plane.numel()*plane.element_size()))
    intervals.sort()
    check(all(a[1]<=b[0] for a,b in zip(intervals,intervals[1:])),'B1 shares storage with decoder root')
    return root

def one(r,root,x,options):
    e=r.eng
    check(not r.busy and not r.failed and x.samples<=LIMIT,'B1 unready')
    [(offset,pcm)]=stream(x,parent().chunks)
    check(offset==0 and len(pcm)==x.samples*2,'singleton segmentation')
    state=e._encoder_opt
    saved=(e.frames14,e.protect_loops,state.compress_from,state.keep_to,state.pool_stride,state.use_mass,
           e.current,e.lengths,e.retry_rows)
    before=dict(root.stats)
    counts=dict(state.quant10.stats['calls'])
    r.busy=True
    try:
        try:
            e.sync()
            select(e,r.ops,False)
            result,meta=e.infer([NS(pcm=pcm,lang=x.lang,duration=x.samples/16000)])
            e.sync()
            [pred]=result
            check(e.current is root and not e.retry_rows and not e.protect_loops and meta['encoder_window_s']==30
                  and not state.keep_to and not state.use_mass and e.frames14==1500 and root.addresses()==root.kv_ptrs
                  and root.stats['prefix_replays']==before['prefix_replays']+1
                  and root.stats['batches_completed']==before['batches_completed']+1
                  and root.stats['replays']>before['replays'] and state.quant10.stats['calls']==counts,
                  'singleton graph or projection contract')
            prompt=['<|startoftranscript|>','<|'+x.lang+'|>','<|transcribe|>','<|notimestamps|>']
            check(list(pred['prompt'])==[e.vocab[k] for k in prompt] and not pred['auto_language'] and
                  pred['language_token']==prompt[1] and pred['eos'] and len(pred['tokens'])<256,'B1 language or EOS')
            return dict(path='p34_dense_b1_tail',source=P34,model=MODEL,requested=options.profile,
                        reason='explicit_incomplete_tail',index=x.index,lang=x.lang,samples=x.samples,
                        final_encoder=1500,final_cross=1500,primary_prefetched=False,segmented=False,
                        text=pred['text'],tokens=list(pred['tokens']),language_token=prompt[1],eos=True,
                        audio_sha256=sha(pcm))
        finally:
            try:e.sync()
            finally:
                (e.frames14,e.protect_loops,state.compress_from,state.keep_to,state.pool_stride,state.use_mass,
                 e.current,e.lengths,e.retry_rows)=saved
    except BaseException:
        r.failed=True
        raise
    finally:r.busy=False
