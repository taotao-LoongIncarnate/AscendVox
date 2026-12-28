"""Profile the actual attention/FFN shapes on a real encoder input. No estimated scores."""
import statistics,math,time,json,hashlib
def profile(eng,items,out):
    t=eng.torch
    a=eng.acc
    r=eng._encoder_opt
    np=eng.np
    pcm=[np.frombuffer(it.pcm,dtype='<i2').astype('float32')/32768 for it in items]
    x=eng.fe(pcm,sampling_rate=16000,return_tensors='pt',padding='max_length',truncation=False).input_features.to(eng.device,eng.dtype)
    z=r.frontend(x)
    layer=r.enc.layers[0]
    sa=layer.self_attn
    inp=layer.self_attn_layer_norm(z)
    q,k,v=sa.q_proj(inp),sa.k_proj(inp),sa.v_proj(inp)
    import torch_npu as tn
    def classic():return r.fused(q,k,v,20,'BSH',scale=sa.scaling,keep_prob=1.,gen_mask_parallel=False,sync=True)[0]
    def fia():return tn.npu_fused_infer_attention_score(q,k,v,num_heads=20,scale=sa.scaling,input_layout='BSH',inner_precise=0)[0]
    def pfa():return tn.npu_prompt_flash_attention(q,k,v,num_heads=20,scale_value=sa.scaling,input_layout='BSH')
    ref=classic()
    h=sa.out_proj(ref)
    y,ff=r._residual_norm(z,h,layer.final_layer_norm)
    act=layer.fc1(ff)
    res=layer.activation_fn(act)
    def time_kernel(label,fn):
        start=time.perf_counter()
        p=fn()
        a.synchronize()
        fresh=1000*(time.perf_counter()-start)
        logs=[]
        for i in range(5):
            a.synchronize()
            begin=time.perf_counter()
            for _ in range(3):p=fn()
            a.synchronize()
            logs.append((time.perf_counter()-begin)*1000/3)
        stats=dict(name=label,batch=len(items),samples_ms=logs,median_ms=statistics.median(logs),first_ms=fresh)
        if label.startswith('attention_'):
            assert p.shape==ref.shape and p.dtype==ref.dtype
            delta=(p.float()-ref.float())
            stats.update(max_abs=delta.abs().max().item(),
                relative_norm=(delta.norm()/ref.float().norm().clamp_min(1.e-10)).item(),finite=bool(t.isfinite(delta).all()))
        return stats
    cases=dict(conv_front=lambda:r.frontend(x),qkv=lambda:(sa.q_proj(inp),sa.k_proj(inp),sa.v_proj(inp)),
         attention_fa=classic,proj=lambda:sa.out_proj(ref),norm=lambda:layer.self_attn_layer_norm(z),
         addnorm=lambda:r._residual_norm(z,h,layer.final_layer_norm),
         up=lambda:layer.fc1(ff),gelu=lambda:layer.activation_fn(act),down=lambda:layer.fc2(res),
         residual_clamp=lambda:(y+h).clamp_(min=-64504.,max=64504.),one_block=lambda:r.block(z,0),
         attention_fia=fia,attention_pfa=pfa)
    with (out/'probe.jsonl').open('x') as f:
        for label,fn in cases.items():
            try:stats=time_kernel(label,fn)
            except Exception as ex:
                if not label.startswith('attention_') or label=='attention_fa':raise
                stats=dict(name=label,error=str(ex)[:260])
            f.write(json.dumps(stats)+'\n');f.flush()
            print(label,stats.get('median_ms'),stats.get('relative_norm'),flush=True)
