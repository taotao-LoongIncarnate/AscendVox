"""FP16 decoder, fixed startup N-stripe packing, unmodified 32-layer weights."""
import os, ctypes as ct, hashlib
from pathlib import Path

def setup(engine,decoder,nz):
    t=engine.torch
    import torch_npu as tn
    from cube19core import stripes
    fmt=tn.get_npu_format
    mask=int(os.getenv('CUBE19_MASK','5'))
    assert mask in (1,2,3,4,5,6,7)
    so=Path(__file__).resolve().with_name('libcube19.so')
    dll=ct.CDLL(str(so))
    kernel=dll.cube19_launch
    kernel.argtypes=[ct.c_void_p]*6+[ct.c_int]*4
    kernel.restype=ct.c_int
    stats=dict(pipe20=dict(l0a_k=1280, weight_depth=4, bypass_weight_l2=True,
                           targets=['out_f19','up_q19_b3','qkv_q19_b3']),
               mask=mask,library=hashlib.sha256(so.read_bytes()).hexdigest(),captures=0,
               candidate=0,baseline=0,matrices=0,bytes=0,matched_rows=0,test_rows=0,
               ops={'qkv':1,'outq':2,'fc1fc2':4},precision='fp16')
    flags=(1,2,2,2,4,4)
    def convert(w,b,j):
        assert fmt(w) in (0,2) and fmt(b) in (0,2)
        assert w.dtype==b.dtype==t.float16 and w.device.type=='npu'
        n,k=w.shape;c=(160,64,64,64,224,64)[j]
        assert n==(3840,1280,1280,1280,5120,1280)[j] and b.shape==(n,)
        assert k==(5120 if j==5 else 1280)
        pw=stripes(w.contiguous(),c)
        pb=t.nn.functional.pad(b.float(),(0,(-n)%c)).contiguous()
        assert fmt(pw) in (0,2) and fmt(pb) in (0,2)
        assert pw.numel()==pb.numel()*k and pw.is_contiguous()
        stats['matrices']+=1
        stats['bytes']+=pw.numel()*2+4*pb.numel()
        def project(x):
            if fmt(x) not in (0,2):x=tn.npu_format_cast(x,2)
            x=x.contiguous()
            m=x.size(0)
            assert 1<=m<=16 and x.dtype==t.float16 and x.numel()==m*k
            y=t.empty((*x.shape[:-1],n),device=x.device,dtype=t.float16)
            assert fmt(y) in (0,2)
            rc=kernel(t.npu.current_stream().npu_stream,x.data_ptr(),pw.data_ptr(),
                      pb.data_ptr(),0,y.data_ptr(),m,k,n,0)
            if rc:raise RuntimeError(('cube19',rc))
            return y
        return ('c19',project,None)
    assert mask==7
    out={i:[] for i in range(1,17)}
    with t.inference_mode():
        for i,layer in enumerate(decoder.layers):
            mats=[engine.packed[i]]
            mats.extend((lin.weight,lin.bias) for lin in (layer.self_attn.out_proj,
                layer.encoder_attn.q_proj,layer.encoder_attn.out_proj,layer.fc1,layer.fc2))
            alt=[convert(*row,j) if mask&flags[j] else None for j,row in enumerate(mats)]
            for m in out:
                out[m].append(tuple(alt))
        assert stats['matrices']==32*sum(bool(f&mask) for f in flags)
        engine.sync()
    engine._cube19=out
    engine.host['cube19']=stats
    print('CUBE19 FP16',stats,flush=True)
    return out,stats

def prove(slot,stats):
    assert 1<=slot.b<=16 and slot.addresses()==slot.kv_ptrs
    if stats.setdefault('tested_widths',{}).get(str(slot.b),0)>=2:
        stats['captures']+=1
        return
    stats['tested_widths'][str(slot.b)]=stats['tested_widths'].get(str(slot.b),0)+1
    src=(slot.input,slot.done,slot.pos,slot.offset9)
    orig=[x.clone() for x in src]
    def restore():
        for v,r in zip(src,orig):v.copy_(r)
    def run(graph):
        restore()
        graph.replay()
        slot.engine.sync()
        assert slot.pos.item()==slot.p+1
        result=slot.input.reshape(-1).tolist()
        assert result==slot.tokens[slot.p].reshape(-1).tolist() and len(result)==slot.b
        return result
    try:
        a,b=run(slot.graph10),run(slot.graph19)
        assert run(slot.graph19)==b
        stats['matched_rows']+=sum(x==y for x,y in zip(a,b))
        stats['test_rows']+=len(b)
        stats['captures']+=1
    finally:
        restore()
        slot.engine.sync()
