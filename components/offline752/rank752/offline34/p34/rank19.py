"""B200-only folded cross projections. B8 parity/B1 full retry stay original."""
from pathlib import Path
import os,copy,time,hashlib,contextlib
LAYERS=(0,1,2,3,5,9,11,31)
OP=os.getenv('R19_OP','ifa')
KV=os.getenv('R19_KV','int8')
assert OP in ('ifa','fia','pad') and KV in ('int8','fp16')
MASK=sum(1<<i for i in LAYERS) if OP!='pad' else 0
W=[32 if (MASK>>i)&1 else 64 for i in range(32)]
MODEL='7d026e7088605bf2cfa35c8e00985ab4284f6a02ef29e80c2d2465556a6309f7'

def folded(t,ca,directions,physical):
    # Copy module dictionaries; original HF projections (including their
    # parameter objects) remain alive for exact full-window singleton retries.
    assert ca.head_dim==64 and ca.num_heads==20 and ca.scaling==.125
    assert tuple(directions.shape)==(3,20,64,32)
    if physical==64:directions=t.nn.functional.pad(directions,(0,32))
    q,k,v=directions.unbind(0)
    def linear(old,u,rev=False):
        module=copy.copy(old)
        module._parameters=old._parameters.copy()
        w=old.weight.detach().cpu().float()
        b=None if old.bias is None else old.bias.detach().cpu().float()
        if rev:
            w=(w.view(1280,20,64).transpose(0,1)@u).transpose(0,1).reshape(1280,20*physical)
        else:
            w=(u.transpose(1,2)@w.view(20,64,1280)).reshape(20*physical,1280)
            if b is not None:b=(u.transpose(1,2)@b.view(20,64,1)).flatten()
        def wrap(x,prototype):
            x=x.to(dtype=prototype.dtype).contiguous()
            assert t.isfinite(x).all()
            return t.nn.Parameter(x.to(prototype.device),requires_grad=False)
        module.weight=wrap(w,old.weight)
        if b is not None:module.bias=wrap(b,old.bias)
        module.out_features,module.in_features=w.shape
        return module
    narrow=copy.copy(ca)
    narrow._modules=ca._modules.copy()
    narrow.head_dim=physical
    narrow.embed_dim=20*physical
    narrow.q_proj=linear(ca.q_proj,q)
    narrow.k_proj=linear(ca.k_proj,k)
    narrow.v_proj=linear(ca.v_proj,v)
    narrow.out_proj=linear(ca.out_proj,v,True)
    assert ca.q_proj.weight.shape==(1280,1280) and ca.head_dim==64
    assert narrow.q_proj.weight is not ca.q_proj.weight and narrow.training==ca.training==False
    assert narrow.scaling==.125 and narrow._forward_pre_hooks is ca._forward_pre_hooks
    return narrow

def prepare(slot):
    import numpy as np
    t=slot.t
    eng=slot.engine
    assert eng.snapshot['weights_sha256']==MODEL and not hasattr(eng,'narrow19')
    start=time.perf_counter()
    path=Path(__file__).resolve().with_name('directions19.npy')
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest==path.with_suffix('.sha256').read_text().strip()
    a=t.from_numpy(np.load(path,allow_pickle=False))
    assert tuple(a.shape)==(8,3,20,64,32) and a.dtype==t.float32
    with t.inference_mode():
        eng.narrow19={i:folded(t,slot.slots[i][0].encoder_attn,a[n],W[i]) for n,i in enumerate(LAYERS)}
    eng.sync()
    spec=dict(method='calibration-weighted rank 32',layers=list(LAYERS),head_dim=W,
              qk_scale=.125,heads=20,weight_dtype='fp16',narrow_kv_projection=KV,
              decoder=OP,calibration_sha=digest,source=MODEL,
              materialization_s=time.perf_counter()-start,
              dense_root_cross_bytes=200*1200*20*64*32*2*2,
              root_cross_bytes=200*1200*20*sum(W)*2*2,
              B1_and_B8='original',heads_per_token=20)
    eng.host['rank19']=eng.args.rank19=spec
    print('RANK19 FOLDED',spec,flush=True)

@contextlib.contextmanager
def prompt(slot):
    # Only run during serial warmup and graph capture. No Python work at
    # replay. This retains HF's own eager softmax, mass mask and cache read.
    assert slot.b==200
    backup=[]
    try:
        for i,att in slot.engine.narrow19.items():
            layer,_,state=slot.slots[i]
            assert state.keys.shape[-1]==att.head_dim and slot.cache.is_updated[i]
            assert layer.encoder_attn is not att and len(att._forward_pre_hooks)>=1
            backup.append((layer,layer.encoder_attn))
            layer.encoder_attn=att
        yield
    finally:
        for layer,att in backup:layer.encoder_attn=att

def step(tn,q,k,v,shift,ca):
    assert ca.scaling==.125 and q.shape[-1]==k.shape[-1]==v.shape[-1]==ca.head_dim
    if OP=='fia' and ca.head_dim==32:
        return tn.npu_fused_infer_attention_score(q,k,v,pse_shift=shift,atten_mask=None,
                num_heads=20,scale=.125,input_layout='BNSD',inner_precise=0)[0]
    return tn.npu_incre_flash_attention(q,k,v,pse_shift=shift,atten_mask=None,num_heads=20,
                scale_value=.125,input_layout='BNSD',inner_precise=0)

def probe(slot):
    # Compare the actual NPU kernel, including PSE, with an independent CPU
    # reference. One check per shape, entirely outside measured requests.
    t=slot.t
    tn=slot.shared10.tn
    f=slot.penc.shape[1]
    ca=slot.engine.narrow19[1]
    shift=slot.engine.shifts19[f]
    width=ca.head_dim
    start=time.perf_counter()
    for i,(_,_,cross) in enumerate(slot.slots):
        for x in (cross.keys,cross.values):
            assert x.is_contiguous() and x.shape==(slot.b,20,f,W[i])
    cross=slot.slots[1][2]
    k,v=cross.keys[:2],cross.values[:2]
    q=(t.arange(2*20*width,dtype=t.float32,device='cpu').remainder(43)-21).div(16)
    q=q.half().view(2,20,1,width)
    actual=step(tn,q.to(k.device),k,v,shift,ca).cpu().float()
    policy={552:((340,460,2),(460,529,13)),840:((548,764,2),(764,801,13)),1200:((860,1160,2),)}
    import math
    b=t.zeros(1,20,1,f,dtype=t.float16,device='cpu')
    for lo,hi,total in policy[f]:b[:,:,:,lo:hi]=math.log(total)
    assert t.equal(shift.cpu(),b)
    expected=(((q.float()@k.cpu().float().transpose(2,3))*.125+b.float()).softmax(-1)@v.cpu().float())
    diff=actual-expected
    absmax=float(diff.abs().max())
    rel=float(diff.norm()/expected.norm().clamp_min(1e-6))
    assert t.isfinite(actual).all() and (rel<.03 or absmax<.005),(f,rel,absmax)
    slot.stats['probe19']=dict(frames=f,head_dim=width,rows=2,relative_l2=rel,max_abs=absmax,
                               seconds=time.perf_counter()-start)
    print('RANK19 PROBE',slot.stats['probe19'],flush=True)

def measure(engine):
    checks={}
    for slot in engine.slots.values():
        if slot.b!=200:continue
        data=slot.stats
        n=data['frames']
        assert data['probe19']['frames']==n and data['prefill_checks']==133
        assert data['pre200']['switch_checks']==133
        assert data['pre200']['cross_bytes']==slot.b*20*n*sum(W)*4
        for graph in [slot,*slot.children.values()]:
            for i,(layer,ss,cc) in enumerate(graph.slots):
                assert cc.keys.shape==cc.values.shape==(graph.b,20,n,W[i])
                assert cc.keys.is_contiguous() and cc.values.is_contiguous()
                assert layer.encoder_attn.head_dim==64 and ss.keys.shape[-1]==64
            assert graph.addresses()==slot.kv_ptrs
        checks[n]=dict(widths=[slot.b,*slot.children],**data['probe19'])
    assert set(checks)=={552,840,1200}
    return dict(engine.host['rank19'],checks=checks)
