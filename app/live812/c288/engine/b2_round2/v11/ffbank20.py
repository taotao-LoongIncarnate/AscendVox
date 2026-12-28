"""Candidate incremental FFN only. Baseline and candidate reuse WC19 FP16 projections.
No Python callbacks at replay. The branch is resolved at graph capture."""
from pathlib import Path
from types import SimpleNamespace
import ctypes as ct
import hashlib,os
D=Path(__file__).resolve().parent

def spec(mode,skip):
    if mode not in ('up','down','both','control'):raise ValueError(mode)
    if not 0<=skip<16:raise ValueError(skip)
    return tuple(range(skip,32-skip)) if mode!='control' else ()

def tile(m):
    if m not in range(1,17):raise ValueError(m)
    # B1/2/4/8 measured. For the other widths avoid oversubscribing 48 vectors.
    return 640 if m==1 else 1280 if m<8 else 2560

def prepare_up(t,w,b,gamma,beta,boost):
    assert w.shape==(5120,1280) and b.shape==(5120,)
    assert gamma.shape==beta.shape==boost.shape==(1280,)
    assert w.dtype==gamma.dtype==beta.dtype==b.dtype==t.half
    assert (boost>0).all() and t.isfinite(boost).all()
    norm=w.float()/boost[None,:]
    step=norm.abs().amax(1).clamp_min(1.e-6)/127.
    q=(norm/step[:,None]).round_().clamp_(-127,127).to(t.int8)
    scale=step/32.
    bias=(b.float()/scale).round_()
    assert bias.abs().amax().item()<2**30
    # Fold activation scales into the final decoder LN, leave its residual unscaled.
    gamma=gamma*boost.half();beta=beta*boost.half()
    assert t.isfinite(gamma).all() and t.isfinite(beta).all()
    return gamma,beta,q,bias.int(),scale

class Chain:
    def __init__(self,engine,decoder,stats):
        import torch_npu as tn
        import gqbank19 as gq
        import numpy as np
        from cube19core import stripes
        mode=os.environ.get('FF20_MODE','both')
        skip=int(os.environ.get('FF20_SKIP','0'))
        layers=spec(mode,skip)
        self.t=t=engine.torch
        self.k=k=gq.Bind()
        self.ln=ct.CDLL(str(D/'libqnorm20.so')).qln20_launch
        self.ln.argtypes=[ct.c_void_p]*7+[ct.c_int]*2
        self.ln.restype=ct.c_int
        self.rows={}
        self.up=mode in ('both','up')
        self.down=mode in ('both','down')
        data=lambda name:t.from_numpy(np.load(D/name,allow_pickle=False))
        registered=getattr(engine,'registration',None)
        if registered:
            params=registered.values(engine,'short144')
            boost,gain=params['boost20'],params['gain19']
        else:
            boost=data('boost20.npy')
            gain=data('gain19.npy')
        assert boost.shape==(32,1280) and gain.shape==(32,5120) and (gain==96).all()
        assert len(decoder.layers)==32 and stats['mask']==7
        def dev(x):return k.nd(x.contiguous().to('npu'))
        def cpu(x):return x.detach().contiguous().cpu()
        with t.inference_mode():
            for i in layers:
                m=decoder.layers[i]
                p=SimpleNamespace()
                if self.up:
                    ln=m.final_layer_norm
                    assert abs(ln.eps-1.e-5)<1.e-10
                    g,b,q,bias,scale=prepare_up(t,cpu(m.fc1.weight),cpu(m.fc1.bias),
                                               cpu(ln.weight),cpu(ln.bias),boost[i])
                    p.g,p.b=dev(g),dev(b)
                    p.w=dev(stripes(q,256))
                    p.bias=dev(bias)
                    p.scale=k.nd(tn.npu_trans_quant_param(dev(scale)))
                    assert p.w.shape[0]==20 and p.scale.dtype==t.int64 and p.scale.numel()==5120
                if self.down:p.fc2=k.pack(cpu(m.fc2.weight),cpu(m.fc2.bias),gain[i])
                self.rows[i]=p
            engine.sync()
        files=['boost20.npy','gain19.npy','libgq19.so','libqnorm20.so','libcube19.so']
        if registered:
            files=files[2:]
            stats['ff20_binding']=registered.result['calibration_key']
        stats['ff20']=dict(fc1_stripes=[20,256],control='WC19b fp16',variant=mode,excluded_edges=skip,
             layer_indices=list(layers),tiles=[tile(m) for m in range(1,17)],
             hashes={name:hashlib.sha256((D/name).read_bytes()).hexdigest() for name in files})
        print('FF20',stats['ff20'],flush=True)

    def fused_up(self,z,v,p):
        t=self.t
        a=self.k.nd(z);b=self.k.nd(v)
        m=a.size(0)
        assert a.shape==b.shape==(m,1,1280) and 1<=m<=16 and a.dtype==b.dtype==t.half
        # Allocate explicit ND buffers. Caller holds both inputs through both launches.
        res=t.empty_like(a);q=t.empty_like(a,dtype=t.int8)
        y=a.new_empty((m,1,5120))
        for x in (res,q,y):
            assert x.is_contiguous() and self.k.tn.get_npu_format(x) in (0,2)
        stream=t.npu.current_stream().npu_stream
        rc=self.ln(stream,a.data_ptr(),b.data_ptr(),p.g.data_ptr(),p.b.data_ptr(),
                   res.data_ptr(),q.data_ptr(),m,0)
        if rc:raise RuntimeError(('qln20',rc))
        rc=self.k.cube(stream,q.data_ptr(),p.w.data_ptr(),p.bias.data_ptr(),p.scale.data_ptr(),
                       y.data_ptr(),m,1280,5120,2)
        if rc:raise RuntimeError(('fc1_20',rc))
        return res,y

    def forward(self,i,candidate,z,v,layer,pair,row,linear):
        # graph10 is the WC19b graph even when no quantized layer is selected.
        p=self.rows.get(i) if candidate else None
        if p is not None and self.up:
            z,u=self.fused_up(z,v,p)
        else:
            z,x=pair(z,v,layer.final_layer_norm)
            u=linear(self.t,x,row[4]) if row else layer.fc1(x)
        if p is not None and self.down:
            fw=self.k.apply(u,p.fc2,tile(u.size(0)))
        else:
            h=layer.activation_fn(u)
            fw=linear(self.t,h,row[5]) if row else layer.fc2(h)
        return z,fw
