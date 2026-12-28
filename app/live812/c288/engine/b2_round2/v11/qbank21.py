"""Transition i-1 -> i, 1 <= i < 32. QLN20 and CUBE19c primitives only.
The quantized row contains (Q,K,V) in the same order as engine.packed.
No data-dependent routing or CPU copy on replay. All activation calibration,
weight quantization and static bias correction happen before graph capture.
"""
from pathlib import Path
from types import SimpleNamespace as Obj
import ctypes as ct
import hashlib,os
D=Path(__file__).resolve().parent

def original(t,f,i):
    p=f'model.decoder.layers.{i}.'
    def get(s):return f.get_tensor(p+s).half().contiguous()
    w=t.cat([get('self_attn.'+s+'_proj.weight') for s in 'qkv'])
    b=t.cat([get('self_attn.q_proj.bias'),t.zeros(1280,dtype=t.half),get('self_attn.v_proj.bias')])
    return w,b,get('self_attn_layer_norm.weight'),get('self_attn_layer_norm.bias')

def prepare(t,w,b,g,beta,boost,center):
    """Fit y=g*x+beta. Fold y'=(y-center)*boost into LN gamma and beta.
    Compensate W/boost and add W*effective_center to packed-QKV bias.
    FP16 rounding of folded gamma/beta is included before calculating
    effective gain and offset, which prevents a systematic constant shift.
    """
    assert w.shape==(3840,1280) and b.shape==(3840,)
    assert g.shape==beta.shape==boost.shape==center.shape==(1280,)
    assert w.dtype==b.dtype==g.dtype==beta.dtype==t.half
    assert w.device.type=='cpu' and t.isfinite(boost).all() and boost.amin()>0
    gg=(g.float()*boost.float()).half()
    bb=((beta.float()-center.float())*boost.float()).half()
    # Extremely small gamma would make the ratio ill-conditioned.
    valid=(g.float().abs()>1.e-5)&(gg!=0)
    ratio=t.where(valid,gg.float()/g.float(),boost.float())
    assert ratio.amin()>0 and t.isfinite(gg).all() and t.isfinite(bb).all()
    ww=w.float()
    correction=beta.float()-bb.float()/ratio
    bias=b.float()+ww.mv(correction)
    ww.div_(ratio[None,:])
    step=ww.abs().amax(1).clamp_min(1.e-6)/127
    scale=step/32.
    q=ww.div_(step[:,None]).round_().clamp_(-127,127).to(t.int8)
    qb=(bias/scale).round()
    assert qb.abs().max()<2**30 and t.isfinite(qb).all()
    return Obj(g=gg,b=bb,w=q,bias=qb.int(),scale=scale)

def emu_ln(t,z,v,g,b):
    """FP32 reduction, rounded=0, FP16 residual plus FP16 normalized output."""
    def mean(x):return x.reshape(-1,20,64).sum(-1).sum(-1,keepdim=True)*(1./1280)
    a=z.float()+v.float()
    h=a-mean(a)
    u=h/(mean(h.square())+1.e-5).sqrt()
    return a.half(),(u*g.float()+b.float()).half()

def codes(t,x):
    raw=(x*32).float().round()
    return raw.clamp(-128,127).to(t.int8),int(((raw<-128)|(raw>127)).sum())

class Device:
    def __init__(self):
        import torch as t, torch_npu as tn
        self.t,self.tn=t,tn
        self.cube=ct.CDLL(str(D/'libcube19.so')).cube19_launch
        self.cube.argtypes=[ct.c_void_p]*6+[ct.c_int]*4
        self.cube.restype=ct.c_int
        self.qnorm=ct.CDLL(str(D/'libqnorm20.so'))
        self.ln=(self.qnorm.smallln_launch,self.qnorm.qln20_launch)
        for fn in self.ln:fn.argtypes=[ct.c_void_p]*7+[ct.c_int]*2;fn.restype=ct.c_int
    def dev(self,x):
        x=x.contiguous().to('npu')
        if self.tn.get_npu_format(x) not in (0,2):x=self.tn.npu_format_cast(x,2)
        return x.contiguous()
    def load(self,p):
        from cube19core import stripes
        s=self.tn.npu_trans_quant_param(self.dev(p.scale)).contiguous() if hasattr(p,'scale') else None
        if s is not None:
            assert s.dtype==self.t.int64 and s.numel()==3840 and self.tn.get_npu_format(s) in (0,2)
        return Obj(g=self.dev(p.g),b=self.dev(p.b),w=self.dev(stripes(p.w,192 if s is not None else 160)),
                   bias=self.dev(p.bias),scale=s)
    def project(self,p,z,v,kind='fused'):
        t=self.t
        m=z.shape[0];assert 1<=m<=16 and z.shape==v.shape==(m,1,1280)
        assert z.dtype==v.dtype==t.half and z.device.type==v.device.type=='npu'
        assert z.is_contiguous() and v.is_contiguous()
        stream=t.npu.current_stream().npu_stream
        y=z.new_empty((m,1,3840))
        res=t.empty_like(z)
        tmp=t.empty_like(z,dtype=t.int8 if kind=='fused' else t.half)
        for a in (z,v,res,tmp,y):
            assert self.tn.get_npu_format(a) in (0,2) and a.data_ptr()%32==0
        ret=self.ln[int(kind=='fused')](stream,z.data_ptr(),v.data_ptr(),p.g.data_ptr(),
                p.b.data_ptr(),res.data_ptr(),tmp.data_ptr(),m,0)
        if ret:raise RuntimeError(('qnorm21',ret,m))
        if kind=='split':tmp=self.tn.npu_quantize(tmp,self.gain,None,t.qint8,-1,False)
        quant=kind!='fp16'
        assert tmp.dtype==(t.int8 if quant else t.half)
        assert (p.scale is not None)==quant and p.w.shape[0]==(20 if quant else 24)
        assert tmp.is_contiguous() and self.tn.get_npu_format(tmp) in (0,2)
        ret=self.cube(stream,tmp.data_ptr(),p.w.data_ptr(),p.bias.data_ptr(),
                p.scale.data_ptr() if quant else 0,y.data_ptr(),m,1280,3840,2 if quant else 0)
        if ret:raise RuntimeError(('qkv21',ret,m))
        return res,y,tmp

def layers():
    arm=os.getenv('Q21_MODE','all')
    assert arm in ('all','control')
    skip={int(k) for k in os.getenv('Q21_SKIP','').split(',') if k.strip()}
    assert skip.issubset(range(32))
    return [i for i in range(1,32) if arm=='all' and i not in skip]

class Chain:
    """Plug-in for extra.py. Use follow() instead of final pair(z,fw,nl)."""
    def __init__(self,engine,decoder,stats):
        import numpy as np
        self.kernel=Device()
        self.rows={}
        t=engine.torch
        plan=layers()
        assert stats['mask']==7 and len(decoder.layers)==len(engine.packed)==32
        self.widths={int(x) for x in os.getenv('Q21_WIDTHS','1,2,3,4,5,6,7,8,10,12,16').split(',')}
        assert self.widths.issubset(range(1,17))
        registered=getattr(engine,'registration',None)
        data=(registered.values(engine,'short144')['q21'] if registered else
              t.from_numpy(np.load(D/'q21.npy',allow_pickle=False)))
        assert data.shape==(31,2,1280) and t.isfinite(data).all()
        def cpu(z):return z.detach().contiguous().cpu()
        with t.inference_mode():
            for i in plan:
                w,b=engine.packed[i]
                norm=decoder.layers[i].self_attn_layer_norm
                assert abs(norm.eps-1.e-5)<1.e-10
                q=prepare(t,cpu(w),cpu(b),cpu(norm.weight),cpu(norm.bias),*data[i-1])
                self.rows[i]=self.kernel.load(q)
            engine.sync()
        names=('q21.npy','qbank21.py','libqnorm20.so','libcube19.so')
        if registered:
            names=names[1:]
            stats['q21_binding']=registered.result['calibration_key']
        stats['q21']=dict(qkv_stripes=[20,192],layers=plan,widths=sorted(self.widths),mode=os.getenv('Q21_MODE','all'),
                hashes={n:hashlib.sha256((D/n).read_bytes()).hexdigest() for n in names})
        print('Q21',stats['q21'],flush=True)
    def follow(self,i,candidate,z,fw,nl,pair):
        # Here i is the FFN layer just computed, not the target self-attention.
        if candidate and i+1 in self.rows and z.shape[0] in self.widths:
            res,packed,_=self.kernel.project(self.rows[i+1],z,fw)
            return res,None,packed
        res,x=pair(z,fw,nl)
        return res,x,None
