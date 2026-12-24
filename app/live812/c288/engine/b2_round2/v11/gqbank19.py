"""Reusable one-pass fused GELU / static quant / INT8 CUBE19 FC2.

At installation pass each original fc2 weight, FP16 bias and frozen gain
to Bind().pack(...). Returned projection consumes *pre*-GELU activations.
"""
from pathlib import Path
import ctypes as ct
from types import SimpleNamespace as Obj
from functools import lru_cache
D=Path(__file__).resolve().parent
TILES=(320,640,1280,2560)
DEFAULT={m:(320 if m<=2 else 640 if m<=5 else 1280 if m<=12 else 2560) for m in range(1,17)}

def static(t,w,b,gain):
    assert w.shape==(1280,5120) and gain.shape==(5120,) and b.shape==(1280,)
    assert w.dtype==gain.dtype==b.dtype==t.half and w.device.type=='cpu'
    # Quantizing GELU * gain requires a matching inverse transform on W.
    z=w.float().div_(gain.float()[None,:])
    scale=z.abs().amax(1).clamp_min_(1.e-8).div_(127.)
    q=z.div_(scale[:,None]).round_().clamp_(-127.,127.).to(t.int8)
    bias=b.float().div_(scale).round_()
    assert bias.abs().amax().item()<2**30
    assert bool((gain==96).all())
    corr=bias.int()+96*q.sum(1,dtype=t.int32)
    assert corr.abs().max().item()<2**30
    return q.contiguous(),corr.contiguous(),scale.contiguous()

def activation(t,x,gain):
    return (t.nn.functional.gelu(x.float()).half()*gain-96.).round().clamp(-128,127).to(t.int8)

class Bind:
    def __init__(self):
        import torch as t,torch_npu as tn
        self.t,self.tn=t,tn
        self.cube=ct.CDLL(str(D/'libcube19.so')).cube19_launch
        self.cube.argtypes=[ct.c_void_p]*6+[ct.c_int]*4
        self.cube.restype=ct.c_int
        self.gelu=ct.CDLL(str(D/'libgq19.so')).gq19_launch
        self.gelu.argtypes=[ct.c_void_p]*4+[ct.c_int]*2
        self.gelu.restype=ct.c_int
    def nd(self,x):
        if self.tn.get_npu_format(x) not in (0,2):x=self.tn.npu_format_cast(x,2)
        return x.contiguous()
    def pack(self,w,b,gain,include_fp=False,prepared=None):
        from cube19core import stripes
        t=self.t
        w,b,gain=[v.contiguous().cpu() for v in (w,b,gain)]
        q,qb,scale=static(t,w,b,gain) if prepared is None else prepared
        def dev(x):return self.nd(x.contiguous().to('npu'))
        ps=self.tn.npu_trans_quant_param(dev(scale)).contiguous()
        assert ps.dtype==t.int64 and ps.numel()==1280 and self.tn.get_npu_format(ps) in (0,2)
        p=Obj(qw=dev(stripes(q,64)),qb=dev(qb),scale=ps,gain=dev(gain))
        if include_fp:p.w,p.b=dev(stripes(w,64)),dev(b.float())
        return p
    def act(self,x,p,tile=0):
        t=self.t
        x=self.nd(x);m=x.shape[0]
        assert x.dtype==t.half and x.numel()==m*5120 and x.device.type=='npu'
        tile=tile or DEFAULT[m]
        y=t.empty(x.shape,dtype=t.int8,device=x.device)
        assert self.tn.get_npu_format(y) in (0,2) and y.is_contiguous()
        rc=self.gelu(t.npu.current_stream().npu_stream,x.data_ptr(),p.gain.data_ptr(),
                     y.data_ptr(),tile,m)
        if rc:raise RuntimeError(('gq19',tile,m,rc))
        return y
    def project(self,x,p):
        t=self.t
        x=self.nd(x);m=x.size(0);integer=x.dtype==t.int8
        assert x.device.type=='npu' and x.dtype in (t.float16,t.int8) and x.numel()==m*5120
        w,b,s=(p.qw,p.qb,p.scale.data_ptr()) if integer else (p.w,p.b,0)
        y=t.empty((*x.shape[:-1],1280),device=x.device,dtype=t.float16)
        assert self.tn.get_npu_format(y) in (0,2)
        rc=self.cube(t.npu.current_stream().npu_stream,x.data_ptr(),w.data_ptr(),
                     b.data_ptr(),s,y.data_ptr(),m,5120,1280,int(integer))
        if rc:raise RuntimeError(('cube19',rc))
        return y
    def apply(self,x,p,tile=0):
        return self.project(self.act(x,p,tile),p)
