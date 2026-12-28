"""Experimental FP16 adapter for the fixed 1280-wide dual-output Whisper layer norm."""
from __future__ import annotations
import ctypes as c
from functools import lru_cache
from pathlib import Path

HERE=Path(__file__).resolve().parent

@lru_cache(maxsize=1)
def launch_fn():
    lib=c.CDLL(str(HERE/'libsmallln.so'))
    fn=lib.smallln_launch
    fn.argtypes=[c.c_void_p]*7+[c.c_int]*2
    fn.restype=c.c_int
    return fn

def norm_pair(z,v,g,b,*,rounded=False,eps=1.e-5):
    """Use original tuples' order (residual, normalized), never emit unused stats."""
    import torch as t
    batch=z.shape[0]
    if not (1<=batch<=50 and z.shape==v.shape==(batch,1,1280) and g.shape==b.shape==(1280,)
            and z.device.type=='npu' and abs(eps-1.e-5)<1.e-10):
        raise ValueError('smallln expects Bx1x1280, 1..32, epsilon 1e-5')
    if any(a.device!=z.device or a.dtype!=t.float16 or not a.is_contiguous() or a.data_ptr()%32
           for a in (z,v,g,b)):
        raise ValueError('expected aligned contiguous FP16 ND tensors on a single device')
    import torch_npu as n
    if any(n.get_npu_format(a) not in (0,2) for a in (z,v,g,b)):
        raise ValueError('use allow_internal_format=False for ND buffers')
    out=z.new_empty(z.shape)
    y=z.new_empty(z.shape)
    stream=t.npu.current_stream().npu_stream
    rc=launch_fn()(stream,z.data_ptr(),v.data_ptr(),g.data_ptr(),b.data_ptr(),out.data_ptr(),y.data_ptr(),
                   batch,int(rounded))
    if rc:raise RuntimeError('smallln_launch rejected inputs '+str(rc))
    return out,y

def emulate(z,v,g,b,*,rounded=False):
    """CPU numerical model of the two 20x64 reductions. No guarantee of bitwise AIV order."""
    import torch
    def mean(x):
        return x.reshape(x.shape[0],1,20,64).sum(-1).sum(-1,keepdim=True)*(1./1280)
    combined=z.float()+v.float()
    residual=combined.half()
    src=residual.float() if rounded else combined
    centered=src-mean(src)
    norm=centered/torch.sqrt(mean(centered*centered)+1.e-5)
    return residual,(norm*g.float()+b.float()).half()

