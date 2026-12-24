"""Capture-only replacement. Same pre-norm layer sequence; only the first norm stands alone."""
from contextlib import contextmanager
from pathlib import Path
import ctypes as ct,hashlib,json,threading

def need(ok,why):
    if not ok:raise RuntimeError('N249 '+why)

class Residual:
    def __call__(self,x,z,idx):
        t=self.t
        b=x.shape[0];w=self.affine[idx]
        need(t.is_inference_mode_enabled()and self.owner==threading.get_ident()and 8<=b<=11 and 0<=idx<96,'capture')
        r=t.empty_like(x);h=t.empty_like(x)
        for a in (x,z,w,r,h):
            need(a.shape==((2,1280)if a is w else (b,1,1280))and a.dtype==t.float16 and
                 a.device==x.device and a.device.type=='npu' and a.is_contiguous()and
                 int(self.ops.get_npu_format(a))in(0,2)and a.untyped_storage().nbytes()>=
                 (a.storage_offset()+a.numel())*2,'operand')
        need(self.op(t.npu.current_stream().npu_stream,x.data_ptr(),z.data_ptr(),w.data_ptr(),r.data_ptr(),
                     h.data_ptr(),b)==0,'submit')
        self.calls+=1
        return r,h

