"""Raw post-linear Q in FP16. Do not multiply by the attention scale at the call site."""
from pathlib import Path
import ctypes as c
ARMS="SPFT"
def need(cond,msg):
    if not cond:raise ValueError(msg)
class Rows324:
    def __init__(self,path,arm):
        import torch,torch_npu
        need(arm in tuple(ARMS),'fixed arm')
        self.index=ARMS.index(arm)
        self.t=torch
        self.fmt=torch_npu.get_npu_format
        self.lib=c.CDLL(str(Path(path).resolve(strict=True)))
        self.fn=self.lib.rows324_launch
        self.fn.argtypes=[c.c_void_p]*6+[c.c_int]*3
        self.fn.restype=c.c_int
        self.calls={}
    def projected(self,route,q,k,v):
        """q[B,20,1,64] unscaled. Full 5- or 6-slot FP16 roots. Same word and lifetime as X318."""
        t=self.t
        b,span=q.shape[0],k.shape[0]
        need(span in (5,6) and 2<=b<=span and tuple(q.shape)==(b,20,1,64),'Q shape')
        need(all(tuple(z.shape)==(span,20,1500,64)and z.storage_offset()==0 for z in (k,v)),'roots')
        need(q.device.type=='npu'and q.device.index==t.npu.current_device(),'device')
        need(tuple(route.shape)==(1,)and route.is_contiguous()and route.device==q.device and route.dtype==t.int32
             and int(self.fmt(route))in(0,2)and route.data_ptr()%4==0,'route')
        y=t.empty(tuple(q.shape),device=q.device,dtype=t.half)
        args=(q,k,v,y)
        need(len({z.untyped_storage().data_ptr()for z in (*args,route)})==5,'alias')
        need(all(z.device==q.device and z.dtype==t.half and z.is_contiguous()and int(self.fmt(z))in(0,2)and z.data_ptr()%32==0
                 for z in args),'type or format')
        z=q*.125 if self.index==1 else q
        need(self.fn(t.npu.current_stream().npu_stream,z.data_ptr(),k.data_ptr(),v.data_ptr(),y.data_ptr(),
                     route.data_ptr(),b,span,self.index)==0,'w324')
        self.calls[b]=self.calls.get(b,0)+1
        return y
