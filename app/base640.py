"""N08 CANN 8.5.1; aclnnGelu(x, y). Use disjoint, contiguous half tensors only."""
import ctypes as C
from pathlib import Path

class Direct:
    def __init__(self,t):
        self.t=t
        p,q,l,i=C.c_void_p,C.c_uint64,C.c_int64,C.c_int
        api=self.api=C.CDLL('libopapi.so')
        api.aclCreateTensor.argtypes=[C.POINTER(l),q,i,C.POINTER(l),l,i,C.POINTER(l),q,p]
        api.aclCreateTensor.restype=p
        api.aclDestroyTensor.argtypes=[p]
        api.aclDestroyTensor.restype=i
        api.aclnnGeluGetWorkspaceSize.argtypes=[p,p,C.POINTER(q),C.POINTER(p)]
        api.aclnnGeluGetWorkspaceSize.restype=i
        api.aclnnGelu.argtypes=[p,q,p,p]
        api.aclnnGelu.restype=i
        self.dim=(l*3)(1,1500,5120)
        self.strides=(l*3)(7680000,5120,1)
        self.sizes=[]
    def __call__(self,x,z):
        t=self.t
        a=self.api
        assert x.shape==z.shape==(1,1500,5120)and x.dtype==z.dtype==t.float16
        assert x.device==z.device and x.device.type=='npu'and x.is_contiguous()and z.is_contiguous()
        assert abs(x.data_ptr()-z.data_ptr())>=15360000 and t.is_inference_mode_enabled()
        held=[]
        try:
            for v in (x,z):
                assert v.data_ptr()%32==0 and v.stride()==(7680000,5120,1)
                assert v.untyped_storage().nbytes()-v.storage_offset()*2>=15360000
                desc=a.aclCreateTensor(self.dim,3,1,self.strides,0,2,self.dim,3,v.data_ptr())
                if not desc:raise RuntimeError('aclCreateTensor')
                held.append(desc)
            ws=C.c_uint64()
            ex=C.c_void_p()
            rc=a.aclnnGeluGetWorkspaceSize(held[0],held[1],C.byref(ws),C.byref(ex))
            if rc or not ex.value or ws.value>67108864:raise RuntimeError(('workspace',rc,ws.value))
            self.sizes.append(int(ws.value))
            tmp=t.empty(ws.value,dtype=t.uint8,device=x.device)if ws.value else None
            rc=a.aclnnGelu(tmp.data_ptr()if tmp is not None else None,ws.value,ex,t.npu.current_stream().npu_stream)
            if rc:raise RuntimeError(('aclnnGelu',rc))
        finally:
            for p in held:
                if a.aclDestroyTensor(p):raise RuntimeError('aclDestroyTensor')
        return z
