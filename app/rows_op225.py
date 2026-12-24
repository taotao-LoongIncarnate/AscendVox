"""X225 static routing for constant slot ids. No packing or state migration. One launch per layer."""
import ctypes as ct
from pathlib import Path
HEADS,SEQ,DIM=20,1500,64
ROW=HEADS*SEQ*DIM

def need(ok,msg):
    if not ok:raise ValueError(msg)

def mapping(indices,span):
    need(isinstance(indices,tuple) and type(span)is int and 1<=len(indices)<=span<=5,'rows')
    need(all(type(i)is int and 0<=i<span for i in indices)and len(set(indices))==len(indices),'slots')
    return sum(i<<(3*j)for j,i in enumerate(indices))

def plane(t):
    need(t.ndim==4 and 1<=t.shape[0]<=5 and tuple(t.shape[1:])==(HEADS,SEQ,DIM),'K/V shape')
    need(t.stride()[1:]==(SEQ*DIM,DIM,1)and t.storage_offset()%ROW==0,'K/V row origin')
    gap=1 if t.shape[0]==1 else t.stride(0)//ROW
    need(t.shape[0]==1 or (gap in (1,2,3,4) and t.stride(0)==gap*ROW),'K/V pitch')
    span=1+gap*(t.shape[0]-1)
    need(span<=5 and (t.storage_offset()+span*ROW)*2<=t.untyped_storage().nbytes(),'K/V span')
    return span,gap

def layout(indices,q,k,v):
    need(q.ndim==4 and tuple(q.shape)==(len(indices),HEADS,1,DIM)and q.is_contiguous(),'Q shape')
    span,gap=plane(k)
    need(plane(v)==(span,gap) and k.shape==v.shape and k.storage_offset()==v.storage_offset(),'K/V correspondence')
    mapping(indices,k.shape[0])
    return span,mapping(tuple(i*gap for i in indices),span)

class Rows225:
    def __init__(self,path):
        import torch,torch_npu
        self.t=torch
        self.fmt=torch_npu.get_npu_format
        self.lib=ct.CDLL(str(Path(path).resolve(strict=True)))
        self.fn=self.lib.rows225_launch
        self.fn.argtypes=[ct.c_void_p]*5+[ct.c_int]*3
        self.fn.restype=ct.c_int
        self.calls={}

    def cross(self,ids,q,k,v):
        """ids index the supplied K/V roots, in Q row order. For (0,4) use 5-row roots."""
        span,route=layout(ids,q,k,v)
        t=self.t
        need(q.device.type=='npu' and q.device.index==t.npu.current_device(),'device')
        y=t.empty(tuple(q.shape),device=q.device,dtype=t.half)
        args=(q,k,v,y)
        need(len({z.untyped_storage().data_ptr()for z in args})==4,'aliased tensors')
        need(all(z.device==q.device and z.dtype==t.half and int(self.fmt(z))in(0,2)and z.data_ptr()%32==0
                 for z in args),'dtype/format')
        need(self.fn(t.npu.current_stream().npu_stream,*(z.data_ptr()for z in args),len(ids),span,route)==0,'rows225')
        self.calls[ids]=self.calls.get(ids,0)+1
        return y

    def active(self,q,kv,vv):
        """Pass already narrowed rows, including raw K/V root[::2], never fancy index."""
        return self.cross(tuple(range(q.shape[0])),q,kv,vv)

    def single(self,q,k,v,**kw):
        """Callback for cross181.Cross with a single row view, possibly nonzero storage offset."""
        need(kw==dict(atten_mask=None,num_heads=HEADS,scale_value=1.,input_layout='BNSD',inner_precise=0)
             and k.shape[0]==1,'single-row cross API')
        return self.cross((0,),q,k,v)

