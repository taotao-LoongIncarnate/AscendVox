"""Capture-only FP16 projection bank for the original I192 one-position graph."""
from contextlib import contextmanager
import ctypes as ct
from pathlib import Path
from types import FunctionType, SimpleNamespace
import torch as t

ROLES=('qkv','self_out','cross_q','cross_out','fc1')
TILES=(192,64,64,64,256,64)
WIDTH=(3840,1280,1280,1280,5120,1280)
def check(z,why):
    if not z:raise ValueError(why)

def stripe(w,b,j):
    n,k=WIDTH[j],5120 if j==5 else 1280
    check(w.shape==(n,k) and b.shape==(n,) and w.dtype==b.dtype==t.half,'projection geometry')
    c=TILES[j];p=(-n)%c
    a=t.nn.functional.pad(w,(0,0,0,p)) if p else w
    v=a.reshape(-1,c,k//16,16).transpose(1,2).contiguous()
    bias=t.nn.functional.pad(b.float(),(0,p)) if p else b.float()
    check(v.is_contiguous() and v.numel()==bias.numel()*k and v.storage_offset()==0 and
          bias.storage_offset()==0 and bias.is_contiguous(),'stripe storage')
    return v,bias

def matrices(layer,w):
    return [w]+[(lin.weight,lin.bias) for lin in (layer.self_attn.out_proj,
        layer.encoder_attn.q_proj,layer.encoder_attn.out_proj,layer.fc1)]
def native(fmt,x):
    return x.device.type=='npu' and x.is_contiguous() and x.data_ptr()%32==0 and int(fmt(x)) in (0,2)

class Bank:
    # fc2 is the original HF module. It is neither packed nor rebound.
    def __init__(self,slot,parent,lib):
        import torch_npu
        self.fmt=torch_npu.get_npu_format
        self.lib=ct.CDLL(str(Path(lib).resolve(strict=True)))
        self.kernel=self.lib.cube19_launch
        self.kernel.argtypes=[ct.c_void_p]*6+[ct.c_int]*4
        self.kernel.restype=ct.c_int
        self.c327=ct.CDLL(str(Path(lib).resolve(strict=True).parent/'libcols327.so'))
        self.project327=self.c327.cols325_launch
        self.project327.argtypes=self.kernel.argtypes
        self.project327.restype=ct.c_int
        self.calls327={3840:0,5120:0}
        self.original335=self.kernel
        self.kernel=self.select335
        self.weights=tuple(tuple(stripe(w,b,j) for j,(w,b) in enumerate(matrices(layer,param)))
                           for layer,param in zip(slot.decoder.layers,parent.params,strict=True))
        vs=[x for group in self.weights for wb in group for x in wb]
        check(all(native(self.fmt,x) for x in vs),'physical format')
        self.bytes=sum(x.numel()*x.element_size()for x in vs)
        self.ptrs=tuple(x.data_ptr()for x in vs)
        check(len(set(self.ptrs))==len(vs),'packed tensors share storage')
        self.acc=slot.engine.acc
    def select335(self,stream,x,w,b,s,y,m,k,n,mode):
        check(k==1280 and 1<=m<=5 and not mode and s is None,'I335 projection geometry')
        if n==1280:
            return self.original335(stream,x,w,b,s,y,m,k,n,mode)
        self.calls327[n]+=1
        return self.project327(stream,x,w,b,s,y,m,k,n,mode)
    def apply(self,i,j,x):
        w,b=self.weights[i][j]
        k,n=w.shape[1]*16,WIDTH[j]
        check(x.numel()==k and x.shape[-1]==k and x.dtype==t.half and x.device==w.device==b.device
              and native(self.fmt,x),'B1 contiguous FP16 only')
        y=x.new_empty((*x.shape[:-1],n))
        check(native(self.fmt,y)and y.storage_offset()==0 and y.data_ptr()!=x.data_ptr(),'output')
        rc=self.kernel(self.acc.current_stream().npu_stream,x.data_ptr(),w.data_ptr(),b.data_ptr(),
                       None,y.data_ptr(),1,k,n,0)
        check(not rc,'Cube19 FP16 submission')
        return y

@contextmanager
def bind(slot,op):
    import projection185 as q
    seen=[];patched=[];all_calls=[]
    def one(i,j):
        def project(x,*args):
            if j==0:check(len(args)==2 and all(a is b for a,b in zip(args,op.params[i])),'QKV binding')
            else:check(not args,'unexpected projection args')
            all_calls.append((i,j))
            return op.bank.apply(i,j,x)
        return project
    try:
        for i,layer in enumerate(slot.decoder.layers):
            m=layer.self_attn
            fns=(m, m.out_proj,layer.encoder_attn.q_proj,layer.encoder_attn.out_proj,layer.fc1)
            # Clone just the packed self-attention dispatcher. No global torch rewrite.
            proxy=SimpleNamespace(nn=SimpleNamespace(functional=SimpleNamespace(linear=one(i,0))))
            packed=FunctionType(q.bind.__code__,dict(vars(q),t=proxy))(slot,m,op,i,seen)
            for j,module in enumerate(fns):
                check('forward' not in vars(module),'other binding')
                module.forward=packed if not j else one(i,j)
                patched.append(module)
        yield seen
        order=[(i,j) for i in range(len(slot.decoder.layers))for j in range(5)]
        check(all_calls==order*4,'incomplete or reordered projection capture')
        op.trace=tuple(all_calls)
    finally:
        for module in reversed(patched):del module.forward

