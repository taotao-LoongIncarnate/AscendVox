"""Only intercept the three known non-contiguous HF views during H capture, on the current thread."""
from pathlib import Path
from hashlib import sha256
import ctypes as ct
def need(v,why):
    if not v:raise RuntimeError('P324 '+why)

class Layout:
    def __init__(self,t,ops,library):
        self.t=t;self.ops=ops
        p=Path(library).resolve(strict=True)
        self.sha=sha256(p.read_bytes()).hexdigest()
        self.lib=ct.CDLL(str(p))
        self.launch=self.lib.swap324_launch
        self.launch.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_int]
        self.launch.restype=ct.c_int
        self.count=[0,0]
    def convert(self,x,split):
        t=self.t
        dims=(1,20,4,64)if split else (1,4,20,64)
        need(x.shape==dims and x.dtype==t.float16 and x.device.type=='npu' and
             x.transpose(1,2).is_contiguous() and not x.is_contiguous(),'geometry')
        # The launch reads the physical contiguous input. Undo only the metadata view.
        src=x.transpose(1,2)
        y=t.empty(dims,dtype=x.dtype,device=x.device)
        for z in (src,y):
            fmt=int(self.ops.get_npu_format(z))
            need(z.data_ptr()%32==0 and fmt in(0,2) and
                 z.untyped_storage().nbytes()>=(z.storage_offset()+5120)*2,
                 f'operand {tuple(z.shape)} fmt={fmt} off={z.storage_offset()} align={z.data_ptr()%32}')
        need(self.launch(t.npu.current_stream().npu_stream,src.data_ptr(),y.data_ptr(),int(split))==0,'launch')
        self.count[int(split)]+=1
        return y

def mode(op,s):
    t=op.t
    class AttentionViews(t.overrides.TorchFunctionMode):
        def __init__(self):
            super().__init__()
            self.order=[]
        def __torch_function__(self,func,types,args=(),kwargs=None):
            if func is t.Tensor.contiguous and len(args)==1 and not kwargs:
                x=args[0]
                shape=tuple(x.shape)
                if shape in ((1,4,20,64),(1,20,4,64))and not x.is_contiguous():
                    split=shape[1]==20
                    need(s.recording and s.live==4 and s.sealed and x.device==s.device and
                         split==(len(self.order)%3==1),'unexpected attention layout')
                    self.order.append(split)
                    return op.convert(x,split)
            return func(*args,**(kwargs or {}))
    return AttentionViews()

def capture(d,s,h,pp,writer,op):
    """Same H capture on the same slot. Call outside worker lifetimes."""
    import writer285
    need(s.b==1 and s.p==4 and s.length==260 and s.sealed and not s.recording and
         s.decoder.config._attn_implementation=='eager','P4 eager required')
    m=mode(op,s)
    before=op.count.copy()
    with m:
        g=writer285.capture(d,s,h,pp,'N',writer)
    need(m.order==[False,True,False]*128 and op.count==[before[0]+256,before[1]+128],
         f'P4 path count {len(m.order)} {before} -> {op.count}')
    g.layout324=op
    return g

def edges(t,np,op,device):
    # Start from distinct int16 storage on device. Check both real strides and the input bytes.
    for j in range(13):
        bits=(np.arange(5120,dtype=np.uint32)+5120*j).astype(np.uint16)
        for split in (False,True):
            shape=(1,4,20,64)if split else (1,20,4,64)
            x=t.from_numpy(bits.view(np.int16)).to(device,copy=True).view(t.half).view(shape)
            y=op.convert(x.transpose(1,2),split)
            cpu=lambda u:u.view(t.int16).cpu().numpy().view(np.uint16)
            need(np.array_equal(cpu(y),bits.reshape(shape).transpose(0,2,1,3)) and
                 np.array_equal(cpu(x).reshape(-1),bits),'layout bytes')
    return dict(rounds=13,patterns=65536,widths=[4,20],count=op.count.copy())
