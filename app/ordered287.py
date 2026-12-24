"""Optional, immutable FC2 stripe bank shared across graph captures in one process."""
import ctypes as ct
from contextlib import contextmanager
import hashlib,threading
from pathlib import Path
import torch as t

def need(test,what):
    if not test:raise ValueError(what)

def layout(weight,mode):
    # 20 output stripes, 10 * 512 K groups in one stripe.
    need(weight.dtype==t.half and tuple(weight.shape)==(1280,5120) and mode in (1,2),'FC2 geometry')
    p=weight.reshape(20,64,320,16).transpose(1,2)
    if mode==1:return p.contiguous()
    # Move a single stripe at a time; the index list is shared by all layers.
    perm=t.tensor([10*i+((i//2+(j if not i%2 else -1-j))%10)for i in range(20)for j in range(10)],
                  dtype=t.int64,device=weight.device)
    return p.contiguous().view(200,32,64,16).index_select(0,perm).view(20,320,64,16)

class FC2:
    def __init__(self,decoder,path,pin,mode,card):
        import torch_npu
        self.decoder,self.mode,self.owner=decoder,mode,threading.get_ident()
        self.acc=t.npu
        need(t.is_inference_mode_enabled()and len(decoder.layers)==32 and
             self.acc.get_device_name(0)=='Ascend910'+card,'owner')
        path=Path(path).resolve(strict=True)
        need(hashlib.sha256(path.read_bytes()).hexdigest()==pin,'binary')
        self.fmt=torch_npu.get_npu_format
        self.library=ct.CDLL(str(path))
        self.kernel=self.library.fc287_launch
        self.kernel.argtypes=[ct.c_void_p]*5+[ct.c_int]*2
        self.kernel.restype=ct.c_int
        self.wb=tuple((layout(layer.fc2.weight,mode),layer.fc2.bias.float().contiguous())
                      for layer in decoder.layers)
        self.bytes=sum(x.numel()*x.element_size()for ws in self.wb for x in ws)
        need(self.bytes==419594240 and len({x.data_ptr()for ws in self.wb for x in ws})==64,'FC2 data')
        for w,b in self.wb:
            need(self.valid(w,t.half) and self.valid(b,t.float)and b.shape==(1280,),'storage')
        self.acc.synchronize()
        self.captures=[]

    def valid(self,x,dtype):
        return (x.dtype==dtype and x.device.type=='npu' and x.is_contiguous() and
                x.data_ptr()%32==0 and self.fmt(x)in (0,2))
    def project(self,x,i,width):
        w,b=self.wb[i]
        need(self.valid(x,t.half)and tuple(x.shape)==(width,1,5120) and x.device==w.device==b.device,'rows')
        y=x.new_empty((width,1,1280))
        need(self.valid(y,t.half)and not y.storage_offset(),'output')
        rc=self.kernel(self.acc.current_stream().npu_stream,x.data_ptr(),w.data_ptr(),b.data_ptr(),
                       y.data_ptr(),width,self.mode)
        need(rc==0,'submit')
        return y
    @contextmanager
    def bind(self,decoder,width):
        """Only wrap a row graph or cohort capture. The prefill graphs keep model.forward."""
        need(1<=width<=5 and self.decoder is decoder and threading.get_ident()==self.owner,'binding')
        order=[];changed=[]
        def forward(i):
            def project(x):
                order.append(i)
                return self.project(x,i,width)
            return project
        try:
            for i,layer in enumerate(decoder.layers):
                m=layer.fc2
                need(not m.training and 'forward' not in vars(m),'nested binding')
                m.forward=forward(i)
                changed.append(m)
            yield
            need(order==list(range(32))*4,'FC2 capture count')
            self.captures.append(width)
        finally:
            for m in reversed(changed):del m.forward
