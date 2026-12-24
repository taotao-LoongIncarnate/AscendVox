"""FP16 only, statically shaped, scoped installation during NPUGraph capture."""
from contextlib import contextmanager
import ctypes as ct,hashlib,json
from pathlib import Path
import trunk182
from trunk182 import check
from attention175 import route

class Kernel:
    def __init__(self,t,ops,root):
        p=Path(root)
        gate=json.loads((p/'gate.json').read_bytes())
        receipt=json.loads((p/'build/receipt.json').read_bytes())
        so=p/'build/res204.so'
        check(gate['job']==receipt['job']=='E204-A2-01' and gate['status']=='PASS' and gate['build_admitted'],'static gate')
        check(hashlib.sha256(so.read_bytes()).hexdigest()==gate['facts'][so.name]==receipt['library_sha256'],'built kernel')
        self.t,self.ops=t,ops
        self.lib=ct.CDLL(str(so.resolve()))
        self.call=self.lib.res204_launch
        self.call.argtypes=[ct.c_void_p]*6+[ct.c_int]
        self.call.restype=ct.c_int
    def __call__(self,a,b,wb,mode):
        t=self.t
        check(t.is_inference_mode_enabled() and a.device.type=='npu' and mode in (0,1),'mode')
        r,y=t.empty_like(a),t.empty_like(a)
        ptr=[]
        for i,v in enumerate((a,b,wb,r,y)):
            shape=(2,1280)if i==2 else(1,1500,1280)
            check(v.shape==shape and v.dtype==t.float16 and v.device==a.device and v.is_contiguous()
                  and self.ops.get_npu_format(v) in (0,2) and v.untyped_storage().nbytes()-v.storage_offset()*2>=v.numel()*2,'layout')
            ptr.append(v.data_ptr())
        check(self.call(t.npu.current_stream().npu_stream,*ptr,mode)==0,'launch')
        return r,y

def pack(t,enc):
    norms=[(l.final_layer_norm,enc.layers[i+1].self_attn_layer_norm if i<31 else enc.layer_norm)
            for i,l in enumerate(enc.layers)]
    check(len(norms)==32 and all(m.eps==1.e-5 and tuple(m.normalized_shape)==(1280,) and not m.training
          for row in norms for m in row),'LN shape')
    return [[(m,t.stack((m.weight,m.bias))) for m in row]for row in norms]

def ref(t,a,b,m,mode):
    r=a+b
    if mode:r=t.clamp(r,min=-64504.,max=64504.)
    return r,m(r)

def fused(t,enc,x,op,params,audit=None):
    # The first norm stands alone. Each residual is used by both the next LN and the next add.
    h=enc.layers[0].self_attn_layer_norm(x)
    for i,(l,p) in enumerate(zip(enc.layers,params)):
        a=l.self_attn(hidden_states=h)[0]
        r,z=op(x,a,p[0][1],0)
        if audit:audit(i,0,ref(t,x,a,p[0][0],0),(r,z))
        b=l.fc2(l.activation_fn(l.fc1(z)))
        x,h=op(r,b,p[1][1],1)
        if audit:audit(i,1,ref(t,r,b,p[1][0],1),(x,h))
    return h

@contextmanager
def capture(t,ops,e,arm,op,params):
    check(arm in ('A','R','F','G'),'strategy')
    previous=trunk182.body
    with route(e,'B',ops,t):
        try:
            if arm in ('F','G'):
                def call(enc,x):
                    check(enc is e,'owner')
                    return fused(t,e,x,op,params)
                trunk182.body=call
            yield
        finally:trunk182.body=previous
