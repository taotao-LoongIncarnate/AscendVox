"""Forward-only B1 or B2 LayerNorm candidate. Load exactly once outside capture; no fallback."""
import hashlib, importlib.metadata as md, json, os, re
from pathlib import Path

_ROOT=Path(__file__).resolve().parent
_loaded=None

def _require(ok,why):
    if not ok:raise RuntimeError('LN206: '+str(why))

def _digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def _mode():
    q=os.environ.get('TASK_QUEUE_ENABLE')
    _require(q in (None,'0','1'),'unsupported task queue')
    _require(os.environ.get('ASCEND_LAUNCH_BLOCKING','0')=='0','blocking environment')
    return q

def load():
    """Return link manifest. Only called during setup, before warmup or capture."""
    global _loaded
    _require(_loaded is None,'already loaded')
    queue=_mode()
    root=Path(os.environ['ASCEND_HOME_PATH']).resolve(strict=True)
    _require(re.search(r'(?<!\d)8\.5\.1(?!\d)',str(root)),'expected CANN 8.5.1')
    dest=_ROOT/'build206'
    so=dest/'libnormabi206.so'
    record=json.loads((dest/'built.json').read_bytes())
    _require(record['cann']==str(root) and _digest(so)==record['binary'],'binary or CANN drift')
    _require(set(record['inputs'])=={'abi206.h','abi206.cpp','queue206.cpp','normabi206.py'},'source set')
    for k,h in record['inputs'].items():_require(_digest(_ROOT/k)==h,k)
    for k,h in record['headers'].items():_require(_digest(Path(k))==h,k)
    for pkg in ('torch','torch-npu'):
        v=md.version(pkg)
        _require(v.split('+')[0]=='2.9.0' and record[pkg.replace('-','_')]==v,pkg)
    import torch
    import torch_npu
    torch.ops.load_library(str(so))
    op=torch.ops.normabi206_private.enqueue.default
    _require(callable(op) and callable(torch_npu.get_npu_format),'entry missing')
    _loaded=(torch,torch_npu,op,queue)
    return dict(record,queue_at_load=queue)

def _check(tensors,device,dtype,fmt,eps):
    _require(type(eps) is float and eps==1e-5,'eps')
    _require(len(tensors)==4 and device.type=='npu','device')
    n=tensors[0].shape[0]
    _require(n in (1,2),'rows')
    seen=[]
    for i,z in enumerate(tensors):
        shape=(1280,) if i in (1,2) else (n,1,1280)
        _require(z.device==device and z.dtype==dtype and tuple(z.shape)==shape,('shape or dtype',i))
        _require(z.is_contiguous() and not z.is_neg() and not z.is_conj() and z.storage_offset()==0,('layout',i))
        _require(int(fmt(z))==2,('requires ACL_FORMAT_ND',i))
        storage=z.untyped_storage()
        addr=z.data_ptr()
        size=2560 if i in (1,2) else 2560*n
        _require(addr==storage.data_ptr() and storage.nbytes()==size and addr>0 and addr%32==0,('storage',i))
        _require(all(addr+size<=v or v+k<=addr for v,k in seen),('overlap',i))
        seen.append((addr,size))

def layer_norm(x,weight,bias,eps=1e-5):
    """Caller owns this current stream. Retain any cross-stream inputs until completion."""
    _require(_loaded is not None,'call load() before warmup')
    t,n,op,queue=_loaded
    _require(t.is_inference_mode_enabled() and queue==_mode(),'inference only or queue changed')
    device=t.device('npu',t.npu.current_device())
    # Fixed-size allocation. Do not copy/normalize inputs or touch device values.
    _require(tuple(x.shape) in ((1,1,1280),(2,1,1280)),'unsupported width')
    y=t.empty(tuple(x.shape),dtype=t.float16,device=device)
    _check((x,weight,bias,y),device,t.float16,n.get_npu_format,eps)
    op(x,weight,bias,y)  # host int workspace size; no .item(), D2H or synchronization
    return y

