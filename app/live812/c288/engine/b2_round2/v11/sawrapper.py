"""Device-local, fixed-geometry KV update for Whisper on Ascend 910B3."""
import ctypes as c,torch as t, torch_npu as tn,hashlib,json,time,statistics
from pathlib import Path
here=Path(__file__).resolve().parent
lib=c.CDLL(str(here/'sa.so'))
call=lib.decode_launch
call.argtypes=[c.c_void_p]*6+[c.c_int]*2
call.restype=c.c_int
def decode(p,k,v,pos):
    b=p.shape[0];cap=k.shape[2]
    assert p.numel()==b*3840 and 1<=b<=64 and 16<=cap<=272 and cap%16==0
    assert k.shape==v.shape==(b,20,cap,64) and p.dtype==k.dtype==v.dtype==t.float16
    assert pos.dtype==t.long and pos.shape==(b,)
    assert p.device.type=='npu' and p.device==k.device==v.device==pos.device
    assert all(x.is_contiguous() for x in (p,k,v,pos))
    q=p.new_empty((b,20,1,64))
    stream=t.npu.current_stream().npu_stream
    if call(stream,p.data_ptr(),q.data_ptr(),k.data_ptr(),v.data_ptr(),pos.data_ptr(),b,cap):
        raise ValueError('Ascend C launch rejected')
    return q
def identity():
    return {f:hashlib.sha256((here/f).read_bytes()).hexdigest() for f in ['sawrapper.py','sa.asc','sa.so']}
def xca288(q,k,v,bias):
    b=q.shape[0]
    assert 1<=b<=16 and q.shape==(b,20,1,64) and k.shape==v.shape==(b,20,288,64)
    assert q.dtype==k.dtype==v.dtype==t.float16 and q.device.type=='npu'
    assert bias.dtype==t.float32 and bias.shape==(288,)
    assert all(a.device==q.device and a.is_contiguous() and a.data_ptr()%32==0 for a in (q,k,v,bias))
    out=q.new_empty(q.shape)
    fn=getattr(xca288,'fn',None)
    if fn is None:
        fn=lib.xca288_launch
        fn.argtypes=[c.c_void_p]*6+[c.c_int]
        fn.restype=c.c_int
        xca288.fn=fn
    rc=fn(t.npu.current_stream().npu_stream,q.data_ptr(),k.data_ptr(),v.data_ptr(),
          bias.data_ptr(),out.data_ptr(),b)
    if rc:raise RuntimeError('xca288 kernel launch rejected')
    return out

def prefix16(p,k,v):
    b,n=p.shape[:2]
    cap=k.shape[2]
    assert n in (4,16) and 1<=b<=16 and n<=cap<=272
    assert p.shape==(b,n,3,20,64) and k.shape==v.shape==(b,20,cap,64)
    assert all(x.dtype==t.float16 and x.device==p.device and x.is_contiguous() for x in (p,k,v))
    assert p.device.type=='npu'
    op=lib.pre16_launch
    op.argtypes=[c.c_void_p]*5+[c.c_int]*3
    op.restype=c.c_int
    y=p.new_empty((b,n,1280))
    if op(t.npu.current_stream().npu_stream,p.data_ptr(),k.data_ptr(),v.data_ptr(),y.data_ptr(),b,n,cap):
        raise ValueError('prefix16 launch')
    return y
