"""Device-local, fixed-geometry KV update for Whisper on Ascend 910B2."""
import ctypes as c,torch as t, torch_npu as tn,hashlib,json,time,statistics
from pathlib import Path
here=Path(__file__).resolve().parent
lib=c.CDLL(str(here/'sa.so'))
call=lib.decode_launch
call.argtypes=[c.c_void_p]*6+[c.c_int]*2
call.restype=c.c_int
def decode(p,k,v,pos):
    b=p.shape[0];cap=k.shape[2]
    assert p.numel()==b*3840 and 1<=b<=200 and 16<=cap<=272 and cap%16==0
    assert k.shape==v.shape==(b,20,cap,64) and p.dtype==k.dtype==v.dtype==t.float16
    assert pos.dtype==t.long and pos.numel()==1
    assert p.device.type=='npu' and p.device==k.device==v.device==pos.device
    assert all(x.is_contiguous() for x in (p,k,v,pos))
    q=p.new_empty((b,20,1,64))
    stream=t.npu.current_stream().npu_stream
    if call(stream,p.data_ptr(),q.data_ptr(),k.data_ptr(),v.data_ptr(),pos.data_ptr(),b,cap):
        raise ValueError('Ascend C launch rejected')
    return q
def identity():
    return {f:hashlib.sha256((here/f).read_bytes()).hexdigest() for f in ['sawrapper.py','sa.asc','sa.so']}
def graph_time(fn,repeat=200):
    stream=t.npu.Stream()
    with t.npu.stream(stream):
        for _ in range(4):o=fn()
    t.npu.synchronize()
    g=t.npu.NPUGraph()
    with t.npu.graph(g,stream=stream):
        o=fn()
    t.npu.synchronize()
    for _ in range(5):g.replay()
    t.npu.synchronize()
    ts=[]
    for _ in range(5):
        start=time.perf_counter()
        for i in range(repeat):g.replay()
        t.npu.synchronize()
        ts.append(round((time.perf_counter()-start)*1e6/repeat,3))
    return statistics.median(ts),o,g
def run(b,cap=272):
    def rd(*d):return t.randn(*d,device='npu',dtype=t.float16)
    p=rd(b,1,3840)
    k=rd(b,20,cap,64);v=rd(*k.shape)
    kk=k.clone();vv=v.clone()
    pos=t.tensor([63],dtype=t.long,device='npu')
    ix=pos.expand(b).contiguous()
    mask=t.arange(cap,device='npu').view(1,-1).expand(b,-1).contiguous()>63
    def ref():
        q,a,d=[x.view(b,20,1,64).contiguous() for x in p.split(1280,dim=-1)]
        tn.scatter_update_(kk,ix,a,2)
        tn.scatter_update_(vv,ix,d,2)
        return tn.npu_incre_flash_attention(q,kk,vv,atten_mask=mask,num_heads=20,scale_value=.125,input_layout='BNSD',inner_precise=0)
    def alt():return decode(p,k,v,pos)
    a,q,g=graph_time(ref)
    c,o,h=graph_time(alt)
    dif=[];errs=[]
    for t0 in (0,1,4,12,37,56,63,64,96,120,127,165,191,192,255,259,271):
        if t0>=cap:continue
        p.copy_(rd(*p.shape))
        pos.fill_(t0);ix.fill_(t0)
        mask.copy_((t.arange(cap,device='npu')>t0).view(1,-1).expand(b,-1))
        g.replay();h.replay()
        assert t.equal(k,kk) and t.equal(v,vv),'cache mismatch'
        r=p[:,:,:1280].reshape(b,20,1,64).float()
        w=((r*.125)@k[:,:,:t0+1,:].float().transpose(2,3)).softmax(-1)
        expected=w@v[:,:,:t0+1,:].float()
        err=(o-expected).abs().max().item()
        diff=(q-o).abs().max().item()
        dif.append(diff);errs.append(err)
        assert err < .005 and diff<.008,(t0,err,diff,o.flatten()[:4],expected.flatten()[:4])
    print(json.dumps(dict(b=b,tests=len(dif),max_abs=max(errs),vs_ifa=max(dif),ifa_us=a,sa_us=c)))
    for t0 in [4,32,96,128,184,192,256]:
        if t0>=cap:continue
        pos.fill_(t0)
        for i in range(5):h.replay()
        t.npu.synchronize()
        st=time.perf_counter()
        for i in range(250):h.replay()
        t.npu.synchronize()
        print(json.dumps(dict(batch=b,pos=t0,sa_us=round((time.perf_counter()-st)*4000,3))))
if __name__=='__main__':
    t.npu.set_device(0)
    assert t.npu.device_count()==1 and '910B2' in t.npu.get_device_name(0)
    t.npu.config.allow_internal_format=False
    t.npu.matmul.allow_hf32=False
    t.manual_seed(1217)
    print(identity())
    with t.inference_mode():
        for b in (1,4,8,16,32):run(b)
    print('sa_ok')
