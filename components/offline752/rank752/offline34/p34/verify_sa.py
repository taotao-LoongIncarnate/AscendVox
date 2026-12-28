"""Ascend 910B2. FP16 fixed-graph microbenchmarks; not end-to-end results.

python -Bu verify_sa.py
python -Bu verify_sa.py --batches 128 160 192 200 --rounds 3 --repeat 12
python -Bu verify_sa.py --sa-only --batches 200 --caps 192

Each split variant executes two halves and a concatenation in ONE graph.
The once variant executes the identical operation on the entire width.
For SA, both sides mutate a separate copy of the same KV cache. Other
operators use identical read-only inputs. Cross attention includes all
20 heads and the same 900-frame PSE shift as the live inference path.
Timings cover warmed repeated replay, with one sync at each sampling edge.
"""
import argparse,gc,json,math,statistics,sys,time
from pathlib import Path

v=Path(__file__).resolve().parent/'engine/b2_round2/v11'
sys.path.insert(0,str(v))
import torch as t
import torch.nn.functional as F
import torch_npu as tn
import sawrapper as sa
A=t.npu
H=20
D=64
DIM=H*D

def emit(**fields):
    print(json.dumps(fields,allow_nan=False),flush=True)

def rand(*shape):
    return t.randn(*shape,dtype=t.float16,device='npu')

def capture(fn):
    stream=A.Stream()
    stream.wait_stream(A.current_stream())
    with A.stream(stream):
        for _ in range(3):fn()
    A.synchronize()
    graph=A.NPUGraph()
    with A.graph(graph,stream=stream):
        output=fn()
    A.synchronize()
    for _ in range(3):graph.replay()
    A.synchronize()
    return graph,output,stream

def report(args,b,op,split,once,repeats=None,**fields):
    repeats=repeats or args.repeat
    samples={'split':[],'once':[]}
    for j in range(args.rounds):
        for label,g in [('split',split[0]),('once',once[0])][::(-1)**j]:
            A.synchronize()
            start=time.perf_counter()
            for _ in range(repeats):g.replay()
            A.synchronize()
            samples[label].append((time.perf_counter()-start)*1.e6/repeats)
    med={key:statistics.median(values) for key,values in samples.items()}
    seconds=med['once']*1.e-6
    if 'flops' in fields:fields['once_tflops']=fields['flops']/seconds/1.e12
    if 'kv_read_bytes' in fields:fields['once_kv_gbs']=fields['kv_read_bytes']/seconds/1.e9
    emit(batch=b,op=op,repeat=repeats,us=med,raw=samples,
         once_us_per_row=med['once']/b,split_over_once=med['split']/med['once'],
         once_faster=med['once']<med['split'],**fields)

def sample(z):
    # Include both sides of the split and the final physical row/head.
    b=z.shape[0]
    return t.cat([t.cat([z[i:i+1,:1].cpu(),z[i:i+1,-1:].cpu()],dim=1)
                  for i in (0,b//2-1,b//2,b-1)]).float()

def reference(q,k,v,shift=None):
    scores=(sample(q)*.125)@sample(k).transpose(2,3)
    if shift is not None:scores+=shift[:,:1].cpu().float()
    return scores.softmax(-1)@sample(v)

def compare(r,o):
    assert tuple(r.shape)==tuple(o.shape)
    a,b=r.float(),o.float()
    d=(b-a).abs()
    err=d.max().item()
    rrms=(d.square().mean()/a.square().mean().clamp_min(1.e-12)).sqrt().item()
    assert math.isfinite(err) and math.isfinite(rrms) and rrms<.01,(err,rrms)
    return dict(max_abs=err,relative_rms=rrms)

def self_attention(args,b,cap):
    p=rand(b,1,3840)
    k=rand(b,H,cap,D)
    v=rand(b,H,cap,D)
    kk,vv=k.clone(),v.clone()
    pos=t.tensor([4],device='npu',dtype=t.long)
    h=b//2
    def split():
        return t.cat([sa.decode(p[:h],k[:h],v[:h],pos),sa.decode(p[h:],k[h:],v[h:],pos)])
    def once():return sa.decode(p,kk,vv,pos)
    g=capture(split)
    f=capture(once)
    max_ref=0.
    check_positions=[i for i in (0,4,31,63,64,96,127,183,184,187,191,192,255,259,271) if i<cap]
    for i in check_positions:
        p.copy_(rand(*p.shape))
        pos.fill_(i)
        g[0].replay()
        f[0].replay()
        A.synchronize()
        assert t.equal(g[1],f[1]) and t.equal(k,kk) and t.equal(v,vv),('SA split mismatch',b,i)
        assert t.equal(kk[:,:,i,:],p[:,:,DIM:2*DIM].reshape(b,H,D)),('K write',b,i)
        assert t.equal(vv[:,:,i,:],p[:,:,2*DIM:].reshape(b,H,D)),('V write',b,i)
        if i in (0,63,187,192,cap-1):
            r=reference(p[:,:,:DIM].reshape(b,H,1,D),kk[:,:,:i+1,:],vv[:,:,:i+1,:])
            err=(sample(f[1])-r).abs().max().item()
            assert err<.005,('SA reference',b,i,err)
            max_ref=max(max_ref,err)
    for i in args.positions:
        if i>=cap:continue
        pos.fill_(i)
        g[0].replay()
        f[0].replay()
        A.synchronize()
        assert t.equal(g[1],f[1])
        report(args,b,'sa',g,f,repeats=args.repeat,position=i,cap=cap,exact=True,
               positions_checked=len(check_positions),sample_fp32_max=max_ref)

def immutable(args,b,op,fn,**meta):
    h=b//2
    # Both graph captures reuse the same inputs and weights. No split data copies.
    split=capture(lambda:t.cat([fn(slice(None,h)),fn(slice(h,None))]))
    once=capture(lambda:fn(slice(None)))
    values=compare(split[1],once[1])
    report(args,b,op,split,once,**values,**meta)

def projection(args,b,name,inputs,outputs,bias=True):
    x=rand(b,1,inputs)
    w=rand(outputs,inputs).mul_(inputs**-.5)
    z=rand(outputs).mul_(.01) if bias else None
    immutable(args,b,name,lambda s:F.linear(x[s],w,z),flops=2*b*inputs*outputs,
              in_features=inputs,out_features=outputs)

def ifa(args,b,frames):
    q=rand(b,H,1,D)
    k=rand(b,H,frames,D)
    v=rand(b,H,frames,D)
    shift=None
    if frames==900:
        shift=q.new_zeros((1,H,1,frames))
        shift[:,:,:,760:860]=math.log(7.)
    def forward(s):
        return tn.npu_incre_flash_attention(q[s],k[s],v[s],pse_shift=shift,atten_mask=None,
            num_heads=H,scale_value=.125,input_layout='BNSD',inner_precise=0)
    out=forward(slice(None))
    err=(sample(out)-reference(q,k,v,shift)).abs().max().item()
    assert err<.008,('IFA reference',b,frames,err)
    immutable(args,b,'cross_ifa',forward,frames=frames,kv_read_bytes=2*b*frames*DIM*2,
              pse=shift is not None,sample_fp32_max=err)

def clear():
    A.synchronize()
    gc.collect()
    A.empty_cache()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batches',nargs='+',type=int,default=[100,128,160,192,200])
    p.add_argument('--positions',nargs='+',type=int,default=[15,47,95])
    p.add_argument('--caps',nargs='+',type=int,choices=(192,272),default=[192,272])
    p.add_argument('--frames',nargs='+',type=int,choices=(900,1500),default=[900,1500])
    p.add_argument('--rounds',type=int,default=3)
    p.add_argument('--repeat',type=int,default=24)
    p.add_argument('--sa-only',action='store_true')
    p.add_argument('--skip-head',action='store_true')
    args=p.parse_args()
    assert args.rounds>0 and args.repeat>0 and all(2<=b<=200 for b in args.batches)
    assert all(0<=i<272 for i in args.positions)
    A.set_device(0)
    assert '910B2' in A.get_device_name(0)
    A.config.allow_internal_format=False
    A.matmul.allow_hf32=False
    t.manual_seed(1217)
    t.set_num_threads(2)
    emit(event='micro_start',device=A.get_device_name(0),runtime=str(t.__version__),
         npu=str(getattr(tn,'__version__','unknown')),args=vars(args),identity=sa.identity())
    with t.inference_mode():
        for b in args.batches:
            for cap in args.caps:
                self_attention(args,b,cap)
                clear()
            if not args.sa_only:
                for name,i,j in [('qkv',1280,3840),('attention_out',1280,1280),
                                ('ffn_up',1280,5120),('ffn_down',5120,1280)]:
                    projection(args,b,name,i,j)
                if not args.skip_head:projection(args,b,'lm_head',1280,51868,False)
                clear()
                for frames in args.frames:
                    ifa(args,b,frames)
                    clear()
            emit(event='batch_ok',batch=b)
    emit(event='micro_ok',batches=args.batches)
if __name__=='__main__':main()
