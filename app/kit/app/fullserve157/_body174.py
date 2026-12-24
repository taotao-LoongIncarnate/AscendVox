"""One static device graph. Only decoder self attention is replaced while recording it."""
from contextlib import contextmanager
from pathlib import Path
import ctypes as ct
import torch as t
from _full157.memory52 import check,pool_id
from _full157 import bridge126 as p4
from _full157.zero108 import LaterZero
from _full157 import mask40
import hashlib

def arrays(s,c):
    return [x for l in p4.layers(s,c) for x in (l.keys,l.values)]
def digest(*tensors):
    h=hashlib.sha256()
    for a in tensors:
        b=a.detach().cpu().contiguous().numpy()
        h.update(b.data)
    return h.hexdigest()

class Prefix:
    def __init__(self,s,h,pr):
        self.h=h.clone()
        self.ids=t.tensor(pr,dtype=t.long,device=h.device)
        self.s=s
        s.live=4;s.seen=[]
        s.recording=True
        acc=s.engine.acc
        if s.stream is None:s.stream=acc.Stream()
        self.graph=acc.NPUGraph()
        s.engine.sync()
        s.stream.wait_stream(acc.current_stream())
        with acc.stream(s.stream):
            for _ in range(3):p4.body(s,self.h,self.ids)
        acc.current_stream().wait_stream(s.stream)
        s.engine.sync()
        with acc.graph(self.graph,stream=s.stream):self.post,self.raw=p4.body(s,self.h,self.ids)
        s.engine.sync()
        s.recording=False
    def __call__(self,h,pr):
        s=self.s
        s.live=4;s.seen=[]
        self.h.copy_(h)
        self.ids.copy_(t.tensor(pr,dtype=t.long,device='cpu'))
        p4.reset(s)
        self.graph.replay()
        for i in range(len(s.decoder.layers)):s.cache.is_updated[i]=True
        s.unmasked=self.raw
        return self.post
def plant(s,h,pr):
    s.recording=True
    try:return s.prefill(h,pr)
    finally:s.recording=False


class Kernel:
    def __init__(self,file):
        import torch_npu
        self.format=torch_npu.get_npu_format
        self.lib=ct.CDLL(str(Path(file).resolve(strict=True)))
        self.call=self.lib.self174_launch
        self.call.argtypes=[ct.c_void_p]*9
        self.call.restype=ct.c_int
    def __call__(self,q,k,v,keys,vals,pos,done):
        y=t.empty_like(q)
        xs=(q,k,v,y,keys,vals,pos,done)
        device=t.device('npu',t.npu.current_device())
        ptr=[]
        for i,a in enumerate(xs):
            shape=(1,1,1280) if i<4 else ((1,20,260,64) if i<6 else (1,))
            typ=t.float16 if i<6 else (t.long if i==6 else t.bool)
            check(a.shape==shape and a.dtype==typ and a.device==device and a.is_contiguous() and
                  a.storage_offset()==0 and a.data_ptr()%32==0,'AIV operand')
            if i<6:check(int(self.format(a)) in (0,2),'AIV physical format')
            ptr.append(a.data_ptr())
        check(len(set(ptr))==8,'AIV alias')
        stream=t.npu.current_stream().npu_stream
        check(self.call(stream,*ptr)==0,'self174 submission')
        return y

def bind_one(s,mod,op,i,trace):
    layer=p4.layers(s)[i]
    def call(hidden_states,key_value_states=None,past_key_values=None,attention_mask=None,
             layer_head_mask=None,output_attentions=False,cache_position=None,**extra):
        check(key_value_states is None and past_key_values is s.cache and cache_position is s.pos
              and not output_attentions and layer_head_mask is None and mod.layer_idx==i
              and mod.scaling==0.125 and hidden_states.shape==(1,1,1280),'self174 dispatch')
        check(s.engine.acc.current_stream()==s.stream,'wrong capture stream')
        trace.append(i)
        # Keep the three FP16 projections, biases, output projection and all residuals unchanged.
        q,k,v=mod.q_proj(hidden_states),mod.k_proj(hidden_states),mod.v_proj(hidden_states)
        y=op(q,k,v,layer.keys,layer.values,cache_position,s.done)
        return mod.out_proj(y),None
    return call

@contextmanager
def patch(s,op):
    saved=[];trace=[]
    try:
        for i,l in enumerate(s.decoder.layers):
            m=l.self_attn
            check('forward' not in vars(m),'nonstandard attention')
            saved.append(m)
            m.forward=bind_one(s,m,op,i,trace)
        yield trace
    finally:
        for m in saved:del m.forward

def body(s):
    # Absolute position feeds the HF positional embedding, AIV prefix and token history.
    # The dummy 4-D mask is passed through HF and not read by the causal single-query kernel.
    inactive=s.done.long()
    scores=s.forward(s.input,s.cross_marker,s.pos,s.mask[:1,:].view(1,1,1,s.length))
    raw=s.unmasked
    write_at=s.pos-inactive
    nxt=s.choose(scores)
    s.tokens.index_copy_(0,write_at,nxt[None])
    s.pos.add_(1-inactive)
    return raw,scores

class Dynamic:
    def __init__(self,s,op):
        acc=s.engine.acc
        stream=s.stream
        self.graph=acc.NPUGraph()
        self.op=op
        s.recording=True
        try:
            with patch(s,op)as trace:
                def reset():
                    s.pos.fill_(4);s.done.zero_();s.input.copy_(s.tokens[3:4])
                s.engine.sync()
                stream.wait_stream(acc.current_stream())
                with acc.stream(stream):
                    for _ in range(3):
                        reset();body(s)
                    reset()
                acc.current_stream().wait_stream(stream)
                s.engine.sync()
                with acc.graph(self.graph,stream=stream):
                    self.raw,self.post=body(s)
                s.engine.sync()
                check(trace==list(range(32))*4,'missing layer call')
        finally:s.recording=False
        check(tuple(pool_id(self.graph.pool()))!=tuple(pool_id(s.p4.graph.pool())),'pool collision')
        self.replay=self.graph.replay

def synthetic(op):
    """Test stale tails, position changes on replay and the post-EOS no-write path separately."""
    acc=t.npu
    gen=t.Generator().manual_seed(174)
    def rand(*shape):return (t.randn(*shape,generator=gen)*.5).half()
    q,k,v=[rand(1,1,1280)for _ in range(3)]
    oldk,oldv=[rand(1,20,260,64)for _ in range(2)]
    Q,K,V,A,B=[x.to('npu') for x in (q,k,v,oldk,oldv)]
    pos=t.full((1,),4,device='npu',dtype=t.long)
    done=t.zeros(1,device='npu',dtype=t.bool)
    stream=acc.Stream();g=acc.NPUGraph()
    acc.synchronize()
    with acc.stream(stream):
        for _ in range(3):op(Q,K,V,A,B,pos,done)
    acc.synchronize()
    with acc.graph(g,stream=stream):out=op(Q,K,V,A,B,pos,done)
    acc.synchronize()
    results=[]
    for i,p in enumerate([4,5,11,12,31,32,63,64,127,128,131,132,191,192,193,255,258,259,4]):
        # Poison the old current column as well; effective reads must exclude it.
        q1,k1,v1=[r if i%2==0 else -r for r in (q,k,v)]
        a,b=oldk.clone(),oldv.clone()
        for x in (a,b):x[:,:,p:]=119.
        for dst,x in zip((Q,K,V,A,B),(q1,k1,v1,a,b)):dst.copy_(x)
        done.zero_();pos.fill_(p)
        g.replay()
        for hold,dev,z in ((a,A,k1),(b,B,v1)):
            hold[:,:,p].copy_(z.view(1,20,64))
            check(t.equal(hold.view(t.int16),dev.cpu().view(t.int16)),'AIV prefix/suffix write')
        expected=(q1.view(1,20,1,64).float().mul(.125)@a[:,:,:p+1].float().transpose(2,3)).softmax(-1)@b[:,:,:p+1].float()
        delta=float((expected-out.cpu().view_as(expected).float()).abs().max())
        check(delta<.005,'AIV prefix reduction')
        done.fill_(True);K.zero_();V.zero_();g.replay()
        check(t.equal(A.cpu().view(t.int16),a.view(t.int16))and t.equal(B.cpu().view(t.int16),b.view(t.int16)),'post EOS write')
        results.append((p,delta))
    return results

def boundary(s):
    """Replay the SAME decoder graph out of order; position and active state are device values."""
    rows=[]
    for p in [4,5,11,12,67,68,131,132,191,192,255,258,4]:
        s.done.zero_();s.pos.fill_(p);s.input.fill_(42);s.tokens.fill_(-1)
        for a in arrays(s,False):a.zero_()
        s.dynamic.replay()
        check(int(s.pos.item())==p+1 and int(s.tokens[p,0])==int(s.input.item()),'wrong write position')
        xs=[x.cpu() for x in arrays(s,False)]
        check(all(t.count_nonzero(x[:,:,p]).item() and not t.count_nonzero(x[:,:,:p]).item()
                  and not t.count_nonzero(x[:,:,p+1:]).item() and t.isfinite(x).all().item() for x in xs),'logical head boundary')
        first=digest(*xs)
        s.done.fill_(True);s.input.fill_(s.engine.eos);s.tokens[p].fill_(s.engine.eos)
        s.dynamic.replay()
        check(int(s.pos.item())==p+1 and int(s.input.item())==s.engine.eos and bool(s.done.item())
              and int(s.tokens[p,0])==s.engine.eos and (s.tokens[:p]==-1).all().item()
              and (s.tokens[p+1:]==-1).all().item() and first==digest(*arrays(s,False)),'post EOS guard')
        rows.append([p,first])
    check(rows[0]==rows[-1],'long to short reset')
    return rows
