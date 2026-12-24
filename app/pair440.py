"""I412 FP16. Capture once on the bank owner. All real leases, waits, and replies belong to Relay."""
import copy,ctypes as ct
from pathlib import Path
from itertools import combinations
from time import monotonic_ns
import torch as t
from torch.nn.functional import embedding

def need(ok,msg):
    if not ok:raise RuntimeError('M440 '+msg)

def routes(n):
    need(type(n)is int and 0<=n<=3,'width')
    return tuple((v,u,*ids) for v in range(5) for u in range(5) if v!=u for ids in combinations([i for i in range(5)if i!=v and i!=u],n))
def word(ids):
    need(type(ids)is tuple and 2<=len(ids)<=5 and len(set(ids))==len(ids)
         and all(type(i)is int and 0<=i<5 for i in ids) and ids[2:]==tuple(sorted(ids[2:])),'route')
    return sum(i<<(3*j)for j,i in enumerate(ids))
def bind(lib,fn,count,ints=1):
    op=getattr(lib,fn+'440_launch')
    op.argtypes=[ct.c_void_p]*count+[ct.c_int]*ints
    op.restype=ct.c_int
    return op
def state(a):
    return dict(allocated=a.memory_allocated(),reserved=a.memory_reserved(),peak=a.max_memory_allocated(),free=a.mem_get_info()[0])

class Joined:
    def __init__(self,ss,initial,library,n):
        from bank440 import Five
        from norm440 import Residual
        import torch_npu
        first=ss[0]
        self.ss=ss;self.n=n;self.w=8+n
        self.roots=initial.roots
        self.tab=initial.tab
        self.a=first.engine.acc;self.device=first.device
        self.fmt=torch_npu.get_npu_format
        self.dec=first.decoder;self.proj=first.proj
        self.eos=int(first.engine.eos)
        self.bank=Five.__new__(Five)
        self.bank.__dict__.update(vars(first.dynamic.op.bank))
        # The shared packed weight bank uses 20 output stripes. Never replace its normal selector.
        extra=ct.CDLL(str(Path(library._name).resolve(strict=True).parent/'build'/'libcols395.so'))
        self.bank.expanded=extra
        wide=extra.cols395_launch
        wide.argtypes=self.bank.original335.argtypes
        wide.restype=ct.c_int
        old=self.bank.original335
        def issue(stream,x,w,b,s,y,m,k,n,mode):
            need(8<=m<=11 and k==1280 and n in (1280,3840,5120) and mode==0 and s is None,'wide call')
            return (old if n==1280 else wide)(stream,x,w,b,s,y,m,k,n,mode)
        self.bank.kernel=issue
        self.rn=Residual.__new__(Residual)
        self.rn.__dict__.update(vars(first.dynamic.fuse249))
        self.rn.op=bind(library,'rn',6);self.rn.calls=0
        self.fc=copy.copy(first.dynamic.fc293)
        self.fc.kernel=bind(library,'fc',5,2)
        self.reader=bind(library,'read',6)
        self.sa=bind(library,'self',7)
        self.ca=bind(library,'cross',6)
        self.end=bind(library,'end',6,2)
        self.refs={ids:t.tensor([word(ids)],dtype=t.int32,device=self.device)for ids in routes(n)}
        self.route=next(iter(self.refs.values())).clone()
        self.prompt=next(iter(first.t208_ids.values())).repeat(2,1)
        self.mask=first.mask40.first.reshape(1,-1).repeat(2,1)
        if n:self.mask=t.cat((self.mask,first.mask40.later.expand(n,-1)),0).contiguous()
        self.calls=0
        from bind502 import bind as select502
        select502(self,2,'J',Path(__file__).with_name('obj502')/'libmix502.so')

    def issue(self,fn,xs,*sizes):
        ptr=[x.data_ptr()for x in xs]
        need(len(set(ptr))==len(xs)and all(x and not x%32 for x in ptr),'alias')
        need(all(x.device==self.device and x.is_contiguous() and x.storage_offset()==0 and
                 (x.dtype in (t.long,t.int32)or(x.dtype==t.half and int(self.fmt(x))in(0,2)))for x in xs),'operand')
        need(fn(self.a.current_stream().npu_stream,*ptr,*sizes)==0,'kernel submit')
        self.calls+=1

    def body(self):
        from fusion249 import first249
        d,w=self.dec,self.w
        pos=t.empty((w+1,),device=self.device,dtype=t.long)
        tok=t.empty((w,1),device=self.device,dtype=t.long)
        self.issue(self.reader,[self.tab.table,self.route,self.prompt,pos,tok],w)
        x=d.embed_tokens(tok)+embedding(pos[:w],d.embed_positions.weight).unsqueeze(1)
        z=first249(x,d.layers[0].self_attn_layer_norm,w)
        for i,l in enumerate(d.layers):
            qkv=self.bank.apply(i,0,z)
            y=x.new_empty((w,1,1280))
            self.issue(self.sa,[qkv,y,*self.roots[0][i],pos,self.route],w)
            x,z=self.rn(x,self.bank.apply(i,1,y),3*i)
            q=self.bank.apply(i,2,z)*l.encoder_attn.scaling
            c=t.empty_like(q)
            self.issue(self.ca,[q,*self.roots[1][i],c,self.route],w)
            x,z=self.rn(x,self.bank.apply(i,3,c),3*i+1)
            y=l.activation_fn(self.bank.apply(i,4,z))
            x,z=self.rn(x,self.fc.project(y,i,w),3*i+2)
        # First three rows per prompt have no published score. No padded vocabulary rows.
        raw=self.proj(t.cat((z[3:4,0,:],z[7:,0,:]),0))
        post=raw.clone()
        post.masked_fill_(self.mask,float('-inf'))
        pick=post.argmax(1)
        flags=t.empty((w-6,),device=self.device,dtype=t.long)
        self.issue(self.end,[self.tab.table,self.route,pos,pick,flags],w,self.eos)
        return raw,post,flags

    def capture(self):
        a=self.a;stream=self.ss[0].stream
        def reset():
            for s in self.ss:
                s.pos.fill_(4);s.input.fill_(10);s.done.zero_()
        self.graph=a.NPUGraph()
        a.synchronize()
        with a.stream(stream):
            for _ in range(3):reset();self.body()
            reset()
        a.synchronize()
        with a.graph(self.graph,stream=stream):
            self.raw,self.post,self.flags=self.body()
        a.synchronize()
        need(self.rn.calls==384 and self.calls==4*66,'coverage')
        self.replay=self.graph.replay
        return self

class Twins:
    """One Relay owner. O completion is established by each submitting thread before enqueue."""
    def __init__(self,ss,relay,library,counts=(0,1,2,3)):
        from cohort208 import verify
        self.fam=f=relay.family389
        self.ss=tuple(ss)
        self.eos=f.eos
        self.relay=relay
        self.a=a=f.a
        self.slot=group=relay.dual[(0,1)].g
        need(t.is_inference_mode_enabled() and not f.pending and not any(relay.waiting)
             and not relay.failed and a.get_device_name(0)=='Ascend910B3' and len(ss)==5
             and all(x is y for x,y in zip(ss,f.ss,strict=True)) and group.tab is f.tab and
             group.roots is f.roots and self.eos==50257,'owner')
        self.lib=ct.CDLL(str(Path(library).resolve(strict=True)))
        used={x['pool'] for x in f.stats}|{str(z.graph.pool())for z in relay.solo389}
        self.stats=[];self.joins={}
        for n in counts:
            a.synchronize()
            prior=state(a)
            need(n not in self.joins and prior['free']>3<<30,'capture')
            at=monotonic_ns()
            g=self.joins[n]=Joined(ss,group,self.lib,n).capture()
            elapsed=monotonic_ns()-at
            pool=str(g.graph.pool())
            need(pool not in used,'pool')
            used.add(pool)
            self.stats.append(dict(n=n,elapsed=elapsed,prior=prior,after=state(a),pool=pool,routes=len(g.refs)))
        verify(f.roots,*ss)
        f.tab.verify()

    def launch(self,fresh,guards,peers):
        ids=fresh+peers
        g=self.joins[len(peers)]
        f=self.fam
        need(len(fresh)==len(guards)==2 and ids in g.refs and all(
            i in f.pending and f.pending[i][0] is k for i,k in zip(fresh,guards)) and not any(
            i in f.pending for i in peers),'lease')
        for j,i in enumerate(fresh):g.prompt[j:j+1].copy_(f.producers[i].f.ids)
        g.route.copy_(g.refs[ids])
        g.replay()
        for j,i in enumerate(fresh):
            p=f.producers[i].f
            p.raw.copy_(g.raw[j:j+1]);p.post.copy_(g.post[j:j+1])
        return g

    def finish(self,fresh,guards,peers):
        # As with Family.finish, don't expose results or recycle a lease before readback.
        g=self.launch(fresh,guards,peers)
        return self.publish(g,fresh)

    def publish(self,g,fresh):
        picks=g.flags.cpu().tolist()
        need(all(0<=x<self.eos for x in picks[:2]) and all(0<=x<=self.eos for x in picks[2:]),'readback')
        for i in fresh:
            s=self.ss[i]
            for k in range(32):s.cache.is_updated[k]=True
            s.unmasked=self.fam.producers[i].f.raw
            if hasattr(s,'audit241'):s.audit241.append((s.engine.ticket205,'C440'))
            del self.fam.pending[i]
        return picks
