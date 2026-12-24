"""I378 FP16. Capture once on the bank owner. All real leases, waits, and replies belong to Relay."""
import copy,ctypes as ct
from pathlib import Path
from itertools import combinations
from time import monotonic_ns
import torch as t
from torch.nn.functional import embedding

def need(ok,msg):
    if not ok:raise RuntimeError('M382 '+msg)

def routes(n):
    need(type(n)is int and 1<=n<=4,'width')
    return tuple((v,*ids) for v in range(5) for ids in combinations([i for i in range(5)if i!=v],n))
def word(ids):
    need(type(ids)is tuple and 2<=len(ids)<=5 and len(set(ids))==len(ids)
         and all(type(i)is int and 0<=i<5 for i in ids) and ids[1:]==tuple(sorted(ids[1:])),'route')
    return sum(i<<(3*j)for j,i in enumerate(ids))
def bind(lib,fn,count,ints=1):
    op=getattr(lib,fn+'382_launch')
    op.argtypes=[ct.c_void_p]*count+[ct.c_int]*ints
    op.restype=ct.c_int
    return op
def state(a):
    return dict(allocated=a.memory_allocated(),reserved=a.memory_reserved(),peak=a.max_memory_allocated(),free=a.mem_get_info()[0])

class ProducerGraph:
    """Static single-slot producer. Input is that slot's existing F staging buffer."""
    def __init__(self,s):
        from producer241 import Producer
        self.f=f=s.prefix241['F']
        self.writer=Producer(f.bank241,s)
        need(f.s is s and f.bank241 is (s.source451 if hasattr(s,'source451')else s.prefix241['O'].bank241),'source')
        a=s.engine.acc
        self.graph=a.NPUGraph()
        a.synchronize()
        with a.stream(s.stream):
            for _ in range(3):self.writer.run(f.h,'O')
        a.synchronize()
        with a.graph(self.graph,stream=s.stream):self.writer.run(f.h,'O')
        a.synchronize()
        self.replay=self.graph.replay
        need(self.writer.calls==4,'O capture')

class Joined:
    def __init__(self,ss,initial,library,n):
        from bank382 import Five
        from norm382 import Residual
        import torch_npu
        first=ss[0]
        self.ss=ss;self.n=n;self.w=4+n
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
            need(5<=m<=8 and k==1280 and n in (1280,3840,5120) and mode==0 and s is None,'wide call')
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
        self.prompt=next(iter(first.t208_ids.values())).clone()
        self.mask=t.cat((first.mask40.first.view(1,-1),first.mask40.later.expand(n,-1)),0).contiguous()
        self.calls=0
        from profile616 import active
        if active():
            from bind499 import bind as select499
            select499(self,'O',Path(__file__).with_name('obj499')/'libmix499.so')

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
        # First three prompt rows have no published score. No padded vocabulary rows.
        raw=self.proj(z[3:,0,:])
        post=raw.clone()
        post.masked_fill_(self.mask,float('-inf'))
        pick=post.argmax(1)
        flags=t.empty((w-3,),device=self.device,dtype=t.long)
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

class Family:
    """One owner only. Producers and joins are ordered on the current stream by default.
    To migrate a prepared slot to another stream the caller must first establish an event dependency.
    """
    def __init__(self,ss,relay,library,counts=(1,2,3,4)):
        from cohort208 import verify
        from _full157 import bridge126
        self.p4=bridge126
        self.ss=tuple(ss)
        need(t.is_inference_mode_enabled()and len(ss)==5 and not any(relay.waiting)and
             not relay.failed and counts and len(set(counts))==len(counts),'idle startup')
        group=relay.dual[(0,1)].g
        verify(group.roots,*ss)
        group.tab.verify()
        need(all(x is y for x,y in zip(group.tab.ss,ss,strict=True)),'control table order')
        zero=ss[0]
        self.eos=zero.engine.eos
        self.a=a=zero.engine.acc
        need(self.eos==50257 and a.get_device_name(0)=='Ascend910B3' and
             len(zero.decoder.layers)==32 and all(s.t208_row==i and s.p==4 and s.length==260 and
             s.decoder is zero.decoder and s.proj is zero.proj and s.engine.eos==self.eos and
             s.dynamic.op.bank is zero.dynamic.op.bank and s.dynamic.fc293.mode==1 and
             s.mask40.first.shape==s.mask40.later.shape and len(s.prefix241['F'].origin349.dst)==32
             for i,s in enumerate(ss)),'I378 B3 geometry')
        self.lib=ct.CDLL(str(Path(library).resolve(strict=True)))
        self.producers={};self.joins={}
        self.stats=[];self.pending={}
        used=set()
        for kind,keys in [('producer',range(5)),('join',counts)]:
            for i in keys:
                a.synchronize()
                b=state(a)
                need(b['free']>3*(1<<30),'capture headroom')
                start=monotonic_ns()
                if kind=='producer':o=self.producers[i]=ProducerGraph(ss[i])
                else:o=self.joins[i]=Joined(ss,group,self.lib,i).capture()
                elapsed=monotonic_ns()-start
                tag=str(o.graph.pool())
                need(tag not in used,'pool collision')
                used.add(tag)
                self.stats.append(dict(kind=kind,i=i,ns=elapsed,pool=tag,prior=b,after=state(a)))
        self.roots=group.roots
        self.tab=group.tab
        verify(self.roots,*ss)
        self.tab.verify()

    def prepare(self,fresh,h,prompt):
        # The caller owns this slot exclusively until commit or explicit recovery.
        need(type(fresh)is int and 0<=fresh<5 and fresh not in self.pending,'new lease')
        s=self.ss[fresh];o=self.producers[fresh];f=o.f
        ids=s.t208_ids[tuple(prompt)]
        need(s.p4 is f and h.shape==f.h.shape and h.device==ids.device==f.h.device and
             h.dtype==f.h.dtype and h.is_contiguous()and h.data_ptr()!=f.h.data_ptr(),'F source')
        guard=object()
        self.pending[fresh]=(guard,ids)
        s.live=4;s.seen=[]
        f.h.copy_(h)
        f.ids.copy_(ids)
        self.p4.reset(s)
        reduced=getattr(o,'compact762',None)
        if reduced is None:o.replay()
        else:reduced.launch(fresh,o)
        return guard

    def finish(self,fresh,guard,peers):
        ids=(fresh,*peers)
        g=self.joins[len(peers)]
        need(ids in g.refs and fresh in self.pending and self.pending[fresh][0]is guard and
             not any(i in self.pending for i in peers),'invalid lease')
        s=self.ss[fresh];f=self.producers[fresh].f
        g.prompt.copy_(f.ids)
        g.route.copy_(g.refs[ids])
        g.replay()
        # Retain private first-token diagnostics even after this width is reused.
        f.raw.copy_(g.raw[:1]);f.post.copy_(g.post[:1])
        picks=g.flags.cpu().tolist()
        need(0<=picks[0]<self.eos and all(0<=x<=self.eos for x in picks[1:]),'invalid inputs, advanced or stopped')
        for i in range(32):s.cache.is_updated[i]=True
        s.unmasked=f.raw
        if hasattr(s,'audit241'):s.audit241.append((s.engine.ticket205,'M382'))
        del self.pending[fresh]
        return picks

    def run(self,fresh,h,prompt,peers):
        need(type(peers)is tuple and len(peers)in self.joins and (fresh,*peers)in self.joins[len(peers)].refs and
             not any(i in self.pending for i in peers),'participants')
        return self.finish(fresh,self.prepare(fresh,h,prompt),peers)
