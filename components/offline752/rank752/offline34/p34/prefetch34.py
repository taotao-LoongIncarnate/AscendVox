"""Offline only. A bounded encoder producer invoked by completed decoder issue groups.
The host decoder retains sole ownership of the current batch, history, checks and retries.
"""
from contextlib import contextmanager
from types import SimpleNamespace as NS
from time import perf_counter as now

def guard(x,*args):
    if not x:
        raise RuntimeError(args)

class Replay:
    def __init__(self,owner,width,raw):
        self.owner,self.width,self.raw=owner,width,raw
    def replay(self):
        return self.owner.replay(self.width,self.raw)

class Stage:
    def __init__(self,eng,mode,stream,select,keys,t0,ops):
        guard(mode in ("C","B"),"P must bypass the stage")
        guard(ops.ET==10 and ops.NG==20 and len(keys)>0,"B10/200 required")
        self.eng,self.acc,self.mode,self.main,self.select=eng,eng.acc,mode,stream,select
        self.keys,self.ops,self.t0=tuple(keys),ops,t0
        self.side=self.acc.Stream()
        guard(int(self.main.npu_stream)!=int(self.side.npu_stream),"aux alias")
        self.private=eng.torch.empty((200,max(ops.MAP16[q] for q in self.keys),1280),
                                     dtype=eng.dtype,device=eng.device)
        self.segments=[]
        self.handoffs=[]
        self.fallbacks=[]
        self.pending=None
        self.active=False
        self.inflight=False
        self.closed=False
        self.expected=0
        self.current=-1
        self.peak=200
        self.start=None

    def root(self,i):
        frames=self.ops.MAP16[self.keys[i]]
        return next((q for q in self.eng.slots.values() if q.b==200 and
                 getattr(q,"penc",None) is not None and tuple(q.penc.shape)==(200,frames,1280)),None)

    def launch(self,i,items):
        """Commit completed tiles only when the original caller advances to the matching batch."""
        guard(not self.closed and not self.active and not self.inflight and i==self.expected and
              self.current==i-1 and len(items)==200,"incorrect launch",i)
        guard(self.eng.frames14==self.keys[i],"shape not selected")
        q=self.pending
        if q is None:
            result=self.ops.pair(self.eng,items,self.main,i)
        else:
            guard(q.bid==i and len(q.items)==len(items) and all(x is y for x,y in zip(items,q.items,strict=True)),
                  "next batch was changed before handoff")
            parts=q.parts
            n=len(parts)
            guard(1<=n<=self.ops.NG and all(v.bid==i*self.ops.NG+j for j,v in enumerate(parts)),
                  "out of order/missing encoder tile")
            root=self.root(i)
            guard(root is not None and root.penc.data_ptr()!=self.private.data_ptr(),"root alias")
            hs=root.penc
            guard(hs.is_contiguous() and hs.shape==q.hs.shape,"private geometry")
            with self.acc.stream(self.main):
                first=self.ops.stamp(self.acc)
                hs[:n*10].copy_(q.hs[:n*10])
                committed=self.ops.stamp(self.acc)
            self.handoffs.append((i,n,first,committed,now()-self.t0))
            for j in range(n,self.ops.NG):
                parts.append(self.ops.encode(self.eng,items[j*10:(j+1)*10],self.main,i*self.ops.NG+j,
                                             hs[j*10:(j+1)*10]))
            with self.acc.stream(self.main):
                last=self.ops.stamp(self.acc)
            result=NS(items=items,bid=i,ps=[x for v in parts for x in v.ps],hs=hs,begin=parts[0].begin,
                features=sum(v.features for v in parts),first=parts[0].first,last=last,stream=self.main,
                submitted=now(),join=parts[-1].last if n<self.ops.NG else first,second_s=parts[1].begin,
                parts=tuple((v.first,v.last) for v in parts))
            self.pending=None
        self.expected=i+1
        return result

    def ready(self,i,root,items):
        if items is None or i+1>=len(self.keys):
            return "end"
        if root is None or len(items)!=200:
            return "batch_geometry"
        if root.a.check_every!=4 or root.a.decoder_mode!="graph" or set(root.children)!=set(root.targets):
            return "decoder_geometry"
        if any(z.graph is None for z in (root,*root.children.values())):
            return "uncaptured"
        nxt=self.root(i+1)
        if nxt is None or nxt.penc.data_ptr()==self.private.data_ptr() or root.penc.data_ptr()==self.private.data_ptr():
            return "no_private_bank"
        front=getattr(self.eng,"front17",None)
        if front is None or front.methods.get(self.keys[i+1]) not in ("stream","mel","mel_conv"):
            return "frontend"
        if self.eng.frames14!=self.keys[i] or int(self.acc.current_stream().npu_stream)!=int(self.main.npu_stream):
            return "stream_or_layout"
        return None

    @contextmanager
    def encoder_scope(self,key):
        # Python dispatch is single-owner. No callback into the decoder is allowed here.
        e=self.eng
        opt=e._encoder_opt
        front=e.front17
        keep=(e.frames14,e.protect_loops,opt.compress_from,opt.use_mass,opt.keep_to,opt.pool_stride,front.s)
        try:
            self.select(key)
            e.protect_loops=keep[1]
            front.s=self.side
            yield
        finally:
            e.frames14,e.protect_loops,opt.compress_from,opt.use_mass,opt.keep_to,opt.pool_stride,front.s=keep

    def decode(self,i,hs,ps,following):
        """Hook only the current B200 main decode. No hook escapes to B1 retries."""
        guard(self.current==i-1 and self.expected==i+1 and self.pending is None and not self.active and
              not self.inflight and not self.closed,"wrong decoder owner")
        self.current=i
        slot=self.root(i)
        why=self.ready(i,slot,following)
        if why is not None:
            self.fallbacks.append(dict(batch=i,reason=why))
            return self.eng.decode(hs,ps)
        guard(slot.penc is hs and len(ps)==200,"input ownership")
        nframe=self.ops.MAP16[self.keys[i+1]]
        view=self.private.view(-1)[:200*nframe*1280].view(200,nframe,1280)
        self.pending=NS(bid=i+1,items=tuple(following),hs=view,parts=[])
        self.active=True
        self.issued=0
        self.start=None
        bound=[(z,z.graph) for z in (slot,*slot.children.values())]
        try:
            for z,g in bound:
                z.graph=Replay(self,z.b,g)
            out=self.eng.decode(hs,ps)
            guard(self.issued>=3 and (self.issued-3)%4==0 and self.start is None,
                  "incomplete group",i,self.issued)
            guard(len(self.pending.parts)==min(self.ops.NG,(self.issued-3)//4),"prefetch count")
            if not self.pending.parts:
                self.pending=None
            return out
        finally:
            for z,g in bound:
                z.graph=g
            self.active=False
            self.start=None

    def replay(self,width,raw):
        guard(self.active and not self.inflight,"unexpected graph entry")
        n=self.issued
        q=self.pending
        enabled=n>=3 and len(q.parts)<self.ops.NG
        if enabled and (n-3)%4==0:
            guard(self.start is None,"duplicate window")
            self.start=(width,self.ops.stamp(self.acc),now())
        out=raw.replay()
        self.issued+=1
        if enabled:
            guard(width==self.start[0],"width changed inside an EOS group")
            if (self.issued-3)%4==0:
                self.submit(q,self.start)
                self.start=None
        return out

    def submit(self,q,begin):
        width,start,host_begin=begin
        end=self.ops.stamp(self.acc)
        j=len(q.parts)
        guard(not self.inflight and j<self.ops.NG and q.bid==self.current+1,"invalid outstanding count")
        self.inflight=True
        host_sent=now()
        try:
            with self.acc.stream(self.side):
                # The only treatment difference between C and B is this dependency edge.
                self.side.wait_event(end if self.mode=="C" else start)
                side_begin=self.ops.stamp(self.acc)
                with self.encoder_scope(self.keys[q.bid]):
                    part=self.ops.encode(self.eng,q.items[10*j:10*(j+1)],self.side,
                        self.ops.NG*q.bid+j,q.hs[10*j:10*(j+1)])
            host_post=now()
            self.main.wait_event(part.last)
            join=self.ops.stamp(self.acc)
            # This is intentionally bounded. The next EOS read, cache move or retry can
            # only proceed after the encoder has stopped using its feature and output storage.
            join.synchronize()
            done=now()
        except BaseException:
            # Never attempt another inference after an uncertain device write.
            self.side.synchronize()
            raise
        finally:
            self.inflight=False
        q.parts.append(part)
        self.peak=max(self.peak,200+10*len(q.parts))
        self.segments.append((dict(batch=self.current,tile=j,next_batch=q.bid,width=width,
              shape=self.keys[q.bid],replay_end=self.issued,begin_s=host_begin-self.t0,
              done_s=done-self.t0,host_ms=1000*(done-host_begin),issue4_ms=1000*(host_sent-host_begin),
              host_submit_ms=1000*(host_post-host_sent),host_wait_ms=1000*(done-host_post),
              host_feature_ms=1000*part.features),start,end,side_begin,part.first,part.last,join))

    def close(self):
        if self.closed:
            return
        self.side.synchronize()
        self.closed=True

    def report(self):
        guard(self.closed and not self.active and not self.inflight and self.pending is None and
              self.expected==len(self.keys) and self.current==len(self.keys)-1,"unconsumed resources")
        dt=self.ops.interval
        windows=[]
        for row,start,end,side_begin,first,last,join in self.segments:
            d=dt(start,end)
            e=dt(first,last)
            f=dt(side_begin,first)
            total=dt(start,join)
            windows.append(dict(row,decoder_ms=d,encoder_ms=e,feature_event_ms=f,
                                device_ms=total,signed_core_overlap_ms=d+e-total,
                                signed_total_overlap_ms=d+e+f-total))
        transfers=[dict(batch=i,tiles=n,copy_ms=dt(a,b),submitted_s=s,
                        bytes=n*10*self.ops.MAP16[self.keys[i]]*1280*2)
                   for i,n,a,b,s in self.handoffs]
        guard(sum(v["tiles"] for v in transfers)==len(windows),"unmatched handoffs")
        return dict(arm=self.mode,offline_only=True,peak_admitted=self.peak,
                    private_bytes=self.private.numel()*self.private.element_size(),
                    windows=windows,handoffs=transfers,fallbacks=self.fallbacks,
                    gate="end" if self.mode=="C" else "start",
                    max_outstanding=int(bool(windows)),reclaimed=True)
