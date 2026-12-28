"""One owner, one prewarmed device stream, at most one FIFO reservation.

The hook runs only *after* shrinking a live decode to B1 and submitting its
first graph. All prior consumers of encoder graph outputs have completed the
existing EOS1 readback. Decoder roots use their own penc and cross-KV storage.
"""
import os
from time import perf_counter as now


"""Auxiliary prefill, same pre-warmed root, single dispatcher. Inject into runtime18."""
class Lead801:
    def __init__(self,front):
        e=front.e; t=e.torch
        self.e=e
        self.ticket=None
        self.active={}
        self.buffers={}
        self.counts=front.meta['lead801']=dict(issued=0,consumed=0,collisions=0,plain=0,active_pairs=0,queued_rows=0)
        # A root and its children share KV. Never issue into the source root.
        # Each graph has a private pool. Check persistent state too, including
        # compacted child controls, before enabling an ordered pair of roots.
        roots={s.b:s for s in e.slots.values()}
        assert set(roots)==set(range(1,17))
        self.roots=roots
        def writes(root):
            ptr=set()
            for n in (root,*root.children.values()):
                ptr.update(n.kv_ptrs)
                for k in ('tokens','ctrl19','fin19','penc','pids','_ids9','offset9','targets9','pos','input','done'):
                    x=getattr(n,k,None)
                    if x is not None and hasattr(x,'data_ptr'):ptr.add(x.data_ptr())
            ptr.discard(0)
            return ptr
        pools={w:writes(s)for w,s in roots.items()}
        self.active={(i,j) for i in roots for j in roots if i!=j and pools[i].isdisjoint(pools[j])}
        self.counts['active_pairs']=len(self.active)
        self.ix=t.empty(16,dtype=t.long,device=e.device)
        self.host=t.empty(16,dtype=t.long,device='cpu').pin_memory('npu')
        self.ids=t.empty((16,16),dtype=t.long,device='cpu').pin_memory('npu')
        assert all(s.p==4 and s.k9==12 and s.spec9_floor>0 and hasattr(s,'pg9') for s in roots.values())
        e.sync()

    def submit(self,jobs,z,source):
        # Invoked after the complete encoder on the exact same auxiliary stream.
        # No host reads of the new state here. The existing front.done event
        # must be recorded after the last prefill replay rather than before it.
        assert self.ticket is None
        e=self.e;t=e.torch;w=len(jobs);s=self.roots[w]
        if (source,w) not in self.active:
            self.counts['collisions']+=1
            return 'alias'
        assert e.current is self.roots[source] and s is not e.current
        order=list(range(w))
        if s.a.placement=='duration' and w>min(s.a.buckets,default=w):
            order.sort(key=lambda i:-len(jobs[i].pcm))
        drafts=tuple(tuple(jobs[i].draft9)for i in order)
        if sum(map(len,drafts))<s.spec9_floor or not all(j.fast9 for j in jobs):
            self.counts['plain']+=1
            return 'plain'
        vocab=e.vocab
        ps=tuple((vocab['<|startoftranscript|>'],vocab['<|'+jobs[i].lang+'|>'],
                  vocab['<|transcribe|>'],vocab['<|notimestamps|>'])for i in order)
        assert tuple(z.shape)==(w,288,1280) and z.dtype==s.penc.dtype
        # Host staging is single-use until consume + first EOS on the main
        # stream. Both H2D copies are ordered before graph replay on aux.
        self.host[:w].copy_(t.tensor(order,dtype=t.long,device='cpu'))
        self.ix[:w].copy_(self.host[:w],non_blocking=True)
        hs=z.index_select(0,self.ix[:w])
        s.fast9_active=s.pre16_active=s.g17_active=True
        s._accepted_span9=0
        result=s.prefill9(hs,ps,drafts,host801=self.ids[:w])
        self.ticket=(s,tuple(jobs),tuple(order),ps,drafts,result,z.data_ptr())
        self.counts['issued']+=1
        self.counts['queued_rows']+=w
        return 'sent'

    def claim(self,s,inputs,order,prompts,drafts,hs,spec):
        if self.ticket is None:return None
        expected,jobs,indices,ps,proposed,accepted,ptr=self.ticket
        # The caller already waited on front.done and independently validated
        # PCM length/order, prompt mapping, flags and the reservation identity.
        if not (spec and s is expected and len(inputs)==len(jobs) and
                all(x is y for x,y in zip(inputs,jobs)) and tuple(order)==indices and
                tuple(map(tuple,prompts))==ps and tuple(map(tuple,drafts))==proposed and
                hs.data_ptr()==ptr and accepted is s.offset9):
            raise RuntimeError('Stale or changed prefill ticket')
        self.ticket=None
        self.counts['consumed']+=1
        return accepted

class Front18:
    def __init__(self,engine,widths,meta):
        self.e=e=engine
        self.t=t=e.torch
        self.np=e.np
        self.enc=enc=e._encoder_opt
        self.ctrl=enc.ctl11
        self.acc=acc=e.acc
        self.meta=meta
        assert e.fe.variant=='view' and e.device=='npu' and not e.ct and not e.original and not e.args.short
        assert enc.cfg['graph'] and enc.live8 and enc.variant=='pair'
        self.pending=None
        self.aux=acc.Stream()
        self.done=acc.Event()
        assert self.aux.npu_stream!=acc.current_stream().npu_stream
        self.host=t.empty((max(widths),82320),dtype=t.float32,device='cpu').pin_memory('npu')
        self.raw=t.empty_like(self.host,device=e.device)
        self.graphs={}
        self.used=0
        with t.inference_mode():
            for b in widths:self.capture(b)
        self.scrub()
        e.sync()

    def scrub(self):
        if self.used:self.host[:self.used].numpy().fill(0)
        self.used=0

    def stage(self,bodies):
        b=len(bodies)
        x=self.host[:max(b,self.used)].numpy()
        x.fill(0)
        self.used=b
        for i,body in enumerate(bodies):
            v=self.np.frombuffer(body,dtype='<i2')
            self.np.multiply(v,self.np.float32(1/32768),out=x[i,200:200+len(v)])
        x[:b,:200]=x[:b,400:200:-1]
        self.raw[:b].copy_(self.host[:b],non_blocking=True)

    def body(self,b):
        # Same FP32 DFT, floor, FP16 frontend and position map as features8.
        t=self.t
        fe=self.e.fe
        raw=self.raw[:b]
        frames=raw.unfold(1,400,160)[:,:512].contiguous()
        c=frames.view(-1,400) @ fe.weights
        re,im=c.split(201,dim=-1)
        power=t.addcmul(re.square(),im,im)
        log=(power @ fe.mel).view(b,512,128)
        log.clamp_min_(1.e-10).log10_()
        floor=log.view(b,-1).amax(dim=1).view(b,1,1)-8.
        y=t.maximum(log,floor).add_(4.).mul_(.25).transpose(1,2).contiguous()
        raw.zero_()
        return self.enc.compact_front8(y.to(dtype=self.e.dtype))

    def key(self,b):
        return ('pair',b,288,1280)

    def capture(self,b):
        e,t,a,enc,np=self.e,self.t,self.acc,self.enc,self.np
        key=self.key(b)
        assert key in enc.graphs and b in self.ctrl.choice and b in enc.checked8
        assert ((b,288,1280),4) in e.slots
        assert enc.graphs[key][3].data_ptr()!=e.slots[((b,288,1280),4)].penc.data_ptr()
        if self.ctrl.choice[b]:
            assert self.ctrl.alt[key][3].data_ptr()!=e.slots[((b,288,1280),4)].penc.data_ptr()
        group=self.ctrl.meta['widths'][str(b)]['group18']
        assert bool(group['chosen'])==(key in self.ctrl.alt18)
        assert group['fc1']==self.ctrl.choice[b]
        if key in self.ctrl.alt18:
            assert self.ctrl.alt18[key][3].data_ptr()!=e.slots[((b,288,1280),4)].penc.data_ptr()
        stream=self.aux
        e.sync()
        with a.stream(stream):
            self.raw[:b].zero_()
            self.body(b)
            self.body(b)
        e.sync()
        graph=a.NPUGraph()
        with a.graph(graph,stream=stream):
            out=self.body(b)
        e.sync()
        assert out.shape==(b,288,1280)
        self.graphs[b]=(graph,out)
        # Exercise both streams with unequal, fresh PCM. Independent reference
        # is the legacy feature path. Any discrepancy aborts warm-up.
        random=np.random.default_rng(1217+b)
        for trial in (0,1):
            buf=[random.integers(-32768,32768,size=(64000,16000,435,1)[(j+trial)%4],
                                 dtype=np.int16).tobytes() for j in range(b)]
            pcm=[np.frombuffer(x,dtype='<i2').astype('float32')/32768 for x in buf]
            ref=enc.compact_front8(e.fe.features8(pcm).input_features.to(dtype=e.dtype))
            e.sync()
            with a.stream(stream if trial else a.current_stream()):
                self.stage(buf)
                graph.replay()
                self.done.record()
            a.current_stream().wait_event(self.done)
            diff=(out-ref).abs().max().item()
            assert diff==0.,('front18 unequal',b,trial,diff)
        self.meta['checked'].append(b)

    def run_body(self,z,items):
        if hasattr(self,'fold802'):
            out=self.fold802.run(z,items)
            if out is not None:return out
        b=z.size(0)
        out=self.enc.graph_body(z)
        assert self.ctrl.ask18
        bank=self.ctrl.alt18 if self.ctrl.ran18 else (self.ctrl.alt if self.ctrl.active else self.enc.graphs)
        assert self.ctrl.ran18==(self.ctrl.request and self.key(b) in self.ctrl.alt18)
        assert out is bank[self.key(b)][3]
        self.enc.meta['calls']+=1
        return out

    def stage_graph(self,items):
        self.stage([i.pcm for i in items])
        graph,z=self.graphs[len(items)]
        graph.replay()
        self.meta['front']+=1
        return z

    def prime(self,items,full,source801=0):
        assert not full or self.ctrl.ask18
        assert self.pending is None and self.ready(items)
        c=self.ctrl
        state=c.request,c.active,c.ran18
        try:
            # No wait_stream here. The completed EOS1 copy ordered the prior
            # prefill; waiting for this just-submitted B1 step loses overlap.
            with self.t.inference_mode(),self.acc.stream(self.aux):
                z=self.stage_graph(items)
                if full:
                    c.request=all(j.quant11 for j in items)
                    z=self.run_body(z,items)
                state801='off'
                if source801:
                    assert full
                    state801=self.lead801.submit(items,z,source801)
                self.done.record(self.aux)
                self.pending=tuple(items),z,full,c.active,c.ran18
        finally:
            c.request,c.active,c.ran18=state
        return state801

    def ready(self,items):
        return len(items) in self.graphs and all(
            0<len(i.pcm)<=128000 and len(i.pcm)%2==0 and '<|'+i.lang+'|>' in self.e.vocab
            for i in items)

    def consume(self,items):
        if self.pending is None:
            return self.run_body(self.stage_graph(items),items)
        prev,z,full,q,g=self.pending
        if len(items)!=len(prev) or any(i is not j for i,j in zip(items,prev)):
            raise RuntimeError('reserved batch changed')
        self.acc.current_stream().wait_event(self.done)
        self.pending=None
        self.meta['taken']+=1
        if not full:return self.run_body(z,items)
        m=len(items)
        if self.ctrl.registered and getattr(items[0],'tag802',None):
            m=items[0].tag802[1]
            assert all(j.tag802[1]==m for j in items)
        assert q==(self.ctrl.request and self.ctrl.choice[m])
        assert g==(self.ctrl.ask18 and self.ctrl.request and self.key(m) in self.ctrl.alt18)
        self.ctrl.active=q
        self.ctrl.ran18=g
        return z


class Queue18:
    def __init__(self,server,engine,widths):
        self.c=server
        self.pending=None
        self.mode='plain'
        self.minimum=int(os.getenv('OV18_MIN','4'))
        self.maximum=int(os.getenv('OV18_MAX','16'))
        self.delay=float(os.getenv('OV18_WAIT_MS','0'))/1000.
        self.step=int(os.getenv('OV18_STEP','1'))
        assert os.getenv('OV18_BODY','0')=='0'
        self.full=False
        self.max_live=1
        self.startup783='W_flow' if os.environ['ASR812_FALLBACK']=='1' else 'W_stage'
        self.arm783='base'
        self.allow_one=False
        assert 1<=self.minimum<=self.maximum<=16 and self.delay>=0 and self.step>=1
        self.meta=dict(post803=0,post803_batches=0,minimum=self.minimum,maximum=self.maximum,delay_ms=self.delay*1000,
                       min_step=self.step,body=self.full,checked=[],tails=0,eligible=0,
                       primed=0,taken=0,front=0,rows=0,lead_ms=0.,host_ms=0.)
        self.front=Front18(engine,widths,self.meta)
        self.front.lead801=Lead801(self.front)
        engine.pipe18=self

    def close(self, *, failed):
        """Release only after the owner has fenced the auxiliary stream."""
        front=self.front
        engine,lead=front.e,front.lead801
        if engine.pipe18 is not self:
            raise RuntimeError('unexpected prefetch owner at shutdown')
        # The last decoder step can fail while the next H2D or prefill is
        # still reading this storage. Never scrub or return its roots early.
        engine.sync()
        pending=any(x is not None for x in (self.pending,front.pending,lead.ticket))
        self.pending=front.pending=lead.ticket=None
        lead.roots.clear()
        del engine.pipe18
        with front.t.inference_mode():
            front.scrub()
            lead.host.zero_()
            lead.ids.zero_()
        if pending and not failed:
            raise RuntimeError('unconsumed prefetch reservation at shutdown')

    def select783(self):
        self.arm783=self.startup783
        req793,self.arm783=self.arm783.split("_")
        assert req793 in ("A","P","W")
        assert self.arm783 in ("early","flow","post","pulse","flex","plus","stage","lane","mix","rush")
        assert self.front.lead801.ticket is None
        ctrl=self.front.ctrl
        if hasattr(self.front,'fold802'):
            assert req793=='W' and self.arm783 in ('flow','stage','post','lane','mix','rush')
            self.front.fold802.select()
        if ctrl.switch793!=req793:
            assert self.pending is None and self.front.pending is None
            assert len(ctrl.banks793)==11
            for key,banks in ctrl.banks793.items():
                actual="P" if (req793=="W" or req793=="P" and key[1]>=10) else "A"
                from enc_opt import selected_bank
                selected_bank(ctrl,key)[key]=banks[actual]
                ctrl.sub795[key]=actual
            ctrl.switch793=req793
        self.max_live,self.full,self.allow_one={
            'base':(1,False,False),'body':(1,True,False),'front':(4,False,False),
            'pair':(2,True,False),'quad':(4,True,False),'early':(4,True,True),
            'tail':(1,True,True),'flow':(4,True,True),'post':(4,True,True),'pulse':(4,True,True),'flex':(4,True,True),'plus':(4,True,True),'stage':(4,True,True),'mix':(4,True,True),'rush':(4,True,True),'lane':(6,True,True)}[self.arm783]

    def offer(self,n,source_width,live):
        if self.mode!='fast' or self.pending is not None:return
        self.meta['tails']+=1
        if n<self.step:return
        self.meta['eligible']+=1
        c=self.c
        with c.gate:
            if c.stop.is_set():return
            width=min(c.dequeue_limit776(),len(c.queue))
            if not self.minimum<=width<=self.maximum:return
            # No artificial wait. Advance a complete FIFO batch first; at B1
            # keep the same 4-row floor. The optional early mode is for a
            # natural near-full backlog. Never force an empty or padded batch.
            floor=12 if self.allow_one else 16
            if self.arm783 in ("flex","plus") and live<=2 and now()-c.queue[0].start>=.028:floor=8
            if self.arm783=='lane' and live>1:
                # Only an observed first-second request in the FIFO prefix
                # can advance the next offer. Never wait or change membership.
                from itertools import islice
                first_start=next((j.start for j in islice(c.queue,width) if len(j.pcm)<=32000),None)
                if live>4 and first_start is None:return
                if first_start is not None and now()-first_start>=.030 and live<=4:
                    floor=8
            if live>1 and width<floor:return
            t=now()
            age=t-c.queue[0].start
            if age<self.delay:return
            # No future trace, simulated arrival, deadline extension or batch
            # split. The queue is the HTTP owner's real arrival order.
            jobs=[c.queue.popleft() for _ in range(width)]
            if (any(j.over18!=self.mode or not j.start<=t<j.deadline for j in jobs)
                or not self.front.ready(jobs)):
                c.queue.extendleft(reversed(jobs))
                return
        source801=source_width if self.arm783 in ('stage','lane','mix','rush') else 0
        note801=self.front.prime(jobs,self.full,source801)
        host=1000*(now()-t)
        detail=dict(mode=self.mode,dual=True,source=c.batch_index,source_width=source_width,
                    source_step=n,live783=live,prep801=note801,age_ms=1000*age,submit_ms=host,body=self.full)
        self.pending=jobs,t,detail
        self.meta['primed']+=1
        self.meta['host_ms']+=host
        self.meta['rows']+=width

    def take(self):
        if self.pending is None:
            jobs=self.c.take()
            stamp=now()
            self.mode=jobs[0].over18 if jobs else 'plain'
            detail=dict(mode=self.mode,dual=False,lead_ms=0.)
        else:
            jobs,stamp,detail=self.pending
            self.pending=None
            detail['lead_ms']=1000*(now()-stamp)
            self.meta['lead_ms']+=detail['lead_ms']
            assert detail['source']==self.c.batch_index and self.mode=='fast'
        if any(j.over18!=self.mode for j in jobs):raise RuntimeError('mixed control arms')
        if jobs and not detail['dual']:self.select783()
        detail['arm783']=self.arm783
        detail['kernel793']=self.front.ctrl.switch793
        return jobs,stamp,detail
