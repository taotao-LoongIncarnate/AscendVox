"""One model with two disjoint inference states. Build serially, transfer each state once."""
from contextlib import contextmanager
import copy,threading,time,os
from pathlib import Path

def check(cond,message):
    if not cond:raise RuntimeError(message)

def bind(current,peer):
    a=keep(current)
    b=keep(peer)
    check(len(a)==len(b) and not set(a).intersection(b),'lane tensor storage collision')
    check(current._engine.model is peer._engine.model and current._engine.enc is peer._engine.enc,'model not shared')
    check(current._slot.cache is not peer._slot.cache,'shared cache')
    def pools(l):
        return [tuple(g.graph.pool()) if type(g.graph.pool())!=int else (g.graph.pool(),)
                for g in (l._slot.p4,l._slot.dynamic)]
    ids=pools(current)+pools(peer)
    check(len(set(ids))==4,'graph pool collision')
    return dict(buffers_per_lane=len(a),pools=ids,shared_parameters=sum(p.numel() for p in current._engine.model.parameters()),
                kv_bytes_per_lane=sum(t.numel()*t.element_size() for t in tensors(current._slot)[:128]))
def tensors(s):
    import _body174 as d
    kv=d.arrays(s,False)+d.arrays(s,True)
    check(len(kv)==128,'layer count')
    prefixes=getattr(s,'prefix241',{'T':s.p4})
    check(any(s.p4 is p for p in prefixes.values()),'unknown P4')
    return kv+[s.done,s.pos,s.input,s.tokens]+[x for p in prefixes.values()
            for x in (p.h,p.ids,p.raw,p.post)]+[s.dynamic.raw,s.dynamic.post]
def keep(r):
    return tuple(m.untyped_storage().data_ptr() for m in tensors(r._slot))
def memory(a):
    # The encoder in the peer thread may allocate concurrently. Read all allocator counters in one snapshot.
    v=a.memory_stats()
    f,t=a.mem_get_info()
    return dict(free=f/2**20,total=t/2**20,**{k:v[p+'_bytes.all.'+stat]/2**20
           for k,p,stat in [('allocated','allocated','current'),('reserved','reserved','current'),
                ('peak_allocated','allocated','peak'),('peak_reserved','reserved','peak')]})
class Guard:
    def __init__(self,common):
        self.m=common
        self.lock=threading.Lock()
        self.count=0
        self.last=None
    def mark(self,stage):
        check(stage=='request','unexpected monitor call')
        self.m.acc.current_stream().synchronize()
        with self.lock:
            self.last=memory(self.m.acc)
            status=self.m.lim.add(stage,self.last,self.m.prep,False)
            if status['hard']:
                print('I240_LIMIT',self.m.lim.base,self.last,self.m.lim.high,flush=True)
            check(not status['hard'],'runtime limit '+str(status['hard']))
            self.count+=1
class Lane:
    def __init__(self,backend,stream):
        self.backend,self.stream=backend,stream
        self.owner=None
        self._engine=backend._engine
        self.metadata=backend.metadata
        self.initial=keep(backend)
    @contextmanager
    def serve(self):
        a=self._engine.acc
        a.set_device(0)
        check(self.owner is None,'already issued')
        with a.stream(self.stream):
            self.owner=threading.get_ident()
            self.backend._owner=(os.getpid(),self.owner)
            self.backend._stream=self.stream
            try:
                self.graph=None
                if os.environ['TRUNK186']=='G':
                    from trunk182 import BodyGraph
                    from attach183 import replay_encoder
                    # Give each lane its own view of the entry point, leaving all layer weights shared.
                    self._engine.enc=copy.copy(self._engine.enc)
                    with self._engine.torch.inference_mode():
                        from attach211 import Enc
                        self.graph=Enc(self,BodyGraph)
                        self.metadata.update(trunk='G',trunk_setup_ns=self.graph.cost_ns,
                            encoder_attention_active=os.environ['FA253_MODE'],
                            encoder_fia=os.environ['FA253_MODE']=='FIA0',base_encoder_fia=True,
                            trunk_pool=self.graph.graph.pool())
                        from route751 import install
                        self.enc751=install(self)
                        with replay_encoder(self._engine.enc,self.graph if self.enc751 is None else self.enc751):
                            yield self
                else:
                    self.metadata.update(trunk='E')
                    yield self
            finally:self.stream.synchronize()
    def transcribe(self,pcm,lang):
        if getattr(self,'enc751',None) is not None:
            return self.enc751.transcribe(pcm,lang)
        return self.backend.transcribe(pcm,lang)
@contextmanager
def twins(module,cfg,*,batch=False,slim=False):
    import torch,torch_npu
    from attention175 import route
    from _full157.engine33 import PLAN
    mode=cfg['mode']
    primary=module.build(dict(cfg))
    a=primary._engine.acc
    tid=primary._owner
    primary_stream=primary._stream
    monitor=primary._monitor
    summary={'first_ready':monitor.lim.ready,'loaded':monitor.lim.base}
    holders=[primary]
    try:
        older=primary._engine
        check(older.enc_calls==0 and not older.graphs and not older.slots,'initial state')
        costs=[monitor.prep]
        from model_shape import SLOTS
        for idx in range(SLOTS-1):
            e=copy.copy(older)
            e.slots,e.graphs,e.current={},{},None
            e.args=copy.copy(older.args)
            e.busy=False
            peer=copy.copy(primary)
            peer._engine=e
            peer._slot=None
            peer._metadata=dict(primary.metadata,reuse_qkv=True,private_probe_owner=0)
            holders.append(peer)
        check(len({id(h._engine)for h in holders})==SLOTS,'distinct engines')
        check(all(h._engine.current is None and h._slot is None for h in holders[1:]),'peer cold state')
        summary['private308']=dict(owners=1,private_calls=1,slots=SLOTS)
        if slim:from setup451 import setup
        else:from setup308 import setup
        with setup(holders,cfg,summary,batch=batch):
            reference=primary._engine
            check(all(h._engine.model is reference.model and h._engine.enc is reference.enc and
                h._slot.engine is h._engine and h._engine.current is h._slot for h in holders),'physical owners')
            check(len({id(h._slot.cache) for h in holders})==SLOTS,'shared slot cache')
            import model_runtime
            if model_runtime.is_registered(cfg["model"]): model_runtime.get(cfg["model"]).audit_slots(holders)
            physical=[tensors(h._slot) for h in holders]
            check(len({len(x)for x in physical})==1,'physical counts')
            for j,group in enumerate(zip(*physical,strict=True)):
                spans=sorted((t.data_ptr(),t.data_ptr()+t.numel()*t.element_size()) for t in group)
                check(all(t.is_contiguous()for t in group) and
                    all(right[0]>=left[1] for left,right in zip(spans,spans[1:])), 'overlapping slot view '+str(j))
            summary.update(buffers_per_lane=len(physical[0]),
                shared_parameters=sum(p.numel() for p in reference.model.parameters()),
                kv_bytes_per_lane=sum(t.numel()*t.element_size()for t in physical[0][:4*reference.model.config.decoder_layers]))
            del physical,group
            shared=primary._slot.dynamic.op.params
            check(all(h._slot.dynamic.op.params is shared for h in holders)and len(shared)==reference.model.config.decoder_layers,'QKV reuse')
            summary.update(shared_qkv_bytes=sum(x.numel()*x.element_size()for w in shared for x in w))
            summary.update(three_prepare_s=monitor.prep,costs=costs)
            summary['both_ready']=monitor.mark('ready')
            guard=Guard(monitor)
            for h in holders:h._monitor=guard
            lanes=[Lane(h,a.Stream()) for h in holders]
            streams=[l.stream.npu_stream for l in lanes]
            check(len(set(streams))==5 and a.current_stream().npu_stream not in streams,'stream collision')
            summary['streams']=streams
            check(summary['relay_stream']not in streams,'relay and worker collided')
            # Single startup-only override. No patches, graph capture, or device-wide synchronization in serving.
            with route(e.enc,'B' if 'E' in mode else 'A',torch_npu,torch):
                if os.environ['ASR_REDUCTION']=='x20':
                    from adapter398 import choose253
                else:
                    from factory253 import choose253
                Factory207=choose253()
                with torch.inference_mode():
                    factory=Factory207(e.enc,torch,torch_npu,Path(__file__).resolve().parent/'result/proof')
                    from policy730 import bind
                    maker=bind(factory,e.enc)
                    for lane in lanes:lane.factory211=maker
                    summary['affine_bytes']=factory.bytes
                a.synchronize()
                yield lanes,summary
                a.synchronize()
                check(all(l.initial==keep(l.backend) for l in lanes),'storage changed')
                if os.environ['TRUNK186']=='G':
                    check(len(set(x for l in lanes for x in l.graph.ptr))==10,'encoder graph storage alias')
                    ps=[l.graph.graph.pool() for l in lanes]
                    pools=[tuple(x) if type(x)!=int else (x,)for x in ps]
                    check(len(set(pools+summary['pools']+summary['joint_pools']))==19,'encoder graph pool alias')
                    if slim:
                        check(len(set(pools+summary['p349']['pools']))==10,'F and encoder alias')
                    else:
                        check(len(set(pools+summary['pools']+summary['joint_pools']+
                                  summary['p241']['pools']))==24,'P241 encoder pool alias')
                        check(len(set(pools+summary['pools']+summary['joint_pools']+
                                  summary['p241']['pools']+summary['p279']['pools']))==29,'P290 encoder pools')
                    summary['encoder_pools']=pools
                    summary['fa253']=factory.audit253([l.graph for l in lanes])
                    from route751 import evidence as evidence751
                    summary['encoder751']=evidence751(lanes)

                check(len({l.owner for l in lanes})==5 and all(l.owner for l in lanes),'owner sharing')
                summary.update(owners=[l.owner for l in lanes],encoder_calls=[l._engine.enc_calls for l in lanes],
                               request_marks=guard.count,growth_mib=monitor.lim.high,after=memory(a))
                check(sum(summary['encoder_calls'])==guard.count,'request accounting')
    finally:
        primary._owner=tid
        primary._stream=primary_stream
        primary._monitor=monitor
        for second in holders[1:]:
            second._engine.current=None
            second._state='closed'
        primary.close()

