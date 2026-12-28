"""Loopback-only PCM service. Only the owner of run() touches the inference backend."""
from __future__ import annotations
"""Instrumentation installed immediately before the C288 controller becomes ready."""
import gc,json,os,time
from array import array
from pathlib import Path

def snapshot781():
    rss={}
    try:
        for z in Path('/proc/self/status').read_text().splitlines():
            if z.startswith(('VmRSS:','VmHWM:')):rss[z.split(':')[0]]=int(z.split()[1])*1024
    except FileNotFoundError:pass
    return dict(clock=time.perf_counter(),enabled=gc.isenabled(),threshold=gc.get_threshold(),count=gc.get_count(),
                frozen=gc.get_freeze_count(),stats=gc.get_stats(),**rss)

class Probe781:
    def __init__(self):
        self.folder=Path(os.environ['R781_DIR'])
        if not self.folder.is_absolute() or not self.folder.is_dir():raise ValueError('absolute output')
        self.data=array('d');self.start=0.
        self.touch=self.event
        self.opened=False
    def event(self,phase,info):
        t=time.perf_counter()
        if phase=='start':self.start=t
        elif phase=='stop':
            self.data.extend((self.start,t,info['generation'],info['collected'],info['uncollectable']))
    def begin(self):
        self.before=snapshot781()
        if not self.before['enabled']:raise RuntimeError('automatic GC inactive')
        gc.callbacks.append(self.touch)
        self.opened=True
        self.collect=gc.collect(2)
        self.collected=time.perf_counter()
        gc.freeze()
        self.frozen=time.perf_counter()
        self.ready=snapshot781()
        assert self.ready['enabled'] and self.ready['frozen']>self.before['frozen'] and self.ready['threshold']==self.before['threshold']
    def finish(self):
        if not self.opened:return
        self.opened=False
        gc.callbacks.remove(self.touch)
        stopped=snapshot781()
        gc.unfreeze()
        ended=snapshot781()
        vals=self.data
        assert len(vals)%5==0
        rows=[(vals[i],vals[i+1],int(vals[i+2]),int(vals[i+3]),int(vals[i+4])) for i in range(0,len(vals),5)]
        gen={}
        for k in range(3):
            spans=[1000*(v-u)for u,v,g,c,e in rows if g==k and u>=self.frozen]
            gen[k]=dict(count=len(spans),max_ms=max(spans,default=0),sum_ms=sum(spans))
        payload=dict(before=self.before,collected=self.collect,collect_end=self.collected,freeze_end=self.frozen,
                     ready=self.ready,stopped=stopped,ended=ended,after_freeze=gen,
                     keys=['start_s','stop_s','generation','collected','uncollectable'],events=rows)
        with (self.folder/'gc781.json').open('x') as f:json.dump(payload,f,separators=(',',':'))

from collections import Counter, deque
from contextlib import ExitStack
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import gc, io, json, re, struct, threading, time, uuid, wave, os

LANGS=('en','ha','ig','yo','pcm')
MAX_BODY=1024*1024
now=time.perf_counter

class RequestError(Exception):
    def __init__(self,status,code):
        super().__init__(code)
        self.status,self.code=status,code

@dataclass
class Job:
    id:str
    lang:str
    pcm:bytes
    start:float
    deadline:float
    ready:threading.Event=field(default_factory=threading.Event)
    response:tuple|None=None
    draft9:tuple=()
    tokens9:tuple=()
    accepted9:int=0
    spec9:bool=False
    fast9:bool=False
    w10:bool=False
    steps10:int=0
    cube19:bool=False
    wide22:bool=False
    steps22:int=0
    quant11:bool=False
    over18:str="plain"
    state19:int=0
    chosen9:str="base"
    client_timed_out:bool=field(default=False,init=False)

    @property
    def duration(self):
        return len(self.pcm)/32000


def warm9(eng):
    k=int(os.getenv("SPEC9_MAX","6"))
    low=int(os.getenv("SPEC9_MIN_IDS","1"))
    count=0
    widths={int(v) for v in os.getenv("SPEC9_WIDTHS","").split(",") if v}
    mismatches=0
    with eng.torch.inference_mode():
        for s in sorted(eng.slots.values(),key=lambda s:s.b):
            if widths and s.b not in widths:continue
            if os.getenv("SPEC9_AB","both")=="control":continue
            t=s.t
            assert s.graph is not None and all(x.graph is not None for x in s.children.values())
            x=s.penc.clone()
            prompts=s.pids.cpu().tolist()
            s.prefill(x,prompts)
            first=s.tokens[s.p-1].clone()
            hits=s.prefill9(x,prompts,[[] for _ in prompts])
            a=s.targets9[:,0].cpu().tolist()
            assert hits.cpu().tolist()==[0]*s.b and s.tokens[s.p-1].cpu().tolist()==a
            mismatches+=sum(u!=v for u,v in zip(a,first.cpu().tolist()))
            d=[[v] if v!=eng.eos else [] for v in a]
            hits=s.prefill9(x,prompts,d)
            assert hits.cpu().tolist()==list(map(len,d))
            assert s.tokens[s.p-1].cpu().tolist()==s.targets9.gather(1,hits[:,None]).flatten().cpu().tolist()
            s.prefill(x,prompts)
            assert s.offset9.cpu().tolist()==[0]*s.b and s.tokens[s.p-1].cpu().tolist()==first.cpu().tolist()
            import prefill_opt
            prefill_opt.tune9(s)
            s.spec9_floor=max(1,low)
            count+=1
            print(json.dumps(dict(event="spec9_warm",width=s.b,k=k,mismatches=mismatches)),flush=True)
    return dict(k=k,slots=count,min_ids=low,warm_first_differences=mismatches)

def check_memory(eng,width):
    from core.memory import check_reserve
    reserve = int(os.getenv("BUCKET_MIN_FREE_MIB", "2048")) * 1048576
    check_reserve(eng.acc, width, reserve)


from core.graph import eviction_key, warm_plan
from serving.admission import take_batch, admit


class Shapes:
    """Bound top-level KV roots. Child and bank graphs are owned by each root."""
    def __init__(self,eng,max_slots,full,idle,preferred=()):
        if not 1<=max_slots<=min(16,full) or not 1<=full<=40:raise ValueError('invalid slot or batch limit')
        self.eng,self.limit,self.full,self.idle=eng,max_slots,full,idle
        self.last={}
        self.preferred={self.key(n) for n in preferred}
        self.evictions=0
        self.peak=0

    @staticmethod
    def key(width):
        # Large-v3, d_model=1280, four-token known-language prompt.
        return ((width,288,1280),4)

    def release(self,keys):
        if not keys:return
        e=self.eng
        e.sync()
        e.current=None
        for k in keys:
            slot=e.slots[k]
            schedule=getattr(slot,'_kv_schedule',None)
            if schedule is not None:schedule.release()  # releases children, streams and per-bank views
            else:
                for node in (slot,*getattr(slot,'children',{}).values()):
                    node.graph=None
                    node.stream=None
                del node
            del e.slots[k]
            self.last.pop(k,None)
            self.evictions+=1
            del slot,schedule
        gc.collect()
        if callable(getattr(e.acc,'empty_cache',None)):e.acc.empty_cache()
        e.sync()

    def expire(self):
        if self.idle>0:
            self.release([k for k,t in self.last.items() if k!=self.key(self.full) and now()-t>=self.idle])

    def infer(self,items,send=None,trace=None):
        b=len(items)
        if not 1<=b<=self.full:raise ValueError('unexpected physical batch')
        key=self.key(b)
        e=self.eng
        if key not in e.slots and len(e.slots)>=self.limit:
            # Keep the largest graph when possible and evict the oldest tail.
            victim=eviction_key(e.slots, self.key(self.full), self.preferred, self.last)
            self.release([victim])
        if trace is not None:
            rows,metrics=trace.infer(e,items,send)
        elif send is None:
            rows,metrics=e.infer(items)
        else:
            import ready
            rows,metrics=ready.transcribe(e,items,send)
        if len(rows)!=b or key not in e.slots or len(e.slots)>self.limit:
            raise RuntimeError('backend shape or output count differs from expected contract')
        self.last[key]=now()
        self.peak=max(self.peak,len(e.slots))
        for x,r in zip(items,rows,strict=True):
            if r['language_token']!='<|'+x.lang+'|>' or r['auto_language']:
                raise RuntimeError('requested language and response order differ')
        return rows,metrics

    def overview(self):
        nodes=[x for root in self.eng.slots.values() for x in (root,*getattr(root,'children',{}).values())]
        banks=sum(len(getattr(x._kv_schedule,'graphs',{})) if hasattr(x,'_kv_schedule') else
                  int(getattr(x,'graph',None) is not None) for x in nodes)
        result=dict(roots=sorted(k[0][0] for k in self.eng.slots),max_roots=self.limit,
                    peak_roots=self.peak,evictions=self.evictions,graph_slots=len(nodes),bank_graphs=banks)
        for metric in ('memory_allocated','memory_reserved','max_memory_allocated'):
            get=getattr(self.eng.acc,metric,None)
            if callable(get):
                try:result[metric+'_bytes']=int(get())
                except (TypeError,ValueError,RuntimeError,NotImplementedError):pass
        if os.getenv("WHISPER_BLOCK","1")!="1":
            import block_step
            result["block"]=block_step.overview(self.eng.slots.values())
        return result

class Controller:
    def __init__(self,cfg):
        self.cfg=cfg
        self.gate=threading.Condition()
        self.queue=deque()
        self.active={}
        self.status='loading'
        self.stats=Counter()
        self.shapes={}
        self.info={}
        self.run_id='serve-'+uuid.uuid4().hex
        from transport812 import Replies
        self.replies=Replies()
        self.draining=False
        self.stop=threading.Event()
        self.batch_index=0

    def health(self):
        with self.gate:
            return dict(state=('draining' if self.draining and not self.stop.is_set() else self.status),run_id=self.run_id,queue=len(self.queue),outstanding=len(self.active),
                        # All early replies can precede final placement and text
                        # verification. Only a checked batch increments batches.
                        backend_active=self.batch_index!=self.stats['batches'],
                        queue_limit=self.cfg.queue_size,batch_limit=self.cfg.batch_size,
                        stats=dict(self.stats),shapes=dict(self.shapes),**self.info)

    def submit(self,job):
        with self.gate:
            admit(self, job, RequestError, clock=now)
        if not job.ready.wait(max(0.,job.deadline-now())):
            with self.gate:
                if not job.ready.is_set():
                    self.stats['http_timeouts']+=1
                    job.client_timed_out=True
                    # Queued clients can be removed immediately. In-flight device
                    # work must release ownership on the backend thread instead.
                    if job in self.queue:
                        self.queue.remove(job)
                        self.finish(job,504,error='deadline_exceeded')
                        self.gate.notify()
                    raise RequestError(504,'deadline_exceeded')
        return job.response

    def finish(self,job,status,**payload):
        with self.gate:
            # IDs are reusable after completion. A stale callback must never
            # release another request's reservation, even on the failure path.
            if self.active.get(job.id) is not job:
                raise RuntimeError('unexpected request ownership')
            # Last check under the admission lock. Generating the result or
            # acquiring this lock can itself straddle the HTTP deadline.
            stamp=now()
            if job.client_timed_out or stamp>=job.deadline:
                status,payload=504,dict(error='deadline_exceeded')
            payload.update(ingress_clock=job.start,dispatch_clock=getattr(job,'dispatch8',None),reply_clock=stamp)
            job.response=(status,payload)
            del self.active[job.id]
            self.stats['http_'+str(status)]+=1
            job.ready.set()

    def dequeue_limit776(self):
        return self.cfg.batch_size

    def request_drain(self,*_):
        # A Python signal can arrive inside this thread's event/lock code.
        # Do not block or acquire a second lock in the signal handler. The
        # worker checks the flag under the admission lock before exiting.
        self.draining=True

    def take(self):
        return take_batch(self, now)

    def close(self,state):
        with self.gate:
            self.stop.set()
            self.status=state
            self.queue.clear()
            for job in list(self.active.values()):self.finish(job,503,error=state)
            self.gate.notify_all()

    def _release_shapes(self,shapes):
        shapes.release(list(shapes.eng.slots))
        snapshot=shapes.overview()
        with self.gate:self.shapes=snapshot

    def run(self,eng,warm_items,info):
        widths=warm_plan(self.cfg)
        assert info['parity_count']==8 and eng.args.decoder_mode=='graph'
        assert len(warm_items)==16 and max(widths)<=16
        info['compact8']=eng._encoder_opt.enable_live8(widths)
        import enc_opt
        eng._encoder_opt.variant='pair'
        ctl11=enc_opt.Policy11(eng._encoder_opt,eng.audio11)
        del eng.audio11
        info['compact8']['static11']=ctl11.meta
        mode9=os.getenv('MOVEK9','1')
        if mode9 not in ('1','0','check'):raise ValueError('MOVEK9 must be 1, 0 or check')
        eng._movek9=dict(mode=mode9,tables=0,launches=0,rows=0,bytes=0,checked=False)
        info['movek9']=eng._movek9
        info['qk9']=eng._encoder_opt.qk9
        info['compact8'].update(front8=True,period8=2,label8=eng._encoder_opt.meta['live8']['method22'])
        block_meta=dict(size=1)
        if os.getenv("WHISPER_BLOCK","1")!="1":
            import block_step,adaptive
            if (not isinstance(eng,adaptive.AdaptiveBackend) or eng.original or eng.slots or
                self.cfg.batch_size!=8 or eng.args.dtype!="float16"):
                raise RuntimeError("block mode requires an empty validated FP16 8-lane service")
            block_meta=block_step.install(adaptive)
        early=os.getenv("WHISPER_EARLY","0")=="1"
        if early:
            import ready,adaptive
            if not getattr(adaptive.AdaptiveStep,'_ready_patched',False):ready.install(adaptive)
            if not isinstance(eng,adaptive.AdaptiveBackend) or eng.original:raise RuntimeError("require adaptive decoder")
        visible=os.getenv('WHISPER_VISIBLE','0')=='1'
        if visible:
            import adaptive,first_visible
            if not isinstance(eng,adaptive.AdaptiveBackend) or eng.original:
                raise RuntimeError("visible mode requires a validated adaptive decoder")
            if eng.args.decoder_mode not in ('fixed','graph') or getattr(eng.args,'kv_bins','off')!='off':
                raise RuntimeError("visible mode requires the regular decoder without KV banks")
        rounded=getattr(self.cfg,'round_batch',False)
        shapes=Shapes(eng,self.cfg.max_shapes,self.cfg.batch_size,self.cfg.tail_idle,
                      preferred=widths if getattr(self.cfg,'warm_shapes',None) else ())
        if len(warm_items)<self.cfg.batch_size:raise ValueError('manifest too small for warmup')
        with self.gate:
            self.info=dict(info,block=block_meta,dkernel8=eng.host.get('dkernel8'))
            self.status='warming'
        pipe18=None
        try:
            # Warm real shapes, no dummy PCM or padded requests. Full width stays hot.
            warm_ms={}
            enc=eng._encoder_opt
            eng.args.check_every=2
            assert enc.cfg['graph'] and os.getenv('W5_JOIN')=='off'
            exact8=widths==list(range(1,self.cfg.batch_size+1))
            nslots8=sum(1+sum(t<w for t in eng.args.buckets) for w in widths)
            if len(widths)>enc.cfg['graph_limit'] or len(widths)>eng.args.decoder_slots:
                raise RuntimeError('insufficient graph or KV root slots for warm plan')
            meta8=dict(mode=os.getenv('EXACT8','all'),exact=exact8,roots=len(widths),
                       kv_rows=sum(widths),decoder_graphs=nslots8,decoder_slots=eng.args.decoder_slots)
            print(json.dumps(dict(event='exact8_plan',widths=widths,**meta8)),flush=True)
            warm_variants={'pair':{}}
            for width in widths:
                if len(widths)>=5:check_memory(eng,width)
                start=now()
                count=self.cfg.warmup_batches if width==self.cfg.batch_size else 1
                for arm in ('pair',):
                    enc.variant=arm
                    started=now()
                    for _ in range(count):shapes.infer(warm_items[:width])
                    warm_variants[arm][str(width)]=round(1000*(now()-started),3)
                enc.variant='pair' 
                if len(widths)>=5:check_memory(eng,width)
                import copy
                tiny=[]
                for item in warm_items[:width]:
                    a=copy.copy(item)
                    object.__setattr__(a,'pcm',a.pcm[:128000])
                    tiny.append(a)
                shapes.infer(tiny)
                assert width in enc.checked8
                warm_ms[str(width)]=round((now()-start)*1000,3)
                snap8=shapes.overview()
                print(json.dumps(dict(event='exact8_capture',width=width,ms=warm_ms[str(width)],
                                      encoder_graphs=len(enc.graphs),**snap8)),flush=True)
            if snap8['evictions'] or snap8['graph_slots']!=nslots8 or snap8['bank_graphs']!=nslots8:
                raise RuntimeError(f'incomplete decoder graph warmup: {snap8}, expected {nslots8}')
            meta8['warm_ms']=round(sum(warm_ms.values()),3)
            assert set(enc.graphs)=={('pair',w,288,1280) for w in widths}
            assert all(x.stats['frames']==288 and x.stats['prefill_checks']==133 for x in eng.slots.values())
            # Record initial graph checks outside the timed replay.
            if visible:first_visible.install(adaptive)
            self.info['spec9']=warm9(eng)
            self.info['checked19']=adaptive.check19(eng)
            self.info['paired17']=getattr(eng,'_paired17',{})
            assert visible and early and exact8 and self.cfg.wait_ms==0
            from runtime18 import Queue18
            pipe18=Queue18(self,eng,widths)
            pipe18.meta.update(compact19=0,poll19=0)
            self.info['over18']=pipe18.meta
            found19=[p for s in eng.slots.values() for p in [s,*s.children.values()] if p.b<=8]
            assert len(found19)>=16 and {p.b for p in found19}==set(range(1,9))
            assert all(p.graph19 is not p.graph10 for p in found19)
            found22=[p for s in eng.slots.values() for p in [s,*s.children.values()] if p.b in eng._wide22]
            assert {p.b for p in found22}==set(eng._wide22)
            assert all(p.graph10 is p.graph and p.graph19 is not p.graph and p.addresses()==p.kv_ptrs for p in found22)
            assert all(eng.host['cube19']['wide22']['captures'][w]>0 for w in eng._wide22)
            self.info['cube19']=eng.host['cube19']
            assert eng.host['cube19']['captures']>=16
            if os.getenv('ASR_802','off')=='on':
                import sys as sys802
                sys802.path.insert(0,os.environ['E802_ROOT'])
                from bank802 import Bank
                with eng.torch.inference_mode():
                    pipe18.front.fold802=Bank(pipe18.front,warm_items)
            print('OVER18 warmed',pipe18.meta,flush=True)
            snap8=shapes.overview()
            with self.gate:
                self.shapes=snap8
                if self.shapes['roots']!=widths:raise RuntimeError('warm shape retention mismatch')
                assert {(k[0],k[1]) for k in enc.graphs}=={(arm,w) for arm in ('pair',) for w in widths}
                self.info.update(compact_checks={str(x.b):x.stats['prefill_checks'] for x in eng.slots.values()},
                                 encoder_variants=warm_variants,period=2,activation='gelu',wait_ms=self.cfg.wait_ms,
                                 encoder_buckets=len(enc.graphs),encoder_sha256=enc.meta['sha256'])
                self.info.update(exact8=meta8,visible=visible,warm_shapes=widths,warm_ms=warm_ms,round_batch=rounded,early=early)
                from transport812 import publish, require_routes
                require_routes(self,pipe18)
                self.probe781=Probe781()
                self.probe781.begin()
                self.status='ready'
                publish(self)
            print(json.dumps(self.health(),ensure_ascii=False),flush=True)
            while not self.stop.is_set():
                if self.draining:
                    with self.gate:
                        if not self.active and pipe18.pending is None:break
                jobs,start,detail18=pipe18.take()
                if not jobs:
                    shapes.expire()
                    snapshot=shapes.overview()
                    with self.gate:self.shapes=snapshot
                    continue
                self.batch_index+=1
                bid=self.batch_index
                for item in jobs:item.dispatch8=start
                real=len(jobs)
                width=next(w for w in widths if w>=real) if rounded else real
                padding=width-real
                cold=shapes.key(width) not in eng.slots
                if cold or (exact8 and padding):
                    raise RuntimeError('dispatch violated prewarmed service plan')
                # Padding never enters the request queue or the response/accounting loop.
                # A short valid utterance avoids silence hallucinations in greedy decoding.
                batch=jobs+[min(jobs,key=lambda j:len(j.pcm))]*padding if padding else jobs
                period=1
                choices={'pair'}
                assert len(choices)==1,'mixed A/B replay'
                arm=choices.pop()
                enc.variant=arm
                assert all(s.a.check_every==2 for s in eng.slots.values())
                assert (arm,width,288,1280) in enc.graphs,'cold encoder shape'
                ctl11.request=all(item.quant11 for item in jobs)
                ctl11.ask18=True
                if detail18['mode']!='plain':
                    assert ctl11.request and all(item.fast9 and item.w10 for item in jobs)
                trace=first_visible.BatchTrace(adaptive,start,real) if visible else None
                sent=set()
                def send(i,text,count):
                    if i>=real:return
                    if i in sent:raise RuntimeError("duplicate reply")
                    item=jobs[i]
                    t=now()
                    sent.add(i)
                    if t>=item.deadline:
                        self.finish(item,504,error="deadline_exceeded")
                        return
                    self.finish(item,200,text=text,language=item.lang,language_token="<|"+item.lang+"|>",
                        token_count=count,eos=True,truncated=False,batch_id=bid,batch_size=real,
                        wide22=item.wide22,steps22=item.steps22,cube19=item.cube19,rowsteps19=item.steps10,steps19=item.steps10 if item.cube19 else 0,mask19=eng.host['cube19']['mask'],
                        fold802=getattr(item,"tag802",None),over18=detail18,state19=item.state19,g18=ctl11.ran18,fc11=ctl11.active,w10=item.w10,steps10=item.steps10,chosen9=item.chosen9,tokens9=item.tokens9,accepted9=item.accepted9,spec9=item.spec9,
                        graph_width=width,padding_rows=padding,new_shape=cold,early=True,
                        audio_ms=round(item.duration*1000,3),queue_ms=round((start-item.start)*1000,3),
                        inference_ms=round((t-start)*1000,3),latency_ms=round((t-item.start)*1000,3),
                        stages_ms={'ready':round((t-start)*1000,3),**(dict(trace.stages(i),period=period,encoder_variant=arm) if visible else {})})
                rows,timing=shapes.infer(batch,send if early else None,trace)
                del send
                if padding:del rows[real:]
                del batch
                end=now()
                # Only the backend thread reads graph state and device memory.
                # A slow allocator query must not block admission or timeout
                # handling on either listener. Publish the complete snapshot.
                snapshot=shapes.overview()
                with self.gate:
                    self.shapes=snapshot
                    self.stats['batch_'+str(len(jobs))]+=1
                    self.stats['batches']+=1
                    self.stats['padding_rows']+=padding
                    self.stats['graph_'+str(width)]+=1
                    if cold:self.stats['cold_batches']+=1
                data=None
                for i,(job,row) in enumerate(zip(jobs,rows,strict=True)):
                    if i in sent:continue
                    if end>=job.deadline:
                        self.finish(job,504,error='deadline_exceeded')
                        continue
                    eos=bool(row['eos'])
                    data=dict(text=row['text'],language=job.lang,language_token=row['language_token'],
                            token_count=len(row['tokens']),tokens9=row['tokens'],eos=eos,truncated=not eos,batch_id=bid,
                            batch_size=real,graph_width=width,padding_rows=padding,
                            new_shape=cold,audio_ms=round(job.duration*1000,3),
                            queue_ms=round((start-job.start)*1000,3),inference_ms=round((end-start)*1000,3),
                            latency_ms=round((end-job.start)*1000,3),
                            stages_ms={k[:-3]:round(v,3) for k,v in timing.items() if k.endswith('_ms')})
                    if visible:data['stages_ms'].update(trace.stages(i),period=period,encoder_variant=arm)
                    if not eos:data['error']='token_limit'
                    self.finish(job,200 if eos else 422,**data)
                # Do not keep the last caller's PCM, text or tokens while idle.
                del item,job,jobs,row,rows,data
        except BaseException:
            self.close('engine_failed')
            raise
        finally:
            if self.status!='engine_failed':self.close('stopping')
            try:
                # Preserve the cleanup order even when the GC report cannot
                # be written or the auxiliary stream has an orphaned ticket.
                with ExitStack() as cleanup:
                    cleanup.callback(self._release_shapes,shapes)
                    if pipe18 is not None:
                        cleanup.callback(pipe18.close,failed=self.status=='engine_failed')
                    if hasattr(self,'probe781'):self.probe781.finish()
            except BaseException:
                self.close('engine_failed')
                raise

class Handler(BaseHTTPRequestHandler):
    server_version='LocalWhisper'
    sys_version=''
    protocol_version='HTTP/1.0'

    def log_message(self,*args):pass

    def respond(self,status,body):
        self.close_connection=True
        payload=json.dumps(dict(request_id=self.rid,**body),ensure_ascii=False,allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Content-Length',str(len(payload)))
        self.send_header('X-Request-ID',self.rid)
        self.send_header('Cache-Control','no-store')
        self.send_header('Connection','close')
        if status in (429,503):self.send_header('Retry-After','1')
        self.end_headers()
        self.wfile.write(payload)

    def route(self):
        cfg=self.server.ctrl.cfg
        supplied=self.headers.get_all('X-Request-ID',[])
        if supplied:
            if len(supplied)!=1 or not re.fullmatch(r'[A-Za-z0-9_.:-]{1,96}',supplied[0]):
                raise RequestError(400,'invalid_request_id')
            self.rid=supplied[0]
        host=self.headers.get_all('Host',[])
        port=self.server.server_port
        if len(host)!=1 or host[0] not in (f'127.0.0.1:{port}',f'localhost:{port}') or self.headers.get('Origin') is not None:
            raise RequestError(403,'loopback_client_only')
        if self.command=='GET':
            if self.path not in ('/healthz','/readyz'):raise RequestError(404,'unknown_path')
            state=self.server.ctrl.health()
            ok=state['state']=='ready' or self.path=='/healthz' and state['state'] in ('warming','loading')
            return (200 if ok else 503),state
        raise RequestError(404,'unknown_path')

    def do_GET(self):
        with self.server.ctrl.replies.writing() as accepted:
            if not accepted:
                self.close_connection=True
                return
            return self.exchange812()
    def exchange812(self):
        self.rid=uuid.uuid4().hex
        try:
            try:status,body=self.route()
            except RequestError as e:status,body=e.status,dict(error=e.code)
            except TimeoutError:status,body=408,dict(error='body_timeout')
            self.respond(status,body)
        except (ConnectionError,TimeoutError):pass
    do_POST=do_GET

class LocalServer(ThreadingHTTPServer):
    request_queue_size=128
    daemon_threads=True
    def __init__(self,ctrl,port):
        self.ctrl=ctrl
        self.capacity=threading.BoundedSemaphore(ctrl.cfg.queue_size+ctrl.cfg.batch_size+6)
        super().__init__(('127.0.0.1',port),Handler)

    def get_request(self):
        s,addr=super().get_request()
        s.settimeout(5)
        return s,addr

    def process_request(self,request,addr):
        if not self.capacity.acquire(False):
            try:
                request.sendall(b'HTTP/1.0 503 Busy\r\nConnection: close\r\nContent-Length: 0\r\n\r\n')
            except OSError:pass
            finally:self.shutdown_request(request)
            return
        # A thread can bootstrap even when start() raises. Only after that
        # call returns may it own this socket and its one capacity credit.
        # This barrier runs once per connection, outside request timing.
        attached=handed_off=False
        try:
            # Drain must see even a successfully launched handler that has
            # not run yet. Return the connection slot before unregistering.
            attached=self.ctrl.replies.attach(request)
            if not attached:
                self.shutdown_request(request)
                return
            gate=threading.Lock()
            def handle():
                with gate:
                    if not handed_off:return
                self.process_request_thread(request,addr)
            with gate:
                threading.Thread(target=handle,daemon=self.daemon_threads).start()
                handed_off=True
        finally:
            if not handed_off:
                self.capacity.release()
                if attached:self.ctrl.replies.detach(request)

    def process_request_thread(self,request,addr):
        try:
            if self.ctrl.replies.closed:
                self.shutdown_request(request)
            else:
                super().process_request_thread(request,addr)
        finally:
            self.capacity.release()
            self.ctrl.replies.detach(request)
