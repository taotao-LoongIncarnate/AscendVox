"""Loopback-only WAV service. Only the owner of run() touches the inference backend."""
from __future__ import annotations
from collections import Counter, deque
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

    @property
    def duration(self):
        return len(self.pcm)/32000

def pcm_from_wav(body):
    if len(body)<44 or body[:4]!=b'RIFF' or body[8:12]!=b'WAVE' or int.from_bytes(body[4:8],'little')!=len(body)-8:
        raise RequestError(400,'invalid_riff_length')
    # Refuse multiple data chunks, partial frames and unadvertised payload.
    pos=12
    sizes=[]
    while pos+8<=len(body):
        size=int.from_bytes(body[pos+4:pos+8],'little')
        if body[pos:pos+4]==b'data':sizes.append(size)
        pos+=8+size+size%2
    if pos!=len(body) or len(sizes)!=1 or sizes[0]%2:
        raise RequestError(400,'invalid_wav_chunks')
    try:
        with wave.open(io.BytesIO(body),'rb') as f:
            n=f.getnframes()
            if (f.getnchannels(),f.getsampwidth(),f.getframerate(),f.getcomptype())!=(1,2,16000,'NONE'):
                raise RequestError(415,'need_16k_mono_pcm16')
            if n<1 or n>480000:raise RequestError(422,'audio_duration_outside_0_to_30s')
            pcm=f.readframes(n)
            if len(pcm)!=2*n or len(pcm)!=sizes[0]:raise RequestError(400,'truncated_wav')
            return pcm
    except (wave.Error,EOFError,ValueError,struct.error,RuntimeError,OverflowError):
        raise RequestError(400,'bad_wave_file') from None

def check_memory(eng,width):
    read=getattr(eng.acc,'mem_get_info',None)
    if not callable(read):return  # mock backend or older torch_npu
    free,total=map(int,read())
    reserve=int(os.getenv('BUCKET_MIN_FREE_MIB','2048'))*1048576
    if reserve<0:raise ValueError('BUCKET_MIN_FREE_MIB must be nonnegative')
    if free<reserve:
        raise RuntimeError(f'width {width}: {free}/{total} bytes free below reserve {reserve}; use the three-root build')

def warm_plan(cfg):
    # Keep the existing singleton (when possible) and full-width warmups.
    # Extra roots must fit in the explicitly allocated decoder slot budget.
    widths=getattr(cfg,'warm_shapes',()) or ()
    full=cfg.batch_size
    if any(n<1 or n>full for n in widths):raise ValueError('warm shapes must be in 1..batch-size')
    warm={full,*widths}
    if cfg.max_shapes>=2:warm.add(1)
    if len(warm)>cfg.max_shapes:
        raise ValueError(f'prewarming {sorted(warm)} requires --max-shapes {len(warm)} or greater')
    return sorted(warm)

class Shapes:
    """Bound top-level KV roots. Child and bank graphs are owned by each root."""
    def __init__(self,eng,max_slots,full,idle,preferred=()):
        if not 1<=max_slots<=(7 if full==16 else 5 if full==8 else 4) or not 1<=full<=40:raise ValueError('invalid slot or batch limit')
        self.eng,self.limit,self.full,self.idle=eng,max_slots,full,idle
        self.last={}
        self.preferred={self.key(n) for n in preferred}
        self.evictions=0
        self.peak=0

    @staticmethod
    def key(width):
        # Only 30-second NaijaVox, d_model=1280, 4-token known-language prefix.
        return ((width,1500,1280),4)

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
            victim=min(e.slots,key=lambda k:(k==self.key(self.full),k in self.preferred,self.last.get(k,0)))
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
        self.stop=threading.Event()
        self.batch_index=0

    def health(self):
        with self.gate:
            return dict(state=self.status,run_id=self.run_id,queue=len(self.queue),outstanding=len(self.active),
                        queue_limit=self.cfg.queue_size,batch_limit=self.cfg.batch_size,
                        stats=dict(self.stats),shapes=dict(self.shapes),**self.info)

    def submit(self,job):
        with self.gate:
            if self.status!='ready' or self.stop.is_set():raise RequestError(503,'not_ready')
            if job.id in self.active:raise RequestError(409,'duplicate_active_id')
            if len(self.queue)>=self.cfg.queue_size:
                self.stats['queue_full']+=1
                raise RequestError(429,'queue_full')
            self.active[job.id]=job
            self.queue.append(job)
            self.stats['admitted']+=1
            self.gate.notify()
        if not job.ready.wait(max(0.,job.deadline-now())):
            with self.gate:
                if not job.ready.is_set():
                    self.stats['http_timeouts']+=1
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
            if self.active.pop(job.id,None) is not job:raise RuntimeError('unexpected request ownership')
            job.response=(status,payload)
            self.stats['http_'+str(status)]+=1
            job.ready.set()

    def take(self):
        with self.gate:
            if not self.queue and not self.stop.is_set():self.gate.wait(.2)
            if self.stop.is_set() or not self.queue:return []
            first=self.queue[0]
            cutoff=min(first.deadline,first.start+self.cfg.wait_ms/1000)
            while len(self.queue)<self.cfg.batch_size and not self.stop.is_set():
                left=cutoff-now()
                if left<=0:break
                self.gate.wait(min(left,.1))
            jobs=[]
            while self.queue and len(jobs)<self.cfg.batch_size and not self.stop.is_set():
                item=self.queue.popleft()
                if now()>=item.deadline:self.finish(item,504,error='deadline_exceeded')
                else:jobs.append(item)
            return jobs

    def close(self,state):
        self.stop.set()
        with self.gate:
            self.status=state
            self.queue.clear()
            for job in list(self.active.values()):self.finish(job,503,error=state)
            self.gate.notify_all()

    def run(self,eng,warm_items,info):
        widths=warm_plan(self.cfg)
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
            self.info=dict(info,block=block_meta)
            self.status='warming'
        try:
            # Warm real shapes, no dummy PCM or padded requests. Full width stays hot.
            warm_ms={}
            for width in widths:
                if len(widths)>=5:check_memory(eng,width)
                start=now()
                count=self.cfg.warmup_batches if width==self.cfg.batch_size else 1
                for _ in range(count):shapes.infer(warm_items[:width])
                if len(widths)>=5:check_memory(eng,width)
                warm_ms[str(width)]=round((now()-start)*1000,3)
            # Keep parity and all warm executions on the original code.
            if visible:first_visible.install(adaptive)
            with self.gate:
                self.shapes=shapes.overview()
                if self.shapes['roots']!=widths:raise RuntimeError('warm shape retention mismatch')
                self.info.update(visible=visible,warm_shapes=widths,warm_ms=warm_ms,round_batch=rounded,early=early)
                self.status='ready'
            print(json.dumps(self.health(),ensure_ascii=False),flush=True)
            while not self.stop.is_set():
                jobs=self.take()
                if not jobs:
                    shapes.expire()
                    with self.gate:self.shapes=shapes.overview()
                    continue
                self.batch_index+=1
                bid=self.batch_index
                start=now()
                real=len(jobs)
                width=next(w for w in widths if w>=real) if rounded else real
                padding=width-real
                cold=shapes.key(width) not in eng.slots
                # Padding never enters the request queue or the response/accounting loop.
                # A short valid utterance avoids silence hallucinations in greedy decoding.
                batch=jobs+[min(jobs,key=lambda j:len(j.pcm))]*padding if padding else jobs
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
                        graph_width=width,padding_rows=padding,new_shape=cold,early=True,
                        audio_ms=round(item.duration*1000,3),queue_ms=round((start-item.start)*1000,3),
                        inference_ms=round((t-start)*1000,3),latency_ms=round((t-item.start)*1000,3),
                        stages_ms={'ready':round((t-start)*1000,3),**(trace.stages(i) if visible else {})})
                rows,timing=shapes.infer(batch,send if early else None,trace)
                del send
                if padding:del rows[real:]
                del batch
                end=now()
                with self.gate:
                    self.shapes=shapes.overview()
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
                            token_count=len(row['tokens']),eos=eos,truncated=not eos,batch_id=bid,
                            batch_size=real,graph_width=width,padding_rows=padding,
                            new_shape=cold,audio_ms=round(job.duration*1000,3),
                            queue_ms=round((start-job.start)*1000,3),inference_ms=round((end-start)*1000,3),
                            latency_ms=round((end-job.start)*1000,3),
                            stages_ms={k[:-3]:round(v,3) for k,v in timing.items() if k.endswith('_ms')})
                    if visible:data['stages_ms'].update(trace.stages(i))
                    if not eos:data['error']='token_limit'
                    self.finish(job,200 if eos else 422,**data)
                # Do not keep the last caller's PCM, text or tokens while idle.
                del job,jobs,row,rows,data
        except BaseException:
            self.close('engine_failed')
            raise
        finally:
            if self.status!='engine_failed':self.close('stopping')
            shapes.release(list(eng.slots))
            with self.gate:self.shapes=shapes.overview()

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
        match=re.fullmatch(r'/v1/transcribe\?language=([a-z]{2,3})',self.path)
        if not match:raise RequestError(400,'use_transcribe_with_language')
        lang=match.group(1)
        if lang not in LANGS:raise RequestError(422,'unsupported_language')
        if self.headers.get('Transfer-Encoding') is not None:raise RequestError(400,'chunked_not_allowed')
        if self.headers.get_content_type() not in ('audio/wav','audio/x-wav'):raise RequestError(415,'need_audio_wav')
        lengths=self.headers.get_all('Content-Length',[])
        if len(lengths)!=1 or not re.fullmatch(r'\d{1,10}',lengths[0]):raise RequestError(411,'need_content_length')
        size=int(lengths[0])
        if size>MAX_BODY:raise RequestError(413,'wav_too_large')
        if self.server.ctrl.health()['state']!='ready':raise RequestError(503,'not_ready')
        body=self.rfile.read(size)
        if len(body)!=size:raise RequestError(400,'truncated_body')
        pcm=pcm_from_wav(body)
        start=now()
        return self.server.ctrl.submit(Job(self.rid,lang,pcm,start,start+cfg.request_timeout))

    def do_GET(self):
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
        try:super().process_request(request,addr)
        except BaseException:
            self.capacity.release()
            raise

    def process_request_thread(self,request,addr):
        try:super().process_request_thread(request,addr)
        finally:self.capacity.release()

