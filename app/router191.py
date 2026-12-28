"""Two admission queues. Idle workers serve their own lane first only when both heads arrive at once."""
import concurrent.futures
from collections import deque
import threading,time
from queue import SimpleQueue, Empty
from stream753 import current as tx753,enter as enter753,leave as leave753
now=time.monotonic_ns
def choose(policy,heads,idle):
    ready=[s for s,k in enumerate(heads) if k is not None]
    if not ready:return
    if policy.startswith('solo'):
        i=int(policy[-1])
        return (ready[0],i) if i in idle else None
    if policy=='fixed':
        ready=[s for s in ready if s in idle]
        if not ready:return
        s=min(ready,key=lambda s:heads[s])
        return s,s
    if policy not in ('pair','third','fourth','fifth','elastic'):raise ValueError(policy)
    available=idle & set(range({'pair':2,'third':3,'fourth':4,'fifth':5,'elastic':5}[policy]))
    if not available:return
    s=min(ready,key=lambda s:heads[s])
    # Prefer either of the original workers to the overflow worker when there is a choice.
    return s,(s if s in available else min(available))

class Broker:
    def __init__(self,owners):
        from ahead649 import Preparation
        self.prep=Preparation(2)
        self.owners=owners
        self.lock=threading.Lock()
        self.queues=[deque(),deque()]
        self.slots=[SimpleQueue() for _ in range(5)]
        self.idle=set(range(5))
        self.active=True
        self.failed=None
        self.tag='default'
        self.policy='fixed'
        self.history=[]
        self.events=[]
        self.taken={}
        self.count=0
        for o in owners:
            o.lock=self.lock
            from profile616 import active
            o.first642=active()
            o.submit=lambda pcm,lang,rid,early=False,o=o:self.offer(o,pcm,lang,rid,early)
    def dispatch(self):
        while self.active:
            heads=[q[0][0] if q else None for q in self.queues]
            if self.policy=='elastic' and len(self.taken)==4:
                # Reserve bandwidth for jobs in progress when the oldest arrival
                # already spent a quarter of the nominal end-to-end budget.
                if self.events[-1][-1]-min(self.taken.values())>=50_000_000:return
            pick=choose(self.policy,heads,self.idle)
            if pick is None:return
            s,i=pick
            packet=self.queues[s].popleft()
            self.idle.remove(i)
            self.taken[i]=packet[3]
            at=now()
            self.events.append(['take',packet[0],i,at])
            self.slots[i].put((packet,at))
    def offer(self,o,pcm,lang,rid,early=False):
        session=tx753.get()
        if session is not None:
            error=session.accept(pcm,lang)
            if error:return error
        with self.lock:
            if not self.active or self.failed or not o.accepting or o.requested:
                return 503,'not_ready'
            s=o.lane
            if len(self.queues[s])>=o.cfg['queue_capacity']:
                o.events['rejected_full']+=1
                return 429,'queue_full'
            at=now()
            ticket=self.count+1
            if early:
                from notice309 import Feed
                f=Feed()
            else:f=concurrent.futures.Future()
            if session is not None:f.stream753=session
            # A failed reservation must not leave a queued request with no caller.
            prep=self.prep.reserve(self.idle,f,ticket,pcm)
            self.count=ticket
            self.events.append(['accept',self.count,s,at])
            self.queues[s].append((self.count,s,rid,at,pcm,lang,f))
            o.events['accepted']+=1
            self.dispatch()
        if prep is not None:prep.run()
        return 0,f
    def switch(self,tag,policy,prefix='T'):
        if policy not in ('fixed','pair','third','solo0','solo1','solo2','solo3','solo4','fourth','fifth','elastic'):raise ValueError(policy)
        with self.lock:
            if not self.active or any(self.queues) or len(self.idle)!=5:raise RuntimeError('switch under load')
            if prefix not in ('T', 'O', 'J', 'F'):raise ValueError('bad prefix')
            targets=[s.prefix241[prefix] for s in self.rows241]
            if len(targets)!=5 or not all(p.s is s for p,s in zip(targets,self.rows241)):
                raise RuntimeError('prefix owner')
            for s,p in zip(self.rows241,targets):s.p4=p
            self.switches241.append([self.count,tag,policy,prefix])
            self.events.append(['switch',self.count,tag,policy,now()])
            self.tag,self.policy=tag,policy
    def _reject_locked(self,packet):
        _,s,_,arrival,_,_,promise=packet
        self.owners[s].events['503']+=1
        return promise,(503,'owner_failed',{},arrival,now(),now())

    def _settle(self,pending,primary=None):
        # The caller has detached the rows under the lock. Future callbacks
        # may themselves query owner stats and must run outside that lock.
        failures=[]
        for promise,result in pending:
            try:
                if hasattr(promise,'stream753'):del promise.stream753
                prep=getattr(promise,'ahead649',None)
                if prep is not None:
                    del promise.ahead649
                    prep.finish()
            except BaseException as exc:failures.append(exc)
            if not promise.done():
                try:promise.set_result(result)
                except BaseException as exc:failures.append(exc)
                else:continue
            # Feed.set_result may have been interrupted by a callback between
            # publishing the response and waking its reader.
            if hasattr(promise,'channel'):promise.channel.put(None)
        if primary is not None:
            for exc in failures:primary.add_note('request cleanup failed: '+type(exc).__name__)
            return
        if failures:
            self.failed=self.failed or type(failures[0]).__name__
            if len(failures)==1:raise failures[0]
            raise BaseExceptionGroup('request cleanup failures',failures)

    def retire(self):
        pending=[]
        with self.lock:
            self.active=False
            for o in self.owners:
                o.accepting=False
                o.requested=True
            for q in self.queues:
                while q:
                    pending.append(self._reject_locked(q.popleft()))
            for lane in self.slots:lane.put(None)
        self._settle(pending)

    def _worker_failed(self,i,packet,backend,stop,start,result,cause):
        _,s,_,submitted,_,_,promise=packet
        with self.lock:
            self.active=False
            self.failed=self.failed or type(cause).__name__
            for o in self.owners:
                o.accepting=False
                o.requested=True
            if result is None:
                result=(500,'backend_failure',{},submitted,start,now())
                self.owners[s].events['500']+=1
            pending=[(promise,result)]
            # Dispatch normally overlaps publication. A failing callback can
            # therefore strand a *second* request on the exiting worker.
            try:following=self.slots[i].get_nowait()
            except Empty:following=None
            if following is not None:
                pending.append(self._reject_locked(following[0]))
            self.taken.pop(i,None)
            self.idle.add(i)
        stop.set()
        if hasattr(promise,'ahead649'):
            try:backend._engine.fe.queued=None
            except BaseException as exc:cause.add_note('feature cleanup failed: '+type(exc).__name__)
        self._settle(pending,cause)

    def work(self,i,backend,web,stop):
        while True:
            task=self.slots[i].get()
            if task is None:return
            if isinstance(task,Prime):
                task.execute(i,backend)
                continue
            packet,take=task
            num,s,rid,submitted,pcm,lang,promise=packet
            prep=getattr(promise,'ahead649',None)
            o=self.owners[s]
            start=now()
            result=None
            try:
                stamps=[]
                if start-submitted>o.cfg['queue_timeout_ms']*1000000:
                    code,why,value=504,'queue_timeout',{}
                else:
                    try:
                        backend._engine.join205=self.policy in ('third','fourth','fifth','elastic')
                        backend._engine.early214=backend._engine.join205
                        backend._engine.ticket205=num
                        if prep is not None:backend._engine.fe.bind(num,pcm,prep)
                        feed=promise if hasattr(promise,'offer') else None
                        backend._engine.notice309=feed
                        try:
                            token753=enter753(promise,i,prep)
                            backend.preview751=not getattr(getattr(promise,'stream753',None),'final',True)
                            try:value=web.checked(backend.transcribe(pcm,lang))
                            finally:
                                del backend.preview751
                                leave753(promise,token753)
                            if feed is not None:feed.match(value['tokens'])
                        finally:
                            backend._engine.notice309=None
                            del feed
                        code,why=(200,None) if value['eos'] else (422,'no_eos')
                        stamps=backend._engine.host_stages184
                    except Exception as exc:
                        import traceback
                        traceback.print_exc()
                        self.failed=type(exc).__name__
                        code,why,value=500,'backend_failure',{}
                if prep is not None:
                    backend._engine.fe.queued=None
                    del promise.ahead649
                    prep.finish()
                    del prep
                end=now()
                with self.lock:
                    self.history.append([num,self.tag,self.policy,s,i,rid,submitted,take,start,*stamps,end])
                    self.events.append(['done',num,i,now()])
                    self.idle.add(i)
                    del self.taken[i]
                    o.events[str(code)]+=1
                    result=(code,why,value,submitted,start,end)
                    if self.failed:
                        self.active=False
                        stop.set()
                    else:self.dispatch()
                if hasattr(promise,'stream753'):del promise.stream753
                promise.set_result(result)
            except BaseException as exc:
                self._worker_failed(i,packet,backend,stop,start,result,exc)
                raise
            del packet,pcm,value,promise,task,result


from prime337 import Prime
