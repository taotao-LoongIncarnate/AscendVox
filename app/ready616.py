"""Owner of a five-slot I423 queue. No gather delay. Lease stays exclusive until reply."""
from relay208 import Relay as Base,Ticket,clock
from profile616 import Totals
import picks642 as live

class Relay(Base):
    def __init__(self,ss,dual):
        super().__init__(ss,dual)
        self.report616=Totals()
        self.arm416='T'
        from overlap667 import reserve
        self.defer641=reserve()

    def submit(self,i,seq,n=2):
        task=Ticket(i,seq,n)
        live.start(task,self.ss[i])
        with self.wake:
            if self.failed or self.closing or self.waiting[i]is not None:
                raise RuntimeError('decoder unavailable or occupied')
            self.waiting[i]=task
            self.wake.notify()
        return task.reply.result()

    def join389(self,i,seq,guard,start,ready):
        # Caller synchronized O on its private stream. It can issue solo F immediately
        # unless offered the very next owner boundary with an old row.
        with self.wake:
            if self.failed or self.closing or self.waiting[i]is not None:
                raise RuntimeError('decoder unavailable or occupied')
            existing=[q for q in self.waiting if q]
            pending=[q for q in existing if getattr(q,'guard389',None)is not None]
            n=len(existing)-len(pending)
            if not pending:
                reason='first' if n else 'idle'
            elif any(q.issued453 for q in pending):
                reason='next' if self.defer641 and n and all(q.issued453 for q in pending) else 'launched'
            elif not n:
                reason='no_old'
            elif len(pending)>1:
                reason='full'
            else:
                reason='pair' if self.arm416=='T' else 'split'
            self.report616.reasons[reason]+=1
            if reason not in ('first','pair','next'):return None
            task=Ticket(i,seq,1)
            live.attach(task,self.ss[i])
            task.guard389=guard
            task.producer389=start,ready
            task.issued453=False
            task.second453=reason=='pair'
            self.waiting[i]=task
            self.wake.notify()
        value=task.reply.result()
        if value is None:return None
        return value[0],value[1],task.checked389

    def loop(self):
        while True:
            with self.wake:
                while not any(self.waiting)and not self.closing:self.wake.wait()
                batch=[q for q in self.waiting if q]
                if not batch:return
                fresh=[q for q in batch if getattr(q,'guard389',None)is not None]
                if fresh:
                    batch=[q for q in batch if getattr(q,'guard389',None)is None]
                    if not batch:
                        # Last old row reached EOS or limit in the preceding step.
                        # Both private callers still hold O and may launch their own F.
                        for q in fresh:
                            self.waiting[q.i]=None
                            self.report616.withdrawn+=1
                            q.reply.set_result(None)
                        continue
                    if len(fresh)>2 or (len(fresh)==2 and self.arm416!='T'):
                        raise RuntimeError('queue admission mismatch')
                    fresh.sort(key=lambda q:q.second453)
                    for q in fresh:q.issued453=True
                at=clock()
            if fresh:
                if len(fresh)==1:self.report616.first+=1
                else:self.report616.pairs+=1
                self.report616.existing+=len(batch)
                peers=tuple(q.i for q in batch)
                if len(fresh)==1:
                    new=fresh[0]
                    picks=self.family389.finish(new.i,new.guard389,peers)
                else:
                    picks=self.twins440.finish(tuple(q.i for q in fresh),tuple(q.guard389 for q in fresh),peers)
                done=live.read_mixed(fresh,batch,picks,self.family389.eos)
                if len(done)!=len(batch):raise RuntimeError('lost update')
            elif len(batch)>1:
                group=self.dual[tuple(q.i for q in batch)]
                group.replay()
                done=live.read_old(batch,group,self.ss)
            else:
                s=self.ss[batch[0].i]
                s.dynamic.replay()
                done=live.read_old(batch,None,self.ss)
            end=clock()
            self.steps.append([at,end]+[v for q in batch for v in (q.i,q.seq,q.n)])
            if fresh:
                history=[(q.seq,q.i,q.n,flag)for q,flag in zip(batch,done,strict=True)]
                with self.wake:
                    for q in fresh:
                        if self.waiting[q.i]is not q:raise RuntimeError('lost new owner')
                        self.events389.append((q.seq,q.i,*q.producer389,at,end,history))
                        q.checked389=q.ready=end
                        q.guard389=None
            for q,flag in zip(batch,done,strict=True):
                if q.first is None:q.first=at
                q.n+=1
                if len(batch)>1 or fresh:q.paired+=1
                if flag or q.n==256:
                    with self.wake:
                        if self.waiting[q.i] is not q:raise RuntimeError('lost owner')
                        self.waiting[q.i]=None
                    self.records.append([q.seq,q.i,q.ready,q.first,end,q.n,q.paired,flag])
                    q.reply.set_result((q.n,flag))
