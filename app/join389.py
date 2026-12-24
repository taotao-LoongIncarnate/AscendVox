"""Specialized B2 Relay. The original single owner remains responsible for all incremental counters."""
from relay208 import Relay as Base, Ticket, clock

class Relay(Base):
    def join389(self,i,seq,guard,start,ready):
        with self.wake:
            if self.failed or self.closing or self.waiting[i]is not None:
                raise RuntimeError('decoder unavailable or occupied')
            if not any(self.waiting)or any(getattr(q,'guard389',None)is not None for q in self.waiting):
                return None
            task=Ticket(i,seq,1)
            task.guard389=guard
            task.producer389=start,ready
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
                new=next((q for q in batch if getattr(q,'guard389',None)is not None),None)
                if new is not None:
                    batch.remove(new)
                    if not batch:
                        # All old peers reached EOS/limit during the preceding launch. No new state has run.
                        self.waiting[new.i]=None
                        new.reply.set_result(None)
                        continue
                at=clock()
            if new is not None:
                peers=tuple(q.i for q in batch)
                picks=self.family389.finish(new.i,new.guard389,peers)
                done=[x==self.family389.eos for x in picks[1:]]
                if len(done)!=len(batch):raise RuntimeError('lost update')
            elif len(batch)>1:
                group=self.dual[tuple(q.i for q in batch)]
                group.replay()
                done=group.stop.cpu().tolist()
            else:
                s=self.ss[batch[0].i]
                s.dynamic.replay()
                done=[bool(s.done.item())]
            end=clock()
            self.steps.append([at,end]+[v for q in batch for v in (q.i,q.seq,q.n)])
            if new is not None:
                self.events389.append((new.seq,new.i,*new.producer389,at,end,
                      [(q.seq,q.i,q.n,stop)for q,stop in zip(batch,done,strict=True)]))
                with self.wake:
                    if self.waiting[new.i]is not new:raise RuntimeError('lost new owner')
                    new.checked389=new.ready=end
                    new.guard389=None
            for q,stop in zip(batch,done,strict=True):
                if q.first is None:q.first=at
                q.n+=1
                if len(batch)>1 or new is not None:q.paired+=1
                if stop or q.n==256:
                    with self.wake:
                        if self.waiting[q.i] is not q:raise RuntimeError('lost owner')
                        self.waiting[q.i]=None
                    self.records.append([q.seq,q.i,q.ready,q.first,end,q.n,q.paired,stop])
                    q.reply.set_result((q.n,stop))
