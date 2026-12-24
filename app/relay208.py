"""A private decoder lane can join all ready peers exactly at the next step. No gather timer."""
from concurrent.futures import Future
import threading,time,traceback
clock=time.monotonic_ns

class Ticket:
    def __init__(self,i,seq,n):
        self.i,self.seq=i,seq
        if n not in (1,2):raise ValueError('unexpected entry position')
        self.n=n
        self.reply=Future()
        self.ready=clock()
        self.paired=0
        self.first=None

class Relay:
    def __init__(self,ss,dual):
        self.ss,self.dual=ss,dual
        self.waiting=[None]*len(ss)
        self.wake=threading.Condition()
        self.closing=False
        self.failed=None
        self.records=[]
        self.steps=[]
        self.started=threading.Event()
        self.thread=threading.Thread(target=self.owner,name='step205')

    def submit(self,i,seq,n=2):
        with self.wake:
            if self.failed or self.closing or self.waiting[i]is not None:
                raise RuntimeError('decoder unavailable or occupied')
            task=self.waiting[i]=Ticket(i,seq,n)
            self.wake.notify()
        return task.reply.result()

    def start(self):
        self.thread.start()
        if not self.started.wait(15) or self.failed:raise RuntimeError('start decoder relay')

    def close(self):
        with self.wake:
            self.closing=True
            self.wake.notify_all()
        self.thread.join()
        if self.failed:raise RuntimeError(self.failed)

    def owner(self):
        try:
            e=self.ss[0].engine
            acc=e.acc
            acc.set_device(0)
            stream=acc.Stream()
            self.stream=stream.npu_stream
            with e.torch.inference_mode(),acc.stream(stream):
                self.started.set()
                self.loop()
                stream.synchronize()
        except BaseException as exc:
            traceback.print_exc()
            with self.wake:
                self.failed=type(exc).__name__
                self.started.set()
                for task in self.waiting:
                    if task and not task.reply.done():
                        task.reply.set_exception(RuntimeError(self.failed))

    def loop(self):
        while True:
            with self.wake:
                while not any(self.waiting)and not self.closing:self.wake.wait()
                batch=[q for q in self.waiting if q]
                if not batch:return
                at=clock()
            if len(batch)>1:
                group=self.dual[tuple(q.i for q in batch)]
                group.replay()
                done=group.stop.cpu().tolist()
            else:
                s=self.ss[batch[0].i]
                s.dynamic.replay()
                done=[bool(s.done.item())]
            end=clock()
            self.steps.append([at,end]+[v for q in batch for v in (q.i,q.seq,q.n)])
            for q,stop in zip(batch,done,strict=True):
                if q.first is None:q.first=at
                q.n+=1
                if len(batch)>1:q.paired+=1
                if stop or q.n==256:
                    with self.wake:
                        if self.waiting[q.i] is not q:raise RuntimeError('lost owner')
                        self.waiting[q.i]=None
                    self.records.append([q.seq,q.i,q.ready,q.first,end,q.n,q.paired,stop])
                    q.reply.set_result((q.n,stop))
