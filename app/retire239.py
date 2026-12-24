"""Release only the private cold-probe slots after every replacement has qualified."""
from time import monotonic_ns
import gc,weakref

class Cold:
    def __init__(self,acc,owners,arr,memory):
        self.mem=memory
        self.acc=acc
        self.acc.synchronize()
        self.start=monotonic_ns()
        self.before=memory(acc)
        self.slots=[h._slot for h in owners]
        self.views=[]
        self.addrs=set()
        self.size=0
        self.arr=arr
        for s,h in zip(self.slots,owners,strict=True):
            if h._engine.current is not s or s.engine is not h._engine:raise RuntimeError('private owner')
            for x in self.tensors(s):
                self.views.append(weakref.ref(x))
                self.size+=x.numel()*x.element_size()
                self.addrs.add(x.untyped_storage().data_ptr())
        self.refs=[weakref.ref(s) for s in self.slots]
    def tensors(self,s):
        return [*self.arr(s,False),*self.arr(s,True)]
    def finish(self,owners,ss):
        a=self.acc
        for h,s,old in zip(owners,ss,self.slots,strict=True):
            if h._slot is not s or h._engine.current is not s or old is s:
                raise RuntimeError('uncommitted replacement')
            if any(x.untyped_storage().data_ptr() in self.addrs for x in self.tensors(s)):
                raise RuntimeError('active KV still uses original storage')
        del old
        # All comparisons finished and owners switched. No live or pending work on the old graphs.
        a.synchronize()
        for v in self.slots:
            v.dynamic=None
            v.p4=None
        del v
        self.slots.clear()
        gc.collect()
        a.synchronize()
        mid=self.mem(a)
        a.empty_cache()
        a.synchronize()
        return dict(before=self.before,mid=mid,after=self.mem(a),ms=(monotonic_ns()-self.start)/1e6,
                    private_bytes=self.size,slots_released=[s() is None for s in self.refs],
                    views=len(self.views),views_released=sum(x() is None for x in self.views))
