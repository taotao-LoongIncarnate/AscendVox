"""Inactive-row equality at startup. Int16 compares bits including sNaNs and signed zero."""
from time import monotonic_ns
def check(ok,why):
    if not ok:raise RuntimeError(why)

class Inactive:
    def __init__(self,t,slots,module,limit=3):
        self.t=t
        self.d=module
        self.slots=slots
        self.limit=limit
        self.rows=[]
        self.report=dict(rows=0,compares=0,bytes=0,allocated=0,positions=0,sum_ns=0)
        self.test()
    def test(self):
        t=self.t
        device=self.slots[0].done.device
        x=t.arange(-32768,32768,dtype=t.int32).to(device=device,dtype=t.int16)
        y=x.clone()
        # Every half bit pattern from negative zero to positive NaNs.
        a=x.view(t.float16); b=y.view(t.float16)
        check(self.equal([(a,b)]),'byte check false positive')
        y[0]=0
        check(not self.equal([(a,b)]),'signed zero missed')
        y[0:1].copy_(x[0:1])
        y[-1]=32766
        check(not self.equal([(a,b)]),'NaN payload missed')
        y.copy_(x)
        check(self.equal([(a,b)]),'byte check restore')
    def equal(self,pairs):
        t=self.t
        bits=[]
        for x,y in pairs:
            check(x.dtype==y.dtype==t.float16 and x.shape==y.shape and x.is_contiguous()
                  and y.is_contiguous() and x.data_ptr()!=y.data_ptr(),'bad comparison storage')
            bits.append(t.ne(x.view(t.int16),y.view(t.int16)).any())
        return not bits or not t.stack(bits).any().item()
    def arrays(self,j):
        s=self.slots[j]
        return [*self.d.arrays(s,False),*self.d.arrays(s,True)]
    def control(self,j):
        s=self.slots[j]
        return self.d.digest(s.done,s.input,s.pos,s.tokens)
    def take(self,ids):
        start=monotonic_ns()
        check(len(ids)<=self.limit and len(set(ids))==len(ids),'inactive ids')
        self.ids=tuple(ids)
        self.ctrl=[]
        for i,j in enumerate(self.ids):
            x=self.arrays(j)
            if len(self.rows)==i:
                self.rows.append([a.clone() for a in x])
                self.report['allocated']+=sum(v.numel()*v.element_size()for v in x)
            else:
                for a,b in zip(x,self.rows[i],strict=True):b.copy_(a)
            self.ctrl.append(self.control(j))
            self.report['bytes']+=sum(v.numel()*v.element_size() for v in x)
            self.report['rows']+=1
        self.report['sum_ns']+=monotonic_ns()-start
    def verify(self):
        start=monotonic_ns()
        for i,j in enumerate(self.ids):
            check(self.ctrl[i]==self.control(j),'inactive controls')
            check(self.equal(zip(self.arrays(j),self.rows[i],strict=True)),'inactive KV bytes')
            self.report['compares']+=1
        self.report['positions']+=1
        self.report['sum_ns']+=monotonic_ns()-start
    def finish(self):
        self.rows.clear()
        return self.report
