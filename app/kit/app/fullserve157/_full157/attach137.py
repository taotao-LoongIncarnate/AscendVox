"""Local P137 wiring for a sealed K108 128-position bank. The experiment fixes one role externally."""
from threading import get_ident
import weakref
from .bridge126 import adapt,need,valid,input_layout,ptr
from .prefix137 import BankPrefix
from .engine33 import Engine,blob,InspectSlot
from .check157 import audit_cache,cross,check_value
from .capture108 import layout,alloc
from .memory52 import pool_id

def isolation(bank,p4):
    maps=bank['graphs']
    need(len(maps)==128 and [g['p'] for g in maps]==list(range(5,133)),'position coverage')
    pools=[tuple(pool_id(g['pool'])) for g in maps+[p4]]
    need(len(set(pools))==129 and len({len(p)for p in pools})==1 and
         len({g['identity']for g in maps+[p4]})==129,'P4 pool/identity collision')
    spans=sorted(bank['state']+[g[k] for g in maps for k in ('raw','post')]+p4['buffers'])
    need(len(p4['buffers'])==4 and all(p>0 and size>0 for p,size in spans)
         and all(p+n<=r for (p,n),(r,m)in zip(spans,spans[1:])),'P4 span collision')
def active(s):
    return [s.capture126.h,s.capture126.ids,s.capture126.raw,s.capture126.post]
def identity(s,bank):
    g=s.capture126
    need(g.owner==(get_ident(),id(s))and g.stream==s.engine.acc.current_stream() and g.ready and g.route=='G'
         and g.count==8*len(s.decoder.layers) and g.layout==input_layout(g.h,g.dim),'P4 capture drift')
    need(s.device.type=='npu','unsupported capture')
    x=dict(simulated=False,pool=pool_id(g.graph.pool()),buffers=list(map(alloc,active(s))),identity=id(g.graph))
    isolation(bank,x)
    return x
def fingerprint(s,post):
    need(s.live==4 and not s.seen and valid(s)and s.phase=='prefill','cross flags or prefix state')
    return dict(answer=check_value(s,post,s.unmasked,True),self_cache=audit_cache(s,4),cross=cross(s))
def poison(s):
    s.done.fill_(True);s.pos.fill_(259);s.input.fill_(s.engine.eos)
    for c in (s.cache.self_attention_cache,s.cache.cross_attention_cache):
        for l in c.layers:
            l.keys.fill_(float('nan'));l.values.fill_(float('nan'))
    for j in range(len(s.decoder.layers)):s.cache.is_updated[j]=True
def slot_class(cls):
    class Lease(adapt(cls)):
        def prefill(self,h,prm):
            if not hasattr(self,'guard137'):
                need(not self.sealed,'P4 not armed')
                return super().prefill(h,prm)
            return self.guard137.consume(self,h,prm,super().prefill)
    return Lease
class RequestEngine(Engine):
    """A successful encoder call hands off the exact tensor, once. No comparison of speech contents."""
    def run_encoder(self,x):
        lock=self.current.guard137
        try:
            lock.check('open')
            y=super().run_encoder(x)
            lock.offer(y)
            return y
        except BaseException:
            lock.close();raise
    def transcribe(self,*a,**kw):
        lock=self.current.guard137
        try:
            lock.check('open')
            z=super().transcribe(*a,**kw)
            lock.check('open')
            need(lock.generation==self.enc_calls and not self.current.recording,'encoder lease not consumed')
            return z
        except BaseException:
            lock.close();raise
class Guard:
    def __init__(self,s,route,bank):
        need(route in ('A','G') and s.budget==s.engine.budget==128 and s.sealed and
             s.stats['captures']==128 and s.stats['prefill_calls']==1 and not s.engine.enc_calls and
             s.kv_ptrs==s.addresses() and not hasattr(s,'capture126') and not hasattr(s,'guard137')
             and list(s.bank)==list(s.raw_graph)==list(range(5,133)),'base bank not complete')
        self.owner=get_ident()
        self.stream=s.engine.acc.current_stream()
        self.slot=s;self.route=route;self.bank=bank;self.phase='private'
        self.pending=None;self.generation=0;self.previous=None;self.proof=None
        self.p4=None;self.count=0;self.ticket=None;self.oracle=None
        self.real_layout=None
        s.guard137=self
    def close(self):
        self.phase='closed';self.pending=None
    def check(self,phase):
        if not(self.phase==phase and get_ident()==self.owner and self.slot.engine.acc.current_stream()==self.stream
               and self.slot is self.slot.engine.current and self.slot.guard137 is self):
            self.close()
            raise ValueError('owner, stream or admission state')
    def offer(self,y):
        self.check('open')
        s=self.slot
        try:
            old=None if self.previous is None else self.previous()
            need(s.engine.busy and self.generation+1==s.engine.enc_calls and self.pending is None
                 and (old is None or ptr(old)!=ptr(y)),'missing or reused encoder output')
            layout_y=input_layout(y,s.engine.model.config.d_model)
            if self.real_layout is None:self.real_layout=layout_y
            need(layout_y==self.real_layout,'encoder layout drift')
            self.pending=y
            self.phase='offered'
        except BaseException:self.close();raise
    def consume(self,s,h,prm,original):
        try:
            state=self.phase
            self.check('offered' if state!='control'else state)
            need(s is self.slot and self.pending is h and s.sealed,'stale tensor or cross slot')
            self.pending=None;self.phase='running'
            if state=='offered':
                need(s.engine.busy and self.generation+1==s.engine.enc_calls,'request generation drift')
            g=getattr(s,'capture126',None)
            need((g is not None)==(self.route=='G') and (g is None or
                 (g is self.prefix and g.route=='G' and g.n==self.count)),'route drift')
            if g is None and state=='control':input_layout(h,s.engine.model.config.d_model)
            result=original(h,prm)
            self.count+=1
            if g:
                need(g.n==self.count and g.ready and s.addresses()==s.kv_ptrs and valid(s),'graph not replayed')
                if state=='control' or s.engine.scores is not None:
                    need(blob(h)==blob(g.h)and g.ids.cpu().tolist()==prm,'stage not overwritten')
            if state=='offered':
                self.generation+=1
                self.previous=weakref.ref(h)
                self.phase='open'
            else:self.phase='private'
            return result
        except BaseException:self.close();raise
    def control(self,h,prm):
        self.check('private')
        self.phase='control';self.pending=h
        s=self.slot
        s.recording=True
        try:return fingerprint(s,s.prefill(h,[prm]))
        except BaseException:self.close();raise
        finally:s.recording=False
    def setup(self,zero,prompt,alt):
        self.check('private')
        s=self.slot
        try:
            need(not s.engine.enc_calls and self.proof is None and self.count==0 and prompt!=alt,'setup drift')
            need(s.device.type=='npu' and self.route=='G','P4 requires G on NPU')
            if self.route=='G':
                g=BankPrefix(s,zero,prompt)
                g.route='G'
                self.prefix=s.capture126=g
                self.p4=identity(s,self.bank)
                # Different from capture, no real acoustic encoder or client request is used.
                t=s.t
                h=t.empty_like(zero)
                h.copy_(((t.arange(h.numel(),dtype=t.int32)%257-128).float()/256).half().view(h.shape))
                ref=InspectSlot(s.engine,h,4,0)
                ref.recording=True
                answer=fingerprint(ref,ref.prefill(h,[alt]))
                poison(s)
                g.h.fill_(float('nan'));g.ids.zero_()
                actual=self.control(h,alt)
                need(actual==answer,'unverified first P4 replay')
                self.oracle=answer
                del ref,h
                self.proof=actual
            else:self.proof={'original':True}
            self.verify()
            need(not s.engine.enc_calls and s.stats['prefill_calls']==1+int(self.route=='G'),'initial accounting')
            self.phase='validated'
        except BaseException:self.close();raise
    def verify(self):
        s=self.slot
        need(s.kv_ptrs==s.addresses() and s.sealed and s.stats['captures']==128 and
             s.stats['prefill_calls']==1+self.count and list(s.bank)==list(s.raw_graph)==list(range(5,133)),'slot drift')
        need(layout(s,s._arm108[0],128)==self.bank,'bank drift')
        if self.route=='G':
            need(s.capture126 is self.prefix and self.p4==identity(s,self.bank) and self.prefix.n==self.count,'binding drift')
        else:need(not hasattr(s,'capture126'),'unexpected P4 graph')
    def publish(self,checked):
        self.check('validated')
        try:
            need((self.ticket is not None and self.ticket is checked
                 and checked.guard is self and checked.finished and checked.bank==self.bank),'missing final resource proof')
            need(self.proof is not None and not self.slot.engine.enc_calls,'early publication')
            self.verify()
            self.phase='open'
        except BaseException:self.close();raise
