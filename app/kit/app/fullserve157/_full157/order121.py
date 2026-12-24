"""Host enqueue evidence for a 3/0 bank. Never enabled on HTTP or real replay."""
from contextlib import contextmanager
from .memory52 import check
from .kvemit57 import Bind
class Emit:
    def __init__(self,path):
        self.call=Bind(path)
        self.waiting=None
        self.count=0
    def __call__(self,stream,k,v,x,y,u,w,p):
        check(self.waiting is None,'overlapped layer use')
        self.waiting=(stream,id(k),p)
        self.count+=1
        return self.call(stream,k,v,x,y,u,w,p)
def emit_operator(arm,path):return Emit(path)if arm=='F' else None
@contextmanager
def witness(e,arm,q):
    counts=[0]*128
    check(len(e.model.model.decoder.layers)==4,"Turbo layers")
    expected=[16]+[4]*127
    def early(p):
        end=p-4
        check(counts==expected[:end]+[0]*(128-end),'prefix enqueue order')
        n=sum(counts)
        emits=0 if arm=='B' else e._op108.count
        check(emits==(n if arm=='F' else 0) and (arm=='B' or e._op108.waiting is None),'prefix operator')
        q.emit('early108',p=p,calls=n,emits=emits,arm=arm)
    q.early108=early
    hooks=[]
    def done(j):
        def after(m,x,y):
            s=e.current
            if not getattr(s,'_writing40',False):return
            p=s.live
            check(5<=p<=132 and counts[p-5]%4==j and e.acc.current_stream()==s.stream,'wrong layer/stream')
            if arm=='F':
                check(e._op108.waiting==(s.stream.npu_stream,id(s.cache.self_attention_cache.layers[j].keys),p),'pending write')
                e._op108.waiting=None
            counts[p-5]+=1
        return after
    try:
        for j,l in enumerate(e.model.model.decoder.layers):hooks.append(l.self_attn.register_forward_hook(done(j)))
        yield
        v=0 if e._op108 is None else e._op108.count
        q.emit('enqueue108',calls=counts,emits=v,stream=e.current.stream.npu_stream,arm=arm,flush=True)
        check((e._op108 is None or e._op108.waiting is None) and v==(524 if arm=='F' else 0)
            and counts==expected,'capture layer coverage')
    except BaseException:
        q.emit('partial108',counts=counts,emits=0 if arm=='B' else e._op108.count,
               pending=arm=='F' and e._op108.waiting is not None,flush=True)
        raise
    finally:
        del q.early108
        for h in hooks:h.remove()
