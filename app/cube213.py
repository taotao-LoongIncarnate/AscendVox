"""Optional single/dual/triple-row capture injection. Keep I208 state, attention and FC2."""
from contextlib import contextmanager
from types import FunctionType,SimpleNamespace
from pathlib import Path
import torch as t
import _body174 as d
from stripe208 import Bank,check,native,WIDTH,bind

class Five(Bank):
    def apply(self,i,j,x):
        if x.shape==(1,1,1280):return super().apply(i,j,x)
        w,b=self.weights[i][j]
        m,n=x.shape[0],WIDTH[j]
        check(m in (2,3,4,5) and x.shape==(m,1,1280)and j<5 and w.shape[1]*16==1280 and
              x.dtype==t.half and x.device==w.device==b.device and native(self.fmt,x),'projection rows')
        y=x.new_empty((m,1,n))
        check(native(self.fmt,y)and not y.storage_offset() and y.data_ptr()!=x.data_ptr(),'destination')
        check(not self.kernel(self.acc.current_stream().npu_stream,x.data_ptr(),w.data_ptr(),b.data_ptr(),
                              None,y.data_ptr(),m,1280,n,0),'cube19 dispatch')
        return y
def prepare(slot,params,lib):
    """Build exactly once, under inference mode. All rows share immutable model and parameter storage."""
    check(Path(lib).name=='libcube19.so' and len(params)==len(slot.decoder.layers)==32,'unsupported')
    x=Five(slot,SimpleNamespace(params=params),lib)
    x.decoder,x.params=slot.decoder,params
    slot.engine.sync()
    check(x.bytes==1050214400,'packed size')
    return x

class RowGraph:
    __init__=FunctionType(d.Dynamic.__init__.__code__,dict(vars(d),patch=bind))
def row_graph(slot,row,bank):
    """Pass a fresh pair203.Row within the usual cross.select context."""
    check(bank.params is row.params and slot.decoder is bank.decoder and row.slot is slot,'row binding')
    row.bank=bank
    return RowGraph(slot,row)

@contextmanager
def direct(group,bank):
    """Wrap exactly one group.capture() during setup, before publishing any graph to the relay."""
    check('step'not in vars(group)and not hasattr(group,'graph')and group.decoder is bank.decoder
          and group.params is bank.params and len(group.ids)in (2,3,4,5),'group binding')
    ids=group.ids;stream=group.ss[0].stream
    width=len(ids)
    index={id(w):i for i,(w,b) in enumerate(group.params)}
    check(len(index)==len(bank.weights),'parameter identity')
    order=[];saved=[]
    def project(i,j,x):
        check(x.shape==(width,1,1280) and bank.acc.current_stream()==stream,'capture stream or rows')
        order.append((i,j))
        return bank.apply(i,j,x)
    def qkv(x,w,b):
        i=index[id(w)]
        check(b is bank.params[i][1],'bias binding')
        return project(i,0,x)
    def one(i,j):
        return lambda x:project(i,j,x)
    orig=type(group).step
    check('linear' in orig.__code__.co_names,'unknown cohort QKV call')
    local=FunctionType(orig.__code__,dict(orig.__globals__,linear=qkv),orig.__name__,orig.__defaults__,orig.__closure__)
    group.step=local.__get__(group,type(group))
    try:
        for i,l in enumerate(group.decoder.layers):
            for j,mod in enumerate((l.self_attn.out_proj,l.encoder_attn.q_proj,l.encoder_attn.out_proj,l.fc1),1):
                check('forward'not in vars(mod),'projection already bound')
                mod.forward=one(i,j);saved.append(mod)
        yield
        check(group.ids==ids and hasattr(group,'replay')and
              order==[(i,j)for i in range(len(bank.weights))for j in range(5)]*4,'capture coverage')
        group.cube_bank=bank
        group.cube_calls=len(order)
    finally:
        for mod in reversed(saved):del mod.forward
        del group.step

