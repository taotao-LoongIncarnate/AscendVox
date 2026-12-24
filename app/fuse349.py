def expect(t,q,k,v):
    h=lambda z:z.view(1,4,20,64).transpose(1,2).float()
    mask=t.full((4,4),-65504.,dtype=t.float32).triu_(1)
    logits=(h(q)@h(k).transpose(-1,-2)).half().float()+mask
    scores=logits.softmax(-1).half().float()
    return (scores@h(v)).half().transpose(1,2).reshape(1,4,1280)

def probe(t,op,dev):
    gen=t.Generator().manual_seed(329)
    roots=[t.full((5,20,260,64),-17.5,device=dev,dtype=t.half) for _ in range(2)]
    report=[]
    for i in range(5):
        page=NS(keys=roots[0][i:i+1],values=roots[1][i:i+1])
        q,k,v=[(t.randn((1,4,1280),generator=gen)*f).half() for f in (.125,1.,1.)]
        def call(a,b,c):
            for z in roots:z.fill_(-17.5)
            out=op(*(x.to(dev) for x in (a,b,c)),page,i).cpu()
            for y,z in zip((b,c),roots,strict=True):
                u=z.cpu()
                view=y.view(4,20,64).transpose(0,1)
                need(t.equal(u[i,:,:4].view(t.int16),view.view(t.int16)) and
                     not u[i,:,4:].view(t.int16).any().item() and
                     (u[:i]==-17.5).all().item() and (u[i+1:]==-17.5).all().item(),'KV bounds or bytes')
            return out
        ref=expect(t,q,k,v)
        a=call(q,k,v)
        delta=(a.float()-ref.float()).abs()
        need(t.isfinite(a).all() and delta.max().item()<.01 and t.equal(a[:,0],v[:,0]),'attention scale or first value')
        for n in range(1,4):
            pieces=[x.clone() for x in (q,k,v)]
            for x in pieces:x[:,n:]*=-2
            b=call(*pieces)
            need(t.equal(a[:,:n].view(t.int16),b[:,:n].view(t.int16)) and not t.equal(a[:,n:],b[:,n:]),'future leakage')
        sign=v.clone()
        sign.zero_()
        for j in range(4):sign[:,j].fill_(2*j+1)
        z=call(q*0,k,sign)
        need((z.float()-t.arange(1,5).view(1,4,1)).abs().max().item()<.002,'uniform mean')
        report.append(dict(row=i,max=delta.max().item(),different=int((delta!=0).sum())))
    return report

"""Full 4-position prompt using the active decoder's FP16 weights, mask and FP16 cross pages."""
import ctypes as ct
from types import FunctionType,SimpleNamespace
NS=SimpleNamespace
def need(ok,msg):
    if not ok:raise RuntimeError('I349 '+msg)
class Head:
    def __init__(self,t,ops,lib):
        self.t,self.ops=t,ops
        self.lib=ct.CDLL(str(lib.resolve(strict=True)))
        self.packed=self.lib.packed349_launch
        self.read=self.lib.cross349_launch
        for fn in (self.packed,self.read):
            fn.argtypes=[ct.c_void_p]*5
            fn.restype=ct.c_int
        self.count=self.reads=0
    def call(self,fn,z,y,page,n,row):
        a=[z,y,page.keys,page.values]
        ptr=[x.data_ptr()for x in a]
        need(0<=row<5 and y.shape==(4,1,1280)and z.shape==(4,1,3840 if n==260 else 1280),'query')
        for p,x in enumerate(a):
            need(x.device.type=='npu'and x.device==z.device and x.is_contiguous()and
                x.dtype==self.t.half and int(self.ops.get_npu_format(x)) in (0,2)and
                x.storage_offset()==(0 if p<2 else row*20*n*64)and
                (p<2 or x.shape==(1,20,n,64))and x.data_ptr()%32==0 and
                x.untyped_storage().nbytes()>=(x.storage_offset()+x.numel())*2,'address '+str(p))
        need(len(set(ptr))==4,'aliases')
        if n==260:args=ptr
        else:args=ptr[:1]+ptr[2:]+ptr[1:2]
        need(not fn(self.t.npu.current_stream().npu_stream,*args),'launch')
        return y
    def self4(self,qkv,page,row):
        y=qkv.new_empty((4,1,1280))
        self.count+=1
        return self.call(self.packed,qkv,y,page,260,row)
    def cross4(self,q,page,row):
        self.reads+=1
        return self.call(self.read,q,self.t.empty_like(q),page,1500,row)
    def __call__(self,q,k,v,page,row):
        # I329's probes already scale q by 1/sqrt(64).
        z=self.t.cat((q*8.,k,v),-1)
        return self.self4(z.view(4,1,3840),page,row).view(1,4,1280)

def body(s,h,ids,producer,writer,p4,first249,*,prepared=None):
    t=writer.t
    need(s.live==4 and s.recording and ids.shape==(1,4)and not s.decoder.training and
        s.length==260 and len(s.decoder.layers)==32,'model')
    p4.reset(s)
    s.done.zero_()
    s.pos.fill_(4)
    producer.run(h,'O')
    slot=s.t208_row
    d=s.decoder
    if prepared is None:
        bank,rn,fc=s.dynamic.op.bank,s.dynamic.fuse249,s.dynamic.fc293
    else:
        bank,rn,fc=prepared
    x=(d.embed_tokens(ids)+t.nn.functional.embedding(s.prefix_pos,d.embed_positions.weight)).view(4,1,1280)
    z=first249(x,d.layers[0].self_attn_layer_norm,4)
    caches=p4.layers(s)
    crosses=p4.layers(s,True)
    for i,l in enumerate(d.layers):
        s.cache.is_updated[i]=True
        v=writer.self4(bank.apply(i,0,z),caches[i],slot)
        x,z=rn(x,bank.apply(i,1,v),3*i)
        q=bank.apply(i,2,z)*l.encoder_attn.scaling
        c=writer.cross4(q,crosses[i],slot)
        x,z=rn(x,bank.apply(i,3,c),3*i+1)
        a=l.activation_fn(bank.apply(i,4,z))
        x,z=rn(x,fc.project(a,i,4),3*i+2)
    need(p4.valid(s),'flags')
    scores=s.proj(z[-1])
    raw=scores.detach().clone()
    s.tokens[3].copy_(s.choose(scores,first=True))
    return scores,raw

def capture(d,s,h,pp,writer,ops,*,prepared=None):
    from fusion249 import first249
    from _full157 import bridge126 as p4
    key='bank'+('254'if hasattr(s,'prefix254')else'241')
    if key=='bank254':from producer254 import Producer
    else:from producer241 import Producer
    if prepared is not None:
        source=s.source451
    else:
        old=s.prefix254['O']if key=='bank254'else s.prefix241['O']
        source=getattr(old,key)
    gen=Producer(source,s)
    def wrap(slot,x,tokens):return body(slot,x,tokens,gen,writer,p4,first249,prepared=prepared)
    raw=d.Prefix.__init__
    init=FunctionType(raw.__code__,dict(raw.__globals__,p4=SimpleNamespace(body=wrap)),raw.__name__,raw.__defaults__,raw.__closure__)
    class Prompt(d.Prefix):__init__=init
    prior=writer.count,writer.reads
    g=Prompt(s,h,pp)
    need(gen.calls==4 and writer.count-prior[0]==writer.reads-prior[1]==128,'coverage')
    setattr(g,key,source)
    g.writer349=writer
    g.calls349=writer.count-prior[0]
    g.origin349=gen
    return g

