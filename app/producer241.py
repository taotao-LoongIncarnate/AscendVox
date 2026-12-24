"""Single full-window prefix. Explicit opt-in, setup outside a live owner."""
from contextlib import contextmanager
import ctypes as ct
import torch as t

def need(x,reason):
    if not x:raise ValueError(reason)

def pack_x(x,arm):
    need(arm in ('N','O') and x.shape==(1,1500,1280) and x.dtype==t.half and x.is_contiguous(),'hidden shape')
    m,k=128,128
    n=(1500+m-1)//m
    # Pad only the unreachable suffix of the final tile. No extra entries are written to KV.
    src=t.nn.functional.pad(x,(0,0,0,n*m-1500))
    return src.view(n,m//16,16,1280//k,k//16,16).permute(0,3,1,4,2,5).contiguous()

def pack_w(w):
    need(w.shape==(1280,1280) and w.dtype==t.half,'projection shape')
    return w.reshape(10,128,80,16).transpose(1,2).contiguous()

class Bank:
    """One immutable parameter bank, shared by all rows using the very same model."""
    def __init__(self,s,path):
        import torch_npu
        self.fmt=torch_npu.get_npu_format
        self.lib=ct.CDLL(str(path))
        self.launch=self.lib.p241_launch
        self.launch.argtypes=[ct.c_void_p]*7+[ct.c_int]
        self.launch.restype=ct.c_int
        self.decoder=s.decoder
        self.mods=[l.encoder_attn for l in s.decoder.layers]
        self.device=s.device
        need(not s.decoder.training and t.is_inference_mode_enabled() and len(self.mods)==32,'target')
        self.params=[]
        for i,m in enumerate(self.mods):
            need(m.layer_idx==i and (m.num_heads,m.head_dim)==(20,64) and m.k_proj.bias is None
                 and m.v_proj.bias is not None and m.v_proj.bias.shape==(1280,)
                 and m.v_proj.bias.dtype==t.half,'K/V contract')
            self.params.append((pack_w(m.k_proj.weight),pack_w(m.v_proj.weight),m.v_proj.bias.float().contiguous()))
        need(all(self.valid(x) and not x.storage_offset() for row in self.params for x in row),'weight format')
        self.bytes=sum(q.numel()*q.element_size() for row in self.params for q in row)
        self.ptrs=tuple(tuple(x.data_ptr() for x in row)for row in self.params)
        need(len(set(p for row in self.ptrs for p in row))==96,'weights alias')
    def valid(self,x):
        return x.device==self.device and x.device.type=='npu' and x.is_contiguous() and x.data_ptr()%32==0 and int(self.fmt(x))in (0,2)

class Producer:
    def __init__(self,bank,s):
        import _body174 as d
        need(s.sealed and s.b==1 and s.p==4 and s.length==260 and s.decoder is bank.decoder
             and s.device==bank.device and s.kv_ptrs==s.addresses() and not s.recording,'fixed slot')
        self.bank,self.s=bank,s
        self.dst=d.p4.layers(s,True)
        self.out=[]
        for row in self.dst:
            for x in (row.keys,row.values):
                need(x.shape==(1,20,1500,64) and x.dtype==t.half and bank.valid(x) and
                     x.storage_offset()==s.t208_row*20*1500*64,'output layout')
            self.out.append((row.keys.data_ptr(),row.values.data_ptr()))
        need(len(self.out)==32 and len(set(p for r in self.out for p in r))==64,'KV alias')
        self.calls=0

    def run(self,h,arm):
        need(h.shape==(1,1500,1280) and h.dtype==t.half and self.bank.valid(h)
             and self.s.addresses()==self.s.kv_ptrs,'capture address')
        if arm in ('T','R'):
            for m,l in zip(self.bank.mods,self.dst,strict=True):
                k=m.k_proj(h);v=m.v_proj(h)
                l.keys.copy_(k.view(1,1500,20,64).transpose(1,2))
                l.values.copy_(v.view(1,1500,20,64).transpose(1,2))
        else:
            x=pack_x(h,arm)
            need(self.bank.valid(x) and x.storage_offset()==0,'blocked input')
            stream=self.s.engine.acc.current_stream().npu_stream
            for wb,kv in zip(self.bank.ptrs,self.out,strict=True):
                need(self.bank.launch(stream,x.data_ptr(),*wb,*kv,int(arm=='O'))==0,'P241 enqueue')
        self.calls+=1

    @contextmanager
    def capture(self,arm):
        import _body174 as d
        s=self.s
        first=self.calls
        log=[]
        def stage(mod,args,kw):
            need(s.live==4 and s.recording and mod is self.bank.decoder and kw['past_key_values'] is s.cache and
                 kw['input_ids'].shape==(1,4) and kw['cache_position'] is s.prefix_pos and
                 all(s.cache.is_updated.get(i) is False for i in range(32)),'P4 context')
            self.run(kw['encoder_hidden_states'],arm)
            for i in range(32):s.cache.is_updated[i]=True
        def read(mod,args,kw):
            i=len(log)%32
            need(mod is self.bank.mods[i] and kw['past_key_values'] is s.cache and
                 s.cache.is_updated[i] is True and kw['key_value_states'].shape==(1,1500,1280),'cross consumer')
            log.append(i)
        def forbidden(*a,**kw):
            raise RuntimeError('duplicate cross projection or update')
        hooks=[];changed=[]
        try:
            need(arm in ('O','N'),'single custom path only')
            hooks.append(s.decoder.register_forward_pre_hook(stage,with_kwargs=True))
            for m,l in zip(self.bank.mods,self.dst,strict=True):
                hooks.append(m.register_forward_pre_hook(read,with_kwargs=True))
                for proj in (m.k_proj,m.v_proj):hooks.append(proj.register_forward_pre_hook(forbidden))
                need('update'not in vars(l),'concurrent writer')
                l.update=forbidden
                changed.append(l)
            yield
        finally:
            for l in changed:del l.update
            for hook in reversed(hooks):hook.remove()
        need(self.calls-first==4 and log==list(range(32))*4 and s.kv_ptrs==s.addresses(),'coverage')
