"""Capture-only replacement. Same pre-norm layer sequence; only the first norm stands alone."""
from contextlib import contextmanager
from pathlib import Path
import ctypes as ct,hashlib,json,threading

def need(ok,why):
    if not ok:raise RuntimeError('N249 '+why)

class Residual:
    def __init__(self,t,ops,decoder,root):
        self.t,self.ops,self.decoder=t,ops,decoder
        gate=json.loads((root/'gate.json').read_bytes())
        so=root/'build/rn249.so'
        receipt=json.loads((root/'build/receipt.json').read_bytes())
        need(gate['status']=='PASS' and gate['build_admitted'] and gate['job']==receipt['job']=='N249-A2-01'
             and gate['facts']['rn249.so']==receipt['library_sha256']==hashlib.sha256(so.read_bytes()).hexdigest(),'gate')
        self.lib=ct.CDLL(str(so.resolve()))
        self.op=self.lib.rn249_launch
        self.op.argtypes=[ct.c_void_p]*6+[ct.c_int];self.op.restype=ct.c_int
        self.norms=[m for l in decoder.layers for m in (l.self_attn_layer_norm,l.encoder_attn_layer_norm,
                     l.final_layer_norm)]+[decoder.layer_norm]
        need(len(self.norms)==97 and all(not m.training and m.eps==1e-5 and tuple(m.normalized_shape)==(1280,)
            and m.weight.dtype==m.bias.dtype==t.float16 for m in self.norms),'decoder geometry')
        self.affine=[t.stack((m.weight,m.bias))for m in self.norms[1:]]
        self.owner=threading.get_ident()
        self.calls=0
    def __call__(self,x,z,idx):
        t=self.t
        b=x.shape[0];w=self.affine[idx]
        need(t.is_inference_mode_enabled()and self.owner==threading.get_ident()and 1<=b<=5 and 0<=idx<96,'capture')
        r=t.empty_like(x);h=t.empty_like(x)
        for a in (x,z,w,r,h):
            need(a.shape==((2,1280)if a is w else (b,1,1280))and a.dtype==t.float16 and
                 a.device==x.device and a.device.type=='npu' and a.is_contiguous()and
                 int(self.ops.get_npu_format(a))in(0,2)and a.untyped_storage().nbytes()>=
                 (a.storage_offset()+a.numel())*2,'operand')
        need(self.op(t.npu.current_stream().npu_stream,x.data_ptr(),z.data_ptr(),w.data_ptr(),r.data_ptr(),
                     h.data_ptr(),b)==0,'submit')
        self.calls+=1
        return r,h

def first249(x,m,width):
    if width>=3:return m(x)
    from ln206 import abi
    return abi.layer_norm(x,m.weight,m.bias,m.eps)

@contextmanager
def single_scope(decoder,fuse,first=first249,repeats=4):
    """Only for one step with a cross-attention cache already initialized. Leave self/cross bindings intact."""
    pending=[];attached=[];calls=[]
    def patch(m,fn):
        need('forward'not in vars(m)and not m.training,'busy module')
        m.forward=fn
        attached.append(m)
    def layer(l,i):
        def call(hidden_states,attention_mask=None,encoder_hidden_states=None,encoder_attention_mask=None,
                 layer_head_mask=None,cross_attn_layer_head_mask=None,past_key_values=None,
                 output_attentions=False,use_cache=True,cache_position=None,**kwargs):
            x=hidden_states
            need(not kwargs and not output_attentions and layer_head_mask is None and
                cross_attn_layer_head_mask is None and encoder_hidden_states is not None
                and x.shape[:2]==(1,1)and i==len(calls)%len(decoder.layers),'decoder call')
            calls.append(i)
            if i==0:
                need(not pending,'stale')
                h=first(x,l.self_attn_layer_norm,1)
            else:
                old,h=pending.pop()
                need(old is x,'layer handoff')
            a=l.self_attn(hidden_states=h,past_key_values=past_key_values,attention_mask=attention_mask,
                  layer_head_mask=layer_head_mask,output_attentions=output_attentions,cache_position=cache_position)[0]
            x,h=fuse(x,a,3*i)
            a=l.encoder_attn(hidden_states=h,key_value_states=encoder_hidden_states,
                  attention_mask=encoder_attention_mask,layer_head_mask=cross_attn_layer_head_mask,
                  past_key_values=past_key_values,output_attentions=output_attentions)[0]
            x,h=fuse(x,a,3*i+1)
            x,h=fuse(x,l.fc2(l.activation_fn(l.fc1(h))),3*i+2)
            pending.append((x,h))
            return (x,)
        return call
    def finish(x):
        r,h=pending.pop()
        need(r is x,'final handoff')
        return h
    try:
        for i,l in enumerate(decoder.layers):patch(l,layer(l,i))
        patch(decoder.layer_norm,finish)
        yield
        need(not pending and calls==list(range(len(decoder.layers)))*repeats,'coverage')
    finally:
        for q in reversed(attached):del q.forward

@contextmanager
def observe(dec):
    """Recorded forward operands are references to this graph's persistent values, retained across replays."""
    norms=[];branches=[];hooks=[]
    def watch_norm(m,args,value):norms.append((args[0],value))
    def watch_add(m,args,value):branches.append(value)
    try:
        for l in dec.layers:
            for m in (l.self_attn_layer_norm,l.encoder_attn_layer_norm,l.final_layer_norm):
                hooks.append(m.register_forward_hook(watch_norm))
            for m in (l.self_attn.out_proj,l.encoder_attn.out_proj,l.fc2):
                hooks.append(m.register_forward_hook(watch_add))
        hooks.append(dec.layer_norm.register_forward_hook(watch_norm))
        yield norms,branches
    finally:
        for h in hooks:h.remove()
