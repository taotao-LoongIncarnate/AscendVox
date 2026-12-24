"""One-time decoder capture. Build op206/build206.py first, then load once per owner process.
Never enter during P4, forward requests, parallel startup or replays.
"""
from contextlib import contextmanager
from threading import get_ident
from types import MethodType
from op206 import normabi206 as abi

load=abi.load

def need(ok,why):
    if not ok:raise ValueError('LN206 '+why)

def direct(decoder,rows,stream):
    """Use only around projection185.PackedGraph or pair203.Pair.capture (3 warm + capture)."""
    need(abi._loaded is not None,'load before capture')
    return _scope(decoder,rows,stream,abi.layer_norm,4)

@contextmanager
def _scope(decoder,rows,stream,op,repeats,*,host=False):
    import torch as t
    owner=get_ident()
    layers=tuple(m for l in decoder.layers for m in (
        l.self_attn_layer_norm,l.encoder_attn_layer_norm,l.final_layer_norm))+(decoder.layer_norm,)
    width=decoder.layer_norm.normalized_shape[0]
    need(t.is_inference_mode_enabled() and not decoder.training and not decoder.gradient_checkpointing
         and type(rows) is int and rows in (1,2) and len(set(layers))==len(layers),'decoder')
    need((host and stream is None and layers[0].weight.device.type=='cpu') or
         (not host and stream is not None and len(layers)==97 and width==1280 and
          layers[0].weight.device.type=='npu'),'geometry')
    need(all(type(m) is t.nn.LayerNorm and m.normalized_shape==(width,) and m.elementwise_affine
             and m.eps==1e-5 and m.bias is not None and not m.training and 'forward' not in vars(m)
             for m in layers),'LN signature')
    seen={'calls':0,'rows':rows}
    def apply(m,x):
        need(get_ident()==owner and m is layers[seen['calls']%len(layers)] and
             (host or t.npu.current_stream()==stream) and x.shape==(rows,1,width)
             and x.dtype==t.float16,'order/stream or non-incremental call')
        y=op(x,m.weight,m.bias,m.eps)
        seen['calls']+=1
        return y
    installed=[]
    try:
        for m in layers:
            m.forward=MethodType(apply,m)
            installed.append(m)
        yield seen
        need(seen['calls']==repeats*len(layers),'missing captures')
    finally:
        for m in reversed(installed):del m.forward
