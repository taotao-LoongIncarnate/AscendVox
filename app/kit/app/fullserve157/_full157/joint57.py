"""Opt-in fixed-position read/write adapter. Never installed on base or direct steps.

Each captured graph has a single owner. Every layer consumes its temporary
prefixes before the next layer overwrites them on the same stream.
"""
from contextlib import contextmanager
from types import SimpleNamespace as NS
from threading import get_ident
from . import selfwrite40 as sw


def need(ok, msg):
    if not ok:
        raise ValueError("joint57: " + msg)


def simulated(stream, k, v, x, y, out_k, out_v, p):
    """CPU-only tensor reference for the pure-copy operation, not a kernel emulator."""
    need(k.device.type == "cpu" and stream is None, "CPU reference only")
    for cache, add, tmp in ((k,x,out_k), (v,y,out_v)):
        tmp[:,:,:p-1].copy_(cache[:,:,:p-1])
        tmp[:,:,p-1:p].copy_(add)
        cache[:,:,p-1:p].copy_(add)
    return out_k, out_v


def scratch(slot, hidden):
    need(type(hidden) is int and hidden > 0, "hidden width")
    return tuple(slot.pos.new_empty(260*hidden, dtype=slot.t.float16) for _ in range(2))


def address(x):
    return x.untyped_storage().data_ptr()


def _bind(slot, layer, op, p, h, d, spaces):
    k,v = layer.keys,layer.values
    def update(x,y,cache_kwargs=None):
        need(getattr(slot, "_joint57", None) is spaces and slot.live == p and
             layer.keys is k and layer.values is v, "stale binding")
        need(cache_kwargs is not None and cache_kwargs.get("cache_position") is slot.pos,
             "wrong position")
        for a in (x,y):
            need(a.shape==(1,h,1,d) and a.device==k.device and a.dtype==k.dtype and
                 a.is_contiguous() and a.storage_offset()==0, "source layout")
        # In a real graph the driver may switch to its capture stream inside
        # _record. Obtain the active stream here, never at install time.
        if k.device.type=="npu":
            active = slot.t.npu.current_stream()
            need(active == slot.stream, "unexpected capture stream")
            stream = active.npu_stream
        else:
            need(op is simulated and k.device.type == "cpu", "unknown runtime")
            stream = None
        # Bind enforces the device format, shape, non-alias and alignment contract.
        a,b = op(stream,k,v,x,y,*spaces,p)
        need(a is spaces[0] and b is spaces[1], "temporary substitution")
        return a,b
    return update


@contextmanager
def materialize(slot,p,bufs,op):
    need(getattr(slot,"_writing40",False) and not hasattr(slot,"_joint57") and
         type(p) is int and slot.live==p and 5<=p<=259, "illegal capture")
    h,d = sw._layout(slot)
    cpu = slot.pos.device.type == "cpu"
    need((cpu and op is simulated) or (slot.pos.device.type=="npu" and
         op is not simulated and (h,d)==(20,64)), "incompatible backend")
    need(len(bufs)==2 and len(set(map(address,bufs)))==2, "scratch alias")
    for a in bufs:
        need(a.is_contiguous() and a.storage_offset()==0 and a.ndim==1 and a.numel()==260*h*d and
             a.dtype==slot.t.float16 and a.device==slot.pos.device and address(a) not in slot.kv_ptrs,
             "wrong scratch")
    views=tuple(a[:p*h*d].view(1,h,p,d) for a in bufs)
    layers=slot.cache.self_attention_cache.layers
    saved=[(l,l.update) for l in layers]
    slot._joint57 = views
    try:
        for layer,_ in saved:
            layer.update=_bind(slot,layer,op,p,h,d,views)
        yield views
    finally:
        for layer,fn in saved:
            layer.update=fn
        del slot._joint57


def verify(slot, *, length=None):
    sw.verify(slot,length=length)
    cfg=slot._plan57
    need(cfg.outer is slot._record and cfg.owner==get_ident() and
         tuple(map(address,cfg.bufs))==cfg.ptr and len(set(cfg.ptr))==2 and
         not hasattr(slot,"_joint57"),"plan drift")
    if slot.kv_ptrs:
        need(not set(cfg.ptr).intersection(slot.kv_ptrs), "cache alias")
    return True


def install(slot, op):
    """Preallocate both workspaces. Caller owns same-stream serial scheduling."""
    need(not hasattr(slot,"_plan57") and not hasattr(slot,"_selfwrite40") and
         slot.b==1 and slot.length==260 and not slot.stats["prefill_calls"], "late install")
    need((slot.pos.device.type=="cpu" and op is simulated) or
         (slot.pos.device.type=="npu" and op is not simulated and slot.cross_marker.shape[-1]==1280),
         "wrong adapter")
    base=slot._record
    bufs=scratch(slot,slot.cross_marker.shape[-1])
    cfg=NS(bufs=bufs,ptr=tuple(map(address,bufs)),owner=get_ident(),op=op,outer=None)
    def record(body):
        need(cfg.owner==get_ident() and tuple(map(address,cfg.bufs))==cfg.ptr, "owner or buffer drift")
        with materialize(slot,slot.live,cfg.bufs,cfg.op):
            replay=base(body)
        def run():
            need(cfg.owner==get_ident(), "wrong owner")
            return replay()
        return run
    slot._record=record
    try:
        sw.install(slot,mode="column")
    except Exception:
        slot._record=base
        raise
    cfg.outer=slot._record
    slot._plan57=cfg
    verify(slot)
    return slot

