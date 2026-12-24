"""One optional, local FixedStep.choose replacement. No vendor imports or global hooks.
Install on a fresh B1 Bank/InspectSlot before initial prefill. Once used, keep this
slot and its immutable tables alive until all captured work has finished. Retire
the owner on failure. verify() is an explicit, untimed, synchronizing diagnostic.
"""
from types import MethodType, SimpleNamespace

def _need(ok,why):
    if not ok:
        raise ValueError('mask40: '+why)

def _fresh(slot):
    s=slot.stats
    _need(not any(s[k] for k in ('prefill_calls','captures','steps','replays'))
          and not getattr(slot,'sealed',False) and not getattr(slot,'bank',{})
          and slot.kv_ptrs is None and slot.phase=='initialized','requires unused slot')

def _plan(slot):
    e,t=slot.engine,slot.t
    _need(e.dtype==t.float16 and slot.b==1 and slot.p==4,'B1 four-token FP16 slot required')
    n=len(e.vocab)
    eos=e.eos
    _need(type(eos) is int and 0<=eos<n and n==slot.proj.out_features,'vocabulary or EOS')
    later=tuple(e.suppress)
    first=tuple(e.first)
    _need(all(type(k) is int and 0<=k<n for k in later+first),'index range')
    configured=e.gen
    global_ids=sorted(set(configured.get('suppress_tokens') or []) | set(range(eos+1,n)))
    initial_ids=sorted(set(configured.get('begin_suppress_tokens') or []) | {eos,220})
    _need(tuple(global_ids)==later and tuple(initial_ids)==first and eos not in later,'model suppression drift')
    initial=tuple(sorted(set(later+first)))
    _need(len(initial)<n,'empty allowed vocabulary')
    return n,eos,later,first,initial

def _storage(x):
    return x.untyped_storage().data_ptr()

def _address(x):
    return (id(x),_storage(x),x.data_ptr(),tuple(x.shape),x.dtype,tuple(x.stride()),x.device)

def _host(t,n,ids):
    # Fill the complete [1,V] shape once on CPU. No indexing in captured replay.
    v=t.zeros((1,n),dtype=t.bool,device='cpu')
    if ids:v[0,list(ids)]=True
    return v

def _choose(self,scores,first=False):
    state=self.mask40
    _need(type(first) is bool and scores.shape==(1,state.n) and scores.dtype==self.t.float16
          and scores.device==self.device and scores.is_contiguous() and scores.storage_offset()==0,
          'invalid projection')
    # Preserve both original aliases: InspectSlot.forward clones raw scores before
    # this call, while FixedStep.step returns the original, mutated projection.
    scores.masked_fill_(state.first if first else state.later, float("-inf"))
    next_id = self.t.where(self.done, self.eos, scores.argmax(1))
    self.done.logical_or_(next_id == self.eos)
    self.input.copy_(next_id[:, None])
    return next_id

def install(slot, *, enabled=False):
    """Off unless explicitly enabled. No prefill, inference or graph creation."""
    _need(type(enabled) is bool,'boolean opt-in')
    if not enabled:return
    _fresh(slot)
    _need(not hasattr(slot,'mask40') and 'choose' not in vars(slot),'already patched')
    cfg=_plan(slot)
    n,eos,later,first,initial=cfg
    a,b=(_host(slot.t,n,ids).to(slot.device) for ids in (later,initial))
    _need(_storage(a)!=_storage(b),'aliased masks')
    state=SimpleNamespace(n=n,config=cfg,later=a,first=b,layout=(_address(a),_address(b)))
    # A fresh slot owns these buffers. They are not shared among models/streams.
    slot.mask40=state
    try:
        slot.choose=MethodType(_choose,slot)
    except Exception:
        del slot.mask40
        raise

def tables(slot):
    """The two tensors are read-only, in later/initial order."""
    state=slot.mask40
    return state.later,state.first

def verify(slot,*extra):
    """Outside capture/timing only. Optional extras are distinct raw/post tensors.
    Does not copy into an accelerator tensor or modify model state.
    """
    state=getattr(slot,'mask40',None)
    _need(state is not None and getattr(slot.choose,'__func__',None) is _choose and
          getattr(slot.choose,'__self__',None) is slot,'not installed')
    cfg=_plan(slot)
    _need(cfg==state.config and state.n==cfg[0],'different model masks')
    n,eos,later,first,initial=cfg
    t=slot.t
    a,b=tables(slot)
    _need((_address(a),_address(b))==state.layout,'mask address/layout changed')
    for x,ids in ((a,later),(b,initial)):
        _need(x.dtype==t.bool and x.device==slot.device and x.is_contiguous() and tuple(x.shape)==(1,n)
              and t.equal(x.detach().cpu(),_host(t,n,ids)),'mask contents')
    for x,ids in ((slot.suppress,later),(slot.first,first)):
        _need(x.dtype==t.long and x.device==slot.device and tuple(x.detach().cpu().tolist())==ids,'original indices')
    _need(slot.eos.dtype==t.long and slot.eos.device==slot.device and slot.eos.item()==eos,'EOS')
    xs=[getattr(slot,k) for k in ('input','pos','tokens','done','eos','suppress','first','prefix_pos',
                                 'mask','prefix_mask','cross_marker')]
    for branch in (slot.cache.self_attention_cache,slot.cache.cross_attention_cache):
        for layer in branch.layers:
            xs.extend(x for x in (layer.keys,layer.values) if x is not None)
    reserved={_storage(v) for v in xs}
    for v in (a,b,*extra):
        _need(v.device==slot.device and _storage(v) not in reserved,'state/table/projection alias')
        reserved.add(_storage(v))
    for v in extra:
        _need(v.dtype==t.float16 and tuple(v.shape)==(1,n) and v.is_contiguous(),'output shape')
    return dict(vocab=n,later=len(later),first_union=len(initial),bool_bytes=a.numel()+b.numel(),
                projection_checks=len(extra),intact=True)

def uninstall(slot):
    """Undo a never-used installation only. Never toggle an already prepared slot."""
    _fresh(slot)
    _need(hasattr(slot,'mask40') and getattr(slot.choose,'__func__',None) is _choose,'not installed')
    del slot.choose
    del slot.mask40
