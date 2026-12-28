"""B100 cross-attention prefill, for the R7 alias implementation.

    import prefill_opt, pipeline8
    pipeline8.arm(prefill_opt)
    prefill_opt.arm('alias')

PREF8=off (default): leave prefill_opt unchanged.
PREF8=pipe: run the two-stream KV producer outside NPUGraph, replay the
            ordinary four-token prefix graph using fixed cache addresses.
PREF8=graph: capture both producer streams in the original prefix graph.
             Requires device support for joined multi-stream capture.

No changes to prompt attention, increments, EOS, retry, or decoder layout.
Uses the reference, first-token logic, and full 133 checks in prefill_opt.
"""
import hashlib
import os
from pathlib import Path


def bind(slot, cross, k, v, i):
    cross.keys, cross.values = k, v
    cross.max_batch_size = slot.b
    cross.num_heads, cross.head_dim = slot.heads, slot.width
    cross.dtype, cross.device = k.dtype, k.device
    cross.is_initialized = True
    slot.cache.is_updated[i] = True


def prepare(slot, hs, fixed):
    b, s, d = hs.shape
    assert b == slot.b == 100 and s in (900,1500) and d == slot.heads*slot.width
    assert hs.is_contiguous() and len(slot.slots) == 32
    acc = slot.engine.acc
    slot.pf8_aux = acc.Stream()
    # Separate events prevent re-recording a wait that is still pending
    # elsewhere in this graph. Warmup completes before graph capture.
    slot.pf8_edges = [(acc.Event(),acc.Event()) for _ in range(2*len(slot.slots))]
    if fixed:
        shape = (b,slot.heads,s,slot.width)
        for i,(_,_,cross) in enumerate(slot.slots):
            assert cross.max_cache_len == s
            bind(slot,cross,hs.new_empty(shape),hs.new_empty(shape),i)


def produce(slot, hs, fixed):
    """At most two raw projections in flight, on the owning compute stream.

    The main stream issues projection i+1 before waiting for the transpose
    of i. Retain the previous source until its wait is queued. Thus the
    main-stream allocator can only recycle it after its final auxiliary read.
    """
    acc = slot.engine.acc
    main, aux = acc.current_stream(), slot.pf8_aux
    b,s,_ = hs.shape
    prior = None
    for i,(layer,_,cross) in enumerate(slot.slots):
        op = layer.encoder_attn
        outputs = []
        for j,proj in enumerate((op.k_proj,op.v_proj)):
            source = proj(hs)
            ready,done = slot.pf8_edges[2*i+j]
            ready.record(main)
            with acc.stream(aux):
                aux.wait_event(ready)
                x = source.view(b,s,slot.heads,slot.width).transpose(1,2)
                if fixed:
                    dst = cross.keys if j == 0 else cross.values
                    dst.copy_(x)
                else:
                    dst = x.contiguous()
                done.record(aux)
            if prior is not None:
                main.wait_event(prior[1])
            prior = source,done
            outputs.append(dst)
        if not fixed:
            bind(slot,cross,*outputs,i)
    main.wait_event(prior[1])


def prompt(pf,slot):
    slot.pos.fill_(slot.p)
    logits = slot.forward(slot.pids,slot.penc,slot.prefix_pos,slot.prefix_mask)
    return pf.initial(slot,logits)


class Replay:
    """The same replay entry is used in validation, warmup and measurement."""
    def __init__(self,slot,graph):
        self.slot = slot
        self.graph = graph

    def replay(self):
        produce(self.slot,self.slot.penc,True)
        self.graph.replay()


def split_setup(pf,slot,hs,ids,mode):
    # Mirrors the R7 setup sequence, retaining the preallocated output banks
    # across capture. The graph itself contains only the four-token prompt.
    assert slot.graph is None and not getattr(slot,'children',{})
    acc = slot.engine.acc
    slot.penc = hs.contiguous().clone()
    slot.pids = ids.to(slot.device)
    slot._initial_deny = pf.mask(slot)
    slot.pstream = acc.Stream()
    slot.pstream.wait_stream(acc.current_stream())
    with acc.stream(slot.pstream):
        expected = pf.reference(slot)
        prefix = [tuple(x[:,:,:slot.p].clone() for x in (ss.keys,ss.values))
                  for _,ss,_ in slot.slots]
        pf.release(slot)
        prepare(slot,slot.penc,True)
        produce(slot,slot.penc,True)
        prompt(pf,slot)
    acc.current_stream().wait_stream(slot.pstream)
    slot.engine.sync()
    graph = acc.NPUGraph()
    with acc.graph(graph,stream=slot.pstream):
        slot.pscores = prompt(pf,slot)
    slot.engine.sync()
    slot.pg = Replay(slot,graph)
    slot.kv_ptrs = slot.addresses()
    pf.check(len(set(slot.kv_ptrs)) == 4*len(slot.slots),'KV pointers overlap')
    for _,ss,cross in slot.slots:
        for x in (ss.keys,ss.values):
            x[:,:,:slot.p].fill_(float('nan'))
        for x in (cross.keys,cross.values):
            x.fill_(float('nan'))
    slot.pg.replay()
    checks = pf.validate(slot,expected,prefix)
    pf.check(checks == 133,'R7 prefill validation count')
    slot.stats.update(prefix_captures=1,prefix_replays=0,prefill_variant=mode,
                      prefill_checks=checks,prefill_validation_replays=1,
                      prefill_copy_avoided_bytes_per_call=2*slot.penc.numel()*
                      slot.penc.element_size()*len(slot.slots))


def arm(pf):
    mode = os.getenv('PREF8','off')
    if mode == 'off':
        return
    if mode not in ('pipe','graph') or hasattr(pf,'_pipeline8'):
        raise ValueError('PREF8 requires a fresh process and off, pipe or graph')
    meta = dict(mode=mode,batch=100,planes=64,layout='BNSD',raw_buffers=2,
                sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    pf._pipeline8 = meta
    old_setup = pf.setup
    old_projections = pf.projections

    def projections(slot,hs,bank):
        if slot.b != 100:
            return old_projections(slot,hs,bank)
        assert bank is None
        if not hasattr(slot,'pf8_aux'):
            prepare(slot,hs,False)
        produce(slot,hs,False)

    def setup(slot,hs,ids,bank,variant):
        slot.engine.host['pipeline8'] = meta
        slot.engine.args.pipeline8 = meta
        if slot.b != 100:
            return old_setup(slot,hs,ids,bank,variant)
        assert variant == 'alias' and bank is None and slot.p == 4
        if mode == 'pipe':
            split_setup(pf,slot,hs,ids,variant)
        else:
            old_setup(slot,hs,ids,bank,variant)
        pf.check(slot.stats['prefill_checks'] == 133,'B100 prefill checks failed')
        slot.stats['pipeline8'] = mode
        print('PREF8 verified',mode,'frames',hs.shape[1],flush=True)

    if mode == 'graph':
        pf.projections = projections
    pf.setup = setup
    print('PREF8',meta,flush=True)
    return meta
