"""Startup and drain checks embedded in the C256 transport, never on the hot path."""


def c256_guards(front):
    """Each graph has both a private score and probability ring with red zones."""
    ops = [*front.ctrl.keep778.values(),*front.fold802.ops.values()]
    ranges = []
    for op in ops:
        if op.s!=256 or op.mode!=3 or op.entries!=20*3*128*256 or not op.guarded():
            raise RuntimeError("C256 scratch geometry or guard")
        for buf in (op.score,op.prob):
            start = buf.data_ptr()
            if start%32 or buf.numel()!=op.entries or buf.element_size()!=2:
                raise RuntimeError("C256 scratch alignment")
            ranges.append((start,start+2*op.entries))
    ranges.sort()
    if len(ops)!=24 or any(a[1]>b[0] for a,b in zip(ranges,ranges[1:])):
        raise RuntimeError("C256 scratch alias")
    return len(ops)


def c256_probe(engine, front):
    """Compare all 20 heads at tile edges with explicit CPU FP32 attention.

    The dual PSE table contains both orders of one- and two-second previews,
    then unsegmented inputs. Fresh synthetic tensors and output buffers avoid
    replaying or changing a request. Restore the pinned graph's bias in place.
    """
    import numpy as np
    import sawrapper

    b,s,d = 6,256,1280
    rows = [0,63,64,127,128,191,192,255]
    gen = np.random.default_rng(256)
    q,k,v = [(gen.standard_normal((b,s,d),dtype=np.float32)*.5).astype(np.float16) for _ in range(3)]
    def device(x):
        return engine.torch.from_numpy(np.ascontiguousarray(x)).to(engine.device)
    def heads(x):
        return x.reshape(b,-1,20,64).transpose(0,2,1,3)
    def compare(name, actual, scores):
        prob = np.exp(scores-scores.max(axis=-1,keepdims=True))
        weights = prob/prob.sum(axis=-1,keepdims=True)
        expected = np.einsum("bhij,bhjk->bhik",weights,value)
        error = actual.astype(np.float32)-expected
        rms = float(np.sqrt((error**2).sum()/max(float((expected**2).sum()),1.e-16)))
        peak = float(np.abs(error).max())
        if not (actual.shape==expected.shape and 0<=rms<.01 and 0<=peak<.04):
            raise RuntimeError(("C256 attention reference",name,rms,peak))
        result[name] = dict(relative_rms=rms,max_abs=peak)

    result = {}
    a,w,y = [device(x) for x in (q,k,v)]
    scaled = np.einsum("bhik,bhjk->bhij",heads(q)[:,:,rows].astype(np.float32),
                       heads(k).astype(np.float32))*.125
    value = heads(v).astype(np.float32)
    native = front.enc.mass8[b]
    plain = front.ctrl.keep778[front.key(b)]
    packed = front.fold802.ops[b]
    prior = native.bias.cpu().numpy().astype(np.float32)*.125
    for name,op in (("fa",native),("d778P256",plain)):
        output = heads(op(a,w,y).cpu().numpy())[:,:,rows]
        compare(name,output,scaled+prior)

    samples = [16000,32000,32000,16000,64000,64000,64000,64000]
    idx = np.empty((2,len(samples),s),dtype=np.int64)
    bias = np.empty((b,2,s),dtype=np.float16)
    actual = front.fold802.layout.fill(samples,[(0,1),(2,3)],idx[0],idx[1],bias)
    if actual!=b or tuple(packed.bias.shape)!=(b,2,s):
        raise RuntimeError("C256 dual PSE geometry")
    saved = packed.bias.clone()
    try:
        packed.bias.copy_(engine.torch.from_numpy(bias))
        output = heads(packed(a,w,y).cpu().numpy())[:,:,rows]
        mask = bias[:,None,[r//128 for r in rows],:].astype(np.float32)*.125
        compare("d802P256",output,scaled+mask)
    finally:
        packed.bias.copy_(saved)
        engine.sync()

    # XCA adds log-mass after scaling. Its independent CPU inputs remain
    # in BNSD layout throughout, without using the encoder PSE indexing.
    log_mass = engine._mass9[0,0,0].cpu().numpy().astype(np.float32)
    query,keys,values = [device(x) for x in (heads(q)[:,:,127:128],heads(k),heads(v))]
    prior = device(log_mass)
    xca = sawrapper.xca256(query,keys,values,prior)
    compare("xca256",xca.cpu().numpy(),scaled[:,:,3:4]+log_mass)
    return result


def c256_ready(engine, pipeline, info):
    front = pipeline.front
    enc = front.enc
    widths = list(range(1,17))
    roots = sorted(engine.slots.values(),key=lambda r:r.b)
    layers = [len(stack.layers) for stack in (engine.model.model.encoder,engine.model.model.decoder)]
    projection = engine.model.proj_out
    if (layers!=[32,32] or tuple(projection.weight.shape)!=(len(engine.vocab),1280)
            or [r.b for r in roots]!=widths or set(front.graphs)!=set(widths)
            or set(front.ctrl.keep778)!={front.key(b) for b in range(6,17)}
            or set(front.fold802.graphs)!=set(range(3,16))):
        raise RuntimeError("missing C256 registered graph")
    captures = [0]*17
    planes,stores = 0,{}
    for root in roots:
        b = root.b
        shape = (b,256,1280)
        if (front.key(b)!=("pair",*shape) or tuple(front.graphs[b][1].shape)!=shape
                or tuple(enc.graphs[front.key(b)][3].shape)!=shape
                or tuple(root.penc.shape)!=shape or root.stats["prefill_checks"]!=133):
            raise RuntimeError("C256 frontend or prefill geometry")
        for slot in (root,*root.children.values()):
            if (len(slot.slots)!=32 or slot.proj is not projection or slot.p!=4
                    or slot.length!=272 or slot.stats['frames']!=256
                    or slot.addresses()!=root.kv_ptrs or slot.kv_ptrs!=root.kv_ptrs
                    or slot.graph19 is slot.graph10):
                raise RuntimeError("C256 decoder ownership")
            for _,history,cross in slot.slots:
                for tensor,n in ((history.keys,272),(history.values,272),(cross.keys,256),(cross.values,256)):
                    if (tuple(tensor.shape)!=(slot.b,20,n,64) or tensor.data_ptr()%32
                            or tensor.element_size()!=2 or not tensor.is_contiguous()):
                        raise RuntimeError("C256 KV plane")
                for buf in (cross.keys,cross.values):
                    if slot is root:
                        stores[buf.data_ptr()] = buf.numel()*buf.element_size()
                    elif buf.data_ptr() not in stores:
                        raise RuntimeError("unowned cross KV")
                planes += 2
            captures[slot.b] += 1
    starts = sorted(stores)
    if (sum(captures)!=109 or len(stores)!=16*64 or info['movek9'].get('checked_planes256')!=64
            or any(a+stores[a]>b for a,b in zip(starts,starts[1:]))
            or any(front.ctrl.sub795[front.key(b)]!='P' for b in range(6,17))):
        raise RuntimeError("C256 capture or DMA evidence")
    probes = c256_probe(engine,front)
    guards = c256_guards(front)
    return dict(layers=layers,projection=projection.out_features,captures=captures,cross_views=planes,checks=probes,
                cross_buffers=len(stores),cross_bytes=sum(stores.values()),
                guarded=guards,rows_before_ready=info["movek9"]["rows"],
                scratch_bytes_per_graph=front.fold802.ops[6].entries*4)
