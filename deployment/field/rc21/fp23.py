"""FP23. Select FP16 layouts for already registered incremental graphs.

The field renderer embeds this source in extra.py. Probes run once before
capture. Their temporary streams and graphs have no model state, KV or PCM.
"""


def fp23_rank(exact, observations):
    """Compare paired graph samples, and keep the baseline on an ambiguous result."""
    from math import isfinite
    from statistics import median

    reference = observations["base"]
    details = {}
    winners = []
    for name, samples in observations.items():
        assert len(samples) == len(reference) == 5
        valid = all(isfinite(x) and x > 0 for x in samples + reference)
        wins = sum(x < y for x,y in zip(samples,reference)) if valid else 0
        us = median(samples) if valid else None
        details[name] = dict(exact=exact[name], wins=wins, us=us)
        if exact[name] and wins >= 4 and us < .96 * median(reference):
            winners.append((us,name))
    picked = min(winners)[1] if winners else "base"
    return dict(picked=picked, active="base", options=details, warm_equal=None)


def fp23_probe(t, inputs, functions, *, keep=None, before=None):
    """Time the graph in its real capture format. Check every output before timing."""
    acc = t.npu
    graphs = {}
    for name, function in functions.items():
        stream = acc.Stream()
        stream.wait_stream(acc.current_stream())
        with acc.stream(stream):
            function()
            function()
        acc.synchronize()
        graph = acc.NPUGraph()
        with acc.graph(graph,stream=stream):
            result = function()
        acc.synchronize()
        graphs[name] = graph,stream,result

    exact = {name:True for name in functions}
    for invert in (False,True):
        if invert:
            for x in inputs:
                x.neg_()
        for graph,_,_ in graphs.values():
            graph.replay()
        acc.synchronize()
        ref = graphs["base"][2]
        if not bool(t.stack([t.isfinite(x).all() for x in ref]).all().item()):
            raise RuntimeError("non-finite FP23 control")
        for name,(_,_,result) in graphs.items():
            if name != "base":
                equal = [x.eq(y).all() for x,y in zip(ref,result,strict=True)]
                exact[name] &= bool(t.stack(equal).all().item())

    times = {name:[] for name in graphs}
    for i in range(5):
        order = list(graphs)
        j = i % len(order)
        order = order[j:] + order[:j]
        for name in order:
            graph = graphs[name][0]
            # Between head probes, stream all 96 alternate FP16 projections
            # (300 MiB). Repeatedly reading a lone vocabulary matrix can fit
            # the cache. The intervening projections are outside the events.
            repeats = 1 if before is not None else 4
            (before[0] if before is not None else graph).replay()
            start,end = acc.Event(enable_timing=True),acc.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                graph.replay()
            end.record()
            end.synchronize()
            times[name].append(round(float(start.elapsed_time(end))*1000/repeats,4))
    return fp23_rank(exact,times),graphs.get(keep)


def fp23_head(t, npu, head, weights, name, x):
    """A padded row is never visible to the token mask, argmax, or first-token rules."""
    if name == "base":
        return head(x)
    weight = weights[name]
    y = t.mm(x,weight) if name == "kn" else t.nn.functional.linear(x,weight)
    fmt = npu.get_npu_format(y)
    if int(getattr(fmt,"value",fmt)) not in (0,2):
        y = npu.npu_format_cast(y,2)
    return y[:,:head.weight.shape[0]].contiguous()


class FP23:
    def __init__(self, engine, decoder, cube, nz, stats, npu, linear):
        from time import perf_counter

        start = perf_counter()
        self.t = t = engine.torch
        self.npu,self.linear = npu,linear
        self.cube,self.views = cube,{}
        self.checks = {}
        self.result = stats["fp23"] = dict(captures=[0]*17,widths={})
        with t.inference_mode():
            try:
                self.prepare(engine.model.proj_out,decoder,nz)
                t.npu.synchronize()
            finally:
                t.npu.config.allow_internal_format = False
        self.result["prepare_ms"] = round((perf_counter()-start)*1000,2)

    def prepare(self, head, decoder, nz):
        t,npu = self.t,self.npu
        w = head.weight
        n,k = w.shape
        assert k==1280 and w.dtype==t.float16 and w.is_contiguous() and head.bias is None
        assert len(decoder.layers)==32
        # Keep both original token order and all original rows. Pad along N
        # to a multiple of 20 Cube cores times 16 FP16 columns.
        padded = t.nn.functional.pad(w,(0,0,0,(-n)%320)).contiguous()
        weights = dict(align=padded,kn=padded.t().contiguous())
        t.npu.config.allow_internal_format = True
        weights["nz"] = npu.npu_format_cast(padded,29)
        self.result.update(vocab=n,padded=padded.shape[0])
        raw = [[("nd",p.weight,p.bias) for p in
                (layer.self_attn.out_proj,layer.encoder_attn.q_proj,layer.encoder_attn.out_proj)]
               for layer in decoder.layers]
        generator = t.Generator(device="cpu").manual_seed(823)
        def sample(*shape):
            # Avoid changing any other tuner's RNG sequence.
            return t.randn(shape,device="cpu",generator=generator).half().to(w.device)

        for width in range(1,17):
            # capture_pair enables internal formats only for graph19 widths 1..8.
            t.npu.config.allow_internal_format = width<=8
            bank = self.cube[width]
            other = [row[1:4] for row in nz[width]] if width<=8 else raw
            assert len(bank)==len(other)==32
            alt = [tuple(row[:1])+tuple(ops)+tuple(row[4:])
                   for row,ops in zip(bank,other,strict=True)]
            # Give each activation its own storage, as in _nzchoose12. A
            # nonzero offset can force a contiguous copy in only one engine.
            xs = tuple(x.clone() for x in sample(96,width,1,k).unbind(0))
            def group(rows):
                return [self.linear(t,xs[3*i+j],row[j+1])
                        for i,row in enumerate(rows) for j in range(3)]
            candidate = other[0][0][0]
            outq,previous = fp23_probe(t,xs,{"base":lambda:group(bank),candidate:lambda:group(alt)},
                                       keep=candidate)
            if outq["picked"]!="base":
                self.views[width] = alt

            hidden = sample(width,k)
            names = ("base","align","kn","nz") if width<=8 else ("base","align","kn")
            heads = {name:(lambda name=name:[fp23_head(t,npu,head,weights,name,hidden)]) for name in names}
            vocab,_ = fp23_probe(t,(hidden,),heads,before=previous)
            del previous
            self.result["widths"][str(width)] = dict(outq=outq,head=vocab,checked=False)

        needed = {v["head"]["picked"] for v in self.result["widths"].values()}
        self.weights = {key:value for key,value in weights.items() if key in needed}
        self.result["kept_bytes"] = sum(x.numel()*x.element_size() for x in self.weights.values())

    def rows(self, slot):
        """Use real activations from the unmodified warm graph for the final gate."""
        b = slot.b
        profile = self.result["widths"][str(b)]
        bank = self.cube[b]
        if slot.phase == "capture_record":
            assert profile["checked"]
            self.result["captures"][b] += 1
        if profile["checked"]:
            return self.views.get(b,bank)
        assert slot.phase == "capture_warmup"
        if b not in self.views:
            return bank
        checks = self.checks[b] = []
        def compare(old,new):
            def run(x):
                normal = self.linear(self.t,x,old)
                candidate = self.linear(self.t,x,new)
                checks.append(normal.eq(candidate).all())
                return normal
            return ("c19",run,None)
        return [row[:1]+tuple(compare(row[j],alt[j]) for j in (1,2,3))+row[4:]
                for row,alt in zip(bank,self.views[b],strict=True)]

    def output(self, slot, x):
        b = slot.b
        profile = self.result["widths"][str(b)]
        vocab = profile["head"]
        if profile["checked"]:
            return fp23_head(self.t,self.npu,slot.proj,self.weights,vocab["active"],x)

        # Only the first warm graph for this width comes here. The reference
        # supplies all intermediate activations and the entire final score row.
        reference = slot.proj(x)
        if b in self.views:
            checks = self.checks.pop(b)
            assert len(checks)==96
            outq = profile["outq"]
            outq["warm_equal"] = bool(self.t.stack(checks).all().item())
            if outq["warm_equal"]:
                outq["active"] = outq["picked"]
            else:
                del self.views[b]
        if vocab["picked"]!="base":
            candidate = fp23_head(self.t,self.npu,slot.proj,self.weights,vocab["picked"],x)
            vocab["warm_equal"] = bool(reference.eq(candidate).all().item())
            if vocab["warm_equal"]:
                vocab["active"] = vocab["picked"]
        profile["checked"] = True
        return reference
