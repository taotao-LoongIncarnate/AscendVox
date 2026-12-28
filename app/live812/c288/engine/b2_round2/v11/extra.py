"""One-token post-LN residual fusion. Inference mode and FP16 only."""
import torch_npu as tn
import b2_fast
from b2_fast import FastStep
def _decoder_log_mass(engine):
    """The decoder scales Q before the dot product. Its bias is ln(m), not 8 ln(m)."""
    registration = getattr(engine, 'registration', None)
    if registration is not None:
        import math
        weights = registration.values(engine, 'short144')['mass'].tolist()
        if len(weights) != 288 or not all(math.isfinite(x) and x > 0 for x in weights):
            raise ValueError('invalid registered decoder mass')
        return [math.log(x) for x in weights]
    return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.814453125, 1.6318359375, 2.314453125, 2.1953125, 2.4296875, 2.6796875, 2.919921875, 2.396484375, 3.15625, 3.158203125, 3.43359375, 2.6484375, 3.34375, 2.279296875, 3.451171875, 3.361328125, 3.30078125, 3.548828125, 2.900390625, 3.3203125, 3.490234375, 3.423828125, 3.13671875, 3.419921875, 2.88671875, 3.642578125, 3.56640625, 3.599609375, 3.39453125, 3.44921875, 3.580078125, 3.435546875, 3.4609375, 3.375, 3.640625, 3.599609375, 3.484375, 3.525390625, 3.298828125, 3.359375, 3.142578125, 2.6796875, 3.046875, 2.90625, 2.88671875, 2.7890625, 2.830078125, 3.35546875, 2.16015625, 0.99267578125, 0.6416015625, 1.828125, 2.384765625, 1.3828125, 1.8779296875, 1.8251953125, 0.9912109375, 0.96484375, 0.87939453125, 1.8564453125, 0.80517578125, 1.044921875, 1.0224609375, 1.1181640625, 1.4111328125, 0.79248046875, 1.2861328125, 1.75, 1.6953125, 1.466796875, 1.6796875, 1.1044921875, 1.0205078125, 0.79345703125, 0.71923828125, 0.86474609375, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

def install(engine,variant):
    flags=variant.split('+')
    assert set(flags)=={'shared','scale','addln','vec','tinyln','pg'}
    import sawrapper as backend
    engine.host['ascend_c']=backend.identity()
    import smallln,hashlib,math
    with engine.torch.inference_mode():
        decoder=engine.model.model.decoder
        mass=decoder.embed_tokens.weight.new_zeros((1,20,1,288))
        mass.copy_(mass.new_tensor(_decoder_log_mass(engine)).view(1,1,1,288).expand_as(mass))


    t=engine.torch
    meta=engine.host['w8gemv10']=dict(captures=0,scope='attention12 FP16',runtime_replays=0)
    import os as os22
    wide22=tuple(sorted(set(int(s) for s in os22.getenv('WIDE22','10,12,16').split(',') if s.strip())))
    assert wide22 and all(9<=b<=16 for b in wide22)
    old_capture=FastStep.capture
    def capture_pair(self):
        old_capture(self)
        if self.slots[0][2].keys.shape[-2] not in (288,500):return
        if self.b>8:
            if self.b not in wide22:return
            # Wide control is the original native graph. No extra control capture.
            self.graph10,self.stream10=self.graph,self.stream
            self._capture_w19=True
            self._capture_w10=False
            try:
                old_capture(self)
                self.graph19,self.stream19=self.graph,self.stream
                cbank19.prove(self,stats19)
                stats19['wide22']['captures'][self.b]+=1
            finally:
                self._capture_w19=False
                self.graph,self.stream=self.graph10,self.stream10
            return
        ref=self.graph,self.stream
        self._capture_w10=True
        try:
            t.npu.config.allow_internal_format=True
            old_capture(self)
            self.graph10,self.stream10=self.graph,self.stream
            meta['captures']+=1
            if self.b<=8:
                self._capture_w19=True
                try:
                    old_capture(self)
                    self.graph19,self.stream19=self.graph,self.stream
                    cbank19.prove(self,stats19)
                finally:self._capture_w19=False
        finally:
            t.npu.config.allow_internal_format=False
            self._capture_w10=False
            self.graph,self.stream=ref
    FastStep.capture=capture_pair

    engine._mass9=mass
    dk_mode=__import__('os').environ.get('DK8','2')
    assert dk_mode in ('off','1','2','3','4')
    dk_limit=0 if dk_mode=='off' else int(dk_mode)
    dk_checked={}
    engine.host['dkernel8']=dict(mode=dk_mode,checks=dk_checked,frames=288)
    if True:
        with engine.torch.inference_mode():
            # Share the same rounded prior with incremental IFA and prefill.
            dk_bias=mass[0,0,0].float().contiguous()
        print('DK8 active',dk_limit,flush=True)
    call12,choices12=setup12(t,tn,backend.lib,backend,mass,288,dk_limit)
    meta['choices12']=choices12
    meta['scope']='attention12 + FP16 projection layout'
    nzroot12=_nzsetup12(engine,decoder,meta)
    import cbank19
    quant19,stats19=cbank19.setup(engine,decoder,nzroot12)
    import ffbank20
    ff20=ffbank20.Chain(engine,decoder,stats19)
    import qbank21
    att21=qbank21.Chain(engine,decoder,stats19)
    stats19['q21'].update(replays=[0]*9,control='WC19b fp16')
    assert stats19['mask']==7 and att21.widths==set(range(1,9)).union(wide22)
    engine._wide22=wide22
    stats19['wide22']=dict(widths=list(wide22),captures=[0]*17,eligible=[0]*17,replays=[0]*17,
        control='Q21 original B1-8, native wide',active='Q21 B1-8 plus selected wide',
        self_attention='mode1',cross_attention='dk',vector_blocks=40,sa_asc_sha256='edf868b70f7bbb0ec7f3c95ba1a735f944c40f37d1aa233eec9c57ccb15bec6a')
    def adjust(module,args,kwargs):
        kv=kwargs.get('key_value_states')
        if kv is not None and kv.shape[1]==288:
            assert kwargs.get('attention_mask') is None
            kwargs['attention_mask']=mass
        return args,kwargs
    for layer in decoder.layers:
        layer.encoder_attn.register_forward_pre_hook(adjust,with_kwargs=True)
    from pathlib import Path
    engine.host['smallln']={k:hashlib.sha256(Path(k).read_bytes()).hexdigest() for k in ('smallln.py','smallln.asc','libsmallln.so')}
    # Separate graphs for the full four-token prompt and a single incremental
    # step. Self-attention only ever reads [0,pos), then appends current K/V.
    # Every valid prompt row and every encoder K/V row is overwritten on replay.
    # No cache clearing, per-layer CPU address scan or causal mask in the hot path.
    def prefix(self,hs,prompts):
        t=self.t
        acc=self.engine.acc
        self.phase='prefill_graph'
        ids=t.tensor(prompts,device=self.device,dtype=t.long)
        assert ids.shape==(self.b,self.p) and self.p>1 and self.a.decoder_mode=='graph'
        if not hasattr(self,'pg'):
            self.penc=hs.contiguous().clone()
            self.pids=ids.clone()
            def build():
                self.done.zero_()
                self.pos.fill_(self.p)
                for i in range(len(self.slots)):self.cache.is_updated[i]=False
                scores=self.forward(self.pids,self.penc,self.prefix_pos,self.prefix_mask)
                self.tokens[self.p-1].copy_(self.choose(scores,first=True))
                return scores
            self.pstream=acc.Stream()
            self.pstream.wait_stream(acc.current_stream())
            with acc.stream(self.pstream):
                for _ in range(2):build()
            acc.current_stream().wait_stream(self.pstream)
            self.engine.sync()
            self.kv_ptrs=self.addresses()
            self.pg=acc.NPUGraph()
            with acc.graph(self.pg,stream=self.pstream):
                self.pscores=build()
            self.engine.sync()
            assert self.addresses()==self.kv_ptrs
            assert all(self.cache.is_updated[i] for i in range(len(self.slots)))
            self.stats.update(prefix_captures=1,prefix_replays=0)
        else:
            self.penc.copy_(hs)
            self.pids.copy_(ids)
        self.pg.replay()
        self.stats['prefill_calls']+=1
        self.stats['prefix_replays']+=1
        return self.pscores
    FastStep.prefill=prefix
    def valid_step(self):
        scores=self.forward(self.input,self.cross_marker,self.pos,None)
        nxt=self.choose(scores)
        self.tokens.index_copy_(0,self.pos,nxt[None])
        self.pos.add_(1)
        return scores
    FastStep.step=valid_step
    old=FastStep.forward
    def forward(self,inp,encoder,positions,additive_mask):
        if inp.shape[1]!=1:
            # Both prefill implementations call forward(), including inside pg.
            if inp.shape[1]==self.p:self.offset9.zero_()
            return old(self,inp,encoder,positions,additive_mask)
        d=self.decoder
        z=d.embed_tokens.weight.index_select(0,inp.reshape(self.b)).view(self.b,1,self.dim)
        # Recompute for each unrolled step, once for all layers, on the same stream.
        # self.pos stays scalar for the physical tokens buffer.
        self.t.add(self.offset9,positions,out=self.rowpos9)
        self.rowpos9.clamp_(0,self.rowmax9)
        positions=self.rowpos9
        z=z+d.embed_positions.weight.index_select(0,positions).view(self.b,1,self.dim)
        def pair(z,v,ln):
            setting=__import__("os").environ.get("W5_LN","auto")
            if setting=="tiny" or (setting=="auto" and (self.b in (1,2,3,4,5,6,7,8,10,12,16,20,24,28,32) or (self.b==40 and __import__("os").environ.get("W4_LN")=="1"))):
                return smallln.norm_pair(z,v,ln.weight,ln.bias,eps=ln.eps)
            out=tn.npu_add_layer_norm(z,v,ln.weight,ln.bias,epsilon=ln.eps,additional_output=True)
            return out[3],out[0]
        x=d.layers[0].self_attn_layer_norm(z)
        # Resolution at capture time. Graph10 always retains WC19b.
        trial21=getattr(self,'_capture_w19',False)
        if trial21:assert (self.b<=8 and self._capture_w10) or (self.b in wide22 and not self._capture_w10)
        pending21=None
        assert self.device.type=='npu' and self.packed is not None and self.width==64
        alt12=choices12[self.b] if getattr(self,'_capture_w10',False) else None
        projections12=nzroot12[self.b] if alt12 else None
        if getattr(self,'_capture_w10',False) and self.b<=8:
            assert self.b<=8 and alt12 and projections12 is not None
            projections12=quant19[self.b]
        if trial21 and self.b>8:
            assert self.b in wide22 and alt12 is None and projections12 is None
            projections12=quant19[self.b]
        sa12=alt12['mode'] if alt12 else 0
        dk12=(alt12['cross']=='dk') if alt12 else self.b<=dk_limit
        if self.b>8:
            assert not sa12 and not dk12
            if trial21:
                assert self.b in wide22 and self.slots[0][2].keys.shape[2]==288
                sa12=1
                dk12=True
        for i,(layer,state,cross) in enumerate(self.slots):
            sa=layer.self_attn
            row12=projections12[i] if projections12 else None
            if pending21 is None:
                packed=(_nzlinear(t,x,row12[0]) if row12 else self.f.linear(x,*self.packed[i]))
            else:
                assert trial21 and i>0 and x is None
                packed=pending21
                pending21=None
            h=(call12(packed,state.keys,state.values,positions,sa12) if sa12 else
               backend.decode(packed,state.keys,state.values,positions))
            v12=h.reshape(self.b,1,self.dim)
            z,x=pair(z,_nzlinear(t,v12,row12[1]) if row12 else sa.out_proj(v12),layer.encoder_attn_layer_norm)
            ca=layer.encoder_attn
            q=self.bnsd(_nzlinear(t,x,row12[2]) if row12 else ca.q_proj(x))
            shift=mass if cross.keys.shape[2]==288 else None
            if shift is not None and dk12:
                out=backend.xca288(q,cross.keys,cross.values,dk_bias)
                tag=f'b{self.b}_l{i}'
                if i in (0,15,31) and tag not in dk_checked:
                    # Actual prompt history, outside graph capture and timing.
                    assert self.phase=='capture_warmup'
                    expected=tn.npu_incre_flash_attention(q,cross.keys,cross.values,pse_shift=shift,
                        atten_mask=None,num_heads=self.heads,scale_value=ca.scaling,input_layout='BNSD',inner_precise=0)
                    diff=out.float()-expected.float()
                    rms=float((diff.square().mean()/expected.float().square().mean().clamp_min(1.e-12)).sqrt().item())
                    peak=float(diff.abs().max().item())
                    print('DK8 parity',tag,rms,peak,flush=True)
                    if not (rms<.006 and peak<.04):raise RuntimeError('DK8 warmup mismatch '+tag)
                    dk_checked[tag]=dict(relative_rms=rms,max_abs=peak)
            else:
                out=tn.npu_incre_flash_attention(q,cross.keys,cross.values,pse_shift=shift,atten_mask=None,num_heads=self.heads,
                    scale_value=ca.scaling,input_layout='BNSD',inner_precise=0)
            v12=out.reshape(self.b,1,self.dim)
            pv20=_nzlinear(t,v12,row12[3]) if row12 else ca.out_proj(v12)
            nl=d.layers[i+1].self_attn_layer_norm if i<len(d.layers)-1 else d.layer_norm
            z,fw=ff20.forward(i,getattr(self,'_capture_w19',False),z,pv20,layer,pair,row12,_nzlinear)
            z,x,pending21=att21.follow(i,trial21,z,fw,nl,pair)
        assert pending21 is None and x is not None
        return self.proj(x[:,0,:])
    FastStep.forward=forward
    return {'fused':flags,'ascend_c':engine.host.get('ascend_c'),'smallln':engine.host['smallln']}

"""Incremental kernel selection. All setup is outside ASR timing and capture."""
def setup12(t,tn,lib,backend,mass,frames,base):
    import json,ctypes as c,statistics as st
    acc=t.npu
    launch=lib.decode12
    launch.argtypes=[c.c_void_p]*6+[c.c_int]*3
    launch.restype=c.c_int
    def call(p,k,v,pos,mode):
        b=p.shape[0];cap=k.shape[2]
        assert k.shape==v.shape==(b,20,cap,64) and p.numel()==b*3840 and pos.shape==(b,)
        assert all(u.is_contiguous() for u in (p,k,v,pos)) and pos.dtype==t.long
        y=p.new_empty((b,20,1,64))
        rc=launch(acc.current_stream().npu_stream,p.data_ptr(),y.data_ptr(),k.data_ptr(),v.data_ptr(),pos.data_ptr(),b,cap,mode)
        if rc:raise RuntimeError('SA12 rejected input')
        return y
    def measure(funcs):
        graphs={}
        series={k:[] for k in funcs}
        for k,fn in funcs.items():
            stream=acc.Stream();stream.wait_stream(acc.current_stream())
            with acc.stream(stream):
                fn();fn()
            acc.synchronize()
            g=acc.NPUGraph()
            with acc.graph(g,stream=stream):
                for _ in range(8):out=fn()
            acc.synchronize()
            graphs[k]=(g,stream,out)
        for j in range(5):
            for k in list(graphs)[::1 if j%2==0 else -1]:
                g=graphs[k][0]
                g.replay()
                a=acc.Event(enable_timing=True);z=acc.Event(enable_timing=True)
                a.record()
                for _ in range(10):g.replay()
                z.record();z.synchronize()
                series[k].append(float(a.elapsed_time(z))*1000/80)
        return {k:round(st.median(v),4) for k,v in series.items()}
    def probe(b):
        cap=272
        def rand(*s):return t.randn(s,dtype=t.half,device=mass.device)
        p=rand(b,1,3840);k=rand(b,20,cap,64);v=rand(b,20,cap,64)
        modes=[1,2,3] if b>2 else [1]
        worst={i:0. for i in modes}
        for idx in (0,4,15,190,192,255,271):
            pos=t.tensor([min(cap-1,idx+j%4) for j in range(b)],device=p.device,dtype=t.long)
            rk=k.clone();rv=v.clone()
            ref=backend.decode(p,rk,rv,pos)
            for mode in modes:
                a=k.clone();d=v.clone()
                test=call(p,a,d,pos,mode)
                mx=float((ref-test).abs().max())
                assert mx<=.004 and t.equal(a,rk) and t.equal(d,rv),(b,idx,mx)
                worst[mode]=max(mx,worst[mode])
        pos=t.tensor([7+j%8 for j in range(b)],device=p.device,dtype=t.long)
        sa=measure({0:lambda:backend.decode(p,k,v,pos),**{m:lambda m=m:call(p,k,v,pos,m) for m in modes}})
        best=min(sa,key=sa.get)
        if sa[best]>.978*sa[0]:best=0
        q=rand(b,20,1,64)
        bias=mass[0,0,0].float().contiguous()
        xca=getattr(backend,'xca'+str(frames))
        def orig(k,v):
            return tn.npu_incre_flash_attention(q,k,v,pse_shift=mass,atten_mask=None,
                        num_heads=20,scale_value=.125,input_layout='BNSD',inner_precise=0)
        # Rotate KV pointers, so the timing does not only read one cache line.
        keys=[(rand(b,20,frames,64),rand(b,20,frames,64)) for _ in range(8)]
        ref=orig(*keys[0]);out=xca(q,*keys[0],bias)
        rms=float((ref.float()-out.float()).norm()/ref.float().norm().clamp_min(1e-8))
        assert rms<.007,(b,rms)
        from itertools import cycle
        a=cycle(keys);z=cycle(keys)
        times=measure(dict(ifa=lambda:orig(*next(a)),dk=lambda:xca(q,*next(z),bias)))
        old='dk' if b<=base else 'ifa'
        cand=min(times,key=times.get)
        if times[cand]>.975*times[old]:cand=old
        return dict(batch=b,self_us=sa,mode=best,self_max_abs=worst,cross_us=times,cross_before=old,cross=cand,cross_rms=rms)
    choices={}
    with t.inference_mode():
        for b in range(1,9):
            choices[b]=probe(b)
            print('ATT12',json.dumps(choices[b]),flush=True)
        acc.synchronize()
    return call,choices

NZ12_PLAN={1: {'qkv': 'nz', 'fc1': 'nz', 'fc2': 'nz', 'outq': 'nd'}, 2: {'qkv': 'nz', 'fc1': 'nz', 'fc2': 'nz', 'outq': 'nz'}, 3: {'qkv': 'nz', 'fc1': 'nz', 'fc2': 'nz', 'outq': 'nz'}, 4: {'qkv': 'nz', 'fc1': 'nz', 'fc2': 'nz', 'outq': 'nd2'}, 5: {'qkv': 'nz', 'fc1': 'nz', 'fc2': 'nz', 'outq': 'nz'}, 6: {'qkv': 'nz', 'fc1': 'nz', 'fc2': 'nz', 'outq': 'nz'}, 7: {'qkv': 'nz', 'fc1': 'nz', 'fc2': 'nz', 'outq': 'nz'}, 8: {'qkv': 'nz', 'fc1': 'nz', 'fc2': 'nz', 'outq': 'nd'}}
NZ12_SOURCE='fa79302844343646c4d39b62c62a2c9bce7a1cb23d5473e2c5963d70ed614eae'
"""Offline packing plus width-specific graph selection; no device reads in hot replay."""

def _nzfmt(x):
    fmt=tn.get_npu_format(x)
    return int(getattr(fmt,'value',fmt))

def _nzlinear(t,x,row):
    kind,w,bias=row
    b=x.size(0)
    if kind=='c19':return w(x)
    if kind in ('nz','nd'):
        y=t.nn.functional.linear(x,w,bias)
    elif kind=='nd2':
        y=t.addmm(bias,x.view(b,-1),w.t()).view(b,1,-1)
    else:
        assert kind=='nz_kn'
        y=t.addmm(bias,x.view(b,-1),w).view(b,1,-1)
    # Ascend C SA and tinyLN expect a contiguous base-format buffer.
    # This branch is selected at recording, never during graph replay.
    if _nzfmt(y) not in (0,2):y=tn.npu_format_cast(y,2)
    return y

def _nzchoose12(t,base,variant,width):
    import statistics
    acc=t.npu
    def random(k):return t.randn((len(base),width,1,k),dtype=t.half,device=base[0][1].device)
    acc.config.allow_internal_format=False
    xs=[x.clone() for x in random(base[0][1].size(1)).unbind(0)]
    def capture(bank,nz_mode):
        acc.config.allow_internal_format=nz_mode
        stream=acc.Stream()
        stream.wait_stream(acc.current_stream())
        def compute():
            return [_nzlinear(t,x,row) for x,row in zip(xs,bank,strict=True)]
        with acc.stream(stream):compute();compute()
        acc.synchronize()
        graph=acc.NPUGraph()
        with acc.graph(graph,stream=stream):ys=compute()
        acc.synchronize()
        graph.replay()
        acc.synchronize()
        assert all(y.is_contiguous() and _nzfmt(y) in (0,2) for y in ys)
        return graph,ys,stream
    graphs=[capture(base,False),capture(variant,True)]
    acc.config.allow_internal_format=False
    def equal():
        checks=[a.eq(b).all() for a,b in zip(graphs[0][1],graphs[1][1],strict=True)]
        return bool(t.stack(checks).all().item())
    first=equal()
    for x in xs:x.neg_()
    for g,_,_ in graphs:g.replay()
    acc.synchronize()
    exact=first and equal()
    times=[[],[]]
    for rd in range(5):
        for j in ((0,1) if rd%2==0 else (1,0)):
            g=graphs[j][0]
            g.replay()
            start=acc.Event(enable_timing=True);end=acc.Event(enable_timing=True)
            start.record()
            for _ in range(4):g.replay()
            end.record()
            end.synchronize()
            times[j].append(float(start.elapsed_time(end))/4.)
    nd,alt=map(statistics.median,times)
    wins=sum(b<a for a,b in zip(*times))
    arm=variant[0][0]
    use=exact and wins>=3 and 0.<alt<nd*.99
    return dict(exact=exact,wins=wins,nd_ms=nd,new_ms=alt,candidate=arm,use=use,
                arm=arm if use else 'nd',saving_ms=nd-alt if use else 0.)

def _nzsetup12(engine,decoder,meta):
    import json
    t=engine.torch;acc=t.npu
    assert engine.args.format_policy=='nd' and len(engine.packed)==len(decoder.layers)==32
    def pair(layer):return (layer.weight,layer.bias)
    raw=dict(qkv=list(engine.packed),fc1=[pair(d.fc1) for d in decoder.layers],
             fc2=[pair(d.fc2) for d in decoder.layers],outq=[pair(m) for d in decoder.layers
                 for m in (d.self_attn.out_proj,d.encoder_attn.q_proj,d.encoder_attn.out_proj)])
    def convert(kind,w,b):
        assert _nzfmt(w) in (0,2) and w.dtype==b.dtype==t.float16 and w.is_contiguous()
        if kind=='nz_kn':w=w.t().contiguous()
        if kind.startswith('nz'):
            w=tn.npu_format_cast(w,29)
            assert _nzfmt(w)==29
        return (kind,w,b)
    packed={}
    chosen={b:{} for b in range(1,9)}
    profile={b:{} for b in chosen}
    try:
        with t.inference_mode():
            acc.config.allow_internal_format=True
            for op,rows in raw.items():
                for method in sorted({'nd',*(plan[op] for plan in NZ12_PLAN.values())}):
                    packed[op,method]=[convert(method,*r) for r in rows]
            acc.synchronize()
            mem=sum(w.numel()*w.element_size() for (op,mode),bucket in packed.items()
                    if mode.startswith('nz') for _,w,_ in bucket)
            acc.config.allow_internal_format=False
            for width,plan in NZ12_PLAN.items():
                for op,method in plan.items():
                    result=(dict(arm='nd',use=False,saving_ms=0.) if method=='nd' else
                        _nzchoose12(t,packed[op,'nd'],packed[op,method],width))
                    profile[width][op]=result
                    chosen[width][op]=packed[op,result['arm']]
                print('NZ12',width,json.dumps(profile[width]),flush=True)
            acc.synchronize()
    finally:
        acc.config.allow_internal_format=False
    # Real references remain alive for every selected graph. Unselected
    # prepacked copies are not needed after the setup probes.
    layouts={}
    for width,ops in chosen.items():
        layouts[width]=[(ops['qkv'][i],ops['outq'][i*3],ops['outq'][i*3+1],
                         ops['outq'][i*3+2],ops['fc1'][i],ops['fc2'][i]) for i in range(32)]
    engine._nz12=layouts
    meta['nz12']=dict(prepack_bytes=mem,source=NZ12_SOURCE,widths=profile)
    engine.host['dkernel8']['nz12']=meta['nz12']
    return layouts
