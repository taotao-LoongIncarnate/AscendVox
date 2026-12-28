"""Opt-in FP16 Whisper prefill graph, torch_npu 2.9, v10/v11 only.

Inside serve.runtime(...), call arm('alias') before runpy.run_path('kern.py').
Children see immutable addresses from graph capture. Never call setup once
incremental graphs were attached. No in-place edits to the deployment kit.
"""
from __future__ import annotations
import hashlib
import rank19
import os
from pathlib import Path

def check(ok, reason):
    if not ok:
        raise ValueError(reason)

def pack(engine):
    t=engine.torch
    layers=engine.model.model.decoder.layers
    result=[]
    with t.inference_mode():
        for layer in layers:
            k,v=layer.encoder_attn.k_proj,layer.encoder_attn.v_proj
            check(k.bias is None and v.bias is not None, 'unexpected Whisper cross bias')
            result.append((t.cat([k.weight,v.weight],dim=0).contiguous(),
                           t.cat([t.zeros_like(v.bias),v.bias],dim=0).contiguous()))
    return tuple(result)

def projections(slot, hs, bank):
    # All BNSD outputs remain alive after graph capture. No second static
    # cache, zeroing, or extra copy of the transposed tensors.
    b,s,d=hs.shape
    h,w=slot.heads,slot.width
    check(b==slot.b and h*w==d and hs.is_contiguous(),'unexpected encoder layout')
    for i,(layer,_,cross) in enumerate(slot.slots):
        check(cross.max_cache_len==s,'cross projection length mismatch')
        if bank is None:
            op=layer.encoder_attn
            k=op.k_proj(hs).view(b,s,h,w).transpose(1,2).contiguous()
            v=op.v_proj(hs).view(b,s,h,w).transpose(1,2).contiguous()
        else:
            y=slot.f.linear(hs,*bank[i]).view(b,s,2,h,w)
            merged=y.permute(2,0,3,1,4).contiguous()
            k,v=merged[0],merged[1]
        # Explicit cache metadata so HF's attention reads the newly
        # generated K/V and never projects/copies them a second time.
        cross.keys,cross.values=k,v
        cross.max_batch_size,cross.num_heads,cross.head_dim=b,h,w
        cross.dtype,cross.device=k.dtype,k.device
        cross.is_initialized=True
        slot.cache.is_updated[i]=True

def mask(slot):
    first=slot.deny.clone()
    first.index_fill_(1,slot.first,True)
    return first

def initial(slot, scores):
    # First token is always fresh. No prior EOS state may affect it.
    scores.masked_fill_(slot._initial_deny,float('-inf'))
    nxt=scores.argmax(1)
    slot.input.copy_(nxt[:,None])
    slot.done.copy_(nxt==slot.eos)
    slot.tokens[slot.p-1].copy_(nxt)
    return scores

def candidate(slot,bank):
    slot.pos.fill_(slot.p)
    projections(slot,slot.penc,bank)
    logits=slot.forward(slot.pids,slot.penc,slot.prefix_pos,slot.prefix_mask)
    return initial(slot,logits)

def reference(slot):
    # Baseline prefix math and choice from the original v11. Only called
    # at setup, before any incremental graph borrows the cache.
    slot.done.zero_()
    slot.pos.fill_(slot.p)
    for i in range(len(slot.slots)):slot.cache.is_updated[i]=False
    logits=slot.forward(slot.pids,slot.penc,slot.prefix_pos,slot.prefix_mask)
    slot.tokens[slot.p-1].copy_(slot.choose(logits,first=True))
    return logits

def release(slot):
    # Safe only before graph capture and child creation.
    check(slot.graph is None and not getattr(slot,'children',{}),'child exists before prefill capture')
    for _,_,cross in slot.slots:
        cross.keys=cross.values=None
        cross.is_initialized=False

def validate(slot,expected,prefix):
    # Every element, every layer, including overwriting poisoned graph
    # outputs on replay. One host synchronization after all comparisons.
    t=slot.t
    b,s,d=slot.penc.shape
    checks=[slot.pscores.eq(expected).all(),
        slot.input[:,0].eq(expected.argmax(1)).all(),
        slot.tokens[slot.p-1].eq(slot.input[:,0]).all(),
        slot.done.eq(slot.input[:,0]==slot.eos).all(),
        slot.pos.eq(slot.p).all()]
    for i,(layer,ss,cross) in enumerate(slot.slots):
        for x,proj in ((cross.keys,layer.encoder_attn.k_proj),(cross.values,layer.encoder_attn.v_proj)):
            check(x.is_contiguous() and x.shape==(b,slot.heads,s,slot.width),'invalid BNSD cache')
            ref=proj(slot.penc).view(b,s,slot.heads,slot.width).transpose(1,2).contiguous()
            checks.append(x.eq(ref).all())
        for buf,ref in zip((ss.keys,ss.values),prefix[i]):
            checks.append(buf[:,:,:slot.p].eq(ref).all())
    good=t.stack(checks).cpu().tolist()
    errors=[i for i,g in enumerate(good) if not g]
    check(not errors,'prefill exact replay mismatch, 0..4 scores/ids/done/position, then K,V,self K,V per layer: '+str(errors))
    check(slot.addresses()==slot.kv_ptrs,'KV graph addresses moved')
    return len(good)

def setup(slot,hs,ids,bank,mode):
    if slot.b==200:return _setup200(slot,hs,ids,bank,mode)
    # Eager original, eager optimized, then captured optimized. Child
    # incremental graphs can only be prepared after this function returns.
    acc=slot.engine.acc
    slot.penc=hs.contiguous().clone()
    slot.pids=ids.to(slot.device)
    slot._initial_deny=mask(slot)
    slot.pstream=acc.Stream()
    slot.pstream.wait_stream(acc.current_stream())
    with acc.stream(slot.pstream):
        expected=reference(slot)
        prefix=[tuple(x[:,:,:slot.p].clone() for x in (ss.keys,ss.values)) for _,ss,_ in slot.slots]
        release(slot)
        candidate(slot,bank)
    acc.current_stream().wait_stream(slot.pstream)
    slot.engine.sync()
    release(slot)
    slot.pg=acc.NPUGraph()
    with acc.graph(slot.pg,stream=slot.pstream):
        slot.pscores=candidate(slot,bank)
    slot.engine.sync()
    slot.kv_ptrs=slot.addresses()
    check(len(set(slot.kv_ptrs))==4*len(slot.slots),'KV pointers overlap')
    for _,ss,cross in slot.slots:
        for x in (ss.keys,ss.values):x[:,:,:slot.p].fill_(float('nan'))
        for x in (cross.keys,cross.values):x.fill_(float('nan'))
    slot.pg.replay()
    checks=validate(slot,expected,prefix)
    slot.stats.update(prefix_captures=1,prefix_replays=0,prefill_variant=mode,
                      prefill_checks=checks,prefill_validation_replays=1,
                      prefill_copy_avoided_bytes_per_call=2*slot.penc.numel()*slot.penc.element_size()*len(slot.slots))

def prefix(slot,hs,prompts):
    t=slot.t
    slot.phase='prefill_direct_graph'
    check(slot.p==4 and hs.dtype==t.float16 and hs.shape[1] in (1200, 840, 552, 1500) and tuple(hs.shape)==(slot.b,hs.shape[1],1280)
          and slot.a.decoder_mode=='graph' and slot.device.type=='npu','expected 910B2 FP16 900/1500-frame prompt')
    ids=t.tensor(prompts,device='cpu',dtype=t.long)
    check(ids.shape==(slot.b,slot.p),'wrong prompt length')
    if not hasattr(slot,'pg'):
        mode,bank=slot.engine._prefix_plan
        setup(slot,hs,ids,bank,mode)
    else:
        if hs is not slot.penc:slot.penc.copy_(hs)
        slot.pids.copy_(ids)
    slot.pg.replay()
    slot.stats['prefill_calls']+=1
    slot.stats['prefix_replays']+=1
    return slot.pscores

def arm(mode=None):
    mode=mode or os.environ.get('WHISPER_PREFILL','off')
    if mode=='off':return
    check(mode in ('alias','packed'),'choose off, alias or packed')
    import extra
    check(not hasattr(extra,'_prefix_installed'),'one mode per process')
    extra._prefix_installed=mode
    old=extra.install
    def install(engine,variant):
        data=old(engine,variant)
        check('pg' in data['fused'] and engine.host['card']=='910B2','use v10/v11 on 910B2')
        bank=pack(engine) if mode=='packed' else None
        engine._prefix_plan=(mode,bank)
        extra.FastStep.prefill=prefix
        plug=dict(name=mode,sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  weights_bytes=sum(x.numel()*x.element_size() for kv in bank or () for x in kv))
        engine.host['prefill_opt']=data['prefill_opt']=plug
        print('PREFILL',plug,flush=True)
        return data
    extra.install=install


def _bind200(layer,k,v):
    check(k.is_contiguous() and v.is_contiguous() and k.shape==v.shape,'B200 non-contiguous KV')
    b,h,n,w=k.shape
    check(layer.max_cache_len==n,'physical cache capacity differs')
    layer.keys,layer.values=k,v
    layer.max_batch_size,layer.num_heads,layer.head_dim=b,h,w
    layer.dtype,layer.device=k.dtype,k.device
    layer.is_initialized=True

def _keep200(layer,key_states,value_states,cache_kwargs=None,**kwargs):
    # Original HF computes contiguous BNSD K/V. Bind these on initial eager
    # full prefill instead of zero-allocating two more planes then copying.
    check(layer.cross and not layer.is_initialized,'first reference must be fresh')
    _bind200(layer,key_states,value_states)
    return key_states,value_states

def _borrow200(slot,owner,hs):
    check(slot.engine is owner.engine and slot.b==owner.b and slot.device==owner.device and
          owner.penc.shape[1]==1200 and hs.shape[1] in (840, 552) and
          owner.addresses()==owner.kv_ptrs,'expected initialized owner')
    def borrow(x,n):
        width=x.shape[-1]
        count=slot.b*slot.heads*n*width
        return x.view(-1)[:count].view(slot.b,slot.heads,n,width)
    for i,((_,ss,cross),(_,orig,wide)) in enumerate(zip(slot.slots,owner.slots,strict=True)):
        # Physical self-cache capacity may be smaller than slot.length, which
        # remains the logical output limit in the external retry controller.
        check(ss.max_cache_len==orig.max_cache_len,'root self capacities differ')
        _bind200(ss,orig.keys,orig.values)
        _bind200(cross,borrow(wide.keys,hs.shape[1]),borrow(wide.values,hs.shape[1]))
        slot.cache.is_updated[i]=True
    slot.penc=owner.penc.view(-1)[:hs.numel()].view_as(hs)
    check(slot.addresses()==owner.kv_ptrs and slot.penc.data_ptr()==owner.penc.data_ptr(),
          'B200 storage not shared')
    check(hs.data_ptr()!=slot.penc.data_ptr(),'warm short input must survive the switch test')
    slot.penc.copy_(hs)

def _candidate200(slot):return _prefill10(slot)

def _validate200(slot,expected,prefix):
    # Use exactly the original full-batch GEMM shape on *both* modes. Slice
    # only the transpose/eq temporaries and release one reference at a time.
    t=slot.t
    b,s,d=slot.penc.shape
    block=min(4,b)
    checks=[slot.pscores.eq(expected).all(),
        slot.input[:,0].eq(expected.argmax(1)).all(),
        slot.tokens[slot.p-1].eq(slot.input[:,0]).all(),
        slot.done.eq(slot.input[:,0]==slot.eos).all(),
        slot.pos.eq(slot.p).all()]
    for i,(layer,ss,cross) in enumerate(slot.slots):
        ca=slot.engine.narrow19.get(i,layer.encoder_attn)
        w=ca.head_dim
        for x,proj in ((cross.keys,ca.k_proj),(cross.values,ca.v_proj)):
            check(x.is_contiguous() and x.shape==(b,slot.heads,s,w),'invalid B200 BNSD cache')
            ref=_run10(slot,proj,None).view(b,s,slot.heads,w)
            pieces=[x[j:j+block].eq(ref[j:j+block].transpose(1,2).contiguous()).all()
                    for j in range(0,b,block)]
            checks.append(t.stack(pieces).all())
            del ref,pieces
        for buf,want in zip((ss.keys,ss.values),prefix[i]):
            check(buf.is_contiguous() and buf.shape==(b,slot.heads,ss.max_cache_len,slot.width),
                  'invalid physical self KV shape')
            checks.append(buf[:,:,:slot.p].eq(want.to(slot.device)).all())
    good=t.stack(checks).cpu().tolist()
    errors=[i for i,g in enumerate(good) if not g]
    check(not errors,'B200 prefill exact mismatch (scores/ids/done/pos, then per-layer K,V,self K,V) '+str(errors))
    check(slot.addresses()==slot.kv_ptrs,'B200 graph addresses moved')
    return len(good)

def _recheck200(slot,expected,prefix):
    for _,ss,cross in slot.slots:
        for x in (ss.keys,ss.values):x[:,:,:slot.p].fill_(float('nan'))
        for x in (cross.keys,cross.values):x.fill_(float('nan'))
    slot.pg.replay()
    checks=_validate200(slot,expected,prefix)
    check(checks==5+4*len(slot.slots),'B200 incomplete validation')
    return checks

def _telemetry200(slot,stage):
    acc=slot.engine.acc
    data=dict(stage=stage,frames=slot.penc.shape[1],alias=slot._alias200,tile=slot._tile200)
    for key in ('memory_allocated','memory_reserved','max_memory_allocated','max_memory_reserved'):
        if hasattr(acc,key):data[key]=int(getattr(acc,key)())
    slot.stats.setdefault('pre200_memory',[]).append(data)
    print('PRE200',data,flush=True)

def _setup200(slot,hs,ids,bank,mode):
    from types import MethodType
    eng=slot.engine
    acc=eng.acc
    frames=hs.shape[1]
    check(frames in (1200, 840, 552) and hs.is_contiguous() and slot.graph is None and
          not getattr(slot,'children',{}) and slot.a.pipeline=='serial' and
          mode=='alias' and bank is None,'B200 requires fresh serial alias prefill')
    tile=int(os.getenv('PRE200_TILE','0'))
    check(tile==0 or (0<tile<=slot.b and slot.b%tile==0),'PRE200_TILE must divide batch')
    slot._tile200=tile
    full=frames==1200
    slot._alias200=full and tile==0
    if full:
        check(not hasattr(eng,'_full200'),'unexpected second B200 full root')
        # hs is the stable concatenation of independent encoder outputs.
        # Keep its storage as the graph input instead of cloning 768 MB.
        slot.penc=hs
    else:
        owner=eng._full200
        eng.sync()
        _borrow200(slot,owner,hs)
    slot.pids=ids.to(slot.device)
    slot._initial_deny=mask(slot)
    slot.pstream=acc.Stream()
    slot.pstream.wait_stream(acc.current_stream())
    _telemetry200(slot,'entry')
    with acc.stream(slot.pstream):
        import torch_npu as tn
        if full:
            assert slot._alias200
            _shared_prepare(slot,tn)
        else:
            slot.shared10=owner.shared10
            slot.stats['shared10']=dict(owner.stats['shared10'],from_full=True)
        expected=_prefill10(slot,True)
        # Keep independent self-prefix snapshots on the CPU during graph
        # capture. Only warm-up uses host comparisons.
        ref=[tuple(buf[:,:,:slot.p].contiguous().to('cpu',copy=True)
                   for buf in (ss.keys,ss.values)) for _,ss,_ in slot.slots]
        if slot._alias200:release(slot)
        _candidate200(slot)
    acc.current_stream().wait_stream(slot.pstream)
    eng.sync()
    if slot._alias200:release(slot)
    _telemetry200(slot,'warm')
    acc.empty_cache()
    slot.pg=acc.NPUGraph()
    with acc.graph(slot.pg,stream=slot.pstream):
        slot.pscores=_candidate200(slot)
    eng.sync()
    slot.kv_ptrs=slot.addresses()
    check(len(set(slot.kv_ptrs))==4*len(slot.slots),'B200 overlapping KV addresses')
    _telemetry200(slot,'capture')
    checks=_recheck200(slot,expected,ref)
    rank19.probe(slot)
    sizes=[sum(x.numel()*x.element_size() for t in slot.slots for x in (t[j].keys,t[j].values))
           for j in (1,2)]
    slot.stats.update(prefix_captures=1,prefix_replays=0,prefill_variant=mode,
        prefill_checks=checks,prefill_validation_replays=1,
        prefill_copy_avoided_bytes_per_call=sizes[1] if slot._alias200 else 0,
        pre200=dict(tile=tile,owner=full,physical_capacity=slot.slots[0][1].max_cache_len,
                    self_bytes=sizes[0],cross_bytes=sizes[1],unique_kv_bytes=sum(sizes) if full else 0,
                    unique_penc_bytes=slot.penc.numel()*slot.penc.element_size() if full else 0))
    slot.stats['kv_bytes']=sum(sizes)
    slot.stats['rank19_widths']=rank19.W
    if full:
        eng._full200=slot
        if getattr(slot.a,'combo','full')!='full':
            eng._switch200=(slot.penc.to('cpu',copy=True),expected.to('cpu',copy=True),ref)
    else:
        # Switch both directions after the second capture. Reconstruct original
        # inputs before revalidating because encoder staging storage is shared.
        src,logits,old_ref=eng._switch200
        owner.penc.copy_(src)
        eng.sync()
        acc.empty_cache()
        n=_recheck200(owner,logits.to(slot.device),old_ref)
        owner.stats['pre200']['switch_checks']=n
        slot.penc.copy_(hs)
        m=_recheck200(slot,expected,ref)
        slot.stats['pre200']['switch_checks']=m
        # Keep CPU reference until the last alias has passed both switch checks.
        check(owner.kv_ptrs==slot.kv_ptrs,'switch validation changed addresses')
    eng.sync()
    _telemetry200(slot,'checked')
    acc.empty_cache()

from types import SimpleNamespace
def _prepare_proj10(t,tn,weight,bias,g):
    layout='nt'
    alpha,headroom=.5,1.08
    n,k=weight.shape
    dev=weight.device
    assert g.shape==(k,) and g.dtype==t.float16
    w=weight.detach().cpu().float()
    b=bias.detach().cpu().double()
    effective=w/g.float().unsqueeze(0)
    step=(effective.abs().amax(dim=1)/127.).clamp_min(1.e-10)
    # Include both the bias and the largest admissible dot product.
    lim=(1<<31)-1-k*127*128
    assert lim>1
    step=t.maximum(step,(b.abs()/(lim-1)).float()*1.00001)
    q=(effective/step[:,None]).round().clamp(-127,127).to(t.int8)
    qb=(b/step.double()).round()
    assert t.isfinite(step).all() and qb.abs().max()<=lim
    qb=qb.to(t.int32).contiguous()
    unit=step.to(dev)
    if tn is None:
        assert dev.type=='cpu'
        encoded=unit
    else:
        encoded=tn.npu_trans_quant_param(unit.contiguous())
        assert encoded.numel()==n and encoded.dtype==t.int64
    mat=q.to(dev).t() if layout=='nt' else q.t().contiguous().to(dev)
    if layout=='nz' and tn is not None:mat=tn.npu_format_cast(mat,29)
    return SimpleNamespace(w=mat,b=qb.to(dev),gain=g.to(dev),unit=unit,encoded=encoded,
                           rows=n,cols=k,layout=layout,alpha=alpha,headroom=headroom)


"""Shared-input W8A8 projection. Runs *only* on the 200-wide prefill.
Generate the byte activation once, before the 60 quantized linear projections.
The rest of the decoder always sees FP16 BNSD K,V.
"""
def _projs10(slot,original=False):
    for i,(layer,_,cross) in enumerate(slot.slots):
        ca=layer.encoder_attn if original else slot.engine.narrow19.get(i,layer.encoder_attn)
        yield i,ca.k_proj,ca.v_proj,cross

def _shared_gain(t,hidden,mods,alpha=.5,head=1.08):
    # Accumulate in small independent chunks to keep the transient storage bounded.
    a=t.stack([block.abs().reshape(-1,hidden.size(2)).amax(dim=0) for block in hidden.split(10)]).amax(dim=0)
    peaks=t.stack([proj.weight.abs().amax(dim=0) for proj in mods]).amax(dim=0)
    a=a.cpu().float().clamp_min_(1e-5)
    peaks=peaks.cpu().float().clamp_min_(1.e-6)
    smooth=a.pow(alpha)/peaks.pow(1-alpha)
    unit=(a/smooth).max()*head/127.
    gain=(unit*smooth).reciprocal().clamp(1e-4,60000.).half().contiguous()
    assert t.isfinite(gain).all() and gain.min()>0
    return gain

def _shared_prepare(slot,tn):
    t=slot.t
    modules=[(i,fn) for i,k,v,_ in _projs10(slot,True) if 1<=i<len(slot.slots)-1 for fn in [k,v]]
    gain=_shared_gain(t,slot.engine.ref16,[fn for i,fn in modules])
    assert hashlib.sha256(gain.numpy().tobytes()).hexdigest()=='2f6923d7940db9dc3dbb1c46a10f16167f74daf030886401eb7e166a47c71fdb'
    # Use exactly the original shared smoothing vector. Requantize the
    # folded projection rows, leaving the non-selected 24 layers untouched.
    rank19.prepare(slot)
    modules=[(i,fn) for i,k,v,_ in _projs10(slot) if 1<=i<len(slot.slots)-1
             and (i not in rank19.LAYERS or rank19.KV=='int8') for fn in (k,v)]
    assert len(modules)==(60 if rank19.KV=='int8' else 48)
    buf={}
    dev=slot.penc.device
    for i,fn in modules:
        bias=fn.bias if fn.bias is not None else fn.weight.new_zeros(fn.weight.shape[0])
        buf[id(fn)]=_prepare_proj10(t,tn,fn.weight,bias,gain)
    assert len(buf)==len(modules)
    slot.shared10=SimpleNamespace(tn=tn,gain=gain.to(dev),buf=buf)
    slot.stats['shared10']=dict(projects=len(buf),activation_quantizations_per_prefill=1,
        sha256=hashlib.sha256(gain.numpy().tobytes()).hexdigest(),calibration='50 unlabelled warm-up rows',
        cache='fp16',eager_reference='same int8 math, separately quantized input per projection')
    print('PREFILL10 ready',slot.stats['shared10'],flush=True)

def _once10(slot):
    state=slot.shared10
    h=slot.penc.view(-1,slot.penc.shape[2])
    return state.tn.npu_quantize(h,state.gain,None,slot.t.qint8,-1,False)

def _run10(slot,fn,u):
    b,s,d=slot.penc.shape
    if id(fn) not in slot.shared10.buf:return fn(slot.penc)
    v=slot.shared10.buf[id(fn)]
    if u is None:u=_once10(slot)
    return slot.shared10.tn.npu_quant_matmul(u,v.w,v.encoded,bias=v.b,output_dtype=slot.t.float16).view(b,s,v.rows)

def _prefill10(slot,separate=False):
    slot.pos.fill_(slot.p)
    b,s,d=slot.penc.shape
    h,w=slot.heads,slot.width
    assert b==200 and h*w==d and slot._alias200==(s==1200)
    u=None if separate else _once10(slot)
    for i,k,v,cross in _projs10(slot):
        w=rank19.W[i]
        assert k.out_features==v.out_features==h*w
        def plane(fn):
            return _run10(slot,fn,u).view(b,s,h,w).transpose(1,2).contiguous()
        if slot._alias200:
            _bind200(cross,plane(k),plane(v))
        else:
            # Reuse the same addresses as the full graph, and the same activation bank.
            for op,buf in ((k,cross.keys),(v,cross.values)):
                buf.copy_(_run10(slot,op,u).view(b,s,h,w).transpose(1,2))
        slot.cache.is_updated[i]=True
    del u
    with rank19.prompt(slot):
        scores=slot.forward(slot.pids,slot.penc,slot.prefix_pos,slot.prefix_mask)
    return initial(slot,scores)
