"""Opt-in FP16 Whisper prefill graph, torch_npu 2.9, v10/v11 only.

Inside serve.runtime(...), call arm('alias') before runpy.run_path('kern.py').
Children see immutable addresses from graph capture. Never call setup once
incremental graphs were attached. No in-place edits to the deployment kit.
"""
from __future__ import annotations
import hashlib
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

GROUP17={1: 8, 2: 8, 3: 4, 4: 4, 5: 4, 6: 4, 7: 4, 8: 4, 9: 4, 10: 4, 11: 4, 12: 4, 13: 4, 14: 2, 15: 2, 16: 2}

def _group17(t,mod,g):
    weights=[]
    for i in range(0,len(mod),g):
        w=[];b=[]
        for layer in mod[i:i+g]:
            k=layer.encoder_attn.k_proj
            v=layer.encoder_attn.v_proj
            assert k.bias is None and v.bias is not None
            w.extend((k.weight,v.weight))
            b.extend((t.zeros_like(v.bias),v.bias))
        weights.append((t.cat(w,0).contiguous(),t.cat(b,0).contiguous()))
    return tuple(weights)
def _apply17(slot,hs,bank,g):
    b,s,d=hs.shape
    h,w=slot.heads,slot.width
    assert h*w==d and hs.is_contiguous() and b==slot.b
    for j,(weight,bias) in enumerate(bank):
        y=slot.f.linear(hs,weight,bias).view(b,s,2*g,h,w).permute(2,0,3,1,4).contiguous()
        for r in range(g):
            i=j*g+r
            cross=slot.slots[i][2]
            assert cross.max_cache_len==s
            cross.keys,cross.values=y[2*r],y[2*r+1]
            cross.max_batch_size,cross.num_heads,cross.head_dim=b,h,w
            cross.dtype,cross.device=hs.dtype,hs.device
            cross.is_initialized=True
            slot.cache.is_updated[i]=True

def _orig17(slot,hs):
    b,s,_=hs.shape
    for layer,_,cross in slot.slots:
        op=layer.encoder_attn
        for plane,proj in ((cross.keys,op.k_proj),(cross.values,op.v_proj)):
            plane.copy_(proj(hs).view(b,s,slot.heads,slot.width).transpose(1,2))
def _capture17(slot):
    g=GROUP17[slot.b]
    cache=slot.engine.group17
    if g not in cache:cache[g]=_group17(slot.t,slot.engine.model.model.decoder.layers,g)
    a=slot.engine.acc
    slot.group17=g
    slot.g17_active=False
    slot.enabled17=False
    slot.alt17=a.NPUGraph()
    with a.graph(slot.alt17,stream=slot.pstream):
        _apply17(slot,slot.penc,cache[g],g)
    slot.engine.sync()
    slot.alt17.replay()
    slot.engine.sync()
    slot.kg9=a.NPUGraph()
    with a.graph(slot.kg9,stream=slot.pstream):
        _orig17(slot,slot.penc)
    slot.engine.sync()
def _test17(slot):
    import json
    t=slot.t
    ptr=slot.addresses()
    slot.kg9.replay()
    slot.pg.replay()
    tok=slot.input[:,0].clone()
    saved=[x.clone() for _,_,cross in slot.slots for x in (cross.keys,cross.values)]
    for _,_,cross in slot.slots:
        cross.keys.fill_(float('nan'))
        cross.values.fill_(float('nan'))
    slot.alt17.replay()
    slot.pg.replay()
    peak=[];rms=[]
    for x,y in zip([z for _,_,cross in slot.slots for z in (cross.keys,cross.values)],saved):
        diff=x.float()-y.float()
        peak.append(diff.abs().max())
        rms.append((diff.square().mean()/y.float().square().mean().clamp(min=1.e-12)).sqrt())
    pa=t.stack(peak).cpu().tolist()
    ra=t.stack(rms).cpu().tolist()
    same=bool((slot.input[:,0]==tok).all().item())
    assert len(pa)==len(ra)==64 and slot.addresses()==ptr==slot.kv_ptrs
    slot.enabled17=same and all(z<=.008 for z in pa) and all(z<.001 for z in ra)
    slot.stats['paired17']=dict(group=slot.group17,first_equal=same,eligible=slot.enabled17,
                        planes=64,peak=max(pa),rms=max(ra),peak_all=pa,rms_all=ra,replays=0)
    slot.engine._paired17=getattr(slot.engine,'_paired17',{})
    slot.engine._paired17[str(slot.b)]=slot.stats['paired17']
    print(json.dumps(dict(event='paired17',b=slot.b,group=slot.group17,peak=max(pa),
          rms=max(ra),first_equal=same,eligible=slot.enabled17)),flush=True)
    slot.kg9.replay()
    slot.pg.replay()
    slot.engine.sync()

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
    if not hasattr(slot,'kg9'):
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
    _project_graph9(slot,bank)
    slot.pg=acc.NPUGraph()
    with acc.graph(slot.pg,stream=slot.pstream):
        slot.pscores=candidate(slot,bank)
    slot.engine.sync()
    slot.kv_ptrs=slot.addresses()
    check(len(set(slot.kv_ptrs))==4*len(slot.slots),'KV pointers overlap')
    for _,ss,cross in slot.slots:
        for x in (ss.keys,ss.values):x[:,:,:slot.p].fill_(float('nan'))
        for x in (cross.keys,cross.values):x.fill_(float('nan'))
    _launch9(slot,slot.pg)
    checks=validate(slot,expected,prefix)
    assert checks==133
    _test17(slot)
    slot.stats['cross9_replays']=0
    slot.stats.update(prefix_captures=1,prefix_replays=0,prefill_variant=mode,
                      prefill_checks=checks,prefill_validation_replays=1,
                      prefill_copy_avoided_bytes_per_call=2*slot.penc.numel()*slot.penc.element_size()*len(slot.slots))

def prefix(slot,hs,prompts):
    t=slot.t
    slot.phase='prefill_direct_graph'
    check(slot.p==4 and hs.dtype==t.float16 and hs.shape[1] in (288,1500) and tuple(hs.shape)==(slot.b,hs.shape[1],1280)
          and slot.a.decoder_mode=='graph' and slot.device.type=='npu','expected 910B3 FP16 288/1500-frame prompt')
    ids=t.tensor(prompts,device='cpu',dtype=t.long)
    check(ids.shape==(slot.b,slot.p),'wrong prompt length')
    if not hasattr(slot,'pg'):
        mode,bank=slot.engine._prefix_plan
        setup(slot,hs,ids,bank,mode)
    else:
        slot.penc.copy_(hs)
        slot.pids.copy_(ids)
    if choose9(slot,False):
        graph,result=pick16(slot,False)
        _launch9(slot,graph)
        slot.stats['prefill_calls']+=1
        slot.stats['prefix_replays']+=1
        return result
    _launch9(slot,slot.pg)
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
        check('pg' in data['fused'] and engine.host['card']=='910B3','use v10/v11 on 910B3')
        bank=pack(engine) if mode=='packed' else None
        engine._prefix_plan=(mode,bank)
        engine.group17={}
        extra.FastStep.prefill=prefix
        extra.FastStep.prefill9=prefill9
        plug=dict(name=mode,sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  weights_bytes=sum(x.numel()*x.element_size() for kv in bank or () for x in kv))
        engine.host['prefill_opt']=data['prefill_opt']=plug
        print('PREFILL',plug,flush=True)
        return data
    extra.install=install


# Prefix verification for a single bucket. Ordinary pg, child graphs and the
# extended graph are serialized by the same worker and borrow the same KV.
def _allocate9(slot,k):
    t=slot.t
    p,b=slot.p,slot.b
    n=p+k
    check(p==4 and 1<=k<=12 and k<slot.a.max_tokens,'SPEC9_MAX must be 1..12 and below max_tokens')
    check(slot.offset9.shape==(b,) and slot.offset9.dtype==t.long and slot.offset9.device==slot.device,
          'rowpos9 must allocate long[B] offsets before verification')
    # Highest possible iterative forward is p + max_tokens - 2 + accepted.
    limit=min(slot.length,slot.decoder.max_target_positions,slot.rowmax9+1)
    check(n<=limit and p+slot.a.max_tokens-2+k<limit,'speculative positions exceed fixed KV/embedding capacity')
    check(slot.addresses()==slot.kv_ptrs and all(ss.is_initialized and c.is_initialized
          and ss.max_cache_len>=n and c.max_cache_len==slot.penc.shape[1] for _,ss,c in slot.slots),
          'regular prefill must initialize fixed cache storage first')
    slot.k9=k
    slot._ids9=t.empty((b,n),device=slot.device,dtype=t.long)
    slot._pos9=t.arange(n,device=slot.device,dtype=t.long)
    slot._causal9=slot.mask[:n,:n].contiguous().view(1,1,n,n)
    slot._deny9=t.cat((slot._initial_deny,slot.deny.expand(k,-1)),dim=0).unsqueeze(0)
    slot._end9=t.ones((b,1),device=slot.device,dtype=t.bool)
    # Distinct priorities ensure the first mismatch wins even on tie-prone
    # argmax implementations. The sentinel wins when every token matches.
    slot._rank9=t.tensor([list(range(k+1,0,-1))],device=slot.device,dtype=t.float32)
    slot._offset_ptr9=slot.offset9.data_ptr()

def _pack9(slot,prompts,drafts,host801=None):
    # A single rectangular CPU->device copy, with EOS both padding and stop.
    # Causality makes every token at/after the first rejected id irrelevant.
    check(len(prompts)==len(drafts)==slot.b,'wrong verification batch')
    k=slot.k9
    sentinel=slot.engine.eos
    rows=[]
    vocab=slot.deny.shape[-1]
    for p,d in zip(prompts,drafts):
        check(len(p)==slot.p and len(d)<=k,'wrong prompt or draft length')
        row=list(p)+list(d)
        check(all(0<=i<vocab for i in row),'invalid verification token')
        rows.append(row+[sentinel]*(k-len(d)))
    packet=slot.t.tensor(rows,device='cpu',dtype=slot.t.long)
    if host801 is None:slot._ids9.copy_(packet)
    else:
        assert host801.shape==slot._ids9.shape==packet.shape
        host801.copy_(packet)
        slot._ids9.copy_(host801,non_blocking=True)

def _select9(slot,scores):
    t=slot.t
    k=slot.k9
    scores.masked_fill_(slot._deny9,float('-inf'))
    targets=scores.view(slot.b*(k+1),-1).argmax(1).view(slot.b,k+1)
    drafts=slot._ids9[:,slot.p:]
    mismatch=(targets[:,:k]!=drafts) | (drafts==slot.eos)
    priority=t.cat((mismatch,slot._end9),dim=1).float().mul_(slot._rank9)
    slot.offset9.copy_(priority.argmax(1))
    nxt=targets.gather(1,slot.offset9[:,None])
    slot.input.copy_(nxt)
    slot.done.copy_(nxt[:,0]==slot.eos)
    slot.tokens[slot.p-1].copy_(nxt[:,0])
    slot.pos.fill_(slot.p)
    return targets

def _verify9(slot,force_hf=False):
    # Only legacy validation and unsplit deployments use HF Slot.update
    # for cross K/V. Both split graphs consume the same projected addresses.
    # Self Slot.update overwrites [0,4+K). Rejected positions are overwritten
    # before their first read by the row-position-aware incremental kernel.
    if force_hf or not hasattr(slot,'kg9'):
        for i in range(len(slot.slots)):
            slot.cache.is_updated[i]=False
    z=slot.decoder(input_ids=slot._ids9,encoder_hidden_states=slot.penc,
        attention_mask=slot._causal9,position_ids=slot._pos9[None].expand(slot.b,-1),
        cache_position=slot._pos9,past_key_values=slot.cache,use_cache=True,return_dict=True)
    # Project exactly K+1 states. Position p-1 predicts draft[0], p+K-1
    # predicts the bonus token when K targets all match.
    hidden=z.last_hidden_state[:,slot.p-1:,:].contiguous()
    scores=slot.proj(hidden.view(slot.b*(slot.k9+1),-1))
    return _select9(slot,scores.view(slot.b,slot.k9+1,-1))

def _capture9(slot):
    acc=slot.engine.acc
    stream=slot.pstream
    stream.wait_stream(acc.current_stream())
    with acc.stream(stream):
        for _ in range(2):
            _verify9(slot)
    acc.current_stream().wait_stream(stream)
    slot.engine.sync()
    check(slot.addresses()==slot.kv_ptrs and all(slot.cache.is_updated[i] for i in range(len(slot.slots))),
          'verification warmup moved KV or skipped cross projection')
    graph=acc.NPUGraph()
    with acc.graph(graph,stream=stream):
        slot.targets9=_verify9(slot)
    slot.engine.sync()
    check(slot.addresses()==slot.kv_ptrs and slot.offset9.data_ptr()==slot._offset_ptr9,
          'verification graph changed cached pointers')
    slot.pg9=graph
    slot.stats.update(verify9_captures=1,verify9_replays=0,verify9_max=slot.k9)

def prefill9(slot,hs,prompts,drafts,*,host801=None):
    """Replay a fixed-width graph, returning aliased device long[B] offsets."""
    if not hasattr(slot,'pg'):
        prefix(slot,hs,prompts)
    slot.phase='prefill_verify9'
    check(hs.shape==slot.penc.shape and hs.dtype==slot.penc.dtype and hs.device==slot.device,
          'unexpected verification encoder input')
    if not hasattr(slot,'pg9'):
        _allocate9(slot,int(os.environ.get('SPEC9_MAX','6')))
    slot.penc.copy_(hs)
    _pack9(slot,prompts,drafts,host801)
    if not hasattr(slot,'pg9'):
        # Initialize cross K/V for this specific draft/audio warm-up.
        if hasattr(slot,'kg9'):slot.kg9.replay()
        _capture9(slot)
        _check_verify9(slot)
        _profile9(slot)
    _launch9(slot,pick16(slot,True)[0] if choose9(slot,True) else slot.pg9)
    slot.stats['prefill_calls']+=1
    slot.stats['prefix_replays']+=1
    slot.stats['verify9_replays']+=1
    return slot.offset9


def _project_graph9(slot,bank):
    # Keep outputs alive in cross.keys / cross.values, exactly as ordinary
    # alias prefill did. Neither consumer graph may change those references.
    # New encoder frames always require one projection, never reuse stale K/V.
    choice=os.getenv('SPEC9_CROSS','shared')
    check(choice in ('shared','legacy'),'SPEC9_CROSS must be shared or legacy')
    slot.stats.update(cross9=choice,cross9_captures=0,cross9_replays=0)
    if choice=='legacy':
        return
    acc=slot.engine.acc
    assert bank is None and not hasattr(slot,'kg9')
    _capture17(slot)
    graph=slot.kg9
    slot.stats['cross9_captures']=1
    # Some graph backends record only. Materialize K/V before recording pg.
    slot.engine.sync()
    graph.replay()
    slot.engine.sync()
    check(all(slot.cache.is_updated[i] for i in range(len(slot.slots))),
          'cross9 missing initialized layers')

def _launch9(slot,consumer):
    graph=getattr(slot,'kg9',None)
    if getattr(slot,'g17_active',False) and slot.enabled17:
        graph=slot.alt17
        slot.stats['paired17']['replays']+=1
    if graph is not None:
        graph.replay()
        slot.stats['cross9_replays']+=1
    consumer.replay()

def _check_verify9(slot):
    # Eager HF with fresh K/V provides an independent target on the current
    # audio. Poison all live K/V rows, replay, and verify both graphs together.
    # Once per root, outside user traffic. The original pg validation still
    # compares every element of every projected K/V to the reference.
    if not hasattr(slot,'kg9'):
        return
    n=slot.p+slot.k9
    golden=_verify9(slot,force_hf=True).clone()
    offsets=slot.offset9.clone()
    first=slot.input.clone()
    done=slot.done.clone()
    for _,ss,cross in slot.slots:
        for x in (ss.keys,ss.values):x[:,:,:n].fill_(float('nan'))
        for x in (cross.keys,cross.values):x.fill_(float('nan'))
    slot.kg9.replay()
    slot.pg9.replay()
    good=slot.t.stack([slot.targets9.eq(golden).all(),slot.offset9.eq(offsets).all(),
        slot.input.eq(first).all(),slot.done.eq(done).all(),slot.pos.eq(slot.p).all(),
        slot.tokens[slot.p-1].eq(first[:,0]).all()]).cpu().tolist()
    check(all(good),'cross9 verification mismatch (targets,off,input,done,pos,tokens) '+str(good))
    check(slot.addresses()==slot.kv_ptrs and slot.offset9.data_ptr()==slot._offset_ptr9,
          'cross9 storage moved')
    slot.stats.update(cross9_verify_checks=len(good),cross9_verify_tokens=golden.numel())

def _profile9(slot):
    import json,time
    rounds=int(os.getenv('SPEC9_PROFILE','0'))
    check(0<=rounds<=100,'SPEC9_PROFILE must be 0..100')
    widths={int(x) for x in os.getenv('SPEC9_PROFILE_WIDTHS','').split(',') if x}
    if not rounds or widths and slot.b not in widths:return
    def sample(*graphs):
        for graph in graphs:graph.replay()
        slot.engine.sync()
        begin=time.perf_counter()
        for _ in range(rounds):
            for graph in graphs:graph.replay()
        slot.engine.sync()
        return round(1000*(time.perf_counter()-begin)/rounds,5)
    project=getattr(slot,'kg9',None)
    prior=(project,) if project is not None else ()
    roll=dict(event='spec9_profile',cross=slot.stats['cross9'],batch=slot.b,k=slot.k9,
        rounds=rounds,ordinary_ms=sample(*prior,slot.pg),verify_ms=sample(*prior,slot.pg9))
    if project is not None:
        roll.update(project_ms=sample(project),ordinary_only_ms=sample(slot.pg),
                    verify_only_ms=sample(slot.pg9))
    slot.stats['cross9_profile']=roll
    print(json.dumps(roll),flush=True)


def hidden9(slot,ids,positions,mask,variant):
    """Packed causal prefix, ending after the decoder's final normalization."""
    t,f,d=slot.t,slot.f,slot.decoder
    batch,n=ids.shape
    heads,width=slot.heads,slot.width
    dim=heads*width
    assert variant in ('pack','ln','fa','pre16') and slot.packed is not None
    assert batch==slot.b and slot.p==4 and 4<=n<=16 and positions.shape==(n,)
    assert mask.ndim==4 and mask.shape[-2:]==(n,n)
    assert n<=slot.slots[0][1].max_cache_len
    # Ordinary prefill usually resets this in extra.forward. The direct
    # implementation bypasses that function. Verification writes accepted
    # offsets later, when the target argmaxes have been compared to drafts.
    if n==slot.p:slot.offset9.zero_()
    length=slot.slots[0][2].keys.shape[2]
    mass=slot.engine._mass9
    assert length in (mass.shape[-1],1500)
    prior=mass if length==mass.shape[-1] else None
    if variant=='pre16':
        from sawrapper import prefix16
    fused=variant!='pack'
    flash=variant=='fa'
    if fused:
        import torch_npu as tn
    if flash and prior is not None:
        # Broadcast query rows in the attention kernel. NPU fusion attention
        # expects a physical batch for the [B,N,1,S] form of the PSE.
        prior=prior.expand(batch,-1,-1,-1).contiguous()
    def pair(z,v,ln):
        if fused:
            out=tn.npu_add_layer_norm(z,v,ln.weight,ln.bias,epsilon=ln.eps,additional_output=True)
            return out[3],out[0]
        z=z+v
        return z,ln(z)
    def attention(q,k,v,bias):
        logits=t.matmul(q,k.transpose(2,3))
        if bias is not None:logits.add_(bias)
        return t.matmul(f.softmax(logits,dim=-1),v)
    def merge(x):
        return x.transpose(1,2).contiguous().view(batch,n,dim)
    z=d.embed_tokens.weight.index_select(0,ids.reshape(-1)).view(batch,n,dim)
    z=z+d.embed_positions.weight.index_select(0,positions).view(1,n,dim)
    x=d.layers[0].self_attn_layer_norm(z)
    for i,(layer,ss,cross) in enumerate(slot.slots):
        sa,ca=layer.self_attn,layer.encoder_attn
        # One projection, then a single layout transform instead of three.
        packed=f.linear(x,*slot.packed[i]).view(batch,n,3,heads,width)
        if variant=='pre16':
            assert sa.scaling==.125
            aa=prefix16(packed,ss.keys,ss.values)
        else:
            qkv=packed.permute(2,0,3,1,4).contiguous()
            q,k,v=qkv[0]*sa.scaling,qkv[1],qkv[2]
            ss.keys[:,:,:n].copy_(k)
            ss.values[:,:,:n].copy_(v)
            a=attention(q,k,v,mask)
            aa=merge(a)
        z,x=pair(z,sa.out_proj(aa),layer.encoder_attn_layer_norm)
        # Whisper scales Q *before* QK, and the prior is added afterwards.
        # With scale=1 in FA, the prior cannot be accidentally divided by 8.
        q=(ca.q_proj(x)*ca.scaling).view(batch,n,heads,width).transpose(1,2).contiguous()
        if flash:
            a=tn.npu_fusion_attention(q,cross.keys,cross.values,heads,'BNSD',
                    scale=1.,keep_prob=1.,gen_mask_parallel=False,sync=True,pse=prior)[0]
        else:
            a=attention(q,cross.keys,cross.values,prior)
        z,x=pair(z,ca.out_proj(merge(a)),layer.final_layer_norm)
        nl=d.layers[i+1].self_attn_layer_norm if i+1<len(d.layers) else d.layer_norm
        z,x=pair(z,layer.fc2(layer.activation_fn(layer.fc1(x))),nl)
    return x


def _custom9(slot,verify,mode):
    slot.pos.fill_(slot.p)
    if verify:
        out=hidden9(slot,slot._ids9,slot._pos9,slot._causal9,mode)
        z=out[:,slot.p-1:,:].contiguous()
        scores=slot.proj(z.view(-1,slot.dim))
        return _select9(slot,scores.view(slot.b,slot.k9+1,-1))
    out=hidden9(slot,slot.pids,slot.prefix_pos,slot.prefix_mask,mode)
    return initial(slot,slot.proj(out[:,-1,:]))

def _probe9(slot,verify,mode,attempts):
    import time,json
    t,eng,acc=slot.t,slot.engine,slot.engine.acc
    std=slot.pg9 if verify else slot.pg
    n=slot.p+slot.k9 if verify else slot.p
    def state():
        return t.cat([v[:,:,:n] for _,ss,_ in slot.slots for v in (ss.keys,ss.values)],dim=0)
    def token():
        return t.cat([slot.input[:,0],slot.offset9,slot.done.long(),slot.tokens[slot.p-1]])
    slot.kg9.replay()
    std.replay()
    greedy=token()
    targ=slot.targets9.clone() if verify else slot.input.clone()
    cache=state()
    stream=slot.pstream
    stream.wait_stream(acc.current_stream())
    with acc.stream(stream):
        for _ in range(2):_custom9(slot,verify,mode)
    eng.sync()
    graph=acc.NPUGraph()
    with acc.graph(graph,stream=stream):
        result=_custom9(slot,verify,mode)
    eng.sync()
    for _,ss,_ in slot.slots:
        for v in (ss.keys,ss.values):v[:,:,:n].fill_(float('nan'))
    graph.replay()
    other=state().float()
    ref=cache.float()
    diff=other-ref
    rms=float((diff.norm()/ref.norm().clamp_min(1.e-9)).item())
    peak=float(diff.abs().max().item())
    del cache,ref,diff,other
    count=int((targ!=(result if verify else slot.input)).sum().item())
    matched=t.equal(greedy,token())
    good=matched and count==0 and rms<=.006 and slot.addresses()==slot.kv_ptrs
    def clock(g):
        g.replay()
        eng.sync()
        start=time.perf_counter()
        for _ in range(attempts):g.replay()
        eng.sync()
        return (time.perf_counter()-start)*1e3/attempts
    if slot.b>8 or mode=="pre16":
        from statistics import median
        a=[];b=[]
        for r in range(5):
            if r%2==0:a.append(clock(std));b.append(clock(graph))
            else:b.append(clock(graph));a.append(clock(std))
        old=median(a);new=median(b)
        good=good and sum(x>y for x,y in zip(a,b))>=4
    else:
        old=clock(std)
        new=clock(graph)
    info=dict(b=slot.b,positions=n,verify=verify,mode=mode,original_ms=round(old,5),
              new_ms=round(new,5),gain_ms=round(old-new,5),greedy_equal=bool(matched),
              different_ids=count,sa_relative_rms=rms,sa_max=peak,eligible=bool(good))
    print(json.dumps(dict(event='fast9_time',**info)),flush=True)
    std.replay()
    eng.sync()
    return info,(graph,result)

def tune9(slot):
    import json
    check(hasattr(slot,'kg9'),'multi-position fast prefix requires shared graph')
    attempts=int(os.getenv('FAST9_REPS','6'))
    modes=os.getenv('FAST9_MODES','pack,ln').split(',')
    widths={int(w) for w in os.getenv('FAST9_WIDTHS','1,2,3,4,5,6,7,8').split(',')}
    slot.fast9_active=False
    slot.fast9_choice={}
    slot.fast9_trials=[]
    slot.fast9_graph={}
    slot.extra16={}
    slot.pre16_active=False
    if slot.b not in widths:return
    assert attempts>=1
    for verify in (False,True):
        best=float(os.getenv('FAST9_GAIN','0.15'))
        for mode in modes:
            info,out=_probe9(slot,verify,mode,attempts)
            slot.fast9_trials.append(info)
            if info['eligible'] and info['gain_ms']>best:
                slot.fast9_choice[verify]=mode
                slot.fast9_graph[verify]=out
                best=info['gain_ms']
            del out
        if slot.b<=int(os.environ.get('PRE16_VERIFY_MAX' if verify else 'PRE16_MAX','0')):
            # Check against reference logits and all layers' written K,V cache.
            info,new=_probe9(slot,verify,'pre16',attempts)
            slot.fast9_trials.append(info)
            if info['eligible']:
                ref=slot.fast9_graph[verify][0] if verify in slot.fast9_graph else (slot.pg9 if verify else slot.pg)
                if compare16(slot,ref,new[0],verify,attempts):
                    slot.extra16[verify]=new
            del new
    slot.pg.replay()
    slot.engine.sync()
    print(json.dumps(dict(event='fast9_winner',b=slot.b,winners=slot.fast9_choice)),flush=True)

def compare16(slot,ref,new,verify,attempts):
    import time,json
    from statistics import median
    def clock(g):
        g.replay()
        slot.engine.sync()
        begin=time.perf_counter()
        for _ in range(attempts):g.replay()
        slot.engine.sync()
        return 1.e3*(time.perf_counter()-begin)/attempts
    a=[];b=[]
    for i in range(5):
        if i%2:b.append(clock(new));a.append(clock(ref))
        else:a.append(clock(ref));b.append(clock(new))
    win=sum(x>y for x,y in zip(a,b))>=4 and median(a)-median(b)>.08
    print(json.dumps(dict(event='select16',width=slot.b,verify=verify,old=a,new=b,winner=win)),flush=True)
    ref.replay()
    slot.engine.sync()
    return win

def on16(slot,verify):
    return bool(getattr(slot,'pre16_active',False) and verify in slot.extra16)
def pick16(slot,verify):
    return slot.extra16[verify] if on16(slot,verify) else slot.fast9_graph[verify]
def choose9(slot,verify):
    return on16(slot,verify) or bool(getattr(slot,'fast9_active',False) and verify in slot.fast9_graph)
