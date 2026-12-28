"""A bounded two-stage pipeline for complete Whisper recordings. No speculative tokens.
The logical request clock starts before PCM extraction, including the lookahead batch.
Corrections, padding, position embeddings and stopping rules match the source engine.
"""
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter as now
import json,hashlib,math,os,sys
from pack import group,key,digest,SRC

from host18 import Scores18
SELF=Path(__file__).resolve()
def save(path,meta):
    path.write_text(json.dumps(meta,indent=2,default=str),encoding='utf8')
def stamp(acc):
    ev=acc.Event(enable_timing=True)
    ev.record(acc.current_stream())
    return ev
def interval(a,b):
    v=float(a.elapsed_time(b))
    if not (math.isfinite(v) and 0<=v<600000):raise ArithmeticError('Invalid device event')
    return v

"""Short-support STFT and exact silence reconstruction for the 3-window offline schedule."""
import os

def steps17(s):
    return {672:1200,1056:2000,1500:3000}[s]

def unpack17(n):
    # Conv2 output i sees Mel 2i-2 ... 2i+2. The last output uses right zero
    # padding of conv1, so retain its dedicated shortened-boundary counterpart.
    assert n in (1200,2000)
    w=n//2
    return list(range(w-1))+[w-2]*(1500-w)+[w-1]

def make_pcm17(np,x,pcm,n):
    assert n in (1200,2000,3000)
    assert x.shape==(len(pcm),160*n+400)
    x.fill(0.)
    for i,z in enumerate(pcm):
        assert z.dtype==np.float32 and z.ndim==1 and 0<len(z)<=480000
        if n<3000:assert len(z)<=(n-6)*160-200
        x[i,200:200+len(z)]=z
    end=200+160*n
    x[:,:200]=x[:,400:200:-1]
    x[:,end:]=x[:,end-2:end-202:-1]

def mel17(t,fe,raw,n):
    b=raw.shape[0]
    frames=raw.unfold(1,400,160)[:,:n].contiguous()
    # The staging matrix is a private copy; pending operations in the same stream
    # consume only 'frames'. No write-back to the source audio or global tensors.
    raw.zero_()
    c=frames.view(-1,400)@fe.weights
    re,im=c.split(201,dim=-1)
    power=t.addcmul(re.square(),im,im)
    log=(power@fe.mel).view(b,n,128)
    log.clamp_min_(1.e-10).log10_()
    # Omitted windows have log10(1e-10)=-10. The cropped input already
    # contains silence, and max over the original 3,000 frames is unchanged.
    floor=log.view(b,-1).amax(dim=1).view(b,1,1)-8.
    y=t.maximum(log,floor)
    return y.add_(4.).mul_(.25).transpose(1,2).contiguous()

def expand17(t,x):
    if x.size(-1)==3000:return x
    assert x.size(-1) in (1200,2000)
    return t.cat((x,x[:,:,-1:].expand(-1,-1,3000-x.size(-1))),-1).contiguous()

class Front17:
    def __init__(self,eng,tile,stream):
        self.eng=eng
        self.t=t=eng.torch
        self.s=stream
        self.tile=tile
        self.fe=eng.fe
        self.cap=tile*480400
        assert self.fe.variant=='view' and eng.device=='npu'
        assert eng._encoder_opt.cfg['conv']=='native'
        self.depth=int(os.getenv('FRONT17_DEPTH','2'))
        assert 1<=self.depth<=4
        self.pool=[t.empty(self.cap,dtype=t.float32,device='cpu').pin_memory('npu') for _ in range(self.depth)]
        self.events=[None]*self.depth
        self.device=t.empty(self.cap,dtype=t.float32,device=eng.device)
        self.next=0
        self.methods={}
        self.ledger={}
        self.calls={}
        self.blocking=os.getenv('FRONT17_SYNC','0')=='1'
        enc=eng._encoder_opt
        enc.restore17={n//2:t.tensor(unpack17(n),device=eng.device,dtype=t.long) for n in (1200,2000)}

    def drain(self):
        self.s.synchronize()
        for x in self.pool:x.numpy().fill(0.)
        self.events=[None]*self.depth

    def short(self,pcm,n):
        j=self.next
        self.next=(j+1)%self.depth
        if self.events[j] is not None:self.events[j].synchronize()
        b=len(pcm)
        assert b==self.tile
        width=n*160+400
        host=self.pool[j][:b*width].view(b,width)
        make_pcm17(self.eng.np,host.numpy(),pcm,n)
        dev=self.device[:b*width].view(b,width)
        dev.copy_(host,non_blocking=True)
        e=self.eng.acc.Event(enable_timing=False)
        e.record(self.eng.acc.current_stream())
        self.events[j]=e
        y=mel17(self.t,self.fe,dev,n).to(dtype=self.eng.dtype)
        if self.blocking:self.s.synchronize()
        return y

    def dense(self,pcm):
        ft=self.fe(pcm,sampling_rate=16000,return_tensors='pt',padding='max_length',truncation=False)
        return ft.input_features.contiguous().to(device=self.eng.device,dtype=self.eng.dtype)

    def get(self,pcm,s):
        tag=self.methods[s]
        ck=f'{s}:{tag}'
        self.calls[ck]=self.calls.get(ck,0)+1
        if tag=='legacy':return self.dense(pcm)
        n=3000 if tag=='stream' else steps17(s)
        x=self.short(pcm,n)
        return expand17(self.t,x) if tag=='mel' else x

    def audit(self,rows,schedule):
        # Do not retain inputs, Mel matrices or encoder outputs after validation.
        # One numerical comparison per real tile, on the same inputs, same dtype.
        t=self.t
        enc=self.eng._encoder_opt
        mode=os.getenv('FRONT17_MODE','auto')
        assert mode in ('auto','mel','stream','legacy')
        for i,s in enumerate(schedule):
            n=steps17(s)
            group=rows[200*i:200*(i+1)]
            rec=self.ledger.setdefault(s,dict(rows=0,batches=0,frames=n,mel_mismatch=0,conv_mismatch=0,
                max_mel_abs=0.,max_conv_abs=0.,stream_mismatch=0,original_positions=1500))
            for start in range(0,200,self.tile):
                pcm=[self.eng.np.frombuffer(x.pcm,dtype='<i2').astype('float32')/32768
                     for x in group[start:start+self.tile]]
                assert len(pcm)==self.tile
                ref=self.dense(pcm)
                y=self.short(pcm,n)
                z=expand17(t,y)
                assert ref.shape==z.shape==(self.tile,128,3000)
                # Compare all 3000 Mel values per bin after the service FP16 cast.
                if not t.equal(ref,z):
                    rec['mel_mismatch']+=int((ref!=z).sum().item())
                    rec['max_mel_abs']=max(rec['max_mel_abs'],float((ref-z).abs().max().item()))
                if n<3000:
                    checkfull=self.short(pcm,3000)
                    if not t.equal(ref,checkfull):
                        rec['stream_mismatch']+=int((ref!=checkfull).sum().item())
                    del checkfull
                else:rec['stream_mismatch']=rec['mel_mismatch']
                left=enc.frontend(ref);right=enc.frontend(y)
                assert left.shape==right.shape==(self.tile,1500,1280)
                if not t.equal(left,right):
                    rec['conv_mismatch']+=int((left!=right).sum().item())
                    rec['max_conv_abs']=max(rec['max_conv_abs'],float((left-right).abs().max().item()))
                rec['rows']+=len(pcm);rec['batches']+=1
                del left,right,ref,y,z,pcm
        self.drain()
        for s,rec in self.ledger.items():
            if mode=='legacy':tag='legacy'
            elif rec['mel_mismatch'] or s==1500 or mode=='stream':
                tag='legacy' if rec['stream_mismatch'] else 'stream'
            elif rec['conv_mismatch'] or mode=='mel':tag='mel'
            else:tag='mel_conv'
            self.methods[s]=tag
            rec['chosen']=tag
            rec['tested_mel_elements']=rec['rows']*3000*128
            rec['tested_positioned_conv_elements']=rec['rows']*1500*1280
        assert sum(x['rows'] for x in self.ledger.values())==1000
        print('FRONT17_AUDIT',self.ledger,flush=True)
        return self.ledger


"""Grouped FP16 QKV projections. This module is embedded into the R18 driver."""
import os

class Group18:
    def __init__(self,eng,schedule,enabled):
        opt=eng._encoder_opt
        self.t=eng.torch
        self.tn=opt.quant10.tn
        self.tier=tuple(sorted(set(schedule)))
        self.tile=10
        self.nblocks=len(opt.enc.layers)
        self.enabled=enabled
        self.phase='off'
        self.calls={s:[0]*self.nblocks for s in self.tier}
        self.probed={s:[0]*self.nblocks for s in self.tier}
        self.valid={s:[False]*self.nblocks for s in self.tier}
        self.checks={}
        self.banks=[]
        self.expected={s:schedule.count(s)*(200//self.tile) for s in self.tier}
        assert self.tier==(672,1056,1500) and self.nblocks==32
        assert opt.cfg['stage']=='flat' and not opt.cfg['qkv'] and not opt.cfg['graph']
        assert opt.cfg['layout']=='BSH' and opt.cfg['conv']=='native' and opt.variant=='pair'
        assert all(q is None for q in opt.qkv)
        assert tuple(opt.quant10.ops)==('fc1',) and not opt.quant10.calibrating
        if not enabled:return
        for layer in opt.enc.layers:
            sa=layer.self_attn
            assert sa.k_proj.bias is None
            ws=[p.weight.t() for p in (sa.q_proj,sa.k_proj,sa.v_proj)]
            bs=[sa.q_proj.bias,self.t.zeros_like(sa.q_proj.bias),sa.v_proj.bias]
            assert all(v.shape==(1280,1280) and v.stride()==(1,1280) for v in ws)
            assert all(v.shape==(1280,) and v.is_contiguous() for v in bs)
            assert all(v.dtype==self.t.float16 for v in ws+bs)
            self.banks.append((ws,bs))

    def project(self,i,x,sa):
        b,s,d=x.shape
        assert b==self.tile and d==1280 and x.dtype==self.t.float16
        auditing=self.phase=='audit'
        if not auditing and not self.valid[s][i]:
            return sa.q_proj(x),sa.k_proj(x),sa.v_proj(x)
        # Preserve the NT view, stride and repeated x address of probe17c.
        h=x.view(-1,1280)
        weights,biases=self.banks[i]
        parts=self.tn.npu_grouped_matmul([h,h,h],weights,bias=biases,split_item=0,group_type=-1)
        assert len(parts)==3
        if not auditing:
            self.calls[s][i]+=1
            return parts[0].view_as(x),parts[1].view_as(x),parts[2].view_as(x)
        assert all(y.shape==h.shape and y.dtype==h.dtype and y.is_contiguous() for y in parts)
        out=tuple(y.view_as(x) for y in parts)
        ref=sa.q_proj(x),sa.k_proj(x),sa.v_proj(x)
        same=[self.t.equal(u,v) for u,v in zip(out,ref)]
        self.probed[s][i]+=1
        self.valid[s][i]=all(same)
        self.checks[s]['qkv_equal'].append(same)
        if self.valid[s][i]:return out
        # Keep native FP16 for a rejected layer and feed the next layer identical inputs.
        return ref

    def audit(self,eng,rows,select,schedule):
        if not self.enabled:return
        opt=eng._encoder_opt
        for s in self.tier:
            start=schedule.index(s)*200
            part=rows[start:start+self.tile]
            assert len(part)==self.tile
            pcm=[eng.np.frombuffer(z.pcm,dtype='<i2').astype('float32')/32768 for z in part]
            select(s)
            data=eng.fe(pcm,sampling_rate=16000,return_tensors='pt',padding='max_length',truncation=False)
            feat=data.input_features.contiguous().to(device=eng.device,dtype=eng.dtype)
            assert feat.shape==(10,128,3000)
            opt.group18=None
            ref=eng.run_encoder(feat)
            self.checks[s]=dict(first_row=start,rows=self.tile,qkv_equal=[],layout='nt',
                                qkv_elements=self.tile*s*1280*self.nblocks*3)
            self.phase='audit'
            opt.group18=self
            got=eng.run_encoder(feat)
            assert ref.shape==got.shape==(self.tile,s,1280)
            same=self.t.equal(ref,got)
            assert self.probed[s]==[1]*self.nblocks
            if not same:self.valid[s]=[False]*self.nblocks
            self.checks[s].update(encoder_equal=same,selected_layers=[i for i,x in enumerate(self.valid[s]) if x])
            print('GMM18_AUDIT',s,'full_equal',same,'selected',sum(self.valid[s]),flush=True)
            del ref,got,feat,part,data,pcm
        select(False)
        self.phase='measure'
        assert sum(sum(v) for v in self.valid.values())>0,'No grouped path passed validation'

    def result(self):
        expected={s:[self.expected[s] if valid else 0 for valid in self.valid[s]] for s in self.tier}
        assert self.calls==expected
        calls={s:sum(self.calls[s]) for s in self.tier}
        n=sum(calls.values())
        opportunities=sum(self.expected.values())*self.nblocks
        assert opportunities==3200 and (n>0)==self.enabled
        return dict(layout='nt' if self.enabled else 'native',tile=self.tile,weight_stride=[1,1280],
                    op='npu_grouped_matmul',group_type=-1,split_item=0,dtype='float16',
                    projection_count=3,checks=self.checks,measured_per_layer=self.calls,
                    measured_per_shape=calls,measured_gmm_calls=n,measured_gmm_projections=n*3,
                    expected_slots=opportunities,native_b10_calls=opportunities-n,
                    excludes_calibration_warmup_audit_and_singleton_retries=True)


PARENT_SHA18='925407c4a02df23cb95f58f2025ec44de9279e9f427b2f6d1b0a5f3afcd37fe1'
PROBE_SHA18='4a783bdf2799a7cb1911a99f6916c006ad83e80772c46fb15a56c528f1b5a1fe'
ORDER18='1768c200ea3b11cb3d28c3d769bf771a51561863e6208c9de94c0f4671cfcf1c'
CAL18='8a5d26502115e59dbb640b897882bc7f70dec37437f821766aa7a32ac758a10b'

def encode(eng,items,stream,bid,dst):
    from whisper_backend import prefix
    a=eng.acc
    np=eng.np
    before=now()
    pcm=[np.frombuffer(x.pcm,dtype='<i2').astype('float32')/32768 for x in items]
    ps=[prefix(eng.vocab,x.lang) for x in items]
    assert all(len(k)==4 and k[1] is not None for k in ps)
    with a.stream(stream):
        if getattr(eng,'front17',None) is not None:
            x=eng.front17.get(pcm,eng.frames14)
            assert x.shape[:2]==(10,128) and x.shape[-1] in (1200,2000,3000)
        else:
            ft=eng.fe(pcm,sampling_rate=16000,return_tensors='pt',padding='max_length',truncation=False)
            x=ft.input_features.contiguous().to(device=eng.device,dtype=eng.dtype)
            if tuple(x.shape)!=(len(items),128,3000):raise ValueError('full audio window required')
            # The frontend owns a single staging area. Its asynchronous copies must
            # be complete before that buffer is reused. No other batch has started
            # decoding when this short, per-encoder-stream barrier is called.
            stream.synchronize()
        fs=now()
        mark=stamp(a)
        out=eng.run_encoder(x)
        # NPUGraph replays into a persistent address. Preserve the result until
        # decoder prefill has consumed it, even when the next graph has started.
        if not hasattr(eng,'ref16'):
            assert out.shape[1]==1500
            eng.max16.append(out.abs().amax(dim=1))
        hs=dst.copy_(compress16(eng.torch,out))
        last=stamp(a)
    return SimpleNamespace(items=items,bid=bid,ps=ps,hs=hs,begin=before,features=fs-before,
                           first=mark,last=last,stream=stream,submitted=now())

import os
ET=int(os.getenv('ENC200_TILE','10'))
assert ET==10
NG=200//ET
import os
LOOP17=os.getenv('LOOP17','none')
assert LOOP17 in ('none','late','both')

def cycle17(ids):
    # Match the existing online criterion between periodic EOS checks.
    for period in range(1,7):
        repeated=max(4,(15+period)//period)*period
        if len(ids)<repeated:continue
        same=0
        for j in range(period,len(ids)):
            same=same+1 if ids[j]==ids[j-period] else 0
            if same+period>=repeated:
                return (j+1,period)
    return None
def add17(token_rows,pending):
    paid={i for i,_ in pending}
    events={}
    for j,(ids,done) in enumerate(token_rows):
        if j in paid or not done:continue
        match=cycle17(ids)
        if not match:continue
        step,k=match
        events[j]=dict(reason='post_eos_period',start=step-max(4,(15+k)//k)*k,period=k)
        pending.append((j,step))
    assert len(pending)==len({i for i,_ in pending})
    return events

PLAN16={1500: (1460, 300, 0), 1056: (980, 216, 37), 672: (580, 120, 69)}
MAP16={i:i-n for i,(split,n,g) in PLAN16.items()}
def compress16(t,x):
    b,s,d=x.shape
    split,n,g=PLAN16[s]
    pairs=split//2
    xp=x[:,:split].reshape(b,pairs,2*d)
    # All pairs are disjoint. One permutation gives both selected pairs and the
    # complement with no host read, no tie ambiguity and no dynamic output size.
    a,bv=xp[:,:,:d].float(),xp[:,:,d:].float()
    inv=t.rsqrt(((a*a).sum(-1)*(bv*bv).sum(-1)).clamp_min(1e-16))
    dist=-(a*bv).sum(-1)*inv
    order=t.topk(dist,pairs,dim=1,largest=False,sorted=True).indices
    ix=order+t.arange(b,dtype=order.dtype,device=x.device)[:,None]*pairs
    arranged=xp.reshape(-1,2*d).index_select(0,ix.reshape(-1)).view(b,pairs,2*d)
    merged=arranged[:,:n].reshape(b,n,2,d).mean(2)
    left=arranged[:,n:].reshape(b,split-2*n,d)
    return t.cat((left,merged,x[:,split:]),dim=1)


def pair(eng,items,stream,bid):
    assert len(items)==200
    frames=MAP16[getattr(eng,'frames14',1500)]
    before=now()
    root=next((v for v in eng.slots.values() if v.b==200 and
               getattr(v,'penc',None) is not None and v.penc.shape[1]==frames),None)
    with eng.acc.stream(stream):
        if root is None:
            hs=eng.torch.empty((200,frames,1280),device=eng.device,dtype=eng.dtype)
        else:
            hs=root.penc
            assert hs.is_contiguous() and tuple(hs.shape)==(200,frames,1280)
    seq=[encode(eng,items[j:j+ET],stream,bid*NG+j//ET,hs[j:j+ET]) for j in range(0,200,ET)]
    with eng.acc.stream(stream):
        last=stamp(eng.acc)
    return SimpleNamespace(items=items,bid=bid,ps=[p for part in seq for p in part.ps],hs=hs,begin=before,
        features=sum(part.features for part in seq),first=seq[0].first,last=last,
        stream=stream,submitted=now(),join=seq[-1].last,second_s=seq[1].begin,
        parts=tuple((part.first,part.last) for part in seq))

PLAN14=(672, 672, 1056, 1056, 1500)
LAYOUT14={672: (580, 69, 13, 23), 1056: (980, 37, 13, 39)}

def schedule200(items,method,full_only):
    # Identical request ordering for early15 and its full-context control.
    # No hypothesis, target, token count or execution trace is visible here.
    assert method=='lang' and len(items)==1000
    rank={'en':0,'pcm':0,'ha':1,'ig':2,'yo':2}
    shortest=sorted(items,key=lambda x:len(x.pcm))
    def within(tier):
        # Group membership uses ascending duration inside language families.
        # Only after fixing membership, order each physical batch longest first.
        part=sorted(tier,key=lambda x:(rank[x.lang],len(x.pcm)))
        return [x for j in range(0,len(part),200)
                for x in sorted(part[j:j+200],key=lambda x:-len(x.pcm))]
    rows=[]
    for frame in sorted(set(PLAN14)):
        pos=len(rows)
        rows.extend(within(shortest[pos:pos+PLAN14.count(frame)*200]))
    return rows

def warm_pair(eng,items):
    with eng.torch.inference_mode():
        eng.max16=[]
        task=pair(eng,items,eng.acc.current_stream(),0)
        task.last.synchronize()
        eng.acc.empty_cache()
        print('B200 staging',int(eng.acc.memory_allocated()),flush=True)
        eng.lengths=[len(i.pcm) for i in items]
        if not hasattr(eng,'ref16'):
            assert len(eng.max16)==NG
            order=sorted(range(200),key=lambda i:-eng.lengths[i])[:50]
            ref=eng.torch.cat(eng.max16,dim=0)
            eng.ref16=ref.index_select(0,eng.torch.tensor(order,device=ref.device))[:,None,:].contiguous()
            del eng.max16,ref
        out=eng.decode(task.hs,task.ps)
        eng.sync()
        assert len(out)==200 and all(e for _,e in out)
        root=next(x for x in eng.slots.values() if x.stats['batch']==200 and x.stats['frames']==task.hs.shape[1])
        assert root.b==200 and root.stats['prefill_calls']==1
        assert root.stats['prefill_checks']==133 and root.stats['prefix_replays']==1
        assert set(root.children)==set(eng.args.buckets)
        return out

def drive(jobs,launch,finish,parallel):
    if not jobs:raise ValueError('empty benchmark')
    live=launch(0)
    for bid in range(len(jobs)):
        # CPU blocks only on the current encoder. The lookahead encoder shares
        # no mutable outputs, graph slot, attention cache or token ids with it.
        live.last.synchronize()
        if live.bid!=bid:raise RuntimeError('pipeline order')
        repeat=bid+1<len(jobs)
        nxt=launch(bid+1) if repeat and parallel else None
        finish(live)
        if repeat:live=nxt if parallel else launch(bid+1)

def install(mode,method='lang',profile=None):
    import whisper_bench as wb
    import b2_fast
    if mode not in ('serial','overlap'):raise ValueError(mode)
    raw_bench=wb.bench
    begin24=[]
    def benchmark(a,engine=None):
        if a.mode!='whole' or a.rate or a.min_seconds or a.wait_ms or a.short or a.no_cache or a.dtype!='float16':
            raise ValueError('offline full FP16 only')
        assert a.check_every==4 and a.batch_size*(1+(mode=='overlap'))==a.concurrency
        a.host_output18=os.getenv('HOST18','proc')
        a.pipeline=mode
        a.r8={k:os.environ.get(k) for k in ('PREF8','BUCKET8','BUCKET8_DMA','F_ATTN','F_FFN','S_ATTN','S_FFN','MASS8','FUSE7','COMPACT_LAYER')}
        print('R8',a.r8,flush=True)
        a.timing_method='events, per-stream encoder and decoder, monotonic end-to-end'
        a.pipeline_sha256=digest(SELF)
        a.packing_sha256=digest(SRC)
        assert engine is not None and a.batch_size==200 and a.warmup==200
        assert a.requests==1000 and mode=='serial' and profile is None
        a.encoder_batch=ET
        a.packing_width=50
        a.decoder_batch=200
        a.self_splits={} if os.getenv('SINGLE8','1')=='1' else {w:[w//2,w//2] for w in [200]+list(a.buckets) if w>64}
        a.wide_layernorm='native_npu_add_layer_norm'
        a.pair_mode='B200_adaptive14_group_language_within_length_tier'
        a.decoder_slots=max(a.decoder_slots,4)
        a.packing_width=200
        a.combo=os.environ['COMBO_MODE']
        assert a.combo in ('full','early15')
        a.mass_policy=dict(compress_from=int(os.environ.get('COMPACT_LAYER','0')),retry_width=1,
            frames14=PLAN14,layout14=LAYOUT14,guard=6,phase='before_encoder_0',encoder_policy=os.environ['MASS8'])
        assert a.mass_policy['compress_from']==0 and a.max_tokens==256 and a.seed==1217
        import bucket8
        assert tuple(a.buckets)==bucket8.WIDE
        saved=engine.infer
        calls=[]
        def warm(items):
            assert not calls and len(items)==200
            begin24.append(now())
            calls.append(True)
            # Restore the original bound method for singleton retries.
            engine.infer=saved
            import enc_opt
            enc_opt.calibrate10(engine,items,a.combo)
            a.quantization10=engine._encoder_opt.quant10.stats
            return warm_pair(engine,items)
        engine.infer=warm
        try:
            result=raw_bench(a,engine)
        finally:
            engine.infer=saved
        assert len(calls)==1
        return result
    wb.bench=benchmark
    # Imported benchmark symbol in the decoder modules is bound on import.
    for name in ('b2_fast','decoder_opt','adaptive'):
        if name in sys.modules:sys.modules[name].bench=benchmark
    def replay(eng,items,a,emit,log_batch):
        if eng.ct or eng.original or not eng.acc or a.seed!=1217 or a.requests>len(items):
            raise ValueError('replay inputs')
        acc=eng.acc
        torch=eng.torch
        b=a.batch_size
        assert a.requests%b==0 and a.warmup>=b
        if profile:
            with torch.inference_mode():profile(eng,items[:b],a.out)
        acc.synchronize()
        stage=acc.Stream() if mode=='overlap' else acc.current_stream()
        root=acc.current_stream()
        if mode=='overlap':stage.wait_stream(root)
        def select(size):
            opt=eng._encoder_opt
            opt.compress_from=0
            compressed_cross=bool(size)
            size=size or 1500
            eng.frames14=size
            opt.keep_to,_,opt.pool_stride,_=LAYOUT14.get(size,(0,0,7,0))
            opt.use_mass=size!=1500
            eng.protect_loops=opt.use_mass or (compressed_cross and LOOP17=='both')
        def eligible(batch,size):
            return len(batch)==200 and (size==1500 or all(len(x.pcm)<=(LAYOUT14[size][0]-6)*640 for x in batch))
        def trim():
            import gc
            acc.synchronize()
            gc.collect()
            acc.empty_cache()
            print('Root bytes allocated / reserved',int(acc.memory_allocated()),int(acc.memory_reserved()),flush=True)
        warm=[]
        full_only=a.combo=='full'
        if not full_only:
            trim()
            with torch.inference_mode():
                for frame in sorted(LAYOUT14,reverse=True):
                    warm=sorted(items[:a.requests],key=lambda x:len(x.pcm))[:b]
                    assert eligible(warm,frame)
                    print('WARM14',frame,flush=True)
                    try:
                        select(frame)
                        warm_pair(eng,warm)
                    finally:
                        select(False)
                    trim()
                del eng._switch200
        with torch.inference_mode():
            eng.infer(items[:1])
        select(False)
        trim()
        acc.synchronize()
        shapes=[slot.stats for slot in eng.slots.values()]
        expected={(200,MAP16[n]) for n in ((1500,) if full_only else PLAN14)}|{(1,1500)}
        assert {(x['batch'],x['frames']) for x in shapes}==expected
        assert all(x['prefill_checks']==133 and x['prefill_calls']==1 for x in shapes)
        prior={k:v.stats['prefill_calls'] for k,v in eng.slots.items()}
        save(a.out/'warm_stats.json',dict(shapes=shapes,warm_full=key(items[:a.warmup]),
             warm_short=key(warm) if warm else None,warm_singleton=key(items[:1]),
             peak_allocated_bytes=int(acc.max_memory_allocated()),peak_reserved_bytes=int(acc.max_memory_reserved())))
        assert ET==10 and not full_only and LOOP17=='none'
        assert os.environ['GMM18'] in ('0','1') and os.environ['FRONT18'] in ('0','1')
        assert tuple(PLAN14)==(672,672,1056,1056,1500)
        assert [MAP16[k] for k in PLAN14]==[552,552,840,840,1200]
        assert eng._encoder_opt.quant10.stats['banks']['1500']['calibration_sha256']==CAL18
        before18=now()
        rows18=schedule200(items[:a.requests],method,full_only)
        assert key(rows18)==ORDER18
        helper17=None
        with torch.inference_mode():
            if os.environ['FRONT18']=='1':
                helper17=Front17(eng,ET,stage)
                st17=now()
                checks17=helper17.audit(rows18,PLAN14)
                a.front17=dict(implementation='stationary_tail',checks=checks17,audit_s=now()-st17,
                               slots=helper17.depth,blocking=helper17.blocking)
                save(a.out/'front17.json',a.front17)
            group18=Group18(eng,PLAN14,os.environ['GMM18']=='1')
            group18.audit(eng,rows18,select,PLAN14)
            if helper17 is not None:eng.front17=helper17
            acc.synchronize()
        del rows18
        proof18=dict(parent_sha256=PARENT_SHA18,probe_sha256=PROBE_SHA18,order=ORDER18,
                     control='cos17a',enabled=group18.enabled,front18=helper17 is not None,
                     calibration_sha256=CAL18,audit_s=now()-before18)
        a.grouped18=proof18
        save(a.out/'audit18.json',dict(proof18,checks=group18.checks))
        import rank19
        spec19=rank19.measure(eng)
        save(a.out/'rank19.json',spec19)
        marks10=dict(eng._encoder_opt.quant10.stats['calls'])
        pre24=dict(
            calibration_and_warmup_s=now()-begin24.pop(),
            pre_reset_peak_allocated_bytes=int(acc.max_memory_allocated()),
            pre_reset_peak_reserved_bytes=int(acc.max_memory_reserved()))
        save(a.out/'pre24.json',pre24)
        acc.reset_peak_memory_stats()
        retries=[]
        base=b2_fast.FastStep.prefill
        stamps=[]
        def measured(step,*args,**kw):
            if step.b!=b:return base(step,*args,**kw)
            stamps.append(stamp(acc))
            scores=base(step,*args,**kw)
            stamps.append(stamp(acc))
            return scores
        b2_fast.FastStep.prefill=measured
        print('BEGIN B200 measured',int(acc.memory_allocated()),flush=True)
        import prefetch34
        arm34=os.getenv('R34_ARM','P')
        assert arm34 in ('P','C','B') and os.environ['ACTIVE23']=='oldx4'
        router34=None
        t0=now()
        rows=schedule200(items[:a.requests],method,full_only)
        batches=[rows[i:i+b] for i in range(0,len(rows),b)]
        group_s=now()-t0
        assert sorted(map(id,rows))==sorted(map(id,items[:a.requests]))
        assert len(batches)==5 and all(len(g)==b for g in batches)
        allowed=[i for i,n in enumerate(PLAN14) if n!=1500]
        keys=(1500,)*5 if full_only else PLAN14
        assert key(items[:a.requests])=='0842d6ef0263cb11b0eb78d7dc50282d45ba1f6980c3826da0f8382c608160ac'
        assert len({x.audio_sha256 for x in rows})==len({x.id for x in rows})==1000
        assert all(eligible(g,s) for g,s in zip(batches,PLAN14))
        enabled=[s!=1500 for s in keys]
        short_ids=[i for i,v in enumerate(enabled) if v]
        def launch(i):
            select(keys[i])
            task=(pair(eng,batches[i],stage,i) if router34 is None else
                  router34.launch(i,batches[i]))
            assert len(task.parts)==NG and int(task.hs.shape[1])==MAP16[keys[i]]
            assert any(task.hs is v.penc for v in eng.slots.values() if v.b==200)
            return task
        def finish(task):
            i=task.bid
            stamps.clear()
            eng.lengths=[len(row.pcm) for row in task.items]
            tick=now()
            h0=stamp(acc)
            token_rows=(eng.decode(task.hs,task.ps) if router34 is None else
                        router34.decode(i,task.hs,task.ps,batches[i+1] if i+1<len(batches) else None))
            h1=stamp(acc)
            root.synchronize()
            if len(stamps)!=2 or len(token_rows)!=b:raise ValueError('missing prefill or rows')
            decoded=now()
            pending=list(eng.retry_rows)
            late17=add17(token_rows,pending) if LOOP17!='none' else {}
            select(False)
            assert len(dict(pending))==len(pending)
            assert all(0<=j<b for j,n in pending)
            results=[]
            for (ids,eos),pr in zip(token_rows,task.ps,strict=True):
                text=eng.tok.decode(ids,skip_special_tokens=True).strip()
                results.append(dict(text=text,tokens=ids,prompt=pr,auto_language=False,
                              language_token=eng.tok.id_to_token(pr[1]),eos=eos))
            retry_ms=0.
            for j,n in pending:
                t=now()
                fixed,detail=eng.infer([task.items[j]])
                acc.synchronize()
                elapsed=1000*(now()-t)
                retry_ms+=elapsed
                retries.append(dict(batch=i,row=j,seq=i*b+j,id=task.items[j].id,step=n,
                    trigger17=late17.get(j),initial=results[j],final=fixed[0],retry_width=1,encoder_keys=1500,
                    retry_ms=elapsed,metrics=detail))
                results[j]=fixed[0]
            end=now()
            pre=interval(stamps[0],stamps[1])
            dec=interval(stamps[1],h1)
            enc_parts=[interval(x,y) for x,y in task.parts]
            enc=sum(enc_parts)
            concat=interval(task.join,task.last)
            log_batch(dict(batch=i,batch_size=b,start_s=task.begin-t0,finish_s=end-t0,
                encoder_submit_s=task.submitted-t0,decode_start_s=tick-t0,decode_finish_s=decoded-t0,
                pipeline=mode,encoder_window_s=30,features_ms=1000*task.features,transfer_ms=0.,
                encoder_ms=enc,encoder_parts_ms=enc_parts,encoder_left_ms=sum(enc_parts[:NG//2]),encoder_right_ms=sum(enc_parts[NG//2:]),
                concat_ms=concat,penc_shared=True,second_start_s=task.second_s-t0,encoder_batch=ET,
                encoder_groups=list(range(i*NG,i*NG+NG)),prefill_ms=pre,incremental_ms=dec,decoder_ms=pre+dec,
                decode_setup_ms=interval(h0,stamps[0]),decoder_wall_ms=1000*(decoded-tick),
                early15=enabled[i],early17=enabled[i],encoder_keys=keys[i],cross_keys=int(task.hs.shape[1]),batch_retries=len(pending),
                late17=late17,retry_rows=[j for j,n in pending],retry_steps=[n for j,n in pending],retry_ms=retry_ms,
                output_ms=1000*(end-decoded)-retry_ms,batch_ms=1000*(end-task.begin)))
            output18.submit(i,task.begin,end,task.items,results,pending,
                            keys[i],int(task.hs.shape[1]),enabled[i])
        output18=Scores18(wb,emit)
        try:
            output18.start()
            with torch.inference_mode():
                if arm34!='P':
                    router34=prefetch34.Stage(eng,arm34,root,select,keys,t0,sys.modules[__name__])
                for i in range(len(batches)):
                    task=launch(i)
                    task.last.synchronize()
                    finish(task)
                    del task
                if router34 is not None:router34.close()
            acc.synchronize()
            if helper17 is not None:helper17.drain()
            output18.finish(len(batches),len(rows))
            wall=now()-t0
        finally:
            b2_fast.FastStep.prefill=base
            try:
                if router34 is not None and not router34.closed:router34.close()
            finally:
                output18.abort()
                select(False)
        route34=(router34.report() if router34 is not None else dict(arm='P',offline_only=True,
                    windows=[],handoffs=[],fallbacks=[],gate='original',private_bytes=0,peak_admitted=b,
                    max_outstanding=0,reclaimed=True))
        route34.update(source=digest(Path(prefetch34.__file__)),wall_s=wall,decoder_pipeline=mode,
                       note='parent decoder is serial; future encoder overlap is accounted for separately')
        save(a.out/'route34.json',route34)
        print('P34 ROUTE',arm34,len(route34['windows']),route34['peak_admitted'],flush=True)
        info=dict(route34=route34,host18=output18.stats,output_in_wall=True,async_cpu_wer=bool(output18.count),
                  method=method,source=digest(SRC),order=key(rows),original=key(items[:a.requests]),
            warm_order=key(items[:a.warmup]),group_s=group_s,group_in_wall=True,arrival='all_audio_ready_before_service',
            pipeline=mode,driver=digest(SELF),feature_clock='includes staging and transfer',
            logical_batch=b,peak_admitted=route34['peak_admitted'],wall_s=wall)
        # Logical B50 groups are contiguous slices of the new schedule, not
        # intact language-only packs. Store every old row index for an exact audit.
        original=group(items[:a.requests],50,method)
        assert key(original)=='edc3eab17aa886336743738b07da663a21a35f75be97826538f64c8dc43fb87a'
        traditional={x.id:i for i,x in enumerate(original)}
        permutation=[traditional[x.id] for x in rows]
        assert sorted(permutation)==list(range(1000))
        order=list(range(20))
        info.update(original_lang_B50_order=key(original),original_lang_B50_row_indices=permutation,
                    d1_pre=pre24,active23=os.environ['ACTIVE23'],source_kind='rank19',rank19=spec19,loop17=LOOP17,similarity16='cos',cross_keys=[MAP16[q] for q in keys],merges16=PLAN16,decoder_placement='duration',frames14=keys,plan14=PLAN14,layout14=LAYOUT14,
                    selected_rows=len(short_ids)*200,maximum_s=[max(len(x.pcm) for x in g)/32000 for g in batches])
        info.update(combo=a.combo,source_order=key(rows),source_B50_ids=order,eligible_batches=allowed,
                    mass_batches=short_ids,mass_rows=len(short_ids)*b,full_rows=len(rows)-len(short_ids)*b,
                    retry_count=len(retries),retry_ms=sum(x["retry_ms"] for x in retries),retry_in_wall=True)
        with (a.out/'retries.jsonl').open('w',encoding='utf8') as fh:
            for r in retries:fh.write(json.dumps(r,ensure_ascii=False,default=str)+'\n')
        measured_calls=sum(v.stats['prefill_calls']-prior[k] for k,v in eng.slots.items() if v.b==200)
        info.update(encoder_batch=ET,packing_width=200,decoder_batch=200,encoder_calls=5*NG,
                    decoder_calls=5,decoder_prefills=measured_calls,
                    warmup_pairs=len(set(keys)),peak_allocated_bytes=int(acc.max_memory_allocated()),
                    peak_reserved_bytes=int(acc.max_memory_reserved()) if hasattr(acc,'max_memory_reserved') else None,
                    groups=[dict(batch=i,encoder_groups=list(range(i*NG,i*NG+NG)),source_B50_ids=order[4*i:4*i+4],
                               orders=[key(seq[z:z+50]) for z in range(0,200,50)],
                               ids=[x.id for x in seq]) for i,seq in enumerate(batches)])
        assert info['decoder_prefills']==5
        active=eng._encoder_opt.quant10
        expect={}
        for count in sorted(set(keys)):
            n_calls=keys.count(count)*(200//ET)
            for op in active.ops:
                if n_calls:expect[f'{count}:{op}']=n_calls*len(active.layers)
        used={k:v-marks10.get(k,0) for k,v in active.stats['calls'].items() if v>marks10.get(k,0)}
        assert used==expect, (used,expect)
        if helper17 is not None:
            assert sum(helper17.calls.values())==5*NG
            info['front17']=dict(a.front17,measured_calls=helper17.calls)
        assert info['source_order']==info['order']==ORDER18
        info['grouped18']=dict(proof18,**group18.result())
        save(a.out/'grouped18.json',info['grouped18'])
        print('GMM18_MEASURED',info['grouped18']['measured_per_shape'],
              'total',info['grouped18']['measured_gmm_calls'],'front',helper17 is not None,flush=True)
        info['quantized_projections_measured']=used
        print('STATIC10 measured',used,flush=True)
        save(a.out/'packing.json',info)
        if hasattr(eng,'_encoder_opt'):save(a.out/'encoder_runtime.json',eng._encoder_opt.meta)
        return wall
    wb.replay=replay
