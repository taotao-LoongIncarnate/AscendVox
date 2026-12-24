"""Offline EOS-based batch compaction for b2_fast, with shared KV views.

Only effective after a scheduled check. Inputs, outputs and all benchmark
request IDs remain in original order. Copy beside b2_fast.py and decoder_opt.py.
"""
from __future__ import annotations
import gc
import json
import sys
import traceback
from pathlib import Path

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
if not (HERE/'b2_fast.py').is_file():
    sys.path.insert(0,str(HERE.parent))
import b2_fast
from b2_fast import (FastStep,FastBackend,Backend,require,parser,validate,bench,
                     parity,sha,SRC,decoder_opt)

def shrink(dones,targets):
    """Keep surviving prefix rows in place. Fill holes only from the suffix."""
    alive=len(dones)-sum(dones)
    if not alive:
        return 0,[],[]
    target=next((n for n in sorted(targets) if alive<=n<len(dones)),len(dones))
    src=[j for j in range(target,len(dones)) if not dones[j]]
    holes=[j for j in range(target) if dones[j]]
    dst=holes[:len(src)]
    require(len(src)==len(dst),"No free KV slot")
    return target,src,dst

def spans(src,dst):
    # Consecutive rows with the same displacement need one contiguous copy.
    out=[]
    for i,j in zip(src,dst,strict=True):
        if out and out[-1][0]+out[-1][2]==i and out[-1][1]+out[-1][2]==j:
            out[-1][2]+=1
        else:
            out.append([i,j,1])
    return out

def reorder(seq,order):
    rows=[None]*len(order)
    for idx,value in zip(order,seq,strict=True):
        rows[idx]=value
    require(all(x is not None for x in rows),"Lost an input during internal permutation")
    return rows

def alias_layer(l,r,b):
    # The shape shrinks along the leading dimension only. No gathered KV
    # survives the transition. Each inner graph sees a stable storage address.
    l.keys=r.keys[:b]
    l.values=r.values[:b]
    l.max_batch_size=b
    l.num_heads=l.keys.shape[1]
    l.head_dim=l.keys.shape[-1]
    l.dtype=l.keys.dtype
    l.device=l.keys.device
    l.is_initialized=True
    require(l.keys.data_ptr()==r.keys.data_ptr() and l.values.data_ptr()==r.values.data_ptr(),
            "Expected a zero-copy view")


def _pack9(b,n,src,dst):
    if not (1<=n<b<=16 and 1<=len(src)==len(dst)<=min(b-n,n)):
        raise ValueError('invalid KV move geometry')
    si=di=0
    a,d=n-1,-1
    for r,(i,j) in enumerate(zip(src,dst,strict=True)):
        if not (a<i<b and d<j<n):
            raise ValueError('unsafe or unordered KV move')
        si|=i<<(4*r)
        di|=j<<(4*r)
        a,d=i,j
    return si,di


class _OnlineMove9:
    def __init__(self,root,meta):
        import ctypes as ct
        import sawrapper
        t=root.t
        self.meta=meta
        self.frames=root.stats['frames']
        assert root.p==4 and root.length==272 and 2<=root.b<=16 and self.frames in (288,500)
        assert root.a.move_mode=='rows' and getattr(root.a,'kv_bins','off')=='off'
        bank=tuple(v for k in (1,2) for slot in root.slots for v in (slot[k].keys,slot[k].values))
        ptrs=tuple(v.data_ptr() for v in bank)
        assert len(ptrs)==128 and ptrs==root.kv_ptrs==root.addresses()
        for k,v in enumerate(bank):
            assert v.shape==(root.b,20,272 if k<64 else self.frames,64)
            assert v.device==root.device and v.dtype==t.float16 and v.is_contiguous()
            assert 0<ptrs[k]<2**63 and ptrs[k]%32==0
        ranges=sorted((p,p+v.numel()*2) for p,v in zip(ptrs,bank))
        assert all(x[1]<=y[0] for x,y in zip(ranges,ranges[1:]))
        for child in root.children.values():
            assert child.kv_ptrs==ptrs==child.addresses()
        self.call=sawrapper.lib.movek9_launch
        self.call.argtypes=[ct.c_void_p]*3+[ct.c_int]*5+[ct.c_uint32]*2
        self.call.restype=ct.c_int
        self.bank=bank
        self.ptrs=ptrs
        self.stream=t.npu.current_stream()
        self.handle=self.stream.npu_stream
        controls=[0]*34
        for w in (root,*root.children.values()):
            assert w.ctrl19.numel()==36 and w.fin19.numel()==32
            assert w.input.data_ptr()==w.ctrl19.data_ptr()+128 and w.pos.data_ptr()==w.ctrl19.data_ptr()+256
            assert w.offset9.data_ptr()==w.ctrl19.data_ptr() and w.done.data_ptr()==w.fin19.data_ptr()
            assert not (w.ctrl19.data_ptr()%32 or w.fin19.data_ptr()%32)
            controls[2*w.b:2*w.b+2]=[w.ctrl19.data_ptr(),w.fin19.data_ptr()]
        self.ctrlptrs=controls
        self.table=t.tensor(ptrs+tuple(controls),dtype=t.long,device=root.device)
        self.index=t.empty(16,dtype=t.long,device=root.device)
        self.addr=(self.handle,self.table.data_ptr(),self.index.data_ptr())
        meta['tables']+=1

    def move(self,root,old,new,src,dst,take,c19=False):
        b,n=old.b,new.b
        si,di=_pack9(b,n,src,dst) if src else (0,0)
        if c19:
            assert self.ctrlptrs[2*b] and self.ctrlptrs[2*n] and 0<n<b
        if not (b<=root.b and old.kv_ptrs==self.ptrs==new.kv_ptrs):
            raise RuntimeError('changed KV root')
        if root.t.npu.current_stream().npu_stream!=self.handle:
            raise RuntimeError('changed KV owner stream')
        # prepare_graphs snapshots the replay counter for each new prefill.
        # Chains, early-ready and visible paths all count logical replay steps.
        physical=root.p+_steps9(root)-root._start9
        valid=physical+getattr(root,"_accepted_span9",0)
        if not 4<=valid<=272:raise RuntimeError('invalid live KV span')
        rc=self.call(*self.addr,b+16*int(c19),n,len(src),valid,self.frames,si,di)
        if rc:raise RuntimeError('movek9 rejected '+str(rc))
        idx=self.index[:n]
        meta=self.meta
        if meta['mode']=='check' and not meta['checked']:
            if idx.cpu().tolist()!=take or int(old.pos.item())!=physical:
                raise RuntimeError('movek9 index or length mismatch')
            for i,j in zip(src,dst,strict=True):
                for k,v in enumerate(self.bank):
                    end=valid if k<64 else self.frames
                    if not root.t.equal(v[i,:,:end],v[j,:,:end]):
                        raise RuntimeError(f'movek9 transfer mismatch plane {k} {i}->{j}')
            meta['checked']=True
            print('MOVEK9 checked',b,n,valid,self.frames,take,flush=True)
        unit=len(src)*64*20*64*2
        root.stats['self_copy_bytes']+=unit*valid
        root.stats['cross_copy_bytes']+=unit*self.frames
        meta['launches']+=1
        meta['rows']+=len(src)
        meta['bytes']+=unit*(valid+self.frames)
        return idx


def _steps9(root):
    return root.stats['steps']+sum(node.stats['steps'] for node in root.children.values())

class AdaptiveStep(FastStep):
    def __init__(self,engine,hs,prefix_len):
        super().__init__(engine,hs,prefix_len)
        self.children={}
        self.targets=tuple(n for n in engine.args.buckets if n<self.b)
        self.stats.update(children={},transitions={},moved_rows=0,alive_at_transition=0,
            cross_copy_bytes=0,self_copy_bytes=0,initial_positions=0,executed_positions=0,
            eos_checks=0,batches_completed=0)

    def child(self,hs,width):
        if width in self.children:
            return self.children[width]
        child=FastStep(self.engine,hs[:width],self.p)
        for i,((_,s,x),(_,ss,xx)) in enumerate(zip(self.slots,child.slots,strict=True)):
            alias_layer(ss,s,width)
            alias_layer(xx,x,width)
            child.cache.is_updated[i]=True
        child.kv_ptrs=child.addresses()
        child.stats.update(kv_bytes=0,shared_with_width=self.b)
        self.children[width]=child
        self.stats["children"][str(width)]=child.stats
        return child

    def prepare_graphs(self,hs):
        # FixedStep.capture() records at pos == p. Recording a child late in
        # the sequence would overwrite live states. Always capture immediately
        # after prefill, when only positions [0,p) belong to this utterance.
        if self.a.decoder_mode!='graph':
            return
        self.phase='child_capture'
        for width in self.targets:
            slot=self.child(hs,width)
            if slot.graph is None:
                slot.input.copy_(self.input[:width])
                slot.done.copy_(self.done[:width])
                slot.pos.fill_(self.p)
                # Child KV aliases parent prefix rows until an actual shrink.
                slot.offset9.copy_(self.offset9[:width])
                try:
                    slot.capture()
                except Exception as exc:
                    raise RuntimeError(f"Capture width={width}, phase={slot.phase}: {exc}") from exc


        meta9=getattr(self.engine,'_movek9',None)
        if meta9 is not None and meta9['mode']!='0' and self.targets:
            if not hasattr(self,'_dma9'):
                self._dma9=_OnlineMove9(self,meta9)
            self._start9=_steps9(self)

    def transition(self,old,new,src,dst,active):
        take=list(range(new.b))
        for i,j in zip(src,dst,strict=True):
            take[j]=i
        if getattr(self,'compact19',False):
            assert hasattr(self,'_dma9')
            self._dma9.move(self,old,new,src,dst,take,c19=True)
            self.engine.pipe18.meta['compact19']+=1
        elif src:
            self.phase='move_surviving_rows'
            require(min(src)>=new.b and max(dst)<new.b,"KV source and destination overlap")
            if hasattr(self,'_dma9'):
                idx=self._dma9.move(self,old,new,src,dst,take)
            else:
                pairs=spans(src,dst)
                if self.a.move_mode=='index':
                    ix=self.t.tensor(src,dtype=self.t.long,device=self.device)
                    iy=self.t.tensor(dst,dtype=self.t.long,device=self.device)
                for _,sl,cl in old.slots:
                    for layer,field in [(sl,'self_copy_bytes'),(cl,'cross_copy_bytes')]:
                        for data in (layer.keys,layer.values):
                            if self.a.move_mode=='index':
                                data.index_copy_(0,iy,data.index_select(0,ix))
                            else:
                                for i,j,count in pairs:
                                    data[j:j+count].copy_(data[i:i+count])
                            self.stats[field]+=len(src)*data[0].numel()*data.element_size()
                idx=self.t.tensor(take,dtype=self.t.long,device=self.device)
            new.input.copy_(old.input.index_select(0,idx))
            new.done.copy_(old.done.index_select(0,idx))
            new.offset9.copy_(old.offset9.index_select(0,idx))
        else:
            new.input.copy_(old.input[:new.b])
            new.done.copy_(old.done[:new.b])
            new.offset9.copy_(old.offset9[:new.b])
        if not getattr(self,'compact19',False):new.pos.copy_(old.pos)
        key=f"{old.b}->{new.b}"
        c=self.stats["transitions"]
        c[key]=c.get(key,0)+1
        self.stats["moved_rows"]+=len(src)
        self.stats["alive_at_transition"]+=active
        return take

    def run(self,hs,prompts):
        if not self.targets:
            before=self.stats['steps']
            result=super().run(hs,prompts)
            same=(self.stats['steps']-before+1)*self.b
            self.stats['initial_positions']+=same
            self.stats['executed_positions']+=same
            self.stats['batches_completed']+=1
            return result
        self.prefill(hs,prompts)
        self.prepare_graphs(hs)
        n=1
        now=self
        owners=list(range(self.b))
        history=[]
        start=0
        used=self.b
        while True:
            if n%self.a.check_every==0:
                self.phase='check_eos'
                self.stats['eos_checks']+=1
                # Same check cadence and one device-to-host read per check.
                # A few booleans replace the original scalar all-rows flag.
                if now.b>min(self.targets):
                    flags=now.done.cpu().tolist()
                    target,src,dst=shrink(flags,self.targets)
                    if target==0:
                        break
                    if target<now.b and n<self.a.max_tokens:
                        history.append((owners,now.tokens[self.p-1+start:self.p-1+n]))
                        start=n
                        new=self.child(hs,target)
                        take=self.transition(now,new,src,dst,len(flags)-sum(flags))
                        owners=[owners[k] for k in take]
                        now=new
                elif bool(now.done.all().item()):
                    break
            if n>=self.a.max_tokens:
                break
            if self.a.decoder_mode=='graph':
                if now.graph is None:
                    require(now is self and n==1,"Late capture would corrupt the KV prefix")
                    now.capture()
                self.phase=f'replay_{now.b}'
                now.graph.replay()
                now.stats["replays"]+=1
            else:
                self.phase=f'fixed_step_{now.b}'
                now.step()
            now.stats["steps"]+=1
            n+=1
            used+=now.b
        self.phase='restore_order'
        history.append((owners,now.tokens[self.p-1+start:self.p-1+n]))
        # Keep disjoint output tensors per width. One final readback restores
        # every original row, including those dropped at an earlier boundary.
        packed=self.t.cat([v.T.contiguous().view(-1) for _,v in history]).cpu().tolist()
        rows=[[] for _ in range(self.b)]
        offset=0
        for row_ids,v in history:
            nt=v.shape[0]
            for idx in row_ids:
                rows[idx].extend(packed[offset:offset+nt])
                offset+=nt
        require(offset==used==len(packed),"Lost token during compaction")
        eos=self.engine.eos
        require(all(len(row)==n or eos in row for row in rows),"Unfinished row dropped")
        self.stats['executed_positions']+=used
        self.stats['initial_positions']+=n*self.b
        self.stats['batches_completed']+=1
        return [(row[:row.index(eos)],True) if eos in row else (row,False) for row in rows]

class AdaptiveBackend(FastBackend):
    def _infer(self,batch):
        # No change to request admission, encoder input order or language
        # detection. Optional descending duration is private to decode().
        self.lengths=[len(row.pcm) for row in batch]
        return super()._infer(batch)

    def decode(self,hs,prompts):
        if self.original:
            return Backend.decode(self,hs,prompts)
        order=None
        if self.args.placement=='duration' and len(prompts)>min(self.args.buckets):
            require(len(self.lengths)==len(prompts),"Audio length list differs from batch")
            order=sorted(range(len(prompts)),key=lambda i:-self.lengths[i])
            controller=getattr(self,'pipe18',None)
            if controller is None or controller.front.lead801.ticket is None:
                ix=self.torch.tensor(order,dtype=self.torch.long,device=hs.device)
                hs=hs.index_select(0,ix)
            prompts=[prompts[i] for i in order]
        key=(tuple(hs.shape),len(prompts[0]))
        if key not in self.slots:
            require(len(self.slots)<self.args.decoder_slots,"Decoder slot cap reached")
            self.slots[key]=AdaptiveStep(self,hs,key[1])
        result=super().decode(hs,prompts)
        return reorder(result,order) if order is not None else result

def main():
    p=parser()
    p.description=__doc__
    p.add_argument('--projection',choices=('packed','split'),default='packed')
    p.add_argument('--decoder-mode',choices=('graph','fixed'),default='fixed')
    p.add_argument('--encoder-sdpa',action='store_true')
    p.add_argument('--decoder-slots',type=int,default=4)
    p.add_argument('--kv-align',type=int,choices=(1,16,32),default=16)
    p.add_argument('--kv-write',choices=('index_copy','scatter'),default='scatter')
    p.add_argument('--cross-kernel',choices=('eager','npu-sync'),default='eager')
    p.add_argument('--format-policy',choices=('native','nd'),default='nd',
                   help='nd disables torch.npu.config.allow_internal_format before load')
    p.add_argument('--decoder-check',type=int,default=2,
                   help='Verify exact prompts, tokens, text, EOS on full utterances outside timing')
    p.add_argument('--parity-only',action='store_true')
    p.add_argument('--buckets',nargs='+',type=int,default=[16,8],help='Decreasing target widths, e.g. 16 8')
    p.add_argument('--move-mode',choices=('rows','index'),default='rows')
    p.add_argument('--placement',choices=('original','duration'),default='original')
    a=p.parse_args()
    require(all(n>0 for n in a.buckets) and a.buckets==sorted(set(a.buckets),reverse=True),
            "Specify positive, distinct, decreasing batch widths")
    a.fast_decoder_hash=sha(Path(b2_fast.__file__))
    validate(a)
    require(a.card in ('910B3','CPU') and (a.card=='CPU' or a.dtype=='float16'),"910B3 FP16 or CPU only")
    require(a.card!='CPU' or (a.decoder_mode=='fixed' and a.cross_kernel=='eager'),
            "CPU does not emulate NPU kernels or graphs")
    require(a.attention=='eager' and not any((a.short,a.no_cache,a.graph,a.trace,a.ct2_dir,
            a.ct_compute,a.private_lock,a.fp32_norm)), "Use standard cached Whisper with eager decoder")
    require(a.model_dir and a.model_dir.is_dir() and a.manifest.is_file(),"Local locked model and manifest required")
    require(a.decoder_check>0 and a.decoder_slots>0 and a.max_tokens>=2 and a.sync_stages,
            "Require positive check and slots, >=2 tokens, --sync-stages")
    a.experiment="b2-adaptive-"+a.decoder_mode
    a.experiment_hash=sha(Path(__file__))
    a.fixed_decoder_hash=sha(Path(decoder_opt.__file__))
    require(not a.out.exists(),"Choose a new output path")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    side=a.out.with_name(a.out.name+'.decoder.json')
    meta=dict(fast_decoder_sha256=a.fast_decoder_hash,state='starting',sha256=a.experiment_hash,fixed_decoder_sha256=a.fixed_decoder_hash,
              config=vars(a),backend_sha256=sha(SRC/'whisper_backend.py'),bench_sha256=sha(SRC/'whisper_bench.py'))
    def save(mode='w'):
        with side.open(mode,encoding='utf8') as f:
            json.dump(meta,f,indent=2,default=str,ensure_ascii=False)
            f.write('\n')
    save('x')
    eng=None
    try:
        from importlib.metadata import version
        require(version("transformers")=="4.57.6","Requires Transformers 4.57.6")
        if a.card=='910B3':
            import torch,torch_npu
            if a.format_policy=='nd':
                torch.npu.config.allow_internal_format=False
            meta['format_request']='allow_internal_format=False' if a.format_policy=='nd' else 'keep default'
            meta['torch_npu']=version('torch-npu')
        eng=AdaptiveBackend(a)
        meta.update(state='checking',torch=eng.host['torch'],device=eng.host['name'],
                    weights_sha256=eng.snapshot['weights_sha256'],packed_bytes=eng.packed_bytes)
        save()
        print("Checking",a.decoder_check,"recordings",flush=True)
        meta["parity"]=parity(eng,a)
        ok=meta["parity"]["matched"]
        print("Token and EOS parity",ok,"/",a.decoder_check,flush=True)
        save()
        require(ok==a.decoder_check,"Strict parity failed. Inspect *.decoder.json; no scores changed")
        require(a.decoder_mode!='graph' or any(s["replays"] for s in meta["parity"]["shapes"]),
                "No actual graph replay in parity check")
        eng.current=None
        eng.slots.clear()
        gc.collect()
        eng.sync()
        if not a.parity_only:
            meta["state"]="serving"
            save()
            result=bench(a,eng)
            meta['run_id']=result['run_id']
            meta['summary_sha256']=sha(a.out/'summary.json')
        meta["state"]="checked" if a.parity_only else "complete"
    except Exception:
        meta.update(state="failed",traceback=traceback.format_exc())
        if eng is not None and eng.current is not None:
            meta["phase"]=eng.current.phase
        raise
    finally:
        if eng is not None:
            meta["shapes"]=[s.stats for s in eng.slots.values()]
        save()
    return 0

if __name__=='__main__':
    sys.exit(main())



def check19(engine):
    t=engine.torch
    count=0
    with t.inference_mode():
        for root in engine.slots.values():
            if not root.targets:continue
            dma=root._dma9
            root._start9=_steps9(root)
            root._accepted_span9=0
            for n,new in root.children.items():
                for m in (0,min(root.b-n,n)):
                    src=list(range(root.b-m,root.b));dst=list(range(m))
                    take=src+list(range(m,n))
                    vals=t.arange(36,dtype=t.long,device=root.device)+root.b*10
                    root.ctrl19.copy_(vals)
                    root.fin19.copy_((vals[:32]%3)==0)
                    new.ctrl19.fill_(-1);new.fin19.fill_(False)
                    dma.move(root,root,new,src,dst,take,c19=True)
                    ids=[int(q+root.b*10) for q in take]
                    assert new.offset9.cpu().tolist()==ids
                    assert new.input[:,0].cpu().tolist()==[q+16 for q in ids]
                    assert new.pos.cpu().tolist()==[32+root.b*10]
                    assert new.done.cpu().tolist()==[q%3==0 for q in ids]
                    new.host2.copy_(new.id2)
                    assert new.host2.tolist()[16:]==[q+16 for q in ids]
                    count+=1
            for w in (root,*root.children.values()):
                w.ctrl19.zero_();w.pos.fill_(w.p);w.fin19.zero_()
    print('CONTROL19 checked',count,flush=True)
    return count
