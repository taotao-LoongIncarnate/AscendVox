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

def cyclic(row):
    # A loop must fill at least 16 tokens, with at least 4 complete cycles.
    for k in range(1,7):
        size=max(4,(15+k)//k)*k
        if len(row)>=size and row[-size:]==row[-k:]*(size//k):
            return True
    return False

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
    l.max_cache_len=r.max_cache_len
    l.num_heads=l.keys.shape[1]
    l.head_dim=l.keys.shape[-1]
    l.dtype=l.keys.dtype
    l.device=l.keys.device
    l.is_initialized=True
    require(l.keys.data_ptr()==r.keys.data_ptr() and l.values.data_ptr()==r.values.data_ptr(),
            "Expected a zero-copy view")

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
            if self.b==200 and width<=48:
                assert s.max_cache_len==112 and width*272<=self.b*112
                for field in ('keys','values'):
                    plane=getattr(s,field)
                    view=plane.view(-1)[:width*20*272*64].view(width,20,272,64)
                    assert view.data_ptr()==plane.data_ptr()
                    setattr(ss,field,view)
                ss.max_cache_len=272
            child.stats["capacity"]=ss.max_cache_len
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
                try:
                    slot.capture()
                except Exception as exc:
                    raise RuntimeError(f"Capture width={width}, phase={slot.phase}: {exc}") from exc

    def transition(self,old,new,src,dst,active):
        take=list(range(new.b))
        for i,j in zip(src,dst,strict=True):
            take[j]=i
        if src:
            self.phase='move_surviving_rows'
            require(min(src)>=new.b and max(dst)<new.b,"KV source and destination overlap")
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
        else:
            new.input.copy_(old.input[:new.b])
            new.done.copy_(old.done[:new.b])
        new.pos.copy_(old.pos)
        key=f"{old.b}->{new.b}"
        c=self.stats["transitions"]
        c[key]=c.get(key,0)+1
        self.stats["moved_rows"]+=len(src)
        self.stats["alive_at_transition"]+=active
        return take

    def run(self,hs,prompts):
        if not self.targets and not getattr(self.engine,'protect_loops',False):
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
                if getattr(self.engine,'protect_loops',False) and n>=24 and (n-24)%16==0:
                    # Join disjoint suffixes on the host. At most the last 24
                    # time steps matter, including any width transitions.
                    left=24
                    chunks=[]
                    for names,v in reversed(history+[(owners,now.tokens[self.p-1+start:self.p-1+n])]):
                        tail=v[-left:]
                        chunks.append((names,tail.T.cpu().tolist()))
                        left-=tail.shape[0]
                        if not left:break
                    suffix={k:[] for k in owners}
                    for names,data in reversed(chunks):
                        for k,part in zip(names,data):
                            if k in suffix:suffix[k].extend(part)
                    for j,k in enumerate(owners):
                        ids=suffix[k]
                        if self.engine.eos not in ids and cyclic(ids):
                            self.engine.retry_rows.append((k,n))
                            now.done[j].fill_(True)
                            now.tokens[self.p-2+n,j].fill_(self.engine.eos)
                if self.b==200 and now.b>48 and n==104:
                    for j,done in enumerate(now.done.cpu().tolist()):
                        if not done:
                            self.engine.retry_rows.append((owners[j],n))
                            now.done[j].fill_(True)
                            now.tokens[self.p-2+n,j].fill_(self.engine.eos)
                    break
                # Same check cadence and one device-to-host read per check.
                # A few booleans replace the original scalar all-rows flag.
                if self.targets and now.b>min(self.targets):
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
            if any(k!=i for i,k in enumerate(order)):
                ix=self.torch.tensor(order,dtype=self.torch.long,device=hs.device)
                hs=hs.index_select(0,ix)
            prompts=[prompts[i] for i in order]
        key=(tuple(hs.shape),len(prompts[0]))
        if key not in self.slots:
            require(len(self.slots)<self.args.decoder_slots,"Decoder slot cap reached")
            self.slots[key]=AdaptiveStep(self,hs,key[1])
        self.retry_rows=[]
        result=super().decode(hs,prompts)
        if order is not None:self.retry_rows=[(order[j],pos) for j,pos in self.retry_rows]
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
    require(a.card in ('910B2','CPU') and (a.card=='CPU' or a.dtype=='float16'),"910B2 FP16 or CPU only")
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
        if a.card=='910B2':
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
            meta["state"]="benchmarking"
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


