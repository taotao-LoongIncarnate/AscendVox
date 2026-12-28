"""Single-worker, real-clock in-process scheduler. Run --help for supported workloads.
Network time is excluded. Input arrival times are determined independently of inference.
"""
from __future__ import annotations
from dataclasses import dataclass,replace,field
import argparse,math,random,hashlib,json,os,time,statistics,sys,platform
from pathlib import Path
from collections import defaultdict
from runner import asjson,sha,read_items
from evaluate import norm_words,edits,jsonl
from whisper_backend import Backend,FAMILIES,CARDS,backend_for
clock=time.perf_counter
LANGS=('en','pcm','ha','ig','yo')

@dataclass
class Session:
    ordinal:int
    item:object
    start:float
    last:int=0
    partials:list=field(default_factory=list)
    first:float|None=None
    backtracks:int=0
    confirmed:list=field(default_factory=list)
    previous:list=field(default_factory=list)
    batches:list=field(default_factory=list)
    sent_s:float=0
    stages_s:float=0
    skipped:int=0

def revisions(s,text,at,stable):
    if not text: return
    curr=text.split()
    same=0
    for left,right in zip(s.previous,curr):
        if left!=right: break
        same+=1
    if s.previous: s.backtracks+=len(s.previous)-same
    if same>=len(s.confirmed) and s.confirmed==curr[:len(s.confirmed)]:
        s.confirmed=curr[:same]
    s.previous=curr
    if (not stable or s.confirmed) and s.first is None: s.first=at

def window(s,now,args):
    if args.mode=='whole':
        return len(s.item.pcm),s.start,True
    end=s.start+s.item.duration
    if now>=end:return len(s.item.pcm),end,True
    # Snap intermediate updates to packet boundaries. Skip stale prefixes, never skip final.
    interval=args.refresh_ms/1000
    n=math.floor((now-s.start)/interval+1e-9)
    pos=round(n*interval*16000)*2
    if pos<=s.last or pos>=len(s.item.pcm): return None
    if args.vad_db is not None:
        import numpy as np
        audio=np.frombuffer(s.item.pcm[max(0,pos-args.refresh_ms*32):pos],dtype='<i2')
        level=20*math.log10(1e-8+float(np.sqrt(np.mean(audio.astype(float)**2)))/32768)
        if level<args.vad_db:
            s.last=pos;s.skipped+=1
            return None
    return pos,s.start+n*interval,False

def next_due(s,a):
    if a.mode=='whole':return s.start
    return s.start+min(s.item.duration,s.last/32000+a.refresh_ms/1000)

def complete(s,now,mode,result,status):
    i=s.item
    text=result.get('text','')
    if status=='ok':
        if not result['eos']:status='truncated'
        elif not text.strip():status='empty'
    if text and s.first is None:s.first=now
    latency=now-s.start
    words=norm_words(i.reference);hyp=norm_words(text)
    return dict(seq=s.ordinal,id=i.id,language=i.lang,audio_sha256=i.audio_sha256,audio_s=i.duration,
          reference=i.reference,prediction=text,status=status,word_edits=edits(words,hyp),ref_words=len(words),
          first_ms=(s.first-s.start)*1000 if s.first is not None and mode=='stream' else None,
          final_ms=max(0,1000*(latency-i.duration)) if mode=='stream' and status!='overload' else None,
          total_ms=1000*latency,partial_updates=s.partials,backtracked_words=s.backtracks,
          consumed_audio_s=s.sent_s,encoder_input_s=s.stages_s,skipped_updates=s.skipped,
          batches=s.batches,**{k:v for k,v in result.items() if k!='text'})

def replay(engine,items,a,emit,log_batch,timer=clock,sleep=time.sleep):
    """Closed loop or externally scheduled open loop. Include time spent waiting for a worker."""
    t0=timer()
    idx=bid=0
    active=[]
    def need_next():
        return idx<a.requests or (a.min_seconds>0 and
            (idx/a.rate if a.rate else timer()-t0)<a.min_seconds)
    def admit(now,before_completion=False):
        nonlocal idx
        # Reconstruct arrivals during a blocking device call before freeing its slots.
        while need_next() and (idx<a.rate*(now-t0)+(-1e-8 if before_completion else 1e-8)
                               if a.rate else len(active)<a.concurrency):
            start=t0+idx/a.rate if a.rate else now
            s=Session(idx,items[idx%len(items)],start)
            idx+=1
            if len(active)>=a.concurrency:
                emit(complete(s,start,a.mode,{},'overload'))
            else:active.append(s)
    while active or need_next():
        now=timer()
        admit(now)
        work=[]
        for s in active:
            ready=window(s,now,a)
            if ready:
                n,t,fin=ready
                work.append((not fin,t,s.ordinal,s,n))
        work.sort(key=lambda x:x[:3])
        if not work or (len(work)<a.batch_size and now<min(x[1] for x in work)+a.wait_ms/1000):
            times=[next_due(s,a) for s in active if next_due(s,a)>now+1e-7]
            if work:times.append(min(x[1] for x in work)+a.wait_ms/1000)
            if a.rate and need_next():times.append(t0+idx/a.rate)
            sleep(max(0.0001,min(times)-now) if times else .0005)
            continue
        group=work[:a.batch_size]
        before=timer()
        try:
            preds,stages=engine.infer([replace(s.item,pcm=s.item.pcm[:n]) for _,_,_,s,n in group])
            if len(preds)!=len(group):raise RuntimeError("incomplete batch")
        except Exception as exc:
            log_batch(dict(batch=bid,error=repr(exc)))
            raise
        now=timer()
        if a.rate:admit(now,True)
        log_batch(dict(batch=bid,start_s=before-t0,finish_s=now-t0,**stages))
        for (partial,arrival,_,s,n),pred in zip(group,preds):
            s.batches.append(dict(batch=bid,queued_ms=max(0,1000*(before-arrival)),partial=partial))
            s.sent_s+=n/32000
            s.stages_s+=stages['encoder_window_s']
            if partial:
                s.skipped+=max(0,(n-s.last)//(a.refresh_ms*32)-1)
                s.last=n
                revisions(s,pred['text'],now,a.stable_only)
                s.partials.append(dict(at_ms=(now-s.start)*1000,heard_s=n/32000,text=pred['text'],
                                       stable_text=' '.join(s.confirmed)))
            else:
                if a.mode=='stream':
                    s.skipped+=max(0,(n-1-s.last)//(a.refresh_ms*32))
                    revisions(s,pred['text'],now,a.stable_only)
                emit(complete(s,now,a.mode,pred,'ok'))
                active.remove(s)
        bid+=1
    return timer()-t0

def percentile(rows,key,q=.95):
    a=sorted(r[key] for r in rows if r.get(key) is not None)
    return a[math.ceil(len(a)*q)-1] if a else None

def summarize(rows,wall,labels):
    success=[r for r in rows if r['status']=='ok']
    if not rows or wall<=0:raise ValueError('no observations')
    stats=defaultdict(lambda: [0,0,0,0])
    for r in rows:
        dur=r['audio_s']
        for group in [r['language'], '0-3' if dur<=3 else '3-8' if dur<=8 else '8-15' if dur<=15 else '15-30',
                      *labels[r['id']].get('tags',[])]:
            z=stats[group];z[0]+=1;z[1]+=r['word_edits'];z[2]+=r['ref_words'];z[3]+=r['status']!='ok'
    agg={k:dict(n=n,edits=e,ref_words=w,wer=e/w if w else None,failures=f) for k,(n,e,w,f) in stats.items()}
    issued=sum(r['backtracked_words']+len(r['prediction'].split()) for r in rows)
    return dict(n=len(rows),wall_s=wall,success=len(success)/len(rows),groups=agg,
         Q=sum(r['audio_s'] for r in success)/wall,requests_per_second=len(success)/wall,
         unique_audio=len({r['audio_sha256'] for r in rows}),truncated=sum(r['status']=='truncated' for r in rows),
         overload=sum(r['status']=='overload' for r in rows),empty=sum(r['status']=='empty' for r in rows),
         backtracked_words=sum(r['backtracked_words'] for r in rows),
         backtrack_fraction=sum(r['backtracked_words'] for r in rows)/issued if issued else None,
         skipped_updates=sum(r['skipped_updates'] for r in rows),
         partial_coverage=sum(bool(r['partial_updates']) for r in rows)/len(rows),
         replay_ratio=sum(r['consumed_audio_s'] for r in rows)/sum(r['audio_s'] for r in rows),
         **{key+'_'+name:percentile(success,key,p) for key in ('first_ms','final_ms','total_ms')
            for name,p in [('p50',.5),('p95',.95),('p99',.99)]})

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=FAMILIES,required=True)
    p.add_argument('--model-dir',type=Path)
    p.add_argument('--private-lock',type=Path)
    p.add_argument('--ct2-dir',type=Path)
    p.add_argument('--ct-compute',choices=('int8','int8_float16','float16','float32'))
    p.add_argument('--manifest',type=Path,default=Path(__file__).parent/'corpus/manifest.jsonl')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--card',choices=CARDS,required=True)
    p.add_argument('--dtype',choices=('float16','float32'))
    p.add_argument('--mode',choices=('whole','stream'),required=True)
    p.add_argument('--attention',choices=['eager','sdpa'],default='eager')
    p.add_argument('--short',action='store_true')
    p.add_argument('--no-cache',action='store_true')
    p.add_argument('--graph',action='store_true')
    p.add_argument('--graph-limit',type=int,default=4)
    p.add_argument('--fp32-norm',action='store_true')
    p.add_argument('--sync-stages',action='store_true')
    p.add_argument('--stable-only',action='store_true')
    p.add_argument('--vad-db',type=float)
    p.add_argument('--trace',action='store_true')
    p.add_argument('--id',dest='ids',action='append',default=[])
    for name,d in [('threads',3),('max-tokens',256),('check-every',1),('concurrency',8),
           ('batch-size',4),('wait-ms',5),('refresh-ms',1000),('warmup',50),('requests',1000),
           ('min-seconds',0),('seed',1217)]:
        p.add_argument('--'+name,type=int,default=d)
    p.add_argument('--rate',type=float,default=0,help='arrivals/s, 0=closed loop')
    return p

def validate(a):
    a.dtype=a.dtype or ('float32' if a.card=='CPU' else 'float16')
    if min(a.threads,a.requests,a.batch_size,a.concurrency,a.refresh_ms,a.check_every,a.graph_limit)<1 or \
        min(a.rate,a.wait_ms,a.warmup,a.min_seconds)<0 or not math.isfinite(a.rate) or \
        not 1<=a.max_tokens<=444 or a.refresh_ms%200:
        raise ValueError('invalid settings; use a positive 200 ms refresh multiple')
    if a.graph and a.card=='CPU': raise ValueError('graph requires a card')
    if a.ct2_dir and (a.short or a.no_cache or a.graph or a.fp32_norm or
                    backend_for(a.card)=='npu' or a.check_every!=1 or a.attention!='eager'):
        raise ValueError('invalid CT2/device options')
    if a.ct_compute and not a.ct2_dir:raise ValueError('--ct-compute requires --ct2-dir')
    if a.mode=='whole' and (a.stable_only or a.vad_db is not None):raise ValueError('stream-only option')

def bench(a,engine=None):
    validate(a)
    rows=[]
    labels=jsonl(a.manifest)
    items=read_items(a.manifest,only_ids=a.ids)
    random.Random(a.seed).shuffle(items)
    if a.out.exists():raise FileExistsError(a.out)
    a.out.mkdir(parents=True)
    settings=json.loads(json.dumps(vars(a),default=str))
    import uuid
    meta=dict(run_id=uuid.uuid4().hex,config=settings,manifest_hash=sha(a.manifest),input_count=len(items),
        engine='ct2' if a.ct2_dir else 'torch',packet_ms=200 if a.mode=='stream' else None,
        stage_times='synchronized' if a.sync_stages else 'host issue times, final sync',
        state='initializing',code_hash=sha(Path(__file__)),backend_hash=sha(Path(__file__).with_name('whisper_backend.py')))
    def save():
        (a.out/'summary.json').write_text(asjson(meta),encoding='utf-8')
    save()
    try:
        engine=engine or Backend(a)
        meta.update(snapshot=engine.snapshot,host=engine.host,state='warming')
        save()
        bs=min(a.batch_size,a.concurrency)
        for i in range(0,a.warmup,bs):
            engine.infer([items[j%len(items)] for j in range(i,min(i+bs,a.warmup))])
        if a.trace:
            if a.card=='CPU':raise ValueError("trace runs require an accelerator")
            if engine.device=='npu':
                import torch_npu
                pf=torch_npu.profiler; target=pf.ProfilerActivity.NPU
            else:
                pf=engine.torch.profiler;target=pf.ProfilerActivity.CUDA
            with pf.profile(activities=[pf.ProfilerActivity.CPU,target],record_shapes=True,
                 on_trace_ready=pf.tensorboard_trace_handler(str(a.out/'trace'))) as profiler:
                engine.infer(items[:bs]);profiler.step()
        if engine.acc and not engine.ct:engine.acc.reset_peak_memory_stats()
        meta['state']='measuring';save()
        with (a.out/'requests.jsonl').open('x',encoding='utf8') as f,(a.out/'batches.jsonl').open('x',encoding='utf8') as b:
            def emit(row):
                rows.append(row)
                f.write(asjson(row)+'\n')
            wall=replay(engine,items,a,emit,lambda row:b.write(asjson(row)+'\n'))
        summary=summarize(rows,wall,labels)
        meta.update(summary=summary,state='complete',request_hash=sha(a.out/'requests.jsonl'),
            batch_hash=sha(a.out/'batches.jsonl'),peak_bytes=int(engine.acc.max_memory_allocated())
                    if engine.acc and not engine.ct else None)
        save()
        print(a.out,summary['n'],round(wall,3),round(summary['Q'],4),summary['success'],flush=True)
        return meta
    except Exception as e:
        meta.update(state='failed',error=repr(e));save();raise

if __name__=='__main__':
    bench(parser().parse_args())

