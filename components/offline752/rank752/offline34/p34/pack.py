#!/usr/bin/env python3
"""NaijaVox FP16 offline ready-pool grouping. No new inference path or validation split."""
import argparse, hashlib, json, os, random, runpy, sys, time
from collections import defaultdict
from pathlib import Path
SRC=Path(__file__).resolve()
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def group(items,b,method):
    if method=='fifo':
        return list(items)
    if method=='duration':
        return sorted(items,key=lambda x:-x.duration)
    if method!='lang':
        raise ValueError(method)
    by_lang=defaultdict(list)
    for x in items:
        by_lang[x.lang].append(x)
    blocks=[];tails=[]
    for _,pool in sorted(by_lang.items()):
        pool.sort(key=lambda x:-x.duration)
        n=len(pool)//b*b
        blocks.extend(pool[i:i+b] for i in range(0,n,b))
        tails.extend(pool[n:])
    # Keep any mixed-language remainder on the shortest clips, retain partial batch last.
    tails.sort(key=lambda x:-x.duration)
    n=len(tails)//b*b
    blocks.extend(tails[i:i+b] for i in range(0,n,b))
    random.Random(1217).shuffle(blocks)
    return [x for rows in blocks for x in rows]+tails[n:]

def key(items):
    return hashlib.sha256(''.join(x.id+' '+x.audio_sha256+'\n' for x in items).encode()).hexdigest()

def install(method):
    import whisper_bench as wb
    if digest(wb.__file__)!='b559ac09b631aff6c17b48fb2e1804e43f25bc79f40b820257d04077b124de66':
        raise ValueError('Unexpected scheduler')
    replay=wb.replay
    def ordered(eng,items,a,emit,log_batch):
        if not (a.batch_size==a.concurrency and a.seed==1217 and a.requests==len(items)==1000 and a.warmup==50 and
                a.mode=='whole' and not a.rate and not a.wait_ms and not a.min_seconds and a.dtype=='float16'):
            raise ValueError('Unexpected protocol')
        t=time.perf_counter()
        rows=group(items,a.batch_size,method)
        dt=time.perf_counter()-t
        if sorted(map(id,items))!=sorted(map(id,rows)):raise ValueError('Item mismatch')
        info=dict(method=method,source=digest(SRC),order=key(rows),original=key(items),
            warm_order=key(items[:a.warmup]),group_s=dt,group_in_wall=True,arrival='all_audio_ready_before_service')
        with (a.out/'packing.json').open('x') as f:json.dump(info,f,indent=2)
        print('replay',info,flush=True)
        return dt+replay(eng,rows,a,emit,log_batch)
    wb.replay=ordered

def npu(b,name,method):
    root=Path.cwd()
    sys.path.insert(0,str(root/'b2_serve'))
    import serve
    run='pg8' if b==8 else 'flat40'
    out=(root.parent/'packed'/name).resolve()
    a=serve.parse(['--engine-root',str(root),'--cmd',str(root/'b2_round2/r2'/f'{run}.cmd'),
        '--model-dir','./bench/naijavox','--manifest','./bench/public1000/manifest.jsonl',
        '--run-dir',str(out),'--extra-version','v10' if b==8 else 'v11','--max-shapes','4'])
    if a.batch_size!=b:raise ValueError('Bad recipe')
    files,asr=serve.sources(a)
    opts=serve.arguments(a)
    opts[opts.index('--out')+1]=str(out)
    opts.extend(['--warmup','50','--requests','1000'])
    with serve.runtime(files,asr,root.parent/'pack_runtime'/name):
        install(method)
        sys.argv=['kern.py',*opts]
        runpy.run_path('kern.py',run_name='__main__')

def gpu(b,name,method):
    sys.path[:0]=[str(Path.cwd()),str(Path.cwd()/'asr_adaptation')]
    install(method)
    entry='l20_pg.py' if b==8 else 'l20_fe.py'
    sys.argv=[entry,'stft',str(b),name]
    runpy.run_path(entry,run_name='__main__')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('card',choices=['npu','gpu'])
    p.add_argument('batch',type=int,choices=[8,40])
    p.add_argument('method',choices=['lang','duration','fifo'])
    p.add_argument('round',type=int,choices=range(1,10))
    v=p.parse_args()
    name=f'pack_{v.method}{v.batch}_r{v.round}'
    (npu if v.card=='npu' else gpu)(v.batch,name,v.method)
