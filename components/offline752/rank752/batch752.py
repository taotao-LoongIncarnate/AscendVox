"""B200 engine option. Isolated from the direct engine; one model per process."""
import time
clock=time.monotonic_ns
START=clock()
import argparse, os, sys, json, wave, gc
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
sys.path.insert(0,str(ROOT/'offready39'))
import lock39
import boot39
from ingest37 import LANGS, PCM_LIMIT, Row, Job, Options, B, signature, check_wave, private_size, CROSS, EVIDENCE
from single40 import one, root_for
from offline752 import RANK, ingest, write

CAPSULE='bd3e72383fe812ab6635b6c25d9a22d8932c483dd8d4bcea25f1129e10a06279'
PAIRS=frozenset((k,s)for k in CROSS for s in CROSS if (CROSS[k],s) in EVIDENCE)

def arrange(tasks,by_language=True):
    """Finish as many shortest valid full batches as possible, never shrink a long recording."""
    by_n=sorted(tasks,key=lambda x:x[0]['samples'])
    order=[]
    widths=[]
    for width,limit in PCM_LIMIT.items():
        end=sum(r['samples']<=limit for r,_ in by_n)//B*B
        band=by_n[len(order):end]
        if by_language:
            band.sort(key=lambda x:(RANK[x[0]['language']],x[0]['samples']))
        for i in range(0,len(band),B):
            chunk=sorted(band[i:i+B],key=lambda x:-x[0]['samples'])
            assert len(chunk)==B and chunk[0][0]['samples']<=limit
            widths.append(width)
            order.extend(chunk)
    order.extend(by_n[len(order):])
    assert len(order)==len(tasks) and len(tasks)-len(widths)*B < B
    return order,widths

def chains(widths,cap,opt):
    jobs=[]
    for i,n in enumerate(widths):
        lead=(i+1<len(widths) and (n,widths[i+1]) in cap.pairs and
              opt.profile=='rank19-ahead' and private_size(widths)<=cap.private_budget)
        jobs.append(Job(i*B,(i+1)*B,n,'',lead))
        if not lead:
            yield jobs
            jobs=[]

def infer(model,manifest,policy,output,idx,begin0):
    begin=clock()
    rows,tasks=ingest(manifest,LANGS)
    valid=[]
    for row,path in tasks:
        if path.suffix.lower()!='.wav':
            row['error']='rank_requires_wav'
        else:
            valid.append((row,path))
    order,widths=arrange(valid,by_language=policy!='duration')
    items=[]
    for j,(r,path) in enumerate(order):
        with path.open('rb')as f,wave.open(f,'rb')as wav:
            assert check_wave(wav)==r['samples']
            items.append(Row(j,path,r['language'],r['samples'],signature(f)))
    opt=Options('rank19-ahead' if policy in ('ahead','trim','fill') else 'rank19',400,False,'guarded',False)
    cap=model.capability()
    groups=list(chains(widths,cap,opt))
    prepared=clock()
    counters=Counter()
    trace=[]
    def receive(data,j):
        r=order[j][0]
        if data['index']!=j or data['lang']!=r['language']or data['language_token']!='<|'+r['language']+'|>':
            raise RuntimeError('bad decoder order or prompt')
        if r['error']!='not_submitted':
            raise RuntimeError('duplicate')
        r.update(eos=bool(data['eos']),tokens=data['tokens'],text=data['text'],
                 ok=bool(data['eos']),error=None if data['eos']else 'no_eos',route=data['path'],
                 pcm_sha256=data['audio_sha256'],cross_positions=data['final_cross'])
        counters[data['path']]+=1
        counters['content_tokens']+=len(data['tokens'])
    for group in groups:
        t=clock()
        packets=model.process(items,group,opt)
        for job,batch in zip(group,packets,strict=True):
            if len(batch)!=B:raise RuntimeError('partial group')
            for j,data in enumerate(batch,job.start):
                receive(data,j)
            trace.append(dict(encoder=job.encoder,index=job.start,begin=t,end=clock(),
                              sent_ahead=batch[0]['following_tiles_issued'],lead=job.lead))
            t=clock()
    rem=len(items)-len(widths)*B
    if rem>=10 and policy in ('trim','fill'):
        from tail752 import partial
        t=clock()
        data,note=partial(model,items[-rem:],policy)
        for x in data:receive(x,x['index'])
        trace.append(dict(begin=t,end=clock(),index=len(items)-rem,**note))
    elif rem:
        root=root_for(model.eng)
        for item in items[len(widths)*B:]:
            t=clock()
            data=one(model,root,item,opt)
            receive(data,item.index)
            trace.append(dict(encoder=1500,index=item.index,begin=t,end=clock(),b1=True))
    model.eng.sync()
    last=clock()
    with (output/f'{idx:03d}.jsonl').open('x',encoding='utf8') as f:
        for x in rows:
            f.write(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n')
    end=clock()
    elapsed=(end-begin)/1e9
    ok=[r for r in rows if r['ok']]
    seconds=sum(r['samples'] for r in ok)/16000
    report=dict(policy=policy,count=len(rows),failed=len(rows)-len(ok),valid_audio_s=seconds,schedule=widths,
                begin=begin,prepared=prepared,last_received=last,finish=end,elapsed_s=elapsed,trace=trace,
                effective_x=seconds/elapsed,complete_x=seconds/elapsed if len(ok)==len(rows)else None,
                counters=dict(counters),empty=sum(not r['text'].strip() for r in ok))
    if not idx:
        report['cold_s']=(end-begin0)/1e9
        report['cold_x']=seconds/report['cold_s'] if len(ok)==len(rows)else None
    write(output/f'{idx:03d}.trace.json',report)
    print('RANK_ORDER',idx,policy,len(rows),len(rows)-len(ok),report['elapsed_s'],report['complete_x'],flush=True)
    return report

def run(orders,weights,run_root,start_ns=START):
    run_root=Path(run_root).resolve()
    root=run_root/'outputs'
    run_root.mkdir(exist_ok=False)
    root.mkdir()
    model_dir=Path(weights).resolve(strict=True)
    if model_dir.name!='model.safetensors':raise ValueError('model.safetensors')
    todo=[(Path(p).resolve(strict=True),q) for p,q in orders]
    if not todo or any(q not in ('rank','ahead','duration','trim','fill') for _,q in todo):
        raise ValueError('empty order or policy')
    os.environ.update(boot39.ENV)
    boot39.settings(os.environ)
    summary=dict(model='naijavox',backend='Rank19 910B3',start_ns=start_ns,orders=[],quality_approved=False,
                 stopped_cleanly=False,source_calibration='B2',new_calibration=False)
    try:
        with boot39.start(model_dir.parent,ROOT/'transfer',CAPSULE,run_root/'resident',pairs=PAIRS,
                          private_budget=private_size(tuple(CROSS)))as model:
            acc=model.eng.acc
            acc.synchronize()
            summary['ready_ns']=clock()
            summary['ready_s']=(summary['ready_ns']-start_ns)/1e9
            print('RANK_READY',summary['ready_s'],flush=True)
            for idx,(path,policy)in enumerate(todo):
                summary['orders'].append(infer(model,path,policy,root,idx,start_ns))
            summary['memory_bytes']=dict(allocated=acc.memory_allocated(),reserved=acc.memory_reserved(),
                peak_allocated=acc.max_memory_allocated(),peak_reserved=acc.max_memory_reserved(),free=acc.mem_get_info()[0])
        summary['stopped_cleanly']=True
    finally:
        summary['end_ns']=clock()
        write(run_root/'summary.json',summary)
    return 2 if any(r['failed']for r in summary['orders'])else 0
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',required=True)
    p.add_argument('--manifest',required=True)
    p.add_argument('--run',required=True)
    p.add_argument('--policy',choices=('rank','ahead','duration','trim','fill'),default='rank')
    args=p.parse_args()
    raise SystemExit(run([(args.manifest,args.policy)],args.weights,args.run))
