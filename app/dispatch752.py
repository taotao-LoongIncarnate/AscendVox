"""Offline B3. One process, one device, full language requests, no acoustic scoring."""
import sys,time,os,tarfile,hashlib,json,contextlib
from pathlib import Path
import offline752 as direct
HERE=Path(__file__).resolve().parent
DIGEST='0490a084075a5d2a11d8378d48adf1fb9db34fde37e0b50afb504a93a91d7d57'
SUPPORTED=('en','pcm')
def split(tasks):
    eligible=[(row,path) for row,path in tasks if row['language'] in SUPPORTED and path.suffix.lower()=='.wav']
    eligible.sort(key=lambda z:z[0]['samples'])
    fast=eligible[:len(eligible)//200*200]
    used={row['index'] for row,_ in fast}
    rest=[z for z in tasks if z[0]['index'] not in used]
    return fast,rest
def rank_module(state,fp):
    arc=HERE/'addon752.tgz'
    if hashlib.sha256(arc.read_bytes()).hexdigest()!=DIGEST:raise RuntimeError('offline payload changed')
    with tarfile.open(arc) as t:
        for entry in t:
            if entry.name.startswith('rank752/'):
                assert entry.isfile() and '..' not in Path(entry.name).parts
                p=state/entry.name
                p.parent.mkdir(parents=True,exist_ok=True)
                with p.open('xb') as f:f.write(t.extractfile(entry).read())
    sys.path.insert(0,str(state/'rank752'))
    import batch752 as b
    import tail752  # keep the remainder module available after restoring sys.path
    if fp:
        import probe39
        restore=probe39.restore_fc1
        def use_float(engine,enc,cal):
            restore(engine,enc,cal)
            q=engine._encoder_opt.quant10
            assert not q.stats['calls']
            q.layers=range(0)
        probe39.restore_fc1=use_float
    return b
def run(manifests,model,weights,root,start_ns,*,mode='auto'):
    orders=[(Path(p).resolve(strict=True),'ranked')for p in manifests]
    if not orders:raise ValueError('no order')
    root=Path(root).resolve()
    weights=Path(weights).resolve(strict=True)
    if root.exists():raise FileExistsError(root)
    if mode not in ('auto','direct','research-rank','research-mixed','research-fp'):raise ValueError(mode)
    if mode=='direct' or model!='naijavox':
        return direct.run_orders(orders,model,weights,root,start_ns)
    if mode=='auto' and not any(split(direct.ingest(p,SUPPORTED)[1])[0] for p,_ in orders):
        return direct.run_orders(orders,model,weights,root,start_ns)
    state=root.with_name(root.name+'.batch752')
    state.mkdir()
    paths=sys.path.copy()
    cwd=Path.cwd()
    b=rank_module(state,mode!='research-mixed')
    if mode=='research-rank':
        return b.run([(p,'trim')for p,_ in orders],weights,root,start_ns)
    os.environ.update(b.boot39.ENV)
    b.boot39.settings(os.environ)
    prior=direct.execute
    run_order=direct.process
    plan805=os.environ.get('ORDER805','')
    if plan805 and (mode!='auto' or len(orders)!=len(plan805) or not set(plan805)<=set('APF')):
        raise ValueError('one arm per order required')
    from parallel805 import run805,all805
    notes=[]
    with b.boot39.start(weights.parent,b.ROOT/'transfer',b.CAPSULE,state/'resident',pairs=b.PAIRS,
                          private_budget=b.private_size(tuple(b.CROSS)))as engine:
        sys.path[:]=paths
        os.chdir(cwd)
        acc=engine.eng.acc
        acc.synchronize()
        free=acc.mem_get_info()[0]
        print('DUAL_READY_1',free,flush=True)
        if free<10*2**30:raise MemoryError('insufficient space for second resident')
        def each805(broker,cfg,manifest,policy,outputs,idx,halt,start_ns):
            assert idx==len(notes)
            if plan805 and plan805[idx]=='F':
                return all805(b,engine,manifest,outputs,idx,start_ns,notes)
            return run_order(broker,cfg,manifest,policy,outputs,idx,halt,start_ns)
        def deliver(broker,tasks,depth,halt):
            fast,rest=split(tasks)
            j=len(notes)
            note=dict(fast=len(fast),direct=len(rest),mode=mode,begin_ns=time.monotonic_ns())
            note['arm']=plan805[j] if plan805 else 'A'
            def batch805():
                manifest=state/f'input{j}.jsonl'
                with manifest.open('x',encoding='utf8') as f:
                    for r,path in fast:
                        f.write(json.dumps(dict(request_id=r['request_id'],path=str(path.resolve()),language=r['language']))+'\n')
                a=b.infer(engine,manifest,'ahead',state,j,start_ns)
                assert a['failed']==0 and a['count']==len(fast)
                if mode!='research-mixed':
                    q=engine.eng._encoder_opt.quant10
                    assert not q.stats['calls'] and not q.layers
                with (state/f'{j:03d}.jsonl').open(encoding='utf8')as f:
                    for i,((r,_),line)in enumerate(zip(fast,f,strict=True)):
                        item=json.loads(line)
                        assert item['index']==i and all(item[k]==r[k] for k in ('request_id','language','samples'))
                        item['index']=r['index']
                        r.update(item)
                note['batch_s']=a['elapsed_s']
                note['schedule']=a['schedule']
            trace=run805(note,batch805,lambda:prior(broker,rest,depth,halt))
            note.update(end_ns=time.monotonic_ns(),free=acc.mem_get_info()[0])
            notes.append(note)
            print('DUAL_ORDER',note,flush=True)
            return trace
        direct.execute=deliver
        direct.process=each805
        try:
            rc=direct.run_orders(orders,model,weights,root,start_ns)
        finally:
            direct.execute=prior
            direct.process=run_order
            direct.write(state/'routing.json',dict(orders=notes,free_before_direct=free))
    return rc
