"""Optional on-target, per-model comparison of admissible execution paths.

One configuration per child process. Primary objective is measured time for a
complete validation order. The first pass warms the engine, subsequent passes
must all reproduce the full-precision reference. No validation utterances are
passed to the activation calibrator.
"""
from __future__ import annotations
import argparse,hashlib,json,os,statistics,sys,subprocess
from pathlib import Path

from model_shape import require, digest, emit, load, identity, execution_plan, decode
from model_registry import verify,registration_path
from model_runtime import ROOT


def inputs(path,languages):
    from offline752 import ingest,header
    rows,jobs=ingest(path,languages)
    require(len(rows)==len(jobs)>0,"selection requires complete orders")
    signed=[]
    for row,p in jobs:
        n,raw=header(p,True)
        require(row["samples"]==n,"audio length changed")
        signed.append((row["index"],row["request_id"],row["language"],n,hashlib.sha256(raw).hexdigest()))
    return signed


def score(path, expected, count, reference=None):
    s=load(path/'summary.json')
    require(s['stopped_cleanly']and len(s['orders'])==count,"uncompleted benchmark")
    profile=load(path/'loaded.json')
    latencies=[]
    equality=True
    for i,order in enumerate(s['orders']):
        require(order['number']==i and order['count']==len(expected)
                and order['all_complete'] and not order["failed"] and not order["empty"]
                and order['finish']>order['begin']>0,"invalid benchmark timings")
        rows=[decode(row)for row in (path/'outputs'/f'{i:03d}.jsonl').read_bytes().splitlines()]
        require(len(rows)==len(expected),"missing samples")
        got=[]
        for record,target in zip(rows,expected,strict=True):
            key=tuple(record[k]for k in ('index','request_id','language','samples'))
            require(key==target[:4] and record['ok']is True and record['eos']is True and
                record['error']is None and record['text'].strip() and record['tokens'],"invalid benchmark output")
            got.append((key,record['tokens'],record['text']))
        if reference is None:reference=got
        equality &= got==reference
        latencies.append((order["finish"]-order["begin"])*1e-9)
    return dict(model_id=profile['model_id'], cache_key=profile['cache_key'],equal=equality,
                warmup_s=latencies[0],hot_s=latencies[1:],median_s=statistics.median(latencies[1:]),
                total_s=sum(latencies[1:]),output_sha256=identity(reference)),reference


def choose(records):
    base=records['native']
    require(base['equal'] and base['eligible'],"reference varied, operation selection cancelled")
    best="native"
    for key,data in records.items():
        if key=='native' or not data['eligible'] or not data.get('equal'):continue
        require(len(data['hot_s'])==len(base['hot_s']),"unpaired trials")
        wins=sum(a<b for a,b in zip(data['hot_s'],base['hot_s']))
        # A clear majority, individual median and pooled elapsed time must all agree.
        if wins*2>len(base['hot_s']) and data["median_s"]<base["median_s"] and data["total_s"]<records[best]["total_s"]:
            best=key
    return best


def resolve(a):
    pin=a.selection_sha256
    p=a.selection.resolve(strict=True)
    require(not a.selection.is_symlink() and p.name=='selection.json' and digest(p)==pin,
            'invalid selection digest')
    d=load(p)
    choice=d['selected']
    require(d['schema']==1 and d['device']==a.device and d['app']==digest(ROOT/'SHA256SUMS')
            and d['model_id']==a.registered.name and choice==choose(d['trials']), "incompatible operator selection")
    info=d['trials'][choice]
    require(info["model_id"]==d["model_id"], "wrong model selected")
    a.engine='direct' if choice=='direct' else 'eager'
    if choice=='calibrated':
        a.calibration_profile=p.parent/'calibrated'/'calibration'
        a.calibration_sha256=d['calibration_sha256']
        require(digest(a.calibration_profile/'profile813.json')==a.calibration_sha256,'stale calibration')
    return info['cache_key']


def main(argv):
    p=argparse.ArgumentParser(description=__doc__,prog='asr.py select',allow_abbrev=False)
    p.add_argument('--registered',type=Path,required=True)
    p.add_argument('--expect-id')
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','910B3'],default='910B3')
    p.add_argument('--calibration-manifest',type=Path,required=True)
    p.add_argument('--validation-manifest',type=Path,required=True)
    p.add_argument('--repeats',type=int,default=3)
    a=p.parse_args(argv)
    require(2<=a.repeats<=20,"use 2 to 20 hot repeats")
    os.umask(0o077)
    registered=registration_path(a.registered,a.expect_id)
    card,_=verify(registered,a.registered.name)
    plan=execution_plan(card,a.device)
    key=plan['model_id']
    root=a.run.resolve()
    require(not root.is_relative_to(ROOT) and not root.is_relative_to(registered),
            "select a fresh work directory outside the application and registry")
    train=a.calibration_manifest.resolve(strict=True)
    test=a.validation_manifest.resolve(strict=True)
    calibrating=inputs(train,plan["languages"])
    order=inputs(test,plan["languages"])
    x={r[-1]for r in calibrating}
    y={r[-1]for r in order}
    require(len(x)>=2 and y and not x.intersection(y),"at least two distinct calibration clips and disjoint validation required")
    root.mkdir(parents=True,exist_ok=False,mode=0o700)
    common=[sys.executable,'-Bu',str(ROOT/'asr.py'),'offline','--device',a.device,
            '--registered',str(registered),'--expect-id',key]+['--manifest',str(test)]*(a.repeats+1)
    trials={}
    reference=None
    pin=None
    for label in ['native','calibrated','direct']:
        if label=='direct' and plan['engine']!='direct':
            trials[label]=dict(eligible=False,reason="incompatible hardware or vocabulary")
            continue
        work=root/label
        cmd=common+['--run',str(work),'--engine','direct' if label=='direct' else 'eager']
        if label=='calibrated':cmd+=['--calibration-manifest',str(train)]
        with (root/(label+'.log')).open('xb')as log:
            rc=subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT).returncode
        require(order==inputs(test,plan['languages']) and calibrating==inputs(train,plan['languages']),
                "benchmark data changed between runs")
        if rc and label!='native':
            trials[label]=dict(eligible=False,reason="nonzero exit",rc=rc)
            print(label,"excluded",rc,flush=True)
            continue
        require(rc==0,"reference failed, inspect native.log")
        trial,reference=score(work,order,a.repeats+1,reference)
        require(trial['model_id']==key,"loaded the wrong model")
        trial["eligible"]=trial['equal']
        if label=='calibrated':
            report=load(work/'tuning.json')
            installed=load(work/'applied.json')
            final=load(work/'calibration-final.json')
            pin=report['sha256']
            active=bool(installed['active'] and final['active'] and report['status']=='accepted')
            trial.update(eligible=trial['eligible'] and active,calibrated=active,
                         layers=final['selected_layers'],status=report['status'])
        trials[label]=trial
        print(label,trial['eligible'],round(trial['median_s'],5),flush=True)
    best=choose(trials)
    report=dict(schema=1,app=digest(ROOT/'SHA256SUMS'),device=a.device,model_id=key,selected=best,
                trials=trials,calibration_sha256=pin,independent_validation_files=len(y),
                validation_digest=identity(order),calibration_digest=identity(calibrating))
    target=root/'selection.json'
    emit(target,report)
    print(json.dumps(dict(selected=best,selection=str(target),sha256=digest(target))),flush=True)
    return 0
