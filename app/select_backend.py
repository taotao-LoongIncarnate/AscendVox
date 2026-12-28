"""Optional on-target, per-model comparison of admissible execution paths.

One configuration per child process. Primary objective is measured time for a
complete validation order. The first pass warms the engine, subsequent passes
must all reproduce the full-precision reference. No validation utterances are
passed to the activation calibrator.
"""
from __future__ import annotations
import argparse,hashlib,json,math,os,re,statistics,sys,subprocess
from pathlib import Path

from model_shape import require, digest, emit, load, identity, execution_plan, decode
from model_registry import verify,registration_path
from model_runtime import ROOT


def inputs(path,languages):
    from offline752 import ingest,read_request
    rows,jobs=ingest(path,languages)
    require(len(rows)==len(jobs)>0,"selection requires complete orders")
    signed=[]
    for row,p in jobs:
        read_request(row,p)
        signed.append(tuple(row[k] for k in ("index","request_id","language","samples","pcm_sha256")))
    return signed


def check_output(record,target):
    key=tuple(record.get(k) for k in ("index","request_id","language","samples","pcm_sha256"))
    require(key==target and type(key[0]) is int and type(key[3]) is int
            and record.get("ok") is True and record.get("eos") is True and "error" in record and record["error"] is None
            and isinstance(record.get("text"),str) and record["text"].strip()
            and isinstance(record.get("tokens"),list) and record["tokens"]
            and all(type(i) is int and 0<=i<262144 for i in record["tokens"]),
            "invalid benchmark output or PCM digest")
    return key


def check_load(root,key,device=None):
    model=load(root/'metadata.json')
    receipt=load(root/'loaded.json')
    plan=model['execution_plan']
    from core.graph import runtime_key
    require(plan['model_id']==key and plan['device'] in ("cpu","910B3")
            and (device is None or device==plan['device'])
            and receipt["device"]==("cpu" if plan["device"]=="cpu" else "npu")
            and receipt["dtype"]==plan["dtype"]
            and runtime_key("whisper",plan,model["runtime"])==model["cache_key"],
            "device or execution receipt mismatch")
    require(receipt['model_id']==model['model']==key and receipt['cache_key']==model['cache_key'] and
            type(receipt['probes']) is int and receipt['probes']>=5 and
            type(receipt['parameters_checked']) is int and receipt['parameters_checked']>0, 'weight proof missing')
    if model['execution_plan']['engine']=='direct':
        graph=load(root/'capture.json')
        require(graph['model_id']==key and graph['cache_key']==model['cache_key'] and
                graph['slots']==model['execution_plan']['slots'], 'invalid capture proof')
    return receipt


def check_trace(path, index, order, expected, got, prior, eager):
    """Recompute an entire order from the paired trace and the scored PCM rows."""
    trace_file=path/'outputs'/f'{index:03d}.trace.json'
    require(trace_file.is_file() and not trace_file.is_symlink(), "missing order trace")
    trace=load(trace_file,limit=128<<20)
    require(trace["fields"]==["index","submit","accepted","start","end","collect","code"]
            and identity(trace["summary"])==identity(order), "order and trace disagree")
    stamps=tuple(order[k] for k in ("begin","scheduled","last_received","finish"))
    begin,scheduled,last,finish=stamps
    require(all(type(t) is int for t in stamps) and 0<prior<=begin<=scheduled<=last<=finish
            and begin<finish,"invalid benchmark timings")
    duration=(finish-begin)/1e9
    samples=sum(row[3] for row in expected)
    audio=samples/16000
    rate=audio/duration
    totals=dict(number=index,count=len(expected),failed=0,empty=0,no_eos=0,all_complete=True,
                sample_count=samples,success_samples=samples,tokens=sum(len(row[1]) for row in got),
                elapsed_s=duration,valid_audio_s=audio,effective_x=rate,complete_x=rate)
    require(all(type(order.get(k)) is type(v) and order[k]==v for k,v in totals.items()),
            "order totals or elapsed time disagree with outputs")
    trace_rows=trace["rows"]
    require(isinstance(trace_rows,list) and len(trace_rows)==len(expected),"incomplete trace")
    sequence=[]
    for row in trace_rows:
        require(isinstance(row,list) and len(row)==7 and all(type(x) is int for x in row),
                "malformed order trace")
        i,sent,accepted,start,end,collected,code=row
        require(scheduled<=sent<=accepted<=start<=end<=collected<=last and code==200,
                "invalid order trace response or clock")
        sequence.append(i)
    require(sorted(sequence)==list(range(len(expected))), "duplicate or missing order trace index")
    if eager is not None:
        from core.batching import chunked
        width=eager.get("batch_size",1)
        ordered=expected if width==1 else sorted(expected,key=lambda item:-item[3])
        require(type(width) is int and width>0 and type(order["depth"]) is int and order["depth"]==width
                and order["policy"]==("serial" if width==1 else "duration")
                and sequence==[r[0] for r in ordered],"eager order or width mismatch")
        prev=scheduled
        for group in chunked(trace_rows,width):
            require(all(r[2:5]==group[0][2:5] for r in group)
                    and prev<=min(r[1] for r in group), "inconsistent physical batch timestamps")
            prev=max(r[5] for r in group)
    return duration


def score(path, expected, count, reference=None, *, key=None,device=None,calibrated=False):
    from calibration import check_binding
    s=load(path/'summary.json')
    require(s['stopped_cleanly'] is True and len(s['orders'])==count>=2,"uncompleted benchmark")
    profile=check_load(path,key or s["model"],device)
    meta=load(path/'metadata.json')
    plan=meta["execution_plan"]
    check_binding(path,s,profile,calibrated=calibrated)
    require(s["model"]==profile["model_id"] and (not calibrated or plan["engine"]=="eager")
            and re.fullmatch("[0-9a-f]{64}",profile["probe_sha256"])
            and identity(s["execution_plan"])==identity(plan),"inconsistent order owner evidence")
    require(all(type(s[k]) is int for k in ("start_ns","ready_ns","exit_ns"))
            and 0<s["start_ns"]<=s["ready_ns"]<=s["exit_ns"],"invalid owner lifecycle")
    prior=s["ready_ns"]
    eager=plan if plan["engine"]=="eager" else None
    work=None
    if "eos_interval" in plan:
        from models.whisper.greedy import DecoderWork
        work=DecoderWork(plan)
    else:
        require("decoder_work" not in s,"decoder work without a measured EOS plan")
    if eager is not None:
        require(type(s["calls"]) is int and s["calls"]==count*len(expected),"wrong owner calls")
        from eager_backend import check_frontend
        check_frontend(s)
        from models.whisper.encoder_attention import validate_work
        validate_work(plan,s)
        from models.whisper.fixed_decoder import validate_work as check_fixed
        check_fixed(plan,s)
    latencies=[]
    equality=True
    first_output=None
    for i,order in enumerate(s['orders']):
        rows=[decode(row)for row in (path/'outputs'/f'{i:03d}.jsonl').read_bytes().splitlines()]
        require(len(rows)==len(expected),"missing samples")
        got=[]
        for record,target in zip(rows,expected,strict=True):
            key=check_output(record,target)
            got.append((key,record['tokens'],record['text']))
        if reference is None:reference=got
        if first_output is None:first_output=identity(got)
        equality &= got==reference
        elapsed=check_trace(path,i,order,expected,got,prior,eager)
        if work is not None:
            work.replay(rows)
        if i==0:
            cold=(order["finish"]-s["start_ns"])/1e9
            require(order["cold_s"]==cold and order["cold_x"]==order["valid_audio_s"]/cold,
                    "cold timing mismatch")
        latencies.append(elapsed)
        prior=order["finish"]
    if work is not None:
        require(identity(s.get("decoder_work"))==identity(work.summary()),
                "greedy decoder totals differ from delivered tokens")
    require(prior<=s["exit_ns"],"owner stopped before order completion")
    return dict(model_id=profile['model_id'], cache_key=profile['cache_key'],equal=equality,
                warmup_s=latencies[0],hot_s=latencies[1:],median_s=statistics.median(latencies[1:]),
                total_s=math.fsum(latencies[1:]),output_sha256=first_output),reference


def choose(records):
    measured=records.get("calibrated",{})
    if measured.get("eligible"):
        layers=measured.get("layers")
        require(measured.get("calibrated") is True and measured.get("status")=="accepted"
                and isinstance(layers,list) and layers and all(type(n) is int and 0<=n<32 for n in layers)
                and layers==sorted(set(layers)),"missing calibrated trial proof")
    return fastest(records,"native",("native","calibrated","direct"))


def fastest(records,baseline,allowed):
    base=records[baseline]
    require(base['equal'] is True and base['eligible'] is True,"reference varied, operation selection cancelled")
    best=baseline
    for key,data in records.items():
        require(key in allowed and type(data["eligible"]) is bool,
                "invalid operator candidate")
        if not data['eligible']:continue
        hot=data['hot_s']
        require(data.get("equal") is True and data["model_id"]==base["model_id"] and
                data["output_sha256"]==base["output_sha256"] and
                isinstance(hot,list) and 2<=len(hot)<=20 and
                all(type(v) in (int,float) and math.isfinite(v) and v>0 for v in hot) and
                data["median_s"]==statistics.median(hot) and data["total_s"]==math.fsum(hot),
                "unverified or inconsistent trial evidence")
        if key==baseline: continue
        require(len(data['hot_s'])==len(base['hot_s']),"unpaired trials")
        wins=sum(a<b for a,b in zip(data['hot_s'],base['hot_s']))
        # A clear majority, individual median and pooled elapsed time must all agree.
        if wins*2>len(base['hot_s']) and data["median_s"]<base["median_s"] and data["total_s"]<records[best]["total_s"]:
            best=key
    return best


def read_selection(path,pin):
    """Read once, limiting and verifying the exact bytes to be decoded."""
    p=path.resolve(strict=True)
    require(not path.is_symlink() and p.name=='selection.json' and p.is_file(),
            'invalid selection file')
    with p.open("rb") as stream:
        raw=stream.read((4<<20)+1)
    require(0<len(raw)<=4<<20 and hashlib.sha256(raw).hexdigest()==pin,
            'invalid selection digest')
    return decode(raw)


def resolve(a):
    d=read_selection(a.selection,a.selection_sha256)
    # Only the original backend selector uses version 1. The batch
    # resolver owns the exhaustive list and verifies every newer schema.
    require(type(d["schema"]) is int, "invalid selection schema")
    if d["schema"] != 1:
        from offline.selection import resolve_batch
        return resolve_batch(a,d)
    choice=d['selected']
    require(d['schema']==1 and d['device']==a.device and d['app']==digest(ROOT/'SHA256SUMS')
            and d['model_id']==a.registered.name and choice==choose(d['trials']), "incompatible operator selection")
    info=d['trials'][choice]
    require(info["model_id"]==d["model_id"], "wrong model selected")
    a.engine='direct' if choice=='direct' else 'eager'
    if choice=='calibrated':
        a.calibration_profile=a.selection.resolve(strict=True).parent/'calibrated'/'calibration'
        a.calibration_sha256=d['calibration_sha256']
        require(digest(a.calibration_profile/'profile813.json')==a.calibration_sha256,'stale calibration')
    return info['cache_key']


def main(argv):
    p=argparse.ArgumentParser(description=__doc__,prog='asr.py select',allow_abbrev=False)
    p.add_argument('--registered',type=Path,required=True)
    p.add_argument('--expect-id')
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','910B3','auto'],default='910B3')
    p.add_argument('--calibration-manifest',type=Path,required=True)
    p.add_argument('--validation-manifest',type=Path,required=True)
    p.add_argument('--repeats',type=int,default=3)
    a=p.parse_args(argv)
    if a.device=="auto":
        from device_runtime import resolve_cli
        resolve_cli(a)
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
            rc=subprocess.run(cmd,cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT).returncode
        require(order==inputs(test,plan['languages']) and calibrating==inputs(train,plan['languages']),
                "benchmark data changed between runs")
        if rc and label!='native':
            trials[label]=dict(eligible=False,reason="nonzero exit",rc=rc)
            print(label,"excluded",rc,flush=True)
            continue
        require(rc==0,"reference failed, inspect native.log")
        trial,reference=score(work,order,a.repeats+1,reference,key=key,device=a.device,
                              calibrated=label=="calibrated")
        require(trial['model_id']==key,"loaded the wrong model")
        trial["eligible"]=trial['equal']
        if label=='calibrated':
            from calibration import executed
            report=load(work/'tuning.json')
            final=load(work/'calibration-final.json')
            pin=report['sha256']
            require(digest(work/'calibration'/'profile813.json')==pin,"calibration artifact changed")
            active=(report['status']=='accepted' and
                    executed(work,pin,len(order)*(a.repeats+1),report['selected_layers']))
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
