"""Data-only FC1 tuning in the model owner's process. Never imports user-supplied modules."""
from pathlib import Path
import json
import re
from model_shape import emit,require
import calib813

def bind(ctx):
    require(ctx.plan["engine"]=="eager","calibration needs the Torch engine")
    return dict(model_id=ctx.key,weights_sha256=ctx.plan['weights_sha256'],runtime=ctx.runtime,
                graph_key=ctx.plan['graph_key'],cache_key=ctx.cache_key,engine='eager',
                reference=ctx.plan.get("cpu_reference","native_fp16"))

def audio(p,languages):
    from offline752 import ingest,header
    rows,tasks=ingest(p,languages)
    require(tasks and len(rows)==len(tasks), "invalid, unsupported or missing calibration audio")
    for r,path in tasks:
        size,raw=header(path,True)
        require(size==r['samples'],'calibration input size changed')
        yield raw,r['language']

def apply(ctx,owner,*,train=None,validation=None,profile=None,pin=None):
    if train is None and profile is None: return None
    if train:
        require(not profile and not pin,"choose either tuning or loading")
        dst=ctx.run/'calibration'
        pairs=list(audio(train,ctx.plan['languages']))
        val=list(audio(validation,ctx.plan['languages'])) if validation else None
        report=calib813.calibrate(owner,pairs,dst,bind(ctx),validation=val)
        emit(ctx.run/'tuning.json',report)
        print('CALIBRATION',report['status'],report['sha256'],flush=True)
        profile=dst
        pin=report['sha256']
    require(isinstance(pin,str) and re.fullmatch('[a-f0-9]{64}',pin), "supply trusted --calibration-sha256")
    info=calib813.install(owner,profile,bind(ctx),expected_sha256=pin)
    emit(ctx.run/'applied.json',info)
    ctx.loaded['calibration']=info
    print("OPERATOR",info["status"],info.get('selected_layers',[]),info.get("reason",""),flush=True)
    return info
