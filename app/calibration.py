"""Data-only FC1 tuning in the model owner's process. Never imports user-supplied modules."""
from pathlib import Path
from copy import deepcopy
import json
import re
from model_shape import emit,require,load,identity
import calib813

def bind(ctx):
    require(ctx.plan["engine"]=="eager","calibration needs the Torch engine")
    return dict(model_id=ctx.key,weights_sha256=ctx.plan['weights_sha256'],runtime=ctx.runtime,
                graph_key=ctx.plan['graph_key'],cache_key=ctx.cache_key,engine='eager',
                reference=ctx.plan.get("cpu_reference","native_fp16"))

def audio(p,languages):
    from offline752 import ingest,read_request
    rows,tasks=ingest(p,languages)
    require(tasks and len(rows)==len(tasks), "invalid, unsupported or missing calibration audio")
    for r,path in tasks:
        yield read_request(r,path),r['language']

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
    # Live counters mutate in the encoder. Preserve the exact installation
    # snapshot, independently of the immutable weight receipt on disk.
    ctx.loaded['calibration']=deepcopy(info)
    print("OPERATOR",info["status"],info.get('selected_layers',[]),info.get("reason",""),flush=True)
    return info


def check_binding(root,evidence,receipt,*,calibrated):
    """Reconstruct the only valid owner snapshot from two independent receipts."""
    require("calibration" not in receipt,"mutated weight receipt")
    expected=dict(receipt)
    applied=root/"applied.json"
    if calibrated:
        expected["calibration"]=load(applied)
    else:
        require(all(not p.exists() and not p.is_symlink() for p in (applied,root/"calibration-final.json")),
                "unexpected calibration receipt")
    require(identity(evidence["bound_model"])==identity(expected)
            and ("plain_eager" not in evidence or evidence["plain_eager"] is (not calibrated)),
            "owner binding or calibration receipt changed")


def all_hits(state,pin,calls):
    """Reject partial activation and integer-looking booleans in measured counters."""
    if type(state) is not dict or type(calls) is not int or calls<0:
        return False
    layers=state.get("selected_layers")
    return (state.get("active") is True and state.get("status")=="int8"
            and isinstance(layers,list) and bool(layers)
            and all(type(n) is int and 0<=n<32 for n in layers) and layers==sorted(set(layers))
            and isinstance(pin,str) and bool(re.fullmatch("[0-9a-f]{64}",pin)) and state.get("sha256")==pin
            and isinstance(state.get("fingerprint"),str) and bool(re.fullmatch("[0-9a-f]{64}",state["fingerprint"]))
            and all(type(state.get(k)) is int and state[k]==v
                    for k,v in (("hits",calls),("bypassed",0),("fallback_count",0))))


def executed(root,pin,calls,layers):
    """Check every measured single-window inference used the same calibrated layers."""
    begin=load(root/"applied.json")
    end=load(root/"calibration-final.json")
    return (type(calls) is int and calls>0 and all_hits(begin,pin,0) and all_hits(end,pin,calls)
            and begin["fingerprint"]==end["fingerprint"]
            and identity(begin["selected_layers"])==identity(end["selected_layers"])==identity(layers))
