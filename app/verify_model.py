"""Local end-to-end verification of a registered Whisper model, no test audio bundled.

Uses independent offline and online processes, with exactly one model owner at a
time. Every provided utterance is submitted to both loopback listeners. Backends
with dynamic batching can legitimately diverge. Report those divergences and
return a distinct non-zero status rather than discarding changed samples.
"""
from __future__ import annotations

import argparse
import hashlib
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from model_shape import ABI, digest, execution_plan, load, emit, decode, require, identity
from calibration import check_binding,executed
from select_backend import inputs, check_output, check_load, check_trace, read_selection
from offline752 import COMPILATION, ingest, header
from model_registry import registration_path
from service_health import check_health

APP=Path(__file__).resolve().parent


def get(port,path,timeout,audio=None,lang=None,rid=None):
    c=HTTPConnection("127.0.0.1",port,timeout=timeout)
    try:
        if audio is None:
            c.request('GET',path)
        else:
            c.request('POST',path,audio,{'X-Request-Id':rid,'X-Language':lang,
                       'Content-Type':'application/octet-stream'})
        with c.getresponse() as r:
            require(r.status==200 and r.version==11 and not r.headers.get_all("Transfer-Encoding")
                    and len(r.headers.get_all("Content-Length",[]))==1
                    and r.length is not None and 0<r.length<=2_097_152,
                    'failed response on '+path+' HTTP '+str(r.status))
            return decode(r.read())
    finally:
        c.close()


def check_capture(root, plan, receipt):
    """The direct graph receipt describes all physical slots and both KV stacks."""
    graph = load(root / "capture.json")
    expected = dict(model_id=plan["model_id"], cache_key=receipt["cache_key"], slots=plan["slots"],
                    kv_planes=ABI.kv_planes * plan["slots"], dimensions=plan["cache"],
                    graphs=plan["graphs"], operators=plan["operators"])
    require(identity({k: graph[k] for k in expected}) == identity(expected), "wrong direct graph or KV capture")


def check_hardware(runtime, device):
    if device == "910B3":
        target = runtime.get("npu", {})
        require(isinstance(target, dict) and target.get("card") == device
                and type(target.get("total_bytes")) is int and target["total_bytes"] > 0,
                "missing or different Ascend resource receipt")


def check_deployment(root, evidence, expected, calibrated):
    key = expected["model_id"]
    receipt = check_load(root, key, expected["device"])
    check_binding(root, evidence, receipt, calibrated=calibrated)
    meta = load(root / "metadata.json")
    plan = meta["execution_plan"]
    check_hardware(meta["runtime"], expected["device"])
    # CPU settings extend the plan at runtime. Recompute the complete key and
    # independently bind the geometry and choices known before the child starts.
    fixed = {k: v for k, v in expected.items() if k != "graph_key"}
    require(meta["runtime"]["code_sha256"] == digest(APP / "SHA256SUMS")
            and evidence["model"] == key and identity(plan) == identity(evidence["execution_plan"])
            and identity({k: plan[k] for k in fixed}) == identity(fixed)
            and plan["graph_key"] == identity({k: v for k, v in plan.items() if k != "graph_key"})
            and re.fullmatch("[0-9a-f]{64}", receipt["probe_sha256"])
            and all(type(receipt[k]) is int and receipt[k] == plan["graphs"][k]
                    for k in ("encoder_layers", "decoder_layers"))
            and type(receipt["projection"]) is int and receipt["projection"] == plan["operators"]["logits"][-1],
            "wrong model, build, execution plan or readback")
    if expected["engine"] == "direct":
        require(identity(plan) == identity(expected), "different direct plan")
        check_capture(root, plan, receipt)
    else:
        from eager_backend import check_frontend, frontend_mode
        require(plan["eager_frontend"] == frontend_mode(), "different eager CPU frontend")
        if evidence["stopped_cleanly"] is True:
            check_frontend(evidence, online="mode" in evidence)
            from models.whisper.fixed_decoder import validate_work
            from models.whisper.encoder_attention import validate_work as check_encoder
            validate_work(plan,evidence)
            check_encoder(plan,evidence)
    return receipt


def check_direct_shutdown(evidence, calls, *, online):
    failure = "failed" if online else "broker_failed"
    require(evidence["stopped_cleanly"] is True and evidence["drained"] is True
            and evidence["errors"] == [] and evidence[failure] is None
            and type(evidence["handled"]) is int and evidence["handled"] == calls
            and evidence["model_cleanup"] == "closed" and evidence.get("restart_required", False) is False
            and type(evidence.get("live_workers", 0)) is int and evidence.get("live_workers", 0) == 0
            and "failure_type" not in evidence,
            "direct model did not finish and release all work")


def check_reply(response, ready, rid, language, pcm_digest):
    require(response["request_id"] == rid and response["language"] == language
            and response["pcm_sha256"] == pcm_digest and response["mode"] == ready["mode"]
            and response["ok"] is True and response["eos"] is True and response["error"] is None
            and isinstance(response["text"], str) and response["text"].strip(),
            "invalid response identity, EOS or text")
    tokens = response["tokens"]
    require(type(tokens) is list and 0 < len(tokens) <= ready["execution_plan"]["max_tokens"]
            and all(type(t) is int and 0 <= t < ready["bound_model"]["projection"] for t in tokens),
            "invalid output tokens")


def main(argv):
    parser=argparse.ArgumentParser(description=__doc__,prog='asr.py verify-model',allow_abbrev=False)
    parser.add_argument('--registered',type=Path,required=True)
    parser.add_argument('--expect-id')
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--device',choices=['cpu','910B3','auto'],default='910B3')
    parser.add_argument('--engine',choices=['auto','direct','eager'],default='auto')
    parser.add_argument('--batch-size',type=int,help='use the same explicit eager batch limit on both routes, 1..20')
    parser.add_argument('--selection',type=Path)
    parser.add_argument('--selection-sha256')
    parser.add_argument('--timeout',type=int,default=1200,help='time limit in seconds per startup or individual HTTP request')
    a=parser.parse_args(argv)
    if a.device=="auto":
        from device_runtime import resolve_cli
        resolve_cli(a)
    require(1<=a.timeout<=86400, 'invalid timeout')
    root=a.run.resolve()
    reg=registration_path(a.registered,a.expect_id)
    order=a.manifest.resolve(strict=True)
    require(not (root.is_relative_to(APP) or root.is_relative_to(reg) or root.exists()), 'choose a fresh external run directory')
    require(a.expect_id is None or a.expect_id==reg.name, 'wrong model requested')
    key=reg.name
    card=load(reg/'model.json')
    require(card["model_id"]==key,"registration metadata differs from the requested model")
    langs=sorted(card['spec']['prompts'])
    signed=inputs(order,langs)
    args=['--registered',str(reg),'--expect-id',key,'--device',a.device,'--engine',a.engine]
    if a.batch_size is not None:
        from models.whisper.batches import batch_request, bind_width
        require(not a.selection and not a.selection_sha256 and a.engine!='direct',
                'use batch verification with a plain eager model')
        args+=['--batch-size',str(batch_request('online',a.batch_size))]
    calibrated=False
    requested='eager' if a.batch_size is not None else a.engine
    if a.selection or a.selection_sha256:
        require(a.engine=='auto' and a.selection and a.selection_sha256,'supply both selection file and its trusted digest')
        choice=read_selection(a.selection,a.selection_sha256)
        require(choice["schema"]==1,"verify-model needs an online-compatible selection, or use an explicit batch width")
        calibrated=choice["selected"]=="calibrated"
        requested="direct" if choice["selected"]=="direct" else "eager"
        if calibrated:
            pin=choice["calibration_sha256"]
            layers=choice["trials"]["calibrated"]["layers"]
        args+=['--selection',str(a.selection.resolve(strict=True)),'--selection-sha256',a.selection_sha256]
    expected_plan=execution_plan(card,a.device,requested)
    if a.batch_size is not None:
        bind_width(expected_plan,a.batch_size,a.batch_size)
    from model_runtime import bind_eager_options
    bind_eager_options(expected_plan)
    direct=expected_plan["engine"]=="direct"
    os.umask(0o077)
    root.mkdir(mode=0o700,parents=True,exist_ok=False)
    # CANN can create fusion_result.json in the child working directory.
    base=[sys.executable,'-Bu',str(APP/'asr.py')]
    job=root/'batch'
    print("Verifying offline", key, flush=True)
    with (root/'batch.log').open('xb') as f:
        subprocess.run(base+['offline',*args,'--manifest',str(order),'--run',str(job)],check=True,
                       cwd=root,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,
                       timeout=a.timeout*(1+len(signed)))
    summary=load(job/'summary.json')
    left=check_deployment(job,summary,expected_plan,calibrated)
    require(summary['stopped_cleanly'] is True and summary["engine"]==(COMPILATION if direct else "eager")
            and len(summary["orders"])==1 and all(type(summary[k]) is int for k in ("start_ns","ready_ns","exit_ns"))
            and 0<summary["start_ns"]<=summary["ready_ns"]<=summary["orders"][0]["finish"]<=summary["exit_ns"],
            'offline owner did not drain or changed')
    if direct:
        check_direct_shutdown(summary,len(signed),online=False)
    if calibrated:
        require(executed(job,pin,len(signed),layers),"offline calibration incomplete")
    rows=[decode(b) for b in (job/'outputs/000.jsonl').read_bytes().splitlines()]
    require(len(rows)==len(signed) and signed==inputs(order,langs),'incomplete output or changed input')
    values=[(check_output(row,expected),row["tokens"],row["text"])
            for row,expected in zip(rows,signed,strict=True)]
    check_trace(job,0,summary["orders"][0],signed,values,summary["ready_ns"],
                None if direct else summary["execution_plan"])
    _,jobs=ingest(order,langs)
    live=root/'live'
    changed=[]
    count=0
    print("Verifying two online listeners",flush=True)
    with (root/'live.log').open('xb') as f:
        proc=subprocess.Popen(base+['online',*args,'--ports','0','0','--run',str(live)],
                            cwd=root,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
        try:
            limit=time.monotonic()+a.timeout
            while not (live/'ready.json').exists():
                require(proc.poll() is None,'online failed, inspect live.log')
                require(time.monotonic()<limit,'online startup timeout')
                time.sleep(.15)
            info=load(live/'ready.json')
            ports=info['ports']
            right=check_deployment(live,info,expected_plan,calibrated)
            require(identity(left)==identity(right) and identity(info["execution_plan"])==identity(summary["execution_plan"])
                    and type(info["pid"]) is int and info["pid"]==proc.pid and info["languages"]==langs
                    and info["mode"]==("DEXQ" if direct else "eager")
                    and type(ports) is list and len(ports)==2 and ports[0]!=ports[1]
                    and all(type(port) is int and 1<=port<=65535 for port in ports),
                    'offline and online deployments differ')
            if direct:
                require(info["release"]=="AscendVox" and type(info["active"]) is int
                        and info["active"]==expected_plan["slots"],"wrong direct listener profile")
            else:
                require(type(info["batch_size"]) is int and info["batch_size"]==(a.batch_size or 1),
                        "different eager width")
            for side,port in enumerate(ports):
                check_health(get(port,'/healthz',a.timeout),info,side)
            for i,((query,p),row) in enumerate(zip(jobs,rows,strict=True)):
                n,b=header(p,True)
                sig=hashlib.sha256(b).hexdigest()
                lang=query['language']
                require(sig==signed[i][4] and n==signed[i][3] and lang==signed[i][2], 'input changed')
                for side,port in enumerate(ports):
                    rid=f'probe-{i}-{side}'
                    v=get(port,'/v1/transcribe',a.timeout,b,lang,rid)
                    check_reply(v,info,rid,lang,sig)
                    count+=1
                    if (v['text'],v['tokens'])!=(row['text'],row['tokens']):
                        changed.append(dict(index=i,side=side,text=v['text']!=row['text'],
                                            tokens=v['tokens']!=row['tokens']))
        finally:
            if proc.poll() is None:
                if live.exists():(live/'STOP').touch()
                else:proc.terminate()
                try:proc.wait(timeout=180)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:proc.wait(timeout=60)
                    except subprocess.TimeoutExpired:proc.kill();proc.wait()
    exit_info=load(live/'exit.json')
    final=check_deployment(live,exit_info,expected_plan,calibrated)
    require(proc.returncode==0 and exit_info['stopped_cleanly'] is True and identity(final)==identity(right) and
            all(identity(info[k])==identity(exit_info[k]) for k in ("pid","mode","execution_plan","bound_model")) and
            count==2*len(rows) and signed==inputs(order,langs), 'incomplete shutdown or changed input')
    result=dict(model_id=key,engine=expected_plan["engine"],device=a.device,
                input_signature=identity(signed),offline=len(rows),online=count,ports=ports,
                stopped_cleanly=True,probe_sha256=left['probe_sha256'],cache_key=left['cache_key'],
                differences=changed,equal=not changed)
    if direct:
        check_direct_shutdown(exit_info,count,online=True)
        expected_counts=[{"accepted":len(rows),"200":len(rows)} for _ in ports]
        require(all(identity(exit_info[k])==identity(info[k]) for k in ("release","active"))
                and identity(exit_info["responses"])==identity(expected_counts),
                "direct listener counts or profile changed")
        result.update(active=info["active"],listeners=exit_info["responses"],model_cleanup=exit_info["model_cleanup"])
    else:
        if calibrated:
            require(executed(live,pin,count,layers),"online calibration incomplete")
            result.update(calibration_sha256=pin,selected_layers=layers)
        width=a.batch_size or 1
        physical=exit_info["physical_widths"]
        checks=exit_info["counts"]
        result.update(frontend=dict(offline=summary["frontend"],online=exit_info["frontend"]))
        require(type(exit_info["batch_size"]) is int and type(info["batch_size"]) is int and
                exit_info["batch_size"]==info["batch_size"]==width and exit_info["ports"]==ports and
                all(type(exit_info[k]) is int for k in ("start_ns","ready_ns","exit_ns")) and
                0<exit_info["start_ns"]<=exit_info["ready_ns"]<=exit_info["exit_ns"] and
                all(identity(exit_info[k])==identity(info[k]) for k in ("start_ns","ready_ns")) and
                exit_info["failure"] is None and type(exit_info["calls"]) is int and exit_info["calls"]==count and
                all(type(checks[k]) is int and checks[k]==count for k in ("accepted","200","batches","batch_1","backend_rows"))
                and not any(checks.get(k) for k in ("write_failed","connection_limit","worker_start_failed")) and
                identity(physical)==identity({"1":count}) and type(summary["calls"]) is int and summary["calls"]==len(rows),
                "inconsistent eager owner receipts")
        full,tail=divmod(len(rows),width)
        widths={str(width):full} if full else {}
        if tail:widths[str(tail)]=1
        require(identity(summary["physical_widths"])==identity(widths),"offline physical batch receipt mismatch")
        result.update(batch_size=width,offline_widths=widths,online_widths=physical)
    emit(root/'acceptance.json',result)
    print(json.dumps(dict(offline=len(rows),online=count,changed=len(changed),directory=str(root))))
    return 3 if changed else 0
