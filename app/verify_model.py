"""Local end-to-end verification of a registered Large-v3 model, no test audio bundled.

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
import subprocess
import sys
import time

from model_shape import load, emit, decode, require, identity
from select_backend import inputs
from offline752 import ingest, header
from model_registry import registration_path

APP=Path(__file__).resolve().parent


def get(port,path,timeout,audio=None,lang=None,rid=None):
    c=HTTPConnection("127.0.0.1",port,timeout=timeout)
    try:
        if audio is None:
            c.request('GET',path)
        else:
            c.request('POST',path,audio,{'X-Request-Id':rid,'X-Language':lang,
                       'Content-Type':'application/octet-stream'})
        r=c.getresponse()
        raw=r.read(2_097_153)
        require(r.status==200 and len(raw)<=2_097_152,'failed response on '+path+' HTTP '+str(r.status))
        return decode(raw)
    finally:
        c.close()


def check_load(root,key):
    model=load(root/'metadata.json')
    receipt=load(root/'loaded.json')
    require(receipt['model_id']==model['model']==key and receipt['cache_key']==model['cache_key'] and
            receipt['probes']>=5 and receipt['parameters_checked']>0, 'weight proof missing')
    if model['execution_plan']['engine']=='direct':
        graph=load(root/'capture.json')
        require(graph['model_id']==key and graph['cache_key']==model['cache_key'] and
                graph['slots']==model['execution_plan']['slots'], 'invalid capture proof')
    return receipt


def main(argv):
    parser=argparse.ArgumentParser(description=__doc__,prog='asr.py verify-model',allow_abbrev=False)
    parser.add_argument('--registered',type=Path,required=True)
    parser.add_argument('--expect-id')
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--device',choices=['cpu','910B3'],default='910B3')
    parser.add_argument('--engine',choices=['auto','direct','eager'],default='auto')
    parser.add_argument('--selection',type=Path)
    parser.add_argument('--selection-sha256')
    parser.add_argument('--timeout',type=int,default=1200,help='time limit in seconds per startup or individual HTTP request')
    a=parser.parse_args(argv)
    require(1<=a.timeout<=86400, 'invalid timeout')
    root=a.run.resolve()
    reg=registration_path(a.registered,a.expect_id)
    order=a.manifest.resolve(strict=True)
    require(not (root.is_relative_to(APP) or root.is_relative_to(reg) or root.exists()), 'choose a fresh external run directory')
    require(a.expect_id is None or a.expect_id==reg.name, 'wrong model requested')
    key=a.registered.name
    langs=sorted(load(reg/'model.json')['spec']['prompts'])
    signed=inputs(order,langs)
    args=['--registered',str(reg),'--expect-id',key,'--device',a.device,'--engine',a.engine]
    if a.selection or a.selection_sha256:
        require(a.engine=='auto' and a.selection and a.selection_sha256,'supply both selection file and its trusted digest')
        args+=['--selection',str(a.selection.resolve(strict=True)),'--selection-sha256',a.selection_sha256]
    os.umask(0o077)
    root.mkdir(mode=0o700,parents=True,exist_ok=False)
    base=[sys.executable,'-Bu',str(APP/'asr.py')]
    job=root/'batch'
    print("Verifying offline", key, flush=True)
    with (root/'batch.log').open('xb') as f:
        subprocess.run(base+['offline',*args,'--manifest',str(order),'--run',str(job)],check=True,
                       cwd=APP,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
    left=check_load(job,key)
    require(load(job/'summary.json')['stopped_cleanly'], 'offline owner did not drain')
    rows=[decode(b) for b in (job/'outputs/000.jsonl').read_bytes().splitlines()]
    require(len(rows)==len(signed) and signed==inputs(order,langs),'incomplete output or changed input')
    for row,expected in zip(rows,signed,strict=True):
        require(tuple(row[k] for k in ('index','request_id','language','samples'))==expected[:4]
                and row['ok'] is True and row['eos'] is True and row['text'].strip() and row['tokens'],
                'invalid offline result')
    _,jobs=ingest(order,langs)
    live=root/'live'
    changed=[]
    count=0
    print("Verifying two online listeners",flush=True)
    with (root/'live.log').open('xb') as f:
        proc=subprocess.Popen(base+['online',*args,'--ports','0','0','--run',str(live)],
                            cwd=APP,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
        try:
            limit=time.monotonic()+a.timeout
            while not (live/'ready.json').exists():
                require(proc.poll() is None,'online failed, inspect live.log')
                require(time.monotonic()<limit,'online startup timeout')
                time.sleep(.15)
            info=load(live/'ready.json')
            ports=info['ports']
            right=check_load(live,key)
            require(info['model']==key and left==right and len(set(ports))==len(ports)==2,
                    'offline and online deployments differ')
            for port in ports:get(port,'/healthz',a.timeout)
            for i,((query,p),row) in enumerate(zip(jobs,rows,strict=True)):
                n,b=header(p,True)
                sig=hashlib.sha256(b).hexdigest()
                lang=query['language']
                require(sig==signed[i][4] and n==signed[i][3] and lang==signed[i][2], 'input changed')
                for side,port in enumerate(ports):
                    rid=f'probe-{i}-{side}'
                    v=get(port,'/v1/transcribe',a.timeout,b,lang,rid)
                    require(v['request_id']==rid and v['ok'] is True and v['eos'] is True and v['tokens']
                            and v['text'].strip() and v['language']==lang and v['pcm_sha256']==sig,
                            'invalid online response')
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
    require(proc.returncode==0 and load(live/'exit.json')['stopped_cleanly'] and
            count==2*len(rows) and signed==inputs(order,langs), 'incomplete shutdown or changed input')
    result=dict(model_id=key,engine=load(job/'metadata.json')['execution_plan']['engine'],device=a.device,
                input_signature=identity(signed),offline=len(rows),online=count,ports=ports,
                stopped_cleanly=True,probe_sha256=left['probe_sha256'],cache_key=left['cache_key'],
                differences=changed,equal=not changed)
    emit(root/'acceptance.json',result)
    print(json.dumps(dict(offline=len(rows),online=count,changed=len(changed),directory=str(root))))
    return 3 if changed else 0
