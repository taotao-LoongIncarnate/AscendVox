#!/usr/bin/env python3
"""Submit real WAV files to a loopback NaijaVox instance. Standard library only."""
from __future__ import annotations
import argparse, concurrent.futures, hashlib, http.client, json, threading, time, uuid
from pathlib import Path
from local_http import LANGS,pcm_from_wav

def require(ok,why):
    if not ok:raise RuntimeError(why)

def request(port,method,path,*,data=None,rid=None,timeout=120,extra=None):
    c=http.client.HTTPConnection('127.0.0.1',port,timeout=timeout)
    headers={'Content-Type':'audio/wav'}
    if rid:headers['X-Request-ID']=rid
    headers.update(extra or {})
    try:
        c.request(method,path,body=data,headers=headers)
        res=c.getresponse()
        raw=res.read()
        if not raw and res.status==503:return 503,{'error':'connection_limit'}
        msg=json.loads(raw)
        require(res.getheader('X-Request-ID')==msg.get('request_id'),'response ID header differs')
        if rid:require(rid==msg['request_id'],'request ID changed')
        return res.status,msg
    finally:c.close()

def wait_ready(port,seconds):
    stop=time.monotonic()+seconds
    last='loading'
    while True:
        try:
            status,msg=request(port,'GET','/readyz',timeout=3.)
            if status==200 and msg.get('state')=='ready':return msg
            last=msg.get('state',str(status))
        except (OSError,http.client.HTTPException) as exc:last=type(exc).__name__
        if time.monotonic()>=stop:raise TimeoutError('ready timeout: '+last)
        time.sleep(.5)

def samples(path):
    pool={k:[] for k in LANGS}
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():continue
        r=json.loads(line)
        lang=r.get('language',r.get('lang'))
        if lang not in pool or len(pool[lang])>=16:continue
        audio=path.parent/r.get('audio',r.get('audio_path',''))
        body=audio.read_bytes()
        sha=hashlib.sha256(body).hexdigest()
        if r.get('sha256') or r.get('audio_sha256'):
            require(sha==(r.get('sha256') or r.get('audio_sha256')).lower(),'WAV SHA mismatch')
        seconds=len(pcm_from_wav(body))/32000
        pool[lang].append((abs(seconds-5.),lang,body,sha))
        if all(len(l)>=16 for l in pool.values()):break
    require(all(pool.values()),'need at least one recording in each of en/ha/ig/yo/pcm')
    return {k:[v[1:] for v in sorted(seq,key=lambda x:x[0])] for k,seq in pool.items()}

def series(port,pool,sizes,timeout,show=False):
    begin=uuid.uuid4().hex[:12]
    seen=set()
    rows=[]
    offset=0
    for index,n in enumerate(sizes):
        barrier=threading.Barrier(n)
        def one(j):
            i=offset+j
            lang=LANGS[i%len(LANGS)]
            _,body,sha=pool[lang][(i//len(LANGS))%len(pool[lang])]
            rid=f'{begin}-{i:03d}'
            barrier.wait(timeout=15)
            start=time.monotonic()
            status,msg=request(port,'POST','/v1/transcribe?language='+lang,data=body,rid=rid,timeout=timeout)
            wall=round((time.monotonic()-start)*1000,3)
            require(status==200,f'{rid}: HTTP {status} {msg.get("error")}')
            require(msg['language']==lang and msg['language_token']=='<|'+lang+'|>','language remapping error')
            require(msg['eos'] and not msg['truncated'] and msg['token_count']>0 and msg['text'].strip(),
                    'empty or truncated transcript')
            require(msg['audio_ms']==round(len(pcm_from_wav(body))/32,3),'audio and reply lengths differ')
            r=dict(request_id=rid,group=index,language=lang,audio_sha256=sha,text_sha256=hashlib.sha256(
                    msg['text'].encode('utf8')).hexdigest(),client_ms=wall,
                    new_shape=msg.get('new_shape'),graph_width=msg['graph_width'],padding_rows=msg['padding_rows'],
                    **{k:msg[k] for k in ['batch_id','batch_size','queue_ms','inference_ms','latency_ms','token_count','stages_ms']})
            if show:r['text']=msg['text']
            return r
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as executor:
            result=list(executor.map(one,range(n)))
        for r in result:
            require(r['request_id'] not in seen,'duplicate response ID')
            seen.add(r['request_id'])
        rows.extend(result)
        offset+=n
        print(json.dumps(dict(group=index,submitted=n,physical_batches=sorted({r['batch_id'] for r in result}),
                              physical_widths=sorted({r['batch_size'] for r in result}),
                              cold_batches=sorted({r['batch_id'] for r in result if r.get('new_shape')}),
                              max_client_ms=max(r['client_ms'] for r in result))),flush=True)
        if show:print(json.dumps(result,ensure_ascii=False),flush=True)
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port',type=int,default=8765)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--sizes',nargs='+',type=int,help='default 1, full, 3, 1, full')
    p.add_argument('--wait-ready',type=float,default=300.)
    p.add_argument('--timeout',type=float,default=120.)
    p.add_argument('--show-text',action='store_true')
    p.add_argument('--require-warm',action='store_true',help='require all physical batches to reuse an existing shape')
    p.add_argument('--save',type=Path,help='new JSON result file')
    args=p.parse_args()
    require(0<args.port<=65535 and 0<args.timeout<=3600 and 0<=args.wait_ready<=3600,'invalid timeout or port')
    pool=samples(args.manifest)
    first=wait_ready(args.port,args.wait_ready)
    require(first.get('card')=='910B2' and first.get('model')=='naijavox' and first.get('dtype')=='float16'
            and first.get('parity_count',0)>0,'real 910B2 FP16 service with parity required')
    b=first['batch_limit']
    sizes=args.sizes or [1,b,min(3,b),1,b]
    require(1<=len(sizes)<=32 and all(1<=x<=40 for x in sizes),'use groups in 1..40')
    rows=series(args.port,pool,sizes,args.timeout,args.show_text)
    last=wait_ready(args.port,5)
    require(last['run_id']==first['run_id'],'service restarted during test')
    require(last['shapes']['peak_roots']<=last['shapes']['max_roots'],'shape cap overrun')
    if b>1 and max(sizes)>1:require(max(x['batch_size'] for x in rows)>1,'no coalesced requests observed')
    cold=sorted({r['batch_id'] for r in rows if r.get('new_shape')})
    warm_ok=all(r.get('new_shape') is False for r in rows)
    batches={r['batch_id']:r for r in rows}
    require(all(r['batch_size']==sum(t['batch_id']==i for t in rows) and
                r['batch_size']+r['padding_rows']==r['graph_width'] for i,r in batches.items()),
            'physical/logical batch count mismatch')
    summary=dict(run_id=last['run_id'],requests=len(rows),languages=sorted({r['language'] for r in rows}),
                 cold_batches=cold,all_batches_warm=warm_ok,warm_shapes=first.get('warm_shapes'),
                 padding_rows=sum(t['padding_rows'] for t in batches.values()),round_batch=last['round_batch'],
                 card=last['card'],frontend=last['frontend'],extra=last['extra'],shapes=last['shapes'],
                 max_batch=max(x['batch_size'] for x in rows),ok=not args.require_warm or warm_ok)
    if args.save:
        with args.save.open('x',encoding='utf-8') as f:
            json.dump(dict(summary=summary,requests=rows,before=first,after=last),f,indent=2,ensure_ascii=False)
    print(json.dumps(summary,ensure_ascii=False),flush=True)
    require(summary['ok'],'at least one physical batch required a cold shape or omitted its shape flag')

if __name__=='__main__':main()

