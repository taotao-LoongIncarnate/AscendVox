"""Offline installation test for two ready HTTP endpoints. Standard library only.
All audio, text, IDs and token lists stay in the calling process. No model or
inference module is imported. Use only the trusted installation's client642.py.
"""
import argparse, concurrent.futures, hashlib, http.client, importlib.util, json, math
import socket, sys, threading, time, unicodedata, uuid, wave
from collections import Counter, defaultdict
from pathlib import Path

tick=time.monotonic_ns
def digest(blob):return hashlib.sha256(blob).hexdigest()
def freeze(data):
    return digest(json.dumps(data,ensure_ascii=True,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
class Issue(Exception):pass
def need(test,code):
    if not test:raise Issue(code)
def strict(raw):
    def pairs(items):
        d=dict(items)
        need(len(d)==len(items),'duplicate_field')
        return d
    return json.loads(raw,object_pairs_hook=pairs)
def read(path):return strict(Path(path).read_bytes())
def client(app):
    p=Path(app)/'client642.py'
    s=importlib.util.spec_from_file_location('_test_http_client',p)
    module=importlib.util.module_from_spec(s)
    s.loader.exec_module(module)
    return module.consume

class Bytes:
    """Rebuild committed UTF-8 prefixes from the installed public vocabulary."""
    def __init__(self,v):self.v=v
    @classmethod
    def load(cls,app,model):
        p=Path(app)/'kit/app/fullserve157/_full157/aux'/model/'tokenizer.json'
        return cls.fromspec(read(p))
    @classmethod
    def fromspec(cls,spec):
        alphabet=set(range(33,127))|set(range(161,173))|set(range(174,256))
        m={chr(c):c for c in alphabet}
        for i,c in enumerate(sorted(set(range(256))-alphabet)):m[chr(256+i)]=c
        v={i:bytes(m[ch]for ch in word) for word,i in spec['model']['vocab'].items()}
        need(spec['decoder']['type']=='ByteLevel'and sorted(v)==list(range(50257)),'wrong_tokenizer')
        return cls(v)
    def text(self,ids):
        return b''.join(self.v[x]for x in ids).decode('utf8','replace')
    def first(self,ids):
        for n in range(1,min(16,len(ids))+1):
            s=self.text(ids[:n]).lstrip()
            for j,ch in enumerate(s):
                if not ch.isspace():continue
                word=s[:j]
                if '\ufffd'in word or any(unicodedata.category(c)in ('Cc','Cf','Cs')for c in word):break
                if any(c.isalnum()for c in word):return n,word
        return None

def repeat(ids):
    # Alert only. Never change tokens, stop decoding or retract a successful final.
    streak=[0]*(len(ids)//3+1);longest=run=periodic=0
    for i,x in enumerate(ids):
        run=run+1 if i and ids[i-1]==x else 1
        longest=max(run,longest)
        for p in range(1,min(i+1,len(streak))):
            streak[p]=streak[p]+1 if ids[i-p]==x else 0
            if streak[p]>=2*p:periodic=max(periodic,p+streak[p])
    return longest,periodic

def inspect_wire(dec,identity,outer,frames,calls):
    rid,lang,pcm=identity
    need(type(outer)is int and len(frames)in (1,2),'event_count')
    for row in frames:
        need(isinstance(row,dict)and row.get('request_id')==rid and row.get('language')==lang,'wrong_owner')
    first=frames[0]if len(frames)==2 else None
    y=frames[-1]
    need(y.get('event')=='final'and y.get('pcm_sha256')==pcm,'missing_or_wrong_final')
    need(y.get('mode')=='DEXQ','unexpected_mode')
    ids=y.get('tokens');text=y.get('text');code=y.get('http_status')
    need(isinstance(ids,list)and len(ids)<=256 and all(type(i)is int and i in dec.v for i in ids),'token_domain')
    need(type(text)is str and text==dec.text(ids).strip(),'text_token_mismatch')
    ok=code==200
    need(type(code)is int and outer==(200 if first else code),'status')
    if ok:
        need(y.get('ok')is True and y.get('eos')is True and y.get('error','missing')is None and
             0<len(ids)<256 and text.strip(),'success_eos')
    else:
        need(code==422 and y.get('ok')is False and y.get('eos')is False and
             y.get('error')=='no_eos'and len(ids)==256,'failure_or_partial')
    expected=dec.first(ids)
    updates=[];notice=None
    if first:
        n=first.get('tokens_read');w=first.get('text')
        need(first.get('event')=='first'and type(n)is int and type(w)is str and
             expected==(n,w)and text.split(maxsplit=1)[:1]==[w],'first_boundary')
        updates.append((1,rid,'pending',w))
        notice=(n,w)
    if ok:updates.append((len(frames),rid,'final',text))
    elif first:updates.append((2,rid,'retract',''))
    need(calls==updates,'wrong_editor_actions')
    longest,periodic=repeat(ids)
    return dict(code=code,notice=notice,eligible=bool(expected),repeat=longest>=8 or periodic>=12,
        run=longest,periodic=periodic,answer=freeze([ids,text,code,y['eos'],y['error']]),
        first=notice[1]if notice else None)

class Tap:
    def __init__(self,r):
        self.r=r;self.status=r.status;self.headers=r.headers;self.chunked=r.chunked
        self.lines=[];self.updates=[];self.end=False
    def readline(self,n):
        b=self.r.readline(n)
        if b:self.lines.append(b)
        return b
    def read(self,n):
        b=self.r.read(n)
        self.end=not b
        return b
    def change(self,rid,kind,text):self.updates.append((len(self.lines),rid,kind,text))

def consume_one(consume,dec,identity,response):
    w=Tap(response)
    if not w.chunked or w.headers.get_content_type()!='application/x-ndjson':
        raise Issue('nonstream_http_'+str(w.status))
    try:y=consume(w,*identity[:2],w.change)
    except Exception as err:
        moves=w.updates
        pending=bool(moves and moves[0][2]=='pending')
        if pending:
            need(len(moves)==2 and moves[0][1]==identity[0] and moves[-1][1:]==(identity[0],'retract',''),
                'unsafe_after_disconnect')
        else:need(not moves,'unexpected_commit_on_failure')
        if isinstance(err,TimeoutError):
            raise Issue('timeout_retracted'if pending else 'timeout')from None
        raise Issue('aborted_retracted'if pending else 'aborted')from None
    need(w.end and w.lines and all(b.endswith(b'\n')for b in w.lines),'truncated_or_extra')
    frames=[strict(b)for b in w.lines]
    need(y==frames[-1],'wrong_client_return')
    return inspect_wire(dec,identity,w.status,frames,w.updates),y

def audio(path):
    if path.suffix.lower()in ('.pcm','.s16le'):
        need(path.stat().st_size<=960000,'too_long')
        b=path.read_bytes()
    else:
        with wave.open(str(path),'rb')as w:
            need((w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getcomptype())==(1,2,16000,'NONE'),'wav_format')
            n=w.getnframes()
            need(n<=480000,'too_long')
            b=w.readframes(n)
            need(len(b)==n*2,'wav_length')
    need(0<len(b)<=960000 and not len(b)%2,'pcm_length')
    return b

def inputs(path,root,languages):
    base=(root or path.parent).resolve(strict=True)
    cases=[];seen=set()
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():continue
        r=strict(line)
        need(set(r)<={'language','path','request_id','pad_ms','pcm_sha256'} and
             r['language']in languages,'manifest_fields')
        name=Path(r['path'])
        need(not name.is_absolute(),'absolute_path')
        f=(base/name).resolve(strict=True)
        need(f.is_relative_to(base) and f.is_file(),'outside_root')
        data=audio(f);h=digest(data)
        need(r.get('pcm_sha256',h)==h and h not in seen,'pcm_or_duplicate')
        seen.add(h)
        ms=r.get('pad_ms',0)
        need(type(ms)is int and ms>=0 and len(data)+32*ms<=960000,'padding')
        cases.append((h,'original',r['language'],data))
        if ms:
            silence=bytes(32*ms)
            cases.extend([(h,'lead',r['language'],silence+data),(h,'tail',r['language'],data+silence)])
    need(0<len(cases)<=256,'empty_or_not_short')
    return cases

def health(ports,meta):
    for i,port in enumerate(ports):
        c=http.client.HTTPConnection('127.0.0.1',port,timeout=4)
        try:
            c.request('GET','/healthz')
            r=c.getresponse()
            h=strict(r.read(16384))
            need(r.status==200 and h['ready']is True and h['pid']==meta['pid']and h['lane']==i
                 and set(h['languages'])==set(meta['languages'])and h['mode']==meta['mode'],'wrong_listener')
        finally:c.close()

def once(c,case,rid,consume,dec):
    base,kind,lang,data=case
    pcm=digest(data)
    start=tick()
    c.request('POST','/v1/transcribe/first',body=data,headers={'Content-Type':'application/octet-stream',
        'X-Request-Id':rid,'X-Language':lang,'Content-Length':str(len(data))})
    with c.getresponse()as r:
        v,y=consume_one(consume,dec,(rid,lang,pcm),r)
        end=tick()
    b=y.get('timing_ms',{}).get('backend')
    valid=type(b)in (int,float) and math.isfinite(b) and 0<b*1e6<=end-start+2
    v['span']=(start,end,round(b*1e6))if valid else None
    return v

def replay(ports,cases,consume,dec,clients):
    # Two opposite ports per input. Interleave distinct audio, reusing each HTTP connection.
    rows={};run=uuid.uuid4().hex[:16];lock=threading.Lock()
    n=min(clients//2,len(cases))
    start=threading.Barrier(2*n,timeout=10)
    def worker(j):
        side=j%2
        c=http.client.HTTPConnection('127.0.0.1',ports[side],timeout=35)
        try:
            start.wait()
            for i in range(j//2,len(cases),n):
                try:
                    v=once(c,cases[i],f't{run}-{i}-{side}',consume,dec)
                except Exception as e:
                    c.close()
                    v=dict(fault=e.args[0]if isinstance(e,Issue)else 'timeout'if isinstance(e,TimeoutError)else 'transport_or_protocol')
                with lock:rows[i,side]=v
        finally:c.close()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2*n)as pool:
        for f in [pool.submit(worker,j)for j in range(2*n)]:f.result()
    return rows

def intersects(a,b):
    # Each backend interval is inside its client window. If their lengths exceed
    # the containing span, two different exclusive workers had to be active.
    return bool(a and b and a[2]+b[2]>max(a[1],b[1])-min(a[0],b[0])+1000000)
def lower_bound(rows):
    marks=[]
    for y in rows.values():
        if y.get('span'):
            start,end,d=y['span']
            a,b=end-d+500000,start+d-500000
            if a<b:marks.extend(((a,1),(b,-1)))
    high=cur=0
    for _,dx in sorted(marks):cur+=dx;high=max(high,cur)
    return high

def aggregate(rows,plan,model,weight,expect=None,slots=False):
    # Digest the whole ordered cohort; no per-utterance transcript, fingerprint or identifiers in output.
    n=len(plan);failed=Counter();status=Counter();bylang=defaultdict(Counter)
    totals=Counter();signature=[];group={};drift=Counter()
    for i,(base,flag,lang,pcm)in enumerate(plan):
        both=[]
        for side in (0,1):
            z=rows.get((i,side),{'fault':'missing'})
            if 'fault'in z:failed[z['fault']]+=1;continue
            both.append(z)
            status[z['code']]+=1
            bylang[lang][str(z['code'])]+=1
            for key,val in (
                ('sent',bool(z['notice'])),('eligible',z['eligible']),('eligible_silent',z['eligible']and not z['notice']),
                ('retracted',z['code']==422 and bool(z['notice'])),('direct_422',z['code']==422 and not z['notice']),
                ('repeat_success',z['repeat']and z['code']==200),('repeat_422',z['repeat']and z['code']==422)):
                totals[key]+=bool(val)
        if len(both)!=2:continue
        a,b=both
        if intersects(a.get('span'),b.get('span')):totals['same_pcm_overlap']+=1
        if a['answer']!=b['answer']:drift['cross_port_final']+=1
        if a['notice']!=b['notice']:drift['cross_port_notice']+=1
        signature.append([lang,pcm,flag,a['answer'],a['notice']])
        group[base,flag]=a
    for (base,flag),a in group.items():
        if flag=='original' or (base,'original') not in group:continue
        raw=group[base,'original']
        totals[flag+'_pairs']+=1
        totals[flag+'_different']+=a['answer']!=raw['answer']
        totals[flag+'_notice_different']+=a['notice']!=raw['notice']
        totals[flag+'_word_different']+=a['first']!=raw['first']
    need(set(rows)<={(i,s)for i in range(n)for s in (0,1)},'unexpected_rows')
    ok=not failed and not drift
    contract=dict(schema='first705-1',model=model,weights_sha256=weight,
        cohort=freeze(plan),outcomes=freeze(signature)if ok else None)
    same=contract==expect if expect is not None else None
    overlap=totals['same_pcm_overlap']>0
    coverage=overlap or not slots
    accepted=ok and coverage and (same if expect is not None else status[422]==0)
    return dict(contract=contract,baseline_match=same,paired=ok,accepted=accepted,
        all_succeeded=not failed and status[200]==2*n,planned=2*n,complete=sum(status.values()),
        sources=len(set(r[0]for r in plan)),conditions=n,status=dict(status),by_language=dict(bylang),
        flags=dict(totals),faults=dict(failed),drift=dict(drift),same_pcm_overlap_proven=overlap,
        active_workers_lower_bound=lower_bound(rows),require_overlap=slots)

def compare_report(report,baseline):
    c=report.get('contract')
    return bool(c and c.get('schema')=='first705-1' and c.get('outcomes') and
        c==baseline.get('contract') and report['paired'] and report['complete']==report['planned']
        and report.get('post_health') and (not report['require_overlap'] or report['same_pcm_overlap_proven']))

def run(args):
    ready=read(args.ready)
    m=ready['metadata'];model=ready['model'];weight=m['weights_sha256']
    ports=ready['ports']
    need(model in ('large-v3','naijavox')and ready['profile616']=='ready'and ready['first_word642']is True and
        ready['mode']=='DEXQ'and ready['active']==5 and m['full_frames']==1500 and m['max_new_tokens']==256 and
        m['model']==model and m['sample_rate']==16000 and len(ports)==2 and len(set(ports))==2 and
        all(type(p)is int and 0<p<65536 for p in ports),'profile')
    dec=Bytes.load(args.app,model)
    consume=client(args.app)
    cases=inputs(args.cases,args.root,ready['languages'])
    plan=[(base,flag,lang,digest(data))for base,flag,lang,data in cases]
    expect=None
    if args.expect:
        expect=read(args.expect)['contract']
        need(expect['outcomes']and expect['model']==model and expect['weights_sha256']==weight and
              expect['cohort']==freeze(plan)and expect['schema']=='first705-1','baseline_binding')
    health(ports,ready)
    begin=tick()
    rows=replay(ports,cases,consume,dec,args.clients)
    out=aggregate(rows,plan,model,weight,expect,args.require_overlap)
    out['clients']=min(args.clients,2*len(cases))
    out['seconds']=round((tick()-begin)/1e9,4)
    try:health(ports,ready)
    except Exception:
        out['post_health']=False;out['accepted']=False
    else:out['post_health']=True
    return out

def main():
    if sys.argv[1:2]==['compare']:
        parser=argparse.ArgumentParser(description='Match two local aggregate reports; no server needed')
        parser.add_argument('--out',type=Path,required=True)
        parser.add_argument('--expect',type=Path,required=True)
        args=parser.parse_args(sys.argv[2:])
        try:
            r=read(args.out)
            match=compare_report(r,read(args.expect))
            print('match',match,'all_succeeded',r['all_succeeded'],'status',r['status'])
            return 0 if match else 1
        except Exception:return 2
    parser=argparse.ArgumentParser(description='Two-port ready client check, running service required')
    for opt in ('app','ready','cases','out','root','expect'):
        parser.add_argument('--'+opt,type=Path,required=opt not in ('root','expect'))
    parser.add_argument('--clients',type=int,choices=(2,4,6,8,10,12),default=8)
    parser.add_argument('--require-overlap',action='store_true')
    args=parser.parse_args()
    try:
        need(not args.out.exists(),'report_exists')
        out=run(args)
        with args.out.open('x',encoding='utf8')as f:json.dump(out,f,ensure_ascii=True,indent=2)
        print('accepted',out['accepted'],'complete',out['complete'],'of',out['planned'],'status',out['status'],
              'baseline',out['baseline_match'],'overlap',out['flags'].get('same_pcm_overlap',0))
        return 0 if out['accepted'] else 1
    except Exception as exc:
        print('not run or no report:',exc.args[0] if isinstance(exc,Issue)else type(exc).__name__,file=sys.stderr)
        return 2
if __name__=='__main__':raise SystemExit(main())
