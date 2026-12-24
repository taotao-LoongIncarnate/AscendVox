"""Synthetic client tests only. No model, WAV or expected utterances."""
import argparse, io, json, sys
from email.message import Message
from pathlib import Path
from check705 import Bytes,Issue,client,consume_one,digest,intersects,lower_bound,aggregate,need,repeat

class Answer(io.BytesIO):
    def __init__(self,code,rows,extra=b''):
        super().__init__(b''.join((json.dumps(r)+'\n').encode()for r in rows)+extra)
        self.status=code
        self.chunked=True
        self.headers=Message()
        self.headers['Content-Type']='application/x-ndjson'

def run(consume):
    dec=Bytes({0:b' ',1:b'x',2:b'y',3:b'\xc3',4:b'\xa9',5:b'.'})
    identity=('stub','en',digest(b''))
    head=dict(request_id='stub',language='en')
    def hint(n,w):return dict(head,event='first',tokens_read=n,text=w)
    def final(ids,ok=True):
        return dict(head,mode='DEXQ',event='final',tokens=ids,text=dec.text(ids).strip(),
            ok=ok,eos=ok,http_status=200 if ok else 422,error=None if ok else 'no_eos',pcm_sha256=identity[2])
    def send(*rows,code=200,extra=b''):
        return consume_one(consume,dec,identity,Answer(code,rows,extra))[0]
    bad={}
    def reject(tag,*rows,**kw):
        try:send(*rows,**kw)
        except Issue as e:bad[tag]=e.args[0]
        else:raise Issue('fault_not_detected')
    h=hint(2,'x');end=final([1,0,2]);one=send(h,end)
    need(one['notice']==(2,'x') and not one['repeat'],'success')
    need(send(final([1]))['eligible']is False,'singleton')
    need(send(hint(3,'\u00e9'),final([3,4,0,2]))['notice'][0]==3,'split_utf8')
    need(send(hint(16,'x'*15),final([1]*15+[0,2]))['notice'][0]==16,'depth16')
    need(not send(final([1]*16+[0,2]))['eligible'],'depth17')
    need(send(end)['eligible']and send(end)['notice']is None,'optional')
    cap=final([1,0]+[2]*254,False)
    need(send(h,cap)['code']==send(cap,code=422)['code']==422,'cap')
    rep=send(h,final([1,0]+[1,2,2,1,2]*4))
    need(rep['repeat']and rep['code']==200 and rep['periodic']>=20 and repeat([1]*8)[0]==8,'repeat_alarm')
    for tag,rows in {
        'late':(hint(3,'x'),end),'early':(hint(1,'x'),end),'rewrite':(hint(2,'y'),end),
        'beyond16':(hint(17,'x'*16),final([1]*16+[0,2])),
        'wrong_port_id':(h,dict(end,request_id='other')),
        'wrong_lang':(h,dict(end,language='yo')),'wrong_pcm':(h,dict(end,pcm_sha256=digest(b'a'))),
        'bad_eos':(h,dict(end,eos=False)),'bad_tokens':(h,dict(end,tokens=[1,0,1])),
        'float_token':(h,dict(end,tokens=[True,0,2])), 'dup_final':(h,end,end),
        'short_422':(h,dict(cap,tokens=[1,0,2],text=dec.text([1,0,2]))),
        'early_eof':(h,), 'no_final':(), 'duplicate_first':(h,h,end)
    }.items():reject(tag,*rows)
    reject('truncated',h,extra=b'{"event":')
    reject('silent422_http200',cap)
    need(bad['early_eof']==bad['truncated']==bad['wrong_port_id']=='aborted_retracted','stream_loss')
    def broken(r,i,l,cb):
        def no_retract(x,y,z):
            if y!='retract':cb(x,y,z)
        return consume(r,i,l,no_retract)
    caught=False
    try:consume_one(broken,dec,identity,Answer(200,[h,cap]))
    except Issue as e:caught=e.args[0]=='wrong_editor_actions'
    need(caught,'dropped_retraction')
    s,t=(0,10000000,8000000),(1000000,11000000,8000000)
    need(intersects(s,t) and not intersects(s,(11000000,22000000,8000000)),'overlap')
    plan=[('g','original','en','p')]
    check=lambda items,prev=None:aggregate(items,plan,'naijavox','sample',prev,True)
    clean={(0,0):dict(one,span=s),(0,1):dict(one,span=t)}
    a=check(clean);need(a['accepted']and a['active_workers_lower_bound']==2,'pair')
    missing=check({(0,0):one})
    need(not missing['accepted']and missing['planned']==2 and missing['complete']==1,'missing')
    need(not check({**clean,(0,1):dict(rep,span=t)})['accepted'],'mixed')
    need(not check({k:dict(rep,span=v['span'])for k,v in clean.items()},a['contract'])['accepted'],'stable_drift')
    print('PASS synthetic boundaries, callbacks, repeat and paired accounting;',len(bad)+1,'protocol/client faults detected')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--app',type=Path,required=True)
    run(client(p.parse_args().app))
