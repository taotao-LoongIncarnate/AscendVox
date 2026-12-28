"""Exact word error scoring. No PCM, tensor, accelerator modules or tokens cross the pipe.

Each worker runs in an isolated interpreter. At most one outstanding batch per
pipe. The owner serializes via the unchanged emit callback, in request order.
Startup, payload transport, completion, emit and worker join stay inside wall_s.
"""
import json
import os
import sys
import unicodedata as ud
from time import perf_counter as now


class Punctuation(dict):
    def __missing__(self,n):
        # Keep an apostrophe until the two adjacent characters can be tested.
        self[n]=v=32 if ud.category(chr(n)).startswith('P') and n!=39 else n
        return v

_punct=Punctuation()

def words18(s):
    s=ud.normalize('NFC',s.casefold()).replace('\u2019',"'")
    if "'" in s:
        # The baseline tests neighbours in the original normalized string.
        parts=[]
        prev=0
        i=s.find("'")
        while i>=0:
            if not (0<i<len(s)-1 and (s[i-1].isalnum() or
                    ud.category(s[i-1]).startswith('M')) and s[i+1].isalnum()):
                parts.extend((s[prev:i],' '))
                prev=i+1
            i=s.find("'",i+1)
        if parts:
            parts.append(s[prev:])
            s=''.join(parts)
    return s.translate(_punct).split()


def edits18(a,b):
    """Global unit-cost Levenshtein distance, Myers bit vectors over words."""
    if a==b:return 0
    # An equal prefix/suffix is free, even when one side becomes empty.
    lo=0
    hi=min(len(a),len(b))
    while lo<hi and a[lo]==b[lo]:lo+=1
    if lo:
        a=a[lo:];b=b[lo:]
    if len(a)>len(b):a,b=b,a
    left,right=len(a),len(b)
    while left and a[left-1]==b[right-1]:
        left-=1
        right-=1
    if left==0:return right
    peq={}
    for pos,word in enumerate(a[:left]):
        peq[word]=peq.get(word,0)|(1<<pos)
    last=1<<(left-1)
    plus,minus=-1,0
    cost=left
    # Python's arbitrary-precision signed integers retain the low 'left' bits.
    for token in b[:right]:
        eq=peq.get(token,0)
        x=eq|minus
        d=(((eq&plus)+plus)^plus)|eq
        hplus=minus|~(d|plus)
        hminus=plus&d
        if hplus&last:cost+=1
        elif hminus&last:cost-=1
        hplus=(hplus<<1)|1
        plus=(hminus<<1)|~(x|hplus)
        minus=hplus&x
    return cost


def score18(pairs):
    scores=[]
    for ref,hyp in pairs:
        a=words18(ref)
        scores.append((len(a),edits18(a,words18(hyp))))
    return scores


def worker():
    # One JSON array per line. JSON encoding preserves embedded newlines and NULs.
    for line in sys.stdin.buffer:
        bid,pairs=json.loads(line)
        t=now()
        scored=score18(pairs)
        reply=[bid,1000*(now()-t),scored]
        sys.stdout.buffer.write((json.dumps(reply,separators=(',',':'))+'\n').encode('ascii'))
        sys.stdout.buffer.flush()


class Scores18:
    def __init__(self,wb,emit,mode=None):
        self.wb,self.emit=wb,emit
        self.mode=mode or os.getenv('HOST18','proc')
        self.count={'serial':0,'bit':0,'proc':1,'proc2':2}[self.mode]
        self.pending=None
        self.seen=0
        self.rows=0
        self.processes=[]
        self.stats=dict(mode=self.mode,workers=self.count,output_in_wall=True,
                        pcm_ipc_bytes=0,ordered=True,batches=[])

    def start(self):
        t=now()
        if self.count:
            import subprocess
            for _ in range(self.count):
                proc=subprocess.Popen([sys.executable,'-I','-S','-B',os.path.abspath(__file__),'--score18'],
                    stdin=subprocess.PIPE,stdout=subprocess.PIPE,close_fds=True)
                self.processes.append(proc)
        self.stats['spawn_ms']=1000*(now()-t)

    def _receive(self):
        if self.pending is None:return None
        payload,meta=self.pending
        self.pending=None
        scores=[None]*meta['n']
        stamp=now()
        for shard,proc in enumerate(self.processes):
            raw=proc.stdout.readline()
            if not raw:raise RuntimeError('missing HOST18 worker reply')
            bid,cpu_ms,part=json.loads(raw)
            if bid!=meta['batch'] or len(part)!=len(scores[shard::self.count]):
                raise RuntimeError('HOST18 score order mismatch')
            meta['reply_bytes']+=len(raw)
            meta['score_ms'].append(cpu_ms)
            scores[shard::self.count]=part
        meta['receive_ms']=1000*(now()-stamp)
        return payload,meta,scores

    def _emit(self,packet):
        if packet is None:return
        payload,meta,scores=packet
        i,begin,end,items,results,retries,enc,cross,early=payload
        t=now()
        wb=self.wb
        if i!=self.seen:raise RuntimeError('HOST18 output order mismatch')
        for j,(item,pred) in enumerate(zip(items,results,strict=True)):
            session=wb.Session(self.rows,item,begin)
            session.batches=[dict(batch=i,queued_ms=0.,partial=False)]
            session.sent_s=len(item.pcm)/32000
            session.stages_s=30
            if self.mode=='serial':
                row=wb.complete(session,end,'whole',pred,'ok')
            else:
                row=complete18(session,end,'whole',pred,'ok',scores[j])
            retried=j in retries
            row.update(early15=early,early17=early,encoder_keys=enc,cross_keys=cross,retried=retried,
                      retry_step=retries.get(j),final_encoder_keys=1500 if retried else enc,
                      final_cross_keys=1500 if retried else cross)
            self.emit(row)
            self.rows+=1
        meta['emit_ms']=1000*(now()-t)
        self.stats['batches'].append(meta)
        self.seen+=1

    def submit(self,i,begin,end,items,results,pending,enc,cross,early):
        # Never retain task (it owns graph inputs). Both prompt and output are
        # independent lists before the graph is replayed for the following batch.
        previous=self._receive()
        t=now()
        rows=tuple(dict(p,tokens=list(p['tokens']),prompt=list(p['prompt'])) for p in results)
        payload=(i,begin,end,tuple(items),rows,dict(pending),enc,cross,early)
        meta=dict(batch=i,n=len(rows),ipc_bytes=0,reply_bytes=0,submit_ms=0.,receive_ms=0.,
                  score_ms=[],emit_ms=0.)
        if self.count:
            pairs=[(x.reference,r['text']) for x,r in zip(items,rows,strict=True)]
            for shard,proc in enumerate(self.processes):
                msg=(json.dumps([i,pairs[shard::self.count]],ensure_ascii=False,separators=(',',':'))+'\n').encode()
                proc.stdin.write(msg)
                proc.stdin.flush()
                meta['ipc_bytes']+=len(msg)
            self.pending=(payload,meta)
            meta['submit_ms']=1000*(now()-t)
            self._emit(previous)
        else:
            scores=None
            if self.mode=='bit':
                start=now()
                scores=score18((x.reference,r['text']) for x,r in zip(items,rows,strict=True))
                meta['score_ms'].append(1000*(now()-start))
            meta['submit_ms']=1000*(now()-t)
            self._emit((payload,meta,scores))

    def finish(self,batches,nrows):
        t=now()
        for p in self.processes:p.stdin.close()
        self._emit(self._receive())
        for p in self.processes:
            if p.wait(timeout=20)!=0:raise RuntimeError('HOST18 scorer failed')
            p.stdout.close()
        self.processes.clear()
        if (self.seen,self.rows)!=(batches,nrows):
            raise RuntimeError('HOST18 incomplete output')
        self.stats.update(rows=self.rows,drain_ms=1000*(now()-t),joined=True)

    def abort(self):
        for p in self.processes:
            if p.poll() is None:p.kill()
            p.wait()
            p.stdin.close()
            p.stdout.close()
        self.processes.clear()


def complete18(s,now,mode,result,status,score):
    i=s.item
    text=result.get('text','')
    if status=='ok':
        if not result['eos']:status='truncated'
        elif not text.strip():status='empty'
    if text and s.first is None:s.first=now
    latency=now-s.start
    ref_words,word_edits=score
    return dict(seq=s.ordinal,id=i.id,language=i.lang,audio_sha256=i.audio_sha256,audio_s=i.duration,
          reference=i.reference,prediction=text,status=status,word_edits=word_edits,ref_words=ref_words,
          first_ms=(s.first-s.start)*1000 if s.first is not None and mode=='stream' else None,
          final_ms=max(0,1000*(latency-i.duration)) if mode=='stream' and status!='overload' else None,
          total_ms=1000*latency,partial_updates=s.partials,backtracked_words=s.backtracks,
          consumed_audio_s=s.sent_s,encoder_input_s=s.stages_s,skipped_updates=s.skipped,
          batches=s.batches,**{k:v for k,v in result.items() if k!='text'})



if __name__=='__main__':
    assert sys.argv[1:]==['--score18']
    worker()
