"""B3 remainder. Real rows are never padded in the denominator or forced to EOS."""
from types import SimpleNamespace as NS
from ingest37 import stream,PCM_LIMIT,CROSS
from native37 import parent
from resident37 import select,decode_rows
from lock39 import check,sha
import time
clock=time.monotonic_ns

def partial(model,items,kind):
    """'fill' actually encodes all spare rows; 'trim' drops unused B10 tiles and deactivates unused rows."""
    n=len(items)
    check(kind in ('trim','fill') and 0<n<200 and not model.failed and not model.busy,'tail geometry')
    e,ops=model.eng,model.ops
    opts=e._encoder_opt
    saved=(e.frames14,e.protect_loops,opts.compress_from,opts.keep_to,opts.pool_stride,opts.use_mass,e.current,e.lengths,e.retry_rows)
    model.busy=True
    try:
        with e.torch.inference_mode():
            size=min(x for x,limit in PCM_LIMIT.items()if max(z.samples for z in items)<=limit)
            select(e,ops,size)
            rows=[]
            for x in sorted(items,key=lambda x:-x.samples):
                [(zero,b)]=stream(x,parent().chunks)
                check(zero==0 and len(b)==2*x.samples,'PCM boundary')
                rows.append(NS(pcm=b,lang=x.lang,duration=x.samples/16000,seq=x.index))
            bank=next(q for q in e.slots.values()if q.b==200 and q.stats['frames']==CROSS[size])
            check(bank.graph is not None and bank.pg is not None and 'prefill'not in vars(bank)and bank.addresses()==bank.kv_ptrs,'unready root')
            main=e.acc.current_stream()
            padded=rows+[rows[-1]]*(200-n)
            physical=200 if kind=='fill' else (n+9)//10*10
            prompts=[]
            begin=clock()
            for j in range(0,physical,10):
                part=ops.encode(e,padded[j:j+10],main,j//10,bank.penc[j:j+10])
                prompts.extend(part.ps)
            if physical<200:
                bank.penc[physical:].zero_()
                prompts.extend([prompts[-1]]*(200-physical))
            task=NS(items=padded,ps=prompts,hs=bank.penc)
            e.lengths=[len(z.pcm)for z in rows]+[0]*(200-n)
            check(e.lengths==sorted(e.lengths,reverse=True) and len(prompts)==200,'permutation')
            before=bank.stats['executed_positions']
            called=[]
            prefix=bank.prefill
            def prefill(hs,ps):
                result=prefix(hs,ps)
                check(not called and hs is bank.penc and bank.p==4,'tail prefix owner')
                bank.done[n:].fill_(True)
                bank.input[n:].fill_(e.eos)
                bank.tokens[bank.p-1,n:].fill_(e.eos)
                called.append(1)
                return result
            if kind=='trim':bank.prefill=prefill
            try:
                out=e.decode(task.hs,task.ps)
            finally:
                if kind=='trim':del bank.prefill
            main.synchronize()
            check(len(out)==200 and bank.addresses()==bank.kv_ptrs,'tail graph drift')
            if kind=='trim':
                check(len(called)==1 and all(done and not seq for seq,done in out[n:])and
                      all(0<=j<n for j,_ in e.retry_rows),'filler still active')
            results=decode_rows(e,task,out,lambda:select(e,ops,False))
            e.sync()
            steps=bank.stats['executed_positions']-before
            data=[dict(index=row.seq,lang=row.lang,path='tail_retry' if pred['retry_step']else 'tail_'+kind,
                       final_cross=1500 if pred['retry_step']else CROSS[size],
                       audio_sha256=sha(row.pcm),**pred)for row,pred in zip(rows,results[:n],strict=True)]
            return data,dict(partial=n,mode=kind,encoder=size,encoded=physical,prefill=200,
                             blank_slots=200-n,positions=steps,issued=begin,done=clock())
    except BaseException:
        model.failed=True
        raise
    finally:
        try:e.sync()
        finally:
            (e.frames14,e.protect_loops,opts.compress_from,opts.keep_to,opts.pool_stride,opts.use_mass,e.current,e.lengths,e.retry_rows)=saved
            model.busy=False
