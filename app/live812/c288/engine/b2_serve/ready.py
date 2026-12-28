"""Return completed utterances as compacted rows finish; common 910B3 and L20 path.
History is host-side. One D2H read per existing EOS check, no per-token host sync.
Requires b2_fast/adaptive/adaptive.py, known fixed 4-token prompts, and grep-tested buckets.
"""
from __future__ import annotations
from time import perf_counter

class Completed:
    def __init__(self,b,eos,order,on_final):
        if sorted(order)!=list(range(b)):raise ValueError('invalid placement')
        self.rows=[[] for _ in range(b)]
        self.finished=[False]*b
        self.eos=eos
        self.order=order
        self.on_final=on_final

    def end(self, index, tokens):
        if self.on_final is not None:
            self.on_final(index, tokens)

    def append(self,owners,steps):
        # steps is a dense [generated tokens, physical width] CPU list.
        # Physical reuse after shrink never changes the original logical row.
        flags=[]
        for col,key in enumerate(owners):
            if not self.finished[key]:
                row=self.rows[key]
                for step in steps:
                    if len(row)>=getattr(self,"limit9",1<<30):break
                    tok=step[col]
                    if tok==self.eos:
                        self.finished[key]=True
                        self.end(self.order[key],tuple(row))
                        break
                    row.append(tok)
            flags.append(self.finished[key] or len(self.rows[key])>=getattr(self,"limit9",1<<30))
        return flags

    def result(self):return list(zip(self.rows,self.finished))

def install(adaptive):
    cls=adaptive.AdaptiveStep
    if getattr(cls,'_ready_patched',False):raise RuntimeError('double installation')
    old=cls.run
    def run(self,hs,prompts):
        e=self.engine
        if not self.targets or not getattr(e,'early_ready',False):
            return old(self,hs,prompts)
        order=list(range(self.b))
        if self.a.placement=='duration':
            if len(e.lengths)!=self.b:raise RuntimeError('placement/width mismatch')
            order.sort(key=lambda i:-e.lengths[i])
        collector=Completed(self.b,e.eos,order,getattr(e,'on_final',None))
        self.prefill(hs,prompts)
        self.prepare_graphs(hs)
        now=self
        owners=list(range(self.b))
        n=1
        last=0
        used=self.b
        while True:
            if n%self.a.check_every==0 or n>=self.a.max_tokens:
                self.phase='ready_eos'
                self.stats['eos_checks']+=1
                values=now.tokens[self.p-1+last:self.p-1+n].cpu().tolist()
                last=n
                flags=collector.append(owners,values)
                if all(flags) or n>=self.a.max_tokens:break
                if now.b>min(self.targets):
                    target,src,dst=adaptive.shrink(flags,self.targets)
                    if target<now.b:
                        new=self.child(hs,target)
                        take=self.transition(now,new,src,dst,len(flags)-sum(flags))
                        owners=[owners[k] for k in take]
                        now=new
            if self.a.decoder_mode=='graph':
                if now.graph is None:
                    if not (now is self and n==1):raise RuntimeError('bad graph state')
                    now.capture()
                self.phase='ready_replay'
                now.graph.replay()
                now.stats["replays"]+=1
            else:now.step()
            now.stats["steps"]+=1
            n+=1
            used+=now.b
        result=collector.result()
        if not all(done or len(row)==self.a.max_tokens for row,done in result):
            raise RuntimeError('lost row during early completion')
        self.stats['executed_positions']+=used
        self.stats['initial_positions']+=n*self.b
        self.stats['batches_completed']+=1
        return result
    cls.run=run
    cls._ready_patched=True
    return old

def transcribe(engine,batch,send):
    """send(index,decoded text,number of tokens) runs on the inference thread."""
    if getattr(engine,'on_final',None) is not None:raise RuntimeError('not reentrant')
    replied={}
    def emit(i,tokens):
        if i in replied:raise RuntimeError('duplicate finish')
        text=engine.tok.decode(list(tokens),skip_special_tokens=True).strip()
        replied[i]=text
        send(i,text,len(tokens))
    engine.early_ready=True
    engine.on_final=emit
    try:
        preds,cost=engine.infer(batch)
    finally:
        engine.on_final=None
        engine.early_ready=False
    for i,row in enumerate(preds):
        if i in replied:
            if not row['eos'] or replied[i]!=row['text']:
                raise RuntimeError('early transcript diverged from completed batch')
        elif row['eos']:
            # b=1 and fixed-step noncompacting paths
            send(i,row['text'],len(row['tokens']))
    return preds,cost
