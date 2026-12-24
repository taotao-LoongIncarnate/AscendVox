"""Capture only the standalone four-position tail using the existing C419 T weights.
Cross attention, self masks, mixed graphs, scheduler and the original F remain unmodified.
"""
import threading,ctypes as ct
from contextlib import contextmanager

def check(x,m):
    if not x:raise RuntimeError('I518 '+m)

@contextmanager
def projection(slot,rec):
    bank=slot.dynamic.op.bank
    fc=slot.dynamic.fc293
    ctx=bank._keep419['T']
    check(ctx.owner==threading.get_ident() and ctx.fc is fc and ctx.bank is bank and ctx.arm=='T'
          and not any(x.active for x in bank._keep419.values()),'capture scope')
    check(bank.kernel==bank.select335 and fc.mode==1 and not ctx.active,'I488 projection')
    calls={1280:0,3840:0,5120:0,'down':0}
    patched=[]
    def wrap(obj,key,oldname,api,n):
        prev=getattr(obj,key)
        check(prev.__name__==oldname+'_launch' and len(prev.argtypes)==n and prev.restype is ct.c_int,'original ABI')
        f=getattr(ctx.extra,api+'_launch')
        f.argtypes,f.restype=prev.argtypes,prev.restype
        def run(*args):
            check(len(args)==n,'argument count')
            if n==10:
                check(args[6:8]==(4,1280) and args[9]==0,'only F projection')
                calls[args[8]]+=1
            else:
                check(args[5:]==(4,1),'only F down')
                calls['down']+=1
            return f(*args)
        patched.append((obj,key,prev))
        setattr(obj,key,run)
    try:
        ctx.active=True
        wrap(bank,'original335','cube19','q419T',10)
        wrap(bank,'project327','cols325','q419T',10)
        wrap(fc,'kernel','fc287','down419',7)
        yield
        # Three warm calls and a single captured call. Replays execute the retained graph.
        check(calls=={1280:384,3840:128,5120:128,'down':128},'F warm/capture shape '+str(calls))
        rec.append([slot.t208_row,calls[1280],calls[3840],calls[5120],calls['down']])
    finally:
        for obj,key,prev in reversed(patched):setattr(obj,key,prev)
        ctx.active=False

def capture(FinishF,ss,family,log):
    calls=[]
    sol=[]
    for i,s in enumerate(ss):
        check(i==s.t208_row,'slot')
        with projection(s,calls):
            sol.append(FinishF(s,family.producers[i]))
    log['solo518']={'arm':'T','calls':calls,'scope':'standalone-F-tail-only',
                    'library':ss[0].dynamic.op.bank._keep419['T'].log['library']}
    return sol
