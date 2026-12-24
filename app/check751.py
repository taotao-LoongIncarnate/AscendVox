"""Keep the 730 ELF inspection for each additional MIX + AIV pair."""
import json,re,sys
from pathlib import Path
from elfcheck import inspect,sha
HOME=Path(__file__).resolve().parent
R=HOME/'result'

def prove(w,build=False):
    if w not in (512,768):raise ValueError('unsupported E751 geometry')
    so=R/f'libatt{w}.so'
    report=R/f'proof751-{w}.json'
    src=HOME/f'att{w}.asc'
    log=R/f'compile751-{w}.log'
    if re.search(r'unknown\s+kernel\s*info',log.read_text(errors='replace'),re.I):
        raise ValueError('unclassified CANN kernel')
    fresh=dict(width=w,library=sha(so.read_bytes()),source=sha(src.read_bytes()))
    if build:
        info=inspect(so.read_bytes())
        want={f'compact{w}_mix_{k}':'01000400040000000300040001000200'for k in ('aic','aiv')}
        want[f'norm{w}_words']='0100040003000000'
        if info['metadata']!=want or not {f'att{w}_launch',f'norm{w}_launch',
             f'__device_stub__compact{w}',f'__device_stub__norm{w}_words'}<=set(info['exports']):
            raise ValueError(('wrong E751 entries',info))
        with report.open('x')as f:json.dump(dict(fresh,evidence=info),f,indent=2)
    elif any(json.loads(report.read_bytes())[k]!=v for k,v in fresh.items()):
        raise ValueError('stale E751 library')
    return so

def library(w):
    return prove(w)

if __name__=='__main__':print(prove(int(sys.argv[1]),True))
