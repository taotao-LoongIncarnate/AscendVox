"""Capture-time overrides for an independent copy of a B3 M382 mixed graph."""
import ctypes as ct
from pathlib import Path
# projection family, old and/or prompt cross reads
MODES={'M':('',''),'R':('',''),'K':('','O'),'N':('N',''),'T':('T',''),
       'O':('T','O'),'A':('T','A'),'J':('Q','O')}
def symbol(lib,name,previous,n):
    if len(previous.argtypes)!=n or previous.restype!=ct.c_int:raise ValueError('ABI '+name)
    fn=getattr(lib,name+'_launch')
    fn.argtypes=previous.argtypes
    fn.restype=previous.restype
    return fn
def bind(g,arm,libpath):
    if arm not in MODES or arm=='M' or g.n not in (1,2,3,4) or g.fc.mode!=1 or hasattr(g,'graph'):
        raise ValueError('expected B3 new capture')
    proj,kv=MODES[arm]
    if proj or kv:
        lib=g.lib499=ct.CDLL(str(Path(libpath).resolve(strict=True)))
        if proj:
            g.bank.kernel=symbol(lib,'q499'+proj,g.bank.original335,10)
            g.fc.kernel=symbol(lib,'down499'+('N' if proj=='N' else ''),g.fc.kernel,7)
        if kv:g.ca=symbol(lib,'cross462'+kv,g.ca,7)
    return g
