"""Bind a newly constructed mixed graph on 910B3 without patching ordinary or previously captured graphs."""
import ctypes as ct
from pathlib import Path

def replace(lib,prev,key,count):
    if len(prev.argtypes)!=count or prev.restype!=ct.c_int:
        raise ValueError('C502 ABI '+key)
    fn=getattr(lib,key+'_launch')
    fn.argtypes=prev.argtypes
    fn.restype=ct.c_int
    return fn

def bind(g,fresh,arm,library):
    if not (fresh in (1,2) and 1<=g.n<=5-fresh and g.w==4*fresh+g.n and g.fc.mode==1 and
            not hasattr(g,'graph') and g.a.get_device_name(0)=='Ascend910B3' and
            arm in ('R','T','J') and len(g.dec.layers)==32):
        raise ValueError('C502 requires unbound B3 mixed graph')
    # B3 bank.kernel is normally a Python selector. Read the inherited ABI from original335.
    if arm!='R':
        lib=g.library502=ct.CDLL(str(Path(library).resolve(strict=True)))
        g.bank.kernel=replace(lib,g.bank.original335,'q502T',10)
        g.fc.kernel=replace(lib,g.fc.kernel,'down502',7)
        if arm=='J':g.ca=replace(lib,g.ca,'cross502'+('S' if fresh==1 else 'P'),7)
    return g
