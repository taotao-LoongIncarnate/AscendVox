"""Optional P241 attachment to a *cold*, already checked T row. Same replay API.
Only the profiling branch should retain both graphs. Never change a running row.
"""
from pathlib import Path
import hashlib
from producer241 import Bank,Producer,need

def prepare(slot,library,sha):
    path=Path(library).resolve(strict=True)
    acc=slot.engine.acc
    need(acc.get_device_name(0)=='Ascend910B3','P241 B3 only')
    need(hashlib.sha256(path.read_bytes()).hexdigest()==sha,'P241 binary')
    bank=Bank(slot,path)
    acc.synchronize()
    return bank

def capture(bank,d,s,h,pp,probe,baseline):
    """Return a normal Prefix O after matching T. Leaves T installed for the caller."""
    t=s.p4
    need(t.s is s and s.t208_info['method']=='T' and s.t208_info['row']==s.t208_row and
         s.engine.enc_calls==0 and s.engine.current is not s and not s.recording and
         type(baseline)is tuple and len(baseline)==2 and all(len(v)==64 for v in baseline),'cold T required')
    prod=Producer(bank,s)
    with prod.capture('O'):
        g=d.Prefix(s,h,pp)
    need(g.graph.pool()!=t.graph.pool() and g.graph.pool()!=s.dynamic.graph.pool(),'pool alias')
    g.bank241=bank
    try:
        s.p4=g
        need(probe(s)==baseline,'P241 row P4/P5 mismatch')
    finally:
        s.p4=t
    return g
