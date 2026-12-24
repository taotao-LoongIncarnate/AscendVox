from statistics import median
from time import perf_counter as clock,perf_counter_ns
from .engine33 import D,P,Engine,InspectSlot,read,require,sha,blob,old
from .graph33 import trial
E=dict(max_count=64,reference_count=8,probe_stride=8)
class Drift(ValueError):
    """Synthetic same-input numeric mismatch. No retry or promotion."""

def delta(a,b):
    # Peak must be compared to the previous peak, never a lower intervening reservation.
    return max(0,a["free"]-b["free"],*(b[k]-a[k] for k in ("allocated","reserved","peak")))

class Guard:
    def __init__(self,base):
        self.base=self.prev=base
        self.high=0
        self.reserve=P["graph_min_cost_mib"]
        self.seconds=.5
    def sample(self,m,elapsed):
        self.reserve=max(self.reserve,delta(self.prev,m))
        self.high=max(self.high,delta(self.base,m),m["peak"]-self.base["reserved"])
        self.prev=m
        if self.high>P["graph_growth_mib"]:return "growth"
        if m["free"]<P["graph_reserve_mib"]:return "headroom"
        if elapsed>P["graph_warm_seconds"]:return "warm_time"
    def next(self,n,elapsed,remain):
        if n>=E["max_count"]:return "count_cap"
        if self.prev["free"]-self.reserve<P["graph_reserve_mib"]:return "headroom"
        if self.high+self.reserve>P["graph_growth_mib"]:return "growth"
        if elapsed+self.seconds>P["graph_warm_seconds"]:return "warm_time"
        if remain<self.seconds+30:return "phase_time"
    def evidence(self):
        return dict(high_mib=self.high,next_mib=self.reserve,next_s=self.seconds)

def checkpoint(i):
    return i<=E["reference_count"] or i%E["probe_stride"]==0

def validation(slot,length):
    slot.live=length
    direct=lambda:old.FixedStep.step(slot)
    # Preserve unmasked projection for this independent synthetic check only.
    slot.recording=True
    try:
        ref,initial=trial(slot,direct,length)
        raw=blob(slot.unmasked)
    finally:slot.recording=False
    slot.pos.fill_(length-1)
    slot.input.fill_(0)
    slot.done.zero_()
    slot.engine.sync()
    t=clock()
    slot.compile_current()
    capture=clock()-t
    fn=slot.bank[length]
    seen,first=trial(slot,fn,length)
    actual=blob(slot.raw_graph[length])
    if ref!=seen or raw!=actual:raise Drift("synthetic raw/score/token/EOS mismatch length "+str(length))
    checked=dict(capture_s=capture,raw_sha=sha(raw),post_sha=sha(ref[0]),token=ref[1],eos=ref[2],
                 direct=initial,first_replay=first)
    return direct,fn,ref,checked

def probe(slot,length,direct,fn,ref):
    obs={"live":[],"graph":[]}
    for j in range(P["probe_repeats"]):
        for name in (("live","graph") if j%2==0 else ("graph","live")):
            state,ms=trial(slot,direct if name=="live" else fn,length)
            if state!=ref:raise Drift("probe score/token/EOS mismatch length "+str(length))
            obs[name].append(ms)
    med={k:{f:median(r[f] for r in v) for f in v[0]} for k,v in obs.items()}
    return dict(median=med,repetitions=obs)

