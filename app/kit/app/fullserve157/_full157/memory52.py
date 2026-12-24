import hashlib,json,math,time,os
from pathlib import Path
def check(ok,why):
    if not ok:raise ValueError(why)
MIB=2**20
def enc(d):
    return (json.dumps(d,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n').encode()
def digest(b):return hashlib.sha256(b).hexdigest()
def save(p,d):
    with p.open('xb') as f:f.write(enc(d))
def components(a,b,legacy=False):
    z=dict(free_loss=a['free']-b['free'],allocated=b['allocated']-a['allocated'],
        reserved=b['reserved']-a['reserved'],peak_reserved=b['peak_reserved']-a['reserved'])
    if not legacy:z['peak_allocated']=b['peak_allocated']-a['allocated']
    return z
def errors(a):
    if not a or not all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in a.values()):
        return ['missing_or_invalid_measurement']
    return ([] if a['free']<=a['total'] and a['allocated']<=a['reserved']<=a['peak_reserved'] and
        a['allocated']<=a['peak_allocated']<=a['peak_reserved']+.01 else ['inconsistent_measurement'])
class Limits:
    """New guard from model loaded. Old observed crossings from original prefill baseline."""
    def __init__(self):
        self.first={};self.base=self.old=None
        self.high=self.orig=0
        self.frozen=None
        self.ready=None
        self.post_first={}
        self.span=0
    def add(self,stage,m,sec,building):
        if stage=='loaded':self.base=m
        if stage=='prefill':self.old=m
        hard=errors(m)
        v=components(self.base,m) if self.base else {}
        w=components(self.old,m,True) if self.old else {}
        if stage=='frozen':self.frozen=m
        if stage=='ready':self.ready=m
        late=None
        if self.old is not None:
            ext=components(self.old,m)
            self.span=max([self.span,*ext.values()])
            current=max(0,w['free_loss'],w['reserved'],w['allocated'])
            late=dict(current_mib=current,current_over=current>2048,
                new_peak_allocated_after_freeze=m["peak_allocated"]-self.frozen["peak_allocated"] if self.frozen else None,
                new_peak_reserved_after_freeze=m["peak_reserved"]-self.frozen["peak_reserved"] if self.frozen else None,
                old_formula_over=max(w.values())>2048,extended_peak_mib=self.span,
                extended_over=self.span>2048,extended_delta=ext,prep_time_over=sec>30,
                since_frozen=components(self.frozen,m) if self.frozen else None,
                since_ready=components(self.ready,m) if self.ready else None)
            if not building:
                for k in ('current_over','old_formula_over','extended_over'):
                    if late[k] and k not in self.post_first:self.post_first[k]=stage
        self.high=max([self.high,*v.values()])
        if building:self.orig=max([self.orig,*w.values()])
        if m['free']<8192:hard.append('free')
        if self.high>6144:hard.append('growth')
        if building and sec>90:hard.append('warm_time')
        if building and self.old is not None:
            for name,hit in [('growth',self.orig>2048),('warm_time',sec>30),('free',m['free']<3072)]:
                if hit and name not in self.first:self.first[name]=[stage,sec]
        return dict(raw=m,stage=stage,prep_s=sec,building=building,delta=v,old_delta=w,
            high_mib=self.high,old_observed_high=self.orig,first_old=dict(self.first),shadow=late,
            first_after_freeze=dict(self.post_first),hard=hard)
def memory(acc):
    free,total=acc.mem_get_info()
    return dict(free=free/MIB,total=total/MIB,allocated=acc.memory_allocated()/MIB,
        reserved=acc.memory_reserved()/MIB,peak_reserved=acc.max_memory_reserved()/MIB,
        peak_allocated=acc.max_memory_allocated()/MIB)
def pool_id(v):
    p=[v] if type(v) is int else list(v) if type(v) in (tuple,list) else []
    check(len(p) in (1,2) and any(p) and all(type(a) is int and 0<=a<2**64 for a in p),'pool format')
    return p
