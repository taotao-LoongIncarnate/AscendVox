"""Geometry of the middle 22 encoder layers. Decisions are made from the PCM length alone."""
from typing import NamedTuple
import math
from model_shape import ABI, PROMPT, SLOTS
from kernel_layout import NATIVE as TILE
FULL=TILE.rows
FIRST,LAST=ABI.compression.start,ABI.compression.stop
class Shape(NamedTuple):
    width:int
    head:int
    group:int
    @property
    def blocks(self):
        return (FULL-self.width)//(self.group-1)
    @property
    def end(self):
        return self.head+self.blocks*self.group
    @property
    def bias(self):
        return math.log(self.group)
    @property
    def spans(self):
        lo,hi=self.head,self.head+self.blocks
        return [(j,max(0,lo-j*128),min(128,hi-j*128)) for j in range(lo//128,(hi+127)//128)]
    def compact(self,t,x):
        a,b=self.head,self.end
        z=x[:,a:b].reshape(1,self.blocks,self.group,TILE.hidden).float()
        rep=z.mean(2).to(x.dtype)
        # Preserve small activations even when a much larger block mean was subtracted.
        detail=(x[:,a:b].reshape(1,self.blocks,self.group,TILE.hidden),rep)
        return t.cat((x[:,:a],rep,x[:,b:]),dim=1),detail
    def restore(self,t,x,detail):
        a,b=self.head,self.head+self.blocks
        prev,rep=detail
        delta=x[:,a:b].float()-rep.float()
        z=(prev.float()+delta.unsqueeze(2)).reshape(1,self.blocks*self.group,TILE.hidden).to(x.dtype)
        return t.cat((x[:,:a],z,x[:,b:]),dim=1)

PLANS={k:Shape(k,h,g)for k,h,g in ((512,224,5),(768,600,7))}
for w,p in PLANS.items():
    assert p.end<=FULL-36 and w==p.head+p.blocks+FULL-p.end
    assert 1<=len(p.spans)<=4 and all(a==0 or b==128 for j,a,b in p.spans)
    assert sum(b-a for j,a,b in p.spans)==p.blocks
def acoustic(samples):
    # Nonzero PCM, 400-point centered window at hop 160, Conv1 and Conv2 (stride 2).
    assert 0<samples<=480000
    return min(FULL,((samples+200+159)//160+3)//2)
def width(samples):
    n=acoustic(samples)+16
    return next((s for s,p in PLANS.items() if n<=p.head),FULL)
