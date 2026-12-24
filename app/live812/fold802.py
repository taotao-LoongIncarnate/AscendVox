"""E802. Pair only rows in an already selected FIFO batch. No arrival, reference or final flag."""
import numpy as np
S,D,H=288,1280,144

def plan(samples,arm):
    n=len(samples)
    if arm=='A' or not 6<=n<=16:return ()
    if arm in ('J','S'):
        # On an odd count prefer the first second for the more conservative S.
        ids=[i for i,v in enumerate(samples) if 0<v<=32000]
        if arm=='S':ids.sort(key=lambda i:samples[i]>16000)
        return tuple(zip(ids[::2],ids[1::2]))
    if n==6:return ()
    if arm not in ('H','D'):raise ValueError(arm)
    ids=[i for i,num in enumerate(samples) if 0<num<=(16000 if arm=='H' else 32000)]
    pairs=min(n-6,len(ids)//2)
    return tuple((ids[2*i],ids[2*i+1]) for i in range(pairs))

def coarsen(bias,positions,sec):
    """Keep original positive mass. Positions are the actual 288 absolute source indices."""
    p=np.asarray(positions,dtype=np.int64)
    b=np.asarray(bias,dtype=np.float16)
    assert p.shape==b.shape==(S,) and np.all(p[:206]==np.arange(206)) and p[-1]==1499
    assert np.all(b[:206]==0) and np.all(b[-6:]==0) and np.isfinite(b).all()
    w=np.exp(b.astype(np.float64)/8)
    if sec==1:
        edges=[*range(54),*range(54,206,19),*range(206,289)]
    elif sec==2:
        # 102 continuous, 6 mass groups of the following 104 silent frames,
        # 30 ordered groups of the 76 C288 representatives, 6 exact ending positions.
        breaks=np.linspace(102,206,7).round().astype(int).tolist()
        groups=np.linspace(206,282,31).round().astype(int).tolist()
        edges=[*range(102),*breaks[:-1],*groups[:-1],*range(282,289)]
    else:raise ValueError(sec)
    assert len(edges)==H+1 and np.all(np.diff(edges)>0)
    sel=np.empty(H,dtype=np.int64)
    inv=np.empty(S,dtype=np.int64)
    pse=np.empty(H,dtype=np.float16)
    for j,(lo,hi) in enumerate(zip(edges,edges[1:])):
        xx=p[lo:hi];weight=w[lo:hi]
        sel[j]=lo+np.abs(xx-np.average(xx,weights=weight)).argmin()
        inv[lo:hi]=j
        pse[j]=b[lo] if hi==lo+1 else 8*np.log(weight.sum())
    return sel,inv,pse

class Layout:
    def __init__(self,bias,positions):
        self.base=np.asarray(bias,dtype=np.float16).copy()
        self.sub={d:coarsen(self.base,positions,d) for d in (1,2)}
        self.identity=np.arange(16*S,dtype=np.int64).reshape(16,S)
        self.pick={(d,i):self.sub[d][0]+i*S for d in self.sub for i in range(16)}
        self.back={(d,i):self.sub[d][1]+i*H for d in self.sub for i in range(32)}
    def fill(self,samples,pairs,src,rev,bias):
        """dst[p,(0 or 1),k] is broadcast over 144 queries of that half and all heads."""
        n=len(samples)
        used=set()
        for j,pair in enumerate(pairs):
            bias[j].fill(-np.inf)
            for lane,i in enumerate(pair):
                used.add(i)
                d=1 if samples[i]<=16000 else 2
                sl=slice(lane*H,(lane+1)*H)
                src[j,sl]=self.pick[d,i]
                rev[i]=self.back[d,j*2+lane]
                bias[j,lane,sl]=self.sub[d][2]
        k=len(pairs)
        bias[k:n-k]=self.base
        for i in range(n):
            if i in used:continue
            src[k]=self.identity[i];rev[i]=self.identity[k];k+=1
        assert k==n-len(pairs)
        return k
