"""NPU encoder-only FIFO overlay. No change to original graph/slot ownership, KVs or replies."""
import os,hashlib,json,ctypes as C,time
from pathlib import Path
import numpy as np
from fold802 import Layout,plan,S,D,H

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

class Bank:
    def __init__(self,front,warm):
        root=Path(os.environ['E802_ROOT'])
        self.variant='A' if os.environ['ASR812_FALLBACK']=='1' else 'D'
        self.arm='A'
        self.front=front;self.ctrl=c=front.ctrl
        self.t=t=front.t;enc=front.enc
        self.ops={};self.graphs={}
        proof=json.loads((root/'build802/gate802.json').read_bytes())
        so=root/'build802/lib802.so'
        assert proof['library']==sha(so) and proof['source']==sha(root/'attn802.asc')
        self.dll=C.CDLL(str(so))
        launch=self.dll.launch802
        launch.argtypes=[C.c_void_p]*8+[C.c_int]*3;launch.restype=C.c_int
        assert all(front.key(i) in c.banks793 and (c.registered or c.choice[i]) for i in range(6,17))
        baseline=c.keep778[front.key(6)]
        self.layout=Layout(baseline.bias[0,0,0].cpu().numpy(),enc.index8.cpu().numpy())
        self.host=t.empty((2,16,S),dtype=t.long).pin_memory('npu')
        self.idx=t.empty_like(self.host,device=baseline.device)
        self.tables=t.empty((16,2,S),dtype=t.float16).pin_memory('npu')
        self.rest=t.empty((16,S,D),device=baseline.device,dtype=t.float16)
        self.hidx=self.host.numpy()
        self.hpse=self.tables.numpy()
        self.stats=front.meta['fold802']=dict(arm='A',compiled=proof['library'],uses={},ready=[],checks=[])
        start=time.perf_counter()
        def mem():return [int(getattr(t.npu,k)()) for k in ('memory_allocated','memory_reserved','max_memory_allocated')]
        self.stats['before']=mem()
        for m in range(3,16):
            key=front.key(m)
            base=c.keep778[key] if m>=6 else baseline
            # Same checked parent, private scratch and graph. The custom entry consumes [m,2,S].
            op=type(base)(t,enc.mass8[m],m,Path(os.environ['ASR_LIB778']))
            assert np.array_equal(op.bias[0,0,0].cpu().numpy(),self.layout.base)
            op.bias=op.bias[:1,:1,0,:].expand(m,2,S).contiguous()
            op.launch=launch
            self.ops[m]=op
            recap=type(op).__init__.__globals__['recapture']
            z=front.graphs[m][1]
            self.graphs[m]=recap(enc,key,z,op,packed804=m<6)
            self.front.e.sync()
            assert op.guarded()
            self.stats['ready'].append(m)
        self.stats['after']=mem()
        self.stats['capture_s']=time.perf_counter()-start
        self.verify(warm)
        self.stats['init_s']=time.perf_counter()-start
        (Path(os.environ['R781_DIR'])/'check802.json').write_text(json.dumps(self.stats,indent=2)+'\n')
        print('READY802',self.stats,flush=True)
    def select(self):
        arm=self.variant
        if arm not in ('A','H','D','J','S'):raise ValueError(arm)
        self.arm=self.stats['arm']=arm
    def pack(self,z,samples,pairs):
        n=len(samples);m=n-len(pairs)
        assert tuple(z.shape)==(n,S,D) and z.is_contiguous() and z.dtype==self.t.float16
        self.layout.fill(samples,pairs,self.hidx[0],self.hidx[1],self.hpse)
        # No dependent host readback. Prior consumer has passed EOS1 before a successor can prime.
        self.idx.copy_(self.host,non_blocking=True)
        self.ops[m].bias.copy_(self.tables[:m],non_blocking=True)
        g,_,buf,y=self.graphs[m]
        self.t.index_select(z.view(-1,D),0,self.idx[0,:m].view(-1),out=buf.view(-1,D))
        g.replay()
        out=self.rest[:n]
        self.t.index_select(y.view(-1,D),0,self.idx[1,:n].view(-1),out=out.view(-1,D))
        return out
    def run(self,z,jobs):
        n=len(jobs);c=self.ctrl
        samples=[len(j.pcm)//2 for j in jobs]
        eligible=[n0 if getattr(job,'preview804',False) else 0 for n0,job in zip(samples,jobs)]
        pairs=plan(eligible,self.arm)
        assert all(eligible[i] for pair in pairs for i in pair)
        m=n-len(pairs)
        for i,j in enumerate(jobs):
            j.tag802=[self.arm,m,i,-1]
        if not pairs:return None
        assert c.ask18 and c.request and c.switch793=='W'
        if c.registered:
            assert m in self.graphs and m in c.choice
        else:
            assert c.choice[n] and (3<=m<6 or c.choice[m])
            assert self.front.key(n) in c.alt18 and (3<=m<6 or self.front.key(m) in c.alt18)
        for p,(a,b) in enumerate(pairs):
            jobs[a].tag802[-1]=2*p
            jobs[b].tag802[-1]=2*p+1
        out=self.pack(z,samples,pairs)
        c.active=c.choice[m] if c.registered else True
        c.ran18=self.front.key(m) in c.alt18 if c.registered else True
        self.front.enc.meta['calls']+=1
        self.front.enc.meta['replays']+=1
        k=f'{self.arm}_{n}_{m}'
        counts=self.stats['uses'];counts[k]=counts.get(k,0)+1
        return out
    def verify(self,warm):
        f=self.front;t=self.t
        def run(g,z):
            graph,_,buf,y=g
            buf.copy_(z);graph.replay()
            return y.clone()
        def compare(x,y):
            return float((x-y).abs().max().item())
        # Full parent vs unsegmented copy. All checks finish before altering pinned host inputs.
        for m in range(6,16):
            z=f.graphs[m][1]
            x=run(self.ctrl.banks793[f.key(m)]['P'],z)
            y=run(self.graphs[m],z)
            delta=compare(x,y)
            self.stats['checks'].append(dict(m=m,no_mask=delta))
            if not np.isfinite(delta) or not self.ops[m].guarded():raise RuntimeError('invalid full-row control')
        for n in (6,8,10,12,16):
            for arm in (('J',) if n in (6,10) else ('H','D','J')):
                front=[min(64000,len(a.pcm)//2) for a in warm[:n]]
                sizes=[min(u,(16000,16000,32000,32000,64000)[i%5]) for i,u in enumerate(front)]
                if arm=='J' and n<=10:
                    sizes=[min(u,16000 if i%2==0 else 32000)for i,u in enumerate(front)]
                bufs=[w.pcm[:2*u] for w,u in zip(warm,sizes)]
                pairs=plan(sizes,arm)
                assert len(pairs)>0
                if arm=='J' and n<=10:assert len(pairs)==n//2
                f.stage(bufs);f.graphs[n][0].replay()
                z=f.graphs[n][1].clone()
                full=run(self.ctrl.banks793[f.key(n)]['P'],z)
                y=self.pack(z,sizes,pairs).clone()
                f.e.sync()
                short=[j for pair in pairs for j in pair]
                long=[j for j in range(n) if j not in short]
                row=(full-y).abs().view(n,-1).amax(dim=1).float().cpu().tolist()
                detail=dict(n=n,physical=n-len(pairs),arm=arm,compressed=[row[i] for i in short],full=[row[i] for i in long],isolation=[])
                if not np.isfinite(row).all():raise RuntimeError('non-finite encoder')
                for side in (0,1):
                    alt=z.clone()
                    changed={ab[side] for ab in pairs}
                    for i in changed:alt[i].neg_()
                    f.e.sync()
                    with f.acc.stream(f.aux):
                        other=self.pack(alt,sizes,pairs).clone()
                    f.e.sync()
                    diff=(other-y).abs().view(n,-1).amax(dim=1).float().cpu().tolist()
                    leak=max(d for i,d in enumerate(diff) if i not in changed)
                    effect=min(d for i,d in enumerate(diff) if i in changed)
                    detail['isolation'].append([float(leak),float(effect)])
                    if not np.isfinite(diff).all() or leak!=0 or effect<=0:
                        raise RuntimeError(('isolation',n,arm,side,diff))
                self.stats['checks'].append(detail)
                print('CONTROL802',detail,flush=True)
        assert all(op.guarded() for op in self.ops.values())
        f.scrub()
        f.e.sync()
