"""R9 Whisper B100/B200 decoder. Call arm(argv) inside serve.runtime, before kern.py.

BUCKET8=off       untouched R7 path (default).
BUCKET8=wide      redistribute graph widths only.
BUCKET8=move      R7 widths and EOS checks, single-launch live KV compaction.
BUCKET8=compact   redistributed graph widths and live KV, check every 4 steps.
BUCKET8=tail      as compact, check every 2 steps at B100/B200, incl. its children.
Parity B8 and retry B1 retain the R7 checking interval. Cyclic checks are
still at 24,40,... in both modes. No reference text or lookahead is used.
Set BUCKET8_DMA=0 to test tail without the Ascend C kernel.
Run this file without arguments to check host arithmetic against R7 locally.
"""
import copy
import ctypes as ct
import rank19
import hashlib
import os
from pathlib import Path
import subprocess

ACTIVE23=os.environ['ACTIVE23']
WIDTH23={'old': (184, 158, 132, 106, 84, 62, 48, 32, 20, 8, 1), '19': (194, 184, 174, 158, 142, 126, 110, 98, 88, 78, 68, 58, 48, 40, 34, 26, 16, 8, 1)}
part23,rate23=ACTIVE23.split('x')
assert part23 in WIDTH23 and rate23 in ('2','4')
WIDE=WIDTH23[part23]


# Adapted from b2_transfer/compact/compact_kv.asc. Use a 256-bit mask per side
# for up to 200 rows. Self KV touches just the live prefix. Cross KV has three equal
# sections, each exactly 20x32000 (1500) or 16x24000 (900) half elements.
ASC = r"""
#include "kernel_operator.h"
using namespace AscendC;
namespace {

template<HardEvent E> __aicore__ inline void barrier0() {
    SetFlag<E>(EVENT_ID0); WaitFlag<E>(EVENT_ID0);
}
__aicore__ inline bool has_row(uint64_t a,uint64_t b,uint64_t c,uint64_t d,int i) {
    const uint64_t word=i<128?(i<64?a:b):(i<192?c:d);
    return ((word>>(i&63))&1ULL)!=0;
}
}
extern "C" __global__ __aicore__ void compact8_kv(GM_ADDR table, GM_ADDR take,
    int b,int n,int m,int valid,int frames,int cap,uint64_t s0,uint64_t s1,uint64_t s2,uint64_t s3,uint64_t d0,uint64_t d1,uint64_t d2,uint64_t d3) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int S=cap*20*64;
    const int CHUNK64=frames==1200?32000:frames==840?25600:29440;
    const unsigned int mask19=MASK19VALUE;
    auto ptrs=reinterpret_cast<__gm__ uint64_t*>(table);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> workspace;
    pipe.InitBuffer(workspace,2*32000*sizeof(half));
    LocalTensor<half> a=workspace.Get<half>(),d=a[32000];
    GlobalTensor<half> src,dst;
    if(GetBlockIdx()==0) {
        GlobalTensor<int64_t> index;
        // n is a logical width. The index DMA moves whole 32-byte blocks.
        // 200*8 is aligned. The last 0..3 artificial index entries are ignored.
        index.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(take),200);
        auto ids=workspace.Get<int64_t>();
        const int count=(n+3)&~3;
        int next=n;
        for(int i=0;i<count;++i) {
            int id=i;
            if(i<n && has_row(d0,d1,d2,d3,i)){
                while(next<b && !has_row(s0,s1,s2,s3,next))++next;
                id=next++;
            }
            ids.SetValue(i,static_cast<int64_t>(id));
        }
        barrier0<HardEvent::S_MTE3>();
        DataCopy(index,ids,count);
        barrier0<HardEvent::MTE3_MTE2>();
    }
    // Scan each mask exactly once per core, even on a 200->100 all-row move.
    int origin=n-1,target=-1;
    for(int row=0;row<m;++row) {
        ++origin;
        ++target;
        while(origin<b && !has_row(s0,s1,s2,s3,origin))++origin;
        while(target<n && !has_row(d0,d1,d2,d3,target))++target;
        if(origin>=b || target>=n)return;
        for(int job=GetBlockIdx();job<192;job+=GetBlockNum()) {
            const int slot=job/3,part=job%3;
            const int shrink19=(mask19>>(slot>>1))&1U;
            const int C=(frames*20*64)>>shrink19;
            const int PART=C/3,CHUNK=CHUNK64>>shrink19;
            const int from=origin*C+part*PART,to=target*C+part*PART;
            src.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ptrs[64+slot]),b*C);
            dst.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ptrs[64+slot]),b*C);
            for(int off=0;off<PART;off+=2*CHUNK) {
                if(off)WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                DataCopy(a,src[from+off],CHUNK);
                SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                if(off)WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                DataCopy(d,src[from+off+CHUNK],CHUNK);
                SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                DataCopy(dst[to+off],a,CHUNK);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
                DataCopy(dst[to+off+CHUNK],d,CHUNK);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            }
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            src.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ptrs[slot]),b*S);
            dst.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ptrs[slot]),b*S);
            const int end=part==2?20:7*(part+1),group=valid<=140?7:3;
            for(int h=7*part;h<end;h+=group) {
                const uint16_t count=static_cast<uint16_t>(end-h<group?end-h:group);
                const uint16_t len=static_cast<uint16_t>(valid*4);
                const uint16_t stride=static_cast<uint16_t>((cap-valid)*4);
                DataCopyParams read{count,len,stride,0},write{count,len,0,stride};
                DataCopy(a,src[origin*S+h*cap*64],read);
                barrier0<HardEvent::MTE2_MTE3>();
                DataCopy(dst[target*S+h*cap*64],a,write);
                barrier0<HardEvent::MTE3_MTE2>();
            }
        }
    }
}
static inline uint64_t low8(int n) {
    if(n>=64)return ~0ULL;
    if(n<=0)return 0ULL;
    return (1ULL<<n)-1ULL;
}
static inline int validate8(int b,int n,int m,int valid,int frames,int cap,
    uint64_t s0,uint64_t s1,uint64_t s2,uint64_t s3,uint64_t d0,uint64_t d1,uint64_t d2,uint64_t d3) {
    if(b<2 || b>200 || n<1 || n>=b || m<1 || m>n || m>b-n ||
       valid<4 || valid>cap || (cap!=112 && cap!=272) ||
       (frames!=1200 && frames!=840 && frames!=552))return 1;
    const uint64_t src[4]={s0,s1,s2,s3},dst[4]={d0,d1,d2,d3};
    int used=0,filled=0;
    for(int j=0;j<4;++j) {
        const uint64_t prefix=low8(n-64*j),within=low8(b-64*j);
        if(src[j]&(~within|prefix))return 2;
        if(dst[j]&~prefix)return 3;
        used+=__builtin_popcountll(src[j]);
        filled+=__builtin_popcountll(dst[j]);
    }
    return (used==m && filled==m)?0:4;
}
extern "C" int compact8_launch(void *stream,uint8_t *table,uint8_t *take,
    int b,int n,int m,int valid,int frames,int cap,uint64_t s0,uint64_t s1,uint64_t s2,uint64_t s3,uint64_t d0,uint64_t d1,uint64_t d2,uint64_t d3) {
    if(!stream || !table || !take)return 1;
    int rc=validate8(b,n,m,valid,frames,cap,s0,s1,s2,s3,d0,d1,d2,d3);
    if(rc)return rc;
    compact8_kv<<<48,nullptr,stream>>>(table,take,b,n,m,valid,frames,cap,s0,s1,s2,s3,d0,d1,d2,d3);
    return 0;
}
"""


ASC=ASC.replace("MASK19VALUE",hex(rank19.MASK)+"U")

def build():
    # serve.runtime already provides a new folder per invocation.
    src,lib = Path.cwd() / 'bucket8.asc', Path.cwd() / 'bucket8.so'
    with src.open('x') as f:
        f.write(ASC)
    subprocess.run(['bisheng', str(src), '--npu-arch=dav-2201', '-O2', '-fPIC',
                    '-shared', '-o', str(lib), '-L'+os.environ['ASCEND_HOME_PATH']+'/lib64',
                    '-lascendcl', '-lruntime', '-lstdc++'], check=True)
    call = ct.CDLL(str(lib)).compact8_launch
    call.argtypes = [ct.c_void_p]*3 + [ct.c_int]*6 + [ct.c_uint64]*8
    call.restype = ct.c_int
    return call


def masks(b, n, src, dst):
    assert 1 <= n < b <= 200 and len(src) == len(dst) <= min(b-n,n)
    take = list(range(n))
    s = d = 0
    last_i, last_j = n-1, -1
    for i,j in zip(src,dst,strict=True):
        assert last_i < i < b and last_j < j < n
        take[j] = i
        s |= 1 << i
        d |= 1 << j
        last_i, last_j = i,j
    lo = (1<<64)-1
    return take, (s&lo,(s>>64)&lo,(s>>128)&lo,s>>192,d&lo,(d>>64)&lo,(d>>128)&lo,d>>192)


def steps(root):
    return root.stats['steps']+sum(q.stats['steps'] for q in root.children.values())


class Mover:
    def __init__(self, root):
        t = root.t
        self.frames = root.stats['frames']
        self.stream = t.npu.current_stream()
        self.handle = self.stream.npu_stream
        assert root.p == 4 and root.b in (100,200) and root.length == 272
        assert self.frames in (1200, 840, 552) and root.a.move_mode == 'rows'
        self.bank = tuple(x for k in (1,2) for layer in root.slots
                          for x in (layer[k].keys,layer[k].values))
        ptrs = tuple(x.data_ptr() for x in self.bank)
        assert len(ptrs) == 128 and ptrs == root.kv_ptrs == root.addresses()
        self.cap=int(self.bank[0].shape[2])
        assert self.cap in (112,272)
        root.stats['kv8_self_capacity']=self.cap
        for i,x in enumerate(self.bank):
            width=64 if i<64 else rank19.W[(i-64)//2]
            assert x.shape == (root.b,20,self.cap if i<64 else self.frames,width)
            assert x.device == root.device and x.dtype == t.float16 and x.is_contiguous()
            assert 0 < ptrs[i] < 2**63 and ptrs[i]%32 == 0
        ranges = sorted((p,p+x.numel()*2) for p,x in zip(ptrs,self.bank))
        assert all(a[1] <= b[0] for a,b in zip(ranges,ranges[1:]))
        for child in root.children.values():
            assert ptrs == child.kv_ptrs == child.addresses()
        self.ptrs = ptrs
        self.table = t.tensor(ptrs,device=root.device,dtype=t.long)
        self.index = t.empty(200,device=root.device,dtype=t.long)
        self.stream.synchronize()

    def apply(self, root, old, new, src, dst, active, call):
        n = new.b
        take, args = masks(old.b,n,src,dst)
        valid = root.p + steps(root) - root._start8
        assert valid == root.p + (root.stats['eos_checks']-root._checks8)*root.a.check_every - 1
        assert old.addresses() == new.addresses() == self.ptrs
        assert root.t.npu.current_stream().npu_stream == self.handle
        cap=int(old.slots[0][1].max_cache_len)
        assert cap in (self.cap,272) and valid<=cap
        rc = call(self.handle,self.table.data_ptr(),self.index.data_ptr(),
                  old.b,n,len(src),valid,self.frames,cap,*args)
        if rc:
            raise RuntimeError('bucket8 DMA rejected '+str(rc))
        ix = self.index[:n]
        new.input.copy_(old.input.index_select(0,ix))
        new.done.copy_(old.done.index_select(0,ix))
        new.pos.copy_(old.pos)
        stats = root.stats
        if not stats['batches_completed'] and not stats['kv8_checked']:
            # First warmup transfer: check device gather and all 128 planes
            # against the still-intact source suffix, including highest id.
            assert ix.cpu().tolist() == take
            current=tuple(x for idx in (1,2) for layer in old.slots for x in (layer[idx].keys,layer[idx].values))
            for k,plane in enumerate(current):
                length = valid if k<64 else self.frames
                assert root.t.equal(plane[src[-1],:,:length],plane[dst[-1],:,:length]), k
            stats['kv8_checked'] = True
        hist = stats['transitions']
        key = f'{old.b}->{n}'
        hist[key] = hist.get(key,0)+1
        stats['moved_rows'] += len(src)
        stats['alive_at_transition'] += active
        per_frame = len(src)*32*2*20*64*2
        stats['self_copy_bytes'] += valid*per_frame
        stats['cross_copy_bytes'] += self.frames*len(src)*sum(rank19.W)*2*20*2
        stats['kv8_saved_bytes'] += (cap-valid)*per_frame
        stats['kv8_launches'] += 1
        return take


def arm(argv):
    mode = os.getenv('BUCKET8','off')
    if mode == 'off':
        return
    assert mode in ('wide','move','compact','tail')
    import adaptive
    use_dma = mode != 'wide' and os.getenv('BUCKET8_DMA','1') != '0'
    interval = 2 if mode == 'tail' else 4
    assert interval==int(rate23) and mode in ('tail','compact') and use_dma
    left = right = argv.index('--buckets')+1
    while right < len(argv) and argv[right].isdigit():
        right += 1
    widths = list(map(int,argv[left:right]))
    root_width=int(argv[argv.index('--batch-size')+1])
    assert root_width in (100,200)
    if root_width==200 or mode!='move':
        widths=[w for w in WIDE if w<root_width]
        argv[left:right]=list(map(str,widths))
    assert widths==sorted(set(widths),reverse=True) and all(0<w<root_width for w in widths)
    split={} if os.getenv('SINGLE8','1')=='1' else {
        w:[w//2,w//2] for w in [root_width]+widths if w>64}
    assert all(sum(v)==k and max(v)<=100 for k,v in split.items())
    meta = dict(mode=mode,active23=ACTIVE23,b100_check_every=interval,b200_check_every=interval,
                root_width=root_width,mask_bits=256,other_check_every=4,live_kv=use_dma,
                targets=widths,self_splits=split,
                sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    print('BUCKET8',meta,flush=True)
    call = build() if use_dma else None
    cls = adaptive.AdaptiveStep
    original_init, original_prepare, original_move = cls.__init__, cls.prepare_graphs, cls.transition

    def init(self, engine, hs, prefix_len):
        engine.args.bucket8 = meta
        original_init(self,engine,hs,prefix_len)
        if self.b in (100,200):
            # Other top-level slots (parity/retry) share engine.args.
            self.a = copy.copy(self.a)
            self.a.check_every = interval
            self.stats.update(bucket8=mode,check_every=interval,kv8_checked=False,
                              kv8_launches=0,kv8_saved_bytes=0)

    def prepare(self,hs):
        original_prepare(self,hs)
        if self.b in (100,200) and use_dma:
            if not hasattr(self,'_move8'):
                self._move8 = Mover(self)
            self._start8 = steps(self)
            self._checks8 = self.stats['eos_checks']

    def move(self,old,new,src,dst,active):
        if self.b in (100,200) and use_dma and src:
            take=self._move8.apply(self,old,new,src,dst,active,call)
        else:
            take=original_move(self,old,new,src,dst,active)
        if self.b==200 and old.b>48 and new.b<=48:
            assert old.kv_ptrs==new.kv_ptrs
            moved=0
            for (_,first,_),(_,last,_) in zip(old.slots,new.slots):
                assert first.max_cache_len==112 and last.max_cache_len==272
                for x,y in ((first.keys,last.keys),(first.values,last.values)):
                    assert x.data_ptr()==y.data_ptr()
                    tmp=x[:new.b].clone()
                    y[:,:,:112,:].copy_(tmp)
                    moved+=tmp.numel()*tmp.element_size()
                    if not self.stats['batches_completed']:
                        assert self.t.equal(y[:,:,:112,:].view(self.t.int16),tmp.view(self.t.int16))
                    del tmp
            self.stats['rescale_bytes15']=self.stats.get('rescale_bytes15',0)+moved
            self.stats['rescales15']=self.stats.get('rescales15',0)+1
        return take

    cls.__init__, cls.prepare_graphs, cls.transition = init, prepare, move
    return meta


def replay(path, widths, interval, root_width=200, cap=112):
    """CPU workload estimate, excludes warmup, first prefill token and retries."""
    import json
    from collections import Counter
    rows = [json.loads(x) for x in (path/'requests.jsonl').read_text(encoding='utf8').splitlines()]
    assert len(rows) == 1000
    c = Counter()
    for k in range(0,len(rows),root_width):
        batch = sorted(rows[k:k+root_width],key=lambda x:-x['audio_s'])
        ends = [x['retry_step'] or len(x['tokens'])+int(x['eos']) for x in batch]
        c['active'] += sum(ends)-root_width
        for n in range(1,257):
            if n%interval == 0:
                c['checks'] += 1
                alive = sum(t>n for t in ends)
                if not alive:
                    break
                width = min([w for w in widths if alive<=w]+[len(ends)])
                if width<len(ends):
                    src = [i for i in range(width,len(ends)) if ends[i]>n]
                    dst = [i for i in range(width) if ends[i]<=n][:len(src)]
                    take,words = masks(len(ends),width,src,dst)
                    for bits,ids in [(words[:4],src),(words[4:],dst)]:
                        assert [i for i in range(256) if bits[i//64] & (1<<(i%64))] == ids
                    before = sorted(t for t in ends if t>n)
                    ends = [ends[i] for i in take]
                    assert sorted(t for t in ends if t>n) == before
                    c['moved'] += len(src)
                    c['dma_calls'] += int(bool(src))
                    assert n+3<=cap
                    c['self_bytes_avoided_with_dma'] += (cap-n-3)*len(src)*163840
            c['steps'] += 1
            c['positions'] += len(ends)
    return dict(c)


if __name__ == '__main__':
    import json
    for frames,chunk in [(1200, 32000), (840, 25600), (552, 29440)]:
        assert frames*1280%(6*chunk) == 0 and chunk<=32000
    for valid in range(4,273):
        assert (7 if valid<=140 else 3)*valid*64 <= 64000
    base = Path(__file__).resolve().parents[2]/'opt7/card'
    for run in ('fuse7/measure/pair1','early7/measure/depth0r1'):
        path = base/run
        original = json.loads(path.with_suffix('.decoder.json').read_text(encoding='utf8'))['config']['buckets']
        for label,widths,interval in [('move',original,4),('compact',WIDE,4),('tail',WIDE,2)]:
            print(json.dumps(dict(run=run,mode=label,**replay(path,widths,interval))))
