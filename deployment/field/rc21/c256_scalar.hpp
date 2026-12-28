// Test only. Scalar semantics for the AscendC subset used by C256 MIX,
// XCA and KV movement. This cannot test CANN instruction selection, DMA
// ordering, memory coherence or NPU timing. Never compiled into the kit.
#pragma once
#include <algorithm>
#include <cassert>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#define __gm__
#define __global__
#define __aicore__
#define KERNEL_TASK_TYPE_DEFAULT(x)
#define ASCEND_IS_AIC (subblock<0)
#define ASCEND_IS_AIV (subblock>=0)

namespace AscendC {
using half = _Float16;
using GM_ADDR = uint8_t*;
enum TPosition { A1,B1,A2,B2,CO1 };
enum QuePosition { VECCALC };
enum HardEvent { MTE2_V,V_MTE3,MTE3_MTE2,V_MTE2,MTE2_MTE3,MTE2_S,S_MTE3 };
enum { PIPE_ALL,PIPE_MTE3,PIPE_FIX,PIPE_V };
enum { EVENT_ID0,EVENT_ID1,EVENT_ID2 };
enum class ReduceOrder { ORDER_ONLY_VALUE };
enum class RoundMode { CAST_RINT,CAST_NONE };
enum class QuantMode_t { F322F16 };

inline thread_local int block,blocks,subblock;
inline bool full_heads=false;
extern "C" void test_full_heads(int enabled){full_heads=enabled!=0;}
inline thread_local bool events[7][3];
inline int GetBlockIdx(){return block;}
inline int GetBlockNum(){return blocks;}
template<int> inline void PipeBarrier(){}
template<HardEvent E> inline void SetFlag(int id){
    assert(!events[E][id]);
    events[E][id]=true;
}
template<HardEvent E> inline void WaitFlag(int id){
    assert(events[E][id]);
    events[E][id]=false;
}

// Each AIC flag is delivered to two AIVs. An AIC wait requires BOTH
// completions. Detect an overwritten page or an undrained tail flag.
struct Signals {
    std::mutex mutex;
    std::condition_variable cv;
    bool set[8][2]{};
    void empty() const {for(auto &row:set)assert(!row[0]&&!row[1]);}
};
inline thread_local Signals *sync;
template<int mode,int pipe> void CrossCoreSetFlag(int id){
    static_assert(mode==2);
    assert((pipe==PIPE_FIX)==ASCEND_IS_AIC && id>=2 && id<8);
    std::lock_guard<std::mutex> lock(sync->mutex);
    auto post=[&](int i){assert(!sync->set[id][i]);sync->set[id][i]=true;};
    if ASCEND_IS_AIC {post(0);post(1);} else post(subblock);
    sync->cv.notify_all();
}
inline void CrossCoreWaitFlag(int id){
    std::unique_lock<std::mutex> lock(sync->mutex);
    auto *s=sync->set[id];
    sync->cv.wait(lock,[&]{return ASCEND_IS_AIC ? s[0]&&s[1] : s[subblock];});
    if ASCEND_IS_AIC {s[0]=s[1]=false;} else s[subblock]=false;
}
template<class Op,class... Args> void scalar_launch(int count,Op op,Args... args){
    auto invoke=[&](int k,int part,Signals *channel){
        block=k;blocks=count;subblock=part;sync=channel;
        op(args...);
        for(auto &row:events)for(auto active:row)assert(!active);
    };
    if constexpr(sizeof...(Args)==8){
        // Both physical endpoints exercise the same templates, with
        // different head offsets and disjoint pages.
        assert(count==20);
        for(int h=0;h<20;h+=(full_heads?1:19)){
            Signals flags;
            std::thread left(invoke,2*h,0,&flags),right(invoke,2*h+1,1,&flags);
            invoke(h,-1,&flags);
            left.join();right.join();flags.empty();
        }
    }else{
        assert(count>0 && count<=40);
        for(int k=0;k<count;++k)invoke(k,0,nullptr);
    }
}

template<class T> struct View {
    T *p=nullptr;
    int n=0,offset=0;
    void SetGlobalBuffer(T *buf,int size){p=buf;n=size;offset=0;}
    void need(int len)const{assert(p && len>0 && len<=n);}
    View operator[](int i)const{
        assert(i>=0);need(i+1);return {p+i,n-i,offset+i*int(sizeof(T))};
    }
    T GetValue(int i)const{return *(*this)[i].p;}
    void SetValue(int i,T x){*(*this)[i].p=x;}
};
template<class T> using LocalTensor=View<T>;
template<class T> using GlobalTensor=View<T>;
struct Storage {
    std::vector<uint8_t> data;
    template<class T> View<T> Get(){return {reinterpret_cast<T*>(data.data()),int(data.size()/sizeof(T))};}
};
template<QuePosition> struct TBuf:Storage {};
template<TPosition place,int> struct TQue:Storage{
    int stage=0;
    template<class T> View<T> AllocTensor(){assert(stage==0);stage=1;return this->Get<T>();}
    template<class T> void EnQue(View<T> src){assert(stage==1 && src.p==this->Get<T>().p);stage=2;}
    template<class T> View<T> DeQue(){assert(stage==2);stage=3;return this->Get<T>();}
    template<class T> void FreeTensor(View<T> src){assert(stage==3 && src.p==this->Get<T>().p);stage=0;}
    ~TQue(){assert(!stage);}
};
struct TPipe {
    int totals[5]{};
    template<QuePosition p> void InitBuffer(TBuf<p> &buf,int bytes){
        assert(bytes%32==0 && bytes<=188*1024);buf.data.resize(bytes);
    }
    template<TPosition p,int depth> void InitBuffer(TQue<p,depth> &q,int pages,int bytes){
        assert(bytes%32==0 && pages>=1);
        totals[p]+=pages*bytes;
        assert(totals[A1]+totals[B1]<=512*1024 && totals[A2]<=65536 && totals[B2]<=65536 && totals[CO1]<=131072);
        q.data.resize(bytes);
    }
};

struct DataCopyParams{int count,len,from,to;};
struct Nd2NzParams{int nd,rows,cols,srcnd,srcstride,nzcol,nzrow,dstnd;};
template<class T> void DataCopy(View<T> dst,View<T> src,int count){
    src.need(count);dst.need(count);
    assert(src.offset%32==0&&dst.offset%32==0&&count*sizeof(T)%32==0);
    std::memcpy(dst.p,src.p,count*sizeof(T));
}
template<class T> void DataCopy(View<T> dst,View<T> src,DataCopyParams c){
    int unit=32/sizeof(T);
    for(int i=0;i<c.count;++i)DataCopy(dst[i*(c.len+c.to)*unit],src[i*(c.len+c.from)*unit],c.len*unit);
}
inline void DataCopy(View<half> dst,View<half> src,Nd2NzParams a){
    assert(!(src.offset%32||dst.offset%32||a.cols%16||a.rows%16));
    for(int b=0;b<a.nd;++b)for(int i=0;i<a.rows;++i)for(int j=0;j<a.cols;++j)
        dst.SetValue(b*a.dstnd+16*((j/16)*a.nzcol+i*a.nzrow)+j%16,src.GetValue(b*a.srcnd+i*a.srcstride+j));
}
struct LoadData2DParams{int repeatTimes,srcStride;bool ifTranspose;};
inline void LoadData(View<half> dst,View<half> src,LoadData2DParams a){
    assert(a.srcStride==1&&a.repeatTimes>0&&a.repeatTimes<=255);
    src.need(a.repeatTimes*256);dst.need(a.repeatTimes*256);
    for(int base=0;base<256*a.repeatTimes;base+=256)
        for(int i=0;i<256;++i)dst.p[base+i]=src.p[base+(a.ifTranspose?i%16*16+i/16:i)];
}
struct MmadParams{int m,n,k;bool cmatrixSource,cmatrixInitVal;};
inline void Mmad(View<float> c,View<half> a,View<half> b,MmadParams t){
    assert(!t.cmatrixSource && t.m%16==0 && t.k%16==0 && t.n%16==0);
    a.need(t.m*t.k);b.need(t.n*t.k);c.need(t.m*t.n);
    std::vector<float> left(t.m*t.k),right(t.n*t.k);
    for(int k=0;k<t.k;++k){
        for(int i=0;i<t.m;++i)left[i*t.k+k]=a.p[(i/16)*16*t.k+(k/16)*256+(i%16)*16+k%16];
        for(int j=0;j<t.n;++j)right[j*t.k+k]=b.p[(k/16)*16*t.n+(j/16)*256+(j%16)*16+k%16];
    }
    for(int i=0;i<t.m;++i)for(int j=0;j<t.n;++j){
        float sum=t.cmatrixInitVal?0:c.p[i*t.n+j];
        for(int k=0;k<t.k;++k)sum+=left[i*t.k+k]*right[j*t.k+k];
        c.p[i*t.n+j]=sum;
    }
}
struct FixpipeParamsV220{int mSize,nSize,srcStride,ndNum,srcNdStride,dstNdStride,dstStride;QuantMode_t quantPre;};
inline void Fixpipe(View<half> dst,View<float> src,FixpipeParamsV220 a){
    assert(a.ndNum==1&&a.srcStride==a.mSize&&a.dstStride>=a.nSize&&a.quantPre==QuantMode_t::F322F16);
    for(int i=0;i<a.mSize;++i)for(int j=0;j<a.nSize;++j)
        dst.SetValue(i*a.dstStride+j,half(src.GetValue(i*a.nSize+j)));
}

struct BinaryRepeatParams{int o,l,r,os,ls,rs;};
struct BrcbRepeatParams{int step,stride;BrcbRepeatParams(int a,int b):step(a),stride(b){}};
template<class T> void Duplicate(View<T> out,T x,int n){out.need(n);std::fill(out.p,out.p+n,x);}
template<class A,class B> void Cast(View<A> dst,View<B> src,RoundMode,int n){
    dst.need(n);src.need(n);for(int i=0;i<n;++i)dst.p[i]=A(src.p[i]);
}
template<class T> void Muls(View<T> dst,View<T> src,T x,int n){
    dst.need(n);src.need(n);for(int i=0;i<n;++i)dst.p[i]=src.p[i]*x;
}
template<class T> void Exp(View<T> dst,View<T> src,int n){
    dst.need(n);src.need(n);for(int i=0;i<n;++i)dst.p[i]=T(std::exp(float(src.p[i])));
}
template<class T,class Op> void binary(View<T> z,View<T> x,View<T> y,int n,int repeat,BinaryRepeatParams p,Op f){
    constexpr int width=32/sizeof(T);
    assert(repeat>0 && repeat<=255 && n>0 && n<=8*width);
    for(int r=0;r<repeat;++r)for(int i=0;i<n;++i){
        auto off=[&](int stride,int step){return (r*stride+(i/width)*step)*width+i%width;};
        z.SetValue(off(p.os,p.o),f(x.GetValue(off(p.ls,p.l)),y.GetValue(off(p.rs,p.r))));
    }
}
#define C256_BINARY(name,expr) \
template<class T> void name(View<T> z,View<T> x,View<T> y,int n){ \
    z.need(n);x.need(n);y.need(n);for(int i=0;i<n;++i){T a=x.p[i],b=y.p[i];z.p[i]=(expr);} \
} \
template<class T> void name(View<T> z,View<T> x,View<T> y,int n,int repeat,BinaryRepeatParams p){ \
    binary(z,x,y,n,repeat,p,[](T a,T b){return T(expr);}); \
}
C256_BINARY(Add,a+b)
C256_BINARY(Sub,a-b)
C256_BINARY(Max,std::max(a,b))
C256_BINARY(Mul,a*b)
C256_BINARY(Div,a/b)
#undef C256_BINARY
template<class T> void Brcb(View<T> dst,View<T> src,int repeat,BrcbRepeatParams p){
    assert(p.step==1&&p.stride==8&&repeat>0&&repeat<=255);
    for(int i=0;i<repeat*8;++i)Duplicate(dst[i*(32/sizeof(T))],src.GetValue(i),32/sizeof(T));
}
template<class T> void WholeReduceSum(View<T> out,View<T> x,int lanes,int n,int step,int block_stride,int stride){
    assert(step==1&&block_stride==1&&n>0&&n<=255&&lanes>0&&lanes<=256/int(sizeof(T)));
    for(int r=0;r<n;++r){
        float sum=0;
        for(int i=0;i<lanes;++i)sum+=float(x.GetValue(r*stride*(32/sizeof(T))+i));
        out.SetValue(r,T(sum));
    }
}
template<class T> void WholeReduceMax(View<T> out,View<T> x,int lanes,int n,int step,int block_stride,int stride,ReduceOrder){
    assert(step==1&&block_stride==1&&n>0&&n<=255);
    for(int r=0;r<n;++r){
        auto part=x[r*stride*(32/sizeof(T))];part.need(lanes);
        out.SetValue(r,*std::max_element(part.p,part.p+lanes));
    }
}
inline void ReduceMax(View<float> out,View<float> x,View<float>,int n,bool){
    x.need(n);out.SetValue(0,*std::max_element(x.p,x.p+n));
}
inline void ReduceSum(View<float> out,View<float> x,View<float>,int n){
    x.need(n);float s=0;for(int i=0;i<n;++i)s+=x.p[i];out.SetValue(0,s);
}
}
