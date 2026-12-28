#pragma once
// TDT / RNNT greedy choice and bounded advance on FP16 scores.
// A single AIV owns each row. Class and duration maxima are independent.
#include "kernel_operator.h"
#include <stdint.h>
using namespace AscendC;
namespace decision_detail {
template <typename T>
__aicore__ inline void put(GM_ADDR dst,int pos,LocalTensor<T> src,int count) {
    GlobalTensor<T> out;
    out.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dst)+pos, count);
    DataCopyPad(out,src,DataCopyExtParams{1,(uint32_t)(count*sizeof(T)),0,0,0});
}
__aicore__ inline void read_half(LocalTensor<half> dst, GM_ADDR src, int pos, int n) {
    GlobalTensor<half> scores;
    scores.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(src)+pos,n);
    DataCopyPad(dst,scores,DataCopyExtParams{1,(uint32_t)(n*2),0,0,0},
               DataCopyPadExtParams<half>{false,0,0,(half)0.0f});
}

template<bool Pair>
__aicore__ inline void run(GM_ADDR ps,GM_ADDR pa,GM_ADDR pt,GM_ADDR pn,GM_ADDR table,
        GM_ADDR labels,GM_ADDR emitted,GM_ADDR times,GM_ADDR streaks,GM_ADDR events,
        int rows,int classes,int bins,int cap,int lookup,
        GM_ADDR embedding,GM_ADDR h0,GM_ADDR paired,int hidden) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> tile;
    constexpr int N=16384;
    pipe.InitBuffer(tile,2*(2*N+1024));
    auto x=tile.Get<half>(), tmp=x[N], d=tmp[N], v=d[128], u=v[16];
    auto result=tile.Get<int64_t>()[N/2+128];
    auto bits=tile.Get<uint8_t>()[4*N+1536];
    GlobalTensor<half> weights, previous, joined;
    if constexpr (Pair) {
        weights.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(embedding), classes * hidden);
        previous.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(h0), rows * hidden);
        joined.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(paired), rows * 2 * hidden);
    }
    for(int i=GetBlockIdx();i<rows;i+=GetBlockNum()) {
        const int off=i*(classes+bins);
        read_half(x,ps,off,classes);
        if (bins) read_half(d,ps,off+classes,bins);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        const bool active=((__gm__ uint8_t*)pa)[i]!=0;
        const int64_t time=((__gm__ int64_t*)pt)[i];
        const int64_t count=((__gm__ int64_t*)pn)[i];
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        ReduceMax(v,x,tmp,classes,true);
        if (bins) {
            PipeBarrier<PIPE_V>();
            ReduceMax(u,d,tmp,bins,true);
        }
        if constexpr (Pair) SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        auto vr=v.ReinterpretCast<uint16_t>();
        auto ur=u.ReinterpretCast<uint16_t>();
        const int64_t label=vr.GetValue(1);
        if constexpr (Pair) {
            // The reduction no longer needs the first 2*N half slots. Reuse
            // them for the layer-zero predictor input while writing events.
            // A malformed reduction index must never address another row.
            const int safe = label < classes ? static_cast<int>(label) : classes - 1;
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            DataCopy(x, weights[safe * hidden], hidden);
            DataCopy(x[hidden], previous[i * hidden], hidden);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        }
        int64_t duration=0;
        bool finite=(vr.GetValue(0)&0x7c00)!=0x7c00;
        if (bins) {
            const unsigned int idx=ur.GetValue(1);
            duration=lookup&&idx<(unsigned int)bins?((__gm__ int64_t*)table)[idx]:idx;
            finite=finite&&((ur.GetValue(0)&0x7c00)!=0x7c00);
        }
        const bool emit=active && label!=classes-1;
        const bool forced=emit && !duration && count+1>=cap;
        const bool stay=emit && !duration && !forced;
        const int64_t step=active && !stay ? (duration?duration:1) : 0;
        result.SetValue(0,label);
        bits.SetValue(0,emit?1:0);
        result.SetValue(4,time+step);
        result.SetValue(8,stay?count+1:0);
        result.SetValue(12,active?(finite?label:-2):-1);
        result.SetValue(13,time);
        result.SetValue(14,bins?duration:1);
        result.SetValue(15,forced?1:0);
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        put<int64_t>(labels,i,result,1);
        put<uint8_t>(emitted,i,bits,1);
        put<int64_t>(times,i,result[4],1);
        put<int64_t>(streaks,i,result[8],1);
        put<int64_t>(events,4*i,result[12],4);
        if constexpr (Pair) {
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            DataCopy(joined[i * 2 * hidden], x, 2 * hidden);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

inline bool invalid(void *stream,uint8_t *scores,uint8_t *active,uint8_t *time,uint8_t *count,
        uint8_t *table,uint8_t *labels,uint8_t *emitted,uint8_t *times,uint8_t *streaks,uint8_t *events,
        int rows,int classes,int bins,int cap,int lookup) {
    return !stream||!scores||!active||!time||!count||!table||!labels||!emitted||!times||!streaks||!events
        ||rows<1||rows>1024||classes<2||classes>16384||bins<0||bins>128||cap<1||cap>65536||
        (lookup!=0&&lookup!=1);
}
}  // namespace decision_detail
