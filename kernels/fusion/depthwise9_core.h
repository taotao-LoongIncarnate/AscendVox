#pragma once
// Depthwise cross-correlation in [B,T,C] with disjoint time and channel tiles.
// Weights have nine taps in correlation order, followed by one bias row.
// Causal mode returns the convolution before LayerNorm. Optional input history
// is a view of a batch of independent stream snapshots with a row stride.
#include "kernel_operator.h"
#include <stdint.h>
using namespace AscendC;

namespace temporal_detail {
constexpr int NC=128;
constexpr int NT=32;
constexpr int K=9;
constexpr int X=(NT+K-1)*NC;
constexpr int W=(K+1)*NC;
constexpr int Y=NT*NC;

template<bool Causal>
__aicore__ inline void run(GM_ADDR src, GM_ADDR weights, GM_ADDR out,
                           int batch, int frames, int channels, GM_ADDR history, GM_ADDR updated, int stride) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> tile, tmp;
    pipe.InitBuffer(tile,(X+W+Y)*sizeof(half));
    pipe.InitBuffer(tmp,(2*Y+NC)*sizeof(float));
    auto x=tile.Get<half>(), w=x[X], y=w[W];
    auto acc=tmp.Get<float>(), e=acc[Y], b=e[Y];
    constexpr int left_radius = Causal ? K-1 : K/2;
    constexpr int right_radius = K-1-left_radius;
    GlobalTensor<half> input, filt, dest, saved, next;
    if constexpr (Causal) {
        if (stride) {
            saved.SetGlobalBuffer((__gm__ half*)history, (batch-1)*stride + (K-1)*channels);
            next.SetGlobalBuffer((__gm__ half*)updated, batch*(K-1)*channels);
        }
    }
    input.SetGlobalBuffer((__gm__ half*)src, batch*frames*channels);
    filt.SetGlobalBuffer((__gm__ half*)weights, (K+1)*channels);
    dest.SetGlobalBuffer((__gm__ half*)out, batch*frames*channels);
    const int groups=channels/NC;
    const int nt=(frames+NT-1)/NT;
    const uint16_t skip=static_cast<uint16_t>((channels-NC)/16);
    const BinaryRepeatParams prod{1,1,1,16,8,0};
    const BinaryRepeatParams add{1,1,1,16,16,0};
    for (int task=GetBlockIdx(); task<batch*nt*groups; task+=GetBlockNum()) {
        const int col=(task%groups)*NC, offset=(task/groups)%nt*NT;
        const int n=(offset+NT<=frames)?NT:frames-offset;
        const int left=offset>=left_radius?left_radius:offset;
        const int right=offset+n+right_radius<=frames?right_radius:frames-offset-n;
        const int row=task/(nt*groups);
        const int base=(row*frames+offset)*channels+col;
        const int m=n*NC;
        if (Causal && stride && !offset) {
            DataCopy(x, saved[row*stride+col], DataCopyParams{K-1, NC/16, skip, 0});
        } else if (left<left_radius || right<right_radius) {
            Duplicate(x, (half)0.f, (n+K-1)*NC);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
        DataCopy(w, filt[col], DataCopyParams{K+1, NC/16, skip, 0});
        DataCopy(x[(left_radius-left)*NC], input[base-left*channels],
                 DataCopyParams{static_cast<uint16_t>(left+n+right), NC/16, skip, 0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Duplicate(acc, 0.f, m);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(b, w[K*NC], RoundMode::CAST_NONE, NC);
        for (int k=0; k<K; ++k) {
            PipeBarrier<PIPE_V>();
            MulAddDst(acc, x[k*NC], w[k*NC], (uint64_t)64, (uint8_t)n, prod);
            MulAddDst(acc[64], x[k*NC+64], w[k*NC+64], (uint64_t)64, (uint8_t)n, prod);
        }
        PipeBarrier<PIPE_V>();
        Add(acc, acc, b, (uint64_t)64, (uint8_t)n, add);
        Add(acc[64], acc[64], b[64], (uint64_t)64, (uint8_t)n, add);
        PipeBarrier<PIPE_V>();
        Cast(y, acc, RoundMode::CAST_RINT, m);
        if constexpr (!Causal) {
            // Match the two rounding points of symmetric Conv1d -> SiLU.
            PipeBarrier<PIPE_V>();
            Cast(acc, y, RoundMode::CAST_NONE, m);
            PipeBarrier<PIPE_V>();
            Muls(e, acc, -1.0f, m);
            PipeBarrier<PIPE_V>();
            Exp(e, e, m);
            PipeBarrier<PIPE_V>();
            Adds(e, e, 1.0f, m);
            PipeBarrier<PIPE_V>();
            Div(acc, acc, e, m);
            PipeBarrier<PIPE_V>();
            Cast(y, acc, RoundMode::CAST_RINT, m);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(dest[base], y, DataCopyParams{static_cast<uint16_t>(n), NC/16, 0, skip});
        if constexpr (Causal) {
            if (stride && offset+n==frames) {
                // Only the last tile owns this row's next eight GLU frames.
                // For n<8 this retains the unconsumed part of the prefix.
                DataCopy(next[row*(K-1)*channels+col], x[n*NC], DataCopyParams{K-1, NC/16, 0, skip});
            }
        }
        PipeBarrier<PIPE_ALL>();
    }
}

inline int invalid(void *stream, uint8_t *x, uint8_t *w, uint8_t *out, int batch, int frames, int channels) {
    if (!stream || !x || !w || !out || batch<1 || batch>1024 || frames<1 || frames>1048576 ||
        channels<NC || channels>32768 || channels%NC || (uint64_t)batch*frames*channels>1073741824ULL)
        return 1;
    const uintptr_t a=(uintptr_t)x, b=(uintptr_t)w, c=(uintptr_t)out;
    const uintptr_t bytes=(uintptr_t)batch*frames*channels*2, wb=(K+1)*channels*2;
    if (((a|b|c)&31) || a+bytes<a || b+wb<b || c+bytes<c || (a<c+bytes && c<a+bytes) ||
        (b<c+bytes && c<b+wb) || (a<b+wb && b<a+bytes)) return 2;
    return 0;
}
}  // namespace temporal_detail
