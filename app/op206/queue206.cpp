#include "abi206.h"
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/core/npu/NPUFunctions.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <memory>
#include <limits>

// Private bridge. Physical layout is checked via torch_npu.get_npu_format before dispatch.
// A single owner stream supplies all operands. Inputs allocated on a different stream
// must be retained by their owner until that stream has completed using them.
namespace {
int64_t enqueue(const at::Tensor &x, const at::Tensor &w, const at::Tensor &b, const at::Tensor &y) {
    TORCH_CHECK(c10::InferenceMode::is_enabled(), "LN206: inference only");
    TORCH_CHECK(!c10_npu::is_core_control_enabled(), "LN206: no core partition adapter");
    const auto current=c10_npu::getCurrentNPUStream();
    TORCH_CHECK(!current.isSyncLaunchStream() && current.device_index()==c10_npu::current_device(),
                "LN206: asynchronous owner stream required");
    const auto stream=current.stream(false); // never drain the framework queue
    TORCH_CHECK(stream, "LN206: missing stream");
    TORCH_CHECK(x.dim()==3 && (x.size(0)==1 || x.size(0)==2), "LN206: width");
    const int64_t rows=x.size(0);
    const at::Tensor *args[]={&x,&w,&b,&y};
    for(int i=0;i<4;++i) {
        const auto &v=*args[i];
        const bool affine=i==1 || i==2;
        const int64_t count=(affine?1:rows)*1280;
        TORCH_CHECK(affine ? v.dim()==1 : (v.dim()==3 && v.size(0)==rows && v.size(1)==1),
                    "LN206: [rows,1,1280] and vectors");
        TORCH_CHECK(v.device().type()==c10::DeviceType::PrivateUse1 && v.device().index()==current.device_index()
            && v.scalar_type()==at::kHalf && v.numel()==count && v.size(-1)==1280 && v.dim()==((i==1 || i==2)?1:3)
            && v.storage_offset()==0 && v.is_contiguous() && !v.is_neg() && !v.is_conj()
            && v.storage().nbytes()==static_cast<size_t>(count*2), "LN206: tensor contract");
    }
    LN206 *raw=nullptr;
    uint64_t bytes=0;
    const int rc=prepare206(x.data_ptr(),w.data_ptr(),b.data_ptr(),y.data_ptr(),rows,&raw,&bytes);
    std::shared_ptr<LN206> plan(raw,release206);
    TORCH_CHECK(rc==0 && raw, "LN206: query failed ", rc);
    TORCH_CHECK(bytes<=uint64_t(std::numeric_limits<int64_t>::max()), "LN206: size overflow");
    // Allocate with the same framework allocator and stream as a normal operation.
    // Lease includes the workspace until the queued submission completes. No Python
    // callbacks, no ACL malloc, no replay-time allocation, no reusable executor.
    auto work=bytes ? at::empty({static_cast<int64_t>(bytes)}, x.options().dtype(at::kByte)) : at::Tensor();
    auto *ptr=bytes ? work.data_ptr() : nullptr;
    auto submit=[stream,plan,ptr,work]()->int {
        (void)work;
        const int status=issue206(plan.get(),ptr,stream);
        TORCH_CHECK(status==0, "LN206: queued submit failed ", status);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("aclnnLayerNorm", submit, false);
    return static_cast<int64_t>(bytes);
}
}
TORCH_LIBRARY(normabi206_private, m) {
    m.def("enqueue(Tensor x, Tensor weight, Tensor bias, Tensor(a!) y) -> int");
}
TORCH_LIBRARY_IMPL(normabi206_private, PrivateUse1, m) {
    m.impl("enqueue", TORCH_FN(enqueue));
}

