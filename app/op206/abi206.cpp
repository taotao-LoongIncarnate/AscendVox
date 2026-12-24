// The CANN TU sees installed CANN headers only. torch_npu bundles its own ACL headers.
#include "abi206.h"
#include <aclnn/acl_meta.h>
#include <aclnnop/aclnn_layer_norm.h>
#include <memory>
#include <type_traits>
#include <utility>

using RequiredQuery = aclnnStatus (*)(const aclTensor*, const aclIntArray*, const aclTensor*,
    const aclTensor*, double, aclTensor*, aclTensor*, aclTensor*, uint64_t*, aclOpExecutor**);
using RequiredRun = aclnnStatus (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);
static_assert(std::is_same_v<decltype(&aclnnLayerNormGetWorkspaceSize), RequiredQuery>, "unexpected LayerNorm ABI");
static_assert(std::is_same_v<decltype(&aclnnLayerNorm), RequiredRun>, "unexpected launch ABI");
static_assert(std::is_same_v<aclrtStream, void*> && ACL_FORMAT_ND==2, "unexpected stream/ND ABI");

struct LN206 {
    aclTensor *t[4]{};
    aclIntArray *norm=nullptr;
    aclOpExecutor *exec=nullptr;
    uint64_t bytes=0;
    ~LN206() {
        // Only a prepared, never-issued executor remains here (e.g. allocator failure).
        if (exec) aclDestroyAclOpExecutor(exec);
        if (norm) aclDestroyIntArray(norm);
        for (auto *a:t) if (a) aclDestroyTensor(a);
    }
};

extern "C" int32_t prepare206(void *x,void *w,void *b,void *out,int64_t rows,LN206 **pending,uint64_t *workspace) {
    if (!pending || !workspace) return -20601;
    *pending=nullptr; *workspace=0;
    auto z=std::unique_ptr<LN206>(new(std::nothrow) LN206());
    if (!z) return -20602;
    if(rows!=1 && rows!=2) return -20609;
    static constexpr int64_t shapes[][3]={{1,1,1280},{2,1,1280}}, stride[]={1280,1280,1};
    const auto *shape=shapes[rows-1];
    const uintptr_t size[]={uintptr_t(2560*rows),2560,2560,uintptr_t(2560*rows)};
    void *const ptrs[]={x,w,b,out};
    for(int i=0;i<4;++i) {
        const auto p=reinterpret_cast<uintptr_t>(ptrs[i]);
        if (!p || p%32 || p>UINTPTR_MAX-size[i]) return -20603;
        for(int j=0;j<i;++j) {
            const auto q=reinterpret_cast<uintptr_t>(ptrs[j]);
            if (p<q+size[j] && q<p+size[i]) return -20604;
        }
        const int skip=(i==1||i==2)?2:0;
        z->t[i]=aclCreateTensor(shape+skip,3-skip,ACL_FLOAT16,stride+skip,0,ACL_FORMAT_ND,
                                  shape+skip,3-skip,ptrs[i]);
        if (!z->t[i]) return -20605;
    }
    z->norm=aclCreateIntArray(shape+2,1);
    if (!z->norm) return -20606;
    int32_t rc=aclnnLayerNormGetWorkspaceSize(z->t[0],z->norm,z->t[1],z->t[2],1.0e-5,
                                               z->t[3],nullptr,nullptr,&z->bytes,&z->exec);
    if (rc) return rc;
    if (!z->exec) return -20607;
    *workspace=z->bytes;
    *pending=z.release();
    return 0;
}

extern "C" int32_t issue206(LN206 *z,void *workspace,void *stream) {
    if (!z || !z->exec || !stream || (z->bytes && !workspace)) return -20608;
    // Single-use executor. Stage 2 is its owner, including error paths.
    return aclnnLayerNorm(workspace,z->bytes,std::exchange(z->exec,nullptr),stream);
}
extern "C" void release206(LN206 *z) { delete z; }

