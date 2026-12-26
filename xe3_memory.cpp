// Krea 2 v7, Apache-2.0. Build next to the matching upstream SYCL source.
#define KREA2_SYCL_NO_MAIN
#include "w8a8_convrot_xpu.cpp"
using bf = krea2::bf16_raw_t;
extern "C" __declspec(dllexport)
int normalize_into(sycl::queue* q,const bf* x,const bf* nw,float eps,const bf* scale,const bf* shift,
                   int8_t* dst,float* xs,int m) try {
    if (!q || !x || !nw || !scale || !shift || !dst || !xs || m<=0 || m>65536) return -1;
    krea2::sycl_fused_rmsnorm_adaln_rht256_quant_t<bf,bf>(*q,x,nw,eps,scale,false,shift,false,dst,xs,m,6144);
    return 0;
} catch (...) {return -2;}
// Exact-size USM host storage owned by a Python tensor. Only for one in-order queue.
#include <sycl/sycl.hpp>
#include <atomic>
#include <memory>
#include <cstdint>
namespace {
std::atomic<int> live{0};
struct Storage {
    sycl::queue q;
    std::int8_t* raw;
    Storage(const sycl::queue& stream, size_t nbytes)
        : q(stream), raw(sycl::aligned_alloc_host<std::int8_t>(4096, nbytes, q)) {}
    ~Storage() noexcept {
        if(!raw)return;
        try { q.wait(); sycl::free(raw, q); } catch(...) {}
    }
};
}
extern "C" __declspec(dllexport) int host_count(){return live.load();}
extern "C" __declspec(dllexport)
int host_valid(sycl::queue* q,const void* ptr) try {
    return q && ptr && sycl::get_pointer_type(ptr,q->get_context())==sycl::usm::alloc::host;
} catch (...) {return 0;}
extern "C" __declspec(dllexport)
void* host_alloc(sycl::queue* q, size_t nbytes, void** data) try {
    if (!q || !data || !nbytes || nbytes>(512ull<<20) || !q->get_device().has(sycl::aspect::usm_host_allocations))
        return nullptr;
    std::unique_ptr<Storage> mem(new Storage(*q,nbytes));
    if(!host_valid(q,mem->raw))return nullptr;
    *data=mem->raw;
    ++live;
    return mem.release();
} catch(...) {return nullptr;}
extern "C" __declspec(dllexport) void host_release(void* handle){
    if (handle){delete static_cast<Storage*>(handle); --live;}
}

// A 6144 x 16384 INT8 tensor in checkpoint order. Caller checks both extents.
extern "C" __declspec(dllexport)
int transpose_host(sycl::queue* q, const int8_t* src, int8_t* dst) try {
    if (!q || !src || !dst || src==dst || !host_valid(q,src)) return -1;
    auto mode=sycl::get_pointer_type(dst,q->get_context());
    if (mode!=sycl::usm::alloc::device && mode!=sycl::usm::alloc::host)return -2;
    krea2::sycl_transpose_2d_i8(*q,src,dst,6144,16384);
    return 0;
} catch (...) {return -3;}

// 64 extra zeros per K row avoid the power-of-two pitch of the MLP down operand.
// Read pinned checkpoint data once, directly into the packed host/device matrix.
extern "C" __declspec(dllexport)
int pack_down64(sycl::queue* q,const int8_t* src,int8_t* dst) try {
    if(!q || !src || !dst || src==dst || !host_valid(q,src) ||
       (reinterpret_cast<uintptr_t>(src)&15) || (reinterpret_cast<uintptr_t>(dst)&15)) return -1;
    auto mode=sycl::get_pointer_type(dst,q->get_context());
    if (mode!=sycl::usm::alloc::device && mode!=sycl::usm::alloc::host) return -2;
    using line=sycl::vec<int8_t,16>;
    const auto* a=reinterpret_cast<const line*>(src);
    auto* b=reinterpret_cast<line*>(dst);
    q->parallel_for(sycl::nd_range<1>(6144*256,256), [=](sycl::nd_item<1> it) {
        const int row=it.get_group(0), x=it.get_local_id(0);
        #pragma unroll
        for(int i=0;i<4;i++) b[row*1028+x+i*256]=a[row*1024+x+i*256];
        if(x<4) b[row*1028+x+1024]=line(0);
    });
    return 0;
} catch(...) {return -3;}
