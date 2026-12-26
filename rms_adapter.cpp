// Arc B390 BF16 LoRA input. Reproduce the reduction order used by the XPU
// PyTorch build before applying the two existing modulation roundings.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/math/imf_rounding_math.hpp>
#include <cstdint>
namespace {
using bf=sycl::ext::oneapi::bfloat16;
using vec=sycl::vec<uint16_t,8>;
inline float decode(uint16_t x){
    return sycl::bit_cast<float>(uint32_t(x)<<16);
}
}
extern "C" __declspec(dllexport)
int rms_adapter(sycl::queue* q,const vec* input,const vec* weight,const vec* scale,
                const vec* shift,vec* out,int rows,float eps,float* rstd) try {
    constexpr int WG=128;
    if(!rstd || !q || !input || !weight || !scale || !shift || !out || rows<256 || rows>65536)return -1;
    q->parallel_for(sycl::nd_range<1>(size_t(rows)*WG,WG),[=](sycl::nd_item<1> it){
        const int m=it.get_group(0), j=it.get_local_id(0);
        vec x[6];
        float total=0.f;
        #pragma unroll
        for(int t=0;t<6;t++){
            x[t]=input[m*768+j+t*WG];
            #pragma unroll
            for(int i=0;i<8;i++){
                float v=decode(x[t][i]);
                total+=v*v;
            }
        }
        float sum=sycl::reduce_over_group(it.get_group(),total,sycl::plus<float>{});
        // A reciprocal multiply or a contracted multiply-add changes some rows.
        float inv=sycl::rsqrt(sycl::ext::intel::math::fdiv_rn(sum,6144.f)+eps);
        // Exposing the per-row result keeps the same reduction schedule as
        // aten._fused_rms_norm on this compiler. It is part of the parity test.
        if(!j)rstd[m]=inv;
        #pragma unroll
        for(int t=0;t<6;t++){
            const int col=j+t*WG;
            vec nw=weight[col], mul=scale[col], add=shift[col], y;
            #pragma unroll
            for(int i=0;i<8;i++){
                bf norm=decode(x[t][i])*inv*decode(nw[i]);
                bf mod=float(norm)*decode(mul[i]);
                bf val=float(mod)+decode(add[i]);
                y[i]=sycl::bit_cast<uint16_t>(val);
            }
            out[m*768+col]=y;
        }
    });
    return 0;
} catch(...){return -2;}
