// Xe3 BF16 channels-last VAE. Keep the two BF16 rounding points and the native vector norm.
#include <sycl/sycl.hpp>
#include <cstdint>
#include <sycl/ext/intel/math/imf_rounding_math.hpp>
using bf = sycl::ext::oneapi::bfloat16;
template<int C>
void run(sycl::queue& q, const bf* x, const bf* scale, const float* norm, const bf* table, bf* dst, int m) {
    q.parallel_for(sycl::range<1>(size_t(m)*C/4),[=](sycl::id<1> ix) {
        const unsigned idx=ix[0], j=idx*4;
        const float raw=norm[idx/(C/4)];
        const float length=raw<1.e-12f?1.e-12f:raw;
        const float inv=sycl::native::recip(length);
        #pragma unroll
        for (int t=0;t<4;t++){
            const float xf=float(x[j+t]);
            const float approx=xf*inv;
            const float quotient=sycl::fma(sycl::fma(-length,approx,xf),inv,approx);
            // Correct the reciprocal once. Near a BF16 rounding boundary use the
            // same round-to-nearest FP32 divide as the XPU reference.
            const unsigned low=sycl::bit_cast<uint32_t>(quotient)&65535u;
            const bool fence=low>=0x7ffc && low<=0x8004;
            const bf value=(fence||!sycl::isfinite(length)||(sycl::fabs(quotient)<1e-35f&&xf!=0.0f)) ?
                sycl::ext::intel::math::fdiv_rn(xf,length) : quotient;
            const bf scaled=float(value)*float(scale[j%C+t]);
            dst[j+t]=table?table[sycl::bit_cast<uint16_t>(scaled)]:scaled;
        }
    });
}
extern "C" __declspec(dllexport)
int vae(sycl::queue* q, const bf* x, const bf* scale, const float* norm, const bf* table,
        bf* out, int m, int c, int mode) try {
    if(!q||!x||!scale||!out||!norm||m<1||m>0x7fffffff/384||mode!=6)return -1;
    switch(c){
        case 96: run<96>(*q,x,scale,norm,table,out,m);break;
        case 192: run<192>(*q,x,scale,norm,table,out,m);break;
        case 384: run<384>(*q,x,scale,norm,table,out,m);break;
        default: return -2;
    }
    return 0;
} catch(...){return -3;}
