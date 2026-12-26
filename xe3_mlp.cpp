// Xe3 ptl-h experiment: signed A[M,K] @ B[N,K]^T, no GPU-side packing.
// 32x64 output register tile. A 4x4 group shares 128 rows x 256 columns.
// Strict test shapes only. The driver checks every output before timing.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <cstdint>

namespace es = sycl::ext::intel::esimd;
using i8 = int8_t;
using u32 = uint32_t;
template<int PREFETCH, bool BF>
void launch(sycl::queue& q, const i8* a,const i8* b,const float* xs,const float* ws,
            void* dst,int m,int n,int kdim,int stripe){
    constexpr int k=6144;
    auto ngrid=sycl::nd_range<1>(size_t(m/32)*(n/64),16);
    q.parallel_for(ngrid, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        int group=it.get_group(0), lid=it.get_local_id(0);
        int gn=(group / stripe) % (n/256);
        int gm=(group / (stripe*(n/256)))*stripe + group%stripe;
        int row=gm*128+(lid>>2)*32, col=gn*256+(lid&3)*64;
        es::simd<int,128> c[4][4];
        #pragma unroll
        for(int i=0;i<4;i++)
            #pragma unroll
            for(int j=0;j<4;j++) c[i][j]=0;
        #pragma unroll 2
        for(int t=0;t<k;t+=32){
            if constexpr(PREFETCH==4){
                // Cooperative lookahead. 2D out-of-bounds prefetch has no data result.
                auto props = es::properties{es::cache_hint_L1<es::cache_hint::uncached>,es::cache_hint_L2<es::cache_hint::cached>};
                es::prefetch_2d<i8,32,8>(a,k-1,m-1,k-1,t+PREFETCH*32,row+(lid&3)*8,props);
                es::prefetch_2d<i8,32,16>(b,k-1,n-1,k-1,t+PREFETCH*32,col+(lid>>2)*16,props);
            }
            es::simd<i8,256> aa[4];
            if constexpr (PREFETCH==0) {
                #pragma unroll
                for(int i=0;i<4;i++)
                    aa[i]=es::load_2d<i8,32,8>(a,k-1,m-1,k-1,t,row+8*i);
            } else {
                auto tile=es::load_2d<i8,32,32>(a,k-1,m-1,k-1,t,row);
                #pragma unroll
                for(int i=0;i<4;i++) aa[i]=tile.select<256,1>(i*256);
            }
            #pragma unroll
            for(int j=0;j<4;j++){
                auto words=es::load_2d<u32,8,16,1,true,false>(
                    reinterpret_cast<const u32*>(b),k-1,n-1,k-1,t/4,col+16*j);
                es::simd<i8,512> bb=words.bit_cast_view<i8>();
                #pragma unroll
                for(int i=0;i<4;i++) c[i][j]=es::xmx::dpas<8,8,int>(c[i][j],bb,aa[i]);
            }
        }
        #pragma unroll
        for(int i=0;i<4;i++){
            #pragma unroll
            for(int j=0;j<4;j++){
                if constexpr(!BF)
                    es::store_2d<int,16,8>(static_cast<int*>(dst),4*n-1,m-1,4*n-1,col+16*j,row+8*i,c[i][j]);
                else {
                    es::simd<float,8> sx(xs+row+8*i);
                    es::simd<float,16> sw(ws+col+16*j);
                    es::simd<float,128> y=c[i][j];
                    #pragma unroll
                    for(int r=0;r<8;r++){
                        es::simd<float,16> v=y.select<16,1>(16*r);
                        y.select<16,1>(16*r)=v*sw*float(sx[r]);
                    }
                    using bf=sycl::ext::oneapi::bfloat16;
                    es::simd<bf,128> out=y;
                    es::simd<uint16_t,128> bits=out.bit_cast_view<uint16_t>();
                    es::store_2d<uint16_t,16,8>(static_cast<uint16_t*>(dst),2*n-1,m-1,2*n-1,col+16*j,row+8*i,bits);
                }
            }
        }
    });
}

extern "C" __declspec(dllexport)
int mm(sycl::queue* q,const i8* a,const i8* b,const float* xs,const float* ws,
       void* dst,int m,int n,int k,int stripe,int ahead,int mode) try {
    if(!q || !a || !b || !dst || m<=0 || n<=0 || k<=0 || m%128 || n%256 || k!=6144
       || stripe<1 || (m/128)%stripe || (mode && (!xs || !ws))) return -1;
    #define RUN(P) if(ahead==P){ if(mode)launch<P,true>(*q,a,b,xs,ws,dst,m,n,k,stripe); \
                    else launch<P,false>(*q,a,b,xs,ws,dst,m,n,k,stripe); return 0; }
    RUN(0) RUN(1) RUN(4)
    #undef RUN
    return -2;
} catch(...){return -3;}

