// In-place BF16 LoRA residual, using the same strided output as packed QKVG and gate_up.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <cstdint>
namespace es = sycl::ext::intel::esimd;
using bf=sycl::ext::oneapi::bfloat16;
using u16=uint16_t;
using u32=uint32_t;
template<int R,int T,int C>
void add(sycl::queue& q,const u16* x,const u32* b,u16* y,int m,int n,int r,int sx,int sy){
    int groups=(m+T*8-1)/(T*8);
    q.parallel_for(sycl::range<1>(size_t(groups)*(n/(C*16))),[=](sycl::id<1> it) SYCL_ESIMD_KERNEL{
        int row=(it[0]/(n/(C*16)))*T*8, col=(it[0]%(n/(C*16)))*C*16;
        es::simd<float,128> acc[T][C];
        #pragma unroll
        for(int i=0;i<T;i++)
            #pragma unroll
            for(int j=0;j<C;j++)acc[i][j]=0.0f;
        #pragma unroll
        for(int k=0;k<(R?R:r);k+=16){
            es::simd<bf,128> aa[T];
            #pragma unroll
            for(int i=0;i<T;i++){
                auto a=es::load_2d<u16,16,8>(x,2*r-1,m-1,2*sx-1,k,row+i*8);
                aa[i]=a.bit_cast_view<bf>();
            }
            #pragma unroll
            for(int j=0;j<C;j++){
                auto bv=es::load_2d<u32,8,16,1,true,false>(b,2*r-1,n-1,2*r-1,k/2,col+j*16);
                es::simd<bf,256> bb=bv.bit_cast_view<bf>();
                #pragma unroll
                for(int i=0;i<T;i++)acc[i][j]=es::xmx::dpas<8,8,float>(acc[i][j],bb,aa[i]);
            }
        }
        #pragma unroll
        for(int i=0;i<T;i++){
            #pragma unroll
            for(int j=0;j<C;j++){
                auto raw=es::load_2d<u16,16,8>(y,2*n-1,m-1,2*sy-1,col+j*16,row+i*8);
                es::simd<bf,128> by=raw.bit_cast_view<bf>();
                es::simd<float,128> fy=by;
                es::simd<bf,128> out=fy+acc[i][j];
                es::simd<u16,128> bits=out.bit_cast_view<u16>();
                es::store_2d<u16,16,8>(y,2*n-1,m-1,2*sy-1,col+j*16,row+i*8,bits);
            }
        }
    });
}
extern "C" __declspec(dllexport) int rankb(sycl::queue* q,const u16* x,const u32* b,u16* y,
        int m,int n,int r,int sx,int sy,int tile) try{
    if(!q||!x||!b||!y||m<=0||n<=0||r<=0||r%16||r>144||sx<r||sy<n||n%64)return -1;
    #define RUN(T,C) if(tile==10*T+C){ if(r==32)add<32,T,C>(*q,x,b,y,m,n,r,sx,sy); \
             else add<0,T,C>(*q,x,b,y,m,n,r,sx,sy);return 0;}
    RUN(1,2) RUN(2,2) RUN(2,4) RUN(4,2)
    #undef RUN
    return -2;
}catch(...){return -3;}

