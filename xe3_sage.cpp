// Xe3 per-block SageAttention research. D=128, B=1, group-query ratio 4.
// Q and K int8, V fp16 as in the existing Triton attention, BF16 output.
// Quantization and block-0 outlier handling remain outside this microkernel.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <cstdint>
#include <functional>
namespace es=sycl::ext::intel::esimd;
using i8=int8_t;
using h16=sycl::half;
using bf=sycl::ext::oneapi::bfloat16;
using u16=uint16_t;
using u32=uint32_t;
template<int T,bool SKIP=false>
void attention(sycl::queue &queue, const i8* q,const i8* k,const u16* v,
               const float* qs,const float* ks,u16* out,int m,int heads,float scale){
    constexpr int BS=8*T, WG=64/BS;
    int qm=(m+63)/64, kn=(m+31)/32;
    queue.parallel_for(sycl::nd_range<1>(size_t(heads*qm*WG),WG),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        int g=it.get_group(0), head=g/qm, hkv=head/4;
        int row=(g%qm)*64+it.get_local_id(0)*BS;
        if(row>=m)return;
        const i8* Q=q+head*m*128;
        const u32* K=reinterpret_cast<const u32*>(k+hkv*m*128);
        const u16* V=v+hkv*m*128;
        u16* O=out+head*m*128;
        float qscale=qs[g]*scale;
        es::simd<i8,256> qa[T][4];
        es::simd<float,128> acc[T][8];
        es::simd<float,8> maxv[T],den[T];
        #pragma unroll
        for(int r=0;r<T;r++) {
            #pragma unroll
            for(int i=0;i<4;i++)
                qa[r][i]=es::load_2d<i8,32,8>(Q,127,m-1,127,32*i,row+8*r);
            #pragma unroll
            for(int i=0;i<8;i++)acc[r][i]=0.f;
            maxv[r]=-1e9f;
            den[r]=0.f;
        }
        #pragma unroll 1
        for(int z=0;z<kn;z++){
            const int base=z*32;
            float factor=qscale*ks[hkv*kn+z];
            es::simd<float,128> score[T][2];
            #pragma unroll
            for(int j=0;j<2;j++) {
                es::simd<int,128> dot[T];
                #pragma unroll
                for(int r=0;r<T;r++)dot[r]=0;
                #pragma unroll
                for(int i=0;i<4;i++){
                    auto words=es::load_2d<u32,8,16,1,true,false>(K,127,m-1,127,i*8,base+j*16);
                    es::simd<i8,512> kval=words.bit_cast_view<i8>();
                    #pragma unroll
                    for(int r=0;r<T;r++)
                        dot[r]=es::xmx::dpas<8,8,int>(dot[r],kval,qa[r][i]);
                }
                #pragma unroll
                for(int r=0;r<T;r++) {
                    es::simd<float,128> d=dot[r];
                    score[r][j]=d*factor;
                }
            }
            es::simd<h16,128> p[T][2];
            es::simd<float,8> alpha[T];
            #pragma unroll
            for(int r=0;r<T;r++){
                es::simd<float,8> hi, sums;
                #pragma unroll
                for(int i=0;i<8;i++){
                    es::simd<float,32> s;
                    s.select<16,1>(0)=score[r][0].template select<16,1>(16*i);
                    s.select<16,1>(16)=score[r][1].template select<16,1>(16*i);
                    if(base+32>m){
                        es::simd<int,32> idx(base,1);
                        s.merge(-1.e9f,idx>=m);
                    }
                    const float prev=maxv[r][i];
                    float mx=es::hmax<float>(s);
                    mx=mx>prev?mx:prev;
                    auto prob=es::exp2(s-mx);
                    hi[i]=mx;
                    sums[i]=es::reduce<float>(prob,std::plus<>{});
                    es::simd<h16,32> hp=prob;
                    p[r][0].template select<16,1>(16*i)=hp.select<16,1>(0);
                    p[r][1].template select<16,1>(16*i)=hp.select<16,1>(16);
                }
                alpha[r]=es::exp2(maxv[r]-hi);
                den[r]=den[r]*alpha[r]+sums;
                maxv[r]=hi;
                if(!SKIP || (alpha[r]!=1.f).any()){
                    #pragma unroll
                    for(int i=0;i<8;i++)
                        #pragma unroll
                        for(int j=0;j<8;j++)acc[r][i].template select<16,1>(16*j)*=float(alpha[r][j]);
                }
            }
            #pragma unroll
            for(int i=0;i<8;i++){
                #pragma unroll
                for(int j=0;j<2;j++){
                    auto vv=es::load_2d<u16,16,16,1,false,true>(V,255,m-1,255,i*16,base+j*16);
                    es::simd<h16,256> val=vv.bit_cast_view<h16>();
                    #pragma unroll
                    for(int r=0;r<T;r++)acc[r][i]=es::xmx::dpas<8,8,float>(acc[r][i],val,p[r][j]);
                }
            }
        }
        #pragma unroll
        for(int r=0;r<T;r++) {
            auto inverse=es::inv(den[r]);
            #pragma unroll
            for(int i=0;i<8;i++){
                #pragma unroll
                for(int j=0;j<8;j++)acc[r][i].template select<16,1>(16*j)*=float(inverse[j]);
                es::simd<bf,128> z=acc[r][i];
                es::simd<u16,128> bits=z.bit_cast_view<u16>();
                es::store_2d<u16,16,8>(O,255,m-1,255,i*16,row+8*r,bits);
            }
        }
    });
}

extern "C" __declspec(dllexport)
int attn(sycl::queue* queue,const i8* q,const i8* k,const u16* v,
         const float* qs,const float* ks,u16* out,int m,int heads,int tile,float scale) try{
    if(!queue||!q||!k||!v||!qs||!ks||!out||m<1||m>16384||heads<4||heads>48||heads%4)return -1;
    if(tile==8)attention<1>(*queue,q,k,v,qs,ks,out,m,heads,scale);
    else if(tile==16)attention<2>(*queue,q,k,v,qs,ks,out,m,heads,scale);
    else if(tile==116)attention<2,true>(*queue,q,k,v,qs,ks,out,m,heads,scale);
    else return -2;
    return 0;
}catch(...){return -3;}

