// One memory pass for the gate + RHT256 + rowwise INT8, plus optional
// rounded BF16 adapter input. Consumes [M,2*K] GU or BHM attention.
// Output bytes and scales must match the v7 kernels before enabling.
#include <sycl/sycl.hpp>
#include <cstdint>
namespace {
using bf = sycl::ext::oneapi::bfloat16;
inline void rht(float &a, float &b, float &c, float &d) {
    float s=a+b+c+d, t=s-2*d, u=s-2*c;
    d=s-2*a; c=s-2*b; a=t; b=u;
}
inline int8_t quant(float x) {
    auto r=x>=0 ? sycl::floor(x+0.5f) : sycl::ceil(x-0.5f);
    return int8_t(sycl::clamp(r,-127.f,127.f));
}
template<int K, int WG, bool Dual>
void launch(sycl::queue& q, const bf* gate, const bf* value, const bf* lut,
            bf* mid, int8_t* xq, float* scales, int M, int sg, int sv, int sh) {
    constexpr int P=WG/64, R=K/(4*WG);
    static_assert(R*WG*4==K);
    q.submit([&](sycl::handler& handler) {
        sycl::local_accessor<float,1> scratch(sycl::range<1>(2*P*256),handler);
        handler.parallel_for(sycl::nd_range<1>(size_t(M)*WG,WG),[=](sycl::nd_item<1> it){
            const int row=it.get_group(0), lid=it.get_local_id(0);
            const auto group=it.get_group();
            const int t=lid%64, panel=lid/64;
            const int a1=((t>>2)<<4)+(t&3);
            const int a2=((t>>4)<<6)+(t&15);
            const int col=panel*256+t*4;
            float data[R][4];
            float local_a=0;
            #pragma unroll
            for(int i=0;i<R;i++) {
                int base=col + i*WG*4;
                int off=row*sv+base;
                if constexpr(K==6144) off=row*sv+(base>>7)*sh+(base&127);
                auto g=*reinterpret_cast<const sycl::vec<uint16_t,4>*>(gate+row*sg+base);
                auto v=*reinterpret_cast<const sycl::vec<uint16_t,4>*>(value+off);
                float b[4];
                sycl::vec<uint16_t,4> rounded;
                #pragma unroll
                for(int j=0;j<4;j++) {
                    float p=sycl::bit_cast<float>(uint32_t(g[j])<<16);
                    float u=sycl::bit_cast<float>(uint32_t(v[j])<<16);
                    float sig=1.0f/(1.0f+sycl::native::exp(-p));
                    b[j]=((K==6144)?sig:p*sig)*u;
                    if constexpr(Dual) {
                        bf m=float(lut[uint16_t(g[j])])*u;
                        rounded[j]=sycl::bit_cast<uint16_t>(m);
                    }
                }
                if constexpr(Dual) *reinterpret_cast<sycl::vec<uint16_t,4>*>(mid+row*K+base)=rounded;
                const int s=((i&1)*P+panel)*256;
                rht(b[0],b[1],b[2],b[3]);
                #pragma unroll
                for(int j=0;j<4;j++) scratch[s+t*4+j]=b[j];
                sycl::group_barrier(group);
                #pragma unroll
                for(int j=0;j<4;j++) b[j]=scratch[s+a1+j*4];
                rht(b[0],b[1],b[2],b[3]);
                #pragma unroll
                for(int j=0;j<4;j++) scratch[s+a1+j*4]=b[j];
                sycl::group_barrier(group);
                #pragma unroll
                for(int j=0;j<4;j++) b[j]=scratch[s+a2+j*16];
                rht(b[0],b[1],b[2],b[3]);
                #pragma unroll
                for(int j=0;j<4;j++) scratch[s+a2+j*16]=b[j];
                sycl::group_barrier(group);
                #pragma unroll
                for(int j=0;j<4;j++) b[j]=scratch[s+t+j*64];
                rht(b[0],b[1],b[2],b[3]);
                #pragma unroll
                for(int j=0;j<4;j++) {
                    data[i][j]=b[j]*(1.f/16.f);
                    local_a=sycl::fmax(local_a,sycl::fabs(data[i][j]));
                }
            }
            float scale=sycl::fmax(sycl::reduce_over_group(group,local_a,sycl::maximum<float>{})/127.f,1.e-12f);
            if(!lid)scales[row]=scale;
            // For MLP only, reuse the otherwise unused head stride for the padded output.
            const int pitch=K==16384 ? K+sh : K;
            if constexpr(K==16384) {
                if(lid<sh) xq[row*pitch+K+lid]=0;
            }
            float inv=1.f/scale;
            #pragma unroll
            for(int i=0;i<R;i++) {
                #pragma unroll
                for(int j=0;j<4;j++) xq[row*pitch + i*WG*4 + panel*256 + t + j*64]=quant(data[i][j]*inv);
            }
        });
    });
}
template<int K, int WG>
void dispatch(sycl::queue& q, const bf* g,const bf* v,const bf* lut,bf* mid,
              int8_t* xq,float* s,int m,int sg,int sv,int sh){
    if(mid) launch<K,WG,true>(q,g,v,lut,mid,xq,s,m,sg,sv,sh);
    else launch<K,WG,false>(q,g,v,lut,nullptr,xq,s,m,sg,sv,sh);
}
}
extern "C" __declspec(dllexport) int post(sycl::queue* q, const bf* g,const bf* v,const bf* lut,
        bf* mid,int8_t* xq,float* s,int m,int k,int sg,int sv,int sh,int wg) {
    try {
        if(k==6144) {
            if(wg==256) dispatch<6144,256>(*q,g,v,lut,mid,xq,s,m,sg,sv,sh);
            else if(wg==512) dispatch<6144,512>(*q,g,v,lut,mid,xq,s,m,sg,sv,sh);
            else return -2;
        } else if(k==16384) {
            if(sh!=0 && sh!=64) return -4;
            if(wg==256) dispatch<16384,256>(*q,g,v,lut,mid,xq,s,m,sg,sv,sh);
            else if(wg==512) dispatch<16384,512>(*q,g,v,lut,mid,xq,s,m,sg,sv,sh);
            else if(wg==1024) dispatch<16384,1024>(*q,g,v,lut,mid,xq,s,m,sg,sv,sh);
            else return -2;
        } else return -3;
        return 0;
    } catch(...){ return -1; }
}

