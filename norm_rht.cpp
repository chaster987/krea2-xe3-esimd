// Xe3 dual-output RMSNorm and AdaLN for Krea [M,6144].
// Preserve v7's reduction order, then transform each group of 256 once.
// Optional BF16 LoRA result is tested separately from the quantized branch.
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

void inv_rms(sycl::queue& q, const bf* x,float* inv,int m,int dim,float eps){
    q.parallel_for(sycl::nd_range<1>(size_t(m)*64,64),[=](sycl::nd_item<1> it){
        const int row=it.get_group(0),t=it.get_local_id(0);
        float acc=0.f;
        for(int i=0;i<dim/256;i++){
            const bf* p=x+row*dim+i*256+t*4;
            float a=p[0],b=p[1],c=p[2],d=p[3];
            acc+=a*a+b*b+c*c+d*d;
        }
        float sq=sycl::reduce_over_group(it.get_group(),acc,sycl::plus<float>{});
        if(!t)inv[row]=sycl::rsqrt(sq/float(dim)+eps);
    });
}

template<int WG,bool Dual>
void launch(sycl::queue& q, const bf* x,const bf* weight,const bf* mul,const bf* add,
            const float* inv_r, bf* mid,int8_t* xq,float* scales,int M) {
    constexpr int K=6144;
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

                auto xv=*reinterpret_cast<const sycl::vec<uint16_t,4>*>(x+row*K+base);
                auto ww=*reinterpret_cast<const sycl::vec<uint16_t,4>*>(weight+base);
                auto mm=*reinterpret_cast<const sycl::vec<uint16_t,4>*>(mul+base);
                auto ss=*reinterpret_cast<const sycl::vec<uint16_t,4>*>(add+base);
                float b[4];
                sycl::vec<uint16_t,4> rounded;
                #pragma unroll
                for(int j=0;j<4;j++) {
                    float val=sycl::bit_cast<float>(uint32_t(xv[j])<<16);
                    float w=sycl::bit_cast<float>(uint32_t(ww[j])<<16);
                    float m=sycl::bit_cast<float>(uint32_t(mm[j])<<16);
                    float a=sycl::bit_cast<float>(uint32_t(ss[j])<<16);
                    float norm=val*inv_r[row]*w;
                    b[j]=norm*m+a;
                    if constexpr(Dual){
                        bf t0=norm;
                        bf t1=float(t0)*m;
                        bf t2=float(t1)+a;
                        rounded[j]=sycl::bit_cast<uint16_t>(t2);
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
            float inv=1.f/scale;
            #pragma unroll
            for(int i=0;i<R;i++) {
                #pragma unroll
                for(int j=0;j<4;j++) xq[row*K + i*WG*4 + panel*256 + t + j*64]=quant(data[i][j]*inv);
            }
        });
    });
}

}
extern "C" __declspec(dllexport) int norm(sycl::queue* q,const bf* x,const bf* w,const bf* m,
        const bf* a,float* inv,bf* mid,int8_t* xq,float* scales,int rows,int wg,int dim,float eps) try {
    if(dim!=6144 || !q || !x || !w || !m || !a || !inv || !xq || !scales || rows<=0) return -1;
    inv_rms(*q,x,inv,rows,dim,eps);
    #define RUN(T) if(wg==T){ if(mid)launch<T,true>(*q,x,w,m,a,inv,mid,xq,scales,rows); \
            else launch<T,false>(*q,x,w,m,a,inv,nullptr,xq,scales,rows);return 0; }
    RUN(256) RUN(512)
    #undef RUN
    return -2;
} catch(...) {return -3;}

