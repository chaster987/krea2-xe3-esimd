// Standalone Xe3 probe. Measures register DPAS with random, recycled operands,
// and a separate DRAM copy. These are not Krea end-to-end or GEMM timings.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace es = sycl::ext::intel::esimd;
using i8 = std::int8_t;
using namespace sycl::info::event_profiling;
static double ms(sycl::event e) {
    e.wait_and_throw();
    return (e.get_profiling_info<command_end>() - e.get_profiling_info<command_start>()) * 1e-6;
}
static void report(const char* name, double work, std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    const double med = (samples[5]+samples[6])/2;
    std::cout << name << " median_ms=" << med << " median_rate=" << work / med
              << " best_rate=" << work / samples.front()
              << " worst_rate=" << work / samples.back() << "\n";
}
constexpr int W=256, H=16384;
constexpr int Threads = 12288, Reps = 512;
template<int Chains>
sycl::event dot(sycl::queue& q, const i8* A, const i8* B, int* C) {
    return q.parallel_for(sycl::range<1>(Threads), [=](sycl::id<1> tid) SYCL_ESIMD_KERNEL {
        int t=tid[0];
        // 8x32, 32x16 per DPAS. Distinct matrices for each chain.
        es::simd<i8,256> a[Chains];
        es::simd<i8,512> b[2];
        es::simd<int,128> c[Chains];
        int row_a=(t*8) & (H-1), row_b=(t*32) & (H-1);
        #pragma unroll
        for(int i=0;i<Chains;i++){
            a[i]=es::load_2d<i8,32,8>(A,W-1,H-1,W-1,i*32,row_a);
            c[i]=0;
        }
        #pragma unroll
        for(int i=0;i<2;i++){
            b[i]=es::load_2d<i8,16,32,1,false,true>(B,W-1,H-1,W-1,i*16,row_b);
        }
        #pragma unroll 4
        for(int k=0;k<Reps;k++){
            #pragma unroll
            for(int i=0;i<Chains;i++) c[i]=es::xmx::dpas<8,8,int>(c[i],b[i%2],a[i]);
        }
        #pragma unroll
        for(int i=0;i<Chains;i++) c[i].copy_to(C+(t*Chains+i)*128);
    });
}

template<int Chains>
void verify(sycl::queue& q,const std::vector<i8>& a,const std::vector<i8>& b,int *c) {
    std::array<int,Chains*128> got;
    for(int t: {0,1,19,2431,Threads-1}) {
        q.memcpy(got.data(),c+t*Chains*128,sizeof(got)).wait_and_throw();
        for(int i=0;i<Chains;i++) for(int r=0;r<8;r++) for(int n=0;n<16;n++) {
            int v=0;
            for(int k=0;k<32;k++)
                v+=int(a[((t*8)%H+r)*W + 32*i+k])*int(b[((t*32)%H+k)*W+(i%2)*16+n]);
            if(got[i*128+r*16+n]!=v*Reps) throw std::runtime_error("dpas CPU reference mismatch");
        }
    }
}

int main() try {
    sycl::queue q(sycl::gpu_selector_v, {sycl::property::queue::in_order{},
                                        sycl::property::queue::enable_profiling{}});
    std::cout << q.get_device().get_info<sycl::info::device::name>() << " driver="
              << q.get_device().get_info<sycl::info::device::driver_version>() << "\n";
    constexpr int N=128*1024*1024;
    std::mt19937 rng(819);
    std::vector<i8> h(N), b(W*H);
    for(auto &v:h) v=i8(rng() & 255);
    for(auto &v:b) v=i8(rng() & 255);
    auto a=sycl::malloc_device<i8>(N,q);
    auto d=sycl::malloc_device<i8>(N,q);
    auto db=sycl::malloc_device<i8>(W*H,q);
    auto c=sycl::malloc_device<int>(Threads*8*128,q);
    if(!a || !d || !db || !c) throw std::bad_alloc();
    q.memcpy(a,h.data(),N);q.memcpy(db,b.data(),b.size()).wait_and_throw();
    ms(dot<4>(q,a,db,c)); verify<4>(q,h,b,c);
    ms(dot<8>(q,a,db,c)); verify<8>(q,h,b,c);
    std::vector<double> t4,t8,cp;
    for(int loop=0;loop<6;loop++){
        t4.push_back(ms(dot<4>(q,a,db,c)));t8.push_back(ms(dot<8>(q,a,db,c)));
        t8.push_back(ms(dot<8>(q,a,db,c)));t4.push_back(ms(dot<4>(q,a,db,c)));
    }
    double work = double(Threads)*Reps*8*16*32*2/1e9;
    report("s8_4chains_TOPS",4*work,t4);report("s8_8chains_TOPS",8*work,t8);
    constexpr int pitch=8192, rows=N/pitch;
    for(int i=-2;i<12;i++){
        double dt = ms(q.parallel_for(sycl::range<1>(N/512),[=](sycl::id<1> tid) SYCL_ESIMD_KERNEL {
            unsigned x=(tid[0]%(pitch/64))*64, y=(tid[0]/(pitch/64))*8;
            auto v=es::load_2d<i8,64,8>(a,pitch-1,rows-1,pitch-1,x,y);
            es::store_2d<i8,64,8>(d,pitch-1,rows-1,pitch-1,x,y,v);
        }));
        if(i>=0)cp.push_back(dt);
    }
    std::vector<i8> host(N);q.memcpy(host.data(),d,N).wait_and_throw();
    if(host!=h) throw std::runtime_error("2D copy CPU reference mismatch");
    report("load_store_GBps",double(N)*2/1e6,cp);
    std::cout<<"PASS CPU dot samples and 128 MiB byte comparison\n";
    sycl::free(a,q); sycl::free(d,q); sycl::free(db,q); sycl::free(c,q);
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<"\n";return 1;
}

