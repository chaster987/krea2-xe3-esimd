"""Check v7 parity and measure balanced ABBA on real nonconstant memory."""
import ctypes as ct
import os, sys, time, statistics
from pathlib import Path
sys.path.insert(0, os.environ.get('STUDIO_ENGINE',r'D:\Krea-XPU-Studio\engine05'))
import torch
from krea2_intel_xpu import fusion, query_host_memory
from krea2_intel_xpu.sycl_ext import load_sycl_ext
if not torch.xpu.is_available() or torch.xpu.mem_get_info()[0]<20*2**30:raise RuntimeError("XPU preflight")
print(query_host_memory().summary())
torch.manual_seed(819)
ext=load_sycl_ext()
dll=ct.CDLL(str(Path(sys.argv[1]).resolve()))
ptr=ct.c_void_p
dll.post.argtypes=[ptr]*7+[ct.c_int]*6
dev='xpu'
dt=torch.bfloat16
vals=torch.arange(65536,dtype=torch.int32).short().view(dt).to(dev)
lut={6144:fusion.fused(1,vals.view(1,-1),torch.ones((1,65536),dtype=dt,device=dev)).flatten(),16384:torch.nn.functional.silu(vals)}
def post(g,v,dual,wg):
    K=g.shape[-1];M=g.numel()//K
    b=torch.empty(g.shape,dtype=dt,device=dev) if dual else None
    y=torch.empty(M,K,dtype=torch.int8,device=dev)
    s=torch.empty(M,dtype=torch.float32,device=dev)
    rc=dll.post(torch.xpu.current_stream().sycl_queue, g.data_ptr(),v.data_ptr(),lut[K].data_ptr(),b.data_ptr() if dual else None,y.data_ptr(),s.data_ptr(),M,K,g.stride(-2),v.stride(-2),v.stride(1) if K==6144 else 0,wg)
    if rc:raise RuntimeError(rc)
    return y,s,b
def benchmark(f):
    torch.xpu.synchronize()
    t=time.perf_counter()
    for _ in range(5):out=f()
    torch.xpu.synchronize()
    return (time.perf_counter()-t)*200
for M,K in [(3072,16384),(6389,6144)]:
    if K==6144:
        g=torch.randn(1,M,15360,device=dev,dtype=dt)[:,:,-K:]
        v=torch.randn(1,48,M,128,device=dev,dtype=dt)
    else:
        g,v=torch.randn(M,2*K,device=dev,dtype=dt).chunk(2,dim=1)
    def ref():
        if K==6144:
            q,s=ext.sigmoid_gate_bhm_rht256_quant(g,v)
            mid=fusion.gate_adapter(g,v) if dual else None
        else:
            q,s=ext.swiglu_rht256_quant(g,v)
            mid=fusion.fused(2,g,v) if dual else None
        return q,s,mid
    for dual in [True,False]:
        for wg in ([256,512] if K==6144 else [256,512,1024]):
            expected=ref()
            run=lambda:post(g,v,dual,wg)
            out=run()
            diff=[int((a!=b).sum()) for a,b in zip(expected,out) if a is not None]
            if any(diff):
                print(M,K,dual,wg,'mismatch',diff, 'max',[float((a.float()-b.float()).abs().max()) for a,b in zip(expected,out) if a is not None])
                raise AssertionError("The gate, scale or LoRA input changed")
            a=[];b=[]
            for _ in range(3):
                a.append(benchmark(ref));b.append(benchmark(run))
                b.append(benchmark(run));a.append(benchmark(ref))
            ma,mb=map(statistics.median,(a,b))
            print('K',K,'Dual',dual,'WG',wg,'delta',diff,'ref %.3f candidate %.3f ms %.2fx'%(ma,mb,ma/mb),flush=True)
