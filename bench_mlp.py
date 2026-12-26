"""Correctness and balanced timing for xe3_mlp.cpp on a real Krea MLP tile shape."""
import ctypes as ct
from pathlib import Path
import sys, os, time, statistics as stats
import torch

sys.path.insert(0, os.environ.get('STUDIO_ENGINE',r'D:\Krea-XPU-Studio\engine05'))
from krea2_intel_xpu import query_host_memory
from krea2_intel_xpu.sycl_ext import load_sycl_ext

assert torch.xpu.is_available()
free=torch.xpu.mem_get_info()[0]/2**30
mem=query_host_memory()
print('XPU GiB',round(free,2),mem.summary())
if free<20 or min(mem.avail_phys_gb,mem.commit_avail_gb)<6:
    raise RuntimeError('Preflight')
dll=ct.CDLL(str(Path(sys.argv[1]).resolve()))
dll.mm.argtypes=[ct.c_void_p]*6+[ct.c_int]*6
dll.mm.restype=ct.c_int
ext=load_sycl_ext()
def run(m,n,k,bench=False):
    print('shape',m,n,k)
    torch.manual_seed(819)
    a,b=[torch.randint(-127,128,(d,k),dtype=torch.int8,device='xpu') for d in (m,n)]
    xs,ws=[torch.rand(d,device='xpu')*.01+.001 for d in (m,n)]
    def dnn():return ext.onednn_w8a8_gemm(a,b,xs,ws,None,None,True,True)
    def custom(stripe=1,ahead=4,bf=1):
        y=torch.empty((m,n),device=a.device,dtype=torch.bfloat16 if bf else torch.int32)
        ret=dll.mm(torch.xpu.current_stream().sycl_queue,a.data_ptr(),b.data_ptr(),xs.data_ptr(),ws.data_ptr(),
                   y.data_ptr(),m,n,k,stripe,ahead,bf)
        if ret:raise RuntimeError(ret)
        return y
    ref=torch._int_mm(a,b.t())
    if not bench:
        assert torch.equal(ref.cpu(),a.cpu().int() @ b.cpu().int().t())
    else:
        for i,j in [(0,0),(28,16261),(m-16,n-32)]:
            assert torch.equal(ref[i:i+16,j:j+32].cpu(),a[i:i+16].cpu().int()@b[j:j+32].cpu().int().t())
    gold=dnn()
    loops=[1] if not bench else [4,6,8,12]
    ops={'dnn':dnn}
    for p in (0,1,4):
        for stripe in loops:
            if (m//128)%stripe:continue
            v=custom(stripe,p,0)
            if not torch.equal(ref,v):
                print('int32',ref[0,:8],v[0,:8],(v-ref).abs().max())
                raise AssertionError('DPAS mismatch')
            f=custom(stripe,p)
            if stripe==loops[0]:
                print('prefetch',p,'integer OK, BF16 unequal to oneDNN',int((f!=gold).sum()),'of',f.numel(),'max',float((f-gold).abs().max()))
            if not torch.equal(f,gold):raise ValueError('BF16 epilogue differs from oneDNN')
            # Compare separate epilogue arithmetic vs PyTorch and oneDNN.
            if not bench:assert torch.equal(f,(v.float()*ws[None,:]*xs[:,None]).bfloat16())
            ops[f'p{p}s{stripe}']=lambda g=stripe,h=p:custom(g,h)
    if not bench:return
    del ref,v,f,gold
    times={k:[] for k in ops}
    for f in ops.values():f()
    sync=torch.xpu.synchronize
    sync()
    for it in range(3):
        for name in list(ops)+list(reversed(ops)):
            fn=ops[name]
            sync()
            start=time.perf_counter()
            for i in range(2):z=fn()
            sync()
            times[name].append((time.perf_counter()-start)*500)
    for name,ts in times.items():
        med=stats.median(ts)
        print(name,'ms',round(med,3),'TOPS',round(2*m*n*k/med/1e9,3),'range',round(min(ts),3),round(max(ts),3))
run(128,256,6144)
run(3072,32768,6144,True)
