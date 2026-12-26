"""Exact B390 adapter normalization and modulation. Compare every output bit."""
import os, sys, torch, statistics, time, ctypes as ct
from pathlib import Path
sys.path.insert(0,os.environ.get('STUDIO_ENGINE',r'D:\Krea-XPU-Studio\engine05'))
from krea2_intel_xpu import query_host_memory, fusion
assert torch.xpu.is_available() and torch.xpu.mem_get_info()[0]>=20*2**30
mem=query_host_memory()
assert min(mem.avail_phys_gb,mem.commit_avail_gb)>7.5
lib=ct.CDLL(str(Path(sys.argv[1]).resolve()))
fn=lib.rms_adapter
fn.argtypes=[ct.c_void_p]*6+[ct.c_int,ct.c_float,ct.c_void_p]
fn.restype=ct.c_int
torch.manual_seed(819)
def bench(m,eps,measure):
    def rand(n):
        return torch.randn(n,device='xpu',dtype=torch.float32).bfloat16()
    x=rand((m,6144))
    x[0]=0
    x[1]*=0.0002
    x[2]*=78
    x[3]=.03125
    w,scale,shift=[rand(6144) for _ in range(3)]
    def reference():
        return fusion.fused(0,torch.nn.functional.rms_norm(x,(6144,),w,eps),scale,shift)
    seen=torch.empty(m,device=x.device)
    def candidate():
        out=torch.empty_like(x)
        code=fn(torch.xpu.current_stream().sycl_queue,*[v.data_ptr() for v in (x,w,scale,shift,out)],m,eps,seen.data_ptr())
        assert not code,code
        return out
    ref=reference()
    out=candidate()
    diff=int((ref.view(torch.int16)!=out.view(torch.int16)).sum())
    print('rows',m,eps,'mismatches',diff,'of',ref.numel())
    _,r=torch.ops.aten._fused_rms_norm(x,[6144],w,eps)
    if diff or not torch.equal(r.flatten(),seen):
        raise AssertionError(f'BF16 or rstd differs, rstd mismatches {int((r.flatten()!=seen).sum())}')
    if not measure:return
    funcs=[reference,candidate]
    times=[[],[]]
    for key in [0,1,1,0]*4:
        torch.xpu.synchronize()
        start=time.perf_counter()
        for _ in range(5):funcs[key]()
        torch.xpu.synchronize()
        times[key].append((time.perf_counter()-start)*200)
    print('ms',m,[round(statistics.median(t),4) for t in times])
for eps in (1e-5,1e-6):
    for m in (256,272,513,1041,3072,3191,4096,6173,6263,6389,12407,16640):
        bench(m,eps,m in (3072,3191,6263,12407) and eps==1e-5)
print('PASS same BF16 branch')
