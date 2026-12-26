"""A/B correctness and performance for the dual-output normalizer."""
from pathlib import Path
import torch,ctypes as ct,sys,os,time,statistics
sys.path.insert(0, os.environ.get('STUDIO_ENGINE',r'D:\Krea-XPU-Studio\engine05'))
from krea2_intel_xpu import query_host_memory, fusion
from krea2_intel_xpu.sycl_ext import load_sycl_ext
assert torch.xpu.is_available()
free=torch.xpu.mem_get_info()[0]/2**30
mem=query_host_memory()
print('XPU GiB',round(free,2),mem.summary())
if free<20 or min(mem.avail_phys_gb,mem.commit_avail_gb)<5:raise RuntimeError('Preflight')
ext=load_sycl_ext()
lib=ct.CDLL(str(Path(sys.argv[1]).resolve()))
lib.norm.argtypes=[ct.c_void_p]*9+[ct.c_int]*3+[ct.c_float]
lib.norm.restype=ct.c_int
torch.manual_seed(819)
def bench(rows,dual):
    dev='xpu'
    def rf(*shape):
        return torch.randn(*shape,dtype=torch.float32,device=dev).bfloat16()
    x=rf(rows,6144)
    w,m,a=rf(6144),rf(6144),rf(6144)
    eps=1e-5
    x[0]=0
    x[1]*=63
    x[2]*=.0002
    def old():
        q,s=ext.rmsnorm_adaln_rht256_quant(x,w,eps,m,a)
        if not dual:return q,s
        return q,s,fusion.fused(0,torch.nn.functional.rms_norm(x,(6144,),w,eps),m,a)
    def new(wg):
        q=torch.empty_like(x,dtype=torch.int8)
        s=torch.empty(rows,dtype=torch.float32,device=dev)
        inv=torch.empty_like(s)
        mid=torch.empty_like(x) if dual else None
        rc=lib.norm(torch.xpu.current_stream().sycl_queue,*[t.data_ptr() if t is not None else 0 for t in (x,w,m,a,inv,mid,q,s)],rows,wg,6144,eps)
        if rc:raise RuntimeError(rc)
        return (q,s,mid) if dual else (q,s)
    ref=old()
    for wg in [256,512]:
        got=new(wg)
        print('M',rows,'dual',dual,'wg',wg,'different, max delta',[(int((r!=g).sum()),float((r.float()-g.float()).abs().max())) for r,g in zip(ref,got)])
    if rows<256:return
    times={k:[] for k in ('old','new256','new512')}
    ops={'old':old,'new256':lambda:new(256),'new512':lambda:new(512)}
    sync=torch.xpu.synchronize
    for rep in range(4):
        for name in list(ops)+list(reversed(ops)):
            f=ops[name];sync();t=time.perf_counter()
            for i in range(5):r=f()
            sync()
            times[name].append((time.perf_counter()-t)*200)
    print('times ms',[(k,round(statistics.median(v),3)) for k,v in times.items()])
for n in [9,3072,6389]:
    for dual in [False,True]: bench(n,dual)
