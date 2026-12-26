"""Measure actual BF16 LoRA output projections with destination and source views."""
from pathlib import Path
import ctypes as ct
import sys, os, statistics, time
import torch
sys.path.insert(0,os.environ.get('STUDIO_ENGINE',r'D:\Krea-XPU-Studio\engine05'))
from krea2_intel_xpu import query_host_memory, adapter
assert torch.xpu.is_available()
mem=query_host_memory()
free=torch.xpu.mem_get_info()[0]/2**30
print('XPU GiB',round(free,2),mem.summary())
if free<20 or min(mem.avail_phys_gb,mem.commit_avail_gb)<5:raise RuntimeError('Preflight')
dll=ct.CDLL(str(Path(sys.argv[1]).resolve()))
dll.rankb.argtypes=[ct.c_void_p]*4+[ct.c_int]*6
dll.rankb.restype=ct.c_int
torch.manual_seed(819)
def rand(m,n):
    return torch.randn(m,n,device='xpu',dtype=torch.bfloat16)
sync=torch.xpu.synchronize
def measure(ops):
    ts={k:[] for k in ops}
    for f in ops.values():f()
    for it in range(4):
        for name in list(ops)+list(reversed(ops)):
            fn=ops[name]
            sync()
            start=time.perf_counter()
            for run in range(4): out=fn()
            sync()
            ts[name].append((time.perf_counter()-start)*250)
    return {k:round(statistics.median(v),4) for k,v in ts.items()}
def rank_b(m,n,r,parts,sy):
    x=rand(m,r*parts)[:,-r:]
    b=rand(n,r)*.0125
    base=rand(m,sy)
    buf=base.clone()
    y=buf[:,-n:]
    def eager():y.addmm_(x,b.t())
    def custom(tile):
        rc=dll.rankb(torch.xpu.current_stream().sycl_queue,x.data_ptr(),b.data_ptr(),y.data_ptr(),
                     m,n,r,x.stride(0),y.stride(0),tile)
        if rc:raise RuntimeError(rc)
    eager(); ref=y.clone()
    ops={'torch':eager}
    print('rank B',m,n,r,parts,sy)
    for tile in (12,22,24,42):
        buf.copy_(base)
        custom(tile)
        if n<sy: assert torch.equal(buf[:,:-n],base[:,:-n])
        mismatch=int((y!=ref).sum())
        if mismatch:
            print('delta',tile,mismatch,float((y-ref).abs().max()))
            print(ref[0,:4],y[0,:4])
            raise ValueError('DPAS mismatch')
        ops[str(tile)]=lambda t=tile:custom(t)
    dt=measure(ops)
    print(dt,'effectiveGBs',round(4*m*n/min(dt.values())/1e6,2))
for m,n,r,parts,sy in [(6389,6144,32,4,15360),(6389,1536,32,4,15360),(6389,6144,32,1,6144),
                         (3072,16384,32,2,32768),(3317,16384,64,2,32768),(3317,16384,96,2,32768),
                         (641,1536,16,4,15360),(641,1536,144,4,15360)]:
    rank_b(m,n,r,parts,sy)
for m,k,n in [(6389,6144,128),(6389,6144,32),(3072,6144,64),(3317,6144,64),(3072,16384,32),(3317,16384,32)]:
    x=rand(m,k);a=rand(n,k)
    print('rank A',m,k,n,measure({'stable':lambda:adapter.project(x,a),'linear':lambda:torch.nn.functional.linear(x,a)}))
