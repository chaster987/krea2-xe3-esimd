"""VAE channel normalization and activation checks on Xe3 using channels-last BF16."""
import ctypes as ct
import os, sys, statistics, time
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, os.environ.get('STUDIO_ENGINE',r'D:\Krea-XPU-Studio\engine05'))
from krea2_intel_xpu import query_host_memory, QwenImageVAEDecoder2D
from krea2_intel_xpu import vae_fast as vae
if not torch.xpu.is_available() or torch.xpu.mem_get_info()[0]<20*2**30:
    raise RuntimeError('Check XPU headroom')
mem=query_host_memory()
print(mem.summary())
assert min(mem.avail_phys_gb,mem.commit_avail_gb)>8
torch.set_grad_enabled(False)
torch.manual_seed(819)
dt=torch.bfloat16
device='xpu'
lib=ct.CDLL(str(Path(sys.argv[1]).resolve()))
lib.vae.argtypes=[ct.c_void_p]*6+[ct.c_int]*3
lib.vae.restype=ct.c_int
lut=F.silu(torch.arange(65536,dtype=torch.int32).short().view(dt).to(device))
def call(x,scale,activation,variant=6):
    assert x.is_contiguous(memory_format=torch.channels_last)
    y=torch.empty_like(x)
    c=x.shape[1]
    m=x.numel()//c
    norm=torch.linalg.vector_norm(x.float(),dim=1,keepdim=True)
    rc=lib.vae(torch.xpu.current_stream().sycl_queue,x.data_ptr(),scale.data_ptr(),
        norm.data_ptr() if norm is not None else None,
        lut.data_ptr() if activation else None,y.data_ptr(),m,c,variant)
    if rc:raise RuntimeError(rc)
    return y
def measure(fn):
    torch.xpu.synchronize()
    start=time.perf_counter()
    out=fn()
    torch.xpu.synchronize()
    return (time.perf_counter()-start)*1000
def ab(ops,times=3):
    result={name:[] for name in ops}
    for _ in range(times):
        for name in list(ops)+list(ops)[::-1]:result[name].append(measure(ops[name]))
    return {name:round(statistics.median(series),3) for name,series in result.items()}
def probe(c,h,w):
    x=torch.randn((1,h,w,c),device=device,dtype=dt).permute(0,3,1,2)
    x[:,:,0,0]=0
    x[:,:,1,1]*=1e-16
    x[:,:,1,2]*=1e4
    n=vae._RMSNorm2d(c).to(device,dt)
    n.gamma.copy_(torch.randn_like(n.gamma))
    scale=n.scale*n.gamma
    ops={'torch':lambda:F.silu(n(x))}
    ref=ops['torch']()
    for variant in (6,):
        fn=lambda v=variant:call(x,scale,True,v)
        out=fn()
        diff=int((ref!=out).sum())
        print('check',c,h,w,'mode',variant,'diff',diff,'max',float((ref-out).abs().max()))
        if diff:
            raise AssertionError('Gate differs')
        assert torch.equal(call(x,scale,False,variant),n(x))
        ops['mode'+str(variant)]=fn
    if h>=128:print('ms',ab(ops))
for c in (96,192,384):
    probe(c,5,37)
for c,h,w in [(384,128,192),(192,256,384),(96,512,768),(96,1024,1536)]:
    probe(c,h,w)

