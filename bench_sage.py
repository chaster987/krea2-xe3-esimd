"""Xe3 INT8 SageAttention A/B against Triton. Validate irregular lengths and GQA first."""
import ctypes as ct, math, statistics, sys, os, time
from pathlib import Path
import torch
sys.path.insert(0, os.environ.get('STUDIO_ENGINE',r'D:\Krea-XPU-Studio\engine05'))
from krea2_intel_xpu import query_host_memory
from krea2_intel_xpu.sage_attn_xpu import sage_attention_prequant_xpu
if not torch.xpu.is_available():raise RuntimeError("XPU")
free=torch.xpu.mem_get_info()[0]/2**30
mem=query_host_memory()
print('XPU GiB',round(free,2),mem.summary())
if free<20 or min(mem.avail_phys_gb,mem.commit_avail_gb)<5:raise RuntimeError('Preflight')
lib=ct.CDLL(str(Path(sys.argv[1]).resolve()))
lib.attn.argtypes=[ct.c_void_p]*7+[ct.c_int]*3+[ct.c_float]
lib.attn.restype=ct.c_int
def reference(q,k,v,qs,ks,m):
    def unpack(x,s,n):
        f=s.to('cpu').repeat_interleave(n,dim=-1)[...,:m].unsqueeze(-1)
        return x.cpu().float()*f
    q=unpack(q,qs,64)
    k=unpack(k,ks,32).repeat_interleave(4,dim=1)
    v=v.cpu().float().repeat_interleave(4,dim=1)
    return (q@k.transpose(-1,-2)/math.sqrt(128)).softmax(dim=-1)@v
def bench(m,h=48,timing=True):
    print('sequence',m,'heads',h)
    torch.manual_seed(819)
    dev='xpu'
    q,k=[torch.randint(-100,101,(1,heads,m,128),device=dev,dtype=torch.int8) for heads in (h,h//4)]
    v=torch.randn(1,h//4,m,128,device=dev,dtype=torch.float32).half()
    qs,ks=[torch.rand(1,heads,(m+block-1)//block,device=dev)*.012+.01 for heads,block in ((h,64),(h//4,32))]
    args=(q,k,v,qs,ks)
    def triton():return sage_attention_prequant_xpu(*args)
    def native(tile):
        dst=torch.empty_like(q,dtype=torch.bfloat16)
        rc=lib.attn(torch.xpu.current_stream().sycl_queue,*[x.data_ptr() for x in args],dst.data_ptr(),
                    m,h,tile,math.log2(math.e)/math.sqrt(128))
        if rc:raise RuntimeError(rc)
        return dst
    ref=triton().float() if timing else reference(*args,m).to(dev)
    ops={'triton':triton,'esimd8':lambda:native(8),'esimd16':lambda:native(16),'esimd16skip':lambda:native(116)}
    for key,f in ops.items():
        got=f().float()
        diff=got-ref
        cos=float(torch.nn.functional.cosine_similarity(ref.flatten(),got.flatten(),dim=0))
        rmse=float(diff.square().mean().sqrt())
        print(key,'cos',round(cos,8),'rmse',round(rmse,8),'max',round(float(diff.abs().max()),6),'diff',int((diff!=0).sum()))
        if timing and key!='triton' and not torch.equal(ref,got):raise ValueError('BF16 output differs')
        if not (cos>.9998 and rmse<.004):
            print(ref[0,0,0,:8],got[0,0,0,:8])
            raise ValueError('reference mismatch')
    if not timing:return
    sync=torch.xpu.synchronize
    data={n:[] for n in ops}
    for it in range(4):
        for key in [*ops,*reversed(ops)]:
            f=ops[key]
            sync()
            t=time.perf_counter()
            for _ in range(2):o=f()
            sync()
            data[key].append(500*(time.perf_counter()-t))
    for k,v in data.items():
        dt=statistics.median(v)
        print(k,round(dt,3),'ms',round(4*h*m*m*128/dt/1e9,3),'TFLOP/s',round(min(v),3),round(max(v),3))
for n in [32,65,119,128,201]:bench(n,8,False)
for n in ([int(v) for v in sys.argv[2:]] or [4096,6232,6389]):bench(n)

