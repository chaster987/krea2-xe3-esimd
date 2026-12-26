"""Read-only XPU and host headroom check for the local Xe3 test environment."""
import torch
import sys
import os
sys.path.insert(0, os.environ.get('STUDIO_ENGINE', r'D:\Krea-XPU-Studio\engine05'))
from krea2_intel_xpu import query_host_memory
if not torch.xpu.is_available():raise SystemExit('XPU unavailable')
a,b=torch.xpu.mem_get_info()
host=query_host_memory()
print(torch.xpu.get_device_name(0), 'XPU GiB', round(a/2**30,3),round(b/2**30,3),host.summary())
if a<20*2**30 or host.avail_phys_gb<4 or host.commit_avail_gb<4:
    raise SystemExit('Not enough available memory')
