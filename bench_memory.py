"""Compare signed INT8 down projections with the same useful work and residual.

Run with the Studio 05 Python package and one path to the memory DLL.
This test does not require checkpoint data. Lengths 3072 and 3191 model
the two MLP tiles for a 1536x1024 image and a 119-token prompt.
"""
from pathlib import Path
import gc
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.environ.get('STUDIO_ENGINE', r'D:\Krea-XPU-Studio\engine05'))
from krea2_intel_xpu import shared, query_host_memory
from krea2_intel_xpu.sycl_ext import load_sycl_ext


def main():
    if not torch.xpu.is_available() or torch.xpu.mem_get_info()[0] < 20 * 2**30:
        raise RuntimeError('Check XPU headroom')
    mem = query_host_memory()
    if min(mem.avail_phys_gb, mem.commit_avail_gb) < 7:
        raise RuntimeError('Check host memory')
    shared._BINARY = Path(sys.argv[1]).resolve(strict=True)
    dev = torch.device('xpu:0')
    if not shared.supported(dev):
        raise RuntimeError('Arc B390 and v7 required')
    torch.manual_seed(819)
    alloc = shared.Allocator(dev)
    assert alloc.count() == 0
    raw = torch.empty((6144, 16384), dtype=torch.int8, pin_memory=True)
    raw.random_(-127, 128)
    plain = raw.to(dev).t().contiguous()
    host = alloc.new(16384, 6144)
    alloc.transpose(raw, host)
    packed = alloc.new(6144, 16448)
    shared.pack_down(raw, packed, dev)
    device_packed = torch.empty_like(packed, device=dev)
    shared.pack_down(raw, device_packed, dev)
    torch.xpu.synchronize()
    assert torch.equal(raw.t(), host)
    assert torch.equal(raw, packed[:, :16384]) and not packed[:, 16384:].any()
    assert torch.equal(packed, device_packed.cpu())
    assert alloc.count() == 2
    for bad in (torch.empty(16, 256, dtype=torch.int8), host.t(), host[:0]):
        try:
            shared.guard_weight(bad, dev)
        except ValueError:
            continue
        raise AssertionError('Unverified storage accepted')
    del bad
    for m in (3072, 3191):
        measure(m, plain, host, packed, device_packed)
    del host, packed
    gc.collect()
    assert alloc.count() == 0
    print('PASS packed weights, dequantization, residual and host release')


def measure(m, plain, host, packed, device_packed):
    dev = plain.device
    n = 6144
    x = torch.randint(-127, 128, (m, 16384), device=dev, dtype=torch.int8)
    xp = torch.nn.functional.pad(x, (0, 64))
    res = torch.randn(m, n, device=dev, dtype=torch.bfloat16)
    sx, sw = [torch.rand(d, device=dev) * .01 + .001 for d in (m, n)]
    items = {'device-NN': (x, plain, False), 'host-NN': (x, host, False),
             'device-TN64': (xp, device_packed, True), 'host-TN64': (xp, packed, True)}
    fn = load_sycl_ext().onednn_w8a8_gemm

    def run(name):
        a, w, tn = items[name]
        return fn(a, shared.guard_weight(w, dev), sx, sw, None, res, tn, True)

    ref = run('device-NN')
    for name in items:
        assert torch.equal(ref, run(name)), name
    times = {name: [] for name in items}
    for name in (list(items) + list(reversed(items))) * 4:
        torch.xpu.synchronize()
        start = time.perf_counter()
        for _ in range(3):
            run(name)
        torch.xpu.synchronize()
        times[name].append((time.perf_counter() - start) * 1000 / 3)
    for name, runs in times.items():
        dt = statistics.median(runs)
        print(f'{m} {name} {dt:.3f} ms, {2*m*n*16384/dt/1e9:.2f} useful TOPS')


if __name__ == '__main__':
    main()
