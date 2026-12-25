# Xe3 (`ptl-h`) Extreme Optimization Roadmap

## Phase 0 — Environment & Micro-ISA Probe
- [ ] Verify `icpx -fsycl -fsycl-targets=spir64_gen -Xs "-device ptl-h"` ESIMD compilation (`<sycl/ext/intel/esimd.hpp>`, `esimd::xmx::dpas`, `esimd::lsc_load_2d`).
- [ ] Measure raw `dpas` `s8*s8->s32` peak throughput on real random tensors (target: `112–118 TOPS` / `120 TOPS`).
- [ ] Measure `lsc_load_2d` / `lsc_store_2d` effective bandwidth on real random tensors.

## Phase 1 — Fused `gate_up GEMM -> SwiGLU -> RHT256 -> INT8` (Highest ROI)
- **Why**: In `krea2-intel-xpu v0.2.0`, `mlp_gate_up` writes `408 MB/blk` BF16 to DRAM, and `swiglu_rht256_quant` immediately reads it back twice (`~8–9 ms/blk` = `~1.0 s` over 4 steps!).
- **Design**: Tile `[M_tile, 256]` output chunks in registers/SLM: compute `gate` tile + `up` tile via `dpas.s8`, apply `silu(gate) * up` in registers, run 256-point Radix-4 RHT in-place, track per-row absmax, and quantize straight to `int8`.
- **Expected Gain**: `-4 to -6 ms/blk` (`-0.5 to -0.7 s` per 4-step `1536×1024`) + `-408 MB` peak VRAM!

## Phase 2 — Native ESIMD `SageAttention` (`D=128`, 4:1 GQA)
- **Why**: Triton-XPU 3.9.1 already hit `44–50.4 TFLOPs`; hand-scheduled ESIMD with explicit 256-GRF double-buffering (`lsc_load_2d` prefetch + `dpas.s8` + `dpas.f16`) can eliminate Triton's remaining register pressure and push toward `55–65 TFLOPs`.
- **Expected Gain**: `-4 to -6 ms/blk` (`-0.5 to -0.7 s` per 4-step `1536×1024`).

## Phase 3 — Level Zero Command-List & Async Stream Overlap
- **Why**: Eliminate remaining PyTorch/SYCL submission overhead and overlap 10-block UMA streaming DMA with Xe3 compute.
- **Target**: Sub-**13 s** warm `1536×1024` 4-step on Arc B390 (`32 GB` UMA).
