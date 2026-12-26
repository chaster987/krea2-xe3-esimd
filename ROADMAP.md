# Xe3 (`ptl-h`) Extreme Optimization Roadmap

See [local measurements](RESULTS.md). The estimates below state the original targets. Only the checked items and measured results have been verified.

## Phase 0 — Environment & Micro-ISA Probe
- [x] Verify `icpx -fsycl -fsycl-targets=spir64_gen -Xs "-device ptl-h"` ESIMD compilation (`<sycl/ext/intel/esimd.hpp>`, `esimd::xmx::dpas`, `esimd::load_2d`).
- [x] Measure raw `dpas` `s8*s8->s32` peak throughput on real random tensors (target: `112–118 TOPS` / `120 TOPS`).
- [x] Measure `load_2d` / `store_2d` effective bandwidth on real random tensors.

Measured 118.97 TOPS on register tiles and 125.58 GB/s for read plus write traffic through the 2D copy kernel.

## Phase 1 — Fused `gate_up GEMM -> SwiGLU -> RHT256 -> INT8` (Highest ROI)
- **Why**: In `krea2-intel-xpu v0.2.0`, `mlp_gate_up` writes `408 MB/blk` BF16 to DRAM, and `swiglu_rht256_quant` immediately reads it back twice (`~8–9 ms/blk` = `~1.0 s` over 4 steps!).
- **Design**: Tile `[M_tile, 256]` output chunks in registers/SLM: compute `gate` tile + `up` tile via `dpas.s8`, apply `silu(gate) * up` in registers, run 256-point Radix-4 RHT in-place, track per-row absmax, and quantize straight to `int8`.
- **Expected Gain**: `-4 to -6 ms/blk` (`-0.5 to -0.7 s` per 4-step `1536×1024`) + `-408 MB` peak VRAM!

**Partial.** The new post-processing kernel combines the gate, transform, quantization and optional BF16 output for LoRA. The GEMM still writes a BF16 intermediate. The direct ESIMD GEMM matched oneDNN at the tested shapes but took 14.76 ms versus 11.93 ms for the large tile.

## Phase 2 — Native ESIMD `SageAttention` (`D=128`, 4:1 GQA)
- **Why**: Triton-XPU 3.9.1 already hit `44–50.4 TFLOPs`; hand-scheduled ESIMD with explicit 256-GRF double-buffering (`load_2d` prefetch + `dpas.s8` + `dpas.f16`) can eliminate Triton's remaining register pressure and push toward `55–65 TFLOPs`.
- **Expected Gain**: `-4 to -6 ms/blk` (`-0.5 to -0.7 s` per 4-step `1536×1024`).

**Prototype verified.** The Xe3 kernel matched Triton on the tested BF16 outputs, including the unaligned length 6389. At length 6232 it took 34.49 ms versus 19.69 ms for Triton. Keep the Triton default and BF16 first-block guard.

## Phase 3 — Level Zero Command-List & Async Stream Overlap
- **Why**: Eliminate remaining PyTorch/SYCL submission overhead and overlap 10-block UMA streaming DMA with Xe3 compute.
- **Target**: Sub-**13 s** warm `1536×1024` 4-step on Arc B390 (`32 GB` UMA).

**Open.** Event-based synchronization of the two staging buffers was neutral in a controlled test. Native command-list replay remains untested. The four-step warm target is still open.

## Studio integration experiments

- [x] Validate the BF16 LoRA normalization path independently of INT8 quantization.
- [x] Verify native VAE postprocessing against the full BF16 decoder on three sizes.
- [x] Verify host USM weights, streaming-slot rotation, shrinking and refilling the resident layers.
- [x] Reach a single four-step 1536 × 1024 result below 13 seconds including PNG serialization in a warm worker.
- [ ] Repeat that result across fresh workers and characterize the remaining allocation variance.
