# krea2-xe3-esimd

**Experimental Intel Xe3 (`ptl-h` / Arc B390) Native ESIMD + Level Zero Extreme Performance Lab for Krea 2 12B INT8 ConvRot.**

> Companion extreme-research repository to [chaster987/krea2-intel-xpu](https://github.com/chaster987/krea2-intel-xpu) (`v0.2.0`, `SYCL 2020 + Intel oneDNN + Triton-XPU`, `15.37 s` warm `1536×1024` 4-step on Arc B390).
>
> **Scope**: Intentionally drops cross-architecture compatibility (`Xe-HPG / Xe2`) to target **Intel Xe3 (`ptl-h`) ISA directly** via `sycl::ext::intel::esimd` (`dpas` XMX systolic arrays + `load_2d`) and Level Zero — aiming to break past the oneDNN abstraction wall and push `1536×1024` 4-step Krea 2 toward the **12–13 s** research target.

---

## Current experiments

[Measured results and reproduction steps](RESULTS.md) cover the Xe3 probe, INT8 GEMM, fused gates, LoRA, VAE, SageAttention and memory placement. One hot 1536 × 1024 four-step trial reached 12.924 s including PNG save using selected streaming slots. The deployed worker repeated the image at 14.201 and 13.919 s warm. New workers varied considerably. Studio keeps oneDNN and Triton. Consistent sub-13-second runs remain a research target.

## Baseline to Beat (`krea2-intel-xpu v0.2.0` on Intel Arc B390, `32 GB` UMA)

- **oneDNN `s8→bf16` GEMMs (`M=6232`)**: `104–107 TOPS` / `120 TOPS` peak (`87–89%`)
- **Triton-XPU Per-Block INT8 `SageAttention`**: `44.0–50.4 TFLOPs` (`1.56×–1.88×` vs Intel oneDNN Graph BF16 SDPA)
- **End-to-End `1536×1024` 4-step (18/28 resident)**: `15.37 s` best / `16.46 s` ABBA avg (`3.28 s/it` steady, `PSNR = 34.74 dB`)

---

## Primary Research Targets (See [`ROADMAP.md`](ROADMAP.md))

1. **Zero-DRAM-Intermediate Fused `mlp_gate_up (INT8 DPAS) -> SwiGLU -> RHT256 -> INT8` ESIMD Kernel**:
   Eliminates the `408 MB/block` (`11.4 GB/step`) intermediate BF16 `gu_bf16` tensor between oneDNN `gate_up` and SYCL `swiglu_rht256_quant`.
2. **Direct Xe3 ESIMD `dpas.s8` GEMM + Epilogue (Zero oneDNN Dispatch Overhead)**:
   Eliminates per-layer `dnnl::memory` wrapper + descriptor dispatch overhead across 224 layers/step.
3. **Native Xe3 ESIMD `SageAttention` (`load_2d` + `dpas.s8` + `dpas.f16`)**:
   Hand-scheduled GRF-256 register allocation targeting `> 55–60 TFLOPs` sustained at `M=6232`.
4. **Level Zero Command-List / Async DMA Overlap**:
   Overlap pinned host-to-XPU block streaming with Xe3 compute on 32 GB UMA laptops.

---

## Hardware & Benchmarking Discipline

- **Target Hardware**: Intel Core Ultra (Panther Lake-H) Arc B390 (`Xe3`, `ptl-h`, 12 Xe3 cores, 120 TOPS INT8 peak, 32 GB LPDDR5X UMA).
- **Strict Real-Random-Tensor Rule**: Never benchmark with `memset` / constant tensors (Xe3 CCS hardware lossless compression inflates throughput ~2× artificially). Always use PRNG random tensors and ABBA ordering.
- **Keep `C:\` Clean**: Place all build intermediates, caches, and model weights on `D:\krea2-xpu-cache\`.
