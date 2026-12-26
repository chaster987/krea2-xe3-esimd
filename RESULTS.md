# Arc B390 experiments, 26 December 2026 UTC

These are local measurements on one 32 GiB Panther Lake Xe3 laptop. The driver reported 1.17.39894+6. The worker used PyTorch 2.16.0+xpu, the v7 extension from commit c8dd500 and a separate Studio 05 package. The upstream package and weights stayed untouched. The computer ran on AC with its existing power plan.

## Results

| Experiment | Candidate | Same-session comparator | Decision |
| --- | --- | --- | --- |
| Signed INT8 DPAS, 8 chains, register operands | 118.973 TOPS median, 119.53 best | 118.213 TOPS median with 4 chains | Verified compute ceiling only |
| 128 MiB GPU copy through 2D loads and stores | 125.575 GB/s median | CPU byte comparison of the entire output | Count reads plus writes |
| INT8 gate/up matrix multiply, 3072 × 6144 by 32768 × 6144 transposed, BF16 destination | 14.760 ms, 83.803 TOPS | oneDNN 11.931 ms, 103.672 TOPS | Keep oneDNN |
| SwiGLU, RHT256, INT8 and a BF16 LoRA input, 3072 × 16384 | 3.335 ms | v7 plus separate BF16 path 7.103 ms | Enable in Studio 05 |
| Attention gate, RHT256, INT8 and a BF16 LoRA input, 6389 × 6144 | 2.588 ms | v7 plus separate BF16 path 4.273 ms | Enable in Studio 05 |
| RMSNorm, AdaLN, RHT256 and adapter input, 6389 × 6144 | 2.633 ms | v7 plus original adapter 4.660 ms | Research only, output differs |
| 48-head SageAttention, D=128, 4:1 GQA, length 6232 | 34.491 ms, 27.673 TFLOP/s | Triton 19.692 ms, 48.469 TFLOP/s | Keep Triton |
| Same attention, length 6389 | 35.182 ms, 28.514 TFLOP/s | Triton 20.874 ms, 48.059 TFLOP/s | Keep Triton |
| LoRA B projection plus residual, 3072 × 32 by 16384 × 32 transposed | 1.835 ms | torch.addmm_ 1.976 ms | Small isolated gain, keep experimental |

Measurements use nonconstant inputs, synchronized timing and balanced forward/reverse ordering within each test. Small correctness cases also use zeros and extreme rows. Microbenchmarks and application runs have different units and workloads. Laptop power and memory pressure varied across runs. In particular, the measured 118.97 TOPS recycles tiles in registers and does not include matrix fetch or the output epilogue.

### What changed

* **xe3_probe.cpp** verifies signed DPAS on selected CPU tiles and checks a separate random 128 MiB memory transfer byte for byte. Level Zero is explicitly selected by the launcher.
* **xe3_mlp.cpp** reads the model's existing [N,K] layout through transposed 32-bit block loads. A 32 × 64 output tile uses 256 GRFs. Switching to per-column weight scaling before the per-row activation scale eliminated the original 571 BF16 discrepancies in 100,663,296 values. The integer result matches torch._int_mm and the revised BF16 output matches the oneDNN path. The fastest run used a full A tile and a six-group stripe. Explicit lookahead hurt this shape.
* **gate_rht.cpp** reads the gate and value once, keeps the transform values in work-item storage across a row reduction and emits a second BF16 path only for LoRA. The adapter path preserves the original rounding through a 65,536-entry lookup table. The quantized bytes, FP32 scales and BF16 intermediate matched on the tested tensors. This is a SYCL post-processing kernel. The upstream gate/up GEMM still writes BF16. Full GEMM through quantization in one launch remains open.
* **norm_rht.cpp** saved time in dual-output mode. The 6389-row test at epsilon 1e-5 changed 108 INT8 entries, 1448 scales and 35 BF16 entries. It also lost to v7 without an adapter. Do not select it automatically.
* **xe3_sage.cpp** implements quantized QK, FP32 online softmax and FP16 PV DPAS with BF16 output. It masks the unaligned tail and preserves the external block-0 guard. The 16-row variant can skip rescaling when a tile has no new maxima. Small irregular tests use a CPU reference. For lengths 4096, 6232 and 6389 all three native variants matched Triton's BF16 values exactly. The compiler reported a target-triple linker warning and still produced working ptl-h binaries.
* **xe3_add.cpp** operates directly on packed BF16 projections and strided residuals. The test checks untouched neighboring columns. The speed advantage varies with shape and rank.
* **Streaming** uses two pinned CPU buffers with reusable reader threads in Studio 05. Replacing repeated global synchronization with per-buffer XPU events for every streamed block was neutral in a 16-layer test. Keep this optional. No native Level Zero command-list replay is claimed.

### Application checks

At 1536 × 1024, seed 819, three steps and 16 resident blocks with Lumen 1.0, the same worker alternated the new post-processing path and the reference in ABBA order. Times including PNG were 14.14, 16.34, 15.56 and 14.03 seconds. All four outputs were identical. The reference mean was 15.95 seconds and the new mean 14.09 seconds. The same worker then measured the event-based streaming alternative at 14.12 and 14.16 seconds, bracketed by 13.87 and 14.19 seconds with synchronous transfers.

For the original short fox prompt with 18 resident blocks, seed 42 and four steps without LoRA, the balanced hot runs with PNG were 15.20 / 14.87 / 15.09 / 15.10 seconds, with the new gates in the middle. Both paths produced identical PNGs during this comparison. The previously archived v7 reference on disk differs from this run by 2.996/255 mean absolute channel error. That cross-run discrepancy cannot be attributed to the new gates by this comparison. The 13-second end-to-end target is still experimental.

A separate 28-resident-block run at the same resolution and seed took 15.72 and 15.36 seconds with MLP tiling enabled, and 16.17 and 16.09 seconds without it. All four PNGs matched. Filling all 28 slots did not beat the earlier 18-slot run. Those runs started different workers and were subject to system load.

### Normalization and VAE

The follow-up kernel `rms_adapter.cpp` matches the BF16 adapter branch separately. The v7 kernel still handles INT8 quantization. On the installed PyTorch 2.16.0+xpu build, 128 work-items with eight BF16 elements per vector and `fdiv_rn` reproduce the reference reduction. The code writes a row reciprocal RMS, which also makes the reduction testable. Omitting this output changed the optimized code and caused sparse BF16 discrepancies in one build. Run the exact comparisons again when changing the compiler, device or PyTorch.

| Rows × 6144 | Torch RMS and BF16 modulation | Single SYCL pass |
| --- | ---: | ---: |
| 3072 | 1.3346 ms | 0.6620 ms |
| 3191 | 1.4318 ms | 0.7008 ms |
| 6263 | 2.8135 ms | 1.3790 ms |
| 12407 | 5.6098 ms | 2.7684 ms |

All 24 combinations of 12 row counts and two epsilon values matched both BF16 bits and the FP32 reciprocal RMS. The installed adapter checks dtype, layout, alignment, row count and device, then falls back to eager computation when unsupported. The default six-step Lumen test reached this path 504 times. The LoRA kernel can be disabled with `KREA_LORA_RMS=0`.

The VAE path keeps the native FP32 vector norm, rounds to BF16 at the original points and applies a BF16 SiLU lookup. A division shortcut alone changed outputs. The revised kernel checks rounding boundaries and uses a precise divide there. The same-seed latent tests used the actual decoder weights. The table is for decode only. Decoded tensors matched on all three sizes.

| Resolution | Baseline | Accelerated |
| --- | ---: | ---: |
| 896 × 640 | 282.28 ms | 175.29 ms |
| 1536 × 1024 | 851.84 ms | 535.59 ms |
| 2048 × 1536 | 1947.89 ms | 1204.19 ms |

### Memory placement and streaming

On this B390, the same data in different allocations showed substantially different oneDNN times. The experiment establishes sensitivity to storage location. The underlying driver or physical memory mechanism is unresolved. Reducing the amount of arithmetic alone cannot account for these results.

* A native host USM slab owns the four INT8 operands and releases its memory after the last tensor view. A plain CPU tensor is rejected before native dispatch. The normal slab is 414 MiB. A 16-resident configuration has two extra streaming slabs, totaling 7.277 GiB **outside** PyTorch's XPU allocation counter. These quantities overlap with process and system memory accounting. Test CPU to device and CPU to host transfers against all 100,663,296 bytes of the down matrix before drawing latency conclusions.
* The worker reuses an 80 MiB temporary buffer on one in-order stream. Quantization writes its output there for immediate oneDNN consumption. Different shapes, unsupported devices and overlarge buffers use the reference allocation.
* At 1536 × 1024, default 119-token prompt, 6 steps, Lumen 1.0, seed 819, 16 resident blocks, one run per worker measured 42.79 s / 27.97 s cold / warm with device storage, and 38.62 s / 25.52 s with host USM. First model initialization was 2.273 s and 1.119 s respectively. The lazy loader reads block data during the first denoising pass. All four PNG files matched. These runs preceded the final adapter and automatic slot changes. A separate process later took 34.61 s warm even with the faster adapter. Repeating enough workers to characterize variability matters here.
* The optional TN layout adds 64 zero columns to the physical INT8 K dimension of both down operands. The RHT output writer also clears those padding bytes. On device, M=3072 took 10.081 ms with the original NN operand and 8.317 ms with TN64. For host USM the same test gave 9.453 and 9.385 ms. At M=3191 the device times were 10.568 and 8.413 ms, and host times 12.627 and 11.612 ms. A same-allocation ABBA test with Lumen showed less than 1% change in mean per-step time. Keep `KREA_DOWN64=0` by default.
* **Streaming selection** measures the first natural block pass. It excludes the first two blocks to avoid compilation costs, then compares the median time on a repeated stream slot with its fastest available resident slot. A swap requires a 12% difference. The old stream allocation is invalidated and refilled before the replacement resident's next computation. This never changes the block order. No extra full checkpoint or persistent copy is needed.
* In a diagnostic run, two swaps were chosen on the first pass. The original / selected / selected / original single-step block times were 3770, 3283, 3083 and 3370 ms. The respective input wait times were 325, 203, 0.2 and 19 ms. A four-step hot trial after applying the selected pair took **12.924 s** including PNG save, of which sampling was 12.217 s. Block times were 3048, 3045, 3033 and 3039 ms. This used the original fox prompt, seed 42, 1536 × 1024 and no LoRA. The PNG SHA-256 was `a578c18b1cdcce5e798232de2c772ed1e33d815a275fb248fd8010ff9df12d27`. This record excludes process initialization, prompt encoding on the initial request and browser time. The automatic implementation in a new worker chose one swap and measured 14.03 and 14.27 s warm. The 13-second goal is open for repeatability.

Using 20 resident slots in another worker gave 16.71 and 16.73 s. Startup, image size and background load matter. Studio defaults to a ceiling of 16 resident layers, leaving room for switching workflows. This is an empirical choice for the 32 GiB machine.

### Final Studio 05 checks

The figures below come from the installed engine. The canvas tests use an isolated Edge window and the native ComfyUI frontend. The frontend submits the local Krea workflow to Studio. Timings start with Run and end when the browser receives the PNG response headers. They include queue, worker startup if needed, compute, decoding and file output. Final display painting is outside this interval. All four tests used a 119-token prompt, seed 819 and six denoising steps. Each step used Triton SageAttention for 27 blocks and a BF16 first block.

| Canvas request | Prior 05 (s) | Final 05 (s) | Sampling (s) | Resident | Peak worker private commit (GiB) | Min system available (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1536 × 1024, Lumen 1.0, process start | 44.693 | 40.776 | 28.163 | 16 | 15.38 | 6.03 |
| Same request, warm | 26.711 | 24.965 | 23.790 | 16 | 15.39 | 6.77 |
| 1536 × 1024, Lumen 0.65 + Meion 0.60 | 30.703 | 27.614 | 25.172 | 16 | 17.26 | 4.90 |
| 2048 × 1536, Lumen 1.0 | 69.799 | 56.021 | 53.136 | 14 | 17.23 | 4.87 |

The four PNGs matched the previous 05 outputs byte for byte. The largest observed sum of renderer private memory was 208.5 MiB, excluding other browser processes. The last run shrank the resident set automatically. The two-adapter request also included a change of weights, ranks and active adapters. Its time difference from a warm one-adapter image includes that transition.

For a separate control, both generations received the same 1,152-character prompt, Lumen 1.0, seed 819 and six steps with 16 layers resident. Each process ran three consecutive jobs. The wall clock stops at the worker response following PNG serialization. This excludes the browser. The first row starts a fresh process, with no guarantee of cold OS file caches.

| Worker control | Studio 04 (s) | Studio 05 (s) | Time saved | Mean absolute channel difference, 0–255 |
| --- | ---: | ---: | ---: | ---: |
| 1536 × 1024, process start | 63.039 | 39.493 | 37.4% | — |
| 1536 × 1024, warm | 50.324 | 23.370 | 53.6% | 5.095 |
| 2048 × 1536, warm | 92.863 | 54.105 | 41.7% | 4.881 |

Worker initialization of the model went from 2.680 to 1.233 s. First adapter setup went from 0.413 to 0.135 s. Initial sampling still reads the required weights. The optional W command loaded 16 layers in 5.85 and 8.82 s in two trials. This leaves 12 streamed layers for the first pass. These are individual observations. Both output differences between generations and variability across new processes matter.

The final installed four-step fox run took 26.552 s from process start, then 14.201 and 13.919 s warm. Sampling took 17.575, 13.439 and 13.100 s respectively. The two warm observations have a median of **14.060 s**. Both automatically selected stream slots remained in place. All three PNGs matched the 12.924 s diagnostic result. This run reproduced its output without reproducing its time.

The local Studio directory contains Results05.html, the original PNGs linked from that page, measurements05.json, compare05/index.html and Studio05.md. The data export omits prompt text. The local Studio runtime log retains prompts.

## Local reproduction

Use the existing oneAPI and VS 2022 Build Tools installation. Build into the D-drive bench folder to keep the repository source-only. The local Studio 05 Python package supplies the matching v7 extension and BF16 reference gates. Override STUDIO_ENGINE for a different location. Run one test at a time and check for at least 20 GiB of free XPU space before starting a new worker.

~~~powershell
$src = (Get-Location).Path
$bench = 'D:\krea2-xpu-cache\bench05'
$python = 'D:\krea2-xpu-env\Scripts\python.exe'
$env:STUDIO_ENGINE = 'D:\Krea-XPU-Studio\engine05'
$env:TEMP = $env:TMP = 'D:\krea2-xpu-cache\tmp'
$env:TRITON_CACHE_DIR = 'D:\krea2-xpu-cache\triton'
Set-Location $bench
& $python -B "$src\scripts\preflight.py"
if ($LASTEXITCODE) { throw 'Check XPU and UMA headroom before running' }
& "$src\scripts\build_esimd_win.cmd" "$src\xe3_probe.cpp" "$bench\xe3_probe.exe"
& "$src\scripts\run_xe3_win.cmd" "$bench\xe3_probe.exe"
& "$src\scripts\build_grf256_win.cmd" "$src\xe3_mlp.cpp" "$bench\mm.dll"
& $python -B "$src\bench_mlp.py" .\mm.dll
& "$src\scripts\build_grf256_win.cmd" "$src\xe3_sage.cpp" "$bench\attn.dll"
& $python -B "$src\bench_sage.py" .\attn.dll
& "$src\scripts\build_dll_win.cmd" "$src\gate_rht.cpp" "$bench\post.dll"
& $python -B "$src\bench_gate.py" .\post.dll
& "$src\scripts\build_dll_win.cmd" "$src\norm_rht.cpp" "$bench\norm.dll"
& $python -B "$src\bench_norm.py" .\norm.dll
& "$src\scripts\build_dll_win.cmd" "$src\xe3_add.cpp" "$bench\rankb.dll"
& $python -B "$src\bench_add.py" .\rankb.dll
& "$src\scripts\build_dll_win.cmd" "$src\vae_norm.cpp" "$bench\vae.dll"
& $python -B "$src\bench_vae.py" .\vae.dll
& "$src\scripts\build_dll_win.cmd" "$src\rms_adapter.cpp" "$bench\adapter.dll"
& $python -B "$src\bench_rms_adapter.py" .\adapter.dll
# Point KREA2_SYCL_DIR to the unmodified c8dd500 sycl folder if the repo is not a sibling.
& "$src\scripts\build_memory_win.cmd" "$bench\memory.dll"
& $python -B "$src\bench_memory.py" .\memory.dll
~~~

To repeat the installed four-step worker benchmark, leave the canvas idle with its model released, use the same PowerShell variables and choose a fresh output directory. The worker checks available XPU memory at startup and the harness checks the PNG size and reference digest after every job.

~~~powershell
& $python -B "$src\bench_studio.py" "$bench\new_run"
~~~
