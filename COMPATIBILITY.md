# DGX Spark / GB10 compatibility ledger

**Status definition:** `unverified` means *not yet compiled and run on DGX Spark*. `hardware-limited` means the lesson targets hardware not present on one Spark. A source-level change or configuration change is not a successful port without a hardware test.

| Source tree | Book topic | Proposed GB10 strategy | Status |
| --- | --- | --- | --- |
| `0_vecadd` | Chapter 2 — basics | Compile with `sm_121`; verify numerical output | **Verified on GB10:** 3/3 standalone examples passed (2026-12-19) |
| `1_naive` | Chapter 3 — primitives | Build outputs in `bin/` | **Verified on GB10:** 8/8 examples passed (2026-12-19) |
| `2_mnist` | Chapter 4 — training | CUDA-enabled ARM64 PyTorch; run all five versions | **Verified on GB10:** versions v1–v5 trained 10 epochs; v2/v3 use CPU implementations and do not test CUDA |
| `3_transformer` | Chapter 5 — Transformer | Compile inference/training extensions for SM121, test parity and training | **Verified core paths:** 228/228 forward/backward parity checks, 6/6 gradient-stride checks; matched 100-step training and inference smoke passed |
| `4_optim` | Chapter 6 — optimization | Preserve GEMV, LayerNorm, Softmax, TopK and GEMM variants; benchmark on GB10 | **Core examples tested on GB10:** GEMV 5/5, LayerNorm 3/3, Softmax 5/5, TopK 3/3 default correctness; GEMM K0–K13 28/28 exact-input smoke checks and numerical/performance experiments to 1024³. Not an exhaustive size/configuration matrix |
| `5_tensor_cores` K7/K8 | Chapter 7 — cuBLAS / WMMA | Separate GB10 baseline runner without Hopper headers | **GB10 baseline verified (2026-12-20):** original cuBLAS K7 and explicitly labeled Chapter 6 WMMA K8 replacement pass 2/2 checks at both 256³ and 512³; original Chapter 7 K8 verified at 256³ and 512³ (6/6 checks across three implementations) |
| `5_tensor_cores` K9–K12 | Chapter 7 — Hopper WGMMA | Preserve originals; design SM121-specific conceptual equivalents | **Original K9–K12 blocked as-is** by Hopper-specific WGMMA; separately labeled GB10 cooperative-WMMA K9 analogue validated on actual GB10 at 256³ and 512³ (2026-12-20). K10 larger-tile GB10 WMMA analogue validated at 256³, 512³ and 1024³ (15/15 checks across five paths); K11 cp.async double-buffered GB10 WMMA analogue hardware-validated at 256³, 512³, and 1024³ (2026-12-20); K12 128×256 double-buffered WMMA analogue verified on GB10 at 256³, 512³, and 1024³ (21/21 total checks across seven paths) |
| `6_flash` | Chapter 8 — Flash Attention | Preserve original naive/WMMA FA and test via separate SM121 runner | **Verified initial GB10 tests (2026-12-20):** original naive and original WMMA FA compiled; 12/12 numerical checks passed across six shapes (including N=128,256,512); race checks pending |
| `7_quant` | Chapter 9 — quantization | Preserve 10 original standalone CUDA examples; SM121 smoke runner in `7_quant/gb10/` | **GB10 verified (2026-12-21):** 10/10 compile-only PASS and 10/10 runtime smoke PASS; 74/74 independent quantization cases PASS (INT8, packed INT4, tensor/group/block/channel-wise, asymmetric UINT8, dynamic/static INT8) plus 7/7 max(abs) reduction checks; original calibration diagnostic only; corrected GB10 calibration CPU oracle 6/6 shapes PASS; AWQ CPU FP32 oracle 5/5 shapes PASS |
| `8_distributed` | Chapter 10 — multi-GPU | Document need for 2+ GPUs and ARM64 MPI dependencies | **Hardware-limited:** single DGX Spark cannot validate multi-GPU path |
| `9_cutlass` | Chapter 11 — CUTLASS | Preserve SM80/SM90/SM100 originals; native SM121a NVIDIA CUTLASS 79a | **GB10 verified (2026-12-21):** 4/4 NVFP4/BF16 square GEMMs (1024³–8192³) passed; 20-iteration peak 328.320 TFLOPS at 4096³, 8192³ falls to 94.4911 TFLOPS; regression unexplained |

## Porting rules

1. Preserve original code and chapter progression.
2. Keep changes in separate, small commits with explanations of why they are necessary.
3. Validate numerical output before recording benchmark numbers.
4. Save machine, driver, toolkit, PyTorch and compile flags alongside performance results.
5. Never report Hopper WGMMA or SM100 TCGen05 code as SM121-compatible based on a compiler flag alone.
6. Maintain an explicit result for every original example: passes, fails, blocked by hardware, or not yet tested.

## Confirmed source-level blockers

- `5_tensor_cores/Makefile` defaults to `sm_90a`.
- `5_tensor_cores/main.py` hardcodes `9.0a` and uses Hopper WGMMA entry points. The separate `5_tensor_cores/gb10/run.py` avoids these until Chapter 7 adaptation is complete.
- `8_distributed/tensor_parallel/Makefile` includes `/usr/lib/x86_64-linux-gnu/openmpi`.
- `9_cutlass/fp4/build.sh` targets CUTLASS SM100a example 72a.

## GB10 results reported on 2026-12-19

- Ubuntu/Linux aarch64, kernel `7.0.0-1027-nvidia`, driver `580.196.07`, CUDA 13.0 (`nvcc 13.0.88`).
- `0_vecadd`: all three examples compiled and passed numerical checks.
- `gb10/device_info`: passed; 1 GPU (GB10 SM121), 48 SMs, 32-lane warp, 1024 threads/block, 48 KiB shared memory/block; managed, concurrent and pageable memory access and host page tables all report enabled.
- `1_naive`: all eight examples built and passed CPU/GPU checks after build outputs moved to `bin/`. The `conv1d` illustrative expected-value message was incorrect for the 32-sample window; corrected in source (GPU/CPU validation was already passing).
- At this initial checkpoint PyTorch was unavailable. Later an ARM64 CUDA-enabled PyTorch 2.16.0+cu132 environment was established; see the subsequent GB10 validation notes.

## Measurement caveat

GPU durations printed as `0 ms` in the chapter examples are a limitation of coarse timing/display precision, **not** evidence of zero execution time. For performance experiments use CUDA events, sufficient iterations and report milliseconds/microseconds with meaningful resolution. The chapter 2 3D example explicitly does not measure asynchronous GPU time.

## Subsequent GB10 validation through 2026-12-20

These tests were performed on the user's actual DGX Spark; they should
not be confused with source-only changes or upstream compatibility.

- Chapter 4: MNIST v1–v5 each completed 10 epochs; v2 (NumPy) and
  v3 (native C) are CPU examples.
- Chapter 5: SM121 training and inference extensions compiled;
  228/228 controlled forward/backward parity checks passed, 6/6
  noncontiguous-gradient checks passed, and the 100-step matched
  training experiment completed with matching final loss (2.869341).
- Chapter 6: default-shape GEMV 5/5, LayerNorm 3/3, Softmax 5/5,
  TopK 3/3 numerical checks; GEMM progressive kernels K0–K13
  passed 28/28 exact-input smoke checks. Larger 512³ and 1024³
  GEMM tests compared FP16 and FP32 accumulation with cuBLAS.
  K12 FP32 SIMT and K13 FP32 WMMA passed stricter random-input
  elementwise accuracy guards at these sizes. See `4_optim/GB10.md`
  for numerical and latency details.
- Chapter 7: `5_tensor_cores/gb10/run.py` successfully compiled and ran on
  GB10. Original cuBLAS K7 and explicitly labeled GB10 WMMA replacement
  K8 passed **2/2 checks** at each of 256³ and 512³ (**4/4 total**),
  with FP32-reference relative RMSE ~0.000207. The original Chapter 7 K8
  was subsequently validated; native Hopper WGMMA/TMA K9–K12 remain
  unsupported as-is on SM121 (see the later GB10 WMMA analogue results).

### Chapter 7 initial baseline (historical comparison)

```bash
cd book.cu-gb10
source pyenv/bin/activate
python 5_tensor_cores/gb10/run.py --size 256
python 5_tensor_cores/gb10/run.py --size 512
```

Measured medians with warmed-up CUDA events (µs); these include the raw
Python-to-extension call overhead but no compilation or input allocation:

| Shape | K7 original cuBLAS | K8 GB10 WMMA replacement | K7/K8 speedup |
| --- | ---: | ---: | ---: |
| 256³ | 4.34 (7.727 TFLOPS) | 6.24 (5.375 TFLOPS) | 1.44× |
| 512³ | 6.09 (44.046 TFLOPS) | 24.68 (10.879 TFLOPS) | 4.05× |

At 256³, both relative RMSE values were ~0.000207286. At 512³,
both were ~0.0002071334. Both passed strict elementwise FP32-reference
checks before timing. A previous initial compilation linked incorrectly
because the CUDA definition used `__half*` where the wrapper declared
`at::Half*`; PR #37 corrected both exported signatures and the GB10
runs above verify the resulting extension loads successfully.

**Subsequent Chapter 7 validation:** the original WMMA K8 was tested
independently at 256³ and 512³; GB10-specific K9–K12 warp-level WMMA
analogues were also implemented and validated. Preserve the native
Hopper WGMMA/TMA sources separately: they do not execute as-is on SM121.

## Original Chapter 7 K8 WMMA verification (validated 2026-12-20)

The existing GB10 baseline runner now additionally compiles the book's
**unchanged** `5_tensor_cores/kernels/8_wmma.cuh` device implementation.
It exposes that version under `kernel_8_original_raw` separately from
the known-working `kernel_8_raw` GB10 replacement.

The original K8 uses 128×128 block tiles and FP16 WMMA accumulator
fragments, unlike the GB10 replacement's FP32 accumulators. The
runner therefore reports the same FP32-reference error metrics but
uses a distinct FP16-accumulation guard: relative RMSE ≤ 0.03 and
maximum absolute error ≤ 0.05 for the bounded random test operands.
This is **not** a claim of FP32-equivalent accuracy.

```bash
python 5_tensor_cores/gb10/run.py --size 256
python 5_tensor_cores/gb10/run.py --size 512
```

**Status: original K8 source compiled and passed on actual GB10**
at 256³ and 512³ without modifying the device implementation.
Across K7 cuBLAS, K8 GB10 FP32 WMMA replacement and original K8,
**all 6/6 numerical checks passed** for these shapes.

| Shape | K7 original cuBLAS | K8 GB10 FP32 replacement | Original K8 FP16 accum. |
| --- | ---: | ---: | ---: |
| 256³ median | 4.39 µs (7.637 TFLOPS) | 6.24 µs (5.375 TFLOPS) | 20.69 µs (1.622 TFLOPS) |
| 512³ median | 6.14 µs (43.736 TFLOPS) | 24.68 µs (10.877 TFLOPS) | 38.70 µs (6.936 TFLOPS) |
| 256³ relative RMSE | 0.0002072858 | 0.000207286 | 0.0006061868 |
| 512³ relative RMSE | 0.0002071334 | 0.0002071334 | 0.0008431571 |

The original FP16-accumulated WMMA K8 has greater numerical error
than FP32 accumulation but passes the separately documented tolerance.
These measurements establish correctness for the tested sizes, not
general tensor shapes or competitive performance. Hopper WGMMA/TMA
K9–K12 still cannot execute as-is on SM121; separately labeled
GB10 WMMA analogues are validated elsewhere in this ledger.

## Chapter 7 K9 GB10 analogue (validated on GB10, 2026-12-20)

The original Hopper WGMMA K9 cannot execute on SM121 as-is.
The new `5_tensor_cores/gb10/k9_cooperative_wmma.cuh` is an
**SM121-targeted educational analogue**, not a port of its WGMMA/TMA
instructions. It uses a 128-thread CTA (4 warps) to cooperatively load
64×64 FP16 A and B panels into shared memory. Four independent warp-level
WMMA computations collectively cover each 64×64 output tile, with
FP32 accumulation and one FP16 output rounding.

```bash
python 5_tensor_cores/gb10/run.py --size 256
python 5_tensor_cores/gb10/run.py --size 512
python 5_tensor_cores/gb10/run.py --size 512 --kernel 9-gb10
```

The runner validates against an FP32 reference before recording
CUDA-event timings. The two original book baselines and GB10
replacement remain available for comparison. **K9 analogue compiled and ran on GB10** at 256³ and 512³.
All **8/8 numerical checks passed** across four implementations and
both sizes, including the original Chapter 7 K8 and new GB10 K9.
Original Hopper K9–K12 remain blocked on SM121. A separate K10
larger-tile GB10 analogue is now hardware-verified at three sizes;
K11 cp.async double-buffered GB10 analogue is verified at 256³,
512³ and 1024³ on actual GB10; K12 128×256 output-tile analogue is now implemented in source but is not yet hardware-validated.

| Shape | K7 cuBLAS | K8 GB10 FP32 WMMA | K8 original FP16 WMMA | K9 GB10 cooperative FP32 WMMA |
| --- | ---: | ---: | ---: | ---: |
| 256³ median | 4.39 µs (7.648 TFLOPS) | 6.23 µs (5.390 TFLOPS) | 20.75 µs (1.617 TFLOPS) | 18.97 µs (1.769 TFLOPS) |
| 512³ median | 6.12 µs (43.896 TFLOPS) | 24.67 µs (10.881 TFLOPS) | 38.61 µs (6.953 TFLOPS) | 43.12 µs (6.225 TFLOPS) |

K9 had FP32-reference relative RMSE 0.000207286 at 256³ and
0.0002071334 at 512³, matching cuBLAS and the GB10 K8 replacement
within reported precision. Its median at 512³ is **1.75× slower**
than the GB10 K8 replacement. These results validate an educational
cooperative-WMMA approach, not the original Hopper WGMMA instructions.
Shared-memory staging and synchronization are plausible costs, but
no stall/counter profiling has yet isolated the causes.

## Chapter 7 K10 GB10 larger-tile analogue (validated on GB10, 2026-12-20)

New `5_tensor_cores/gb10/k10_larger_wmma.cuh` extends the
validated GB10 K9 cooperative warp-level WMMA approach from a
64×64 to a **64×128 output tile** with the same four warps,
BK=64, FP16 inputs, and FP32 accumulation.

Each warp computes a 32×64 tile using eight 16×16 WMMA accumulator
fragments, and the block cooperatively stages A (64×64) and
B (64×128) in shared memory. K10 uses small warp-private shared
FP32 output scratch instead of K9's full-tile FP32 output scratch;
the test thus also changes the output store strategy. It is not
a pure output-size-only sweep.

- Requires positive M % 64 == 0, N % 128 == 0, K % 16 == 0.
- Original Hopper K10 WGMMA/TMA code remains untouched and blocked.
- New kernel is exposed as `kernel_10_gb10_raw` and runs only
  after a strict FP32-reference elementwise numerical check.

```bash
python 5_tensor_cores/gb10/run.py --size 256
python 5_tensor_cores/gb10/run.py --size 512
python 5_tensor_cores/gb10/run.py --size 1024 --iters 5
python 5_tensor_cores/gb10/run.py --size 512 --kernel 10-gb10
```

**Status: validated on NVIDIA GB10 (SM121).** K10 compiled and
passed strict FP32-reference elementwise checks at all three tested
sizes. **15/15 numerical checks passed** over five implementations
and three sizes; original Hopper WGMMA K10 remains blocked as-is.

| Shape | K7 cuBLAS | K8 GB10 FP32 | K8 original FP16 | K9 GB10 FP32 | K10 GB10 FP32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256³ (TFLOPS) | 7.914 | 5.393 | 1.630 | 1.799 | **1.183** |
| 512³ (TFLOPS) | 43.989 | 10.878 | 6.940 | 6.231 | **4.938** |
| 1024³ (TFLOPS) | 63.852 | 10.172 | 21.315 | 11.099 | **14.945** |

**K10 CUDA-event medians:** 28.36 µs (256³), 54.36 µs
(512³), and 143.69 µs (1024³). At 1024³ it is about
**1.35× faster than K9** (193.48 µs, 11.099 TFLOPS),
but at 512³ it is slower than K9 (43.08 µs).
K10 FP32-reference relative RMSE: 0.000207286 (256³),
0.0002071334 (512³), and 0.0002076602 (1024³), matching
cuBLAS and the GB10 FP32 WMMA variants within the reported precision.
The original book's FP16-accumulated WMMA K8 reached 21.315 TFLOPS
at 1024³, faster than these custom FP32 variants but with higher
relative RMSE of 0.001180992.

Larger output tiles and changed output staging plausibly shift
performance tradeoffs with size; no profiler attribution is claimed.
These are measured cases, not exhaustive shape or power-state tests.

## Chapter 7 K11 GB10 asynchronous copy analogue (validated on GB10, 2026-12-20)

New `5_tensor_cores/gb10/k11_async_wmma.cuh` is a distinct
SM121-compatible **conceptual analogue** of original Hopper K11.
It **does not execute Hopper WGMMA or TMA**. It uses 128 threads
in four warps and computes 64×128 C output tiles with FP32 WMMA
accumulators. Each 32-wide K panel is preloaded into one of two
shared-memory buffer slots using PTX `cp.async.cg.shared.global`
(16-byte per-thread transfers) and `cp.async.commit_group`.

While WMMA consumes the current tile, the next is prefetched into
the alternate buffer; `cp.async.wait_group 0` and CTA synchronization
ensure each new panel is fully visible to all four warps before use.
The resulting double-buffered input plus warp-private FP32 output
scratch requires ~28 KiB shared memory/block.

- Only contiguous row-major FP16 matrices supported;
  M divisible by 64, N divisible by 128, K divisible by 32.
- K10 uses BK=64 and synchronous loads while K11 uses BK=32,
  so this is not a single-variable benchmark of async copying.
- Separate raw extension entry: `kernel_11_gb10_raw`.
- K11 must pass an elementwise FP32-reference check with
  atol=rtol=0.005 **before any timing is reported**.
- Original Hopper WGMMA/TMA K11 is preserved unchanged and blocked
  on SM121.

```bash
python 5_tensor_cores/gb10/run.py --size 256
python 5_tensor_cores/gb10/run.py --size 512
python 5_tensor_cores/gb10/run.py --size 1024 --iters 5
python 5_tensor_cores/gb10/run.py --size 512 --kernel 11-gb10
```

**Status: hardware-validated on DGX Spark GB10 (SM121).** K11
compiled and passed strict elementwise FP32-reference checks at all
three matrix sizes. **18/18 numerical checks passed** across six
implementations and 256³, 512³, 1024³. Original Hopper K11 WGMMA/TMA
remains unsupported as-is.

| Size | K7 cuBLAS | K8 GB10 FP32 | Original K8 FP16 | K9 GB10 | K10 GB10 | K11 GB10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 256³ TFLOPS | 7.799 | 5.350 | 1.621 | 1.784 | 1.180 | **3.252** |
| 512³ TFLOPS | 43.589 | 10.891 | 6.942 | 5.961 | 5.108 | **16.309** |
| 1024³ TFLOPS | 63.889 | 10.126 | 21.311 | 11.492 | 14.946 | **34.750** |

K11 median CUDA-event times: **10.32 µs**, **16.46 µs** and
**61.80 µs** for 256³, 512³ and 1024³, respectively.
At 1024³ K11 achieves ~**2.33×** K10 throughput (34.750 vs
14.946 TFLOPS), and ~3.19× at 512³. FP32-reference relative
RMSE was **0.000207286**, **0.0002071334**, and
**0.0002076602** at the three sizes, matching the cuBLAS and
other GB10 FP32-accumulated results within displayed precision.

This is evidence that the K11 implementation works for the tested
inputs and substantially outperforms K10 in this benchmark.
It does **not** isolate the contribution of asynchronous overlap:
BK changes from 64 to 32 and memory staging differs. No profiler
counter analysis or matched synchronous-BK32 control has yet
measured the overlap benefit.

## Chapter 7 K12 GB10 maximum-tile analogue (validated on GB10, 2026-12-20)

New `5_tensor_cores/gb10/k12_max_tiles_wmma.cuh` is a
**separate, hardware-validated SM121 educational analogue** of original
Hopper K12. It keeps the original K12's 128×256 output tile, but
uses eight warp-level WMMA warps and double-buffered
`cp.async.cg.shared.global` staging at BK=16 instead of Hopper
WGMMA/TMA. FP16 input/output, FP32 accumulation.

Shared memory: 2 × (128×16 + 16×256) × 2 bytes = 24 KiB
input panels, plus eight 16×16 FP32 warp-private output scratch
buffers (8 KiB), for ~32 KiB static shared memory per CTA.

Potential limiting factor: 16 FP32 WMMA accumulator fragments per
warp, hence high register pressure / occupancy / possible spills.
K11 uses 64×128 and BK=32; K12 uses 128×256 and BK=16, so
measurements cannot isolate output size alone.

Constraints: contiguous row-major FP16 matrices, M % 128 == 0,
N % 256 == 0, K % 16 == 0. Exposed as `kernel_12_gb10_raw`
in the GB10 Python extension.

```bash
python 5_tensor_cores/gb10/run.py --size 256
python 5_tensor_cores/gb10/run.py --size 512
python 5_tensor_cores/gb10/run.py --size 1024 --iters 5
python 5_tensor_cores/gb10/run.py --size 1024 --kernel 12-gb10
```

**Status: verified on DGX Spark GB10 (SM121).** K12 compiled and
passed strict FP32-reference elementwise checks at all three tested
sizes. Across the seven Chapter 7 GB10 benchmark paths and the
256³, 512³, and 1024³ cases, **21/21 numerical checks passed**.
The original Hopper WGMMA/TMA K9–K12 kernels remain untouched
and architecture-incompatible on SM121.

| Size | K7 cuBLAS | K8 GB10 FP32 | Original K8 FP16 | K9 GB10 | K10 GB10 | K11 GB10 | K12 GB10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256³ TFLOPS | 7.840 | 5.386 | 1.621 | 1.798 | 1.180 | 3.255 | **1.533** |
| 512³ TFLOPS | 43.965 | 10.872 | 6.941 | 6.232 | 5.037 | 15.906 | **6.995** |
| 1024³ TFLOPS | 64.035 | 10.215 | 21.325 | 11.534 | 14.153 | 34.771 | **30.178** |

K12 median times: 21.88 µs (256³), 38.38 µs (512³), and
71.16 µs (1024³). K11 remained faster, with corresponding medians
10.31 µs, 16.88 µs, and 61.76 µs. At 1024³ K11 delivered
**1.15×** K12 throughput; at 512³ the difference was **2.27×**.
K12 relative RMSE versus the FP32 reference:
0.000207286 (256³), 0.0002071334 (512³), and 0.0002076602
(1024³), matching K11 and cuBLAS within the reported precision.

The larger K12 tile is not a single-variable change from K11:
warp count doubles, BK changes from 32 to 16, and accumulator
count per warp rises from 8 to 16. Register pressure, occupancy,
and copy/synchronization effects require ptxas and Nsight
profiling before identifying a bottleneck. This verifies tested
paths, **not** unrestricted shapes or Hopper WGMMA compatibility.

## K11 synchronous-load control / compiler resource diagnostics (validated 2026-12-20)

`5_tensor_cores/gb10/k11_sync_control.cuh` adds a **matched
BK=32, 64×128-output, four-warp, double-buffered** control
to the verified K11 `cp.async` implementation. Both use the same
WMMA compute, two shared-memory buffers, FP32 accumulation and
final FP16 output conversion. The control replaces asynchronous
16-byte `cp.async` instructions with conventional synchronous
global-to-shared element copies.

```bash
python 5_tensor_cores/gb10/run.py --size 256
python 5_tensor_cores/gb10/run.py --size 512
python 5_tensor_cores/gb10/run.py --size 1024 --iters 5
# Individual paths:
python 5_tensor_cores/gb10/run.py --size 1024 --kernel 11-sync
python 5_tensor_cores/gb10/run.py --size 1024 --kernel 11-gb10
# Compiler registers, shared memory and spill usage for all kernels:
python 5_tensor_cores/gb10/run.py --size 1024 --kernel 11-gb10 --ptxas 2>&1 | tee /tmp/gb10-k11-ptxas.log
```

The runner applies the same strict elementwise FP32-reference accuracy
check before benchmarking. `--ptxas` compiles with
`-Xptxas=-v` and verbose output, using a distinct extension module
name so compilation is not skipped by an existing non-diagnostic build.

**Status: validated on NVIDIA DGX Spark GB10 (SM121).** The new
synchronous BK=32 control compiled and passed accuracy checks at
256³, 512³ and 1024³. **24/24 numerical checks passed** across
eight implementations and all three tested sizes.

| Shape | K11 async median | K11 sync-control median | Async TFLOPS | Sync TFLOPS | Async speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256³ | 10.31 µs | 18.51 µs | 3.255 | 1.813 | **1.80×** |
| 512³ | 16.50 µs | 34.42 µs | 16.273 | 7.798 | **2.09×** |
| 1024³ | 64.41 µs | 105.75 µs | 33.341 | 20.306 | **1.64×** |

Both K11 variants share the FP32-reference relative RMSE:
0.000207286 (256³), 0.0002071334 (512³), and 0.0002076602
(1024³), matching the cuBLAS and other FP32-accumulated
WMMA paths within reported precision. The K11 async strategy
outperformed conventional synchronous loads at all three tested
sizes under this matched geometry and reduction depth.

These results demonstrate an end-to-end performance benefit from
the async-copy implementation under the tested conditions.
They do **not** isolate transfer/computation overlap from instruction
cost, compiler scheduling, or other generated-code differences.
The optional `--ptxas` compiler report and Nsight counter analysis
remain **not yet run/reported**, so no register/spill/stall claims
are supported.

## Chapter 7 SM121 ptxas resource evidence (2026-12-20)

The user compiled the complete Chapter 7 GB10 extension with
`python 5_tensor_cores/gb10/run.py --size 1024 --kernel 11-gb10 --ptxas`.
The compiler used `-gencode=arch=compute_121,code=sm_121`,
`-O3` and `-Xptxas=-v`. The output reported:

| Device kernel | Registers/thread | Static shared memory | Spill stores | Spill loads |
| --- | ---: | ---: | ---: | ---: |
| `gemm_wmma_fp32` (GB10 K8 replacement) | 40 | 4,096 B | 0 B | 0 B |
| `gb10_k9_cooperative_wmma` | 63 | 32,768 B | 0 B | 0 B |
| `gb10_k10_larger_wmma` | 96 | 28,672 B | 0 B | 0 B |
| `gb10_k11_sync_control_wmma` | 96 | 28,672 B | 0 B | 0 B |
| `gb10_k11_double_buffered_wmma` | 100 | 28,672 B | 0 B | 0 B |
| `gb10_k12_max_tiles_wmma` | **162** | 32,768 B | 0 B | 0 B |
| original `gemm_wmma_tiled<...>` (K8) | 66 | 40,960 B | 0 B | 0 B |

All kernels reported 0 B stack frames. K11 uses 100 × 128 =
12,800 registers/block before allocation granularity; K12 uses
162 × 256 = 41,472 registers/block before allocation granularity
(**3.24× K11**). K12 also uses 62% more registers/thread.
Higher block-level register demand may reduce active-block/warp
occupancy, but the report **does not directly measure occupancy**.
The **zero reported spills** rule out *compiler-reported register
spill traffic* in these builds, not all other local-memory behavior
or memory bottlenecks.

For the diagnostic build, the selected K11 async run passed its
1024³ numerical check (relative RMSE 0.0002076602) and measured
**61.54 µs / 34.894 TFLOPS**, consistent with prior runs.
The compilation included every kernel; only K11 async was executed
in this invocation, so K12 performance in this section comes
from earlier normal-benchmark runs, not from this `--ptxas` run.

**Further study:** hardware active-warp/occupancy and stall profiling
with Nsight Compute (where supported); the current resource
measurements alone cannot attribute the K12 slowdown to occupancy.
Original Hopper WGMMA/TMA K9–K12 remain architecture-incompatible.

## Chapter 8 — original Flash Attention checkpoint (validated for tested shapes, 2026-12-20)

The original Chapter 8 contains `6_flash/kernels/naive.cu`
(three stages QK^T / softmax / SV, explicit N² score scratch)
and `6_flash/kernels/fa.cu` (16×16 WMMA, online softmax,
FP16 internal computations). The original `6_flash/main.py`
sets `TORCH_CUDA_ARCH_LIST = "9.0"` and is not the GB10 runner.

New `6_flash/gb10/run.py` compiles the **unchanged** kernel and
binding pairs separately under SM121, comparing both with a
PyTorch FP32 noncausal attention reference on identical inputs.
Original naive FP32 uses atol=rtol=1e-4; original WMMA FA uses
atol=rtol=5e-3 to allow FP16 internal computation.
Correctness checks must pass before CUDA-event timing.

```bash
python 6_flash/gb10/run.py --kernel naive --seq-len 32
python 6_flash/gb10/run.py --kernel fa --seq-len 32
python 6_flash/gb10/run.py --seq-len 64
python 6_flash/gb10/run.py --seq-len 64 --batch-size 2 --heads 2
```

This first step does **not** rewrite or assert correctness of the
original FA. Its eight warps may write overlapping shared WMMA
outputs; successful numerical tests do not establish race freedom.
Full `forward` timings include PyTorch allocation and FP32-to-FP16
conversions, and naive scratch `cudaMalloc`/`cudaFree`; they do
not represent isolated device-kernel execution.

**Status: compiled and numerically validated on SM121 for the small tested shapes.** The original WMMA implementation has not undergone independent CUDA race checking; retain its original source unchanged.

## Chapter 8 original kernels: GB10 hardware validation (2026-12-20)

The user compiled and ran the **unchanged** naive FP32 and FP16/WMMA
online-softmax Flash Attention paths on NVIDIA GB10 (SM121).
All **6/6 numerical checks passed** across four invocations.

| Shape (B,H,N,D) | Kernel | Max abs error | Relative RMSE | Forward median |
| --- | --- | ---: | ---: | ---: |
| 1,1,32,64 | Original naive FP32 | 2.235174e-08 | 1.138107e-07 | 25.22 µs |
| 1,1,32,64 | Original FA WMMA | 1.977757e-05 | 0.0002127341 | 27.38 µs |
| 1,1,64,64 | Original naive FP32 | 2.235174e-08 | 1.927016e-07 | 35.05 µs |
| 1,1,64,64 | Original FA WMMA | 1.342478e-05 | 0.0002190142 | 74.48 µs |
| 2,2,64,64 | Original naive FP32 | 2.235174e-08 | 1.684339e-07 | 114.57 µs |
| 2,2,64,64 | Original FA WMMA | 1.773424e-05 | 0.000242546 | 74.54 µs |

For B=2,H=2,N=64,D=64, the original Flash Attention forward is
~**1.54× faster** than original naive. For B=H=1,N=64,D=64,
the original naive is ~**2.12× faster**. These measurements reflect
the original wrappers including memory allocation, FP32↔FP16
conversion, and CUDA launches; they are **not device-only** timings.

These smoke checks validate the original outputs at small sizes on
the given data, **not race freedom, wider head dimensions, backward
support, masks, or general performance**. In particular, the
original FA kernel's shared WMMA fragments require an independent
race check. The original source files have not been modified.

## Chapter 8 original kernels: larger sequence validation (2026-12-20)

The user ran the unchanged Chapter 8 naive and Flash Attention WMMA
kernels at sequence lengths N=128, 256, 512 with B=1, H=1, D=64 on
NVIDIA GB10 (SM121). Both passed the FP32-reference elementwise
checks at all three sizes: **6/6 PASS**.

| N | Original naive FP32 median | Original FA WMMA median | FA relative RMSE | Naive / FA speed ratio |
| --- | ---: | ---: | ---: | ---: |
| 128 | 0.07094 ms | 0.26703 ms | 0.0002198994 | 3.76× naive faster |
| 256 | 0.21869 ms | 1.02309 ms | 0.0002645779 | 4.68× naive faster |
| 512 | 0.64400 ms | 4.02967 ms | 0.0002469402 | 6.26× naive faster |

Naive relative RMSE: 2.578447e-07 (N=128), 4.011056e-07
(N=256) and 5.392053e-07 (N=512). Original FA was numerically
within its defined FP16 WMMA tolerance, but slower at every
single-head size in this experiment.

As N grows fourfold from 128 to 512, original FA time grows
~15.1×, close to the quadratic attention arithmetic cost.
The implementation loops over all query rows within one CTA
per batch/head, leaving limited CTA-level parallelism for
B=H=1; this is a plausible contributor but **not a profiled
bottleneck diagnosis**.

All timings include original wrapper overhead such as tensor
allocations and FP32-to-FP16 conversion, and are not isolated
device-kernel timings. Original WMMA shared-memory race freedom
has **not** been established by these checks.

**Next suggested experiment:** preserve original files; add a
separate GB10 Flash Attention implementation with independently
scheduled query-tile CTAs and validate outputs first.


## Chapter 9 — quantization originals (smoke validated, 2026-12-21)

The source directory `7_quant/` actually contains ten standalone
`.cu` programs (nine quantization concepts enumerated in its
README, plus `awq.cu`). All are preserved unmodified.

An independent `7_quant/gb10/run.py` now builds each source with
`nvcc -O2 -arch=sm_121 -std=c++17` and runs it separately. The
first default checkpoint is `fp32_int8` and `fp32_int4`. Using
`--all --compile-only` compiles all ten; `--all` runs all ten.

```bash
python3 7_quant/gb10/run.py
python3 7_quant/gb10/run.py --example fp32_int4
python3 7_quant/gb10/run.py --all --compile-only
python3 7_quant/gb10/run.py --all
```

The runner catches build/exit failures, known printed CUDA errors
and NaN/Inf output. This is **not** a CPU-reference-based test
suite, and reported successes should be described as build/runtime
smoke checks, not numerical equivalence. Later GB10 test harnesses independently verified original INT8 and
packed INT4 values/packing (32/32), followed by four scale-granularity
schemes (16/16), asymmetric/dynamic modes (26/26), illustrative
AWQ GEMV (5/5 shapes), and max(abs) reduction (7/7).

**Status: compiled and executed on actual DGX Spark GB10 (SM121).**
Default two-program checkpoint: **2/2 runtime smoke PASS**.
Full build-only run: **10/10 PASS**. Full runtime smoke run:
**10/10 PASS**. These passes validate program startup and completion,
not independent numerical accuracy; the examples calculate and report
their own MSE/MAE without an external oracle.

Representative full-run self-reported metrics:
FP32→INT8 MSE 0.000461 / max error 0.037201;
packed INT4 MSE 0.006809 / max error 0.142857;
asymmetric UINT8 MSE 0.000253 versus symmetric INT8 0.000435;
group-wise MSE 0.103969 versus tensor-wise 0.375792;
illustrative AWQ MSE 0.000516 versus naive MSE 2.846943.
These are not device-only timing or independent CPU-reference results.

**Next milestone completed:** original CUDA INT8 and packed-INT4
kernels independently compared with CPU quantized values/packed
bytes and dequantized results on GB10, **32/32 PASS** across
16 lengths each (1, 2, 3, 7, 31, 32, 33, 255, 256, 257,
511, 512, 513, 1023, 1024, 1025). Quantization matches
for binary-exact fixed scales of 0.125 (INT8) and 0.25 (INT4),
including negative nibbles, saturation, ties and odd-length
zero padding. `python3 7_quant/gb10/test_quant.py` reproduces
the check. The subsequent granularity, asymmetric/dynamic and illustrative AWQ
oracles are recorded below. Arbitrary quantization scales and original
calibration behavior are not independently validated.


## Chapter 9 — scale-granularity CPU oracles (GB10 validated, 2026-12-21)

Added `7_quant/gb10/test_granularity.cu` and
`7_quant/gb10/test_granularity.py` for direct, independent
CPU comparisons against the **unchanged original** tensor-wise,
group-wise, block-wise and channel-wise INT8 quant/dequant CUDA
kernels. These test each element's exact INT8 output and FP32
dequantized value (absolute tolerance 1e-6) with distinct
binary-exact per-bucket scales, including uneven boundaries,
saturation, rounding ties, partial groups and spatial edge blocks.

```bash
python3 7_quant/gb10/test_granularity.py
```

**Status: real GB10 hardware validation succeeded: 16/16
independent numerical shape checks PASS** (4 each for tensor-wise,
group-wise, block-wise and channel-wise), including exact INT8 values
and FP32 dequantized outputs. Combined with the preceding 32/32
INT8/packed-INT4 results: **48/48 PASS** across six strategies.
The tensor-wise compilation printed only a harmless warning for an
unused scale-buffer pointer in the test harness; no kernel error.
This new test checks correct scale *application/indexing*, not
host calibration-scale computation, model quality or throughput.


## Chapter 9 — symmetric/asymmetric and dynamic/static CPU oracles (GB10 validated)

Added `7_quant/gb10/test_modes.cu` and `test_modes.py` to validate
the unchanged original `int8_uint8.cu` and `dynamic_static.cu` CUDA
kernels. The asymmetric INT8/UINT8 pair is independently checked
across six lengths (12 GPU quant/dequant output checks); the
dynamic/static INT8 pair across those six lengths and an all-zero
batch (14 checks), with independent bitwise CPU max(abs) reduction
comparison for seven cases. Quantized bytes are exact;
dequantized outputs must agree to 1e-6 absolute error.

```bash
python3 7_quant/gb10/test_modes.py
```

**Status: real GB10 (SM121) hardware results confirmed.**
All **12/12** symmetric/asymmetric and **14/14** dynamic/static
quant/dequant CPU-oracle checks passed, together with all **7/7**
bitwise GPU-vs-CPU max(abs) reduction checks, including zero input.
Cumulative independent quantization checks: **74/74** across
eight original techniques, plus **7/7** reduction checks. The original asymmetric kernel uses
`roundf(x/scale) + integer_zero_point`; nonintegral zero-point
semantics and calibration remain unvalidated; AWQ FP32 oracle
checks were subsequently validated at five shapes.


### Calibration and AWQ follow-up (source inspection)

The original `calibrator.cu` launches calibration with only one
256-thread block against a 102,400-value host dataset. Its
min/max kernel therefore does not calculate the whole-dataset
range, and its signed-integer atomic min/max on floating-point
bits mishandles negative values. The named "95th percentile"
path is `0.95 * max(abs(x))` on the first block, not a
statistical percentile. Do not equate its smoke-run MSE
with independently validated percentile calibration.

The `awq.cu` example simulates INT4 weight rounding within
an FP32 matrix-vector kernel; no weights are actually packed
or accelerated by an INT4 hardware path. This is an instructional
AWQ-like comparison, not production AWQ correctness.

## Chapter 9 — illustrative AWQ CPU GEMV oracle (GB10 validated)

`7_quant/gb10/test_awq.py` builds an independent CPU-reference
comparison for the unchanged original naive-quantized GEMV and
illustrative AWQ GEMV kernels in `7_quant/awq.cu`.
Five shape cases are implemented (K×N = 1×1, 6×4, 5×17,
11×129, 33×257); each validates every output column against
the corresponding CPU quantization arithmetic with a documented
FP32 tolerance. The demo simulates INT4 weight rounding using
FP32 operations; it does not pack or execute actual hardware INT4
weights. No performance or systematic accuracy improvement is claimed.

```bash
python3 7_quant/gb10/test_awq.py
```

**Status: real DGX Spark GB10 hardware validation succeeded
(2026-12-21): 5/5 shapes PASS** for the original naive and
illustrative AWQ GEMV kernels versus an independent CPU FP32 oracle.
Combining these five AWQ shape cases with 74 earlier quantization
cases yields **79/79 test cases** across nine original Chapter 9
examples, plus **7/7 reduction checks**; the case types are not
identical. Calibration remains unvalidated and requires a separate
diagnostic because the original min/max and "percentile" kernels
only process their first CTA and do not compute a correct global
empirical percentile.


## Chapter 9 — calibration diagnostic and corrected GB10 oracle (GB10 validated)

`7_quant/gb10/test_calibration.py` compiles
`test_calibration.cu` for `sm_121`. It includes the unchanged
original `calibrator.cu` kernels for **diagnostics only**,
while the separate corrected GB10 kernels compute full-input
global min/max and actual nearest-rank p95 of absolute values
using a two-stage CUDA reduction and CUDA Toolkit Thrust sort.
The independent CPU oracle compares all extrema and calibration
parameters across N=7,255,256,257,1025,4099. **Actual GB10
execution passed 6/6 shape cases** on 2026-12-21, using the
follow-up standard-INFINITY compilation fix (#68).

Original min/max signed-int atomics cannot correctly order
negative float values; single-CTA launches ignore values after
the first 256; the named original "95th percentile" is 95% of
the first-block absolute maximum, not the empirical percentile.
These original outputs must not be relabeled correct when the
new GB10 analogue passes. Original signed INT8 affine
quantize/dequantize semantics need separate validation.


**Measured calibration diagnostics (N=1025):** corrected GPU
min/max scale 1.2549, zero-point 102, actual p95 scale 0.112205;
original first-CTA-only min/max scale 0.0588235, zero-point
4.25 and 0.95×max heuristic scale 0.110335. The original
values are diagnostic, NOT correctness passes.

**Chapter 9 independent test ledger:** 79/79 CPU-oracle shape/
quantization cases for nine original examples, 6/6 shapes for a
*separate corrected* calibration analogue, and 7/7 GPU max(abs)
reduction checks. Do not equate 85 passed mixed cases with
numerical correctness of all ten original CUDA examples.
The original calibration signed INT8 affine quantize/dequantize
path is still not independently validated.

### Chapter 9 — consolidated verification boundary

**On actual GB10 (SM121), 2026-12-21:** all ten original
examples compiled and completed their own runtime smoke tests.
Nine unchanged originals have passed a total of **79/79
independent CPU-oracle shape/path cases** (32 INT8/packed-INT4,
16 granularity, 26 modes, 5 illustrative AWQ GEMV).
Another **7/7** bitwise GPU reduction checks passed.
A **separate corrected** full-dataset calibration analogue passed
**6/6** independent CPU-oracle shapes. Original
`calibrator.cu` scale computations were tested only as
diagnostics and are incorrect for general input.

Do not count the corrected calibration as validation of the
original, or confuse mixed-case totals with a benchmark.
Original calibration affine INT8 semantics, arbitrary scale
precision and device-only kernel performance remain open.


## Chapter 11 — native CUTLASS 79a first checkpoint (source-only, 2026-12-21)

The original Chapter 11 examples are hardware-specific:
Hopper `sm_90a` and data-center Blackwell `sm_100a`
CUTLASS example 72a are **not interchangeable** with the
DGX Spark GB10 `sm_121`. Preserve these untouched.

`9_cutlass/gb10/run.py` builds NVIDIA upstream CUTLASS
`79a_blackwell_geforce_nvfp4_bf16_gemm` explicitly targeting
SM121 via `CUTLASS_NVCC_ARCHS=121a` and requires an actual `Disposition: Passed`
verification marker rather than trusting exit status alone.
The initial pin is CUTLASS v4.6.0, CUDA 13.x. No GB10 build
or GPU execution result has yet been reported for this test.

```bash
python3 9_cutlass/gb10/run.py --compile-only
python3 9_cutlass/gb10/run.py --skip-build
```

See [9_cutlass/gb10/README.md](9_cutlass/gb10/README.md)
for dependency setup and interpretation. FP4 performance
benchmarks and parity with original SM100 72a remain pending.


**First compilation diagnostic:** CUDA 13.0.88 / CUTLASS 4.6.0
CMake configuration for bare `CUTLASS_NVCC_ARCHS=121` succeeded,
but target 79a was absent. The upstream example 79 CMake only
registers for `120a|120f|121a`. A follow-up runner change uses
`121a` and checks target availability; hardware retry pending.


### CUTLASS tools include-path fix (2026-12-21)

CUTLASS 4.6.0's example 79a includes
`cutlass/util/command_line.h` from
`tools/util/include/cutlass/util/command_line.h`.
The parent `examples/CMakeLists.txt` links the interface target
`cutlass_tools_util_includes` into examples; this target and its
include directory are created only with `CUTLASS_ENABLE_TOOLS=ON`.
The first SM121a build was blocked at the missing header when the
runner configured `CUTLASS_ENABLE_TOOLS=OFF`.
The runner now enables tools during configure but still builds only
`79a_blackwell_geforce_nvfp4_bf16_gemm`, avoiding a full tools build.
The revised build **has not yet been rerun on GB10**.


**Initial 79a device run (2026-12-21):** the upstream binary was
successfully built and launched on DGX Spark, but terminated with
**SIGABRT (signal 6)** at M=N=K=1024, iterations=0.
The prior wrapper used `subprocess.run(check=True)` with captured
stdout/stderr, so it raised before printing the underlying error.
This is a **runtime failure, not a correctness pass**; the cause
has not yet been established. A diagnostic-only follow-up prints
upstream output even on nonzero/signal termination and preserves
strict `Disposition: Passed` checking. No kernel behavior altered.


**79a runtime assertion diagnosis (2026-12-21):** the upstream binary
prints `ERROR : Arch conditional MMA instruction used without targeting
appropriate compute capability. Aborting.` This originates in the
CUTLASS cooperative-kernel architecture guard and represents a runtime
failure, **not** a numerical comparison. A similar issue is reported
in NVIDIA/cutlass#2820 for SM120 and CUDA 13.0.88. The new
`9_cutlass/gb10/probe_arch.py` independently compiles a minimal CUDA
SM121a kernel and reports `__CUDA_ARCH__` and
`__CUDA_ARCH_FEAT_SM121_ALL` as observed in the device pass.
The probe is **source-only** until executed on GB10; it is not a
workaround for upstream CUTLASS instruction selection.


**SM121a root cause isolated from real GB10 results (2026-12-21):**
The standalone `nvcc -arch=sm_121a` kernel passed:
`CUDA_ARCH=1210 SM121_ALL=1 SM120_ALL=0`. However,
CUTLASS 79a's `flags.make` showed `compute_121/sm_121`
(no `a`), matching its runtime guard failure. CUTLASS v4.6.0
caches `CUTLASS_NVCC_ARCHS_ENABLED` independently of the
requested `CUTLASS_NVCC_ARCHS`; changing only the latter
on an existing build retained the initial `121` value.
A source-only runner fix now configures **both** variables as
`121a` and verifies the effective cache and generated build flags.
The corrected 79a GPU run subsequently **passed** at 1024³.


### Chapter 11 — first verified CUTLASS NVFP4 GEMM on GB10

**Real DGX Spark GB10, 2026-12-21:** NVIDIA CUTLASS 4.6.0
upstream example 79a compiled and executed with CUDA 13.0.88,
`sm_121a` architecture-specific device code, and
M=N=K=1024, `--iterations=0`. Output:

```text
Disposition: Passed
GB10 CUTLASS 79a NVFP4/BF16: correctness PASS M=1024 N=1024 K=1024
```

The independent architecture probe also passed
(`CUDA_ARCH=1210 SM121_ALL=1 SM120_ALL=0`). The earlier abort
was traced to a stale effective CMake architecture cache:
`CUTLASS_NVCC_ARCHS_ENABLED=121` despite requested
`CUTLASS_NVCC_ARCHS=121a`. Setting both to `121a`
resolved the first tested runtime correctness path.

**Scope:** one NVFP4/BF16 GEMM correctness configuration, not
an exhaustive shape matrix, an FP4 performance benchmark,
or validation of the original Hopper/SM100 book examples.
The CUDA sources remain unchanged.


### Chapter 11 — 4096³ CUTLASS NVFP4 hardware timing (2026-12-21)

User-executed on NVIDIA DGX Spark GB10 (CUDA 13.0.88, CUTLASS
4.6.0, SM121a target), upstream NVIDIA example 79a unchanged:

```text
--m=4096 --n=4096 --k=4096 --iterations=20
Disposition: Passed
Problem Size: 4096x4096x4096
Avg runtime: 0.422962 ms
GFLOPS: 324944
GB10 CUTLASS 79a NVFP4/BF16: correctness PASS M=4096 N=4096 K=4096
```

**324.944 TFLOPS (≈0.325 PFLOPS)** is based on the upstream
`2*M*N*K` dense GEMM operation count. The correctness check
passed at this shape; the timing reflects the original CUTLASS
example's average GPU GEMM loop over **20 iterations**. This
is not an end-to-end LLM or batched decoding benchmark, nor a
multi-run median, confirmed peak, comparison to cuBLAS, or
validation of all possible matrix layouts/shapes.


See the [Chapter 11 GB10 size sweep](9_cutlass/gb10/README.md) for the four verified shapes and the unexplained 8192³ performance regression.

**Measured on GB10, 2026-12-21:** 4/4 upstream CUTLASS 79a NVFP4/BF16 GPU/reference checks passed (1024³, 2048³, 4096³, 8192³); peak **328.320 TFLOPS** at 4096³ (0.418613 ms). At 8192³, average time **11.6361 ms** and throughput **94.4911 TFLOPS**. These are single-sweep 20-iteration averages, not repeated-run statistics or model-level inference measurements. The earlier independent 4096³ result was **324.944 TFLOPS**.

### Chapter 1 — GB10 unified-memory vector-add validation (2026-12-21)

The user confirmed successful compilation and execution on a real
DGX Spark GB10 of **both** new `0_vecadd/gb10/` examples:

- `vecadd_managed.cu`: `cudaMallocManaged`, no explicit `cudaMemcpy`.
- `vecadd_system.cu`: ordinary `malloc` accessed from the kernel
  after checking `cudaDevAttrPageableMemoryAccess`; no explicit copy.

Each example checks the full 1,048,576-element output and requires
successful kernel launch and synchronization. **2/2 reported hardware
correctness passes.** Full terminal logs and independent timings were
not supplied, so this is not a GPU bandwidth or performance result.
All original `0_vecadd` book programs remain unchanged.
