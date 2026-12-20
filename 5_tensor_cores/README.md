### GB10 Chapter 7: confirmed compiler resource usage (2026-12-20)

A real DGX Spark SM121 `--ptxas` run compiled every Chapter 7 GB10
device kernel and reported the following resources:

| Kernel | Registers/thread | Shared memory | Spill loads/stores |
| --- | ---: | ---: | ---: |
| GB10 K8 replacement | 40 | 4 KiB | 0 / 0 |
| K9 cooperative WMMA | 63 | 32 KiB | 0 / 0 |
| K10 large tile | 96 | 28 KiB | 0 / 0 |
| K11 synchronous control | 96 | 28 KiB | 0 / 0 |
| K11 `cp.async` | **100** | 28 KiB | 0 / 0 |
| K12 maximum tiles | **162** | 32 KiB | 0 / 0 |
| Original Chapter 7 K8 | 66 | 40 KiB | 0 / 0 |

All reported stack frames were 0 B. K12's register demand per CTA
is 162×256 = **41,472**, versus K11's 100×128 = **12,800**
(before register-allocation granularity), or **3.24×**.
This supports register pressure as a plausible occupancy constraint
for K12. **No register spills were reported**; the measured K12
slowdown cannot be blamed on observed compiler spills. Active
occupancy and stall causes remain unmeasured.

The diagnostic invocation of K11 async at 1024³ passed numerical
validation and achieved **61.54 µs / 34.894 TFLOPS**.
The `--ptxas` build compiled all kernel variants but executed
only the selected K11 kernel. Other timing comparisons come from
the previous non-diagnostic benchmarks.

The next diagnostic step, if profiling is available on GB10,
is to measure K11/K12 active warps, occupancy and relevant
stall counters using Nsight Compute before attributing the
difference to a specific bottleneck.

---

## GB10 Chapter 7 controlled K11 comparison (validated)

A new `gb10/k11_sync_control.cuh` isolates the K11 experiment better
than comparing async K11 to the previously verified K10. It follows
the K11 computation and data layout: 64×128 C output tiles, four warps,
BK=32, two alternating shared input panels, eight FP32 WMMA accumulator
fragments per warp, and the same warp-private FP32 output scratch.

The **control replaces per-thread 16-byte `cp.async` transfers with
ordinary blocking global-to-shared element copies**. Both versions use
the same cooperative operand mapping, buffers and CTA synchronization
points. The control completes next-panel copies before performing WMMA;
the asynchronous version issues them before WMMA and waits after.
The compiler may produce different load/store instructions and scheduling,
so the difference measures the practical benefit of the complete
async-staging strategy, not *copy/compute overlap alone*.

| Variant | Matrix tile | BK | Shared input buffers | Loading |
| --- | --- | --- | --- | --- |
| `--kernel 11-gb10` | 64×128 | 32 | 2 | asynchronous `cp.async` |
| `--kernel 11-sync` | 64×128 | 32 | 2 | normal synchronous CUDA loads/stores |

### Validation and performance

```bash
cd ~/src/book.cu-gb10
source pyenv/bin/activate
python 5_tensor_cores/gb10/run.py --size 256
python 5_tensor_cores/gb10/run.py --size 512
python 5_tensor_cores/gb10/run.py --size 1024 --iters 5
```

The `all` comparison includes K11 asynchronous and the new
K11 synchronous control, checking each against the same FP32 GEMM
reference *before* timing.

### Register and spill analysis

```bash
python 5_tensor_cores/gb10/run.py --size 1024 --kernel 11-gb10 --ptxas 2>&1 | tee /tmp/gb10-k11-ptxas.log
python 5_tensor_cores/gb10/run.py --size 1024 --kernel 12-gb10 --ptxas 2>&1 | tee /tmp/gb10-k12-ptxas.log
```

`--ptxas` rebuilds the extension under a distinct module name with
`-Xptxas=-v` and verbose output. Identify the demangled/mangled kernel
names for `gb10_k11_double_buffered_wmma`,
`gb10_k11_sync_control_wmma` and `gb10_k12_max_tiles_wmma` in
the compiler diagnostics; compare registers/thread, spill stores,
spill loads and shared-memory usage. The extension includes all
kernels, regardless of `--kernel` selection, so one compilation
should generally report all three. No profiling results have yet
been collected. Keep in mind that a different module build
can shift benchmark behavior, and use non-ptxas builds for
the primary steady-state comparison.

**Status: validated on NVIDIA DGX Spark GB10 (SM121), 2026-12-20.**
The new synchronous control successfully compiled and passed strict
elementwise FP32-reference checks at all three sizes. Across eight
implementations, **24/24 numerical checks passed**. Original
Hopper WGMMA/TMA kernels remain untouched.

### K11 asynchronous versus matched synchronous benchmark

| Shape | Async median | Sync median | Async throughput | Sync throughput | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256³ | 10.31 µs | 18.51 µs | 3.255 TFLOPS | 1.813 TFLOPS | **1.80×** |
| 512³ | 16.50 µs | 34.42 µs | 16.273 TFLOPS | 7.798 TFLOPS | **2.09×** |
| 1024³ | 64.41 µs | 105.75 µs | 33.341 TFLOPS | 20.306 TFLOPS | **1.64×** |

Both paths report FP32-reference relative RMSE of 0.000207286,
0.0002071334 and 0.0002076602 at 256³, 512³ and 1024³.
The matched experiment confirms a substantial practical advantage
for K11's async staging. It cannot alone partition that advantage
between useful copy/compute overlap, differences in memory
instructions, and compiler scheduling.

**Still pending:** collection of `--ptxas` diagnostics for register
count / spills and Nsight Compute measurements for K11 and K12.
No profiling attribution is claimed from CUDA-event timings.

---

## GB10 Chapter 7 K12 — maximum-tile WMMA analogue (validated)

The book's original K12 uses Hopper WGMMA/TMA with a 128×256×64
block tile. Its original files remain **untouched** and cannot be
compiled for GB10 SM121 as-is. The GB10-specific
`gb10/k12_max_tiles_wmma.cuh` preserves the **128×256 output tile**
but uses warp-level WMMA and per-thread `cp.async` instead.

| Parameter | K11 GB10, verified | K12 GB10, verified |
| --- | --- | --- |
| Output tile | 64×128 | **128×256** |
| Warps/block | 4 | **8** |
| Output per warp | 32×64 | **64×64** |
| FP32 WMMA accumulators per warp | 8 | **16** |
| BK / K-panel depth | 32 | **16** |
| Input buffers | Two, `cp.async` | Two, `cp.async` |
| Shared memory/block | 28 KiB | **32 KiB** |
| Inputs / accumulation / output | FP16 / FP32 / FP16 | FP16 / FP32 / FP16 |

Eight warps cooperate to stage 128×16 A and 16×256 B panels into
shared memory, double-buffered to permit prefetching the next panel
while the current panel is used by WMMA. Each warp independently
computes a 64×64 C region, and a warp-private 16×16 FP32 scratch
is reused to convert results to FP16 at the final store.

The 16 FP32 WMMA accumulators per warp may impose significant
**register pressure** and lead to spills or lower occupancy.
This is intentional as an educational resource-limit experiment:
the larger tile is not guaranteed to be faster than K11. K11 uses
BK=32, so the benchmark changes output-tile size, warp count and
reduction depth—not just one parameter.

The initial kernel supports only contiguous row-major FP16 operands:
positive M divisible by 128, N divisible by 256, K divisible by 16.
It is intended for sizes 256³, 512³ and 1024³.

```bash
cd ~/src/book.cu-gb10
source pyenv/bin/activate
python 5_tensor_cores/gb10/run.py --size 256
python 5_tensor_cores/gb10/run.py --size 512
python 5_tensor_cores/gb10/run.py --size 1024 --iters 5
python 5_tensor_cores/gb10/run.py --size 1024 --kernel 12-gb10
```

The runner validates numerical output against the FP32 GEMM reference
with `atol=rtol=0.005` before recording warmed-up CUDA-event timings.
For compiler resource details, build with `-Xptxas=-v` and inspect
register count and spill loads/stores; compare with K11.

**Status: validated on NVIDIA DGX Spark GB10 (SM121), 2026-12-20.**
K12 compiled and passed numerical checks at 256³, 512³ and 1024³.
Across seven implementations, **21/21 numerical checks passed**.
This is warp-level WMMA, not native Hopper WGMMA/TMA.

### Measured K11 versus K12

| GEMM shape | K11 median | K12 median | K11 TFLOPS | K12 TFLOPS |
| --- | ---: | ---: | ---: | ---: |
| 256³ | 10.31 µs | **21.88 µs** | 3.255 | 1.533 |
| 512³ | 16.88 µs | **38.38 µs** | 15.906 | 6.995 |
| 1024³ | 61.76 µs | **71.16 µs** | 34.771 | 30.178 |

K12 FP32-reference relative RMSE: 0.000207286 (256³),
0.0002071334 (512³), and 0.0002076602 (1024³); matches
K11 and cuBLAS at tested output precision. K11 is **1.15×**
faster at 1024³ and **2.27×** faster at 512³.

K12 may suffer higher register demand (16 vs 8 accumulator
fragments per warp), reduced occupancy, different K-panel depth,
or scheduling overhead. These remain untested explanations:
benchmark results alone do not identify a bottleneck. Use
`-Xptxas=-v` and Nsight Compute for resource/stall analysis.

**Chapter 7 GB10 adapted paths:** original K7/K8 and GB10
educational analogues K9–K12 all compiled and passed at the three
tested matrix sizes. Original Hopper WGMMA/TMA K9–K12 remain
incompatible as-is with SM121.

---

## GB10 Chapter 7 K11 — double-buffered asynchronous copies (validated)

The original book's K11 adds Hopper **TMA-based asynchronous loads**
to WGMMA. The GB10 version is a **separate SM121 educational analogue**,
`gb10/k11_async_wmma.cuh`, which uses the supported
`cp.async.cg.shared.global` instruction to copy 16-byte segments from
global memory to shared memory **while WMMA consumes a different panel**.

The original K11 WGMMA/TMA kernel is untouched and not compiled on GB10.

| Property | K10 GB10 (verified) | K11 GB10 (unverified) |
| --- | --- | --- |
| CTA output tile | 64×128 | 64×128 |
| Cooperative warps | 4 | 4 |
| K-panel depth | 64 | **32** |
| Shared input buffers | One A/B panel | **Two A/B panels, ping-pong** |
| Copy operation | Ordinary synchronous CUDA loads | **`cp.async` 16-byte global-to-shared** |
| Synchronization | CTA barriers | `cp.async.commit_group`, `cp.async.wait_group 0`, CTA barriers |
| Compute | FP32-accumulated warp WMMA | FP32-accumulated warp WMMA |
| Final output | FP16 | FP16 |
| Shared memory per CTA | ~28 KiB | ~28 KiB |

K11 first prefetches panel 0, waits for completion and synchronizes
all four warps. At each reduction iteration it issues copies of the
**next** A/B panel to the alternate buffer, computes WMMA on the
current panel, and then waits and synchronizes before consuming the
next panel. The synchronization is necessary because each thread's
`cp.async.wait_group` only waits for copies issued by that thread;
the CTA barrier makes all threads' completed panel data safe for
collective WMMA reads.

K11 uses BK=32 so that *two* input panels fit in 28 KiB of total
static shared memory, including the warp-private FP32 output scratch.
K10 uses BK=64 and synchronous loads. Consequently **a K10/K11
benchmark does not isolate asynchronous-copy benefits alone**:
reduction depth and staging also change.

Constraints for this initial 16-byte-aligned implementation:
positive M divisible by 64, N divisible by 128, K divisible by 32;
contiguous, row-major FP16 inputs and output. Partial output
tiles and K tails are not implemented. Test on SM121 and compare
against the original cuBLAS and verified K9/K10 paths using
the same random inputs and FP32 reference.

```bash
cd ~/src/book.cu-gb10
source pyenv/bin/activate
python 5_tensor_cores/gb10/run.py --size 256
python 5_tensor_cores/gb10/run.py --size 512
python 5_tensor_cores/gb10/run.py --size 1024 --iters 5
python 5_tensor_cores/gb10/run.py --size 512 --kernel 11-gb10
```

The runner applies strict `torch.allclose(atol=0.005, rtol=0.005)`
against FP32 reference **before** its warmed-up CUDA-event benchmark.
The original K8 uses a separately documented FP16-accumulation
numerical guard.

**Status: validated on NVIDIA DGX Spark GB10 (SM121), 2026-12-20.**
K11 compiled and passed accuracy checks at 256³, 512³ and 1024³.
**18/18 checks passed** across K7, both K8 paths, K9, K10 and K11.
Native Hopper WGMMA/TMA remain unsupported on SM121.

### K11 measured performance

| GEMM size | K10 median | K11 median | K10 throughput | K11 throughput |
| --- | ---: | ---: | ---: | ---: |
| 256³ | 28.44 µs | **10.32 µs** | 1.180 TFLOPS | **3.252 TFLOPS** |
| 512³ | 52.56 µs | **16.46 µs** | 5.108 TFLOPS | **16.309 TFLOPS** |
| 1024³ | 143.69 µs | **61.80 µs** | 14.946 TFLOPS | **34.750 TFLOPS** |

K11 uses FP32 WMMA accumulators and produces FP16 output; its
relative RMSE against the FP32 reference was 0.000207286,
0.0002071334 and 0.0002076602 for the respective sizes, matching
cuBLAS at the reported output precision. The K11/K10 throughput
speedup reaches **2.33× at 1024³** and **3.19× at 512³**.

These benchmarks establish the end-to-end K11 kernel's improvement,
not the *isolated* benefit of cp.async overlap. K11 also changes
BK=64 to BK=32 and stages memory differently. To attribute the
gain scientifically, benchmark a matched synchronous BK=32 control
and inspect Nsight counters. The original Hopper K11 stays blocked.

---

## GB10 Chapter 7 K10 analogue — larger cooperative WMMA tiles

The original Chapter 7 K10 uses Hopper-specific WGMMA with larger tiles.
On GB10 SM121 we provide a **separate educational analogue** in
`gb10/k10_larger_wmma.cuh`; original Hopper source is unchanged.

Compared with the GB10 K9 analogue:

| Property | K9 GB10 analogue | K10 GB10 analogue |
| --- | --- | --- |
| Output tile | 64×64 | **64×128** |
| Cooperative warps | 4 (128 threads) | 4 (128 threads) |
| K panel depth | 64 | 64 |
| Output per warp | 32×32 | **32×64** |
| WMMA 16×16 accumulators per warp | 4 | **8** |
| Inputs/output | FP16 | FP16 |
| Accumulation | FP32 | FP32 |
| Shared A panel | 8 KiB | 8 KiB |
| Shared B panel | 8 KiB | 16 KiB |

K10 also differs from K9 in **output staging**: instead of keeping a
full FP32 output tile in shared memory, it uses independent 16×16 FP32
scratch for each warp, converts each finished accumulator fragment to
FP16 and stores directly into global C. This keeps total static shared
memory around 28 KiB, avoiding a large 32 KiB full output scratch plus
operand panels. Because of the output-staging difference, K9-versus-K10
is **not** a strictly single-variable tile-size experiment.

It uses synchronous CTA operand staging and warp-level WMMA;
**no Hopper WGMMA/TMA instructions or asynchronous pipeline**.
The kernel requires positive M divisible by 64, N divisible by 128,
and K divisible by 16; the final BK=64 reduction tile is zero padded.

### Run and benchmark on DGX Spark

```bash
cd ~/src/book.cu-gb10
source pyenv/bin/activate
python 5_tensor_cores/gb10/run.py --size 256
python 5_tensor_cores/gb10/run.py --size 512
python 5_tensor_cores/gb10/run.py --size 1024 --iters 5
python 5_tensor_cores/gb10/run.py --size 512 --kernel 10-gb10
```

By default the runner compares K7, both K8 implementations, K9, and
K10 on **identical random FP16 operands**. For K10, a strict elementwise
check against an FP32 reference (`atol=0.005, rtol=0.005`) must
pass before performance is measured. Raw-pointer CUDA-event timing
excludes compilation but includes Python/extension dispatch.

**Status: validated on NVIDIA GB10 (SM121), 2026-12-20.**
K10 compiled and passed elementwise FP32-reference checks at
256³, 512³ and 1024³. Across the five implementations and
three sizes, **15/15 numerical checks passed**. The original
Hopper WGMMA K10 remains unsupported as-is.

### Measured K10 results

| GEMM shape | K9 GB10 median | K10 GB10 median | K9 throughput | K10 throughput |
| --- | ---: | ---: | ---: | ---: |
| 256³ | 18.66 µs | **28.36 µs** | 1.799 TFLOPS | 1.183 TFLOPS |
| 512³ | 43.08 µs | **54.36 µs** | 6.231 TFLOPS | 4.938 TFLOPS |
| 1024³ | 193.48 µs | **143.69 µs** | 11.099 TFLOPS | 14.945 TFLOPS |

At 1024³, K10 provides **1.35× throughput** relative to K9 while
preserving FP32-accumulated numerical precision; at 256³ and 512³,
K9 remains faster. K10's relative RMSE versus the FP32 reference is
0.000207286, 0.0002071334 and 0.0002076602 at the respective
sizes—equivalent to cuBLAS at the tested FP16 output precision.
The original book's FP16-accumulated K8 reaches **21.315 TFLOPS**
at 1024³ but with higher relative RMSE (0.001180992).

These are warmed-up CUDA-event results, not Nsight counter or
instruction-level measurements. K10 also modifies output staging;
we cannot attribute the performance crossover exclusively to tile
size without a controlled experiment or profiler results.

---

## GB10 Chapter 7 K9 analogue — cooperative warp-level WMMA (pending)

The original Chapter 7 K9 uses **Hopper-only WGMMA and TMA** to
compute a 64×64 output tile with a 128-thread warp group. On GB10
SM121 the original device code is preserved and **not executed**.
The GB10-specific `gb10/k9_cooperative_wmma.cuh` is a *conceptual
analogue*, not an instruction-for-instruction replacement.

The analogue uses four warps (128 threads) per CTA to cooperate on a
64×64 output tile. All threads stage 64×64 FP16 A and B panels into
shared memory, synchronize, and each warp computes its own 32×32
region using four 16×16×16 **warp-level WMMA** operations. FP32
accumulators remain live across K panels; results are rounded once
to FP16 at output. There is **no** Hopper WGMMA, TMA, asynchronous
pipeline, or warp-group-level MMA instruction in this implementation.

- Requirement: positive M,N multiples of 64, K multiple of 16
  (trailing K panel zero-padded to the next multiple of 64).
- Inputs and output: contiguous row-major FP16 matrices.
- Validation: compare to the FP32 matrix-product reference with
  `torch.allclose(atol=0.005, rtol=0.005)` *before* timing.
- The previous K7 and K8 implementations remain available for
  apples-to-apples measurements on identical inputs.

From the repository root:

```bash
source pyenv/bin/activate
python 5_tensor_cores/gb10/run.py --size 256
python 5_tensor_cores/gb10/run.py --size 512
python 5_tensor_cores/gb10/run.py --size 512 --kernel 9-gb10
```

All four benchmark paths are run by default: original cuBLAS K7,
GB10 FP32 WMMA K8 replacement, original FP16 WMMA K8, and new
cooperative FP32 WMMA K9 analogue. `--kernel 9-gb10` isolates the
last path; the original Hopper K9–K12 are still excluded.

**Status:** the GB10-specific K9 WMMA analogue successfully compiled,
ran, and passed numerical checks at 256³ and 512³ on actual GB10 SM121.
This does **not** make the original Hopper WGMMA kernel compatible.

### Measured K9 results on GB10 (2026-12-20)

| Shape | K7 original cuBLAS | K8 GB10 FP32 WMMA | K8 original FP16 WMMA | K9 cooperative FP32 WMMA |
| --- | ---: | ---: | ---: | ---: |
| 256³ | 7.648 TFLOPS | 5.390 TFLOPS | 1.617 TFLOPS | 1.769 TFLOPS |
| 512³ | 43.896 TFLOPS | 10.881 TFLOPS | 6.953 TFLOPS | 6.225 TFLOPS |

**8/8 checks passed** across four implementations and two sizes.
K9's FP32-reference relative RMSE was **0.000207286** at 256³
and **0.0002071334** at 512³. K9's 512³ median was **43.12 µs**,
compared with **24.67 µs** for the GB10 WMMA replacement (1.75×
slower). Despite greater operand reuse within a CTA, the four-warp
shared-memory approach is not faster at these tested sizes. The
precise bottleneck is unconfirmed without further Nsight profiling.
The original WGMMA K9–K12 remain architecture-incompatible as-is.

---

> **DGX Spark / GB10 (SM121) port status:** the original Chapter 7 K9–K12
> use Hopper-specific WGMMA and are not directly executable on GB10.
> A separate, correctness-first GB10 bootstrap runs original chapter K7
> (cuBLAS) plus an explicitly labeled replacement for chapter K8 (WMMA).
> The replacement reuses the Chapter 6 WMMA kernel already validated
> on GB10; it is **not** a validation of the original Chapter 7 K8.
> The Chapter 7 GB10 baseline runner has now **compiled and passed on actual GB10 hardware** at 256³ and 512³.

## Testing the book's original WMMA K8 on GB10

The original K8 verification milestone compared these **three** paths; the
current GB10 runner also includes K9–K12 analogues and the K11
synchronous control:

| Runner function | Implementation | Accumulator | Status |
| --- | --- | --- | --- |
| `kernel_7_raw` | Original Chapter 7 cuBLAS baseline | FP32 | Validated on GB10 |
| `kernel_8_raw` | GB10-compatible Chapter 6 WMMA replacement | FP32 | Validated on GB10 |
| `kernel_8_original_raw` | **Original Chapter 7 K8**, unchanged device implementation from `kernels/8_wmma.cuh` | **FP16** | **Validated on GB10 at 256³ and 512³** |

The original K8 uses 128×128 block tiles with 256 CUDA threads/block,
shared-memory operand staging and FP16 WMMA accumulator fragments.
Unlike the replacement, its accumulated sums are rounded in FP16.
It is intentionally checked against the same random-input FP32
reference with separate, weaker (but explicit) FP16 error limits
(relative RMSE ≤ 0.03 and maximum absolute error ≤ 0.05 for the
runner's scaled random input). The FP32-accumulated paths retain
their strict elementwise tolerance.

```bash
python 5_tensor_cores/gb10/run.py --size 256
python 5_tensor_cores/gb10/run.py --size 512
```

All three passed their initial correctness checks on real GB10 hardware.
The original Hopper WGMMA/TMA exercises remain excluded from this runner,
but separately labeled GB10 WMMA analogues K9–K12 have been validated.

| Original-K8 verification | K7 cuBLAS | K8 GB10 FP32 | Original K8 FP16 |
| --- | ---: | ---: | ---: |
| 256³ throughput | 7.637 TFLOPS | 5.375 TFLOPS | 1.622 TFLOPS |
| 512³ throughput | 43.736 TFLOPS | 10.877 TFLOPS | 6.936 TFLOPS |
| 256³ relative RMSE | 0.0002072858 | 0.000207286 | 0.0006061868 |
| 512³ relative RMSE | 0.0002071334 | 0.0002071334 | 0.0008431571 |

**6/6 initial checks passed** across three kernels and two sizes.
Original K8's FP16 accumulation gives greater error than the two
FP32-accumulated baselines; the result passes the documented FP16 guard.

---

## Running the initial GB10 Chapter 7 exercises

From the repository root, with the ARM64 CUDA-enabled PyTorch environment:

```bash
source pyenv/bin/activate
python 5_tensor_cores/gb10/run.py --size 256
python 5_tensor_cores/gb10/run.py --size 512 --iters 20
```

The current runner JIT-compiles original cuBLAS K7 and WMMA K8,
the GB10 FP32 WMMA K8 replacement, GB10 WMMA analogues K9–K12,
and the matched K11 synchronous control for `sm_121`, **not**
the Hopper WGMMA/TMA headers. FP16 operands/output are used,
with FP32 accumulation in GB10 custom paths and FP16 accumulation
in original K8. Every path checks numerical accuracy against the
FP32 reference using an accumulation-appropriate tolerance
before median warmed-up CUDA-event timings.

The alternative WMMA kernel operates on positive matrix dimensions
divisible by 16. The original K8 and Hopper K9–K12 source code is untouched.
Original K8 validation and the separately labeled SM121 WMMA
counterparts for K9–K12 have been completed for tested shapes.

### Measured DGX Spark results (2026-12-20)

| Shape | K7 original cuBLAS | K8 GB10 WMMA replacement |
| --- | ---: | ---: |
| 256³ | **4.34 µs**, 7.727 TFLOPS | 6.24 µs, 5.375 TFLOPS |
| 512³ | **6.09 µs**, 44.046 TFLOPS | 24.68 µs, 10.879 TFLOPS |

Both passed the strict elementwise FP32-reference accuracy test at both
sizes (**4/4 checks**). The 512³ reference relative RMSE was
~0.0002071334 for both. The GB10-specific adapter linking issue was
fixed in PR #37; these tests verify the corrected extension loads.
This table is an **earlier two-kernel baseline**, before the original
K8 and GB10 K9–K12 counterparts were added. It does not report
later Chapter 7 benchmark results, which appear above.

---

# Chapter 7: Tensor Core Programming

This chapter covers tensor core programming, moving beyond manual CUDA core optimizations to hardware-accelerated matrix operations.

## Overview

After optimizing GEMM with CUDA cores in chapter 6 (`4_optim/gemm`, kernels 0-6), this chapter introduces **tensor cores** - specialized hardware units designed specifically for matrix multiply-accumulate operations.

## Structure

```
5_tensor_cores/
    ├── kernels/
    │   ├── 7_cublas_tc.cuh                 # cuBLAS with Tensor Cores enabled
    │   ├── 8_wmma.cuh                      # WMMA (Warp Matrix Multiply Accumulate)
    │   ├── 9_wgmma.cuh                     # WGMMA (Warp Group MMA)
    │   ├── 10_wgmma_larger_tiles.cuh       # WGMMA with larger tile sizes
    │   ├── 11_wgmma_async_loads.cuh        # WGMMA with async memory operations
    │   ├── 12_wgmma_max_tiles.cuh          # WGMMA maximizing tile sizes
    │   ├── all_kernels.cu                  # Kernel implementations
    │   ├── all_kernels.cuh                 # Kernel headers
    │   └── wgmma/                          # Helper utilities
    │       ├── benchmark_helpers.cuh
    │       ├── layout_utils.cuh
    │       ├── wgmma_basic_fp16.cuh
    │       ├── wgmma_larger_tiles_fp16.cuh
    │       ├── wgmma_async_loads_fp16.cuh
    │       └── wgmma_max_tiles_fp16.cuh
    ├── wrapper.cpp                         # PyTorch C++ extension
    ├── main.py                             # Benchmark script
    └── Makefile                            # Build configuration
```

## Kernel Progression

### 7. cuBLAS with Tensor Cores
- **Architecture:** Volta+ (sm_70+)
- **Precision:** FP16 input → FP32 accumulate
- **Level:** Library call (zero-effort tensor cores)
- **API:** cuBLAS with `CUBLAS_TENSOR_OP_MATH` mode
- **Why:** Shows the baseline performance with tensor cores enabled

### 8. WMMA (Warp Matrix Multiply Accumulate)
- **Architecture:** Ampere+ (sm_80+)
- **Precision:** FP16 input → FP32 accumulate
- **Level:** Warp-level operations (32 threads)
- **API:** High-level C++ intrinsics
- **Why:** Easiest entry point to tensor core programming

### 9. WGMMA (Warp Group MMA)
- **Architecture:** Hopper (sm_90)
- **Precision:** BF16 input → BF16 accumulate
- **Level:** Warp group operations (128 threads / 4 warps)
- **API:** PTX-level programming
- **Why:** Shows modern asynchronous tensor core programming

### 10-12. WGMMA Optimizations
- **10:** Larger tile sizes for better occupancy
- **11:** Asynchronous memory loads with TMA (Tensor Memory Accelerator)
- **12:** Maximum tile sizes pushing hardware limits

## Key Concepts Covered

1. **From CUDA Cores to Tensor Cores**
   - What gets automated: memory coalescing, register tiling, shared memory staging
   - What remains manual: kernel launch configuration, overall tiling strategy

2. **WMMA Programming Model**
   - Fragment loading and storing
   - Warp-level synchronization
   - Fixed 16×16×16 tile operations

3. **WGMMA Programming Model**
   - Warp group cooperation (4 warps = 128 threads)
   - Asynchronous operations and barriers
   - TMA integration for efficient memory movement
   - Dynamic tile size configuration

4. **Performance Characteristics**
   - When tensor cores win over CUDA cores
   - Break-even analysis for matrix sizes
   - Theoretical vs. achieved TFLOPS

## Comparison: CUDA Cores vs. Tensor Cores

| Aspect | CUDA Cores (Ch 4) | Tensor Cores (Ch 5) |
|--------|------------------|---------------------|
| **Optimization** | Manual tiling, vectorization | Hardware-accelerated MMA |
| **Code Complexity** | High (100+ LOC kernels) | Medium (intrinsics/PTX) |
| **Performance** | Good | Excellent (5-10x faster) |
| **Hardware** | All GPUs | Volta+ (V100, A100, H100) |
| **Use Case** | General compute | Matrix multiply dominant |

## Building and Running

The tensor core kernels follow the same structure as the CUDA core kernels in chapter 6:

```bash
cd 5_tensor_cores
make
uv run main.py
```

## Hardware Requirements

- **Kernel 7 (cuBLAS TC):** Requires Volta or later (V100, A100, H100)
- **Kernel 8 (WMMA):** Requires Ampere or later (A100, RTX 30/40 series)
- **Kernels 9-12 (WGMMA):** Requires Hopper (H100)

If you don't have the required hardware:
- Cloud options: Lambda Labs, CoreWeave, vast.ai
- Understand conceptually - the code teaches the programming model
- Chapter 11 (CUTLASS) shows library-based approach for newer hardware

## Learning Path

1. Start with kernel 7 (cuBLAS TC) - see the baseline performance
2. Progress to kernel 8 (WMMA) - learn manual tensor core programming
3. Advance to kernel 9 (WGMMA) - modern asynchronous programming
4. Study kernels 10-12 to understand optimization progression
5. Compare with chapter 6's manual CUDA core optimizations
6. Prepare for chapter 8 (Flash Attention) - fused tensor core operations
7. Look ahead to chapter 11 (CUTLASS) - production-ready tensor core programming

## Next Steps

- **Chapter 8 (Flash Attention):** Shows how to fuse multiple tensor core operations
- **Chapter 11 (CUTLASS):** Professional library for tensor core programming on Hopper (FP8) and Blackwell (FP4)

## Notes

- MMA (PTX-level, Volta) is covered conceptually but not implemented (complexity vs. WMMA)
- TCGen05 (Blackwell FP4) is covered in chapter 11 with CUTLASS
- Focus here is on understanding the programming model with minimal abstraction

