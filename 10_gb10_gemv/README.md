# GB10 optimization lab: quantized GEMV

A standalone, dependency-free (apart from CUDA and a C++17 compiler) extension
to the book. We optimize one operation: **y = A x**, where A is an M×K
row-major matrix, x is one vector of length K, and each output is a dot
product. This is representative of a projection in single-token LLM decoding.
This is not a full inference engine or a model quantizer.

**Status:** CPU format tests, generic SM121 compilation and native SM121a
compilation passed on DGX Spark. The user-provided `make check` run passed
**73/73 GPU reference checks** across small/tail-row shapes and scheduling
sweeps, including K10 and K11. Native K10/K11 output matched the decoded
NVFP4 reference exactly on these small tested inputs. The subsequent
8192 × 8192 run and sweep add 34/34 checks (107/107 cumulative).
Best measured native K11: four splits, 221.861 us, 170.15 effective weight
GB/s and 604.96 useful GFLOP/s. SASS inspection and Compute Sanitizer
checks remain pending. See [small-shape log](results/make-check-gb10.txt)
and [large-shape measurements](results/gemv-8192x8192.md).
K12 passes 40 CPU packing tests and both CUDA binaries compile on Spark.
The post-K12 `make check` run passed **95/95 GPU reference checks**
(including 16 K12 executions), and **10/10 matched layout bitwise comparisons**
across 20,554 output elements with zero mismatches. The 107 prior checks
precede K12 (202 passing GPU-reference executions cumulative, including
retests). See [K12 validation log](results/make-check-k12-gb10.txt).
The 8192 × 8192 K12 layout comparison adds 10/10 GPU-reference and
5/5 matched bitwise checks: 212 GPU-reference executions (including
retests) and 15 parity checks cumulative. K12 won every same-run
matched comparison (1.30–1.65×); best tiled 232.578 us, 162.31 effective
weight GB/s. The prior 221.861 us K11 absolute record remains faster
across runs, and the original baselines slowed markedly in the layout
run. See [K12 large-shape results](results/k12-layout-8192x8192.md).
Three repeated layout/standalone pairs add 33/33 reference and 15/15
bitwise checks (245 GPU-reference executions and 30 parity comparisons
cumulative, including retests). K10 is systematically slower in the
co-resident layout benchmark than standalone; see [repeat measurements and
allocation controls](results/k12-repeat-8192x8192.md). The subsequent
[control and isolated-layout runs](results/k12-isolated-8192x8192.md)
add 27/27 GPU-reference checks (11 K12) and 16/16 bitwise comparisons
(272 GPU-reference executions, 46 parity checks cumulative, including
retests). K10 slows after CPU prepacking, before any second device
weight allocation; the mechanism remains unverified. In isolated
forward/reverse runs, unsplit K12 is 1.16–1.17× faster than unsplit
K10 and matches tuned split-K K11 without a reduction launch. Best
K12: 223.862 us, 168.62 effective weight GB/s. The earlier 221.861 us
K11 result remains the absolute record. SASS inspection, profiling
and Compute Sanitizer remain pending.

## Setup and run

On GB10 with CUDA 13.x (no Python, PyTorch, cuBLAS or CUTLASS required):

```bash
cd 10_gb10_gemv
make cpu-test             # CPU-only format and mapping tests
make                      # generic CUDA kernels, -arch=sm_121
make native               # adds native FP4 MMA, compute_121a -> sm_121a
make check-generic        # CPU + generic GPU correctness checks
make check                # small GPU correctness matrix, including tail rows

./gemv 8192 8192 30 all
./gemv-native 8192 8192 30 all
./gemv-native 8192 8192 30 sweep
./gemv-native 8192 8192 30 layout  # matched K10/K11 vs K12 only
```

Arguments: M (rows), K (columns, **multiple of 64** for aligned packed
formats), iterations per sample, and kernel selector (`all`, `k1`…`k12`,
`sweep`, `layout`, `layout-control`, `layout-isolated`, or
`layout-isolated-reverse`). Defaults: 8192, 8192, 30, all. M need not be a multiple of
32 or 16. The generic binary has K1–K9 only. Native paths are explicitly
selected by building the separate architecture-specific binary; no silent
fallback to a different kernel. Override `ARCH` for compatible GPUs (FP8
CUDA support is needed for K5), or `NVCC_FLAGS` for compiler diagnostics.

The native build deliberately uses `-gencode=arch=compute_121a,code=sm_121a`
instead of `-arch=sm_121a`. NVCC's architecture-specific shorthand also
requests generic `compute_121` PTX, which cannot assemble the block-scaled
MMA instruction. See [NVCC 13.0: GPU architecture options](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-compiler-driver-nvcc/index.html#gpu-architecture-arch).

## Progression

| Stage | Weight representation | Activation | Mapping / optimization |
|---|---|---|---|
| K0 | FP32 | FP32 | CPU double-accumulated reference in `bench.cu` |
| K1 | FP32 | FP32 | One thread per row, scalar loads |
| K2 | FP32 | FP32 | One warp per row, coalesced loads and shuffle reduction |
| K3 | FP32 | FP32 | `float4` 128-bit loads, independent accumulators |
| K4 | FP16 | FP32 | `half2` packed loads, FP32 accumulation |
| K5 | FP8 E4M3 | FP32 | Native FP8 conversion to FP32 before FMA |
| K6 | INT4 + FP32 group scale | FP32 | One 32-bit packed word per lane, fused decode and dot product |
| K7 | Same INT4 | FP32 | One 128-bit load per lane for 32 weights, scale applied once |
| K8 | Same INT4 | FP32 | Same K7 kernel with an SM-count-limited grid and grid-stride traversal |
| K9 | NVFP4-style E2M1 + UE4M3 group scale | NVFP4 | Software decode and FP32 accumulation on CUDA cores |
| K10 | Same NVFP4 | Same NVFP4 | Native Blackwell warp MMA, 16 rows per warp |
| K11 | Same NVFP4 | Same NVFP4 | Parallel split-K and second reduction kernel; tune number of CTAs |
| K12 | Same NVFP4 bits, tile-interleaved | Same NVFP4 | Prepack four A fragments and scale words per warp tile; matched direct and split-K paths |

See `kernels.cuh` for K1–K9, `native.cuh` for K10–K12,
`quant.h` for the encodings, `mma_layout.h` for the K12 packer, and
`bench.cu` for the common runner.

This is not a guaranteed monotonic optimization ladder. K7 can have worse
activation-load patterns than K6, and the MMA path can lose to CUDA cores
for N=1. K4–K6 change precision. K9 changes activation precision too.
Compare same-format K1/K2/K3, K6/K7/K8 and K9/K10/K11/K12 to isolate
implementation improvements from quantization.

## Format and memory arithmetic

Each row is stored contiguously. K1–K5 use dense storage. INT4 uses
one FP32 scale for 32 values, and 8 nibbles per uint32_t. The encoded
values are offset-binary (value = nibble - 8), with symmetric quantization
to [-7,7]. For NVFP4, eight E2M1 values are stored per uint32_t and each
16 values share a positive finite E4M3 scale (one byte). The outer
tensor-level scale is fixed to 1; four group scales are packed in
one uint32_t per K=64 tile. This is a simple row-major lab layout,
not a checkpoint interchange format or cuBLASLt/CUTLASS swizzle.
K12 reorders these already-quantized words and scales into contiguous
warp tiles, zero padding only the last partial row tile. No quantization
parameters or decoded values change.

For M=K=8192 (weights plus scale metadata, excluding activation and output):

| Representation | Bits per weight incl. scale | MiB | Ideal read time at 273 GB/s |
|---|---:|---:|---:|
| FP32 | 32 | 256 | 983 us |
| FP16 | 16 | 128 | 492 us |
| FP8 | 8 | 64 | 246 us |
| INT4 group32 + FP32 scale | 5 | 40 | 154 us |
| NVFP4 group16 + UE4M3 scale | 4.5 | 36 | 138 us |

These are hypothetical DRAM-only weight-read times using the published
GB10 shared-memory bandwidth ceiling. They are **not measured timings**.
Hot-L2 shapes can exceed this effective-bandwidth estimate, and repeated
activation reads, partial outputs, conversion work and DRAM contention
can lower throughput. Increasing the matrix size beyond L2 is important.

## Why specialize for GB10?

The target Spark reports compute capability 12.1, 48 SMs, 32 lanes per warp,
1536 resident threads per SM and 24 resident CTAs per SM. A generic
128-thread CTA can have at most 12 resident CTAs/SM before other limits;
the actual resource limit is obtained with the CUDA occupancy API.
The 48-SM count is queried, not embedded in the code.

**Experiment 1 — coalescing versus vector loads**

```bash
./gemv 8192 8192 30 k1
./gemv 8192 8192 30 k2
./gemv 8192 8192 30 k3
```

K1 issues widely separated weight loads across adjacent threads. K2
assigns consecutive K elements to lanes. K3 reduces load instructions
without changing representation. Examine registers and global-load sectors.

**Experiment 2 — quantization versus arithmetic**

Compare K3, K4, K5, K6. INT4 must unpack nibbles and multiply by a scale;
smaller storage does not necessarily mean faster execution. None of these
versions uses tensor cores.

**Experiment 3 — grid scheduling**

```bash
./gemv 8192 8192 30 sweep
./gemv 4096 16384 30 sweep
```

The K8 sweep crosses 64/128/256/512 threads per block with
1/2/4/8 CTAs per physical SM (48/96/192/384 requested CTAs on GB10,
capped by the number of row tiles). CTA residency is not guaranteed;
the scheduler can place multiple blocks on one SM. Grid-stride looping
handles the remaining rows. K8's default 4×SM is a starting hypothesis,
not an asserted optimum.

**Experiment 4 — native warp FP4 Tensor Cores**

K10 targets the SM121a-supported block-scaled warp instruction:

```ptx
mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3
```

The instruction consumes 16×64 A, 64×8 B, with one scale per 16 K values,
and FP32 accumulators. The eight B columns contain copies of the same
vector. We keep only the first output column: seven eighths of the output
work are redundant, on purpose, to study the trade-off for GEMV. K9 and
K10 use identical packed weights and activations. K10 does **not** use
Hopper WGMMA or data-center Blackwell SM100 tcgen05.

In K10, a 128-thread CTA processes 64 matrix rows. At M=8192 this makes
128 CTAs, only ~2.7 CTAs per 48 SMs. K11 makes a second grid dimension
partitioning the K tiles (one warp still produces 16 rows), storing
partial output vectors, then sums partials in another launch. The
default targets roughly 8 CTAs/SM, capped at 16 splits and K/64;
`sweep` evaluates 2, 4, 8, 16 splits when they fit. This costs workspace,
extra read/write traffic and another launch. Benchmark both to find the
crossover, particularly for smaller M and larger K.

```bash
./gemv-native 8192 8192 30 sweep
./gemv-native 1024 16384 30 sweep
./gemv-native 16384 8192 30 all
```

**Experiment 5 — tile-interleaved native weights (K12)**

K10/K11 assemble each lane's four A registers using four scalar loads
from two rows of the row-major packed matrix. For K12 we build the same
registers ahead of time, in the order each MMA lane will consume them.

Each 16×64 A tile is a 576-byte, 16-byte-aligned record:

```text
tile[row_tile][k_tile]
  lane[ 0] = {a0,a1,a2,a3}  16 bytes
  lane[ 1] = {a0,a1,a2,a3}  16 bytes
  ...
  lane[31] = {a0,a1,a2,a3}  16 bytes
  scale[0..15]              64 bytes
                             ---------
                            576 bytes
```

With lane `l = 4*g + t` (g=0..7, t=0..3), its four words are:

| Register | Row within tile | K elements within tile |
|---|---:|---|
| a0 | g | 8t ... 8t+7 |
| a1 | g+8 | 8t ... 8t+7 |
| a2 | g | 32+8t ... 39+8t |
| a3 | g+8 | 32+8t ... 39+8t |

The scale words for row g and g+8 are interleaved as
`scale[2*g]` and `scale[2*g+1]`. Quad lanes 0 and 1 supply them to
the MMA with the same scale selectors as K10.

The intended result is one aligned 128-bit weight load per lane
and a contiguous 64-byte scale load across the active scale-provider
lanes. A complete warp weight fragment occupies sixteen 32-byte sectors,
versus up to 32 sector requests for the four disjoint scalar loads in
K10/K11 (assuming aligned rows and 32-byte sectors). The original
loads may reuse cache sectors, so this is not a prediction of DRAM
traffic or a guaranteed speedup. Verify actual vector load lowering
and memory-sector requests in SASS and profiling.

There is no storage overhead at M divisible by 16: 576 bytes per
1024 weights = 4.5 bits/weight including scales. For other positive M,
zero padding up to 15 rows ensures all MMA lanes can read safely.
The benchmark includes this physical tail padding in K12 weight bytes.
Activation layout, quantization, scale selectors, MMA, CTA geometry,
tile order within each split and reduction are otherwise identical.
Offline repacking is outside the kernel timings; deployment must
account for it if weights are frequently replaced.

Run matched comparisons with identical geometry and split boundaries
(1 direct; 2, 4, 8, 16 split-K when there are enough K tiles):

```bash
./gemv-native 8192 8192 30 layout
./gemv-native 4096 16384 30 layout
./gemv-native 16384 4096 30 layout
```

The mode checks every output against the decoded CPU reference **and**
compares the pre-timing GPU output of each row-major/tiled pair bitwise.
Any mismatch returns nonzero. `sweep` also includes the matched pairs.
`k12` runs only the tiled direct and default split-K variants; use
`layout` for the focused comparison and split sweep.
`make layout M=8192 K=8192 ITERS=30` is a shorthand.

CPU tests verify all original packed words and scale words are consumed
exactly once in reconstructed fragments, all padded words/scales are
zero and all 16-byte lane records are aligned, over 40 shapes.
The post-K12 hardware run passed all 16 K12 GPU-reference executions
and 10 matched-layout checks; 0/20,554 bitwise mismatches. On the
4097 × 512 case, unsplit K12 measured 11.184 us versus K10 13.184 us
(1.179×), with the same 40 registers and 12 theoretical resident CTAs/SM.
Small-shape measurements use two iterations and are launch/cache sensitive;
The subsequent [large-shape layout comparison](results/k12-layout-8192x8192.md)
passes 10 GPU-reference checks and five bitwise comparisons; K12 wins
all matched pairs, but a slower original baseline than in the earlier
sweep warrants a controlled repeat before drawing cross-run conclusions.
Instruction selection and profiling remain pending.

**Experiment 6 — isolate benchmark context**

K10 standalone and the co-resident layout benchmark repeatedly produce
different K10 timings. To avoid conflating this context effect with the
layout performance itself, run:

```bash
./gemv-native 8192 8192 30 layout-control
./gemv-native 8192 8192 30 layout-isolated
./gemv-native 8192 8192 30 layout-isolated-reverse
```

`layout-control` keeps K10's weight, scale, activation and output device
addresses fixed and measures K10 before CPU prepacking, after host
prepacking, after allocating (but not uploading) a second device weight
buffer, after uploading/releasing the host temporary, after running K12,
and after freeing the tiled allocation. The stage before allocation
is the control. This can localize the performance change, although
CPU activity, GPU clocks and time/order effects can still confound it.
Neither data format nor any CUDA kernel body changes.

The two isolated modes prepare both host weight representations up
front. They allocate/upload and time one GPU weight representation
at a time, free it, then allocate/upload/time the other. The reverse
mode changes the order. Activations and output remain allocated in
both phases. Both host representations remain alive (and can consume
physical LPDDR5X on this unified-memory system); device buffers are
exclusive. All tested splits and bytewise parity checks are retained.

Normal `layout` remains the original co-resident test for comparison.
Allocation, copying and packing stay outside the CUDA-event timing;
speedup is relative to the first passing row, so compare raw latencies
when testing the reverse order. All three diagnostics now pass on GB10.
Use the isolated modes as the preferred layout comparison, not the
co-resident speedups. The [control and isolated results](results/k12-isolated-8192x8192.md)
localize the anomaly to the interval after host packing and show that the
direct tiled kernel is competitive with tuned split-K. This is not a
causal attribution to a specific memory or clock mechanism.

## Validation and timing

- Deterministic inputs, varying magnitudes by row and quantization group,
  including zero groups, to catch errors in scale selection and fragment mapping.
- CPU double-accumulated reference using each kernel's decoded operands,
  checked before timing; the bound is `1e-5 + 2e-5*sum(abs(a_i*x_i))`.
  Non-finite results, uninitialized outputs and out-of-bound errors fail.
- Separate quantization error: reference-output normalized RMSE relative
  to the unquantized FP32 baseline. Large quantization error is not in
  itself a CUDA implementation error.
- 5 warmup executions and 3 CUDA-event samples. Each sample averages
  the requested iterations, and the median is reported. Input
  generation, quantization, reference computation, allocation, transfers
  and validation are outside timed regions. K12 offline packing is also
  outside timing. K11 and K12 split-K include the partial
  computation **and** final reduction in its timed region.
- Effective weight GB/s includes scales and K12 tail padding but excludes activation,
  output, split-K workspace and cache effects. It is not a DRAM counter.
  GF/s denotes useful GEMV FLOPs (2*M*K, no padding multiplier).
  Speedup is relative to the first passing timed row in this invocation.
  `CTA` excludes the split-K final reduction grid; `res.` is theoretical CTAs/SM
  from CUDA's occupancy API, not achieved occupancy. Registers are for the
  main kernel only.
- GPU failures produce nonzero exit status. CPU test includes all finite
  format round trips, rounding midpoints, exact nibble ordering, random
  packing and a CPU-side MMA fragment coverage test. This does not certify
  the GPU layout, instruction encoding or performance.

Run the GPU correctness matrix first and optionally use Compute Sanitizer:

```bash
make check
compute-sanitizer --tool memcheck ./gemv-native 129 192 1 all
compute-sanitizer --tool memcheck ./gemv-native 257 512 1 sweep
compute-sanitizer --tool initcheck ./gemv-native 129 192 1 all
compute-sanitizer --tool memcheck ./gemv-native 33 192 1 layout
compute-sanitizer --tool initcheck ./gemv-native 129 192 1 layout
```

Compiler resources and disassembly (clean/rebuild when flags change):

```bash
make clean
make native NVCC_FLAGS='-O3 -std=c++17 -lineinfo -Xptxas=-v'
cuobjdump --dump-sass gemv-native | less
```

If Nsight Compute is available, profile a selected variant:

```bash
ncu --set basic --kernel-name regex:k7_int4_vec --launch-skip 6 --launch-count 1 \
    ./gemv-native 8192 8192 3 k7
ncu --set basic --kernel-name regex:k12_mma_tiled --launch-skip 6 --launch-count 1 \
    ./gemv-native 8192 8192 3 layout
ncu --query-metrics
```

Check DRAM throughput, L2 hit rate, memory transactions, achieved
occupancy and instruction mix with the metrics available on the installed
version. Prefer a matrix that exceeds L2 for DRAM measurements. GB10 CPU
and GPU share LPDDR5X, so avoid other active workloads when timing.

The first version uses explicit CUDA allocations and copies outside
the timed section. Zero-copy/shared-memory CPU-to-GPU pipelines are a
separate future experiment; the chapter should not conflate transfer
time with device-only GEMV throughput.

## Initial GB10 device validation

User-supplied `make check` output (before K12 was added): GB10 SM 12.1, 48 SMs, 24 MiB L2.
Both binaries compiled; all CPU checks and GPU rows passed.

| Binary and mode | M × K | GPU PASS |
|---|---:|---:|
| Generic all | 17 × 64 | 9 |
| Generic all | 129 × 192 | 9 |
| Native all | 17 × 64 | 11 |
| Native all | 129 × 192 | 11 |
| Native all | 513 × 1024 | 11 |
| Native sweep | 1025 × 512 | 22 |
| Total | | **73** |

Four K10 and six K11 checks returned zero maximum absolute error against
the quantized CPU oracle. The output quantization NRMSE was nonzero versus
FP32 (for example 0.145 at 1025 × 512); exact kernel agreement does not
mean lossless quantization.

At 1025 × 512, K9/K10 measured 15.104/13.120 us, K11 with eight splits
14.384 us, and K7/K8 best 28.464/27.008 us. At 513 × 1024,
K9/K10/K11 measured 15.328/17.568/15.312 us; FP16 K4 was 10.480 us.
These are small, cache-resident, launch-sensitive tests with only two
iterations per sample, not a basis for selecting a production kernel.
The subsequent [8192 × 8192 benchmark and sweep](results/gemv-8192x8192.md)
used 30 iterations per sample and three samples; all 34 additional checks
passed. Four-way split-K was the observed optimum, 1.186× faster than
unsplit native MMA and 3.969× faster than the same-format CUDA-core
NVFP4 path in the sweep. The INT4 grid sweep did not improve K7; K7 itself
was substantially slower than K6. Retain all variants for teaching.

## References

- [CUDA 13.0.2 PTX ISA](https://docs.nvidia.com/cuda/archive/13.0.2/parallel-thread-execution/index.html):
  warp MMA m16n8k64 operand/accumulator layouts and block-scale selectors.
- [CUTLASS warp MMA API](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_api/cute_nvgpu_warp.html):
  supported SM120a/SM121a block-scaled E2M1/UE4M3 combinations.
- [DGX Spark specifications](https://www.nvidia.com/en-us/products/workstations/dgx-spark/).
