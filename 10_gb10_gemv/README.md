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
```

Arguments: M (rows), K (columns, **multiple of 64** for aligned packed
formats), iterations per sample, and kernel selector (`all`, `k1`…`k11`,
or `sweep`). Defaults: 8192, 8192, 30, all. M need not be a multiple of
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

See `kernels.cuh` for K1–K9, `native.cuh` for K10–K11,
`quant.h` for the encodings and `bench.cu` for the common runner.

This is not a guaranteed monotonic optimization ladder. K7 can have worse
activation-load patterns than K6, and the MMA path can lose to CUDA cores
for N=1. K4–K6 change precision. K9 changes activation precision too.
Compare same-format K1/K2/K3, K6/K7/K8 and K9/K10/K11 to isolate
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
  and validation are outside timed regions. K11 includes the partial
  computation **and** final reduction in its timed region.
- Effective weight GB/s includes scales but excludes activation,
  output, split-K workspace and cache effects. It is not a DRAM counter.
  GF/s denotes useful GEMV FLOPs (2*M*K, no padding multiplier).
  Speedup is relative to the first passing timed row in this invocation.
  `CTA` excludes K11's final reduction grid; `res.` is theoretical CTAs/SM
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

User-supplied `make check` output: GB10 SM 12.1, 48 SMs, 24 MiB L2.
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
