# Porting *CUDA for LLMs* to NVIDIA DGX Spark

**Status: 21 December 2026.** The port has verified GB10
execution paths through Chapter 9 (Quantization), with important
restrictions on the original calibration source. Remaining
chapters and architecture-specific instructions are tracked in
[COMPATIBILITY.md](COMPATIBILITY.md).

## Scope and principles

Target: Linux/AArch64, NVIDIA GB10 (SM121), one DGX Spark GPU
with unified system memory.

Keep the upstream example tree and its original teaching order.
Retain original book kernels intact when they are architecture-specific,
and add a clearly named SM121 analogue rather than presenting a
different programming model as a direct instruction-level port.
Do not change benchmark parameters solely to produce larger speedup
numbers. A compiled source file is **not hardware validated** until
the corresponding tests have run successfully on the Spark.

Use the following status vocabulary:

- **Verified on GB10**: actual GB10 compilation and numerical
  testing were reported, for the explicit shapes and conditions.
- **Source-only / unverified**: implementation exists but hasn't
  passed a GB10 runtime test.
- **Hardware-limited**: the demonstration requires other hardware
  or architecture-specific features not available on one Spark.

## Environment and build workflow

```bash
git clone https://github.com/ugol/book.cu-gb10.git
cd book.cu-gb10

bash gb10/check-environment.sh
make -C gb10 info
nvidia-smi
nvcc --version

make -C 0_vecadd NVCC_FLAGS='-O2 -arch=sm_121' run
make -C 1_naive run
```

For the verified Python extension runner configuration:

```bash
source pyenv/bin/activate  # if this local venv exists
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_capability())'

# SM121 PyTorch extension builds:
export TORCH_CUDA_ARCH_LIST=12.1
export MAX_JOBS=2
```

A CUDA-enabled **AArch64 PyTorch** build that recognizes SM121
is required for PyTorch extensions; `nvcc` alone is not enough.
The verified Spark environment used CUDA 13.x, Python 3.12
and PyTorch with CUDA support. Follow existing per-chapter scripts
for C++20 and CUDA compiler flags. `-arch=sm_121` requires
toolkit support for SM121, and architecture-specific PTX
must be checked separately.

## Verified progression

| Book chapter | Folder | Tested on GB10 | Notes |
| --- | --- | --- | --- |
| 2 — Basics | `0_vecadd/` | 3/3 tests | CUDA fundamentals |
| 3 — Naive primitives | `1_naive/` | 8/8 programs | Executables in `1_naive/bin/` |
| 4 — MNIST | `2_mnist/` | v1–v5 trained 10 epochs | v2/v3 use CPU implementations |
| 5 — Transformer | `3_transformer/` | 228/228 forward/backward checks; 6/6 gradient-stride; 100-step training and inference smoke | GB10 PyTorch C++/CUDA extensions |
| 6 — Optimization | `4_optim/` | GEMM K0–K13 28/28 exact-input checks; GEMV 5/5, LayerNorm 3/3, Softmax 5/5, TopK 3/3 | Not an exhaustive size/configuration matrix |
| 7 — Tensor Cores | `5_tensor_cores/` | 24/24 across eight paths and three shapes | Original K7/K8 plus separately labeled GB10 WMMA analogues K9–K12 and K11 sync control |
| 8 — Flash Attention | `6_flash/` | 12/12 across initial and larger sequence tests | Original naive/WMMA FA compile and pass numeric checks; race check outstanding |
| 9 — Quantization | `7_quant/` | 10/10 original smoke passes, 79/79 independent cases for nine originals; 6/6 corrected calibration shapes, 7/7 absmax reductions | Original calibration is diagnostic only; not mathematically validated |
| 10 — Distributed | `8_distributed/` | Hardware-limited | Multi-GPU exercise requires multiple GPUs |
| 11 — CUTLASS | `9_cutlass/` | CUTLASS v4.6.0 example 79a 4/4 GB10 square GEMMs pass | 20-iteration 4096³ 328.320 TFLOPS; 8192³ drops to 94.4911 TFLOPS, root cause unverified; original sources preserved |

See the [GB10 project README](README_GB10.md)
for quick-start commands and representative performance measurements.

## Chapter 7 — architecture-specific Tensor Cores

The upstream Hopper **WGMMA/TMA** implementations K9–K12
are preserved but are incompatible with SM121 as written.
The GB10 implementation adds **warp-level WMMA** educational
counterparts in `5_tensor_cores/gb10/`. These illustrate
related concepts without pretending that Hopper WGMMA or
TMA instructions execute on the GB10.

The GB10 Chapter 7 runner exposes original cuBLAS K7,
original WMMA K8, an FP32-accumulated WMMA K8 replacement,
GB10 WMMA K9–K12, and a matched K11 synchronous-load control.
The tested square GEMM sizes were 256³, 512³ and 1024³.

```bash
python 5_tensor_cores/gb10/run.py --size 256
python 5_tensor_cores/gb10/run.py --size 512
python 5_tensor_cores/gb10/run.py --size 1024 --iters 5
```

### Asynchronous staging control and compiler resources

K11 uses 64×128 output tiles, four warps, BK=32,
double-buffered shared input panels, per-thread `cp.async`,
and FP32 WMMA accumulation. The `11-sync` comparison uses
the same tiles, BK, warps and double-buffer geometry but
conventional synchronous global-to-shared loads.

```bash
python 5_tensor_cores/gb10/run.py --size 1024 --kernel 11-gb10
python 5_tensor_cores/gb10/run.py --size 1024 --kernel 11-sync
python 5_tensor_cores/gb10/run.py --size 1024 --kernel 11-gb10 --ptxas
```

At the tested shapes, K11 async was **1.80×, 2.09× and
1.64× faster** than the synchronous control (256³, 512³,
1024³). This measures the practical benefit of the complete
async-staging implementation; it does not isolate actual
copy/compute overlap from instruction selection or scheduling.

The SM121 `ptxas` report showed K11 async using **100
registers/thread**, K11 sync **96**, and K12 **162**, with
zero compiler-reported spills for these builds. K12 uses
128×256 output tiles and eight warps, which increases its
per-block register demand. Active occupancy and stalls
have **not** been measured. Do not equate high register
counts with proven spilling or a diagnosed bottleneck.

## Chapter 8 — original Flash Attention

The unchanged `6_flash/kernels/naive.cu` implementation
uses three stages and materializes an N×N score matrix.
The unchanged `6_flash/kernels/fa.cu` implements tiled
online-softmax attention with 16×16 WMMA. The original
`6_flash/main.py` hardcodes `TORCH_CUDA_ARCH_LIST="9.0"`,
so use the separate SM121 runner:

```bash
python 6_flash/gb10/run.py --kernel naive --seq-len 32
python 6_flash/gb10/run.py --kernel fa --seq-len 32
python 6_flash/gb10/run.py --seq-len 64 --batch-size 2 --heads 2

python 6_flash/gb10/run.py --seq-len 128
python 6_flash/gb10/run.py --seq-len 256
python 6_flash/gb10/run.py --seq-len 512
```

The runner uses deterministic contiguous FP32 inputs in
`[B,H,N,D]`, a PyTorch FP32 noncausal attention reference,
and strict shape/finite/allclose checks **before** timing.

Reported GB10 validation: **12/12 numerical checks passed**
across six tested configurations. Original WMMA FA remains
numerically accurate at N=128, 256 and 512 but is
**3.76×, 4.68× and 6.26× slower**, respectively, than the
original naive path for B=H=1 and D=64.

Attention timings currently include the original PyTorch
forward-wrapper overhead, input dtype conversions and
scratch allocation, not isolated device-kernel execution.
The original FA kernel's WMMA shared-memory behavior
has **not** been independently race checked. A numerical
PASS is not evidence that concurrent stores are race-free.

**Proposed next experiment:** create a separately labeled GB10
Flash Attention kernel that launches one block per query tile
instead of iterating all query tiles inside one block per head.
Keep online softmax, validate against a common FP32 reference,
and report full forward and device-kernel-only times separately.

## Chapter 9 — original examples and corrected calibration

All ten original `7_quant/*.cu` programs built and completed runtime
smoke tests on GB10. Independent numerical testing is narrower:
**79/79 cases** across nine original examples, plus **7/7**
bitwise GPU-vs-CPU absolute-maximum reduction checks. An additional
**6/6 shapes** verify the corrected GB10 full-input min/max and actual
nearest-rank absolute p95 calibration against a CPU reference.

The original calibration code is still **diagnostic only**.
Its one-CTA launch samples just 256 elements, its min/max uses
signed integer atomic comparisons of negative float bit patterns,
and its so-called percentile is 95% of a maximum, not the
empirical 95th percentile. The corrected version is separate;
neither its passes nor the original smoke test validates original
affine signed-INT8 calibration semantics.

```bash
python3 7_quant/gb10/run.py --all
python3 7_quant/gb10/test_quant.py
python3 7_quant/gb10/test_granularity.py
python3 7_quant/gb10/test_modes.py
python3 7_quant/gb10/test_awq.py
python3 7_quant/gb10/test_calibration.py
```

See [7_quant/gb10/README.md](7_quant/gb10/README.md) for the matrix,
exact coverage, tolerances and limitations. These checks are
correctness tests, **not device-only performance benchmarks**.

## Chapter 11 — CUTLASS on SM121

Do not change the original Chapter 11 Hopper SM90a or
data-center Blackwell SM100a implementation architectures in place.
A separate [GB10 native example 79a runner](9_cutlass/gb10/README.md)
builds NVIDIA CUTLASS with `CUTLASS_NVCC_ARCHS=121` and requires
the upstream GPU/CPU verification marker to pass. The first
checkpoint **passed on hardware** at M=N=K=1024 on 2026-12-21.

```bash
python3 9_cutlass/gb10/run.py --compile-only
python3 9_cutlass/gb10/run.py --skip-build
```

## Hardware constraints and remaining chapters

- **Hopper WGMMA/TMA:** preserve original code; an SM121
  WMMA/cp.async analogue is not a literal port.
- **SM100/SM100a CUTLASS examples:** preserve original
  FP4/TCGen05-specific implementations and supply explicitly
  labeled SM121-compatible alternatives where supported.
- **Chapter 10 NCCL/MPI multi-GPU:** one DGX Spark cannot
  validate a multi-GPU demonstration. Preserve source;
  test on additional GPUs and audit AArch64 dependency paths
  before claiming support.
- **Chapter 9 quantization:** original sources compile and run, and
  nine original examples passed independent numerical checks.
  The original calibration kernels are flawed; a separate
  corrected GB10 implementation passed 6/6 CPU-oracle shapes.
  Device-only performance benchmarks and original calibration
  quantize/dequantize semantics remain outstanding.

## Testing and review checklist

For every independently runnable path:

1. Build on a **real** DGX Spark using the intended SM121
   toolkit and CUDA-enabled Python environment.
2. Run reference/correctness tests on at least two sizes,
   keeping expected dtypes and layout explicit.
3. Enforce documented absolute/relative tolerances and
   check shapes and finite outputs; do not time failed kernels.
4. Distinguish CUDA device-kernel measurements from
   end-to-end wrapper timing, especially when allocations,
   copies or conversions occur in the wrapper.
5. Warm up and repeat measurements; record medians,
   sample ranges, exact shapes, compiler flags and relevant
   GPU/toolchain information.
6. Run sanitizer/race checks for kernels with cooperative
   shared-memory access. Numerical correctness is not a
   substitute for synchronization verification.
7. For performance claims, capture `ptxas` registers,
   static shared memory and spill data; use profiling before
   attributing bottlenecks to occupancy, bandwidth or stalls.
8. Update `COMPATIBILITY.md`, the chapter README and
   the GB10 overview with tested status versus hypotheses.

## Next milestones

- Finish the Chapter 8 correctness/race investigation and
  build a GB10-specific query-tile-parallel Flash Attention
  implementation.
- Diagnose the original Chapter 9 calibration affine INT8 semantics;
  benchmark validated quantization paths if performance claims are needed.
- Add appropriate Chapter 11 CUTLASS alternatives.
- Document and validate Chapter 10 distributed training only
  on suitable multi-GPU hardware.

## Chapter 3 executable location

The eight Chapter 3 executables live in `1_naive/bin/`,
avoiding conflicts with source directories such as
`transpose/`, `gemm/` and `softmax/`.
Run `make -C 1_naive run`, `make -C 1_naive run_gemm`
or execute `./1_naive/bin/gemm` directly.


**Chapter 11 CUTLASS 79a CMake note:** The Blackwell GeForce
example is registered only for `120a`, `120f`, or `121a`.
For GB10 configure with `CUTLASS_NVCC_ARCHS=121a`, not bare
`121`; otherwise CMake silently omits the target. Hardware
compile and numerical verification **passed at 1024³** after
setting the separate cached effective architecture variable
`CUTLASS_NVCC_ARCHS_ENABLED=121a`. More shapes remain pending.


**Chapter 11 hardware validation:** CUTLASS v4.6.0 upstream
79a NVFP4/BF16 GEMM ran on DGX Spark GB10, CUDA 13.0.88,
compiled as `sm_121a`. At M=N=K=1024 with zero timing
iterations, the example reported `Disposition: Passed`.
This verifies one numerical configuration, not performance or
all Chapter 11 variants. No original CUDA kernel was changed.


**Chapter 11 measured GEMM (2026-12-21):** unchanged upstream
CUTLASS 79a compiled for SM121a passed numerical verification
at 4096³ and reported 0.422962 ms average across 20 iterations,
324.944 TFLOPS by `2MNK` counting. This is one CUTLASS GEMM
measurement, not an end-to-end inference benchmark. The earlier
1024³ reference check also passed. Other shapes and repeated
performance runs remain unverified.


See the [Chapter 11 GB10 size sweep](9_cutlass/gb10/README.md) for the four verified shapes and the unexplained 8192³ performance regression.

**Measured on GB10, 2026-12-21:** 4/4 upstream CUTLASS 79a NVFP4/BF16 GPU/reference checks passed (1024³, 2048³, 4096³, 8192³); peak **328.320 TFLOPS** at 4096³ (0.418613 ms). At 8192³, average time **11.6361 ms** and throughput **94.4911 TFLOPS**. These are single-sweep 20-iteration averages, not repeated-run statistics or model-level inference measurements. The earlier independent 4096³ result was **324.944 TFLOPS**.
