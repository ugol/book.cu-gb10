# CUTLASS Examples

CUTLASS-based GEMM examples from **Chapter 11** of the book. These build on top
of NVIDIA's [CUTLASS](https://github.com/NVIDIA/cutlass) library, which the
provided build scripts clone automatically.

## Subdirectories

| Directory | Description | GPU required |
|-----------|-------------|--------------|
| `unofficial/` | Hand-written single- and multi-GPU GEMM using the CUTLASS 3.x API (`single_gpu_gemm.cu`, `multi_gpu_gemm.cu`) | Hopper (`sm_90a`, e.g. H100) |
| `official/` | NVIDIA's official CUTLASS example kernels for reference | Hopper (`sm_90a`) |
| `fp4/` | Blackwell nvFP4 GEMM, isolating CUTLASS example 72a | Blackwell (`sm_100a`, e.g. B200) |

## Hardware note

These examples target specific architectures and will not run on older or
mismatched GPUs. The `unofficial/` and `official/` examples require Hopper
(`sm_90a`); the `fp4/` example requires Blackwell (`sm_100a`). No single GPU runs
all three, so treat the chapter as a hardware-specific tour rather than a set you
run end to end on one machine.

## Building

Each subdirectory contains its own scripts (`build.sh`, `single_gpu.sh`,
`multi_gpu.sh`) or `Makefile`. Start there, for example:

```bash
cd fp4
./build.sh        # clones CUTLASS and builds example 72a for Blackwell
./verify.sh       # correctness check
./benchmark.sh    # performance benchmark
```


## DGX Spark GB10 (SM121) — native CUTLASS checkpoint

The original Hopper `sm_90a` and B200 `sm_100a` examples
above are preserved. For DGX Spark, do **not** retarget
`fp4/build.sh` (CUTLASS 72a) to `sm_121`: that example targets
data-center Blackwell, not necessarily GB10's instruction and
shared-memory configuration.

A separate [GB10 test runner](gb10/README.md) builds the
upstream NVIDIA CUTLASS **example 79a**: a Blackwell GeForce
NVFP4 GEMM with documented support for SM121. This **passed numerical verification on the GB10 at 1024³
(2026-12-21)**.

```bash
git clone --depth 1 --branch v4.6.0 https://github.com/NVIDIA/cutlass.git ~/src/cutlass
python3 9_cutlass/gb10/run.py --compile-only
python3 9_cutlass/gb10/run.py --skip-build
```

The runner rejects a zero-exit-code no-op: a GPU correctness pass
requires the CUTLASS output to explicitly contain
`Disposition: Passed`. Performance and 72a-to-79a equivalence
are not claimed.


**CUTLASS v4.6.0 build fix:** example 79a requires
`CUTLASS_NVCC_ARCHS=121a` in CMake. Plain `121` does not
register its build target even though CMake configuration succeeds.
The GB10 runner now enforces the correct architecture and verifies
target registration before compilation. The 79a example subsequently compiled and passed on actual GB10.


**Verified hardware checkpoint (2026-12-21):** with
`CUTLASS_NVCC_ARCHS_ENABLED=121a` explicitly set to avoid a
stale CMake cache entry, the upstream CUTLASS 79a NVFP4/BF16
GEMM returned `Disposition: Passed` at M=N=K=1024,
`--iterations=0`. A second 4096³ shape subsequently passed and reported 324.944 TFLOPS
(0.422962 ms, 20 timed iterations). Other shapes and independently
repeated performance studies remain pending.


**Measured GB10 NVFP4 GEMM (2026-12-21):** original NVIDIA
CUTLASS 79a, SM121a, `4096³`, 20 iterations, reference
`Disposition: Passed`, average **0.422962 ms** and
**324.944 TFLOPS** (dense `2MNK` operation count). This is one
upstream timed GEMM benchmark, not an LLM inference result.


See the [Chapter 11 GB10 size sweep](gb10/README.md) for the four verified shapes and the unexplained 8192³ performance regression.

**Measured on GB10, 2026-12-21:** 4/4 upstream CUTLASS 79a NVFP4/BF16 GPU/reference checks passed (1024³, 2048³, 4096³, 8192³); peak **328.320 TFLOPS** at 4096³ (0.418613 ms). At 8192³, average time **11.6361 ms** and throughput **94.4911 TFLOPS**. These are single-sweep 20-iteration averages, not repeated-run statistics or model-level inference measurements. The earlier independent 4096³ result was **324.944 TFLOPS**.
