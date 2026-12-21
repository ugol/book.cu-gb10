# Chapter 11 — CUTLASS on DGX Spark (GB10 / SM121)

This folder adds a **separate native SM121 checkpoint** for Chapter 11
without altering the original Hopper (`sm_90a`) or data-center
Blackwell (`sm_100a`) teaching kernels.

## Why CUTLASS example 79a?

NVIDIA CUTLASS example **79a_blackwell_geforce_nvfp4_bf16_gemm**
is an NVFP4 input / BF16 output GEMM that explicitly supports
SM120 and **SM121**. This makes it a better first GB10 checkpoint
than attempting to compile the chapter's B200-only example 72a
with `sm_121`, or silently rewriting the Hopper examples.

CUTLASS **v4.6.0** is the initial tested-*source selection* for
this runner, **not yet validated on the user's actual GB10**.
The build script configures `CUTLASS_NVCC_ARCHS=121a`, uses
CUDA 13.x, and builds only example 79a. CUTLASS v4.6.0's
`examples/79_blackwell_geforce_gemm/CMakeLists.txt` only registers
79a for architecture strings `120a`, `120f`, or **`121a`**:
plain `121` configures successfully but silently omits the target. It does not substitute
the original B200 binary or claim performance parity.

## First run on nvidio

```bash
cd ~/src
git clone --depth 1 --branch v4.6.0 https://github.com/NVIDIA/cutlass.git

cd ~/src/book.cu-gb10

# Check only compilation first:
python3 9_cutlass/gb10/run.py --compile-only

# If compilation succeeds, verify GPU output:
python3 9_cutlass/gb10/run.py --skip-build

# Alternate valid shapes:
python3 9_cutlass/gb10/run.py --skip-build --m 1024 --n 512 --k 1024
```

If you already have NVIDIA CUTLASS installed elsewhere, pass
`--cutlass /absolute/path/to/cutlass`. The build defaults to
`9_cutlass/gb10/build-79a/` and parallel jobs default to **2**
to avoid large template compilation memory spikes on the Spark.
Use `--build-dir` to direct artifacts elsewhere. Do not copy
an SM100 or SM90 binary into this build directory.

The runner checks that CMake registered target 79a before building,
and requires an explicit **`Disposition: Passed`**
line from the upstream example's CPU/GPU verification. It
intentionally rejects successful exit codes lacking that marker,
because upstream example 79a returns success without running its
kernel on unsupported toolchains/devices. With
`--iterations 0`, the first runtime checkpoint checks correctness
without interpreting kernel performance.

To measure later, pass `--iterations 10`; distinguish the
reported upstream example timing from a comparable
device-only performance study.

## Status and boundaries

| Path | GB10 status |
| --- | --- |
| Book `9_cutlass/unofficial/` Hopper SM90a examples | Original preserved; unverified on SM121 |
| Book `9_cutlass/official/` examples | Architecture-specific originals preserved |
| Book `9_cutlass/fp4/` CUTLASS example 72a SM100a | B200-only configuration; **not** a GB10 FP4 proof |
| Separate NVIDIA example 79a compiled for SM121 | **GB10 verified at one shape; broader validation pending** |
| Example 79a GPU numerical verification | **Pending GB10 run** |
| GB10 performance comparison with cuBLAS and original kernels | **Not measured** |

Chapter 10 is intentionally skipped because true multi-GPU
scaling cannot be established with one DGX Spark.

## References

- [CUTLASS C++ GEMM API](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/gemm_api.html)
- [NVIDIA CUTLASS example 79a](https://github.com/NVIDIA/cutlass/blob/main/examples/79_blackwell_geforce_gemm/79a_blackwell_geforce_nvfp4_bf16_gemm.cu)
- [CUTLASS release notes](https://docs.nvidia.com/cutlass/4.6.0/CHANGELOG.html)


### Fix for a missing 79a target

If CMake configuration succeeds but `cmake --build` says
`No rule to make target '79a_blackwell_geforce_nvfp4_bf16_gemm'`,
it means the previous runner configured plain SM121 (`121`)
while the CUTLASS example requires the architecture-specific
variant **`121a`**. The corrected runner reconfigures the
existing build directory using `121a` (no deletion needed).

```bash
python3 9_cutlass/gb10/run.py --compile-only
python3 9_cutlass/gb10/run.py --skip-build
```

**Historical build issue now resolved on actual GB10.**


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


### First runtime result: SIGABRT, not yet validated

After the `121a` and CUTLASS tools-header fixes, the upstream 79a
binary built and launched on the real GB10. At M=N=K=1024 and
`--iterations=0`, it terminated with **SIGABRT (signal 6)**.
The original Python wrapper had captured stdout/stderr but used
`check=True`, losing the actual diagnostic text. The updated
runner prints all captured output **before** reporting an error.
This change is diagnostic-only; it does not assert or fix the CUDA
failure. The hardware correctness status remains **FAIL/unknown cause**.

To inspect the underlying failure:

```bash
python3 9_cutlass/gb10/run.py --skip-build

# Or run the executable directly (no wrapper/output capture):
9_cutlass/gb10/build-79a/examples/79_blackwell_geforce_gemm/79a_blackwell_geforce_nvfp4_bf16_gemm \\
  --m=1024 --n=1024 --k=1024 --iterations=0
```

If the original program still aborts with no useful text, capture
`gdb --batch -ex run -ex bt --args <binary> --m=1024 --n=1024
--k=1024 --iterations=0` for the failing stack trace. A signal
termination must never be treated as a numerical correctness pass.


### Diagnose the architecture-conditional MMA abort

The original CUTLASS 79a device run prints:

```text
ERROR : Arch conditional MMA instruction used without targeting
appropriate compute capability. Aborting.
```

This originates in CUTLASS v4.6.0's cooperative GEMM kernel
(`include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_cooperative.hpp`),
whose device preprocessor guard requires appropriate architecture
features. A similar failure was reported for SM120 CUTLASS
examples under CUDA 13.0.88 in
[NVIDIA/cutlass#2820](https://github.com/NVIDIA/cutlass/issues/2820).
Do **not** disable that guard or assume the root cause without
checking the actual emitted code.

First, compile and execute a minimal **non-CUTLASS** device probe:

```bash
python3 9_cutlass/gb10/probe_arch.py
```

It prints the detected GPU, device compilation `__CUDA_ARCH__`,
and whether `__CUDA_ARCH_FEAT_SM121_ALL` is defined in
an independently compiled kernel using `nvcc -arch=sm_121a`.
Expect `CUDA_ARCH=1210` and `SM121_ALL=1` for the expected
architecture-feature path. A passing probe **does not prove**
that the CUTLASS binary contains the same device-code target.

Check the actual CUTLASS 79a compilation flags:

```bash
grep -E 'gencode|generate-code|121a|121' \\
  9_cutlass/gb10/build-79a/examples/79_blackwell_geforce_gemm/CMakeFiles/79a_blackwell_geforce_nvfp4_bf16_gemm.dir/flags.make

cuobjdump --list-elf \\
  9_cutlass/gb10/build-79a/examples/79_blackwell_geforce_gemm/79a_blackwell_geforce_nvfp4_bf16_gemm
```

The first command should show code generation for `sm_121a`;
`cuobjdump` shows embedded GPU code objects. Neither inspection
alone certifies correct feature code generation. Provide the
probe and flag output before proposing an upstream source-level fix.

**Historical failure:** the early build aborted because it compiled
plain `sm_121` rather than `sm_121a`. The independent probe passed
on the real GB10; the corrected build later passed one 1024³ GEMM.
See the validation result below.


### Confirmed SM121a build-cache cause (GB10 results)

The independent architecture probe **passed** on actual GB10:

```text
GPU NVIDIA GB10, compute capability 12.1
DEVICE CUDA_ARCH=1210 SM121_ALL=1 SM120_ALL=0
PASS: NVCC sm_121a device code reports SM121_ALL
```

But the generated CUTLASS 79a `flags.make` still contained:

```text
--generate-code=arch=compute_121,code=[sm_121]
--generate-code=arch=compute_121,code=[compute_121]
```

**Why:** CUTLASS 4.6.0 stores the effective target in a
separate CMake cache entry `CUTLASS_NVCC_ARCHS_ENABLED`,
initialized once from `CUTLASS_NVCC_ARCHS`. When the same
build directory was reconfigured from `121` to `121a`,
the enabled cache entry kept the original `121`. The example
was registered, but device code lacked SM121a features.

The updated runner configures **both** entries explicitly:

```text
-DCUTLASS_NVCC_ARCHS=121a
-DCUTLASS_NVCC_ARCHS_ENABLED=121a
-DCMAKE_CUDA_ARCHITECTURES=121a
```

It checks the resulting cache and Make-generated device flags
for `sm_121a` **before** compiling. Existing builds can be
reconfigured; there is no need to delete the directory.

```bash
python3 9_cutlass/gb10/run.py --compile-only
python3 9_cutlass/gb10/run.py --skip-build
```

**Status: verified on actual GB10 (2026-12-21) at M=N=K=1024.**
After the cache fix, upstream 79a returned `Disposition: Passed`.
The original CUTLASS kernel is untouched.


## Hardware validation — 21 December 2026

The complete original upstream NVIDIA CUTLASS 4.6.0 example
`79a_blackwell_geforce_nvfp4_bf16_gemm` compiled and executed
successfully on the NVIDIA DGX Spark GB10 (SM121, CUDA 13.0.88).
The corrected CMake configuration must set all three variables:

```text
CUTLASS_NVCC_ARCHS=121a
CUTLASS_NVCC_ARCHS_ENABLED=121a
CMAKE_CUDA_ARCHITECTURES=121a
```

**Actual device correctness output:**

```text
+ .../79a_blackwell_geforce_nvfp4_bf16_gemm --m=1024 --n=1024 --k=1024 --iterations=0
  Disposition: Passed
GB10 CUTLASS 79a NVFP4/BF16: correctness PASS M=1024 N=1024 K=1024
```

This is one real GPU/host reference verification for a
**1024×1024×1024 NVFP4-input/BF16-output GEMM** with zero timed
iterations. The earlier `SIGABRT` was resolved by fixing the
cached effective architecture target; the original upstream
CUDA example was **not modified**. Additional 4096³ numerical verification and one timed measurement
have since passed (see below). Other dimensions, repeated benchmarks,
and profiling remain unverified. Earlier build/runtime failures in this document
are historical diagnostics, not the current status.

Next numerical sizes (not yet reported as passed):

```bash
python3 9_cutlass/gb10/run.py --skip-build --m 1024 --n 512 --k 1024
python3 9_cutlass/gb10/run.py --skip-build --m 2048 --n 1024 --k 1024
```


## Hardware benchmark — 4096³ NVFP4/BF16 (2026-12-21)

Real DGX Spark GB10 (SM121a), CUTLASS v4.6.0 example 79a,
CUDA 13.0.88, 20 timed iterations:

```bash
python3 9_cutlass/gb10/run.py --skip-build \\
  --m 4096 --n 4096 --k 4096 --iterations 20
```

```text
  Disposition: Passed
  Problem Size: 4096x4096x4096
  Avg runtime: 0.422962 ms
  GFLOPS: 324944
GB10 CUTLASS 79a NVFP4/BF16: correctness PASS M=4096 N=4096 K=4096
```

Reported **324,944 GFLOPS = 324.944 TFLOPS ≈ 0.325 PFLOPS**,
with FLOPs counted as `2*M*N*K` for one dense GEMM. This
is the original CUTLASS example's average timed GEMM loop,
not model inference throughput or an end-to-end workload.
The original program's reference comparison passed before
profiling. This is a **single reported 20-iteration measurement**,
not a multi-run median, sustained system peak, power-normalized
result, or evidence of speedup against cuBLAS/other precisions.
No CUDA source modifications were necessary.


## Chapter 11 — GB10 four-shape NVFP4 sweep (2026-12-21)

Actual DGX Spark GB10 (SM121a), NVIDIA CUTLASS v4.6.0 upstream
79a NVFP4/BF16 GEMM; `--iterations=20` per shape:

| M=N=K | Avg kernel loop time | GFLOPS | TFLOPS | Original reference |
| ---: | ---: | ---: | ---: | --- |
| 1024 | 0.0151104 ms | 142120 | 142.120 | Passed |
| 2048 | 0.0632112 ms | 271785 | 271.785 | Passed |
| 4096 | 0.418613 ms | 328320 | **328.320** | Passed |
| 8192 | 11.6361 ms | 94491.1 | 94.4911 | Passed |

**All 4/4 original GPU/reference verification checks passed**
for these square dimensions. The 4096³ point peaks at
**328.320 TFLOPS**, and the 8192³ measurement falls to
**94.4911 TFLOPS** (about **71.2% below** the 4096³
throughput). Doubling N from 4096 to 8192 multiplies the
mathematical work by 8 but observed runtime by ~27.8.
This is a **real, unexplained performance regression in this
single sweep**, not evidence of an identified cause.

The reported figures are upstream `2*N^3` dense GEMM
GFLOPS / 1000, averaged over 20 timed iterations, **not**
model-level inference throughput, repeated-run medians,
or guaranteed hardware peaks. The earlier independent 4096³
measurement was **0.422962 ms / 324.944 TFLOPS**; retain
both observations rather than silently replacing one with
the other. The original book and upstream CUTLASS CUDA
sources remain unchanged.

**Next diagnostic:** repeat sizes in reverse or shuffled order,
record GPU clocks, power, and temperature and check whether
the 8192³ slowdown reproduces. If it does, profile occupancy,
memory traffic, and kernel launch/resource behavior before
attributing the issue to a particular bottleneck.
