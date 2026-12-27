# CUDA for LLMs — NVIDIA DGX Spark / GB10 adaptation

This repository is a fork of [Infatoshi/book.cu](https://github.com/Infatoshi/book.cu),
companion code for Elliot Arledge's *CUDA for LLMs*. It retains the
original teaching progression and sources. Port-specific code, runners,
and tests are added separately where appropriate.

**Target:** NVIDIA DGX Spark, GB10 GPU (SM121), Linux/AArch64,
CUDA 13.x, CUDA-enabled PyTorch, single GB10 GPU with unified memory.

**Status (21 December 2026):** Chapters **2–7 have verified core
GB10 execution paths**; Chapter **8 (Flash Attention) has both
original implementations validated on tested inputs**; Chapter
**9 (Quantization)** has ten original runtime smoke passes,
independent tests across nine original examples, and a
separate corrected calibration implementation validated on GB10.
This is not a claim that every chapter feature, kernel shape,
or performance path is universally supported.

## Chapter-by-chapter progress

| Chapter | Source directory | GB10 status |
| --- | --- | --- |
| 2 — CUDA basics | `0_vecadd/` | **Verified:** 3/3 standalone tests |
| 3 — Naive primitives | `1_naive/` | **Verified:** 8/8 standalone programs; executables in `bin/` |
| 4 — MNIST | `2_mnist/` | **Verified training:** v1–v5 for 10 epochs; v2/v3 are CPU examples |
| 5 — Transformer | `3_transformer/` | **Verified core paths:** 228/228 forward/backward parity and 6/6 gradient-stride checks; matched 100-step training and inference smoke |
| 6 — Optimization | `4_optim/` | **Verified examples:** GEMM K0–K13 (28/28 exact-input checks), GEMV 5/5, LayerNorm 3/3, Softmax 5/5, TopK 3/3 |
| 7 — Tensor Cores | `5_tensor_cores/` | **Verified:** original cuBLAS K7 and WMMA K8; separate GB10 WMMA analogues K9–K12; matched K11 synchronous control; 24/24 checks across eight paths and three matrix sizes |
| 8 — Flash Attention | `6_flash/` | **Verified initial paths:** unchanged original naive FP32 and WMMA Flash Attention; 12/12 checks across six tested configurations; race checking pending |
| 9 — Quantization | `7_quant/` | **Verified scope:** 10/10 original build/runtime smoke; 79/79 CPU-oracle cases across nine originals; 6/6 corrected-calibration shapes, 7/7 absmax reductions. Original calibration math remains defective |
| 10 — Distributed | `8_distributed/` | Multi-GPU lessons require more than one GPU; not testable end-to-end on one Spark |
| 11 — CUTLASS | `9_cutlass/` | **GB10 verified:** CUTLASS 4.6.0 79a NVFP4/BF16: 4/4 correctness PASS (1024³–8192³), peak 328.320 TFLOPS at 4096³; unexplained 8192³ slowdown; original SM90/SM100 examples preserved |

See [COMPATIBILITY.md](COMPATIBILITY.md) for precise test coverage,
architectural restrictions, measured performance and open questions.

## Environment and quick start

```bash
git clone https://github.com/ugol/book.cu-gb10.git
cd book.cu-gb10

bash gb10/check-environment.sh
make -C gb10 info
nvcc --version
nvidia-smi

# Activate your CUDA-enabled Python 3.12 environment if configured:
source pyenv/bin/activate
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_capability())'

# Chapters 2 and 3:
make -C 0_vecadd NVCC_FLAGS='-O2 -arch=sm_121' run
make -C 1_naive run
```

For PyTorch extensions, the runner uses
`TORCH_CUDA_ARCH_LIST=12.1` and `MAX_JOBS=2` by default.
The Python environment must have a CUDA-enabled **AArch64** PyTorch
build that recognizes the GB10 device. An installed CUDA toolkit
alone is insufficient.

## Chapter 7 — Tensor Core validation

```bash
python 5_tensor_cores/gb10/run.py --size 256
python 5_tensor_cores/gb10/run.py --size 512
python 5_tensor_cores/gb10/run.py --size 1024 --iters 5

# Compare the matched K11 asynchronous and synchronous designs:
python 5_tensor_cores/gb10/run.py --size 1024 --kernel 11-gb10
python 5_tensor_cores/gb10/run.py --size 1024 --kernel 11-sync

# Compiler resource usage (registers, shared memory, spills):
python 5_tensor_cores/gb10/run.py --size 1024 --kernel 11-gb10 --ptxas
```

On GB10, the K11 `cp.async` WMMA path reached **34.894 TFLOPS**
at 1024³ in a diagnostic build, with FP16 inputs/output and FP32
accumulation. In the matched experiment, K11 asynchronous
staging outperformed the synchronous BK=32 control by
**1.80× / 2.09× / 1.64×** at 256³ / 512³ / 1024³.

The SM121 `ptxas` report showed **100 registers/thread**
for K11 async versus **162 registers/thread** for the larger-tile
K12, with **zero compiler-reported spills** in both.
Higher register demand is a plausible constraint, not
a measured occupancy bottleneck.

**Architecture distinction:** The book's original Hopper
WGMMA/TMA K9–K12 kernels are preserved and do **not** run
on SM121 as written. The verified `5_tensor_cores/gb10/`
K9–K12 examples are separately labeled educational
**warp-level WMMA** counterparts, not literal Hopper ports.

## Chapter 8 — Flash Attention validation

```bash
# Compare unchanged original naive and WMMA FA source kernels:
python 6_flash/gb10/run.py --seq-len 32
python 6_flash/gb10/run.py --seq-len 64 --batch-size 2 --heads 2
python 6_flash/gb10/run.py --seq-len 128
python 6_flash/gb10/run.py --seq-len 256
python 6_flash/gb10/run.py --seq-len 512
```

Both original paths compiled for SM121 and passed their
FP32-reference accuracy checks at the tested sizes
(12/12 numerical checks across six configurations).
For a single batch/head, D=64:

| Sequence length | Original naive FP32 | Original WMMA Flash Attention |
| --- | ---: | ---: |
| 128 | 0.07094 ms | 0.26703 ms |
| 256 | 0.21869 ms | 1.02309 ms |
| 512 | 0.64400 ms | 4.02967 ms |

These are **end-to-end forward-wrapper** CUDA-event timings,
including allocations and any FP32/FP16 conversions.
The original WMMA Flash Attention uses 16×16 tiling and
online softmax; its query-tile scheduling limits available
CTA parallelism for single-head inputs. Numerical correctness
does **not** establish race freedom; CUDA Compute Sanitizer
checks are still recommended before optimizing.

See [6_flash/gb10/README.md](6_flash/gb10/README.md) for
commands, tolerances, tested shapes and limitations.

## Chapter 9 — Quantization validation

The original `7_quant/` contains ten independent CUDA examples.
All ten compile and run on SM121, but only nine originals have
independent numerical validation. The tests have demonstrated:

- **79/79 CPU-oracle cases** covering the original INT8, packed INT4,
  tensor/group/block/channel-wise, asymmetric, dynamic/static, and
  illustrative AWQ kernels (different case types).
- **7/7** independent bitwise max(abs) reduction checks.
- **6/6** independent CPU-oracle shapes for an **additional corrected
  GB10** full-dataset calibration implementation.

The original `calibrator.cu` remains unchanged and is *not*
mathematically validated: it processes the first 256 elements,
misorders negative float bits for min/max, and uses 95% of the
first-block maximum instead of an empirical 95th percentile.
The separately corrected path must not be presented as a validation
of the original. No Chapter 9 device-only performance benchmark
has been established.

```bash
python3 7_quant/gb10/run.py --all
python3 7_quant/gb10/test_quant.py
python3 7_quant/gb10/test_granularity.py
python3 7_quant/gb10/test_modes.py
python3 7_quant/gb10/test_awq.py
python3 7_quant/gb10/test_calibration.py
```

See [the Chapter 9 test matrix](7_quant/gb10/README.md) for precise
scope, fixed-scale assumptions and observed diagnostics.

## Chapter 11 — native CUTLASS NVFP4 checkpoint

The book's `9_cutlass/fp4/` example 72a is SM100a-specific,
not a valid direct GB10 port. A separate SM121 runner builds
NVIDIA's Blackwell GeForce CUTLASS example 79a and requires
an explicit device correctness disposition rather than accepting
a zero exit code on an unsupported configuration.

```bash
python3 9_cutlass/gb10/run.py --compile-only
python3 9_cutlass/gb10/run.py --skip-build
```

**Status: real GB10 numerical verification PASS at 1024³ and
4096³ (2026-12-21); the 4096³ upstream 20-iteration GEMM
benchmark reported 324.944 TFLOPS.** Broader coverage pending.
[Chapter 11 GB10 notes](9_cutlass/gb10/README.md).

## Next steps

1. Validate the original Flash Attention kernel's
   shared-memory behavior with Compute Sanitizer.
2. Develop a **separate GB10 Flash Attention implementation**
   with one CTA per query tile and correctness checks against
   a common PyTorch reference; preserve the original source.
3. Finish the Chapter 9 original calibration affine-INT8 diagnostic
   and investigate Chapter 11 SM121-appropriate CUTLASS exercises.
4. Retain the Chapter 10 distributed/multi-GPU examples
   for a machine with multiple GPUs.

## More documentation

- [PORTING.md](PORTING.md) — approach, build/toolchain guidance, validation rules.
- [COMPATIBILITY.md](COMPATIBILITY.md) — detailed chapter ledger and hardware results.
- [gb10/README.md](gb10/README.md) — architecture-specific setup.
- [Chapter 7 tensor core notes](5_tensor_cores/README.md).
- [Chapter 8 GB10 notes](6_flash/gb10/README.md).
- [Chapter 9 GB10 quantization tests](7_quant/gb10/README.md).

The GB10 port is validated **incrementally**, not certified for
all model sizes, alignment cases, dtypes, masks, race conditions,
or hardware configurations.


**Chapter 11 build caveat:** CUTLASS v4.6.0 example 79a is
gated on `CUTLASS_NVCC_ARCHS=121a`, not bare `121`.
The initial CMake configuration succeeded without creating the
79a target; the runner now uses `121a`. After configuring the separate cached variable
`CUTLASS_NVCC_ARCHS_ENABLED=121a`, the upstream example
returned `Disposition: Passed` at 1024³ on real GB10.


**Chapter 11 result (2026-12-21):** NVIDIA CUTLASS 4.6.0
79a (NVFP4 inputs/BF16 output), CUDA 13.0.88, `sm_121a`,
M=N=K=1024, `--iterations=0`: **Disposition: Passed**.
The original source was unchanged. A second 4096³ shape passed
and reported 0.422962 ms / 324.944 TFLOPS over 20 iterations.
This is not model-level inference performance.


**Chapter 11 measurement (2026-12-21):** 79a NVFP4/BF16
4096×4096×4096 `--iterations=20`: `Disposition: Passed`,
0.422962 ms average, 324,944 GFLOPS = **324.944 TFLOPS**.
The figure uses the upstream `2MNK` GEMM FLOP convention.
No repeated-run statistics or framework-level timings yet.


See the [Chapter 11 GB10 size sweep](9_cutlass/gb10/README.md) for the four verified shapes and the unexplained 8192³ performance regression.

**Measured on GB10, 2026-12-21:** 4/4 upstream CUTLASS 79a NVFP4/BF16 GPU/reference checks passed (1024³, 2048³, 4096³, 8192³); peak **328.320 TFLOPS** at 4096³ (0.418613 ms). At 8192³, average time **11.6361 ms** and throughput **94.4911 TFLOPS**. These are single-sweep 20-iteration averages, not repeated-run statistics or model-level inference measurements. The earlier independent 4096³ result was **324.944 TFLOPS**.


## Additional GB10 lab — quantized GEMV

[10_gb10_gemv](10_gb10_gemv/README.md) is an original standalone extension, not a replacement for the book's examples. It includes a CPU reference, twelve CUDA stages, INT4 and NVFP4 packed formats, a same-kernel SM-count/grid-size sweep, and experimental native SM121a block-scaled MMA with split-K. CPU format tests and both CUDA builds passed on Spark. The initial `make check` run delivered 73/73 GPU reference passes, including K10/K11; native GEMV matched the decoded NVFP4 oracle exactly on the tested inputs. The 8192 × 8192 benchmark and scheduling sweep add 34/34 passes (107/107 total). Four-way split-K measured 221.861 us, 170.15 effective weight GB/s and 604.96 useful GFLOP/s; 3.969× faster than software NVFP4 in the same sweep. See the [large-shape results](10_gb10_gemv/results/gemv-8192x8192.md). K12 adds a tile-interleaved native weight layout (40 CPU packing cases passed). The post-K12 smoke run passed 95/95 GPU reference checks including 16 K12 executions, and 10/10 matched-layout comparisons (zero mismatches across 20,554 output elements). The [K12 large-shape layout run](10_gb10_gemv/results/k12-layout-8192x8192.md) added 10/10 GPU-reference and 5/5 bitwise checks. K12 won all same-run comparisons (1.30–1.65×), but the earlier K11 absolute record remains faster; baseline drift must be resolved. Three repeat runs add 33 reference executions and 15 parity comparisons (245 GPU-reference executions and 30 parity comparisons passed cumulatively, including retests). Standalone K10 median 269.315 us vs co-resident 419.811 us, K12 234.747 us. The [control and isolated/reverse diagnostics](10_gb10_gemv/results/k12-isolated-8192x8192.md) add 27/27 reference and 16/16 parity checks (272 GPU-reference executions, 46 parity comparisons cumulative, including retests). K10 slows after host packing, before allocating the second GPU weight representation; the cause remains unverified. In the preferred isolated benchmark, unsplit K12 improves over unsplit K10 by 1.16–1.17× and matches the best tuned K11 without split-K workspace or a reduction launch. Best K12 223.862 us (168.62 effective weight GB/s, 599.55 useful GFLOP/s); the earlier K11 record remains faster. Compute Sanitizer and profiling remain pending.
