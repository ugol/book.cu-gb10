# Chapter 8 on DGX Spark GB10 (SM121)

This folder is the **first correctness checkpoint** for the book's
Chapter 8 Flash Attention examples. It compiles the original sources
**unchanged**:

- `6_flash/kernels/naive.cu` + `build_naive.cpp`: FP32,
  three-stage attention; materializes an N×N score matrix.
- `6_flash/kernels/fa.cu` + `build_fa.cpp`: FP32 API inputs converted
  to FP16 for 16×16 WMMA tiles, FP32 accumulator, online softmax.
  Its output is cast back to the original FP32 API dtype.

The original `6_flash/main.py` hardcodes
`TORCH_CUDA_ARCH_LIST = "9.0"` and uses H100-oriented default
shapes, so this independent runner defaults to SM121 and small tests.
No Hopper WGMMA or TMA code is required by these two kernel files.

## Run on your DGX Spark

```bash
cd ~/src/book.cu-gb10
git fetch origin
git switch gb10/ch8-original-baselines
source pyenv/bin/activate

# First: independently validate the FP32 baseline.
python 6_flash/gb10/run.py --kernel naive --seq-len 32

# Second: independently test original WMMA Flash Attention.
python 6_flash/gb10/run.py --kernel fa --seq-len 32

# Then verify both with larger/batched inputs.
python 6_flash/gb10/run.py --seq-len 64
python 6_flash/gb10/run.py --seq-len 64 --batch-size 2 --heads 2

# Optional compilation details
python 6_flash/gb10/run.py --kernel fa --seq-len 32 --verbose-build
```

The runner uses deterministic random, contiguous FP32 inputs in
`[B,H,N,D]`, scaled by 0.125; default `B=H=1, N=32, D=64`.
It computes the reference as
`softmax((Q @ K.transpose(-2,-1)) / sqrt(D)) @ V` in PyTorch FP32.
Both implementations are checked **before** timing for shape, dtype,
finite values and elementwise closeness:

- Original naive FP32: `atol=rtol=1e-4`.
- Original FA (FP16 WMMA inside FP32 API): `atol=rtol=5e-3`.

These tolerances are targeted smoke-test guards, **not** exhaustive
FP16-error or numerical-stability characterization. The test focuses
on noncausal attention, matching the original kernels. Input sequence
length and head dimension must be multiples of 16, because the WMMA
kernel does not support arbitrary head dimensions or attention masks.

The default mode `--kernel all` tests both original paths. A failure
raises a hard error rather than declaring unsupported or failing
examples as successful.

## Important upstream caveats

- `naive_attn_forward` calls `cudaMalloc` and `cudaFree` for its
  scratch N×N score buffer in each forward invocation. This incurs
  overhead and may synchronize the device.
- `fa_forward` converts FP32 Q, K, V to FP16 and creates output
  inside the forward wrapper. Its nominal API dtype is FP32, but
  internal matrix operations are mixed precision.
- The original `fa.cu` launches a 256-thread CTA (eight warps) and
  executes WMMA fragment stores into the same shared score/output
  locations across the warps; it requires independent validation
  and later race-checking. Successful numerical smoke tests would
  **not** establish race freedom.
- Timings cover full original `forward` wrapper calls, including
  allocations and conversions. They do **not** isolate CUDA kernel
  execution and should **not** be compared directly to Chapter 7's
  raw-pointer GEMM kernel timings.
- There is no causal masking, backward pass, dropout, variable
  sequence-length testing or claimed H100-versus-GB10 speedup here.

**Status (2026-12-20): both original implementations compiled and passed numerical checks on GB10 for the three shapes below.** Race freedom and broader-size correctness remain unverified. Keep both original sources unchanged.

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
