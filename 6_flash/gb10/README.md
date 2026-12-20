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

**Status (2026-12-20): source-only, not yet compiled or numerically
validated on GB10.** Preserve both originals until tested. If the
original FA fails validation or CUDA race checking, add a separate,
clearly named GB10 fix rather than silently modifying book sources.
