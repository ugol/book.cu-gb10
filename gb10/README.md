# GB10 exercises

This directory contains additional exercises **alongside**, not in place of, the book's examples.

## Run on a DGX Spark

```bash
bash gb10/check-environment.sh
make -C gb10 info
make -C 0_vecadd NVCC_FLAGS='-O2 -arch=sm_121' run
make -C 1_naive NVCC_FLAGS='-O2 -arch=sm_121 -I.' run
```

The first executable prints architectural properties and CUDA memory capabilities. It is an inspection tool, not a memory bandwidth benchmark.

## Chapter 1 — shared memory vector addition

Two new no-`cudaMemcpy` examples live in
[../0_vecadd/gb10/](../0_vecadd/gb10/README.md).
They show `cudaMallocManaged` versus direct access to ordinary
`malloc` allocations (when `cudaDevAttrPageableMemoryAccess` is set).
The original vector-add CUDA examples are unchanged.

```bash
make -C 0_vecadd/gb10 run
```

**Status: both examples compiled and executed successfully on the
user's DGX Spark GB10 (2026-12-21).** This is a reported correctness
result, not a memory-performance comparison.

## What is and is not portable

- Basic CUDA kernels generally compile without source changes.
- Python/PyTorch extension examples require a CUDA-enabled ARM64 PyTorch installation.
- Chapter 7's WGMMA kernels use Hopper-specific PTX, so changing only `sm_90a` to `sm_121` is **not** a valid port.
- The chapter 11 `sm_100a` CUTLASS examples are targeted to data-center Blackwell, not automatically GB10.
- Multi-GPU labs need multiple CUDA devices; the Spark has one GPU.
- The book's examples and their measured results are not validation of performance on this platform.

## Chapter 9 — quantization correctness on GB10

The separate [Chapter 9 test suite](../7_quant/gb10/README.md)
was exercised on a real DGX Spark (SM121): 10/10 original
build/runtime smoke passes, 79/79 independent cases across
nine original quantization examples, and 7/7 absolute-maximum
reduction checks. A corrected GB10 calibration analogue also
passed 6/6 CPU-oracle shape comparisons. **The original calibration
example has known correctness defects and is not included in
the 79 original-source independent passes.**

```bash
python3 7_quant/gb10/run.py --all
python3 7_quant/gb10/test_quant.py
python3 7_quant/gb10/test_granularity.py
python3 7_quant/gb10/test_modes.py
python3 7_quant/gb10/test_awq.py
python3 7_quant/gb10/test_calibration.py
```

See [../PORTING.md](../PORTING.md) and [../COMPATIBILITY.md](../COMPATIBILITY.md).
