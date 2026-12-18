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

## What is and is not portable

- Basic CUDA kernels generally compile without source changes.
- Python/PyTorch extension examples require a CUDA-enabled ARM64 PyTorch installation.
- Chapter 7's WGMMA kernels use Hopper-specific PTX, so changing only `sm_90a` to `sm_121` is **not** a valid port.
- The chapter 11 `sm_100a` CUTLASS examples are targeted to data-center Blackwell, not automatically GB10.
- Multi-GPU labs need multiple CUDA devices; the Spark has one GPU.
- The book's examples and their measured results are not validation of performance on this platform.

See [../PORTING.md](../PORTING.md) and [../COMPATIBILITY.md](../COMPATIBILITY.md).
