# book.cu

CUDA code examples for the Manning book *CUDA for LLMs* by Elliot Arledge. Each directory maps to one chapter (`0_vecadd` is chapter 2, `9_cutlass` is chapter 11); appendix B of the book has the build and run commands for every chapter. Progress from basic vector operations to production-grade optimizations.

## Structure

```
0_vecadd/         Vector addition - CUDA fundamentals
1_naive/          Naive neural network operations
2_mnist/          MNIST training examples
3_transformer/    Transformer implementation  
4_optim/          Optimized kernels (GEMM, softmax, layernorm)
5_tensor_cores/   Tensor core programming (WMMA, WGMMA)
6_flash/          Flash attention implementations
7_quant/          Quantization techniques
8_distributed/    Single-node multi-GPU: tensor and pipeline parallelism
9_cutlass/        CUTLASS library examples
```

## Prerequisites

- NVIDIA GPU with CUDA support
- CUDA Toolkit (appendix A of the book installs CUDA 13; the Hopper and Blackwell examples need a toolkit that supports those GPUs)
- Python 3 and [uv](https://docs.astral.sh/uv/) for the Python-driven benchmarks

## Quick Start

Each directory contains its own README with specific instructions. Start with:

```bash
cd 0_vecadd
make run
```

## Learning Path

1. **Start**: `0_vecadd` - Basic CUDA programming model
2. **Build**: `1_naive` → `2_mnist` - Implement neural network primitives
3. **Optimize**: `4_optim` → `5_tensor_cores` - Performance optimization techniques
4. **Scale**: `6_flash` → `7_quant` → `8_distributed` → `9_cutlass` - Fusion, quantization, multi-GPU, and CUTLASS

## NVIDIA DGX Spark / GB10 (SM121)

This fork also maintains separate SM121 runners and numerical tests while
preserving the upstream CUDA examples. Chapter 9 has been tested on
DGX Spark: **10/10** original programs compiled and completed their
runtime smoke checks; **79/79** independent cases passed across nine
original examples. An additional **6/6** independent CPU comparisons
passed for a *separate corrected* calibration implementation, plus
**7/7** dynamic maximum-reduction checks. The original calibration
kernels have documented mathematical defects and are **not**
independently validated as correct.

Start with [the GB10 overview](README_GB10.md), the
[compatibility ledger](COMPATIBILITY.md), or
[Chapter 9's GB10 test guide](7_quant/gb10/README.md).

## Additional GB10 optimization lab

[Quantized GEMV](10_gb10_gemv/README.md) is a standalone extension to the book: FP32 through NVFP4, SM-count-aware scheduling, native SM121a MMA, and split-K. CPU format tests and both CUDA builds passed on Spark, along with 107/107 GPU checks before K12 (73 small-shape and 34 8192 × 8192 comparison/sweep). Best native NVFP4 split-K result: 221.861 us and 170.15 effective weight GB/s; K12 adds a tile-interleaved native weight layout with 40 passing CPU packing cases; the post-K12 small-shape GPU run passed 95/95 reference checks (16 K12) and 10/10 bitwise layout comparisons. The 8192 × 8192 K12 layout comparison added 10/10 reference and 5/5 bitwise checks; same-run matched layout gains were 1.30–1.65×, but the prior K11 absolute latency record remains faster across runs. Three repeat runs reproduced substantial K10 timing drift between standalone and co-resident modes. The [control and isolated/reverse diagnostics](10_gb10_gemv/results/k12-isolated-8192x8192.md) now pass: the slowdown appears after host packing, before allocating tiled GPU weights. Isolated K12 is 1.16–1.17× faster than unsplit K10 and matches the best split-K K11 in those runs without a reduction launch (best K12 223.862 us, 168.62 effective weight GB/s). The earlier K11 absolute record remains faster. Cumulative validation: 272 GPU-reference executions and 46 matched bitwise comparisons passed, including retests. Compute Sanitizer and profiling remain pending.

## License

Educational materials for CUDA programming.

