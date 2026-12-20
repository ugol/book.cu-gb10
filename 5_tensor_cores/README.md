> **DGX Spark / GB10 (SM121) port status:** the original Chapter 7 K9–K12
> use Hopper-specific WGMMA and are not directly executable on GB10.
> A separate, correctness-first GB10 bootstrap runs original chapter K7
> (cuBLAS) plus an explicitly labeled replacement for chapter K8 (WMMA).
> The replacement reuses the Chapter 6 WMMA kernel already validated
> on GB10; it is **not** a validation of the original Chapter 7 K8.
> The Chapter 7 GB10 baseline runner has now **compiled and passed on actual GB10 hardware** at 256³ and 512³.

## Testing the book's original WMMA K8 on GB10

The GB10 runner now includes **three** independent paths:

| Runner function | Implementation | Accumulator | Status |
| --- | --- | --- | --- |
| `kernel_7_raw` | Original Chapter 7 cuBLAS baseline | FP32 | Validated on GB10 |
| `kernel_8_raw` | GB10-compatible Chapter 6 WMMA replacement | FP32 | Validated on GB10 |
| `kernel_8_original_raw` | **Original Chapter 7 K8**, unchanged device implementation from `kernels/8_wmma.cuh` | **FP16** | **Validated on GB10 at 256³ and 512³** |

The original K8 uses 128×128 block tiles with 256 CUDA threads/block,
shared-memory operand staging and FP16 WMMA accumulator fragments.
Unlike the replacement, its accumulated sums are rounded in FP16.
It is intentionally checked against the same random-input FP32
reference with separate, weaker (but explicit) FP16 error limits
(relative RMSE ≤ 0.03 and maximum absolute error ≤ 0.05 for the
runner's scaled random input). The FP32-accumulated paths retain
their strict elementwise tolerance.

```bash
python 5_tensor_cores/gb10/run.py --size 256
python 5_tensor_cores/gb10/run.py --size 512
```

All three implementations will be measured after correctness checks.
The original Hopper WGMMA exercises remain excluded from this runner.
**Original-K8 GB10 results (2026-12-20):** the book's unchanged
128×128-tiled FP16-accumulated WMMA kernel compiled successfully and
passed correctness checks at both tested sizes.

| Shape | Original cuBLAS K7 | GB10 WMMA replacement | Original WMMA K8 |
| --- | ---: | ---: | ---: |
| 256³ | 7.637 TFLOPS | 5.375 TFLOPS | 1.622 TFLOPS |
| 512³ | 43.736 TFLOPS | 10.877 TFLOPS | 6.936 TFLOPS |
| 256³ relative RMSE | 0.0002072858 | 0.000207286 | 0.0006061868 |
| 512³ relative RMSE | 0.0002071334 | 0.0002071334 | 0.0008431571 |

**6/6 numerical checks passed**. Unlike the two FP32-accumulated
paths, original K8 uses FP16 accumulation and is not expected to
match FP32 precision. The data proves correctness within tested
numerical limits at these sizes; it does not prove broad shape support
or optimized performance.

**Next Chapter 7 work:** the original Hopper-specific WGMMA K9–K12
still cannot execute as-is on SM121. Their GB10 alternatives should
be separate and clearly labeled rather than modifying the original
PTX or renaming WMMA as WGMMA.

---

## Running the initial GB10 Chapter 7 exercises

From the repository root, with the ARM64 CUDA-enabled PyTorch environment:

```bash
source pyenv/bin/activate
python 5_tensor_cores/gb10/run.py --size 256
python 5_tensor_cores/gb10/run.py --size 512 --iters 20
```

This runner JIT-compiles only the two compatible lesson paths for
`sm_121`, **not** the Hopper WGMMA headers. It uses FP16 operands,
FP32 accumulation and FP16 output; checks random FP16 GEMM results
against FP32 matrix multiplication with elementwise tolerance before
timing; and reports median warmed-up CUDA-event latency.

The alternative WMMA kernel operates on positive matrix dimensions
divisible by 16. The original K8 and original K9–K12 code is untouched.
A complete Chapter 7 port will require independent original-K8
validation and explicit SM121 replacements for the Hopper lessons.

### Measured DGX Spark results (2026-12-20)

| Shape | K7 original cuBLAS | K8 GB10 WMMA replacement |
| --- | ---: | ---: |
| 256³ | **4.34 µs**, 7.727 TFLOPS | 6.24 µs, 5.375 TFLOPS |
| 512³ | **6.09 µs**, 44.046 TFLOPS | 24.68 µs, 10.879 TFLOPS |

Both passed the strict elementwise FP32-reference accuracy test at both
sizes (**4/4 checks**). The 512³ reference relative RMSE was
~0.0002071334 for both. The GB10-specific adapter linking issue was
fixed in PR #37; these tests verify the corrected extension loads.
The benchmark covers the two isolated GB10 paths, **not** the original
Chapter 7 WMMA K8 nor Hopper WGMMA K9–K12.

---

# Chapter 7: Tensor Core Programming

This chapter covers tensor core programming, moving beyond manual CUDA core optimizations to hardware-accelerated matrix operations.

## Overview

After optimizing GEMM with CUDA cores in chapter 6 (`4_optim/gemm`, kernels 0-6), this chapter introduces **tensor cores** - specialized hardware units designed specifically for matrix multiply-accumulate operations.

## Structure

```
5_tensor_cores/
    ├── kernels/
    │   ├── 7_cublas_tc.cuh                 # cuBLAS with Tensor Cores enabled
    │   ├── 8_wmma.cuh                      # WMMA (Warp Matrix Multiply Accumulate)
    │   ├── 9_wgmma.cuh                     # WGMMA (Warp Group MMA)
    │   ├── 10_wgmma_larger_tiles.cuh       # WGMMA with larger tile sizes
    │   ├── 11_wgmma_async_loads.cuh        # WGMMA with async memory operations
    │   ├── 12_wgmma_max_tiles.cuh          # WGMMA maximizing tile sizes
    │   ├── all_kernels.cu                  # Kernel implementations
    │   ├── all_kernels.cuh                 # Kernel headers
    │   └── wgmma/                          # Helper utilities
    │       ├── benchmark_helpers.cuh
    │       ├── layout_utils.cuh
    │       ├── wgmma_basic_fp16.cuh
    │       ├── wgmma_larger_tiles_fp16.cuh
    │       ├── wgmma_async_loads_fp16.cuh
    │       └── wgmma_max_tiles_fp16.cuh
    ├── wrapper.cpp                         # PyTorch C++ extension
    ├── main.py                             # Benchmark script
    └── Makefile                            # Build configuration
```

## Kernel Progression

### 7. cuBLAS with Tensor Cores
- **Architecture:** Volta+ (sm_70+)
- **Precision:** FP16 input → FP32 accumulate
- **Level:** Library call (zero-effort tensor cores)
- **API:** cuBLAS with `CUBLAS_TENSOR_OP_MATH` mode
- **Why:** Shows the baseline performance with tensor cores enabled

### 8. WMMA (Warp Matrix Multiply Accumulate)
- **Architecture:** Ampere+ (sm_80+)
- **Precision:** FP16 input → FP32 accumulate
- **Level:** Warp-level operations (32 threads)
- **API:** High-level C++ intrinsics
- **Why:** Easiest entry point to tensor core programming

### 9. WGMMA (Warp Group MMA)
- **Architecture:** Hopper (sm_90)
- **Precision:** BF16 input → BF16 accumulate
- **Level:** Warp group operations (128 threads / 4 warps)
- **API:** PTX-level programming
- **Why:** Shows modern asynchronous tensor core programming

### 10-12. WGMMA Optimizations
- **10:** Larger tile sizes for better occupancy
- **11:** Asynchronous memory loads with TMA (Tensor Memory Accelerator)
- **12:** Maximum tile sizes pushing hardware limits

## Key Concepts Covered

1. **From CUDA Cores to Tensor Cores**
   - What gets automated: memory coalescing, register tiling, shared memory staging
   - What remains manual: kernel launch configuration, overall tiling strategy

2. **WMMA Programming Model**
   - Fragment loading and storing
   - Warp-level synchronization
   - Fixed 16×16×16 tile operations

3. **WGMMA Programming Model**
   - Warp group cooperation (4 warps = 128 threads)
   - Asynchronous operations and barriers
   - TMA integration for efficient memory movement
   - Dynamic tile size configuration

4. **Performance Characteristics**
   - When tensor cores win over CUDA cores
   - Break-even analysis for matrix sizes
   - Theoretical vs. achieved TFLOPS

## Comparison: CUDA Cores vs. Tensor Cores

| Aspect | CUDA Cores (Ch 4) | Tensor Cores (Ch 5) |
|--------|------------------|---------------------|
| **Optimization** | Manual tiling, vectorization | Hardware-accelerated MMA |
| **Code Complexity** | High (100+ LOC kernels) | Medium (intrinsics/PTX) |
| **Performance** | Good | Excellent (5-10x faster) |
| **Hardware** | All GPUs | Volta+ (V100, A100, H100) |
| **Use Case** | General compute | Matrix multiply dominant |

## Building and Running

The tensor core kernels follow the same structure as the CUDA core kernels in chapter 6:

```bash
cd 5_tensor_cores
make
uv run main.py
```

## Hardware Requirements

- **Kernel 7 (cuBLAS TC):** Requires Volta or later (V100, A100, H100)
- **Kernel 8 (WMMA):** Requires Ampere or later (A100, RTX 30/40 series)
- **Kernels 9-12 (WGMMA):** Requires Hopper (H100)

If you don't have the required hardware:
- Cloud options: Lambda Labs, CoreWeave, vast.ai
- Understand conceptually - the code teaches the programming model
- Chapter 11 (CUTLASS) shows library-based approach for newer hardware

## Learning Path

1. Start with kernel 7 (cuBLAS TC) - see the baseline performance
2. Progress to kernel 8 (WMMA) - learn manual tensor core programming
3. Advance to kernel 9 (WGMMA) - modern asynchronous programming
4. Study kernels 10-12 to understand optimization progression
5. Compare with chapter 6's manual CUDA core optimizations
6. Prepare for chapter 8 (Flash Attention) - fused tensor core operations
7. Look ahead to chapter 11 (CUTLASS) - production-ready tensor core programming

## Next Steps

- **Chapter 8 (Flash Attention):** Shows how to fuse multiple tensor core operations
- **Chapter 11 (CUTLASS):** Professional library for tensor core programming on Hopper (FP8) and Blackwell (FP4)

## Notes

- MMA (PTX-level, Volta) is covered conceptually but not implemented (complexity vs. WMMA)
- TCGen05 (Blackwell FP4) is covered in chapter 11 with CUTLASS
- Focus here is on understanding the programming model with minimal abstraction

