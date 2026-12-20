// GB10-only Chapter 7 launcher. Keep original Hopper WGMMA source intact.
// K7 uses the chapter's original cuBLAS Tensor Core baseline;
// K8 uses the separately GB10-validated introductory FP32 WMMA kernel
// from Chapter 6, rather than silently claiming original K8 is ported.
#include <torch/extension.h>
#include "../kernels/all_kernels.cuh"
#include "../kernels/7_cublas_tc.cuh"
#include "../kernels/8_wmma.cuh"
#include "../../4_optim/gemm/kernels/13_wmma_fp32.cuh"

void gb10_ch7_cublas(int M, int N, int K,
                      at::Half *A, at::Half *B, at::Half *C) {
  runCublasGemmFP16_TensorCores(
      M, N, K, reinterpret_cast<__half *>(A),
      reinterpret_cast<__half *>(B), reinterpret_cast<__half *>(C));
}

void gb10_ch7_wmma(int M, int N, int K,
                    at::Half *A, at::Half *B, at::Half *C) {
  // The chosen WMMA baseline has no partial-tile masking.
  constexpr int WMMA_TILE = 16;
  constexpr int WARPS = 4;
  dim3 grid((N + WMMA_TILE * WARPS - 1) / (WMMA_TILE * WARPS),
            M / WMMA_TILE);
  gemm_wmma_fp32<<<grid, WARPS * 32>>>(
      M, N, K, reinterpret_cast<const __half *>(A),
      reinterpret_cast<const __half *>(B), reinterpret_cast<__half *>(C));
}

// Original Chapter 7 K8, unmodified device implementation from 8_wmma.cuh.
// In contrast to the GB10 WMMA replacement above, this kernel has
// 128x128 block tiles and accumulates in FP16 WMMA fragments.
void gb10_ch7_original_wmma(int M, int N, int K,
                             at::Half *A, at::Half *B, at::Half *C) {
  constexpr int BM = 128, BN = 128;
  dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
  dim3 block(256);
  gemm_wmma_tiled<16, 16, 16><<<grid, block>>>(
      M, N, K, reinterpret_cast<const __half *>(A),
      reinterpret_cast<const __half *>(B), reinterpret_cast<__half *>(C));
}
