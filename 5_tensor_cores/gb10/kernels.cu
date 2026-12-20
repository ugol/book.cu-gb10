// GB10-only Chapter 7 launcher. Keep original Hopper WGMMA source intact.
// K7 uses the chapter's original cuBLAS Tensor Core baseline;
// K8 uses the separately GB10-validated introductory FP32 WMMA kernel
// from Chapter 6, rather than silently claiming original K8 is ported.
#include <torch/extension.h>
#include "../kernels/all_kernels.cuh"
#include "../kernels/7_cublas_tc.cuh"
#include "../kernels/8_wmma.cuh"
#include "k9_cooperative_wmma.cuh"
#include "k10_larger_wmma.cuh"
#include "k11_async_wmma.cuh"
#include "k11_sync_control.cuh"
#include "k12_max_tiles_wmma.cuh"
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

// GB10 K9 analogue: cooperative 4-warp WMMA CTA, 64x64 output tile.
// This is NOT a native WGMMA or TMA implementation.
void gb10_ch7_k9_cooperative(int M, int N, int K,
                              at::Half *A, at::Half *B, at::Half *C) {
  TORCH_CHECK(M > 0 && N > 0 && K > 0 &&
                  M % 64 == 0 && N % 64 == 0 && K % 16 == 0,
              "GB10 K9 requires M,N multiples of 64, K multiple of 16");
  dim3 grid(N / 64, M / 64);
  gb10_k9_cooperative_wmma<<<grid, 128>>>(
      M, N, K, reinterpret_cast<const __half *>(A),
      reinterpret_cast<const __half *>(B), reinterpret_cast<__half *>(C));
}

// GB10 K10 analogue: increase the cooperative CTA output tile from
// 64x64 (K9) to 64x128 with four warps and FP32 accumulators.
// Original Hopper WGMMA K10 is preserved separately and not executed.
void gb10_ch7_k10_larger(int M, int N, int K,
                         at::Half *A, at::Half *B, at::Half *C) {
  TORCH_CHECK(M > 0 && N > 0 && K > 0 &&
                  M % 64 == 0 && N % 128 == 0 && K % 16 == 0,
              "GB10 K10 requires M multiple of 64, N multiple of 128, K multiple of 16");
  dim3 grid(N / 128, M / 64);
  gb10_k10_larger_wmma<<<grid, 128>>>(
      M, N, K, reinterpret_cast<const __half *>(A),
      reinterpret_cast<const __half *>(B), reinterpret_cast<__half *>(C));
}

// GB10 K11: cp.async global-to-shared prefetch in double-buffered
// panels, while four warp-level WMMA computations consume the current
// panel. This is NOT Hopper WGMMA, nor Hopper TMA.
void gb10_ch7_k11_async(int M, int N, int K,
                        at::Half *A, at::Half *B, at::Half *C) {
  TORCH_CHECK(M > 0 && N > 0 && K > 0 &&
                  M % 64 == 0 && N % 128 == 0 && K % 32 == 0,
              "GB10 K11 requires M multiple of 64, N multiple of 128, K multiple of 32");
  dim3 grid(N / 128, M / 64);
  gb10_k11_double_buffered_wmma<<<grid, 128>>>(
      M, N, K, reinterpret_cast<const __half *>(A),
      reinterpret_cast<const __half *>(B), reinterpret_cast<__half *>(C));
}

// GB10 K12 analogue: 128x256 output tile, eight warps, BK=16,
// double-buffered cp.async input, FP32 warp-level WMMA accumulation.
// This is NOT the original Hopper WGMMA/TMA implementation.
void gb10_ch7_k12_max_tiles(int M, int N, int K,
                            at::Half *A, at::Half *B, at::Half *C) {
  TORCH_CHECK(M > 0 && N > 0 && K > 0 &&
                  M % 128 == 0 && N % 256 == 0 && K % 16 == 0,
              "GB10 K12 requires M multiple of 128, N multiple of 256, K multiple of 16");
  dim3 grid(N / 256, M / 128);
  gb10_k12_max_tiles_wmma<<<grid, 256>>>(
      M, N, K, reinterpret_cast<const __half *>(A),
      reinterpret_cast<const __half *>(B), reinterpret_cast<__half *>(C));
}

// K11 controlled comparison: identical output tile, BK=32,
// four warps and double shared buffers; ordinary loads instead of cp.async.
void gb10_ch7_k11_sync_control(int M, int N, int K,
                               at::Half *A, at::Half *B, at::Half *C) {
  TORCH_CHECK(M > 0 && N > 0 && K > 0 &&
                  M % 64 == 0 && N % 128 == 0 && K % 32 == 0,
              "GB10 K11 sync control requires M%64, N%128, K%32 == 0");
  dim3 grid(N / 128, M / 64);
  gb10_k11_sync_control_wmma<<<grid, 128>>>(
      M, N, K, reinterpret_cast<const __half *>(A),
      reinterpret_cast<const __half *>(B), reinterpret_cast<__half *>(C));
}
