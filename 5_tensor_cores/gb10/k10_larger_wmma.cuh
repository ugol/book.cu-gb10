#pragma once
#include <cuda_fp16.h>
#include <mma.h>

// GB10 Chapter 7 K10: larger-tile educational counterpart of Hopper K10.
// Extends the K9 cooperative WMMA design from 64x64 to 64x128 output
// while retaining 128 threads, BK=64, FP16 inputs and FP32 accumulation.
// One warp computes 32x64 (2x4 WMMA fragments); four warps share the
// 64x64 A and 64x128 B shared-memory panels.
//
// Unlike Hopper's original WGMMA, this is synchronous warp-level WMMA.
// No wgmma.*, TMA or warp-group-level MMA instructions are used.
// An independent 16x16 FP32 scratch tile per warp avoids >48KiB static
// shared-memory requirements of staging the entire FP32 output tile.
//
// Supports positive M divisible by 64, N divisible by 128, K divisible
// by 16; the final BK=64 input panel is zero padded for K tails.
__global__ void gb10_k10_larger_wmma(int M, int N, int K,
                                     const __half *__restrict__ A,
                                     const __half *__restrict__ B,
                                     __half *__restrict__ C) {
  namespace wmma = nvcuda::wmma;
  constexpr int BM = 64, BN = 128, BK = 64, MMA = 16;
  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int warpRow = warp / 2;
  const int warpCol = warp % 2;
  const int blockRow = blockIdx.y * BM;
  const int blockCol = blockIdx.x * BN;

  __shared__ __align__(16) __half As[BM * BK];
  __shared__ __align__(16) __half Bs[BK * BN];
  __shared__ __align__(32) float scratch[4][MMA * MMA];

  wmma::fragment<wmma::accumulator, MMA, MMA, MMA, float> accum[2][4];
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j)
      wmma::fill_fragment(accum[i][j], 0.0f);
  }

  for (int k0 = 0; k0 < K; k0 += BK) {
    // All four warps cooperatively stage both operand panels.
    for (int idx = tid; idx < BM * BK; idx += blockDim.x) {
      const int row = idx / BK;
      const int k = k0 + idx % BK;
      As[idx] = k < K ? A[(blockRow + row) * K + k] : __float2half(0.0f);
    }
    for (int idx = tid; idx < BK * BN; idx += blockDim.x) {
      const int k = k0 + idx / BN;
      const int col = idx % BN;
      Bs[idx] = k < K ? B[k * N + blockCol + col] : __float2half(0.0f);
    }
    __syncthreads();

    for (int kk = 0; kk < BK; kk += MMA) {
      wmma::fragment<wmma::matrix_a, MMA, MMA, MMA,
                     __half, wmma::row_major> af[2];
      wmma::fragment<wmma::matrix_b, MMA, MMA, MMA,
                     __half, wmma::row_major> bf[4];
      #pragma unroll
      for (int i = 0; i < 2; ++i)
        wmma::load_matrix_sync(
            af[i], &As[(warpRow * 32 + i * MMA) * BK + kk], BK);
      #pragma unroll
      for (int j = 0; j < 4; ++j)
        wmma::load_matrix_sync(
            bf[j], &Bs[kk * BN + warpCol * 64 + j * MMA], BN);
      #pragma unroll
      for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
          wmma::mma_sync(accum[i][j], af[i], bf[j], accum[i][j]);
      }
    }
    // Ensure every warp finished using shared panels before next stage.
    __syncthreads();
  }

  // Convert FP32 accumulators to FP16 once, using independent warp-
  // private shared scratch and warp synchronization between fragments.
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      wmma::store_matrix_sync(
          scratch[warp], accum[i][j], MMA, wmma::mem_row_major);
      __syncwarp();
      for (int idx = lane; idx < MMA * MMA; idx += 32) {
        const int row = blockRow + warpRow * 32 + i * MMA + idx / MMA;
        const int col = blockCol + warpCol * 64 + j * MMA + idx % MMA;
        C[row * N + col] = __float2half(scratch[warp][idx]);
      }
      __syncwarp();  // Scratch may be overwritten by the next fragment.
    }
  }
}
