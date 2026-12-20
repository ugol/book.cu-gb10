#pragma once
#include <cuda_fp16.h>
#include <mma.h>

// GB10 SM121 educational analogue of Chapter 7 K9 (Hopper WGMMA).
//
// ONE 128-thread CTA / four cooperating warps computes one 64x64 C tile.
// The CTA stages shared A[64,64] and B[64,64] panels. Each warp owns
// a disjoint 32x32 output region, calculated with four 16x16x16 WMMA
// operations using FP32 accumulator fragments. Shared input panels
// are reused across all four warps.
//
// This uses warp-level WMMA instructions, NOT Hopper WGMMA/TMA, and is
// synchronous (one CTA barrier before and after each shared panel).
// Input/output are row-major FP16, FP32 accumulation, FP16 output.
// M,N must be multiples of 64; K must be a positive multiple of 16.
__global__ void gb10_k9_cooperative_wmma(int M, int N, int K,
                                          const __half *__restrict__ A,
                                          const __half *__restrict__ B,
                                          __half *__restrict__ C) {
  namespace wmma = nvcuda::wmma;
  constexpr int BM = 64, BN = 64, BK = 64, MMA = 16;
  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int warpRow = warp / 2;
  const int warpCol = warp % 2;
  const int blockRow = blockIdx.y * BM;
  const int blockCol = blockIdx.x * BN;

  __shared__ __align__(16) __half As[BM * BK];
  __shared__ __align__(16) __half Bs[BK * BN];
  __shared__ __align__(16) float out[BM * BN];

  wmma::fragment<wmma::accumulator, MMA, MMA, MMA, float> accum[2][2];
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    #pragma unroll
    for (int j = 0; j < 2; ++j)
      wmma::fill_fragment(accum[i][j], 0.0f);
  }

  for (int k0 = 0; k0 < K; k0 += BK) {
    // All 128 threads cooperatively stage the same A and B panels.
    // The final panel is padded with zeros when K is not a multiple of 64.
    for (int idx = tid; idx < BM * BK; idx += blockDim.x) {
      int row = idx / BK;
      int k = idx % BK + k0;
      As[idx] = k < K ? A[(blockRow + row) * K + k] : __float2half(0.0f);
    }
    for (int idx = tid; idx < BK * BN; idx += blockDim.x) {
      int k = idx / BN + k0;
      int col = idx % BN;
      Bs[idx] = k < K ? B[k * N + blockCol + col] : __float2half(0.0f);
    }
    __syncthreads();

    for (int kk = 0; kk < BK; kk += MMA) {
      wmma::fragment<wmma::matrix_a, MMA, MMA, MMA,
                     __half, wmma::row_major> af[2];
      wmma::fragment<wmma::matrix_b, MMA, MMA, MMA,
                     __half, wmma::row_major> bf[2];
      #pragma unroll
      for (int i = 0; i < 2; ++i)
        wmma::load_matrix_sync(
            af[i], &As[(warpRow * 32 + i * MMA) * BK + kk], BK);
      #pragma unroll
      for (int j = 0; j < 2; ++j)
        wmma::load_matrix_sync(
            bf[j], &Bs[kk * BN + warpCol * 32 + j * MMA], BN);
      #pragma unroll
      for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j)
          wmma::mma_sync(accum[i][j], af[i], bf[j], accum[i][j]);
      }
    }
    __syncthreads();  // Do not overwrite panels while any warp reads.
  }

  // Distinct warp tiles; no overlapping writes.
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    #pragma unroll
    for (int j = 0; j < 2; ++j)
      wmma::store_matrix_sync(
          &out[(warpRow * 32 + i * MMA) * BN + warpCol * 32 + j * MMA],
          accum[i][j], BN, wmma::mem_row_major);
  }
  __syncthreads();
  for (int idx = tid; idx < BM * BN; idx += blockDim.x) {
    const int row = idx / BN;
    const int col = idx % BN;
    C[(blockRow + row) * N + blockCol + col] = __float2half(out[idx]);
  }
}
