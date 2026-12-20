#pragma once
#include <cuda_fp16.h>
#include <mma.h>
#include <cuda_runtime.h>

// DGX Spark SM121 analogue of book Chapter 7 K11 asynchronous staging.
// 128 threads (4 warps), 64x128 CTA tile, BK=32, FP16 inputs,
// FP32 WMMA accumulation.  Two shared-memory panels are alternated.
// cp.async copies the *next* panel while the current panel is consumed.
//
// Important: this uses Ampere-style per-thread cp.async PTX, NOT
// Hopper WGMMA, Hopper TMA, or async warp-group MMA.  cp.async.wait_group
// orders each issuing thread's async copies; __syncthreads then makes
// the fully populated panel safe for ALL four warps to consume.
//
// For a simple, fully aligned first lesson, M%64 == 0, N%128 == 0,
// K%32 == 0 and A/B/C must be contiguous row-major FP16.
// The K10 baseline uses BK=64 and synchronous copies, so measured
// differences include BK and copy-instruction changes as well as overlap.
namespace gb10_k11_sync {

// Ordinary synchronous global-to-shared loads.
// Input/shared layouts, tile mapping and CTA synchronization match K11.
// All 128 threads issue their loads into the *alternate* buffer,
// but unlike K11 these stores complete synchronously at each thread.
template<int BM, int BN, int BK>
__device__ __forceinline__ void prefetch(
    int M, int N, int K, int blockRow, int blockCol, int k0,
    const __half *A, const __half *B, __half *As, __half *Bs) {
  constexpr int VECS = 8; // Eight FP16 values per segment, as in K11.
  constexpr int A_CHUNKS = BM * BK / VECS;
  constexpr int B_CHUNKS = BK * BN / VECS;
  constexpr int A_CHUNKS_ROW = BK / VECS;
  constexpr int B_CHUNKS_ROW = BN / VECS;
  const int tid = threadIdx.x;
  for (int v = tid; v < A_CHUNKS; v += 128) {
    const int row = v / A_CHUNKS_ROW;
    const int col = (v % A_CHUNKS_ROW) * VECS;
    const __half *src = A + (blockRow + row) * K + k0 + col;
    __half *dst = As + row * BK + col;
    #pragma unroll
    for (int e = 0; e < VECS; ++e) dst[e] = src[e];
  }
  for (int v = tid; v < B_CHUNKS; v += 128) {
    const int row = v / B_CHUNKS_ROW;
    const int col = (v % B_CHUNKS_ROW) * VECS;
    const __half *src = B + (k0 + row) * N + blockCol + col;
    __half *dst = Bs + row * BN + col;
    #pragma unroll
    for (int e = 0; e < VECS; ++e) dst[e] = src[e];
  }
}

// No outstanding cp.async operations in this control; retained as an
// empty function to preserve the same CTA barrier placement.
__device__ __forceinline__ void wait_copies() {}

}  // namespace gb10_k11_sync

__global__ void gb10_k11_sync_control_wmma(
    int M, int N, int K, const __half *__restrict__ A,
    const __half *__restrict__ B, __half *__restrict__ C) {
  namespace wmma = nvcuda::wmma;
  constexpr int BM = 64, BN = 128, BK = 32, MMA = 16;
  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int warpRow = warp / 2;
  const int warpCol = warp % 2;
  const int blockRow = blockIdx.y * BM;
  const int blockCol = blockIdx.x * BN;

  // Double buffering: 2 * (64x32 + 32x128) * 2 bytes = 24 KiB.
  // Warp-private FP32 output scratch: 4 * 16x16 * 4 bytes = 4 KiB.
  // Static shared memory total: 28 KiB.
  __shared__ __align__(16) __half As[2][BM * BK];
  __shared__ __align__(16) __half Bs[2][BK * BN];
  __shared__ __align__(32) float scratch[4][MMA * MMA];

  wmma::fragment<wmma::accumulator, MMA, MMA, MMA, float> accum[2][4];
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j)
      wmma::fill_fragment(accum[i][j], 0.0f);
  }

  const int tiles = K / BK; // K divisible by 32.
  gb10_k11_sync::prefetch<BM, BN, BK>(
      M, N, K, blockRow, blockCol, 0, A, B, As[0], Bs[0]);
  gb10_k11_sync::wait_copies();
  __syncthreads(); // All threads' completed copies are now visible.

  for (int tile = 0; tile < tiles; ++tile) {
    const int current = tile & 1;
    const int next = current ^ 1;

    // Synchronously copy next panel BEFORE consuming current panel.
    // The alternate buffer is safe: the previous iteration synchronized
    // all warps after they consumed it.
    if (tile + 1 < tiles)
      gb10_k11_sync::prefetch<BM, BN, BK>(
          M, N, K, blockRow, blockCol, (tile + 1) * BK,
          A, B, As[next], Bs[next]);

    #pragma unroll
    for (int kk = 0; kk < BK; kk += MMA) {
      wmma::fragment<wmma::matrix_a, MMA, MMA, MMA,
                     __half, wmma::row_major> af[2];
      wmma::fragment<wmma::matrix_b, MMA, MMA, MMA,
                     __half, wmma::row_major> bf[4];
      #pragma unroll
      for (int i = 0; i < 2; ++i)
        wmma::load_matrix_sync(
            af[i], &As[current][(warpRow * 32 + i * MMA) * BK + kk], BK);
      #pragma unroll
      for (int j = 0; j < 4; ++j)
        wmma::load_matrix_sync(
            bf[j], &Bs[current][kk * BN + warpCol * 64 + j * MMA], BN);
      #pragma unroll
      for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
          wmma::mma_sync(accum[i][j], af[i], bf[j], accum[i][j]);
      }
    }

    // First protect the current panel: no warp may still be reading it
    // when it is recycled two iterations later.
    __syncthreads();
    if (tile + 1 < tiles) {
      // No pending asynchronous copies; CTA barrier retains the
      // original K11 panel handoff and warp visibility ordering.
      gb10_k11_sync::wait_copies();
      __syncthreads();
    }
  }

  // Convert final FP32 accumulator fragments to FP16 using independent
  // warp-private scratch, identical in approach to the GB10 K10.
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
      __syncwarp();
    }
  }
}
