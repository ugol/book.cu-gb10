#pragma once
#include <cuda_fp16.h>
#include <mma.h>
#include <cuda_runtime.h>

// SM121 educational analogue of Chapter 7 K12 "maximum tiles":
// one 256-thread CTA (8 warps) produces 128x256 FP16 output.
// Each warp computes a 64x64 region (4x4 FP32 WMMA accumulators).
// BK=16, ping-pong cp.async panels: 2*(128x16 + 16x256)*2 = 24 KiB.
// Warp-private FP32 output scratch: 8*(16x16)*4 = 8 KiB.
// Total static shared allocation: 32 KiB.
//
// Design deliberately differs from Hopper WGMMA/TMA K12. This kernel
// uses SM121-compatible warp-level WMMA and per-thread cp.async.
// Large output tiles may increase register demand / spilling;
// benchmark and inspect ptxas resource output before optimization.
// Requires contiguous row-major FP16 and M%128=N%256=K%16=0.

namespace gb10_k12 {
__device__ __forceinline__ void copy_16(__half *dst, const __half *src) {
  const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
               :: "r"(smem), "l"(src) : "memory");
}

template<int BM, int BN, int BK>
__device__ __forceinline__ void stage(
    int N, int K, int blockRow, int blockCol, int k0,
    const __half *A, const __half *B, __half *As, __half *Bs) {
  constexpr int VECS = 8;
  const int tid = threadIdx.x;
  for (int v = tid; v < BM * BK / VECS; v += blockDim.x) {
    const int row = v / (BK / VECS);
    const int col = (v % (BK / VECS)) * VECS;
    copy_16(As + row * BK + col, A + (blockRow + row) * K + k0 + col);
  }
  for (int v = tid; v < BK * BN / VECS; v += blockDim.x) {
    const int row = v / (BN / VECS);
    const int col = (v % (BN / VECS)) * VECS;
    copy_16(Bs + row * BN + col, B + (k0 + row) * N + blockCol + col);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ __forceinline__ void wait_stage() {
  asm volatile("cp.async.wait_group 0;" ::: "memory");
}
}  // namespace gb10_k12

__global__ void gb10_k12_max_tiles_wmma(
    int M, int N, int K, const __half *__restrict__ A,
    const __half *__restrict__ B, __half *__restrict__ C) {
  namespace wmma = nvcuda::wmma;
  constexpr int BM = 128, BN = 256, BK = 16, MMA = 16;
  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int warpRow = warp / 4;  // 2 groups of 64 rows
  const int warpCol = warp % 4;  // 4 groups of 64 cols
  const int blockRow = blockIdx.y * BM;
  const int blockCol = blockIdx.x * BN;

  __shared__ __align__(16) __half As[2][BM * BK];
  __shared__ __align__(16) __half Bs[2][BK * BN];
  __shared__ __align__(32) float scratch[8][MMA * MMA];

  wmma::fragment<wmma::accumulator, MMA, MMA, MMA, float> accum[4][4];
  #pragma unroll
  for (int i = 0; i < 4; ++i)
    #pragma unroll
    for (int j = 0; j < 4; ++j)
      wmma::fill_fragment(accum[i][j], 0.0f);

  const int tiles = K / BK;
  gb10_k12::stage<BM, BN, BK>(
      N, K, blockRow, blockCol, 0, A, B, As[0], Bs[0]);
  gb10_k12::wait_stage();
  __syncthreads();

  for (int tile = 0; tile < tiles; ++tile) {
    const int current = tile & 1;
    const int next = current ^ 1;

    if (tile + 1 < tiles)
      gb10_k12::stage<BM, BN, BK>(
          N, K, blockRow, blockCol, (tile + 1) * BK,
          A, B, As[next], Bs[next]);

    wmma::fragment<wmma::matrix_a, MMA, MMA, MMA,
                   __half, wmma::row_major> af[4];
    wmma::fragment<wmma::matrix_b, MMA, MMA, MMA,
                   __half, wmma::row_major> bf[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
      wmma::load_matrix_sync(
          af[i], &As[current][(warpRow * 64 + i * MMA) * BK], BK);
    #pragma unroll
    for (int j = 0; j < 4; ++j)
      wmma::load_matrix_sync(
          bf[j], &Bs[current][warpCol * 64 + j * MMA], BN);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
      #pragma unroll
      for (int j = 0; j < 4; ++j)
        wmma::mma_sync(accum[i][j], af[i], bf[j], accum[i][j]);

    // All warps finish reading the active panel before recycling it.
    __syncthreads();
    if (tile + 1 < tiles) {
      // Per-thread async completion, then CTA-wide visibility.
      gb10_k12::wait_stage();
      __syncthreads();
    }
  }

  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      wmma::store_matrix_sync(
          scratch[warp], accum[i][j], MMA, wmma::mem_row_major);
      __syncwarp();
      for (int idx = lane; idx < MMA * MMA; idx += 32) {
        const int row = blockRow + warpRow * 64 + i * MMA + idx / MMA;
        const int col = blockCol + warpCol * 64 + j * MMA + idx % MMA;
        C[row * N + col] = __float2half(scratch[warp][idx]);
      }
      __syncwarp();
    }
  }
}
