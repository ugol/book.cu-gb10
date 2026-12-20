#pragma once
#include <cuda_fp16.h>
#include <mma.h>

// K13: minimal instructional Tensor Core GEMM using CUDA WMMA.
// Inputs/output: row-major FP16. Accumulation: FP32.
// Exactly four warps/block, each warp owns a disjoint 16x16 output tile.
// The baseline intentionally avoids asynchronous copies/pipeline tuning.
// M,N,K must be multiples of 16 for safe, aligned WMMA loads.
__global__ void gemm_wmma_fp32(int M, int N, int K,
                               const __half *A, const __half *B, __half *C) {
  namespace wmma = nvcuda::wmma;
  constexpr int TILE = 16;
  const int warp = threadIdx.x / warpSize;
  const int lane = threadIdx.x % warpSize;
  const int tileRow = blockIdx.y;
  const int tileCol = blockIdx.x * (blockDim.x / warpSize) + warp;

  // All lanes in an inactive warp return together; WMMA is warp-collective.
  if (tileCol * TILE >= N) return;

  wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> accum;
  wmma::fill_fragment(accum, 0.0f);

  for (int k = 0; k < K; k += TILE) {
    wmma::load_matrix_sync(af, A + tileRow * TILE * K + k, K);
    wmma::load_matrix_sync(bf, B + k * N + tileCol * TILE, N);
    wmma::mma_sync(accum, af, bf, accum);
  }

  // WMMA FP32 accumulator cannot be stored directly as FP16 through
  // store_matrix_sync. Use warp-private aligned shared FP32 scratch,
  // then cooperatively round each element once to FP16 output.
  __shared__ __align__(32) float scratch[4][TILE * TILE];
  wmma::store_matrix_sync(scratch[warp], accum, TILE, wmma::mem_row_major);
  __syncwarp();
  for (int i = lane; i < TILE * TILE; i += warpSize) {
    const int row = i / TILE;
    const int col = i % TILE;
    C[(tileRow * TILE + row) * N + tileCol * TILE + col] =
        __float2half(scratch[warp][i]);
  }
}
