#include <torch/extension.h>
#include "all_kernels.cuh"
#include "0_cublas.cuh"
#include "1_naive.cuh"
#include "2_gmem_coalesce.cuh"
#include "3_smem_blocking.cuh"
#include "4_1d_blocktiling.cuh"
#include "5_2d_blocktiling.cuh"
#include "6_vectorize.cuh"
#include "12_fp32_accum.cuh"
#include "13_wmma_fp32.cuh"


using at_fp16 = c10::Half;

void runCublasGemmFP16(int M, int N, int K, at_fp16 *A, at_fp16 *B, at_fp16 *C) {
  static cublasHandle_t cublas_handle;
  static bool cublas_initialized = false;
  
  if (!cublas_initialized) {
    cublasCreate(&cublas_handle);
    cublas_initialized = true;
  }
  
  float alpha = 1.0f, beta = 0.0f;
  
  
  
  cublasStatus_t status = cublasGemmEx(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, 
    reinterpret_cast<fp16*>(B), CUDA_R_16F, N,  
    reinterpret_cast<fp16*>(A), CUDA_R_16F, K,  
    &beta, reinterpret_cast<fp16*>(C), CUDA_R_16F, N,  
    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);

  if (status != CUBLAS_STATUS_SUCCESS) {
    printf("CUBLAS error: %d\n", status);
  }
}

void runKernel1(int M, int N, int K, at_fp16 *A, at_fp16 *B, at_fp16 *C) {
  dim3 blockDim(32, 32);
  dim3 gridDim((M + 31) / 32, (N + 31) / 32);
  gemm_naive<<<gridDim, blockDim>>>(M, N, K, 
    reinterpret_cast<fp16*>(A), reinterpret_cast<fp16*>(B), reinterpret_cast<fp16*>(C));
}

void runKernel2(int M, int N, int K, at_fp16 *A, at_fp16 *B, at_fp16 *C) {
  const uint BLOCKSIZE = 32;
  dim3 blockDim(BLOCKSIZE * BLOCKSIZE);
  dim3 gridDim((M + BLOCKSIZE - 1) / BLOCKSIZE, (N + BLOCKSIZE - 1) / BLOCKSIZE);
  gemm_gmem_coalesce<BLOCKSIZE><<<gridDim, blockDim>>>(M, N, K, 
    reinterpret_cast<fp16*>(A), reinterpret_cast<fp16*>(B), reinterpret_cast<fp16*>(C));
}

void runKernel3(int M, int N, int K, at_fp16 *A, at_fp16 *B, at_fp16 *C, int *DB) {
  const uint BLOCKSIZE = 32;
  dim3 blockDim(BLOCKSIZE * BLOCKSIZE);
  dim3 gridDim((M + BLOCKSIZE - 1) / BLOCKSIZE, (N + BLOCKSIZE - 1) / BLOCKSIZE);
  gemm_smem_blocking<BLOCKSIZE><<<gridDim, blockDim>>>(M, N, K, 
    reinterpret_cast<fp16*>(A), reinterpret_cast<fp16*>(B), reinterpret_cast<fp16*>(C));
}

void runKernel4(int M, int N, int K, at_fp16 *A, at_fp16 *B, at_fp16 *C, int *DB) {
  const uint BK = 8;
  const uint TM = 8;
  const uint BM = 64;
  const uint BN = 64;
  dim3 gridDim((N + BN - 1) / BN, (M + BM - 1) / BM);
  dim3 blockDim((BM * BN) / TM);
  gemm_1d_blocktiling<BM, BN, BK, TM><<<gridDim, blockDim>>>(M, N, K, 
    reinterpret_cast<fp16*>(A), reinterpret_cast<fp16*>(B), reinterpret_cast<fp16*>(C));
}

void runKernel5(int M, int N, int K, at_fp16 *A, at_fp16 *B, at_fp16 *C, int *DB) {
  const uint BM = 64;
  const uint BN = 64;
  const uint BK = 8;
  const uint TM = 8;
  const uint TN = 8;
  dim3 gridDim((N + BN - 1) / BN, (M + BM - 1) / BM);
  dim3 blockDim((BM * BN) / (TM * TN));
  gemm_2d_blocktiling<BM, BN, BK, TM, TN><<<gridDim, blockDim>>>(M, N, K, 
    reinterpret_cast<fp16*>(A), reinterpret_cast<fp16*>(B), reinterpret_cast<fp16*>(C));
}

void runKernel6(int M, int N, int K, at_fp16 *A, at_fp16 *B, at_fp16 *C, int *DB) {
  const uint BM = 128;
  const uint BN = 128;
  const uint BK = 16;
  const uint TM = 8;
  const uint TN = 8;
  dim3 gridDim((N + BN - 1) / BN, (M + BM - 1) / BM);
  dim3 blockDim((BM * BN) / (TM * TN));
  gemm_vectorize<BM, BN, BK, TM, TN><<<gridDim, blockDim>>>(M, N, K, 
    reinterpret_cast<fp16*>(A), reinterpret_cast<fp16*>(B), reinterpret_cast<fp16*>(C));
}

// Experimental K7: same vectorized GEMM algorithm as K6, smaller output tile.
// On 512^3: 64 blocks instead of K6's 16, improving spatial GPU coverage.
// The 4x4 per-thread result tile also reduces the register accumulator count.
// Keep K6 unchanged for direct comparison.
void runKernel7(int M, int N, int K, at_fp16 *A, at_fp16 *B, at_fp16 *C, int *DB) {
  constexpr uint BM = 64;
  constexpr uint BN = 64;
  constexpr uint BK = 16;
  constexpr uint TM = 4;
  constexpr uint TN = 4;
  dim3 gridDim((N + BN - 1) / BN, (M + BM - 1) / BM);
  dim3 blockDim((BM * BN) / (TM * TN));
  gemm_vectorize<BM, BN, BK, TM, TN><<<gridDim, blockDim>>>(
      M, N, K, reinterpret_cast<fp16 *>(A),
      reinterpret_cast<fp16 *>(B), reinterpret_cast<fp16 *>(C));
}

// Experimental K8: 32x64 output tile, 16-deep K tile, 4x4 accumulators.
// Maintains the K6/K7 vectorized device implementation. At 512^3 it
// launches 128 blocks (vs K7's 64 and K6's 16) with 128 threads/block.
void runKernel8(int M, int N, int K, at_fp16 *A, at_fp16 *B, at_fp16 *C, int *DB) {
  constexpr uint BM = 32;
  constexpr uint BN = 64;
  constexpr uint BK = 16;
  constexpr uint TM = 4;
  constexpr uint TN = 4;
  dim3 gridDim((N + BN - 1) / BN, (M + BM - 1) / BM);
  dim3 blockDim((BM * BN) / (TM * TN));
  gemm_vectorize<BM, BN, BK, TM, TN><<<gridDim, blockDim>>>(
      M, N, K, reinterpret_cast<fp16 *>(A),
      reinterpret_cast<fp16 *>(B), reinterpret_cast<fp16 *>(C));
}

// K9/K10: controlled BK sweep against K7 (BM=BN=64, TM=TN=4).
// Keep output tile, per-thread work, and block size unchanged;
// vary only K tile depth to measure shared-memory load/sync tradeoffs.
template <uint BK>
void runKernelBkSweep(int M, int N, int K, at_fp16 *A, at_fp16 *B,
                      at_fp16 *C) {
  constexpr uint BM = 64;
  constexpr uint BN = 64;
  constexpr uint TM = 4;
  constexpr uint TN = 4;
  dim3 gridDim((N + BN - 1) / BN, (M + BM - 1) / BM);
  dim3 blockDim((BM * BN) / (TM * TN));
  gemm_vectorize<BM, BN, BK, TM, TN><<<gridDim, blockDim>>>(
      M, N, K, reinterpret_cast<fp16 *>(A),
      reinterpret_cast<fp16 *>(B), reinterpret_cast<fp16 *>(C));
}

void runKernel9(int M, int N, int K, at_fp16 *A, at_fp16 *B,
                at_fp16 *C, int *DB) {
  runKernelBkSweep<8>(M, N, K, A, B, C);
}

void runKernel10(int M, int N, int K, at_fp16 *A, at_fp16 *B,
                 at_fp16 *C, int *DB) {
  runKernelBkSweep<32>(M, N, K, A, B, C);
}

// K11: retain K10's output geometry, increase only reduction tile BK to 64.
void runKernel11(int M, int N, int K, at_fp16 *A, at_fp16 *B,
                 at_fp16 *C, int *DB) {
  runKernelBkSweep<64>(M, N, K, A, B, C);
}

// K12: SIMD/vectorized K10 geometry, with FP32 per-thread accumulators.
void runKernel12(int M, int N, int K, at_fp16 *A, at_fp16 *B,
                 at_fp16 *C, int *DB) {
  constexpr int BM = 64, BN = 64, BK = 32, TM = 4, TN = 4;
  dim3 gridDim((N + BN - 1) / BN, (M + BM - 1) / BM);
  dim3 blockDim((BM * BN) / (TM * TN));
  gemm_vectorize_fp32<BM, BN, BK, TM, TN><<<gridDim, blockDim>>>(
      M, N, K, reinterpret_cast<fp16 *>(A),
      reinterpret_cast<fp16 *>(B), reinterpret_cast<fp16 *>(C));
}

// K13: warp matrix-multiply-accumulate using Tensor Cores.
// The first educational WMMA implementation supports tile-aligned
// row-major matrices only, making both memory layout and precision
// comparisons explicit.
void runKernel13(int M, int N, int K, at_fp16 *A, at_fp16 *B,
                 at_fp16 *C, int *DB) {
  TORCH_CHECK(M > 0 && N > 0 && K > 0 &&
                  M % 16 == 0 && N % 16 == 0 && K % 16 == 0,
              "K13 WMMA requires positive M, N, K multiples of 16");
  constexpr int WARPS = 4;
  dim3 gridDim((N + 16 * WARPS - 1) / (16 * WARPS), M / 16);
  dim3 blockDim(32 * WARPS);
  gemm_wmma_fp32<<<gridDim, blockDim>>>(
      M, N, K, reinterpret_cast<const __half *>(A),
      reinterpret_cast<const __half *>(B), reinterpret_cast<__half *>(C));
}
