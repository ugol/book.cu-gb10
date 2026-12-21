// Standalone SM121a NVCC architecture-feature probe; no CUTLASS headers.
// This confirms what the DEVICE compilation pass actually sees.
#include <cuda_runtime.h>
#include <cstdio>

__global__ void detect_arch(int *result) {
#if defined(__CUDA_ARCH__)
  constexpr int arch = __CUDA_ARCH__;
#else
  constexpr int arch = -1;
#endif
#if defined(__CUDA_ARCH_FEAT_SM121_ALL)
  constexpr int feature_121_all = 1;
#else
  constexpr int feature_121_all = 0;
#endif
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
  constexpr int feature_120_all = 1;
#else
  constexpr int feature_120_all = 0;
#endif
  printf("DEVICE CUDA_ARCH=%d SM121_ALL=%d SM120_ALL=%d\n",
         arch, feature_121_all, feature_120_all);
  *result = arch == 1210 && feature_121_all ? 1 : 0;
}

int main() {
  cudaDeviceProp p{};
  cudaError_t e = cudaGetDeviceProperties(&p, 0);
  if (e != cudaSuccess) {
    std::fprintf(stderr, "cudaGetDeviceProperties failed: %s\n",
                 cudaGetErrorString(e));
    return 2;
  }
  std::printf("GPU %s, compute capability %d.%d\n", p.name, p.major, p.minor);
  int *d_result = nullptr;
  e = cudaMalloc(&d_result, sizeof(int));
  if (e != cudaSuccess) {
    std::fprintf(stderr, "cudaMalloc failed: %s\n", cudaGetErrorString(e));
    return 2;
  }
  detect_arch<<<1, 1>>>(d_result);
  e = cudaDeviceSynchronize();
  if (e != cudaSuccess) {
    std::fprintf(stderr, "Kernel failure: %s\n", cudaGetErrorString(e));
    cudaFree(d_result);
    return 2;
  }
  int result = 0;
  e = cudaMemcpy(&result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
  cudaFree(d_result);
  if (e != cudaSuccess) {
    std::fprintf(stderr, "cudaMemcpy failed: %s\n", cudaGetErrorString(e));
    return 2;
  }
  if (p.major != 12 || p.minor != 1) {
    std::fprintf(stderr, "ERROR: expected GB10 SM121 device\n");
    return 2;
  }
  if (!result) {
    std::fprintf(stderr, "FAIL: NVCC device code lacks SM121a feature macro\n");
    return 1;
  }
  std::puts("PASS: NVCC sm_121a device code reports SM121_ALL");
  return 0;
}
