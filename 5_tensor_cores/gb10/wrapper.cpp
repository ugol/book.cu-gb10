// GB10 Chapter 7 raw-pointer JIT entry points.
#include <torch/extension.h>
#include <cstdint>

void gb10_ch7_cublas(int M, int N, int K, at::Half *A, at::Half *B, at::Half *C);
void gb10_ch7_wmma(int M, int N, int K, at::Half *A, at::Half *B, at::Half *C);
void gb10_ch7_original_wmma(int M, int N, int K, at::Half *A, at::Half *B, at::Half *C);
void gb10_ch7_k9_cooperative(int M, int N, int K, at::Half *A, at::Half *B, at::Half *C);
void gb10_ch7_k10_larger(int M, int N, int K, at::Half *A, at::Half *B, at::Half *C);
void gb10_ch7_k11_async(int M, int N, int K, at::Half *A, at::Half *B, at::Half *C);
void gb10_ch7_k11_sync_control(int M, int N, int K, at::Half *A, at::Half *B, at::Half *C);
void gb10_ch7_k12_max_tiles(int M, int N, int K, at::Half *A, at::Half *B, at::Half *C);

static void check_dims(int M, int N, int K) {
  TORCH_CHECK(M > 0 && N > 0 && K > 0, "positive GEMM dimensions required");
  TORCH_CHECK(M % 16 == 0 && N % 16 == 0 && K % 16 == 0,
              "GB10 WMMA runner requires dimensions divisible by 16");
}

void kernel_7_raw(int M, int N, int K,
                  uint64_t A, uint64_t B, uint64_t C) {
  check_dims(M, N, K);
  gb10_ch7_cublas(M, N, K, reinterpret_cast<at::Half *>(A),
                  reinterpret_cast<at::Half *>(B), reinterpret_cast<at::Half *>(C));
}

void kernel_8_raw(int M, int N, int K,
                  uint64_t A, uint64_t B, uint64_t C) {
  check_dims(M, N, K);
  gb10_ch7_wmma(M, N, K, reinterpret_cast<at::Half *>(A),
                reinterpret_cast<at::Half *>(B), reinterpret_cast<at::Half *>(C));
}

void kernel_8_original_raw(int M, int N, int K,
                           uint64_t A, uint64_t B, uint64_t C) {
  check_dims(M, N, K);
  gb10_ch7_original_wmma(
      M, N, K, reinterpret_cast<at::Half *>(A),
      reinterpret_cast<at::Half *>(B), reinterpret_cast<at::Half *>(C));
}

void kernel_9_gb10_raw(int M, int N, int K,
                        uint64_t A, uint64_t B, uint64_t C) {
  TORCH_CHECK(M > 0 && N > 0 && K > 0 &&
                  M % 64 == 0 && N % 64 == 0 && K % 16 == 0,
              "K9 GB10 analogue requires M,N multiples of 64, K multiple of 16");
  gb10_ch7_k9_cooperative(M, N, K, reinterpret_cast<at::Half *>(A),
                           reinterpret_cast<at::Half *>(B),
                           reinterpret_cast<at::Half *>(C));
}

void kernel_10_gb10_raw(int M, int N, int K,
                        uint64_t A, uint64_t B, uint64_t C) {
  TORCH_CHECK(M > 0 && N > 0 && K > 0 &&
                  M % 64 == 0 && N % 128 == 0 && K % 16 == 0,
              "K10 GB10 analogue requires M multiple of 64, N multiple of 128, K multiple of 16");
  gb10_ch7_k10_larger(M, N, K, reinterpret_cast<at::Half *>(A),
                      reinterpret_cast<at::Half *>(B),
                      reinterpret_cast<at::Half *>(C));
}

void kernel_11_gb10_raw(int M, int N, int K,
                        uint64_t A, uint64_t B, uint64_t C) {
  TORCH_CHECK(M > 0 && N > 0 && K > 0 &&
                  M % 64 == 0 && N % 128 == 0 && K % 32 == 0,
              "K11 GB10 requires M multiple of 64, N multiple of 128, K multiple of 32");
  gb10_ch7_k11_async(M, N, K, reinterpret_cast<at::Half *>(A),
                     reinterpret_cast<at::Half *>(B),
                     reinterpret_cast<at::Half *>(C));
}

void kernel_12_gb10_raw(int M, int N, int K,
                        uint64_t A, uint64_t B, uint64_t C) {
  TORCH_CHECK(M > 0 && N > 0 && K > 0 &&
                  M % 128 == 0 && N % 256 == 0 && K % 16 == 0,
              "K12 GB10 requires M multiple of 128, N multiple of 256, K multiple of 16");
  gb10_ch7_k12_max_tiles(M, N, K, reinterpret_cast<at::Half *>(A),
                         reinterpret_cast<at::Half *>(B),
                         reinterpret_cast<at::Half *>(C));
}

void kernel_11_sync_raw(int M, int N, int K,
                        uint64_t A, uint64_t B, uint64_t C) {
  TORCH_CHECK(M > 0 && N > 0 && K > 0 &&
                  M % 64 == 0 && N % 128 == 0 && K % 32 == 0,
              "K11 control requires M multiple of 64, N multiple of 128, K multiple of 32");
  gb10_ch7_k11_sync_control(
      M, N, K, reinterpret_cast<at::Half *>(A),
      reinterpret_cast<at::Half *>(B), reinterpret_cast<at::Half *>(C));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("kernel_7_raw", &kernel_7_raw, "Chapter 7 cuBLAS FP32-accumulated GEMM");
  m.def("kernel_8_raw", &kernel_8_raw, "GB10 WMMA FP32-accumulated replacement");
  m.def("kernel_8_original_raw", &kernel_8_original_raw,
        "Original Chapter 7 WMMA FP16-accumulated GEMM");
  m.def("kernel_9_gb10_raw", &kernel_9_gb10_raw,
        "GB10 K9 analogue: cooperative WMMA with FP32 accumulators, not Hopper WGMMA");
  m.def("kernel_10_gb10_raw", &kernel_10_gb10_raw,
        "GB10 K10 analogue: 64x128 larger-tile cooperative WMMA, not Hopper WGMMA");
  m.def("kernel_11_gb10_raw", &kernel_11_gb10_raw,
        "GB10 K11: cp.async double-buffered 64x128 warp-level WMMA, not Hopper WGMMA/TMA");
  m.def("kernel_11_sync_raw", &kernel_11_sync_raw,
        "K11 matched BK32 double-buffered WMMA synchronous-load control");
  m.def("kernel_12_gb10_raw", &kernel_12_gb10_raw,
        "GB10 K12: 128x256 eight-warp double-buffered WMMA, not Hopper WGMMA/TMA");
}
