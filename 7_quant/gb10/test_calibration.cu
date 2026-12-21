// GB10 Chapter 9: calibration diagnosis + corrected standalone SM121 analogue.
//
// The original 7_quant/calibrator.cu is included UNCHANGED below.
// The original kernels are DIAGNOSTIC ONLY: they process the first CTA
// and use invalid signed integer bit ordering for negative float extrema.
//
// Our corrected implementation reduces every element in two CUDA stages;
// empirical abs-value percentile uses CUDA Toolkit Thrust device-side sort.
// The CPU oracle independently sorts a separate host array.
// This uses Thrust bundled with CUDA, not a third-party package.
#define main gb10_original_calibration_demo_main_not_called
#include "../calibrator.cu"
#undef main

#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_OK(expr) do {                                           \
    cudaError_t e_ = (expr);                                        \
    if (e_ != cudaSuccess) {                                        \
        std::fprintf(stderr, "%s:%d: CUDA error: %s\n",              \
                     __FILE__, __LINE__, cudaGetErrorString(e_));   \
        std::exit(EXIT_FAILURE);                                   \
    }                                                              \
} while (false)

template <typename T> static T *alloc_device(int count) {
    T *p = nullptr;
    CUDA_OK(cudaMalloc(&p, sizeof(T) * static_cast<size_t>(count)));
    return p;
}

__global__ void gb10_partial_extrema(const float *values, float *lo,
                                      float *hi, int n) {
    __shared__ float smin[256], smax[256];
    const int t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
    const float x = i < n ? values[i] : 0.0f;
    smin[t] = i < n ? x : CUDART_INF_F;
    smax[t] = i < n ? x : -CUDART_INF_F;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {
        if (t < stride) {
            smin[t] = fminf(smin[t], smin[t + stride]);
            smax[t] = fmaxf(smax[t], smax[t + stride]);
        }
        __syncthreads();
    }
    if (t == 0) { lo[blockIdx.x] = smin[0]; hi[blockIdx.x] = smax[0]; }
}

__global__ void gb10_finalize_extrema(const float *lo, const float *hi,
                                       float *global_min, float *global_max,
                                       int blocks) {
    // One thread sequentially folds the per-block reductions, suitable
    // for a simple educational implementation (not a speed benchmark).
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        float a = CUDART_INF_F, b = -CUDART_INF_F;
        for (int i = 0; i < blocks; ++i) {
            a = fminf(a, lo[i]); b = fmaxf(b, hi[i]);
        }
        *global_min = a; *global_max = b;
    }
}

__global__ void gb10_absolute(const float *input, float *output, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = fabsf(input[i]);
}

static void check_close(const char *test, int n, float got, float expected) {
    const float tol = 2e-6f * fmaxf(1.0f, fabsf(expected));
    if (!std::isfinite(got) || fabsf(got - expected) > tol) {
        std::fprintf(stderr,
            "FAIL %s n=%d: GPU=%.9g CPU=%.9g tol=%g\n",
            test, n, got, expected, tol);
        std::exit(EXIT_FAILURE);
    }
}

static void test(int n) {
    // Deterministic mixed signs, zeros, and an outlier after the first
    // 256 inputs. Values are quarter integers to make extrema exact.
    std::vector<float> input(n);
    for (int i = 0; i < n; ++i)
        input[i] = static_cast<float>((i * 37) % 119 - 59) * 0.25f;
    if (n > 256) input[n - 1] = -128.0f;
    if (n > 1024) input[n - 2] = 192.0f;

    const auto minmax = std::minmax_element(input.begin(), input.end());
    const float cpu_min = *minmax.first, cpu_max = *minmax.second;
    std::vector<float> abs_sorted(input.size());
    std::transform(input.begin(), input.end(), abs_sorted.begin(),
                   [](float x) { return std::fabs(x); });
    std::sort(abs_sorted.begin(), abs_sorted.end());
    // Nearest-rank empirical p95 of |x| (one-based ceil(p*n)).
    const int p95_index = static_cast<int>(std::ceil(0.95 * n)) - 1;
    const float cpu_p95 = abs_sorted[p95_index];

    const int blocks = (n + 255) / 256;
    float *din = alloc_device<float>(n);
    float *dlo = alloc_device<float>(blocks);
    float *dhi = alloc_device<float>(blocks);
    float *dmin = alloc_device<float>(1);
    float *dmax = alloc_device<float>(1);
    float *dabs = alloc_device<float>(n);
    CUDA_OK(cudaMemcpy(din, input.data(), sizeof(float)*n,
                       cudaMemcpyHostToDevice));

    gb10_partial_extrema<<<blocks, 256>>>(din, dlo, dhi, n);
    CUDA_OK(cudaGetLastError());
    gb10_finalize_extrema<<<1, 1>>>(dlo, dhi, dmin, dmax, blocks);
    CUDA_OK(cudaGetLastError());
    gb10_absolute<<<blocks, 256>>>(din, dabs, n);
    CUDA_OK(cudaGetLastError());

    // GPU sort via CUDA Toolkit Thrust, independent from std::sort CPU.
    thrust::device_ptr<float> sorted_abs(dabs);
    thrust::sort(sorted_abs, sorted_abs + n);

    float gpu_min = 0.0f, gpu_max = 0.0f, gpu_p95 = 0.0f;
    CUDA_OK(cudaMemcpy(&gpu_min, dmin, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(&gpu_max, dmax, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(&gpu_p95, dabs + p95_index, sizeof(float),
                       cudaMemcpyDeviceToHost));
    check_close("global min", n, gpu_min, cpu_min);
    check_close("global max", n, gpu_max, cpu_max);
    check_close("empirical abs p95", n, gpu_p95, cpu_p95);

    // Check corrected calibration parameters, not just extrema:
    // symmetric INT8 p95 scale, and asymmetric UINT8 min/max scale.
    const float cpu_mm_scale = (cpu_max - cpu_min) / 255.0f;
    const float gpu_mm_scale = (gpu_max - gpu_min) / 255.0f;
    const float cpu_mm_zp = -cpu_min / cpu_mm_scale;
    const float gpu_mm_zp = -gpu_min / gpu_mm_scale;
    const float cpu_p95_scale = cpu_p95 / 127.0f;
    const float gpu_p95_scale = gpu_p95 / 127.0f;
    check_close("minmax scale", n, gpu_mm_scale, cpu_mm_scale);
    check_close("minmax zero-point", n, gpu_mm_zp, cpu_mm_zp);
    check_close("p95 scale", n, gpu_p95_scale, cpu_p95_scale);

    // Original code diagnostic: do NOT demand it match CPU. It only
    // reduces the first 256 values; its min/max uses incorrect bit
    // ordering for negative floats. A valid diagnostic reports it.
    float *dorig_scale = alloc_device<float>(1);
    float *dorig_zero = alloc_device<float>(1);
    float *dorig_p95 = alloc_device<float>(1);
    CUDA_OK(cudaMemset(dorig_scale, 0, sizeof(float)));
    CUDA_OK(cudaMemset(dorig_zero, 0, sizeof(float)));
    CUDA_OK(cudaMemset(dorig_p95, 0, sizeof(float)));
    calibrate_min_max<<<1, 256, 2 * sizeof(float)>>>(
        din, dorig_scale, dorig_zero, n);
    CUDA_OK(cudaGetLastError());
    calibrate_percentile<<<1, 256, 256 * sizeof(float)>>>(
        din, dorig_p95, n);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaDeviceSynchronize());
    float original_mm = 0.0f, original_zero = 0.0f, original_p95 = 0.0f;
    CUDA_OK(cudaMemcpy(&original_mm, dorig_scale, sizeof(float),
                       cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(&original_zero, dorig_zero, sizeof(float),
                       cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(&original_p95, dorig_p95, sizeof(float),
                       cudaMemcpyDeviceToHost));

    std::printf(
        "PASS n=%d global min=%g max=%g empirical |x| p95=%g\n"
        "  corrected: minmax scale=%g zp=%g p95 scale=%g\n"
        "  original (diagnostic, not validated): minmax scale=%g zp=%g heuristic scale=%g\n",
        n, gpu_min, gpu_max, gpu_p95, gpu_mm_scale, gpu_mm_zp,
        gpu_p95_scale, original_mm, original_zero, original_p95);

    CUDA_OK(cudaFree(din));
    CUDA_OK(cudaFree(dlo)); CUDA_OK(cudaFree(dhi));
    CUDA_OK(cudaFree(dmin)); CUDA_OK(cudaFree(dmax)); CUDA_OK(cudaFree(dabs));
    CUDA_OK(cudaFree(dorig_scale)); CUDA_OK(cudaFree(dorig_zero));
    CUDA_OK(cudaFree(dorig_p95));
}

int main() {
    // n<=256 also catches first-CTA-only vs multiple-CTA boundary.
    const int sizes[] = {7, 255, 256, 257, 1025, 4099};
    for (int n : sizes) test(n);
    std::puts("SUCCESS GB10 calibrated min/max and actual abs p95: 6/6 CPU-oracle shapes");
    std::puts("Original min/max and 0.95*first-block-max printed only as diagnostics.");
    return 0;
}
