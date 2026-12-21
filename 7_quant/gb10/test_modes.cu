// GB10 Chapter 9 CPU-oracle tests of ORIGINAL symmetric/asymmetric and
// dynamic/static kernels. Compile once per case with:
//   -DGB10_ASYMMETRIC   or   -DGB10_DYNAMIC
// Preserve original .cu device code, renaming only its demo main.
#if (defined(GB10_ASYMMETRIC) + defined(GB10_DYNAMIC)) != 1
#error "Define exactly one of GB10_ASYMMETRIC and GB10_DYNAMIC"
#endif
#define main gb10_original_demo_main_not_called
#if defined(GB10_ASYMMETRIC)
#include "../int8_uint8.cu"
#else
#include "../dynamic_static.cu"
#endif
#undef main

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA_OK(expr) do {                                           \
    cudaError_t err_ = (expr);                                      \
    if (err_ != cudaSuccess) {                                      \
        std::fprintf(stderr, "%s:%d CUDA: %s\n", __FILE__, __LINE__, \
                     cudaGetErrorString(err_));                      \
        std::exit(EXIT_FAILURE);                                   \
    }                                                               \
} while (false)

template <typename T>
static T *device_alloc(size_t count) {
    T *p = nullptr;
    CUDA_OK(cudaMalloc(&p, sizeof(T) * count));
    return p;
}

static void failure(const char *mode, int n, int index, float expected, float got) {
    std::fprintf(stderr, "FAIL %s N=%d i=%d expected=%.9g actual=%.9g\n",
                 mode, n, index, expected, got);
    std::exit(EXIT_FAILURE);
}

static int quant_symmetric(float x, float scale) {
    float q = std::min(127.0f, std::max(-127.0f, x / scale));
    return static_cast<int>(std::round(q));
}

// This deliberately reflects ORIGINAL source semantics, namely
// round(x/scale) + integer zero point (not round(x/scale + zp)).
static int quant_asymmetric(float x, float scale, int zp) {
    float q = std::round(x / scale) + static_cast<float>(zp);
    return static_cast<int>(std::min(255.0f, std::max(0.0f, q)));
}

static std::vector<float> make_inputs(int n, bool zero = false) {
    const float units[] = {
        0.0f, 0.5f, -0.5f, 1.5f, -1.5f, 6.5f, -6.5f,
        7.0f, -7.0f, 31.0f, -31.0f, 127.0f, -127.0f,
        200.0f, -200.0f, 0.25f, -0.25f, 41.0f, -41.0f
    };
    constexpr int nu = sizeof(units) / sizeof(units[0]);
    std::vector<float> v(n);
    for (int i = 0; i < n; ++i)
        v[i] = zero ? 0.0f : units[(i * 13 + n / 2) % nu] * 0.125f;
    return v;
}

template <typename Q>
static void verify(const char *name, int n, const std::vector<Q> &actual,
                   const std::vector<float> &dequant,
                   const std::vector<float> &input,
                   float scale, bool asymmetric, int zp = 0) {
    for (int i = 0; i < n; ++i) {
        const int expected_q = asymmetric
            ? quant_asymmetric(input[i], scale, zp)
            : quant_symmetric(input[i], scale);
        if (static_cast<int>(actual[i]) != expected_q)
            failure(name, n, i, static_cast<float>(expected_q),
                    static_cast<float>(actual[i]));
        const float expected_out = (static_cast<float>(expected_q) -
                                    (asymmetric ? static_cast<float>(zp) : 0.0f)) * scale;
        if (!std::isfinite(dequant[i]) ||
            std::fabs(expected_out - dequant[i]) > 1e-6f)
            failure(name, n, i, expected_out, dequant[i]);
    }
    std::printf("PASS %-19s n=%d exact integer values + FP32 output\n", name, n);
}

#if defined(GB10_ASYMMETRIC)
static void test_asymmetric(int n, float symmetric_scale,
                            float asymmetric_scale, int zp) {
    const auto input = make_inputs(n);
    float *din = device_alloc<float>(n);
    float *dsymout = device_alloc<float>(n);
    float *dasymout = device_alloc<float>(n);
    int8_t *dsym = device_alloc<int8_t>(n);
    uint8_t *dasym = device_alloc<uint8_t>(n);
    CUDA_OK(cudaMemcpy(din, input.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    const int blocks = (n + 255) / 256;

    quantize_symmetric<<<blocks, 256>>>(din, dsym, symmetric_scale, n);
    CUDA_OK(cudaGetLastError());
    dequantize_symmetric<<<blocks, 256>>>(dsym, dsymout, symmetric_scale, n);
    CUDA_OK(cudaGetLastError());
    quantize_asymmetric<<<blocks, 256>>>(din, dasym, asymmetric_scale,
                                        static_cast<float>(zp), n);
    CUDA_OK(cudaGetLastError());
    dequantize_asymmetric<<<blocks, 256>>>(dasym, dasymout, asymmetric_scale,
                                          static_cast<float>(zp), n);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaDeviceSynchronize());

    std::vector<int8_t> sym(n);
    std::vector<uint8_t> asym(n);
    std::vector<float> symout(n), asymout(n);
    CUDA_OK(cudaMemcpy(sym.data(), dsym, n * sizeof(int8_t), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(asym.data(), dasym, n * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(symout.data(), dsymout, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(asymout.data(), dasymout, n * sizeof(float), cudaMemcpyDeviceToHost));
    verify("symmetric INT8", n, sym, symout, input, symmetric_scale, false);
    verify("asymmetric UINT8", n, asym, asymout, input, asymmetric_scale, true, zp);
    CUDA_OK(cudaFree(din));
    CUDA_OK(cudaFree(dsym));
    CUDA_OK(cudaFree(dasym));
    CUDA_OK(cudaFree(dsymout));
    CUDA_OK(cudaFree(dasymout));
}
#else
static void test_dynamic(int n, bool all_zero) {
    const auto input = make_inputs(n, all_zero);
    float *din = device_alloc<float>(n);
    float *dstaticout = device_alloc<float>(n);
    float *ddynamicout = device_alloc<float>(n);
    int8_t *dstatic = device_alloc<int8_t>(n);
    int8_t *ddynamic = device_alloc<int8_t>(n);
    unsigned int *dmax = device_alloc<unsigned int>(1);
    CUDA_OK(cudaMemcpy(din, input.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemset(dmax, 0, sizeof(unsigned int)));
    const int blocks = (n + 255) / 256;
    const float static_scale = 0.125f;

    // Original global atomicMax float-bits reduction.
    reduce_absmax<<<blocks, 256, 256 * sizeof(float)>>>(din, dmax, n);
    CUDA_OK(cudaGetLastError());
    unsigned int gpu_bits = 0;
    CUDA_OK(cudaMemcpy(&gpu_bits, dmax, sizeof(gpu_bits), cudaMemcpyDeviceToHost));
    float expected_max = 0.0f;
    for (float x : input) expected_max = std::max(expected_max, std::fabs(x));
    unsigned int cpu_bits = 0;
    std::memcpy(&cpu_bits, &expected_max, sizeof(cpu_bits));
    if (gpu_bits != cpu_bits) {
        float actual_max = 0.0f;
        std::memcpy(&actual_max, &gpu_bits, sizeof(actual_max));
        failure("absmax bits", n, -1, expected_max, actual_max);
    }
    const float dynamic_scale = expected_max > 0.0f
                              ? expected_max / 127.0f : 1.0f;
    quantize_static<<<blocks, 256>>>(din, dstatic, static_scale, n);
    CUDA_OK(cudaGetLastError());
    dequantize<<<blocks, 256>>>(dstatic, dstaticout, static_scale, n);
    CUDA_OK(cudaGetLastError());
    quantize_static<<<blocks, 256>>>(din, ddynamic, dynamic_scale, n);
    CUDA_OK(cudaGetLastError());
    dequantize<<<blocks, 256>>>(ddynamic, ddynamicout, dynamic_scale, n);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaDeviceSynchronize());

    std::vector<int8_t> qstatic(n), qdynamic(n);
    std::vector<float> outstatic(n), outdynamic(n);
    CUDA_OK(cudaMemcpy(qstatic.data(), dstatic, n * sizeof(int8_t),
                       cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(qdynamic.data(), ddynamic, n * sizeof(int8_t),
                       cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(outstatic.data(), dstaticout, n * sizeof(float),
                       cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(outdynamic.data(), ddynamicout, n * sizeof(float),
                       cudaMemcpyDeviceToHost));
    verify("static INT8", n, qstatic, outstatic, input, static_scale, false);
    verify("dynamic INT8", n, qdynamic, outdynamic, input, dynamic_scale, false);
    std::printf("PASS absmax reduction n=%d max=%.9g dynamic_scale=%.9g%s\n",
                n, expected_max, dynamic_scale, all_zero ? " all-zero" : "");
    CUDA_OK(cudaFree(din));
    CUDA_OK(cudaFree(dstatic));
    CUDA_OK(cudaFree(ddynamic));
    CUDA_OK(cudaFree(dstaticout));
    CUDA_OK(cudaFree(ddynamicout));
    CUDA_OK(cudaFree(dmax));
}
#endif

int main() {
    const int lengths[] = {1, 7, 255, 257, 1025, 4099};
    for (int n : lengths) {
#if defined(GB10_ASYMMETRIC)
        test_asymmetric(n, 0.125f, 0.0625f, 88);
#else
        test_dynamic(n, false);
#endif
    }
#if defined(GB10_DYNAMIC)
    test_dynamic(257, true); // Zero max must produce the documented scale=1 fallback.
    std::puts("SUCCESS dynamic/static: 7/7 shapes, 14/14 quant paths, 7 absmax checks");
#else
    std::puts("SUCCESS symmetric/asymmetric: 6/6 shapes, 12/12 quant paths");
#endif
    return 0;
}
