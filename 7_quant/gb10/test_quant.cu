// GB10 Chapter 9 independent CPU oracle for the ORIGINAL kernels.
//
// Compiled twice, with -DGB10_TEST_INT8 or -DGB10_TEST_INT4.
// We include the upstream .cu file with only main() renamed, so the exact
// original device kernels are exercised without modifying book source.
//
// CPU independently computes quantized integers, INT4 packed bytes and
// dequantized float values; compares GPU results element by element.
#if (defined(GB10_TEST_INT8) + defined(GB10_TEST_INT4)) != 1
#error "Choose exactly one of GB10_TEST_INT8 and GB10_TEST_INT4"
#endif

#define main gb10_original_chapter_main_not_called
#if defined(GB10_TEST_INT8)
#include "../fp32_int8.cu"
#else
#include "../fp32_int4.cu"
#endif
#undef main

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK_CUDA(call) do {                                           \
    cudaError_t e = (call);                                             \
    if (e != cudaSuccess) {                                              \
        std::fprintf(stderr, "%s:%d: CUDA failure: %s\n",               \
                     __FILE__, __LINE__, cudaGetErrorString(e));        \
        std::exit(EXIT_FAILURE);                                        \
    }                                                                   \
} while (false)

// Reference implementation intentionally on CPU, not calling CUDA kernels.
static int cpu_quant(float value, float scale, int limit) {
    const float scaled = value / scale;
    const float clamped = std::min(static_cast<float>(limit),
                                   std::max(-static_cast<float>(limit), scaled));
    return static_cast<int>(std::round(clamped));  // ties away from zero
}

static std::vector<float> make_input(int n, float scale) {
    // Includes zero, representable values, positive/negative half-way
    // rounding, saturation beyond +/-127 or +/-7, and mixed signs.
    const float units[] = {
        0.0f, 0.5f, -0.5f, 1.5f, -1.5f, 2.0f, -2.0f,
        6.5f, -6.5f, 7.0f, -7.0f, 15.0f, -15.0f,
        126.5f, -126.5f, 127.0f, -127.0f,
        200.0f, -200.0f, 0.25f, -0.25f
    };
    constexpr int n_units = sizeof(units) / sizeof(units[0]);
    std::vector<float> values(n);
    for (int i = 0; i < n; ++i) {
        values[i] = units[(i * 13 + n / 2) % n_units] * scale;
    }
    return values;
}

static void test_size(int n, float scale) {
#if defined(GB10_TEST_INT8)
    constexpr int QMAX = 127;
    using Quant = signed char;
    const int count = n;
#else
    constexpr int QMAX = 7;
    using Quant = uint8_t;
    const int count = (n + 1) / 2;
#endif

    auto input = make_input(n, scale);
    std::vector<Quant> cpu_q(count);
    std::vector<float> cpu_out(n);
    for (int i = 0; i < n; ++i) {
        const int q = cpu_quant(input[i], scale, QMAX);
        cpu_out[i] = static_cast<float>(q) * scale;
#if defined(GB10_TEST_INT8)
        cpu_q[i] = static_cast<Quant>(q);
#else
        if ((i & 1) == 0) {
            cpu_q[i / 2] = static_cast<Quant>((q & 0x0f) << 4);
        } else {
            cpu_q[i / 2] = static_cast<Quant>(
                cpu_q[i / 2] | (q & 0x0f));
        }
#endif
    }

    float *d_input = nullptr, *d_output = nullptr;
    Quant *d_quant = nullptr;
    CHECK_CUDA(cudaMalloc(&d_input, static_cast<size_t>(n) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_output, static_cast<size_t>(n) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_quant, static_cast<size_t>(count) * sizeof(Quant)));
    CHECK_CUDA(cudaMemcpy(d_input, input.data(),
                          static_cast<size_t>(n) * sizeof(float),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_quant, 0xa5,
                          static_cast<size_t>(count) * sizeof(Quant)));
    CHECK_CUDA(cudaMemset(d_output, 0xa5,
                          static_cast<size_t>(n) * sizeof(float)));

    constexpr int THREADS = 256;
    const int blocks = (count + THREADS - 1) / THREADS;
#if defined(GB10_TEST_INT8)
    quantize_fp32_to_int8<<<blocks, THREADS>>>(
        d_input, d_quant, scale, n);
    CHECK_CUDA(cudaGetLastError());
    dequantize_int8_to_fp32<<<blocks, THREADS>>>(
        d_quant, d_output, scale, n);
#else
    quantize_fp32_to_int4_packed<<<blocks, THREADS>>>(
        d_input, d_quant, scale, n);
    CHECK_CUDA(cudaGetLastError());
    dequantize_int4_to_fp32_packed<<<blocks, THREADS>>>(
        d_quant, d_output, scale, n);
#endif
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<Quant> gpu_q(count);
    std::vector<float> gpu_out(n);
    CHECK_CUDA(cudaMemcpy(gpu_q.data(), d_quant,
                          static_cast<size_t>(count) * sizeof(Quant),
                          cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(gpu_out.data(), d_output,
                          static_cast<size_t>(n) * sizeof(float),
                          cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d_input));
    CHECK_CUDA(cudaFree(d_output));
    CHECK_CUDA(cudaFree(d_quant));

    for (int i = 0; i < count; ++i) {
        if (cpu_q[i] != gpu_q[i]) {
            std::fprintf(stderr,
                "FAIL n=%d packed/quant index=%d expected=0x%02x actual=0x%02x\n",
                n, i, static_cast<unsigned>(static_cast<uint8_t>(cpu_q[i])),
                static_cast<unsigned>(static_cast<uint8_t>(gpu_q[i])));
            std::exit(EXIT_FAILURE);
        }
    }
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(gpu_out[i]) ||
            std::fabs(cpu_out[i] - gpu_out[i]) > 1e-6f) {
            std::fprintf(stderr,
                "FAIL n=%d dequant index=%d expected=%g actual=%g\n",
                n, i, cpu_out[i], gpu_out[i]);
            std::exit(EXIT_FAILURE);
        }
    }
#if defined(GB10_TEST_INT8)
    std::printf("PASS INT8 n=%d: %d bytes, %d FP32 outputs\n",
                n, count, n);
#else
    std::printf("PASS packed INT4 n=%d: %d bytes, %d FP32 outputs\n",
                n, count, n);
#endif
}

int main() {
    // Small, exactly one block, and multi-block lengths. Odd sizes
    // ensure the final low nibble remains zero on the INT4 path.
    const int lengths[] = {
        1, 2, 3, 7, 31, 32, 33, 255, 256, 257,
        511, 512, 513, 1023, 1024, 1025
    };
#if defined(GB10_TEST_INT8)
    const float scale = 0.125f;  // exactly representable binary scale
#else
    const float scale = 0.25f;
#endif
    for (int n : lengths) test_size(n, scale);
    std::printf("SUCCESS: 16/16 independent CPU-oracle sizes passed\n");
    return 0;
}
