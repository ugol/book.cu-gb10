// GB10 Chapter 9: independent CPU oracle for four ORIGINAL scale-granularity kernels.
//
// Build separately with one -DGB10_CASE_{TENSOR,GROUP,BLOCK,CHANNEL}.
// The upstream .cu is included verbatim, renaming only its demo main.
// Tests compare GPU int8 bytes AND dequantized float output against a
// separate host-side index mapping and quantization implementation.
#if (defined(GB10_CASE_TENSOR) + defined(GB10_CASE_GROUP) + \
     defined(GB10_CASE_BLOCK) + defined(GB10_CASE_CHANNEL)) != 1
#error "Define exactly one GB10_CASE_*"
#endif

#define main gb10_original_demo_main_not_called
#if defined(GB10_CASE_TENSOR)
#include "../tensorwise.cu"
#define CASE_NAME "tensorwise"
#elif defined(GB10_CASE_GROUP)
#include "../groupwise.cu"
#define CASE_NAME "groupwise"
#elif defined(GB10_CASE_BLOCK)
#include "../blockwise.cu"
#define CASE_NAME "blockwise"
#else
#include "../channelwise.cu"
#define CASE_NAME "channelwise"
#endif
#undef main

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_OK(call) do {                                              \
    const cudaError_t err = (call);                                      \
    if (err != cudaSuccess) {                                           \
        std::fprintf(stderr, "%s:%d: CUDA error: %s\n",                  \
                     __FILE__, __LINE__, cudaGetErrorString(err));      \
        std::exit(EXIT_FAILURE);                                       \
    }                                                                  \
} while (false)

struct Shape {
    int height;          // 2D tensor height (block-wise only)
    int width;           // 2D tensor width (block-wise only)
    int group_size;      // contiguous elements/group
    int block_height;
    int block_width;
    int channels;        // innermost dimension
};

// Independent host mapping of linear element to its quantization-scale index.
// For BxTxC channel-wise tensors, flat index modulo C selects the channel.
static int cpu_scale_index(int i, Shape s) {
#if defined(GB10_CASE_TENSOR)
    (void)i; (void)s;
    return 0;
#elif defined(GB10_CASE_GROUP)
    return i / s.group_size;
#elif defined(GB10_CASE_BLOCK)
    const int row = i / s.width;
    const int col = i - row * s.width;
    const int block_columns = (s.width + s.block_width - 1) / s.block_width;
    return (row / s.block_height) * block_columns + (col / s.block_width);
#else
    return i % s.channels;
#endif
}

static int scale_count(Shape s) {
#if defined(GB10_CASE_TENSOR)
    return 1;
#elif defined(GB10_CASE_GROUP)
    return (s.height * s.width + s.group_size - 1) / s.group_size;
#elif defined(GB10_CASE_BLOCK)
    return ((s.height + s.block_height - 1) / s.block_height) *
           ((s.width + s.block_width - 1) / s.block_width);
#else
    return s.channels;
#endif
}

static void test_shape(Shape s) {
    const int n = s.height * s.width;
    const int ns = scale_count(s);
    if (n <= 0 || ns <= 0) std::exit(EXIT_FAILURE);

    // Every scale is an exactly representable power-of-two fraction,
    // with an intentionally different scale assigned to adjacent groups.
    std::vector<float> scales(ns);
    for (int k = 0; k < ns; ++k)
        scales[k] = std::ldexp(0.125f, k % 4);

    const float units[] = {
        0.0f, 0.5f, -0.5f, 1.5f, -1.5f, 2.0f, -2.0f,
        6.5f, -6.5f, 7.0f, -7.0f, 126.5f, -126.5f,
        127.0f, -127.0f, 200.0f, -200.0f, 0.25f, -0.25f,
        12.0f, -12.0f, 67.5f, -67.5f
    };
    constexpr int nu = sizeof(units) / sizeof(units[0]);
    std::vector<float> input(n), expected_float(n), actual_float(n);
    std::vector<int8_t> expected_q(n), actual_q(n);

    for (int i = 0; i < n; ++i) {
        const int k = cpu_scale_index(i, s);
        if (k < 0 || k >= ns) {
            std::fprintf(stderr, "CPU mapping out of bounds at %d: %d / %d\n",
                         i, k, ns);
            std::exit(EXIT_FAILURE);
        }
        // Inputs depend on both element index and its scale bucket.
        input[i] = units[(i * 7 + k * 3) % nu] * scales[k];
        const float qf = input[i] / scales[k];
        const float clipped = std::max(-127.0f, std::min(127.0f, qf));
        const int q = static_cast<int>(std::round(clipped));
        expected_q[i] = static_cast<int8_t>(q);
        expected_float[i] = static_cast<float>(q) * scales[k];
    }

    float *din = nullptr, *dout = nullptr;
#if !defined(GB10_CASE_TENSOR)
    float *dscale = nullptr;
#endif
    int8_t *dq = nullptr;
    CUDA_OK(cudaMalloc(&din, static_cast<size_t>(n) * sizeof(float)));
    CUDA_OK(cudaMalloc(&dout, static_cast<size_t>(n) * sizeof(float)));
    CUDA_OK(cudaMalloc(&dq, static_cast<size_t>(n) * sizeof(int8_t)));
#if !defined(GB10_CASE_TENSOR)
    CUDA_OK(cudaMalloc(&dscale, static_cast<size_t>(ns) * sizeof(float)));
    CUDA_OK(cudaMemcpy(dscale, scales.data(),
                       static_cast<size_t>(ns) * sizeof(float),
                       cudaMemcpyHostToDevice));
#endif
    CUDA_OK(cudaMemcpy(din, input.data(),
                       static_cast<size_t>(n) * sizeof(float),
                       cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemset(dq, 0xa5, static_cast<size_t>(n) * sizeof(int8_t)));
    CUDA_OK(cudaMemset(dout, 0xa5, static_cast<size_t>(n) * sizeof(float)));

    constexpr int THREADS = 256;
    const int blocks = (n + THREADS - 1) / THREADS;
#if defined(GB10_CASE_TENSOR)
    quantize_tensorwise<<<blocks, THREADS>>>(din, dq, scales[0], n);
    CUDA_OK(cudaGetLastError());
    dequantize_tensorwise<<<blocks, THREADS>>>(dq, dout, scales[0], n);
#elif defined(GB10_CASE_GROUP)
    quantize_groupwise<<<blocks, THREADS>>>(din, dq, dscale, s.group_size, n);
    CUDA_OK(cudaGetLastError());
    dequantize_groupwise<<<blocks, THREADS>>>(dq, dout, dscale, s.group_size, n);
#elif defined(GB10_CASE_BLOCK)
    quantize_blockwise<<<blocks, THREADS>>>(
        din, dq, dscale, s.block_height, s.block_width,
        s.height, s.width, n);
    CUDA_OK(cudaGetLastError());
    dequantize_blockwise<<<blocks, THREADS>>>(
        dq, dout, dscale, s.block_height, s.block_width,
        s.height, s.width, n);
#else
    quantize_channelwise<<<blocks, THREADS>>>(din, dq, dscale, s.channels, n);
    CUDA_OK(cudaGetLastError());
    dequantize_channelwise<<<blocks, THREADS>>>(dq, dout, dscale, s.channels, n);
#endif
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(actual_q.data(), dq,
                       static_cast<size_t>(n) * sizeof(int8_t),
                       cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(actual_float.data(), dout,
                       static_cast<size_t>(n) * sizeof(float),
                       cudaMemcpyDeviceToHost));

    for (int i = 0; i < n; ++i) {
        if (actual_q[i] != expected_q[i]) {
            std::fprintf(stderr,
                "FAIL %s n=%d i=%d group=%d: q expected=%d got=%d\n",
                CASE_NAME, n, i, cpu_scale_index(i, s),
                static_cast<int>(expected_q[i]), static_cast<int>(actual_q[i]));
            std::exit(EXIT_FAILURE);
        }
        if (!std::isfinite(actual_float[i]) ||
            std::fabs(expected_float[i] - actual_float[i]) > 1e-6f) {
            std::fprintf(stderr,
                "FAIL %s n=%d i=%d group=%d: dequant expected=%g got=%g\n",
                CASE_NAME, n, i, cpu_scale_index(i, s),
                expected_float[i], actual_float[i]);
            std::exit(EXIT_FAILURE);
        }
    }

    CUDA_OK(cudaFree(din));
    CUDA_OK(cudaFree(dout));
    CUDA_OK(cudaFree(dq));
#if !defined(GB10_CASE_TENSOR)
    CUDA_OK(cudaFree(dscale));
#endif
    std::printf("PASS %-11s n=%d scales=%d: exact INT8 values, FP32 dequant\n",
                CASE_NAME, n, ns);
}

int main() {
#if defined(GB10_CASE_TENSOR)
    const Shape cases[] = {
        {1, 1, 1, 1, 1, 1}, {1, 7, 1, 1, 1, 1},
        {1, 257, 1, 1, 1, 1}, {1, 1025, 1, 1, 1, 1}
    };
#elif defined(GB10_CASE_GROUP)
    const Shape cases[] = {
        {1, 1, 1, 1, 1, 1}, {1, 33, 7, 1, 1, 1},
        {1, 257, 16, 1, 1, 1}, {1, 1025, 64, 1, 1, 1}
    };
#elif defined(GB10_CASE_BLOCK)
    // Non-divisible spatial block dimensions check edge blocks.
    const Shape cases[] = {
        {1, 1, 1, 1, 1, 1}, {3, 5, 1, 2, 3, 1},
        {17, 19, 1, 6, 7, 1}, {33, 41, 1, 8, 11, 1}
    };
#else
    // Last-dimension channels across multiple B×T rows and CTAs.
    const Shape cases[] = {
        {1, 1, 1, 1, 1, 1}, {3, 7, 1, 1, 1, 7},
        {11, 13, 1, 1, 1, 13}, {9, 129, 1, 1, 1, 129}
    };
#endif
    constexpr int total = sizeof(cases) / sizeof(cases[0]);
    for (Shape s : cases) test_shape(s);
    std::printf("SUCCESS %s: %d/%d independent CPU-oracle shapes PASS\n",
                CASE_NAME, total, total);
    return 0;
}
