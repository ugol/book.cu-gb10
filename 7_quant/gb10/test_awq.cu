// GB10 Chapter 9: independent host-side oracle for the ORIGINAL AWQ demo kernels.
// Include the original .cu unchanged, renaming only its demo main.
// The original kernels simulate INT4 rounding in FP32, not packed INT4.
#define main gb10_original_awq_demo_main_not_called
#include "../awq.cu"
#undef main

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_OK(expr) do {                                           \
    cudaError_t err_ = (expr);                                      \
    if (err_ != cudaSuccess) {                                      \
        std::fprintf(stderr, "%s:%d: CUDA error %s\n",              \
                     __FILE__, __LINE__, cudaGetErrorString(err_)); \
        std::exit(EXIT_FAILURE);                                   \
    }                                                              \
} while (false)

template <typename T>
static T *allocate_device(size_t n) {
    T *p = nullptr;
    CUDA_OK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

static void test_shape(int K, int N) {
    std::vector<float> x(K), weights(K * N), scales(K);
    const float activation_pattern[] = {
        0.1f, 25.0f, -0.2f, 0.05f, -18.0f, 0.3f,
        0.0f, 2.5f, -0.4f, 1.0f, -1.5f
    };
    constexpr int NP = sizeof(activation_pattern) / sizeof(activation_pattern[0]);
    for (int k = 0; k < K; ++k)
        x[k] = activation_pattern[k % NP];
    for (int k = 0; k < K; ++k)
        for (int col = 0; col < N; ++col)
            weights[k * N + col] =
                static_cast<float>(((k * 17 + col * 11) % 29) - 14) * 0.125f;

    // CPU reproduces the demonstration's own activation-based scale choice.
    float scale_sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        scales[k] = 1.0f / (std::fabs(x[k]) + 0.1f);
        scale_sum += scales[k];
    }
    const float mean_scale = scale_sum / K;
    for (float &s : scales) s /= mean_scale;

    std::vector<float> cpu_naive(N, 0.0f), cpu_awq(N, 0.0f);
    for (int col = 0; col < N; ++col) {
        float naive = 0.0f, awq = 0.0f;
        for (int k = 0; k < K; ++k) {
            const float w = weights[k * N + col];
            const float q0 = std::round(w * 7.0f) / 7.0f;
            const float adjusted_activation = x[k] * scales[k];
            const float q1 = std::round((w / scales[k]) * 7.0f) / 7.0f;
            naive += x[k] * q0;
            awq += adjusted_activation * q1;
        }
        cpu_naive[col] = naive;
        cpu_awq[col] = awq;
    }

    float *dx = allocate_device<float>(K);
    float *dw = allocate_device<float>(K * N);
    float *ds = allocate_device<float>(K);
    float *dout = allocate_device<float>(N);
    CUDA_OK(cudaMemcpy(dx, x.data(), K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dw, weights.data(), K * N * sizeof(float),
                       cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(ds, scales.data(), K * sizeof(float),
                       cudaMemcpyHostToDevice));

    const int threads = 128, blocks = (N + threads - 1) / threads;
    std::vector<float> gpu_naive(N), gpu_awq(N);
    matmul_naive_quant_kernel<<<blocks, threads>>>(dx, dw, dout, K, N);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaMemcpy(gpu_naive.data(), dout, N * sizeof(float),
                       cudaMemcpyDeviceToHost));
    matmul_awq_quant_kernel<<<blocks, threads>>>(dx, dw, dout, ds, K, N);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaMemcpy(gpu_awq.data(), dout, N * sizeof(float),
                       cudaMemcpyDeviceToHost));
    CUDA_OK(cudaDeviceSynchronize());

    // Allow small FP32 fused-multiply-add / instruction ordering differences.
    // These are mathematical FP32 oracle checks, not bitwise equivalence.
    for (int col = 0; col < N; ++col) {
        const float expect[] = {cpu_naive[col], cpu_awq[col]};
        const float got[] = {gpu_naive[col], gpu_awq[col]};
        for (int m = 0; m < 2; ++m) {
            const float tol = 2e-4f + 2e-5f * std::fabs(expect[m]);
            if (!std::isfinite(got[m]) || std::fabs(got[m] - expect[m]) > tol) {
                std::fprintf(stderr,
                    "FAIL K=%d N=%d col=%d mode=%s expected=%.9g actual=%.9g tolerance=%g\n",
                    K, N, col, m == 0 ? "naive" : "AWQ", expect[m], got[m], tol);
                std::exit(EXIT_FAILURE);
            }
        }
    }

    CUDA_OK(cudaFree(dx));
    CUDA_OK(cudaFree(dw));
    CUDA_OK(cudaFree(ds));
    CUDA_OK(cudaFree(dout));
    std::printf("PASS AWQ/naive K=%d N=%d: both match CPU FP32 oracle\n", K, N);
}

int main() {
    // Includes non-warp N, multiple CTAs, and varying reduction lengths.
    const int shapes[][2] = {{1,1}, {6,4}, {5,17}, {11,129}, {33,257}};
    constexpr int count = sizeof(shapes) / sizeof(shapes[0]);
    for (const auto &shape : shapes) test_shape(shape[0], shape[1]);
    std::printf("SUCCESS AWQ + naive: %d/%d shapes checked against CPU\n",
                count, count);
    return 0;
}
