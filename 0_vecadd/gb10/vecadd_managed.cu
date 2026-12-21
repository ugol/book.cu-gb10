// Managed memory: CPU and GPU access the same allocations; no explicit copies.

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

constexpr int N = 1 << 20;
constexpr int Threads = 256;

__global__ void vector_add(const float* a, const float* b, float* c, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

static bool check(cudaError_t status, const char* operation) {
    if (status == cudaSuccess) return true;
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    return false;
}

int main() {
    float *a = nullptr, *b = nullptr, *c = nullptr;
    constexpr size_t bytes = size_t(N) * sizeof(float);
    int status = EXIT_FAILURE;

    if (!check(cudaMallocManaged(&a, bytes), "cudaMallocManaged(a)")) goto cleanup;
    if (!check(cudaMallocManaged(&b, bytes), "cudaMallocManaged(b)")) goto cleanup;
    if (!check(cudaMallocManaged(&c, bytes), "cudaMallocManaged(c)")) goto cleanup;

    for (int i = 0; i < N; ++i) {
        a[i] = float(i % 1024) * 0.25f;
        b[i] = float(i % 127) * 0.5f;
    }

    vector_add<<<(N + Threads - 1) / Threads, Threads>>>(a, b, c, N);
    if (!check(cudaGetLastError(), "kernel launch")) goto cleanup;
    if (!check(cudaDeviceSynchronize(), "cudaDeviceSynchronize")) goto cleanup;

    for (int i = 0; i < N; ++i) {
        const float expected = a[i] + b[i];
        if (c[i] != expected) {
            std::fprintf(stderr, "FAIL index %d: got %g expected %g\n",
                         i, double(c[i]), double(expected));
            goto cleanup;
        }
    }
    std::printf("PASS managed: %d elements, no cudaMemcpy\n", N);
    status = EXIT_SUCCESS;

cleanup:
    if (c && !check(cudaFree(c), "cudaFree(c)")) status = EXIT_FAILURE;
    if (b && !check(cudaFree(b), "cudaFree(b)")) status = EXIT_FAILURE;
    if (a && !check(cudaFree(a), "cudaFree(a)")) status = EXIT_FAILURE;
    return status;
}
