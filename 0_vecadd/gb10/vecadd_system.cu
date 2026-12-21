// Pageable system memory: directly pass malloc pointers to GPU when supported.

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
    int pageable = 0;
    if (!check(cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess, 0),
               "cudaDevAttrPageableMemoryAccess")) return EXIT_FAILURE;
    if (!pageable) {
        std::fprintf(stderr,
                     "SKIP: device does not support direct access to pageable system memory\n");
        return 77;
    }

    constexpr size_t bytes = size_t(N) * sizeof(float);
    float* a = static_cast<float*>(std::malloc(bytes));
    float* b = static_cast<float*>(std::malloc(bytes));
    float* c = static_cast<float*>(std::malloc(bytes));
    int status = EXIT_FAILURE;
    if (!a || !b || !c) {
        std::fprintf(stderr, "malloc failed\n");
        goto cleanup;
    }

    for (int i = 0; i < N; ++i) {
        a[i] = float(i % 1024) * 0.25f;
        b[i] = float(i % 127) * 0.5f;
    }

    // CPU and GPU share accessible system memory; no cudaMemcpy.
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
    std::printf("PASS system malloc: %d elements, no cudaMemcpy\n", N);
    status = EXIT_SUCCESS;

cleanup:
    std::free(c);
    std::free(b);
    std::free(a);
    return status;
}
