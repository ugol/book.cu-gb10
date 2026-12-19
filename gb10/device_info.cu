// NVIDIA DGX Spark / GB10 device introspection.
// Build: nvcc -O2 -arch=sm_121 gb10/device_info.cu -o gb10/device_info
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

static void check(cudaError_t result, const char* operation) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(result));
        std::exit(EXIT_FAILURE);
    }
}

int main() {
    int count = 0;
    check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
    std::printf("CUDA devices: %d\n", count);
    for (int id = 0; id < count; ++id) {
        cudaDeviceProp p{};
        check(cudaGetDeviceProperties(&p, id), "cudaGetDeviceProperties");
        std::printf("\n[%d] %s\n", id, p.name);
        std::printf("  Compute capability: %d.%d\n", p.major, p.minor);
        std::printf("  Total global memory: %.2f GiB\n", double(p.totalGlobalMem) / (1024*1024*1024.0));
        std::printf("  Multiprocessors: %d\n", p.multiProcessorCount);
        std::printf("  Warp size: %d\n", p.warpSize);
        std::printf("  Threads per block: %d\n", p.maxThreadsPerBlock);
        std::printf("  Shared memory per block: %zu bytes\n", p.sharedMemPerBlock);
        int memoryClockKHz = 0;
        cudaError_t clockStatus = cudaDeviceGetAttribute(&memoryClockKHz, cudaDevAttrMemoryClockRate, id);
        if (clockStatus == cudaSuccess)
            std::printf("  Memory clock (kHz): %d\n", memoryClockKHz);
        else
            std::printf("  Memory clock: unavailable (%s)\n", cudaGetErrorString(clockStatus));
        int managed=0, concurrent=0, pageable=0, hosttables=0;
        check(cudaDeviceGetAttribute(&managed, cudaDevAttrManagedMemory, id), "managed memory attribute");
        check(cudaDeviceGetAttribute(&concurrent, cudaDevAttrConcurrentManagedAccess, id), "concurrent managed attribute");
        // Newer attributes can return cudaErrorInvalidValue on older toolkits/drivers.
        cudaError_t e1 = cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess, id);
        cudaError_t e2 = cudaDeviceGetAttribute(&hosttables, cudaDevAttrPageableMemoryAccessUsesHostPageTables, id);
        std::printf("  Managed memory: %d\n", managed);
        std::printf("  Concurrent managed access: %d\n", concurrent);
        if (e1 == cudaSuccess) std::printf("  Pageable memory access: %d\n", pageable);
        else std::printf("  Pageable memory access: unavailable (%s)\n", cudaGetErrorString(e1));
        if (e2 == cudaSuccess) std::printf("  Uses host page tables: %d\n", hosttables);
        else std::printf("  Host page tables: unavailable (%s)\n", cudaGetErrorString(e2));
        if (p.major != 12 || p.minor != 1)
            std::fprintf(stderr, "  WARNING: expected GB10 compute capability 12.1\n");
    }
}
