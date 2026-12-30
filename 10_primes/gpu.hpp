#pragma once

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define GPU(name) hip##name
#define BACKEND "HIP"
using DeviceProp = hipDeviceProp_t;
#else
#include <cuda_runtime.h>
#define GPU(name) cuda##name
#define BACKEND "CUDA"
using DeviceProp = cudaDeviceProp;
#endif

#include <cstdio>
#include <cstdlib>

#define CHECK(expr) do { \
    const auto status = (expr); \
    if (status != GPU(Success)) { \
        std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, \
                     #expr, GPU(GetErrorString)(status)); \
        std::exit(EXIT_FAILURE); \
    } \
} while (0)
