#include "../gpu.hpp"
#include "../common.hpp"

// One pair (6k-1, 6k+1) per logical thread.
__global__ void find_factor(u64 n, u64 limit, u64 *result)
{
    const u64 tid = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 stride = static_cast<u64>(gridDim.x) * blockDim.x;

    for (u64 i = tid; i < wheel_count(limit); i += stride) {
        const u64 d = wheel_factor(n, limit, i);
        if (d) atomicMin(result, d);
    }
}

#define ALGORITHM "02_wheel"
#define WORK_ITEMS(limit) wheel_count(limit)
#define CANDIDATES(limit) wheel_candidates(limit)
#include "../driver.hpp"
