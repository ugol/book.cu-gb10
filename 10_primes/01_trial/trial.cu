#include "../gpu.hpp"
#include "../common.hpp"

// One potential divisor per logical thread, with grid-stride looping.
__global__ void find_factor(u64 n, u64 limit, u64 *result)
{
    const u64 tid = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 stride = static_cast<u64>(gridDim.x) * blockDim.x;

    for (u64 i = tid; i < trial_count(limit); i += stride) {
        const u64 d = trial_factor(n, i);
        if (d) atomicMin(result, d);
    }
}

#define ALGORITHM "01_trial"
#define WORK_ITEMS(limit) trial_count(limit)
#define CANDIDATES(limit) trial_count(limit)
#include "../driver.hpp"
