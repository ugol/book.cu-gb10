#include "common.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <climits>

static void require(bool ok, const char *what, u64 n)
{
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s n=%llu\n", what, n);
        std::exit(EXIT_FAILURE);
    }
}

static u64 emulate(u64 n, bool wheel)
{
    const u64 small = small_factor(n);
    if (small || n < 4) return small;
    const u64 limit = isqrt(n);
    u64 best = ULLONG_MAX;
    const u64 count = wheel ? wheel_count(limit) : trial_count(limit);
    // Emulate grid-stride scheduling with a small virtual grid.
    for (u64 tid = 0; tid < 17 && tid < count; ++tid) {
        for (u64 i = tid; i < count; i += 17) {
            const u64 d = wheel ? wheel_factor(n, limit, i) : trial_factor(n, i);
            if (d) best = std::min(best, d);
        }
    }
    return best == ULLONG_MAX ? 0 : best;
}

int main()
{
    for (u64 n = 0; n <= 100000; ++n) {
        const u64 r = isqrt(n);
        require(r*r <= n && (r+1)*(r+1) > n, "isqrt", n);
        const u64 expected = reference(n);
        require(emulate(n, false) == expected, "01", n);
        require(emulate(n, true) == expected, "02", n);
    }

    for (u64 limit = 0; limit <= 10000; ++limit) {
        u64 expected = 0;
        for (u64 d = 5; d <= limit; ++d)
            expected += d % 6 == 1 || d % 6 == 5;
        require(wheel_candidates(limit) == expected, "wheel count", limit);
    }

    constexpr u64 maxroot = 4294967295ULL;
    require(isqrt(ULLONG_MAX) == maxroot, "max", ULLONG_MAX);
    require(isqrt(maxroot * maxroot) == maxroot, "max square", maxroot);
    require(isqrt(maxroot * maxroot - 1) == maxroot - 1, "max square - 1", maxroot);

    const u64 cases[] = {4294967291ULL, 1000006000009ULL, 1000000000039ULL, ULLONG_MAX};
    for (const auto n : cases) {
        const u64 expected = reference(n);
        require(emulate(n, false) == expected, "01 large", n);
        require(emulate(n, true) == expected, "02 large", n);
    }
    std::puts("PASS: 100001 consecutive integers, 10001 wheel counts, uint64 boundaries, large cases");
}
