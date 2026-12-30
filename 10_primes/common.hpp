#pragma once

#include <cstdint>
#include <cmath>

using u64 = unsigned long long;
static_assert(sizeof(u64) == 8);

#if defined(__CUDACC__) || defined(__HIPCC__)
#define HD __host__ __device__
#else
#define HD
#endif

// The floating-point estimate may round up or down. Correct it using
// division, not multiplication, to avoid overflow at UINT64_MAX.
inline u64 isqrt(u64 n)
{
    if (n == 0) return 0;
    u64 r = static_cast<u64>(std::sqrt(static_cast<double>(n)));
    while (r > n / r) --r;
    while (r + 1 <= n / (r + 1)) ++r;
    return r;
}

// Shared prefilter, used by both GPU programs.
// 0 denotes no factor found (or n < 2).
inline u64 small_factor(u64 n)
{
    if (n > 2 && n % 2 == 0) return 2;
    if (n > 3 && n % 3 == 0) return 3;
    return 0;
}

// Independent reference: test odd divisors in increasing order.
inline u64 reference(u64 n)
{
    if (n < 4) return 0;
    if (n % 2 == 0) return 2;
    for (u64 d = 3; d <= n / d; d += 2)
        if (n % d == 0) return d;
    return 0;
}

// After the common 2/3 prefilter, 01 scans all integers from 5.
// This is deliberately redundant: 02 removes multiples of 2 and 3.
HD inline u64 trial_count(u64 limit)
{
    return limit >= 5 ? limit - 4 : 0;
}

HD inline u64 trial_factor(u64 n, u64 i)
{
    const u64 d = i + 5;
    return n % d == 0 ? d : 0;
}

// Number of pairs that might contain a divisor <= limit.
HD inline u64 wheel_count(u64 limit)
{
    return limit >= 5 ? (limit + 1) / 6 : 0;
}

HD inline u64 wheel_factor(u64 n, u64 limit, u64 i)
{
    const u64 a = 6 * (i + 1) - 1;
    const u64 b = a + 2;
    if (n % a == 0) return a;
    if (b <= limit && n % b == 0) return b;
    return 0;
}

inline u64 wheel_candidates(u64 limit)
{
    const u64 pairs = wheel_count(limit);
    return pairs * 2 - (pairs && 6 * pairs + 1 > limit ? 1 : 0);
}
