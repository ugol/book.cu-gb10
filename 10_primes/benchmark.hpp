#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <vector>
#include <climits>

#include "common.hpp"

inline bool parse_u64(const char *s, u64 &value)
{
    if (*s < '0' || *s > '9') return false;
    errno = 0;
    char *end = nullptr;
    value = std::strtoull(s, &end, 10);
    return errno != ERANGE && *end == '\0';
}

struct TestCase {
    u64 n, factor;
};

inline constexpr TestCase TEST_CASES[] = {
    {0, 0}, {1, 0}, {2, 0}, {3, 0}, {4, 2}, {5, 0},
    {6, 2}, {7, 0}, {9, 3}, {25, 5}, {35, 5}, {49, 7},
    {77, 7}, {121, 11}, {169, 13}, {221, 13}, {385, 5}, {1009, 0},
    {5005, 5},
    {65537, 0}, {4294967291ULL, 0},
    {1000006000009ULL, 1000003}, // 1000003^2
    {1000000000039ULL, 0},
    {ULLONG_MAX, 3}
};

template<class T>
T median(std::vector<T> &values)
{
    std::sort(values.begin(), values.end());
    const auto m = values.size() / 2;
    return values.size() % 2 ? values[m] : (values[m-1] + values[m]) / 2;
}
