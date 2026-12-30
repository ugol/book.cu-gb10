#include "omp_schedule.hpp"
#include <array>

static void require(bool ok, const char *what)
{
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(EXIT_FAILURE);
    }
}

int main()
{
    const std::array<std::vector<u64>, 5> groups = {{
        {2}, {3}, {2,3}, {2,3,2,3,3}, {3,3,2,2,2,2,2,3,3,3}
    }};
    for (const auto &g : groups) {
        u64 total = 0;
        for (auto w : g) total += w;
        for (u64 work = 0; work <= 10000; ++work) {
            u64 prefix = 0, prev = 0;
            for (auto w : g) {
                const auto begin = partition_point(work, prefix, total);
                const auto end = partition_point(work, prefix + w, total);
                require(begin == prev && end >= begin && end <= work, "partition coverage");
                require(end - begin == (work*w)/total ||
                        end - begin == (work*w)/total + 1, "weighted size rounding");
                prefix += w;
                prev = end;
            }
            require(prev == work && prefix == total, "partition endpoint");
        }
    }
    require(partition_point(ULLONG_MAX, ULLONG_MAX, ULLONG_MAX) == ULLONG_MAX,
            "uint64 overflow endpoint");
    require(partition_point(ULLONG_MAX, 1, 2) == ULLONG_MAX / 2,
            "uint64 midpoint");

    CpuRanges ranges;
    require(parse_cpu_ranges("5-9,15-19", ranges), "GB10 list");
    for (int cpu = 0; cpu < 20; ++cpu)
        require(contains_cpu(ranges, cpu) == (cpu % 10 >= 5), "GB10 CPU membership");
    require(parse_cpu_ranges("0,2,2147483647", ranges) && contains_cpu(ranges, INT_MAX),
            "single IDs");
    for (const char *bad : {"", "-1", "5-3", "1,", "1--2", "1, 2", "2147483648", "oops"})
        require(!parse_cpu_ranges(bad, ranges), "invalid CPU list rejection");

    if (const char *strategy = std::getenv("PRIMES_SCHEDULE");
        strategy && std::strcmp(strategy, "weighted") == 0) {
        OmpSchedule schedule;
        schedule.init();
        std::vector<std::pair<u64, u64>> ranges(omp_get_max_threads());
        for (u64 work : {0ULL, 1ULL, 17ULL, 1000003ULL, ULLONG_MAX}) {
            int threads = 0;
            #pragma omp parallel
            {
                const int tid = omp_get_thread_num();
                ranges[tid] = schedule.range(work, threads);
            }
            u64 prev = 0;
            require(threads > 0 && threads <= static_cast<int>(ranges.size()), "actual team");
            for (int i = 0; i < threads; ++i) {
                require(ranges[i].first == prev && ranges[i].second >= prev &&
                        ranges[i].second <= work, "actual team coverage");
                prev = ranges[i].second;
            }
            require(prev == work, "actual team endpoint");
        }
        std::puts("PASS: weighted partitions from actual OpenMP team");
    }

    std::puts("PASS: weighted partition coverage, rounding, uint64 boundaries, CPU-list parser");
}
