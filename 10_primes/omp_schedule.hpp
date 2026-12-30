#pragma once

// CPU-only OpenMP scheduling support; never included by CUDA/HIP.
#include "common.hpp"
#include <omp.h>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

// Use wide arithmetic so even the full uint64 range and arbitrary
// prefix weights cannot overflow before the division.
inline u64 partition_point(u64 work, u64 prefix, u64 total)
{
    return static_cast<u64>(static_cast<__uint128_t>(work) * prefix / total);
}

using CpuRanges = std::vector<std::pair<int, int>>;

// Linux CPU list syntax, e.g. 5-9,15-19. No expansion of large ranges.
inline bool parse_cpu_ranges(const char *s, CpuRanges &out)
{
    out.clear();
    if (!s || !*s) return false;
    auto number = [&](int &value) {
        if (*s < '0' || *s > '9') return false;
        char *end = nullptr;
        errno = 0;
        const long v = std::strtol(s, &end, 10);
        if (errno == ERANGE || v > INT_MAX) return false;
        value = static_cast<int>(v);
        s = end;
        return true;
    };
    for (;;) {
        int first, last;
        if (!number(first)) return false;
        last = first;
        if (*s == '-') {
            ++s;
            if (!number(last) || last < first) return false;
        }
        out.emplace_back(first, last);
        if (!*s) return true;
        if (*s++ != ',') return false;
    }
}

inline bool contains_cpu(const CpuRanges &ranges, int cpu)
{
    for (const auto &r : ranges)
        if (cpu >= r.first && cpu <= r.second) return true;
    return false;
}

class OmpSchedule {
    bool weighted_ = false;
    bool contiguous_ = true;
    std::vector<int> weights_; // per OpenMP place, not thread ID
    std::vector<u64> prefix_;  // per-team prefix sums, reused for scans
    std::vector<int> worker_places_;
    const char *name_ = "static";
    int chunk_ = 0;
    int fast_threads_ = 0;
    const char *fast_cpus_ = nullptr;

    [[noreturn]] static void fail(const char *message)
    {
        std::fprintf(stderr, "OpenMP scheduling: %s\n", message);
        std::exit(EXIT_FAILURE);
    }

public:
    void init()
    {
        const char *strategy = std::getenv("PRIMES_SCHEDULE");
        if (strategy && *strategy && std::strcmp(strategy, "weighted") != 0)
            fail("PRIMES_SCHEDULE must be empty or weighted; use OMP_SCHEDULE for standard modes");
        weighted_ = strategy && std::strcmp(strategy, "weighted") == 0;
        if (!weighted_) {
            // Preserve the original contiguous static default. The OpenMP
            // runtime otherwise may default to dynamic scheduling.
            const char *env = std::getenv("OMP_SCHEDULE");
            if (!env || !*env) omp_set_schedule(omp_sched_static, 0);
            omp_sched_t kind;
            omp_get_schedule(&kind, &chunk_);
            const auto base = static_cast<unsigned>(kind) &
                              ~static_cast<unsigned>(omp_sched_monotonic);
            switch (base) {
                case omp_sched_static: name_ = "static"; break;
                case omp_sched_dynamic: name_ = "dynamic"; break;
                case omp_sched_guided: name_ = "guided"; break;
                default: fail("use OMP_SCHEDULE=static, dynamic[,chunk], or guided[,chunk]");
            }
            contiguous_ = base == omp_sched_static && chunk_ == 0;
            return;
        }

        name_ = "weighted";
        fast_cpus_ = std::getenv("PRIMES_FAST_CPUS");
        CpuRanges fast;
        if (!parse_cpu_ranges(fast_cpus_, fast))
            fail("weighted requires PRIMES_FAST_CPUS, e.g. 5-9,15-19");
        const int places = omp_get_num_places();
        if (omp_get_proc_bind() == omp_proc_bind_false || places <= 0)
            fail("weighted requires bound threads (OMP_PROC_BIND=spread OMP_PLACES=cores)");

        weights_.resize(places);
        for (int p = 0; p < places; ++p) {
            const int count = omp_get_place_num_procs(p);
            if (count <= 0) fail("empty OpenMP affinity place");
            std::vector<int> cpus(count);
            omp_get_place_proc_ids(p, cpus.data());
            const bool is_fast = contains_cpu(fast, cpus.front());
            for (int cpu : cpus)
                if (contains_cpu(fast, cpu) != is_fast)
                    fail("mixed fast/slow CPU IDs in one place; use OMP_PLACES=threads");
            weights_[p] = is_fast ? 3 : 2;
        }
        prefix_.resize(static_cast<size_t>(omp_get_max_threads()) + 1);
        worker_places_.resize(prefix_.size() - 1);
    }

    bool weighted() const { return weighted_; }
    bool contiguous() const { return contiguous_; }
    int fast_threads() const { return fast_threads_; }

    void print() const
    {
        if (weighted_)
            std::printf("CPU schedule       weighted (fast CPUs %s; weights 3:2)\n", fast_cpus_);
        else if (chunk_)
            std::printf("CPU schedule       %s, chunk %d\n", name_, chunk_);
        else
            std::printf("CPU schedule       %s (contiguous/default chunk)\n", name_);
    }

    // Collective: all workers call this exactly once in the same parallel
    // region. Determine the actual team and affinity, then split [0, work).
    std::pair<u64, u64> range(u64 work, int &threads)
    {
        const int tid = omp_get_thread_num();
        const int team = omp_get_num_threads();
        const int place = omp_get_place_num();
        if (place < 0 || static_cast<size_t>(place) >= weights_.size())
            fail("worker is not bound to a known OpenMP place");
        if (static_cast<size_t>(team) >= prefix_.size())
            fail("team exceeds allocated weight workspace");
        prefix_[tid + 1] = static_cast<u64>(weights_[place]);
        worker_places_[tid] = place;

        #pragma omp barrier
        #pragma omp single
        {
            threads = team;
            fast_threads_ = 0;
            prefix_[0] = 0;
            for (int i = 1; i <= team; ++i) {
                for (int j = 0; j < i - 1; ++j)
                    if (worker_places_[j] == worker_places_[i - 1])
                        fail("weighted requires one worker per affinity place");
                fast_threads_ += prefix_[i] == 3;
                prefix_[i] += prefix_[i - 1];
            }
        } // implicit barrier: prefix sums ready for every worker

        const u64 total = prefix_[team];
        return {partition_point(work, prefix_[tid], total),
                partition_point(work, prefix_[tid + 1], total)};
    }
};
