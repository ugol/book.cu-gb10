// One source, four binaries: baseline/wheel × serial/OpenMP.
#include "benchmark.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>

#ifdef _OPENMP
#include "omp_schedule.hpp"
static OmpSchedule schedule;
constexpr const char *BACKEND = "OpenMP";
#else
constexpr const char *BACKEND = "serial CPU";
#endif

#if WHEEL == 1
constexpr const char *ALGORITHM = "02_wheel";
inline u64 work_items(u64 limit) { return wheel_count(limit); }
inline u64 candidates(u64 limit) { return wheel_candidates(limit); }
inline u64 check_item(u64 n, u64 limit, u64 i)
{
    return wheel_factor(n, limit, i);
}
#else
constexpr const char *ALGORITHM = "01_trial";
inline u64 work_items(u64 limit) { return trial_count(limit); }
inline u64 candidates(u64 limit) { return trial_count(limit); }
inline u64 check_item(u64 n, u64, u64 i)
{
    return trial_factor(n, i);
}
#endif

// No global early exit: identical candidate work to the matching GPU
// algorithm. A per-thread minimum and an OpenMP min reduction replace
// atomicMin, avoiding shared writes in the inner loop.
static u64 scan(u64 n, u64 limit, u64 work, int &threads)
{
    u64 best = ULLONG_MAX;
#ifdef _OPENMP
    #pragma omp parallel reduction(min:best)
    {
        if (schedule.weighted()) {
            const auto [begin, end] = schedule.range(work, threads);
            for (u64 i = begin; i < end; ++i) {
                const u64 d = check_item(n, limit, i);
                if (d && d < best) best = d;
            }
        } else {
            #pragma omp master
            threads = omp_get_num_threads();

            if (schedule.contiguous()) {
                // Keep the original static baseline, including code generation.
                #pragma omp for schedule(static)
                for (u64 i = 0; i < work; ++i) {
                    const u64 d = check_item(n, limit, i);
                    if (d && d < best) best = d;
                }
            } else {
                // Standard OpenMP runtime scheduling (including static,chunk).
                #pragma omp for schedule(runtime)
                for (u64 i = 0; i < work; ++i) {
                    const u64 d = check_item(n, limit, i);
                    if (d && d < best) best = d;
                }
            }
        }
    }
#else
    threads = 1;
    for (u64 i = 0; i < work; ++i) {
        const u64 d = check_item(n, limit, i);
        if (d && d < best) best = d;
    }
#endif
    return best == ULLONG_MAX ? 0 : best;
}

struct Result {
    u64 factor, count;
    int threads;
    double ms;
    bool ok;
};

static Result run(u64 n, unsigned repetitions)
{
    const u64 limit = isqrt(n);
    const u64 small = small_factor(n);
    const u64 work = work_items(limit);
    if (n < 4 || small || !work)
        return {small, 0, 0, 0, true};

    std::vector<double> times;
    times.reserve(repetitions);

    // Re-read the runtime input on each measured pass so the serial
    // compiler cannot reuse a previous result by hoisting a pure scan.
    const volatile u64 input = n;
    int threads = 0;
    const u64 expected = scan(input, limit, work, threads); // warm-up
    bool ok = true;

    for (unsigned i = 0; i < repetitions; ++i) {
        const auto start = std::chrono::steady_clock::now();
        const u64 factor = scan(input, limit, work, threads);
        const auto stop = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
        ok &= factor == expected;
    }
    return {expected, candidates(limit), threads, median(times), ok};
}

static bool test()
{
    bool all = true;
    for (const auto &c : TEST_CASES) {
        const auto r = run(c.n, 2);
        const bool ok = r.ok && r.factor == c.factor &&
                        reference(c.n) == c.factor;
        std::printf("n=%20llu factor=%10llu %s\n",
                    c.n, r.factor, ok ? "PASS" : "FAIL");
        all &= ok;
    }
    return all;
}

int main(int argc, char **argv)
{
    std::printf("%s / %s\n", ALGORITHM, BACKEND);
#ifdef _OPENMP
    schedule.init();
    schedule.print();
#endif
    if (argc == 2 && std::strcmp(argv[1], "--test") == 0)
        return test() ? EXIT_SUCCESS : EXIT_FAILURE;

    u64 n = 1000000000039ULL;
    u64 repetitions = 20;
    if (argc > 3 || (argc > 1 && !parse_u64(argv[1], n)) ||
        (argc > 2 && (!parse_u64(argv[2], repetitions) ||
                      repetitions == 0 || repetitions > 10000))) {
        std::fprintf(stderr, "Usage: %s [unsigned-64-bit-number] [repetitions: 1..10000]\n"
                             "       %s --test\n", argv[0], argv[0]);
        return EXIT_FAILURE;
    }
    const auto r = run(n, static_cast<unsigned>(repetitions));
    const bool ok = r.ok && r.factor == reference(n);

    std::printf("N                  %llu\n", n);
    std::printf("sqrt(N) (floor)     %llu\n", isqrt(n));
    if (n < 2) std::puts("Result             neither prime nor composite");
    else if (!r.factor) std::puts("Result             prime");
    else std::printf("Result             composite: %llu x %llu\n", r.factor, n / r.factor);
    std::printf("Candidates         %llu\n", r.count);
    std::printf("CPU threads        %d\n", r.threads);
    if (r.threads) {
#ifdef _OPENMP
        if (schedule.weighted())
            std::printf("CPU weighted team  %d fast, %d slow\n",
                        schedule.fast_threads(), r.threads - schedule.fast_threads());
#endif
        std::printf("CPU scan median    %.6f ms (%llu runs)\n", r.ms, repetitions);
        if (r.ms > 0) std::printf("Candidate rate     %.2f million/s\n", r.count / (1000.0 * r.ms));
    } else std::puts("CPU scan           skipped (host prefilter or empty range)");
    std::printf("Verification       %s\n", ok ? "PASS" : "FAIL");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
