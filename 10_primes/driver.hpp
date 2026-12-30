#pragma once

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstring>
#include <vector>

constexpr unsigned THREADS = 256;
constexpr unsigned BLOCKS_PER_SM = 32; // grid cap, not occupancy

struct Result {
    u64 factor;
    u64 candidates;
    unsigned blocks;
    float ms;
    bool ok;
};

struct Device {
    u64 *factor = nullptr;
    GPU(Event_t) start{}, stop{};
    unsigned sms;

    Device() {
        int id = 0;
        DeviceProp prop{};
        CHECK(GPU(GetDevice)(&id));
        CHECK(GPU(GetDeviceProperties)(&prop, id));
        sms = prop.multiProcessorCount;
        std::printf("%s / %s / %s / %u SMs or CUs\n",
                    ALGORITHM, BACKEND, prop.name, sms);
        CHECK(GPU(Malloc)(reinterpret_cast<void **>(&factor), sizeof(u64)));
        CHECK(GPU(EventCreate)(&start));
        CHECK(GPU(EventCreate)(&stop));
    }

    ~Device() {
        CHECK(GPU(EventDestroy)(start));
        CHECK(GPU(EventDestroy)(stop));
        CHECK(GPU(Free)(factor));
    }

    Result run(u64 n, unsigned repetitions) {
        const u64 limit = isqrt(n);
        const u64 small = small_factor(n);
        const u64 work = WORK_ITEMS(limit);
        if (n < 4 || small || !work)
            return {small, 0, 0, 0, true};

        const unsigned blocks = static_cast<unsigned>(std::min(
            (work + THREADS - 1) / THREADS,
            static_cast<u64>(sms) * BLOCKS_PER_SM));

        std::vector<float> times;
        times.reserve(repetitions);

        u64 result = ULLONG_MAX;
        bool ok = true;

        // Warm-up followed by measured iterations. Reset and result
        // readback are deliberately outside the event timing interval.
        for (unsigned i = 0; i <= repetitions; ++i) {
            CHECK(GPU(Memset)(factor, 0xff, sizeof(*factor)));
            CHECK(GPU(EventRecord)(start, 0));
            find_factor<<<blocks, THREADS>>>(n, limit, factor);
            CHECK(GPU(GetLastError)());
            CHECK(GPU(EventRecord)(stop, 0));
            CHECK(GPU(EventSynchronize)(stop));
            float ms = 0;
            CHECK(GPU(EventElapsedTime)(&ms, start, stop));

            u64 value;
            CHECK(GPU(Memcpy)(&value, factor, sizeof(value), GPU(MemcpyDeviceToHost)));
            if (i == 0) result = value;
            else {
                times.push_back(ms);
                ok &= value == result;
            }
        }

        std::sort(times.begin(), times.end());
        const auto m = times.size() / 2;
        const float median = times.size() % 2
            ? times[m] : (times[m-1] + times[m]) / 2;
        return {result == ULLONG_MAX ? 0 : result,
                CANDIDATES(limit), blocks, median, ok};
    }
};

inline bool parse_u64(const char *s, u64 &value)
{
    if (*s < '0' || *s > '9') return false;
    errno = 0;
    char *end = nullptr;
    value = std::strtoull(s, &end, 10);
    return errno != ERANGE && *end == '\0';
}

inline bool test(Device &device)
{
    const struct { u64 n, factor; } cases[] = {
        {0, 0}, {1, 0}, {2, 0}, {3, 0}, {4, 2}, {5, 0},
        {6, 2}, {7, 0}, {9, 3}, {25, 5}, {35, 5}, {49, 7},
        {77, 7}, {121, 11}, {169, 13}, {221, 13}, {1009, 0},
        {65537, 0}, {4294967291ULL, 0},
        {1000006000009ULL, 1000003}, // 1000003^2
        {1000000000039ULL, 0},
        {ULLONG_MAX, 3}
    };
    bool all = true;
    for (const auto &c : cases) {
        const auto r = device.run(c.n, 1);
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
    if (argc == 2 && std::strcmp(argv[1], "--test") == 0) {
        Device device;
        return test(device) ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    u64 n = 1000000000039ULL;
    u64 repetitions = 20;
    if (argc > 3 || (argc > 1 && !parse_u64(argv[1], n)) ||
        (argc > 2 && (!parse_u64(argv[2], repetitions) ||
                      repetitions == 0 || repetitions > 10000))) {
        std::fprintf(stderr, "Usage: %s [unsigned-64-bit-number] [repetitions: 1..10000]\n"
                             "       %s --test\n", argv[0], argv[0]);
        return EXIT_FAILURE;
    }

    Device device;
    const auto r = device.run(n, static_cast<unsigned>(repetitions));
    const auto begin = std::chrono::steady_clock::now();
    const u64 expected = reference(n);
    const auto end = std::chrono::steady_clock::now();
    const double cpu_ms = std::chrono::duration<double, std::milli>(end - begin).count();
    const bool ok = r.ok && r.factor == expected;

    std::printf("N                  %llu\n", n);
    std::printf("sqrt(N) (floor)     %llu\n", isqrt(n));
    if (n < 2) std::puts("Result             neither prime nor composite");
    else if (!r.factor) std::puts("Result             prime");
    else std::printf("Result             composite: %llu x %llu\n", r.factor, n / r.factor);
    std::printf("Candidates         %llu\n", r.candidates);
    std::printf("Grid               %u x %u\n", r.blocks, r.blocks ? THREADS : 0);
    if (r.blocks) {
        std::printf("GPU kernel median  %.6f ms (%llu runs)\n", r.ms, repetitions);
        if (r.ms > 0) std::printf("Candidate rate     %.2f million/s\n", r.candidates / (1000.0 * r.ms));
    } else std::puts("GPU kernel         skipped (host prefilter or empty range)");
    std::printf("CPU reference      %.6f ms (early exit)\n", cpu_ms);
    std::printf("Verification       %s\n", ok ? "PASS" : "FAIL");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
