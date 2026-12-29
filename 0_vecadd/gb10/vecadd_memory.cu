// One FP32 vector-add kernel, five host/device allocation strategies.
#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
using Tick = Clock::time_point;
constexpr int Threads = 256;

static double ms(Tick start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

static void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(status));
}
#define CUDA(call) check((call), #call)

__global__ void vector_add(const float* a, const float* b, float* c, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

enum class Mode { Pageable, Pinned, Managed, Mapped, System };
constexpr Mode Modes[] = {
    Mode::Pageable, Mode::Pinned, Mode::Managed, Mode::Mapped, Mode::System
};

static const char* name(Mode mode) {
    switch (mode) {
        case Mode::Pageable: return "pageable";
        case Mode::Pinned:   return "pinned";
        case Mode::Managed:  return "managed";
        case Mode::Mapped:   return "mapped";
        case Mode::System:   return "system";
    }
    return "unknown";
}

static bool explicit_copy(Mode mode) {
    return mode == Mode::Pageable || mode == Mode::Pinned;
}

struct Buffers {
    Mode mode;
    size_t bytes;
    float* h[3] = {};
    float* d[3] = {};

    Buffers(Mode m, size_t b) : mode(m), bytes(b) {}
    Buffers(const Buffers&) = delete;
    Buffers& operator=(const Buffers&) = delete;

    void allocate() {
        for (int i = 0; i < 3; ++i) {
            switch (mode) {
                case Mode::Pageable:
                case Mode::System:
                    h[i] = static_cast<float*>(std::malloc(bytes));
                    if (!h[i]) throw std::runtime_error("malloc failed");
                    break;
                case Mode::Pinned:
                    CUDA(cudaMallocHost(&h[i], bytes));
                    break;
                case Mode::Managed:
                    CUDA(cudaMallocManaged(&h[i], bytes));
                    break;
                case Mode::Mapped:
                    CUDA(cudaHostAlloc(&h[i], bytes, cudaHostAllocMapped));
                    break;
            }
            if (explicit_copy(mode))
                CUDA(cudaMalloc(&d[i], bytes));
            else if (mode == Mode::Mapped)
                CUDA(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d[i]), h[i], 0));
            else
                d[i] = h[i];
        }
    }

    // One owned allocation per shared buffer; two per explicit-copy buffer.
    ~Buffers() {
        for (int i = 0; i < 3; ++i) {
            if (explicit_copy(mode) && d[i]) (void)cudaFree(d[i]);
            if (!h[i]) continue;
            if (mode == Mode::Managed) (void)cudaFree(h[i]);
            else if (mode == Mode::Pinned || mode == Mode::Mapped)
                (void)cudaFreeHost(h[i]);
            else std::free(h[i]);
        }
    }
};

struct Events {
    cudaEvent_t start = nullptr, stop = nullptr;
    Events() {
        CUDA(cudaEventCreate(&start));
        const auto status = cudaEventCreate(&stop);
        if (status != cudaSuccess) {
            (void)cudaEventDestroy(start);
            check(status, "cudaEventCreate(stop)");
        }
    }
    ~Events() {
        (void)cudaEventDestroy(stop);
        (void)cudaEventDestroy(start);
    }
    Events(const Events&) = delete;
    Events& operator=(const Events&) = delete;

    void begin() { CUDA(cudaEventRecord(start)); }
    double end() {
        CUDA(cudaEventRecord(stop));
        CUDA(cudaEventSynchronize(stop));
        float elapsed = 0;
        CUDA(cudaEventElapsedTime(&elapsed, start, stop));
        return elapsed;
    }
};

// Exact binary fractions: no tolerance or CPU reference array needed.
// Vary salt for every transaction so stale results cannot pass validation.
static float input_a(size_t i, size_t salt) {
    return float((i + salt) % 1024) * 0.25f;
}
static float input_b(size_t i, size_t salt) {
    return float((i + 17 * salt) % 127) * 0.5f;
}
static void initialize(Buffers& b, size_t n, size_t salt) {
    for (size_t i = 0; i < n; ++i) {
        b.h[0][i] = input_a(i, salt);
        b.h[1][i] = input_b(i, salt);
        b.h[2][i] = -1.0f;
    }
}
static void validate(const Buffers& b, size_t n, size_t salt) {
    for (size_t i = 0; i < n; ++i) {
        const float expected = input_a(i, salt) + input_b(i, salt);
        if (b.h[2][i] != expected) {
            std::fprintf(stderr, "%s FAIL index %zu: got %g expected %g\n",
                         name(b.mode), i, double(b.h[2][i]), double(expected));
            throw std::runtime_error("incorrect vector addition");
        }
    }
}

static void upload(const Buffers& b) {
    CUDA(cudaMemcpy(b.d[0], b.h[0], b.bytes, cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(b.d[1], b.h[1], b.bytes, cudaMemcpyHostToDevice));
    // Include completion even if pageable cudaMemcpy returned after staging.
    CUDA(cudaDeviceSynchronize());
}
static void download(const Buffers& b) {
    CUDA(cudaMemcpy(b.h[2], b.d[2], b.bytes, cudaMemcpyDeviceToHost));
    CUDA(cudaDeviceSynchronize());
}
static void launch(const Buffers& b, size_t n, int blocks) {
    vector_add<<<blocks, Threads>>>(b.d[0], b.d[1], b.d[2], n);
    CUDA(cudaGetLastError());
}

struct Transaction {
    double init = 0, h2d = 0, gpu = 0, run = 0, d2h = 0, read = 0, total = 0;
};

static Transaction transaction(Buffers& b, size_t n, int blocks,
                               size_t salt, Events& events) {
    Transaction t;
    const auto start = Clock::now();
    auto tick = start;
    initialize(b, n, salt);
    t.init = ms(tick);

    if (explicit_copy(b.mode)) {
        tick = Clock::now();
        upload(b);
        t.h2d = ms(tick);
    }

    tick = Clock::now();
    events.begin();
    launch(b, n, blocks);
    t.gpu = events.end();  // waits for the GPU; CPU can now read shared data
    t.run = ms(tick);

    if (explicit_copy(b.mode)) {
        tick = Clock::now();
        download(b);
        t.d2h = ms(tick);
    }

    // Read every CPU result, including any implicit first-access/coherence cost.
    tick = Clock::now();
    validate(b, n, salt);
    t.read = ms(tick);
    t.total = ms(start);
    return t;
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t mid = v.size() / 2;
    return v.size() % 2 ? v[mid] : (v[mid - 1] + v[mid]) / 2;
}
static Transaction medians(const std::vector<Transaction>& rows) {
    Transaction t;
    for (auto field : {&Transaction::init, &Transaction::h2d, &Transaction::gpu,
                       &Transaction::run, &Transaction::d2h, &Transaction::read,
                       &Transaction::total}) {
        std::vector<double> values;
        for (const auto& row : rows) values.push_back(row.*field);
        t.*field = median(values);
    }
    return t;
}

struct Result {
    Mode mode;
    double mib, alloc, kernel, gbps;
    Transaction first, repeated;
};

static Result benchmark(Mode mode, size_t n, int blocks, int iterations,
                        int samples) {
    Buffers b(mode, n * sizeof(float));
    const auto start = Clock::now();
    b.allocate();
    const double alloc = ms(start);
    const double mib = double(b.bytes) * (explicit_copy(mode) ? 6 : 3)
                       / (1024 * 1024);
    Events events;
    const auto first = transaction(b, n, blocks, 0, events);
    std::vector<Transaction> rows;
    for (int i = 0; i < samples; ++i)
        rows.push_back(transaction(b, n, blocks, size_t(i) + 1, events));

    // No CPU array access during this phase. Reuse resident/warmed inputs.
    for (int i = 0; i < 3; ++i) launch(b, n, blocks);
    CUDA(cudaDeviceSynchronize());
    std::vector<double> times;
    for (int s = 0; s < samples; ++s) {
        events.begin();
        for (int i = 0; i < iterations; ++i) launch(b, n, blocks);
        times.push_back(events.end() / iterations);
    }
    const double kernel = median(times);
    if (explicit_copy(mode)) download(b);
    validate(b, n, size_t(samples));
    const double gbps = kernel > 0 ? 3.0 * b.bytes / (kernel * 1e6) : 0;
    return {mode, mib, alloc, kernel, gbps, first, medians(rows)};
}

static size_t positive(const char* s, size_t maximum) {
    if (*s < '0' || *s > '9') throw std::runtime_error("invalid positive integer");
    char* end = nullptr;
    errno = 0;
    const auto v = std::strtoull(s, &end, 10);
    if (errno || *end || !v || v > maximum)
        throw std::runtime_error(std::string("invalid positive integer: ") + s);
    return size_t(v);
}

static void report(const std::vector<Result>& results, bool first) {
    std::printf("\n%s transaction (wall-clock ms, except gpu_event):\n",
                first ? "First" : "Repeated median");
    std::printf("%-10s %10s %10s %10s %10s %10s %10s %10s %10s %10s\n",
                "strategy", "alloc", "init", "H2D", "gpu_event", "launch+wait",
                "D2H", "CPU_check", "total", "check");
    for (const auto& r : results) {
        const auto& t = first ? r.first : r.repeated;
        char alloc[32] = "-";
        if (first) std::snprintf(alloc, sizeof alloc, "%.3f", r.alloc);
        std::printf("%-10s %10s %10.3f %10.3f %10.3f %10.3f %10.3f %10.3f %10.3f %10s\n",
                    name(r.mode), alloc, t.init, t.h2d, t.gpu,
                    t.run, t.d2h, t.read, t.total, "PASS");
    }
}

static void usage(const char* program) {
    std::fprintf(stderr,
        "Usage: %s [N] [kernel_iterations] [samples] "
        "[all|reverse|pageable|pinned|managed|mapped|system]\n", program);
}

int main(int argc, char** argv) {
    try {
        if (argc > 5) { usage(argv[0]); return EXIT_FAILURE; }
        if (argc > 1 && std::string(argv[1]) == "--help") {
            usage(argv[0]); return EXIT_SUCCESS;
        }
        const size_t n = argc > 1
            ? positive(argv[1], std::numeric_limits<size_t>::max() / (6 * sizeof(float)))
            : size_t(1) << 24;
        const int iterations = argc > 2 ? int(positive(argv[2], 1000000)) : 30;
        const int samples = argc > 3 ? int(positive(argv[3], 10000)) : 5;
        const std::string selector = argc > 4 ? argv[4] : "all";
        std::vector<Mode> selected;
        for (auto m : Modes)
            if (selector == "all" || selector == "reverse" || selector == name(m))
                selected.push_back(m);
        if (selector == "reverse") std::reverse(selected.begin(), selected.end());
        if (selected.empty()) { usage(argv[0]); return EXIT_FAILURE; }

        // Configure mapped host memory before initializing the CUDA context.
        CUDA(cudaSetDeviceFlags(cudaDeviceMapHost));
        CUDA(cudaFree(nullptr));
        cudaDeviceProp p{};
        CUDA(cudaGetDeviceProperties(&p, 0));
        int pageable = 0, ats = 0, direct_managed = 0;
        CUDA(cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess, 0));
        CUDA(cudaDeviceGetAttribute(&ats, cudaDevAttrPageableMemoryAccessUsesHostPageTables, 0));
        CUDA(cudaDeviceGetAttribute(&direct_managed, cudaDevAttrDirectManagedMemAccessFromHost, 0));
        const size_t blocks = (n - 1) / Threads + 1;
        if (blocks > size_t(p.maxGridSize[0]) || Threads > p.maxThreadsPerBlock)
            throw std::runtime_error("unsupported launch dimensions");

        std::printf("GPU: %s, SM %d.%d, %d SMs, L2 %d KiB\n",
                    p.name, p.major, p.minor, p.multiProcessorCount, p.l2CacheSize / 1024);
        std::printf("N=%zu, %.2f MiB/vector, %zu CTAs x %d threads, %d iterations, %d samples\n",
                    n, double(n) * sizeof(float) / (1024 * 1024),
                    blocks, Threads, iterations, samples);
        std::printf("managed=%d  mapped=%d  pageable=%d  ATS=%d  directManagedHost=%d\n",
                    p.managedMemory, p.canMapHostMemory, pageable, ats, direct_managed);

        std::vector<Result> results;
        for (auto mode : selected) {
            if ((mode == Mode::System && !pageable) ||
                (mode == Mode::Mapped && !p.canMapHostMemory) ||
                (mode == Mode::Managed && !p.managedMemory)) {
                std::printf("%s SKIP (unsupported memory capability)\n", name(mode));
                continue;
            }
            std::printf("Running %s ...\n", name(mode));
            std::fflush(stdout);
            results.push_back(benchmark(mode, n, int(blocks), iterations, samples));
        }
        if (results.empty()) return 77;
        report(results, true);
        report(results, false);
        std::printf("\nSteady-state GPU only (median of per-launch CUDA-event times):\n");
        std::printf("%-10s %14s %12s %12s %10s\n",
                    "strategy", "buffers_MiB", "kernel_ms", "GB/s", "check");
        for (const auto& r : results)
            std::printf("%-10s %14.2f %12.6f %12.2f %10s\n",
                        name(r.mode), r.mib, r.kernel, r.gbps, "PASS");
        std::printf("\nGB/s = 3*N*sizeof(float)/kernel time (logical traffic, not DRAM counters).\n"
                    "buffers_MiB counts requested application buffers, not physical RSS.\n"
                    "Transaction total excludes allocation; launch+wait includes GPU event time.\n"
                    "Zero H2D/D2H means no explicit transfer, not zero coherence/migration cost.\n");
        return EXIT_SUCCESS;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return EXIT_FAILURE;
    }
}
