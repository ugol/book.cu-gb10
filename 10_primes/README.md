# GPU trial division — 01 and 02

Supplemental exercise for book.cu-gb10 (not an original book chapter).


Two introductory CUDA/HIP examples for finding the **smallest nontrivial
factor** of an unsigned 64-bit integer. If none exists and N >= 2, N is prime.

Both backends compile the same .cu sources. CUDA and HIP are not required
simultaneously. The examples require a C++17 compiler and, for GPU execution,
the appropriate vendor toolchain and device.

## Build and run on DGX Spark (GB10)

```sh
make cuda
make test-cuda
make bench-cuda
```

The default CUDA target is `sm_121` (GB10, CUDA 13). Override CUDA_ARCH for
other devices. No tensor cores, architecture-specific MMA, or libraries are
needed.

## Build and run on AMD ROCm

```sh
make hip                      # RX 9070: gfx1201
make test-hip
make bench-hip
```

For the Radeon 890M, use `make hip HIP_ARCH=gfx1150` (requires a ROCm
installation that supports this target). Delete old binaries first with
`make clean` if changing architecture or compiler flags.

## Host-only correctness test

```sh
make test
```

This tests the same candidate arithmetic on the CPU, including a simulated
grid-stride traversal and minimum-factor reduction. It compares with an
independent odd-divisor reference. It checks every N from 0 to 100000,
wheel counts for limits 0 to 10000, selected large cases and square-root
arithmetic near the uint64 boundary. This does not substitute for GPU tests.

## Matched CPU baselines and comparison

The two GPU algorithms each have two CPU counterparts built from
`cpu.cpp` (C++17, matching the existing shared GPU source):

| Algorithm | Serial CPU | OpenMP CPU | CUDA | HIP |
| --- | --- | --- | --- | --- |
| 01 trial | 01_trial_cpu | 01_trial_omp | 01_trial_cuda | 01_trial_hip |
| 02 wheel | 02_wheel_cpu | 02_wheel_omp | 02_wheel_cuda | 02_wheel_hip |

Build, test and benchmark without a GPU toolkit:

```sh
make cpu
OMP_NUM_THREADS=4 make test-cpu
OMP_NUM_THREADS=4 make bench-cpu
```

On DGX Spark, benchmark all six serially (rather than concurrently):

```sh
OMP_NUM_THREADS=$(nproc) make test-cpu test-cuda
OMP_NUM_THREADS=$(nproc) make bench-all
OMP_NUM_THREADS=$(nproc) make bench-all N=1000000000000037 RUNS=30
```

On ROCm, use `make bench-all-hip` instead. For OpenMP scaling, set
`OMP_NUM_THREADS` explicitly (e.g. 1, 2, 4, 8, 16, or all available
cores); the binaries report the *actual* team size. Optional affinity
settings: `OMP_PLACES=cores OMP_PROC_BIND=close`. For a CPU-native
optimized build, run `make clean` before using
`make cpu CXXFLAGS='-O3 -std=c++17 -march=native'`. Keep compiler
flags and affinity consistent when comparing results.

Both CPU variants use exactly the same prefilter, integer square-root
bound, candidate functions and full-range scan as the corresponding GPU
kernel: no global early exit. Serial finds the minimum factor locally;
OpenMP defaults to static scheduling and uses `reduction(min:best)` across the team.
Each timed pass is verified against the warm-up result, which is independently
checked against the odd-divisor reference outside the timed interval.

There are three distinct timing measurements:

- **CPU scan median:** wall-clock scan (including OpenMP team dispatch,
  scheduling and reduction), excluding common host prefilter, square root,
  warm-up, independent reference and process startup.
- **GPU kernel median:** device event time (existing metric).
- **GPU transaction median:** host wall time for device sentinel reset,
  kernel dispatch, event recording/synchronization and elapsed-time query,
  and factor readback. Excludes GPU allocation, device/event setup, common
  host prefilter, square root, warm-up, reference and process startup.
  This includes the benchmark's event instrumentation; it is a steady-state
  transaction measurement, not full application wall time.

Use the CPU times for algorithm-matched speedups:

| Comparison | Speedup (same algorithm unless indicated) |
| --- | --- |
| Wheel vs trial on one backend | trial time / wheel time |
| OpenMP vs serial CPU | serial time / OpenMP time |
| GPU kernel vs serial CPU | serial time / GPU kernel time |
| GPU transaction vs OpenMP CPU | OpenMP time / GPU transaction time |

The old single-run CPU odd-divisor reference printed by the GPU executable
is still a correctness oracle, **not** a matched performance baseline.
Use large primes for full-range throughput; easy factors yield skipped
scans. GPU and CPU timings need not be directly comparable for tiny
inputs where instrumentation or scheduling overhead dominates.

## Examples

```sh
./01_trial_cuda 1000000000039 20
./02_wheel_cuda 1000000000039 20
./02_wheel_cuda 1000006000009 20    # 1000003 * 1000003
./02_wheel_cuda 49
./02_wheel_cuda 0
./02_wheel_cuda --test

make bench-cuda N=1000000000000037 RUNS=20
make bench-hip  N=1000000000000037 RUNS=20
```

Each binary accepts N (decimal uint64) and an optional number of repetitions.
Without arguments, N = 1000000000039 (prime), with 20 timed runs.

## 01 — trial division

Both examples first handle 0, 1, 2, and 3, and test divisibility by 2 and 3
on the host. A divisor of 4 cannot be the smallest factor if 2 is not a
factor. In 01, the remaining candidates are every integer:

```
5, 6, 7, 8, 9, 10, 11, ... floor(sqrt(N))
```

Each logical thread tests one divisor. Actual GPU threads may process
additional candidates via a grid-stride loop.

## 02 — 6k ± 1

A prime greater than 3 is coprime to 6, so only residues 1 and 5 modulo 6
need to be tested. The converse is not true: candidates such as 25 and 35
can still be composite.

Logical thread i handles k = i + 1 and tests:

```
a = 6*k - 1
b = 6*k + 1
```

For example:
```
logical thread    candidate pair
0                 5, 7
1                 11, 13
2                 17, 19
3                 23, 25
4                 29, 31
```

The last pair may be incomplete; b is tested only if it is within the
integer square-root bound. If a divides N, b is unnecessary because the
smaller candidate in the pair is already known.

## Parallel reduction

Every thread finding a divisor calls `atomicMin` on a single global
uint64 result, initialized to ULLONG_MAX. This guarantees the **smallest**
factor regardless of execution order. No divisor found means the sentinel
remains unchanged. The programs return 0 internally for no factor, treating
0 and 1 separately as neither prime nor composite.

Both kernels use 256 threads per block and a grid capped at 32 blocks per
SM/CU. The cap controls the number of launched blocks, **not** simultaneous
occupancy. A grid-stride loop covers all remaining work.

The search processes the whole candidate range (there is no global
early termination), including for composite numbers that pass the host
prefilter. This is deliberate for the first two educational examples.

## Benchmark interpretation

For the default prime, floor(sqrt(N)) = 1000000:

| Algorithm | Candidate slots | Logical work items |
|-----------|----------------:|-------------------:|
| 01_trial  | 999996          | 999996             |
| 02_wheel  | 333332          | 166666             |

The wheel eliminates approximately two-thirds of candidate divisors,
and reduces the number of logical work items by about six times.
A 3x runtime improvement is not guaranteed. Integer division, compiler
code generation, launch overhead, thread parallelism and the different
amount of work per thread all affect performance.

The reported GPU time is the median kernel-event duration after one warm-up.
Allocation, initialization/reset, host prefilter, transfer and reference
checking are excluded. The candidate rate is candidate slots per second
(not hardware modulo-instruction throughput; a pair may skip its second
test when the first is a factor).

For correctness, each measured iteration must yield the same result as the
warm-up, which is independently checked by the CPU. The CPU reference tests
odd divisors and exits at the first factor; its time is informational, not
an apples-to-apples speedup baseline.

A GPU launch is skipped for easy factors 2 and 3 or an empty candidate range.
Use large primes to compare full-range throughput; use hard semiprimes to
check factor discovery near sqrt(N). Large uint64 primes can be expensive
to test both on GPU and in the reference. These examples are intentionally
trial division, not a practical replacement for Miller–Rabin or Pollard rho.

## Layout

- 01_trial/trial.cu: baseline kernel.
- 02_wheel/wheel.cu: wheel kernel.
- common.hpp: safe square root, candidate arithmetic, CPU reference.
- gpu.hpp: small CUDA/HIP API compatibility layer.
- driver.hpp: launch geometry, verification, test cases and event timing.
- host_test.cpp: CPU-only regression tests.
- cpu.cpp: matched serial and OpenMP implementations for both algorithms.
- benchmark.hpp: shared CLI parser, median timing helper and test cases.
- omp_schedule.hpp: standard/weighted OpenMP scheduling selection.
- schedule_test.cpp: partition coverage and CPU-list parser regression tests.
- Makefile: separate CPU, CUDA, HIP, tests and benchmark targets.

## Validation status

- Host-only GCC regressions: PASS (100001 consecutive integers, 10001
  wheel counts, uint64 boundaries, large cases).
- NVIDIA DGX Spark (GB10, 48 SMs, sm_121), 2026-12-30:
  real-device `make test-cuda` **44/44 CLI cases passed**
  (22 per executable, including host-prefilter cases; GPU kernels
  exercised for the remaining 12 cases per executable).
- Both default CUDA benchmark runs passed CPU-reference verification.
- Matched CPU additions: **96/96 CLI cases passed** with GCC 14.2
  (24 cases per executable) with OpenMP configured for four threads;
  both OpenMP binaries also passed with one thread. The two added cases
  exercise minimum reduction across multiple valid factors. Default prime
  and composite 5005 benchmarks passed for all four CPU executables.
- Updated DGX Spark validation (2026-12-30): host regressions PASS;
  all six CPU/OpenMP/CUDA executables compiled and **144/144 CLI cases
  passed** (24 per executable: 96 CPU/OpenMP + 48 CUDA).
  The added multiple-factor cases passed, as did the updated GPU driver.
  The CUDA CLI cases include host-prefilter cases; 14 per executable
  exercise the GPU search. Matched CPU/OpenMP/GPU performance and
  transaction timing measured for two primes (all six paths PASS on both).
- AMD HIP: compilation and runtime validation pending.

## Measured GB10 benchmark (2026-12-30)

N = 1000000000039 (prime), floor(sqrt(N)) = 1000000.
Median of 20 timed kernel runs after warm-up, reported by the user
on NVIDIA GB10 (48 SMs).

| Metric | 01_trial | 02_wheel |
| --- | ---: | ---: |
| Candidate slots | 999996 | 333332 |
| Grid (blocks × threads) | 1536 × 256 | 652 × 256 |
| GPU kernel median (ms) | 0.014144 | 0.008128 |
| Candidate rate (million/s) | 70701.08 | 41010.33 |
| CPU reference (ms) | 1.295699 | 1.299570 |
| Verification | PASS | PASS |

Wheel speedup: **1.74×**, a 42.5% reduction in kernel duration.
The wheel has lower candidate throughput but performs substantially
less work. Launch/scheduling overhead, grid parallelism, and the
two dependent modulo tests are possible contributors, not measured
bottlenecks. CPU timings use the independent early-exit reference,
whereas GPU timings are kernel-only; they are not end-to-end speedups.
This is the initial CUDA-only benchmark, before the matched CPU baselines below.
HIP measurements remain pending.

Run a larger prime to investigate scaling:

```sh
make bench-cuda N=1000000000000037 RUNS=30
```

## Matched CPU/OpenMP/CUDA benchmarks (2026-12-30)

User-reported measurements from DGX Spark (GB10, 48 SMs, 20 CPU
threads for OpenMP), `OMP_NUM_THREADS=$(nproc) make bench-all`.
Each algorithm uses the same candidate enumeration on CPU and GPU.
All 12 benchmark verifications passed.

| Input | N | floor(sqrt(N)) | Iterations |
| --- | ---: | ---: | ---: |
| Small prime | 1000000000039 | 1000000 | 20 |
| Large prime | 1000000000000037 | 31622776 | 30 |

### Median execution time (ms)

| Backend / metric | Small trial | Small wheel | Large trial | Large wheel |
| --- | ---: | ---: | ---: | ---: |
| Serial CPU scan | 2.588235 | 0.863945 | 90.633697 | 30.163643 |
| OpenMP scan (20 threads) | 0.932449 | 0.587176 | 9.006802 | 3.336267 |
| CUDA kernel | 0.014240 | 0.008048 | 0.292544 | 0.102416 |
| CUDA transaction | 0.024352 | 0.018304 | 0.302784 | 0.112536 |

### Candidate throughput (million/s)

| Backend | Small trial | Small wheel | Large trial | Large wheel |
| --- | ---: | ---: | ---: | ---: |
| Serial CPU | 386.36 | 385.83 | 348.91 | 349.46 |
| OpenMP | 1072.44 | 567.69 | 3510.99 | 3159.50 |
| CUDA kernel | 70224.44 | 41417.99 | 108095.78 | 102922.64 |

Small: 999996 trial / 333332 wheel candidate slots;
large: 31622772 trial / 10540924 wheel slots. CUDA grid:
1536 × 256 for trial in both cases; wheel 652 × 256 for small,
1536 × 256 for large. Independent CPU reference times (ms):
small 1.297425 / 1.308322; large 45.249540 / 45.348677
(trial/wheel respectively). Those oracle times are not matched baselines.

### Speedups (ratio of reported medians)

| Comparison | Small trial | Small wheel | Large trial | Large wheel |
| --- | ---: | ---: | ---: | ---: |
| OpenMP vs serial CPU | 2.78× | 1.47× | 10.06× | 9.04× |
| CUDA kernel vs serial CPU | 181.76× | 107.35× | 309.81× | 294.52× |
| CUDA transaction vs serial CPU | 106.28× | 47.20× | 299.33× | 268.04× |
| CUDA kernel vs OpenMP | 65.48× | 72.96× | 30.79× | 32.58× |
| CUDA transaction vs OpenMP | 38.29× | 32.08× | 29.75× | 29.65× |

| Wheel vs trial | Small prime | Large prime |
| --- | ---: | ---: |
| Serial CPU | 3.00× | 3.00× |
| OpenMP | 1.59× | 2.70× |
| CUDA kernel | 1.77× | 2.86× |
| CUDA transaction | 1.33× | 2.69× |

Observations:

- Serial wheel throughput per candidate is almost unchanged, so the
  threefold candidate reduction translates to about 3× faster scans.
- On the larger input, CUDA kernel throughput reaches 108.10 and 102.92
  billion candidate slots/s for trial and wheel. The wheel's 2.86×
  kernel speedup approaches the 3× work reduction.
- For both GPU algorithms and input sizes the difference between
  transaction and kernel medians is approximately 10.1–10.3 us.
  This is a difference of medians, not a measured breakdown of each
  overhead component.
- OpenMP scalability improves with the larger workload: 10.06× and
  9.04× on 20 threads (about 50% and 45% parallel efficiency).
  Scheduling, CPU frequency, affinity and topology are plausible
  contributors, not measured bottlenecks.
- Matched wheel speedup on the larger input: 268.04× versus serial CPU
  and 29.65× versus OpenMP, including steady-state GPU transaction
  overhead. Setup, prefilter and verification remain excluded.
- Comparison covers only these two inputs and one machine; no HIP
  result yet. See the subsequent CPU thread-count scaling sweep below.

## OpenMP affinity and scaling sweep (2026-12-30)

User-reported on DGX Spark, N = 1000000000000037, 20 timed runs
per executable, all 28 benchmark verifications passed:

```sh
for t in 1 2 4 8 10 16 20; do
    OMP_NUM_THREADS=$t OMP_PROC_BIND=spread OMP_PLACES=cores \
        make bench-cpu N=1000000000000037 RUNS=20
done
```

| OMP threads | Serial trial (ms) | Serial wheel (ms) | OMP trial (ms) | OMP wheel (ms) | Trial speedup vs OMP 1 | Wheel speedup vs OMP 1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 90.984587 | 30.287358 | 137.037321 | 45.671837 | 1.00× | 1.00× |
| 2 | 90.986771 | 30.285231 | 70.050150 | 23.310119 | 1.96× | 1.96× |
| 4 | 90.799634 | 30.216582 | 36.231548 | 12.402380 | 3.78× | 3.68× |
| 8 | 90.651145 | 30.189942 | 19.400579 | 6.804239 | 7.06× | 6.71× |
| 10 | 90.950642 | 30.283734 | 15.686839 | 5.583518 | 8.74× | 8.18× |
| 16 | 90.942354 | 30.280366 | 10.786779 | 3.660524 | 12.70× | 12.48× |
| 20 | 90.657386 | 30.177118 | 8.786448 | 3.068979 | 15.60× | 14.88× |

The serial binaries do not use OpenMP and therefore do not honor
the OpenMP affinity settings. At 1 thread, pinned OpenMP is
1.51× slower than unpinned serial for both algorithms. A single
OpenMP thread delivers about 231 million candidates/s versus 348
million/s for unbound serial. At 20 threads, trial and wheel reach
3599.04 and 3434.67 million candidates/s respectively.

- Relative to the **pinned one-thread OpenMP baseline**, 20-thread
  speedups are 15.60× (78.0% parallel efficiency) for trial and
  14.88× (74.4%) for wheel.
- Relative to the **serial executable in the same 20-thread batch**,
  speedups are 10.32× (51.6%) for trial and 9.83× (49.2%) for wheel.
- Wheel is 2.86× faster than trial at 20 OpenMP threads.
- Comparing the new CPU medians with the earlier GPU transaction
  medians on the same input (separate benchmark runs), CUDA remains
  approximately 29.02× faster than OpenMP trial and 27.27× faster
  than OpenMP wheel.

NVIDIA documents GB10's heterogeneous CPU as 10 Cortex-X925 and
10 Cortex-A725 cores (see [DGX Spark hardware overview](https://docs.nvidia.com/dgx/dgx-spark/hardware.html)).
The affinity-sensitive single-thread rate is consistent with different
core types/frequencies, but the actual CPU assignment and cause
have not been measured. Equal static chunks can also leave faster
cores waiting for slower ones at reduction/join. Compiler differences,
frequency/power limits and runtime overhead are alternative contributors.

A proposed next diagnostic is to pin both serial and OpenMP-one-thread
binaries to each individual CPU using taskset and compare per-core
rates. No mapping between Linux CPU IDs and core type is assumed.
At the time of this measurement, the OpenMP loop used only explicit
schedule(static). The scheduling experiments below add runtime selection.

## Per-core pinned CPU measurements (2026-12-30)

User-reported trial division, N = 1000000000000037, 5 timed runs per
binary/CPU. Both binaries pinned to the same CPU with taskset;
OpenMP additionally used OMP_NUM_THREADS=1, OMP_PROC_BIND=spread,
OMP_PLACES=cores. The provided summary reports medians, not the
underlying verification statuses or frequency measurements.

| Linux CPU ID | Serial median (ms) | OpenMP median (ms) |
| ---: | ---: | ---: |
| 0 | 135.103000 | 137.003993 |
| 1 | 135.078968 | 136.955704 |
| 2 | 135.161816 | 137.137177 |
| 3 | 135.151799 | 137.058985 |
| 4 | 135.182488 | 137.001081 |
| 5 | 90.638837 | 90.686838 |
| 6 | 90.643093 | 90.723765 |
| 7 | 90.782438 | 90.794741 |
| 8 | 90.960389 | 91.001622 |
| 9 | 90.936486 | 91.008421 |
| 10 | 135.166504 | 136.956585 |
| 11 | 135.179399 | 137.061545 |
| 12 | 135.084216 | 136.980361 |
| 13 | 135.088552 | 137.029257 |
| 14 | 135.176471 | 137.081737 |
| 15 | 90.942454 | 90.998230 |
| 16 | 90.663989 | 90.693093 |
| 17 | 90.776870 | 90.835350 |
| 18 | 90.702821 | 90.741269 |
| 19 | 90.628518 | 90.689990 |

| Inferred core group | CPU IDs | Mean serial (ms) | Mean OpenMP (ms) |
| --- | --- | ---: | ---: |
| Efficiency (likely Cortex-A725) | 0–4, 10–14 | 135.137321 | 137.026642 |
| Performance (likely Cortex-X925) | 5–9, 15–19 | 90.767590 | 90.817332 |

The faster group has 1.49× serial and 1.51× single-thread OpenMP
throughput. At fixed CPU ID the OpenMP timing penalty is small:
1.40% in the slower group and 0.05% in the faster group. This supports
the affinity/core-performance explanation of the previous serial vs
OpenMP-1 discrepancy. The group IDs describe this machine's measured
rates; CPU part identification has not been independently checked.

Static equal-sized chunks implicitly wait for the slowest core.
Using the measured one-thread OpenMP means, idealized weighted static
scheduling would assign about 60.1% of the iterations to the ten faster
cores, and 39.9% to the ten slower cores (per-core weight ratio about
1.51:1). Assuming independent single-core rates, no power/frequency
changes, and no scheduling/join overhead, the reciprocal sum of the
individual rates predicts 5.462 ms at 20 threads; equal chunks instead
give an idealized slowest-core bound of 6.857 ms. Actual 20-thread
static time was 8.786448 ms in the earlier scaling test. The 5.462 ms
model is a hypothetical lower-time estimate, not an observed multicore
measurement or a guaranteed speedup.

The subsequent scheduling experiment implements the comparison below.
HIP measurements remain pending.

## OpenMP scheduling strategies

Both OpenMP programs now support four scheduling policies. With neither
`OMP_SCHEDULE` nor `PRIMES_SCHEDULE` set, the original explicit,
contiguous `schedule(static)` remains the default. The serial and GPU
programs are unchanged.

| Policy | Selection | Implementation |
| --- | --- | --- |
| static | `OMP_SCHEDULE=static` | Equal contiguous chunks (original directive) |
| dynamic | `OMP_SCHEDULE=dynamic,4096` | Runtime dispatch; chunk is logical iterations |
| guided | `OMP_SCHEDULE=guided,4096` | Runtime dispatch; shrinking chunks, minimum 4096 |
| weighted | `PRIMES_SCHEDULE=weighted` | One contiguous range per actual worker |

Standard OpenMP chunked static scheduling (`OMP_SCHEDULE=static,4096`)
is also supported through `schedule(runtime)`. For dynamic/guided, the
chunk is a count of **logical work items**, not divisors (the wheel
can test two candidates per item). The binaries print the selected policy
and effective chunk size.

### Weighted static

Weighted scheduling requires a bound team, one worker per distinct
OpenMP affinity place, and the Linux CPU list `PRIMES_FAST_CPUS`.
The measured nvidio profile is `5-9,15-19`; fast places receive integer
weight 3 and other places weight 2, approximating the measured 1.51:1
throughput ratio. Classify each place using the processor IDs returned
by the OpenMP runtime, not the OpenMP thread index. Reject unbound
workers, places mixing fast/slow IDs, and duplicate worker places.
This profile is machine-specific, not automatic detection of core type.

For the actual team of T workers with positive weights w[i], let
P[i] = sum(w[0..i-1]), W = P[T]. Each worker processes the half-open range

```
begin[i] = floor(work * P[i]   / W)
end[i]   = floor(work * P[i+1] / W)
```

All ranges are contiguous, disjoint, and cover exactly `[0,work)`
even when the work count is not divisible by W. The intermediate
product is widened to 128 bits using the GCC/Clang integer extension.
Weights are collected and prefix sums computed inside each parallel
region, so the actual team rather than the requested team is used.
The benchmark includes this setup, the two coordination barriers,
the scan, and the final reduction; no per-candidate runtime dispatch
is required. The binary reports the actual fast/slow worker counts.

On nvidio (20 threads, all 20 cores), the expected group allocation
is 60% of the iterations to ten fast cores, 40% to ten slow cores.
The measured timing model in the previous section is an idealization,
not a performance guarantee.

### Test and compare on DGX Spark

```sh
OMP_NUM_THREADS=$(nproc) make test-schedules

OMP_NUM_THREADS=$(nproc) make bench-schedules \
    N=1000000000000037 RUNS=30

# Try several logical-work-item chunk sizes:
OMP_NUM_THREADS=$(nproc) make bench-schedules \
    N=1000000000000037 RUNS=30 CHUNKS="256 1024 4096 16384"
```

The Make targets use spread binding and cores by default and run the
two algorithms sequentially for each policy. Override `FAST_CPUS` for
a different CPU topology, `OMP_PLACES` / `OMP_PROC_BIND` for different
affinity (weighted still requires distinct bound places), and
`CHUNKS` for dynamic/guided (default 4096).

Example individual runs with identical affinity:

```sh
export OMP_NUM_THREADS=20 OMP_PROC_BIND=spread OMP_PLACES=cores
OMP_SCHEDULE=static ./01_trial_omp 1000000000000037 30
OMP_SCHEDULE=dynamic,4096 ./01_trial_omp 1000000000000037 30
OMP_SCHEDULE=guided,4096 ./01_trial_omp 1000000000000037 30
PRIMES_SCHEDULE=weighted PRIMES_FAST_CPUS=5-9,15-19 \
    ./01_trial_omp 1000000000000037 30
```

On other machines with SMT, use `OMP_PLACES=threads` if a place would
otherwise combine CPU IDs from different weight groups. Supply an
explicit processor list such as `OMP_PLACES='{0},{1},{2},{3}'`
if the runtime cannot discover topology; choose permitted CPU IDs.
Do not oversubscribe affinity places in the weighted run.

### Development validation

With GCC 14.2, the host regression/CPU suite passed (96 CLI cases).
All four OpenMP policies passed both trial and wheel suites at 1 and
4 workers (192 CLI cases per team size, 384 total). Weighted tests
also verified exact partition coverage and rounding, uint64 boundaries,
CPU-list parsing, actual-team partitions, and rejection of missing or
ambiguous affinity and oversubscribed places. A 9-worker benchmark
smoke run (3 fast + 6 slow test weights) passed all 12 verifications
with dynamic/guided chunks 64 and 4096.

The development environment's OpenMP runtime could not discover CPU
topology; tests used explicit places covering CPU IDs 0–8 and a synthetic
fast list 1–3. The timings are not DGX performance measurements.
GB10 scheduling validation and benchmark results are recorded below.

### DGX Spark scheduling validation and benchmark results (2026-12-30)

User-reported, 20 OpenMP CPU threads, spread binding, cores affinity,
N = 1000000000000037, 30 measured runs per executable. All 192 correctness
cases passed (24 inputs × 2 algorithms × 4 strategies), and the actual
weighted-team/partition regression passed. Both weighted benchmarks
reported 10 fast and 10 slow workers. All 28 benchmark verifications
passed across the two sweeps.

Default chunk benchmark:

| Policy | Chunk | Trial median (ms) | Wheel median (ms) | Trial million candidates/s | Wheel million candidates/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| static | — | 8.763878 | 3.343089 | 3608.31 | 3153.05 |
| dynamic | 4096 | 5.529517 | 1.857774 | 5718.90 | 5673.95 |
| guided | 4096 | 8.592268 | 3.209932 | 3680.38 | 3283.85 |
| weighted | — | 7.089419 | 2.603204 | 4460.56 | 4049.21 |

Chunk-size sweep (`CHUNKS="256 1024 4096 16384"`):

| Policy | Chunk | Trial median (ms) | Wheel median (ms) | Trial million candidates/s | Wheel million candidates/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| static | — | 8.917151 | 3.326578 | 3546.29 | 3168.70 |
| dynamic | 256 | 6.217733 | 1.951315 | 5085.90 | 5401.96 |
| dynamic | 1024 | 5.649921 | 1.859898 | 5597.03 | 5667.47 |
| dynamic | 4096 | 5.533178 | 1.856594 | 5715.12 | 5677.56 |
| dynamic | 16384 | 5.486102 | 1.882769 | 5764.16 | 5598.63 |
| guided | 256 | 8.129493 | 3.018737 | 3889.88 | 3491.83 |
| guided | 1024 | 8.347028 | 3.017938 | 3788.51 | 3492.76 |
| guided | 4096 | 8.202193 | 3.012715 | 3855.40 | 3498.81 |
| guided | 16384 | 8.509721 | 3.079206 | 3716.08 | 3423.26 |
| weighted | — | 7.075423 | 2.791140 | 4469.38 | 3776.57 |

Observations (use medians from the chunk-size sweep for ratios):

- Dynamic scheduling is fastest for both kernels: trial 5.486102 ms
  at chunk 16384, wheel 1.856594 ms at chunk 4096, giving 1.63× and
  1.79× speedup over contiguous static, respectively.
- Dynamic,4096 is a good common setting for this input: trial within
  1% of the fastest observed trial, wheel the fastest observed wheel.
  These differences are small; no statistical significance claimed.
- Weighted static improves over equal static by 1.26× on trial and
  1.19× on wheel, but dynamic is 1.29× and 1.50× faster than weighted.
  The trial weighted result (7.075423 ms) is about 1.30× the 5.462 ms
  independent-core model, while equal static (8.917151 ms) is also 1.30×
  its 6.857 ms model. Relative weighted-vs-static improvement thus
  matches the simplified model reasonably well, despite neither
  reaching the individual-core aggregate rate.
- Guided remains much slower than dynamic; initial large chunks on
  slower cores are a plausible source of imbalance. Dynamic can
  redistribute more frequently. Actual per-worker iteration counts,
  effective clocks, runtime effects, and code generation were not
  measured, so the precise causes remain unproven.
- Compared separately with the earlier GPU transaction medians on
  the same N, CUDA remains 18.12× faster than the best dynamic trial
  and 16.50× faster than the best dynamic wheel. These compare
  different benchmark sweeps, not simultaneous measurements.
- Default policy remains static for reproducibility; explicit dynamic
  selection is recommended for the tested GB10 workload.

No HIP performance measurements yet.
