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
- Makefile: separate CUDA, HIP, tests and benchmark targets.

## Validation status

- Host-only GCC regressions: PASS (100001 consecutive integers, 10001
  wheel counts, uint64 boundaries, large cases).
- NVIDIA DGX Spark (GB10, 48 SMs, sm_121), 2026-12-30:
  real-device `make test-cuda` **44/44 CLI cases passed**
  (22 per executable, including host-prefilter cases; GPU kernels
  exercised for the remaining 12 cases per executable).
- Both default CUDA benchmark runs passed CPU-reference verification.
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
No HIP measurements or broader input-size sweep yet.

Run a larger prime to investigate scaling:

```sh
make bench-cuda N=1000000000000037 RUNS=30
```
