# GB10 vector-add memory benchmark — isolated process size sweep

User-supplied DGX Spark measurements, 2026-12-29. GB10 SM12.1, 48 SMs,
24 MiB L2. Same 256-thread FP32 vector-add kernel and binary as
[the initial hardware benchmark](vecadd-memory-gb10.md). Capability
flags: managed=1, mapped=1, pageable=1, ATS=1, directManagedHost=0.

Each strategy runs in its own process. All 30 runs passed, adding
210 complete CPU validation scans (one first, five repeated, one final
per run). Cumulative, including earlier runs and retests: 50 passing
strategy/size runs and 310 complete validations. No skips.

```bash
for n in 1048576 2097152 4194304 8388608 16777216 67108864; do
    for mode in pageable pinned managed mapped system; do
        ./vecadd_memory "$n" 30 5 "$mode"
    done
done
```

One process per size/strategy, five samples of 30 GPU-only launches
per process. This controls co-resident allocations but not all
clock/thermal/order effects. No counter measurements or independent
repetitions of each size/strategy within this sweep.

## Effective steady-state GPU bandwidth (GB/s)

| Working set (MiB) | Pageable | Pinned | Managed | Mapped | System |
| ---: | --- | ---: | ---: | ---: | ---: |
| 12 | 1529.82 | 1529.03 | 822.74 | 148.11 | 317.13 |
| 24 | 448.67 | 488.93 | 164.23 | 171.93 | 158.66 |
| 48 | 240.39 | 253.32 | 165.61 | 205.20 | 160.28 |
| 96 | 244.80 | 243.56 | 165.72 | 234.04 | 164.11 |
| 192 | 244.37 | 243.58 | 166.60 | 241.17 | 162.10 |
| 768 | 244.02 | 244.12 | 166.71 | 208.36 | 162.60 |

Logical 3*N*sizeof(float) / GPU event time, not measured physical
DRAM bandwidth. Working set is three FP32 vectors. Requested payload
is six vectors for explicit-copy strategies and three for shared
strategies, not physical RSS.

| N | Strategy | Buffers MiB | Kernel ms | GB/s |
| ---: | --- | ---: | ---: | ---: |
| 1048576 | pageable | 24 | 0.008225 | 1529.82 |
| 1048576 | pinned | 24 | 0.008229 | 1529.03 |
| 1048576 | managed | 12 | 0.015294 | 822.74 |
| 1048576 | mapped | 12 | 0.084959 | 148.11 |
| 1048576 | system | 12 | 0.039678 | 317.13 |
| 2097152 | pageable | 48 | 0.056090 | 448.67 |
| 2097152 | pinned | 48 | 0.051471 | 488.93 |
| 2097152 | managed | 24 | 0.153232 | 164.23 |
| 2097152 | mapped | 24 | 0.146372 | 171.93 |
| 2097152 | system | 24 | 0.158617 | 158.66 |
| 4194304 | pageable | 96 | 0.209378 | 240.39 |
| 4194304 | pinned | 96 | 0.198688 | 253.32 |
| 4194304 | managed | 48 | 0.303908 | 165.61 |
| 4194304 | mapped | 48 | 0.245278 | 205.20 |
| 4194304 | system | 48 | 0.314030 | 160.28 |
| 8388608 | pageable | 192 | 0.411205 | 244.80 |
| 8388608 | pinned | 192 | 0.413294 | 243.56 |
| 8388608 | managed | 96 | 0.607437 | 165.72 |
| 8388608 | mapped | 96 | 0.430109 | 234.04 |
| 8388608 | system | 96 | 0.613398 | 164.11 |
| 16777216 | pageable | 384 | 0.823873 | 244.37 |
| 16777216 | pinned | 384 | 0.826524 | 243.58 |
| 16777216 | managed | 192 | 1.208444 | 166.60 |
| 16777216 | mapped | 192 | 0.834799 | 241.17 |
| 16777216 | system | 192 | 1.241972 | 162.10 |
| 67108864 | pageable | 1536 | 3.300157 | 244.02 |
| 67108864 | pinned | 1536 | 3.298853 | 244.12 |
| 67108864 | managed | 768 | 4.830448 | 166.71 |
| 67108864 | mapped | 768 | 3.865027 | 208.36 |
| 67108864 | system | 768 | 4.952614 | 162.60 |

## First transaction (ms)

All rows PASS. Total excludes allocation, event creation and freeing.
Launch+wait already includes GPU event time.

| N | Strategy | Alloc | Init | H2D | GPU event | Launch+wait | D2H | CPU check | Total |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1048576 | pageable | 0.721 | 3.273 | 0.193 | 0.125 | 0.134 | 0.077 | 1.013 | 4.690 |
| 1048576 | pinned | 5.086 | 0.842 | 0.185 | 0.117 | 0.126 | 0.077 | 1.004 | 2.233 |
| 1048576 | managed | 0.063 | 2.595 | 0.000 | 0.136 | 0.160 | 0.000 | 1.001 | 3.755 |
| 1048576 | mapped | 4.590 | 0.836 | 0.000 | 0.142 | 0.162 | 0.000 | 1.005 | 2.003 |
| 1048576 | system | 0.030 | 3.160 | 0.000 | 0.178 | 0.199 | 0.000 | 0.999 | 4.358 |
| 2097152 | pageable | 1.235 | 6.329 | 0.328 | 0.193 | 0.204 | 0.144 | 1.999 | 9.004 |
| 2097152 | pinned | 9.892 | 1.693 | 0.327 | 0.155 | 0.163 | 0.142 | 1.998 | 4.323 |
| 2097152 | managed | 0.053 | 5.256 | 0.000 | 0.218 | 0.245 | 0.000 | 2.006 | 7.507 |
| 2097152 | mapped | 9.054 | 1.674 | 0.000 | 0.194 | 0.212 | 0.000 | 2.036 | 3.922 |
| 2097152 | system | 0.027 | 6.073 | 0.000 | 0.234 | 0.258 | 0.000 | 2.005 | 8.336 |
| 4194304 | pageable | 1.954 | 11.823 | 0.611 | 0.301 | 0.311 | 0.280 | 3.998 | 17.024 |
| 4194304 | pinned | 20.308 | 3.369 | 0.590 | 0.271 | 0.280 | 0.277 | 4.008 | 8.524 |
| 4194304 | managed | 0.103 | 10.255 | 0.000 | 0.360 | 0.387 | 0.000 | 4.016 | 14.659 |
| 4194304 | mapped | 16.956 | 3.355 | 0.000 | 0.327 | 0.347 | 0.000 | 3.997 | 7.699 |
| 4194304 | system | 0.032 | 12.421 | 0.000 | 0.391 | 0.416 | 0.000 | 3.997 | 16.834 |
| 8388608 | pageable | 4.037 | 23.459 | 1.140 | 0.514 | 0.525 | 0.553 | 7.982 | 33.659 |
| 8388608 | pinned | 36.582 | 6.730 | 1.129 | 0.502 | 0.511 | 0.548 | 8.007 | 16.925 |
| 8388608 | managed | 0.123 | 20.722 | 0.000 | 0.685 | 0.714 | 0.000 | 7.989 | 29.425 |
| 8388608 | mapped | 33.571 | 6.741 | 0.000 | 0.576 | 0.598 | 0.000 | 8.010 | 15.348 |
| 8388608 | system | 0.013 | 23.364 | 0.000 | 0.692 | 0.717 | 0.000 | 8.006 | 32.086 |
| 16777216 | pageable | 6.969 | 44.891 | 2.279 | 0.963 | 0.973 | 1.109 | 16.016 | 65.267 |
| 16777216 | pinned | 77.647 | 13.431 | 2.316 | 1.025 | 1.035 | 1.115 | 16.011 | 33.909 |
| 16777216 | managed | 0.063 | 42.206 | 0.000 | 1.276 | 1.307 | 0.000 | 16.013 | 59.526 |
| 16777216 | mapped | 68.606 | 13.437 | 0.000 | 1.041 | 1.067 | 0.000 | 16.028 | 30.531 |
| 16777216 | system | 0.014 | 45.752 | 0.000 | 1.291 | 1.317 | 0.000 | 15.985 | 63.054 |
| 67108864 | pageable | 26.548 | 176.857 | 8.722 | 3.583 | 3.594 | 4.337 | 64.174 | 257.683 |
| 67108864 | pinned | 285.961 | 53.490 | 8.937 | 3.591 | 3.602 | 4.429 | 64.024 | 134.482 |
| 67108864 | managed | 0.058 | 163.333 | 0.000 | 4.879 | 4.910 | 0.000 | 64.377 | 232.621 |
| 67108864 | mapped | 265.258 | 53.479 | 0.000 | 3.960 | 3.990 | 0.000 | 63.950 | 121.419 |
| 67108864 | system | 0.031 | 181.915 | 0.000 | 5.033 | 5.058 | 0.000 | 64.103 | 251.076 |

## Repeated transaction medians (ms)

All rows PASS. Component medians and total are calculated
independently. No explicit H2D/D2H on shared paths is not evidence
of zero coherence or memory-management cost.

| N | Strategy | Init | H2D | GPU event | Launch+wait | D2H | CPU check | Total |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1048576 | pageable | 0.826 | 0.156 | 0.019 | 0.024 | 0.075 | 0.995 | 2.076 |
| 1048576 | pinned | 0.809 | 0.156 | 0.012 | 0.017 | 0.076 | 1.013 | 2.085 |
| 1048576 | managed | 0.850 | 0.000 | 0.063 | 0.068 | 0.000 | 0.998 | 1.922 |
| 1048576 | mapped | 0.810 | 0.000 | 0.055 | 0.060 | 0.000 | 1.003 | 1.880 |
| 1048576 | system | 0.819 | 0.000 | 0.104 | 0.110 | 0.000 | 0.997 | 1.929 |
| 2097152 | pageable | 1.665 | 0.300 | 0.078 | 0.084 | 0.142 | 1.998 | 4.189 |
| 2097152 | pinned | 1.622 | 0.297 | 0.046 | 0.051 | 0.144 | 2.003 | 4.116 |
| 2097152 | managed | 1.626 | 0.000 | 0.134 | 0.140 | 0.000 | 2.023 | 3.792 |
| 2097152 | mapped | 1.663 | 0.000 | 0.135 | 0.140 | 0.000 | 2.000 | 3.803 |
| 2097152 | system | 1.625 | 0.000 | 0.163 | 0.169 | 0.000 | 1.993 | 3.779 |
| 4194304 | pageable | 3.238 | 0.573 | 0.204 | 0.209 | 0.276 | 3.995 | 8.326 |
| 4194304 | pinned | 3.245 | 0.560 | 0.179 | 0.184 | 0.275 | 4.000 | 8.277 |
| 4194304 | managed | 3.240 | 0.000 | 0.285 | 0.290 | 0.000 | 3.995 | 7.526 |
| 4194304 | mapped | 3.231 | 0.000 | 0.243 | 0.248 | 0.000 | 4.002 | 7.479 |
| 4194304 | system | 3.276 | 0.000 | 0.321 | 0.326 | 0.000 | 4.005 | 7.606 |
| 8388608 | pageable | 6.474 | 1.108 | 0.406 | 0.411 | 0.551 | 8.079 | 16.639 |
| 8388608 | pinned | 6.469 | 1.097 | 0.400 | 0.406 | 0.547 | 8.000 | 16.550 |
| 8388608 | managed | 6.520 | 0.000 | 0.587 | 0.594 | 0.000 | 7.991 | 15.112 |
| 8388608 | mapped | 6.476 | 0.000 | 0.448 | 0.454 | 0.000 | 8.013 | 14.941 |
| 8388608 | system | 6.475 | 0.000 | 0.591 | 0.598 | 0.000 | 7.988 | 15.072 |
| 16777216 | pageable | 12.937 | 2.248 | 0.815 | 0.821 | 1.107 | 15.999 | 33.120 |
| 16777216 | pinned | 12.966 | 2.284 | 0.824 | 0.831 | 1.118 | 16.012 | 33.238 |
| 16777216 | managed | 12.936 | 0.000 | 1.182 | 1.192 | 0.000 | 15.979 | 30.112 |
| 16777216 | mapped | 12.963 | 0.000 | 0.842 | 0.850 | 0.000 | 16.011 | 29.832 |
| 16777216 | system | 12.975 | 0.000 | 1.218 | 1.227 | 0.000 | 15.983 | 30.190 |
| 67108864 | pageable | 51.877 | 8.696 | 3.268 | 3.275 | 4.335 | 64.037 | 132.234 |
| 67108864 | pinned | 51.809 | 8.903 | 3.267 | 3.274 | 4.425 | 63.980 | 132.410 |
| 67108864 | managed | 51.927 | 0.000 | 4.794 | 4.809 | 0.000 | 64.094 | 120.792 |
| 67108864 | mapped | 51.743 | 0.000 | 3.870 | 3.882 | 0.000 | 63.986 | 119.630 |
| 67108864 | system | 51.746 | 0.000 | 4.945 | 4.957 | 0.000 | 64.060 | 120.750 |

## Interpretation

- For the 12 MiB working set, device allocations deliver 1.53 TB/s
  of effective GPU bandwidth, consistent with significant L2 reuse.
  At the nominal L2 capacity (24 MiB), device bandwidth drops to
  449–489 GB/s. At 48 MiB and above it stabilizes near 240–253 GB/s.
  Neither effective bandwidth nor nominal capacity measures actual L2
  residency, cache policy or DRAM traffic.
- Managed and ordinary system memory reach 822.74 and 317.13 GB/s
  at 12 MiB, then stabilize near 164–167 and 159–164 GB/s respectively
  beyond that size. The earlier approximately 12 MiB managed result
  was only 290.91 GB/s; N=1,048,579, three launches/sample and
  co-process ordering are different, so this is not an exact matched
  repeat. Longer GPU-only batches, cache or translation behaviour,
  or other context effects are possible but not established causes.
- Mapped bandwidth increases from 148.11 GB/s at 12 MiB to 241.17
  GB/s at 192 MiB, then decreases to 208.36 GB/s at 768 MiB. At
  192 MiB mapped is within 1.4% of pageable (244.37 GB/s), corroborating
  the earlier comparable result (246.47 vs 242.77 GB/s). At 768 MiB,
  mapped delivers 85.4% of pageable bandwidth and uses half the
  requested buffer memory (768 vs 1536 MiB); its kernel latency is
  approximately 17.1% higher. Thus mapped is not generally equal to
  device memory in GPU-only bandwidth.
- At 768 MiB, pageable repeated H2D takes 8.696 ms for 512 MiB;
  D2H takes 4.335 ms for 256 MiB: both around 62 effective copy GB/s.
  This is actual copied payload divided by wall time, not a measured
  memory bus rate. The two H2D and one D2H transfers take 13.031 ms
  combined. Summing median transfer and launch+wait components gives
  16.306 ms pageable vs 3.882 ms mapped (~4.20x difference),
  not an independently measured transaction.
- Full repeated 768 MiB transactions: mapped 119.630 ms, pageable
  132.234 ms (9.5% lower mapped latency), pinned 132.410 ms, managed
  120.792 ms, system 120.750 ms. CPU initialization plus full output
  verification account for roughly 116 ms, masking much of the
  transfer/kernel performance difference. Mapped is marginally faster
  than the other shared modes in this experiment, not a statistically
  established winner.
- Allocation plus first transaction at 768 MiB: pageable 284.231 ms,
  pinned 420.443 ms, managed 232.679 ms, mapped 386.677 ms, system
  251.107 ms. Mapping and pinning are expensive up front; pageable and
  managed allocations can defer work to first access. For repeated
  identical full transactions with reused allocations, the measured
  mapped vs pageable difference would amortize the extra first-use
  cost after approximately nine subsequent transactions. This is a
  rough estimate from a single sweep, not a measured crossover.

## Next steps

Repeat exact sizes, process-isolated, with reversed or randomized
mode order and multiple independent repetitions; profile cache hit
rates, DRAM traffic and translation/stall counters where supported.
For the 12 MiB case compare 3 vs 30 vs 100 launches per sample at
fixed N and stage order, and consider a controlled cache-reuse
microbenchmark. A device-resident versus mapped/pinned/system
allocation comparison should be made separately from precision or
kernel changes. Neither measured bandwidth nor the capability bits
establish an exact hardware mechanism. No CUDA code was changed.
