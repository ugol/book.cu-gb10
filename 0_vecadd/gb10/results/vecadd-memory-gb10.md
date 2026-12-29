# GB10 five-way vector-add memory benchmark — first hardware results

User-supplied DGX Spark terminal output, 2026-12-29.
GB10 SM12.1, 48 SMs, 24 MiB L2. CUDA device capabilities:
managed=1, mapped=1, pageable=1, ATS=1, directManagedHost=0.
All 20 strategy/size runs pass; every first/repeated/final validation
scans all N elements (100 full-output validation scans in total).
No SKIP results. No hardware counters or repeated-process statistics.

```bash
nvcc -O2 -std=c++17 -arch=sm_121 vecadd_memory.cu -o vecadd_memory
./vecadd_memory 1 1 1 all
./vecadd_memory 257 2 3 all
./vecadd_memory 1048579 3 3 reverse
./vecadd_memory 16777216 30 5 all
```

Timing samples are medians within each process, not independent
process repetitions. All four commands use identical 256-thread
FP32 vector-add code across the five allocation strategies.

## Steady-state GPU-only kernel times and effective bandwidth

| N | Strategy | Requested buffers (MiB) | Kernel (ms) | Effective GB/s |
|---:|---|---:|---:|---:|
| 1 | pageable | 0.00 | 0.002816 | 0.00 |
| 1 | pinned | 0.00 | 0.002656 | 0.00 |
| 1 | managed | 0.00 | 0.002656 | 0.00 |
| 1 | mapped | 0.00 | 0.002656 | 0.00 |
| 1 | system | 0.00 | 0.002560 | 0.00 |
| 257 | pageable | 0.01 | 0.002384 | 1.29 |
| 257 | pinned | 0.01 | 0.002416 | 1.28 |
| 257 | managed | 0.00 | 0.002432 | 1.27 |
| 257 | mapped | 0.00 | 0.002480 | 1.24 |
| 257 | system | 0.00 | 0.002496 | 1.24 |
| 1048579 | system | 12.00 | 0.043712 | 287.86 |
| 1048579 | mapped | 12.00 | 0.081621 | 154.16 |
| 1048579 | managed | 12.00 | 0.043253 | 290.91 |
| 1048579 | pinned | 24.00 | 0.008565 | 1469.06 |
| 1048579 | pageable | 24.00 | 0.008533 | 1474.56 |
| 16777216 | pageable | 384.00 | 0.829298 | 242.77 |
| 16777216 | pinned | 384.00 | 0.832011 | 241.98 |
| 16777216 | managed | 192.00 | 1.209500 | 166.45 |
| 16777216 | mapped | 192.00 | 0.816847 | 246.47 |
| 16777216 | system | 192.00 | 1.267197 | 158.88 |

GB/s is logical 3*N*sizeof(float) / GPU event time, not measured DRAM
traffic. Requested buffer payload is not physical RSS; 0.00 MiB and
0.00 GB/s for very small cases reflect display rounding, not zero
allocation or data movement.

## First transaction (ms)

All rows PASS. CUDA event time is contained in launch+wait. Total
excludes alloc. CPU_check includes reading and validating every result.
Allocation may be lazy, so first initialization can include page
commitment and mapping work.

| N | Strategy | Alloc | Init | H2D | GPU event | Launch+wait | D2H | CPU check | Total |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | pageable | .212 | .000 | .057 | .072 | .080 | .013 | .000 | .151 |
| 1 | pinned | .977 | .000 | .022 | .013 | .019 | .011 | .000 | .052 |
| 1 | managed | .030 | .121 | .000 | .008 | .024 | .000 | .000 | .145 |
| 1 | mapped | .684 | .000 | .000 | .009 | .019 | .000 | .000 | .019 |
| 1 | system | .000 | .000 | .000 | .008 | .017 | .000 | .000 | .017 |
| 257 | pageable | .488 | .000 | .026 | .079 | .088 | .014 | .001 | .130 |
| 257 | pinned | .958 | .000 | .019 | .010 | .015 | .010 | .000 | .046 |
| 257 | managed | .036 | .112 | .000 | .008 | .024 | .000 | .000 | .136 |
| 257 | mapped | .609 | .000 | .000 | .009 | .018 | .000 | .000 | .019 |
| 257 | system | .000 | .001 | .000 | .008 | .017 | .000 | .000 | .018 |
| 1048579 | system | .013 | 3.010 | .000 | .162 | .186 | .000 | .994 | 4.189 |
| 1048579 | mapped | 5.700 | .845 | .000 | .074 | .086 | .000 | 1.029 | 1.960 |
| 1048579 | managed | .045 | 2.734 | .000 | .073 | .086 | .000 | .997 | 3.818 |
| 1048579 | pinned | 5.109 | .845 | .185 | .033 | .040 | .077 | 1.005 | 2.151 |
| 1048579 | pageable | .613 | 3.054 | .183 | .033 | .040 | .077 | .993 | 4.347 |
| 16777216 | pageable | 7.907 | 45.873 | 2.321 | .965 | .976 | 1.114 | 15.975 | 66.260 |
| 16777216 | pinned | 78.664 | 13.385 | 2.315 | .872 | .880 | 1.120 | 15.986 | 33.686 |
| 16777216 | managed | .052 | 41.632 | .000 | 1.192 | 1.219 | .000 | 15.974 | 58.825 |
| 16777216 | mapped | 71.343 | 13.447 | .000 | .967 | .985 | .000 | 15.978 | 30.410 |
| 16777216 | system | .020 | 47.340 | .000 | 1.271 | 1.292 | .000 | 15.996 | 64.628 |

## Repeated transaction medians (ms)

All rows PASS. Component medians and total are computed independently.
Zeros for H2D/D2H indicate no explicit copy; the shared paths can still
incur implicit coherence or page-management costs.

| N | Strategy | Init | H2D | GPU event | Launch+wait | D2H | CPU check | Total |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | pageable | .000 | .009 | .003 | .008 | .005 | .000 | .023 |
| 1 | pinned | .000 | .010 | .003 | .008 | .005 | .000 | .023 |
| 1 | managed | .000 | .000 | .003 | .008 | .000 | .000 | .009 |
| 1 | mapped | .000 | .000 | .003 | .008 | .000 | .000 | .008 |
| 1 | system | .000 | .000 | .003 | .008 | .000 | .000 | .008 |
| 257 | pageable | .000 | .009 | .003 | .008 | .005 | .001 | .024 |
| 257 | pinned | .000 | .010 | .003 | .007 | .005 | .000 | .023 |
| 257 | managed | .001 | .000 | .003 | .008 | .000 | .000 | .009 |
| 257 | mapped | .000 | .000 | .003 | .007 | .000 | .000 | .008 |
| 257 | system | .001 | .000 | .003 | .007 | .000 | .000 | .009 |
| 1048579 | system | .820 | .000 | .070 | .075 | .000 | .996 | 1.890 |
| 1048579 | mapped | .847 | .000 | .079 | .085 | .000 | .999 | 1.932 |
| 1048579 | managed | .820 | .000 | .062 | .067 | .000 | .997 | 1.883 |
| 1048579 | pinned | .810 | .158 | .012 | .017 | .076 | .999 | 2.064 |
| 1048579 | pageable | .875 | .158 | .019 | .024 | .075 | .995 | 2.127 |
| 16777216 | pageable | 12.980 | 2.292 | .814 | .820 | 1.112 | 15.991 | 33.207 |
| 16777216 | pinned | 12.989 | 2.289 | .816 | .823 | 1.121 | 15.979 | 33.198 |
| 16777216 | managed | 12.982 | .000 | 1.184 | 1.194 | .000 | 15.979 | 30.167 |
| 16777216 | mapped | 12.960 | .000 | .824 | .834 | .000 | 15.989 | 29.780 |
| 16777216 | system | 12.969 | .000 | 1.251 | 1.261 | .000 | 15.987 | 30.218 |

## Interpretation

- For tiny workloads, a warm launch takes roughly 2.4–2.8 us
  of GPU event time regardless of allocation strategy. Removing
  explicit transfers reduces the full repeated transaction from
  roughly 23–24 us to 8–9 us.
- The 12 MiB working set is smaller than the reported 24 MiB L2,
  making the 1.47 TB/s effective bandwidth for device allocations
  consistent with cache reuse. It is not a DRAM bandwidth measurement.
  The much slower shared modes suggest differences in cache or memory
  access behaviour, but the mechanism is not demonstrated.
- At the 192 MiB working set, mapped pinned host memory reaches
  246.47 GB/s vs 242.77 GB/s for pageable and 241.98 GB/s for pinned
  explicit copies, with only 192 MiB of requested buffers vs 384 MiB.
  That small throughput difference is not established statistically;
  mapped is competitive in this streaming case. Managed and ordinary
  system allocations deliver 166.45 and 158.88 GB/s respectively.
- For the large repeated workflow, CPU initialization and full result
  checking account for roughly 29 ms of approximately 30–33 ms.
  Mapped reduces the complete transaction from 33.207 to 29.780 ms,
  or about 10.3% lower latency. Summing median GPU launch+wait and
  explicit-transfer components (excluding CPU stages) gives 4.224 ms
  for pageable vs .834 ms for mapped: an approximate 5.06x difference,
  not a separately measured end-to-end speedup.
- Allocation overhead matters: for the large case mapped requests
  take 71.343 ms to allocate (total with first transaction 101.753 ms)
  and pinned copies 78.664 ms (112.350 ms). System malloc requests take
  .020 ms (64.648 ms total) and managed .052 ms (58.877 ms total).
  Pageable is 7.907 ms (74.167 ms total). First touch can defer costs
  to initialization; these measurements are not evidence of physical
  residency at allocation return.
- The reported directManagedHost=0 does not mean managed pointers
  cannot be used by the CPU. It indicates that direct CPU access to
  GPU-resident managed pages without migration is not advertised.
  All managed checks passed after CUDA synchronization.

## Next steps

Run a size sweep including the L2 crossover and a larger working set
(N=2^20, 2^21, 2^22, 2^24, 2^26). Repeat each in both orders or
separate processes, and profile L2/cache traffic, DRAM traffic,
translation and stall behaviour where supported. No new CUDA code
or causal hardware claims are needed to record these initial results.

**Follow-up:** the [isolated-process size sweep](vecadd-memory-sweep-gb10.md) was completed with 30 additional passing runs. Use it for the L2 crossover and the 768 MiB comparison; it qualifies the preliminary mapped-memory result.
