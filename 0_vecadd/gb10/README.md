# GB10 vector addition — no explicit host/device copies

The original `0_vecadd/` examples deliberately show `malloc`, `cudaMalloc`
and `cudaMemcpy` as in the conventional discrete-GPU memory model.
These **two additional standalone correctness examples** keep the originals unchanged.

| Program | Allocation | Explicit `cudaMemcpy` |
| --- | --- | --- |
| `vecadd_managed.cu` | `cudaMallocManaged` for all three arrays | None |
| `vecadd_system.cu` | Ordinary `malloc` for all three arrays | None |

Both examples use the same bounds-checked CUDA kernel with 1,048,576 floats
and verify **every output element** on the CPU. Input values are exact
binary fractions, so exact FP32 addition comparisons are appropriate.

## Build and run on DGX Spark

From the repository root:

```bash
make -C 0_vecadd/gb10
make -C 0_vecadd/gb10 run
```

Or execute the examples independently after building:

```bash
./0_vecadd/gb10/vecadd_managed
./0_vecadd/gb10/vecadd_system
```

Expected output on a capable device:

```text
PASS managed: 1048576 elements, no cudaMemcpy
PASS system malloc: 1048576 elements, no cudaMemcpy
```

The **system** example first queries `cudaDevAttrPageableMemoryAccess`.
On devices without this capability it reports `SKIP` and returns status
**77**, not zero, so unsupported hardware is never counted as a pass.
The **managed** example is portable across a broader set of CUDA GPUs.

## What unified memory changes

- On GB10, CPU and GPU can access supported shared physical memory;
  no explicit host-to-device or device-to-host copies are needed when
  both use the same supported allocation.
- `cudaMallocManaged` supplies a CUDA-managed allocation. Other CUDA
  platforms may migrate its pages; no manual `cudaMemcpy` is required.
- With `cudaDevAttrPageableMemoryAccess`, ordinary `malloc` allocations
  can be accessed by GPU kernels directly. This is **not** portable to
  arbitrary discrete GPUs.
- `cudaDeviceSynchronize()` still matters: the CPU waits for the GPU
  to finish before checking results. Coherence does not remove
  execution-ordering requirements.
- The original `malloc` and `cudaMalloc` calls make **separate logical
  allocations**, even when both use shared DRAM on GB10. Those original
  programs still need their copies to populate/read the separate arrays.

These are correctness exercises, **not performance comparisons**.
Eliminating `cudaMemcpy` does not automatically make a workload faster.

## Validation status

**Verified on actual DGX Spark GB10 (SM121), 2026-12-21.** The user
confirmed that both `vecadd_managed.cu` and `vecadd_system.cu` compiled
and ran successfully. Each implementation checks all 1,048,576 vector
results after CUDA synchronization. The original source files are
preserved. Full terminal logs and performance timings were not supplied;
this establishes a reported hardware correctness pass for both
examples, not a bandwidth or speedup claim.

Original book files `vecadd.cu`, `vecadd_scalable.cu`, and
`tensor_add_3d.cu` are unchanged.

## Five-way memory benchmark

`vecadd_memory.cu` compares the same FP32, 256-thread, bounds-checked
kernel using five allocation strategies; the existing examples remain
unchanged.

| Selector | CPU buffers | GPU buffers | Explicit copies per transaction |
|---|---|---|---|
| `pageable` | `malloc` | Separate `cudaMalloc` | 2 H2D + 1 D2H |
| `pinned` | `cudaMallocHost` | Separate `cudaMalloc` | 2 H2D + 1 D2H |
| `managed` | `cudaMallocManaged` | Same managed allocation | None |
| `mapped` | `cudaHostAllocMapped` | Alias from `cudaHostGetDevicePointer` | None |
| `system` | `malloc` | Same pageable host pointer | None (capability-gated) |

From the repository root:

```bash
make -C 0_vecadd/gb10 check
make -C 0_vecadd/gb10 bench
cd 0_vecadd/gb10
./vecadd_memory 67108864 30 5 all
./vecadd_memory 67108864 30 5 reverse
```

Arguments: element count, GPU-only launches per sample, number of
samples, selector. Defaults: 16,777,216 elements (64 MiB per array),
30 launches, five samples, all strategies. `reverse` reverses strategy
order. You can also run each strategy in a separate process:

```bash
for mode in pageable pinned managed mapped system; do
    ./vecadd_memory 67108864 30 5 "$mode"
done
```

The program prints the GB10 device capabilities (including pageable
memory access, ATS, and direct host access to GPU-resident managed
memory). Unsupported managed/mapped/system paths are explicitly
reported as SKIP; a single unsupported selected mode returns 77.
Other CUDA errors, bad arguments and incorrect results return nonzero.

### What gets timed

1. **Allocation:** all requested application buffers; CUDA context
   initialization and event creation are outside this timing.
   Allocation timing does not necessarily include physical page
   commitment; first touch is represented in the first transaction.
2. **First transaction:** one fresh allocation, host initializes two
   inputs and poisons the output, two H2D copies if needed, one GPU
   launch, wait for the GPU, one D2H copy if needed, then host reads
   and verifies the whole result. Includes first-use costs.
3. **Repeated transactions:** repeat the same complete workflow with
   different inputs and report medians across the samples. Every
   result is checked. Full CPU initialization and result verification
   are deliberately timed: managed/pageable/zero-copy paths may incur
   costs upon accessing memory from a different processor.
4. **Steady-state GPU only:** three warm-up launches, then samples of
   repeated launches on the same buffers without CPU touches; CUDA
   events bracket each sample. Output is verified again outside the
   timed region.

`init`, `H2D`, `launch+wait`, `D2H`, `CPU_check` and
`total` use a monotonic wall clock. `gpu_event` is CUDA event
time for the same single launch (contained in launch+wait; do not
add both). The independently computed medians need not sum to the
median total. Total excludes allocation, event creation and freeing;
for fresh end-to-end including allocation add the first alloc and
total columns. CPU verification computes an exact reference without
allocating an extra array. This makes total a reproducible
CPU-produced, GPU-computed, CPU-consumed workflow rather than merely
a launch or no-op synchronization. Host initialization fills the output
with a sentinel; this can shift first-touch/page placement and is
deliberately the same CPU workload for all strategies.

H2D/D2H zeros are **no explicit copies**, not evidence of zero
memory-management cost. Copies use synchronous `cudaMemcpy` plus
completion synchronization in both explicit-copy modes. No explicit
managed-memory prefetch, memory advice, host-write-combined allocation,
asynchronous overlap or GPU kernel tuning is used.

`buffers_MiB` is requested payload (six arrays for explicit-copy,
three for shared), **not measured RSS or resident physical memory**.
Both strategies still need distinct buffers for the output and inputs.
On GB10 all buffers ultimately draw from the shared DRAM pool; driver
overheads, page mappings, cache effects and lazy allocation can change
the actual footprint. At 67,108,864 elements, requested totals are
1536 MiB vs 768 MiB; the kernel's logical memory traffic is 768 MiB per
launch. Effective GB/s is 3*N*sizeof(float) / GPU-only time (decimal
GB/s), not a hardware DRAM traffic measurement. Cached shapes may
exceed the nominal DRAM bandwidth; choose arrays larger than L2 for
the streaming experiment.

One strategy is allocated at a time. Repeat forward and reverse runs
or use separate processes to expose clock, thermal, cache and order
effects. There is no assumption that shared-memory modes will win the
GPU-only comparison.

### Hardware validation and first measurements

**Verified on GB10, 2026-12-29.** `nvcc` compiled the benchmark and
`make check` passed on all five strategies for N=1, 257 and 1,048,579.
The default N=16,777,216 benchmark also passed all five strategies:
20 successful strategy/size executions and 100 complete CPU output
validations (first, repeated and final checks). Device capabilities:
managed=1, mapped=1, pageable=1, ATS=1, directManagedHost=0.

For the 192 MiB working set, mapped host memory delivered 246.47 GB/s
of effective GPU-only bandwidth vs 242.77 GB/s for pageable explicit
copies, while using half the requested buffer payload and eliminating
explicit copies. Repeated CPU-to-GPU-to-CPU transaction medians were
29.780 ms mapped vs 33.207 ms pageable, dominated by CPU input creation
and output checking. At the approximately 12 MiB working set, the
explicit-copy device buffers showed 1.47 TB/s of effective bandwidth,
consistent with L2 reuse, while mapped memory gave 154.16 GB/s. The
cause of the layout-dependent performance reversal is unverified;
these are single runs at each size, not repeated-process statistics.
See [the measurement ledger](results/vecadd-memory-gb10.md).
A subsequent [isolated-process size sweep](results/vecadd-memory-sweep-gb10.md)
adds 30/30 passing runs (210 full validations), bringing cumulative
validation to 50 passing runs and 310 full CPU output validations.
The device-buffer L2 crossover is visible at a 24 MiB working set;
streaming device bandwidth is about 244 GB/s. At 192 MiB, mapped and
pageable device-buffer performance are again comparable (241.17 vs
244.37 effective GB/s). At 768 MiB, mapped trails pageable GPU-only
bandwidth (208.36 vs 244.02 GB/s) but yields a shorter repeated full
transaction (119.630 vs 132.234 ms), half the requested payload and
no explicit copy. Exact profiling and independent repeated-process
statistics remain pending.

Before hardware testing, a temporary CPU mock of the
CUDA operations exercised the host-side control flow with strict C++17
warnings and UBSan: all five paths, N=1/257/1048579, reverse order,
unsupported capability handling and invalid arguments passed. This is
not a CUDA compilation, device test or performance measurement.
