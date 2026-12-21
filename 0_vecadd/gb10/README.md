# GB10 vector addition — no explicit host/device copies

The original `0_vecadd/` examples deliberately show `malloc`, `cudaMalloc`
and `cudaMemcpy` as in the conventional discrete-GPU memory model.
These **two additional standalone examples** keep the originals unchanged.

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

**Source-only.** Neither new example has yet been compiled or run on
the user's DGX Spark. Confirm actual build/runtime outputs before
marking hardware validation as passed.

Original book files `vecadd.cu`, `vecadd_scalable.cu`, and
`tensor_add_3d.cu` are unchanged.
