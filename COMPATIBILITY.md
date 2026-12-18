# DGX Spark / GB10 compatibility ledger

**Status definition:** `unverified` means *not yet compiled and run on DGX Spark*. `hardware-limited` means the lesson targets hardware not present on one Spark. A source-level change or configuration change is not a successful port without a hardware test.

| Source tree | Book topic | Proposed GB10 strategy | Status |
| --- | --- | --- | --- |
| `0_vecadd` | Chapter 2 — basics | Compile with `sm_121` and check numerical output | unverified |
| `1_naive` | Chapter 3 — primitives | Compile with `sm_121`; verify results | unverified |
| `2_mnist` | Chapter 4 — training | CUDA-enabled ARM64 PyTorch; run all levels | unverified |
| `3_transformer` | Chapter 5 — inference | Rebuild extensions for `sm_121`; compare outputs | unverified |
| `4_optim` | Chapter 6 — optimization | Preserve all kernel stages; benchmark on GB10 | unverified |
| `5_tensor_cores` K7/K8 | Chapter 7 — cuBLAS/WMMA | Preserve baselines, build SM121-specific targets | unverified |
| `5_tensor_cores` K9–K12 | Chapter 7 — Hopper WGMMA | Keep originals for study; implement equivalent supported SM121 kernels separately | incompatible as-is |
| `6_flash` | Chapter 8 — Flash Attention | Rebuild, validate, profile and compare | unverified |
| `7_quant` | Chapter 9 — quantization | Build and validate every format example | unverified |
| `8_distributed` | Chapter 10 — multi-GPU | Keep lessons; document requirement for >1 GPU and ARM64 MPI paths | hardware-limited |
| `9_cutlass` | Chapter 11 — CUTLASS | Preserve SM80/SM90/SM100 examples; add compatible GB10 alternatives | architecture-specific / unverified |

## Porting rules

1. Preserve original code and chapter progression.
2. Keep changes in separate, small commits with explanations of why they are necessary.
3. Validate numerical output before recording benchmark numbers.
4. Save machine, driver, toolkit, PyTorch and compile flags alongside performance results.
5. Never report Hopper WGMMA or SM100 TCGen05 code as SM121-compatible based on a compiler flag alone.
6. Maintain an explicit result for every original example: passes, fails, blocked by hardware, or not yet tested.

## Confirmed source-level blockers

- `5_tensor_cores/Makefile` defaults to `sm_90a`.
- `5_tensor_cores/main.py` hardcodes `9.0a` and uses Hopper WGMMA entry points.
- `8_distributed/tensor_parallel/Makefile` includes `/usr/lib/x86_64-linux-gnu/openmpi`.
- `9_cutlass/fp4/build.sh` targets CUTLASS SM100a example 72a.
