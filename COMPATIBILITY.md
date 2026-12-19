# DGX Spark / GB10 compatibility ledger

**Status definition:** `unverified` means *not yet compiled and run on DGX Spark*. `hardware-limited` means the lesson targets hardware not present on one Spark. A source-level change or configuration change is not a successful port without a hardware test.

| Source tree | Book topic | Proposed GB10 strategy | Status |
| --- | --- | --- | --- |
| `0_vecadd` | Chapter 2 — basics | Compile with `sm_121` and check numerical output | **GB10: passed (3 examples, user report 2026-12-19)** |
| `1_naive` | Chapter 3 — primitives | Build to `bin/` to avoid executable/source-directory collisions; validate all examples | **GB10: passed (8 examples, user report 2026-12-19)** |
| `2_mnist` | Chapter 4 — training | CUDA-enabled ARM64 PyTorch; run all levels | **v0 dataset prepared; v1 PyTorch CUDA training passed (2026-12-19); v2–v5 pending** |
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

## GB10 results reported on 2026-12-19

- Ubuntu/Linux aarch64, kernel `7.0.0-1027-nvidia`, driver `580.196.07`, CUDA 13.0 (`nvcc 13.0.88`).
- `0_vecadd`: all three examples compiled and passed numerical checks.
- `gb10/device_info`: passed; 1 GPU (GB10 SM121), 48 SMs, 32-lane warp, 1024 threads/block, 48 KiB shared memory/block; managed, concurrent and pageable memory access and host page tables all report enabled.
- `1_naive`: all eight examples built and passed CPU/GPU checks after build outputs moved to `bin/`. The `conv1d` illustrative expected-value message was incorrect for the 32-sample window; corrected in source (GPU/CPU validation was already passing).
- PyTorch unavailable, so Python-extension examples cannot be tested yet.

## Measurement caveat

GPU durations printed as `0 ms` in the chapter examples are a limitation of coarse timing/display precision, **not** evidence of zero execution time. For performance experiments use CUDA events, sufficient iterations and report milliseconds/microseconds with meaningful resolution. The chapter 2 3D example explicitly does not measure asynchronous GPU time.

## Chapter 4 / MNIST (reported 2026-12-19)

- Dataset preparation succeeded using the torchvision-free downloader (`v0.py`), inferred from the successful `v1.py` execution reading binary MNIST files.
- `v1.py`: CUDA-enabled PyTorch training ran 10 epochs; loss from 0.4070 to 0.0285; reported total training time 12.7 s.
- `v1.py` wall-clock step timings: data 0.099 s, forward 1.145 s, loss 0.552 s, backward 9.208 s, updates 1.613 s. These use host wall-clock timers and are **not synchronized CUDA kernel timings**.
- `v2.py` (NumPy CPU), `v3.c`, `v4.cu`, and `v5.cu` have not yet been validated.
