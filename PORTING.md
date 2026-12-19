# Porting *CUDA for LLMs* to NVIDIA DGX Spark

## Scope

Target: Linux/AArch64, NVIDIA GB10 (SM121), single local GPU, unified system memory.

Keep the upstream example tree and its original teaching order. The port is not a rewrite in C23/PTX, and does not change benchmark parameters solely to produce larger speedup numbers.

## Development workflow

```bash
git clone https://github.com/ugol/book.cu-gb10.git
cd book.cu-gb10
bash gb10/check-environment.sh
make -C gb10 info
make -C 0_vecadd NVCC_FLAGS='-O2 -arch=sm_121' run
make -C 1_naive run
```

For Python extensions, use a CUDA-enabled AArch64 PyTorch build that recognizes the GPU. An installed `nvcc` does not guarantee that the Python environment has a working CUDA PyTorch build. Run `nvidia-smi`, `nvcc --version` and `python3 -c 'import torch; print(torch.cuda.get_device_capability())'` before comparing measurements.

### Native versus GB10 architecture flags

`-arch=sm_121` is used here as an explicit target. The CUDA toolkit must support that architecture. For code already portable across generations, build against GB10 without modifying its algorithm. For architecture-specific PTX, verify instruction compatibility separately.

### Hardware dependencies

- **Hopper WGMMA:** Requires dedicated algorithm/instruction replacement; no literal flag substitution.
- **CUTLASS FP4 SM100a:** Preserve the original and provide an SM121-appropriate alternative in a separate location.
- **Chapter 10 NCCL/MPI multi-GPU:** Not executable as a multi-GPU exercise on one DGX Spark. Preserve source, explain how to test on a multi-GPU machine, and remove hardcoded x86 paths only as part of a separately validated port.

## Testing checklist

For each executable:
1. Build on a real DGX Spark.
2. Run reference/correctness tests on at least two sizes.
3. Compare output to original reference (or CPU) within documented tolerances.
4. Run warmups; use CUDA events for kernel timing and wall time for end-to-end.
5. Repeat measurements and record toolchain and clocks/thermal constraints.
6. Update `COMPATIBILITY.md`.

See the book's appendix B and the original source READMEs for example-specific commands.

## Next milestones

- Port chapters 2 and 3, verifying all standalone programs.
- Make Python extension code in chapters 4–6 build on ARM64.
- Introduce SM121-specific Tensor Core implementations with correctness baselines.
- Adapt Flash Attention and quantization.
- Document unavailable multi-GPU demonstrations and CUTLASS alternatives.

## Chapter 3 executable location

The eight Chapter 3 executables now live in `1_naive/bin/`, avoiding conflicts with the source folders `transpose/`, `gemm/`, `softmax/`, etc. Run `make -C 1_naive run`, `make -C 1_naive run_gemm` or execute `./1_naive/bin/gemm` directly.
