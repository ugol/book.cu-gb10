# CUDA for LLMs — DGX Spark (GB10) adaptation

This repository is a fork of [Infatoshi/book.cu](https://github.com/Infatoshi/book.cu), companion code for Elliot Arledge's *CUDA for LLMs*. The original lesson code is intentionally preserved.

**Target:** NVIDIA DGX Spark with GB10 GPU (SM121), Linux/AArch64.

## Start here

```bash
bash gb10/check-environment.sh
make -C gb10 info
make -C 0_vecadd NVCC_FLAGS='-O2 -arch=sm_121' run
make -C 1_naive NVCC_FLAGS='-O2 -arch=sm_121 -I.' run
```

- [Porting instructions](PORTING.md)
- [Per-chapter compatibility/status](COMPATIBILITY.md)
- [Architecture-specific examples](gb10/README.md)

**Important:** this is the starting foundation of the port, not a claim that the original examples have been tested or adapted fully. WGMMA and SM100-specific CUTLASS examples require replacement rather than just changing the compiler target; multi-GPU exercises require additional hardware.
