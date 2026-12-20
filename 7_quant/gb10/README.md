# Chapter 9 — quantization on NVIDIA DGX Spark (GB10 / SM121)

This is the **first source-preserving checkpoint** for Chapter 9
(`7_quant/`). The original source includes ten standalone CUDA
programs; the upstream README lists nine core concepts but also
ships an additional `awq.cu` example.

| Program | Concept |
| --- | --- |
| `fp32_int8` | Symmetric FP32→INT8 and dequantization |
| `fp32_int4` | Signed INT4 and two-values-per-byte packing |
| `dynamic_static` | Dynamic versus calibrated static scales |
| `int8_uint8` | Symmetric INT8 versus asymmetric UINT8 |
| `calibrator` | Min-max versus percentile calibration |
| `tensorwise` | One scale per entire tensor |
| `groupwise` | Per-group scales |
| `blockwise` | Per-spatial-block scales |
| `channelwise` | Per-channel scales |
| `awq` | Illustrative activation-aware weight quantization |

No Hopper-specific WGMMA/TMA instructions or PyTorch extension
build are required by these examples. They compile independently
with NVCC into `7_quant/gb10/bin/`, so the original `.cu`
sources remain unchanged.

## Run on your DGX Spark

```bash
cd ~/src/book.cu-gb10
git fetch origin
git switch gb10/ch9-quant-smoke-runner

# Initial, smallest educational examples:
python3 7_quant/gb10/run.py

# Individually select an example:
python3 7_quant/gb10/run.py --example fp32_int4

# Build everything without executing:
python3 7_quant/gb10/run.py --all --compile-only

# If compilation succeeds, execute all ten:
python3 7_quant/gb10/run.py --all
```

The runner invokes `nvcc -O2 -arch=sm_121 -std=c++17` for each
source, captures compiler and runtime output, checks nonzero exit
status, and flags explicit CUDA/runtime errors and printed
NaN/Inf values. It returns nonzero if any selected program fails.
Use `--verbose` to print successful compilation output and
`--timeout` for slow programs.

**Important:** these are **build/runtime smoke tests, not independent
numerical correctness checks**. Existing Chapter 9 programs print
their own MSE/MAE or comparison metrics and may not validate every
CUDA API call, synchronization or quantitative accuracy target.
A program exiting zero is *not proof* that its quantization outputs
match an independently computed CPU reference.

## Testing sequence

1. Compile and execute `fp32_int8` and `fp32_int4` first;
   inspect their reported error statistics, compression/packing
   behavior and sample values.
2. Run `--all --compile-only` to identify compiler-specific
   issues without conflating them with runtime failures.
3. Run `--all`; retain complete printed outputs to compare
   dynamic/static, symmetric/asymmetric and calibration paths.
4. Add explicit CPU-reference quantize/dequantize checks for the
   first two variants, including byte packing and signed nibble
   extension. Extend validation incrementally to the other
   schemes rather than relying solely on self-reported MSE.
5. Benchmark only after numerical validation, and distinguish
   setup/transfer/host-time from actual device-kernel execution.

## Known scope and limitations

- INT8/INT4 **storage compression** is not proof of faster compute;
  throughput and dequantization cost need separate measurements.
- The example `awq.cu` is an educational approximation; it does not
  independently establish algorithmic equivalence to production AWQ
  pipelines or hardware FP4 operations.
- All ten programs are currently **source-only / unverified on GB10**.
  Their actual SM121 compiler and runtime results must come from
  running on the Spark.
- The original book files have not been edited.

See [COMPATIBILITY.md](../../COMPATIBILITY.md) for the tracked
per-chapter status and [PORTING.md](../../PORTING.md) for the
porting/testing methodology.
