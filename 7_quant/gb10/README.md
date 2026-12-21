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
- All ten programs **compiled and passed runtime smoke checks on GB10**.
  Independent numerical validation is still pending.
- The original book files have not been edited.

See [COMPATIBILITY.md](../../COMPATIBILITY.md) for the tracked
per-chapter status and [PORTING.md](../../PORTING.md) for the
porting/testing methodology.

## Actual DGX Spark SM121 results (2026-12-21)

User-run checks on DGX Spark GB10 (NVCC `-arch=sm_121`):

- Default first two original programs: **2/2 runtime smoke PASS**.
- Full original source set: **10/10 compile-only PASS**.
- Full original source set: **10/10 runtime smoke PASS**.

| Original example | Build | Runtime smoke | Reported result |
| --- | --- | --- | --- |
| `fp32_int8` | PASS | PASS | MSE 0.000461, maximum error 0.037201 |
| `fp32_int4` | PASS | PASS | MSE 0.006809, maximum error 0.142857, two INT4 values packed/byte |
| `dynamic_static` | PASS | PASS | Batch 3: static MSE 0.093291, dynamic MSE 0.000704 |
| `int8_uint8` | PASS | PASS | Symmetric MSE 0.000435, asymmetric MSE 0.000253 |
| `calibrator` | PASS | PASS | Min-max MSE 0.601643, percentile MSE 0.099074 |
| `tensorwise` | PASS | PASS | MSE 0.000518 |
| `groupwise` | PASS | PASS | Group MSE 0.103969 versus tensor-wide MSE 0.375792 |
| `blockwise` | PASS | PASS | MSE 0.000213 |
| `channelwise` | PASS | PASS | MSE 0.000084 |
| `awq` | PASS | PASS | Illustrative AWQ MSE 0.000516 versus naive MSE 2.846943 |

The first default run used different random data and therefore
had slightly different FP32→INT8 and INT4 metrics. The table above
uses the **full ten-program run**, not a mixture of runs.

**Verification boundary:** These results establish compilation and
successful execution, and record the examples' *self-reported*
quantization error metrics. They do **not** independently validate
GPU outputs against CPU quantize/dequantize values, INT4 nibble
packing, error bounds across edge cases, or production AWQ behavior.
No device-only performance benchmark was performed.


## Independent INT8 / packed-INT4 CPU oracle (next checkpoint; unverified)

Unlike the earlier ten-program smoke runner, this test exercises the
**original device kernels directly** and reads back both their
quantized representation and dequantized FP32 output for independent
CPU comparison. `test_quant.cu` includes the unchanged upstream
`fp32_int8.cu` or `fp32_int4.cu` with the original demo `main`
renamed at preprocessing time. No production/source kernel is edited.

```bash
python3 7_quant/gb10/test_quant.py             # Both INT8 and packed INT4
python3 7_quant/gb10/test_quant.py --case int8
python3 7_quant/gb10/test_quant.py --case int4
```

Each path checks 16 lengths:
`1,2,3,7,31,32,33,255,256,257,511,512,513,1023,1024,1025`.
The inputs deliberately include saturation, negative quantized
values, half-way ties (round away from zero), and values just
inside/outside representable limits. Scales are fixed binary
fractions (INT8 = 0.125; INT4 = 0.25) to avoid confounding
precision from scale estimation. A byte-for-byte comparison
checks INT8 values and the actual **signed INT4 nibble packing**
(upper nibble first, lower second, zero padding on odd sizes).
FP32 dequantized outputs must be finite and match the independent
CPU values to absolute difference ≤ 1e-6.

The full test reports **32 checks across two variants × 16 sizes**
if all pass. **Source-only at this stage**: the tests have not
been compiled or run on a DGX Spark yet. They establish only the
specified mathematical mapping and representation, not practical
scale calibration, large workloads, precision across arbitrary
scales, or production INT4 tensor-core acceleration.
