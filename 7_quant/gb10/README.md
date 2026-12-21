# Chapter 9 — quantization on NVIDIA DGX Spark (GB10 / SM121)

This is the **source-preserving GB10 validation guide** for Chapter 9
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
git switch main
# git pull --ff-only  # when tracking up-to-date origin/main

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

## Verified Chapter 9 test matrix (DGX Spark, 2026-12-21)

| Test harness | Scope | Observed GB10 result |
| --- | --- | --- |
| `run.py --all --compile-only` | All ten original programs compile | **10/10 PASS** |
| `run.py --all` | All ten original demos complete a runtime smoke test | **10/10 PASS** |
| `test_quant.py` | Original INT8 and packed INT4 exact CPU oracles | **32/32 PASS** |
| `test_granularity.py` | Original tensor/group/block/channel INT8 CPU oracles | **16/16 PASS** |
| `test_modes.py` | Original asymmetric UINT8 and dynamic/static INT8 oracles | **26/26 PASS** |
| `test_modes.py` | Original GPU bitwise max(abs) reduction checks | **7/7 PASS** |
| `test_awq.py` | Original illustrative naive/AWQ FP32 GEMV oracle | **5/5 shapes PASS** |
| `test_calibration.py` | **Separate corrected** full-input min/max and actual abs p95 CPU oracle | **6/6 shapes PASS** |
| `test_calibration.py` | Original min/max and heuristic calibration | **Diagnostic only; not correct global calibration** |

The 32 + 16 + 26 + 5 = **79 independently checked
original-source quantization/GEMV test cases** span nine examples.
The separate corrected calibration adds **6 passed shapes**;
**7 GPU reduction checks** are tracked separately.
These case types are not interchangeable. In particular,
**85 mixed test-case passes do not certify all ten original programs**.

```bash
python3 7_quant/gb10/run.py --all
python3 7_quant/gb10/test_quant.py
python3 7_quant/gb10/test_granularity.py
python3 7_quant/gb10/test_modes.py
python3 7_quant/gb10/test_awq.py
python3 7_quant/gb10/test_calibration.py
```

All ten upstream CUDA files remain unchanged. The original
`calibrator.cu` only reduces its first 256 elements, misorders
negative floats when using signed-integer atomics on float bits,
and labels 0.95×first-block max(abs) a percentile. The corrected
GPU path is a **distinct implementation**. Original affine signed
INT8 quantize/dequantize semantics, arbitrary quantization scales
and device-only performance benchmarks remain outside the
completed validation scope.

## Testing sequence

1. Compile and execute `fp32_int8` and `fp32_int4` first;
   inspect their reported error statistics, compression/packing
   behavior and sample values.
2. Run `--all --compile-only` to identify compiler-specific
   issues without conflating them with runtime failures.
3. Run `--all`; retain complete printed outputs to compare
   dynamic/static, symmetric/asymmetric and calibration paths.
4. Run the independent CPU-reference quantize/dequantize checks for the
   tested original kernels, and compare the corrected calibration
   implementation against CPU without claiming original correctness. Extend validation incrementally to the other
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
quantization error metrics. Those earlier smoke checks did **not** independently validate
GPU outputs against CPU values; the separate, later 32/32 INT8/INT4
oracle test below now covers those two kernels only, not production
AWQ or the other eight example schemes.
No device-only performance benchmark was performed.

## Tensor/group/block/channel scale granularity: CPU oracle (GB10 verified)

A second correctness harness tests four further **original, unchanged**
kernel pairs for INT8 quantization and dequantization. Each variant is
compiled separately and includes the matching upstream `.cu` file
verbatim, renaming only its demo `main` for the test executable.

```bash
cd ~/src/book.cu-gb10
python3 7_quant/gb10/test_granularity.py
python3 7_quant/gb10/test_granularity.py --case groupwise
python3 7_quant/gb10/test_granularity.py --case blockwise
python3 7_quant/gb10/test_granularity.py --case channelwise
```

The independent CPU oracle computes every element's expected scale
index and INT8 quantization and checks **exact quantized integer
values** plus **FP32 dequantized values** (absolute error ≤ 1e-6).
It uses intentionally different, exactly representable scales
`0.125`, `0.25`, `0.5`, `1.0`, selecting them by scale bucket to
expose incorrect indexing.

| Variant | Original CUDA scale selection | Four test dimensions |
| --- | --- | --- |
| Tensor-wise | One scale for all elements | N=1, 7, 257, 1025 |
| Group-wise | `index / group_size` | N=1 group=1; N=33 group=7; N=257 group=16; N=1025 group=64 |
| Block-wise | 2D `(row/block_h, col/block_w)` | H×W: 1×1 blocks 1×1; 3×5 blocks 2×3; 17×19 blocks 6×7; 33×41 blocks 8×11 |
| Channel-wise | `index % channels` | H×C: 1×1; 3×7; 11×13; 9×129 |

Cases include quantizer saturation, positive and negative half-way
rounding boundaries, partial CUDA CTAs, incomplete final groups and
incomplete right/bottom spatial blocks. These dimensions intentionally
do not assume power-of-two tensor shapes.

**GB10 hardware result (2026-12-21): 16/16 independent CPU-oracle
shape cases PASS** (4/4 tensor-wise, 4/4 group-wise, 4/4 block-wise,
4/4 channel-wise). All original CUDA paths compiled, and their
quantized INT8 values and FP32 dequantized outputs agreed with the
independent CPU reference for every element of each tested shape.
Together with earlier INT8 and packed INT4 results, **48/48
independent numerical cases passed** across six original strategies.

**Status: compiled and independently validated on NVIDIA GB10 (SM121)
for the four tested shapes per strategy.** These tests validate scale
*application and indexing*, not host
calibration-scale estimation, learned-weight behavior, or benchmark
performance. The `calibrator` and `awq` lessons still lack independent CPU oracles.


## Symmetric/asymmetric and dynamic/static CPU oracles (GB10 verified)

`test_modes.cu` includes the **unchanged original** kernels from
`int8_uint8.cu` and `dynamic_static.cu` in separate NVCC builds.
It renames only the original demo's `main`, then calls the original
GPU kernels and compares their outputs to independent CPU arithmetic.

```bash
python3 7_quant/gb10/test_modes.py
python3 7_quant/gb10/test_modes.py --case asymmetric
python3 7_quant/gb10/test_modes.py --case dynamic
```

The tests cover:

- **Symmetric INT8 versus asymmetric UINT8:** 6 array lengths (1, 7,
  255, 257, 1025, 4099), each testing both paths: **12 quantization
  checks** with exact integer values and FP32 dequantized outputs.
  The asymmetric path uses a positive, integer zero-point of 88,
  a binary-exact scale of 0.0625, and checks UINT8 clipping.
- **Dynamic versus static INT8:** those same 6 lengths, plus
  a 257-element all-zero batch: **14 quantization checks**.
  It also checks the original GPU `reduce_absmax` output bit-for-bit
  against CPU max(abs) at all **7** shapes, including the scale=1
  fallback for an all-zero batch.
- Input patterns exercise saturation, negative values and half-way
  rounding. Host CPU quantization is computed independently rather
  than trusting the original demos' MSE reports. GPU outputs must
  be finite, and dequantized values match to absolute error ≤ 1e-6.

**Important source behavior:** original `quantize_asymmetric`
implements `roundf(x / scale) + zero_point`, followed by clipping,
rather than the more general `roundf(x / scale + zero_point)`.
The oracle deliberately validates the **original implementation**
with an integer zero-point; it does not claim compatibility with
non-integral zero-points or alternative rounding formulas.
The dynamic test checks both the *reduction* and subsequent use
of the resulting scale; it does not claim performance superiority
or accuracy for all input distributions.

**GB10 hardware validation (2026-12-21): PASS.** All **12/12**
symmetric/asymmetric quantization cases passed at six lengths,
all **14/14** static/dynamic cases passed at seven lengths, and all
**7/7** GPU max(abs) reduction checks matched CPU bit-for-bit,
including the all-zero scale fallback.

Cumulatively, Chapter 9 has **74/74 independent quantization
cases passed** across eight original techniques, plus **7/7**
separate reduction checks. This is not a validation of arbitrary
nonintegral asymmetric zero-points, production quantization quality,
or the remaining calibration/AWQ examples.

### Remaining original calibration and AWQ limitations

The original `calibrator.cu` invokes min/max and "percentile"
calibration with **one 256-thread CTA**, even though its host calibration
dataset contains 102,400 values. These kernels only read their
first block's input, not the entire dataset. In addition,
`calibrate_percentile` computes `0.95 * maximum_abs_value` of
that block, **not the empirical 95th percentile**. The min/max
kernel uses signed-integer atomic comparisons on floating-point bits;
this ordering is invalid for negative floating-point values.
Future tests must distinguish the *literal original behavior*
from correct full-dataset CPU min/max/percentile references and
must not mislabel a smoke pass as correct calibration.

The original `awq.cu` uses on-the-fly `roundf(weight * 7)` or
`roundf((weight/scale) * 7)` inside an FP32 matrix-vector loop;
it is an **illustrative simulated INT4 approximation**, not a
packed INT4 weight implementation or production AWQ pipeline.
Independent testing has now validated its exact illustrative FP32
numerical output against CPU arithmetic for five shapes; this does
not establish production AWQ equivalence.

## Illustrative AWQ / naive FP32 GEMV oracle (GB10 verified)

`test_awq.cu` includes the **unchanged** upstream `awq.cu`
and compares both original CUDA kernels with a separate CPU FP32
matrix-vector calculation. It tests five shapes:
`K×N = 1×1, 6×4, 5×17, 11×129, 33×257`.
Each output column is compared with combined absolute/relative
tolerance `2e-4 + 2e-5 * abs(expected)` to allow small FP32
instruction-order differences. Non-warp-multiple output dimensions
and multi-block launches are included.

```bash
python3 7_quant/gb10/test_awq.py
```

The test reconstructs the original demonstration's
activation-dependent per-input scales and its naive versus AWQ
weight-rounding formulas on the CPU. **It does not assert that
AWQ must always improve MSE**; it checks that both implementations
produce their specified numerical outputs. In particular, neither
original kernel stores actual 4-bit packed weights: the demonstration
rounds weights on the fly in FP32, and its behavior is not a
production AWQ validation or INT4 throughput benchmark.

**Status: independently validated on actual DGX Spark GB10 (SM121),
2026-12-21. All 5/5 shapes passed** the CPU FP32 oracle checks
for **both original naive and illustrative AWQ kernels**:
K×N = 1×1, 6×4, 5×17, 11×129, 33×257.
The test did not separately assess numerical improvements or hardware
INT4 acceleration. Together with earlier tests, this gives 79/79
independent test cases spanning nine original Chapter 9 examples
(74 prior quantization cases plus five AWQ shape cases), in addition
to 7/7 GPU reduction checks. These are different types of test cases,
not 79 interchangeable quantization accuracy measurements.

The calibration example remains without an independent correctness
oracle and requires a diagnostic-first investigation due to
its first-block-only computation and incorrect negative-float
atomic ordering.


## Calibration diagnosis and corrected GB10 GPU analogue (GB10 verified)

`test_calibration.cu` includes the original `calibrator.cu` unchanged
and separately implements **corrected GB10** global min/max reduction
and empirical 95th-percentile of absolute values.

```bash
python3 7_quant/gb10/test_calibration.py
```

Six deterministic sample counts are exercised:
`N=7,255,256,257,1025,4099`. Inputs include negative and positive
numbers and outliers **beyond the first CUDA block**. Independent
CPU extrema use `std::minmax_element` and the nearest-rank absolute
95th percentile uses `std::sort`, at rank `ceil(0.95 * N) - 1`.

Corrected CUDA uses a two-stage full-input min/max reduction
(block-local shared reductions followed by a final reduction
over block extrema), plus CUDA Toolkit **Thrust** device-side sorting
of the absolute values for the actual empirical percentile.
It checks both extrema, empirical percentile and derived
min/max and p95 quantization scale parameters against CPU
with tolerance `2e-6 * max(1, abs(expected))`.

The test also **runs the original two CUDA calibration kernels**,
printing their scale/zero-point results as **diagnostics only**.
Those original values are **not expected** to match full-dataset CPU
calibration, because:

- The original demo launches one block of 256 threads regardless of
  calibration dataset length, ignoring all later elements.
- The min/max kernel uses signed-integer `atomicMin/atomicMax`
  on raw float bits, which does not preserve numerical ordering
  for negative values.
- The claimed "95th percentile" is actually `0.95 * max(abs(x))`
  of the first block, not the empirical percentile.
- The original demo quantizes into signed INT8 even though its
  min/max affine scale is defined using a 256-level UINT8-style
  interval. Its original `quantize_and_test` behavior is **not**
  independently validated here.

**Status: validated on actual DGX Spark GB10 (SM121), 2026-12-21.**
The corrected full-dataset global min/max and actual nearest-rank
absolute p95 implementation passed **6/6 independent CPU-oracle shape
tests** at N=7, 255, 256, 257, 1025 and 4099. All checked extrema,
percentile values and derived scale/zero-point values agreed with
the CPU reference within the documented tolerance.

Representative observed diagnostics at N=1025:
- Corrected min/max scale **1.2549**, zero-point **102**,
  absolute-p95 scale **0.112205**.
- Original unchanged kernels: min/max scale **0.0588235**,
  zero-point **4.25**, 0.95×first-block-max scale **0.110335**.

The original outputs are **diagnostics, not correctness passes**.
The original signed INT8 affine quantize/dequantize semantics remain
separately unvalidated. CUDA Toolkit Thrust provides device sorting;
this educational test is not a calibration performance benchmark.

Across Chapter 9 there are now **79/79 passed CPU-oracle cases
for nine original examples**, plus **6/6 passed shapes for the
separate corrected calibration implementation**, and **7/7**
GPU reduction checks. Although this totals 85 passed shape/test
cases, they are not the same kind of test or proof of correctness
of all ten original CUDA implementations.

NVCC emitted an unused `CALIBRATION_BLOCKS` warning in the
unchanged original demo `calibrator.cu`; it is harmless.
