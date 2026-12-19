"""Random FP16 GEMM numerical stress + optional kernel-only timing on GB10.

Run from 4_optim/gemm:
    python stress.py
    python stress.py --benchmark --iters 30 --repeats 5

K1-K6 intentionally accumulate in FP16. Numerical differences from
FP32-accumulating cuBLAS/PyTorch are expected and printed, not suppressed.
The process fails for crashes, NaN/Inf, invalid output shape, or major
numerical deviations, while reporting stricter accuracy tolerances separately.
"""
import argparse
import statistics
import sys
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

SHAPES = [
    (128, 128, 128),
    (256, 256, 256),
    (128, 256, 256),
    (256, 128, 128),
    (256, 512, 256),
]
# This is a conservative safety guard, not a claim of FP32 parity.
CATASTROPHIC_MAX_ABS = 2.0


def extension():
    root = Path(__file__).resolve().parent
    print("Building/loading GEMM extension for", torch.cuda.get_device_name(0))
    return load(
        name="gemm_kernels_gb10_smoke",
        sources=[str(root / "wrapper.cpp"), str(root / "kernels" / "all_kernels.cu")],
        extra_cuda_cflags=["-std=c++20", "-O3"],
        extra_cflags=["-std=c++20", "-O2"],
        extra_ldflags=["-lcublas", "-lcuda"],
        verbose=False,
    )


def inputs(m, n, k):
    # Reproducible, bounded normal values; modest scale avoids FP16 overflow
    # so the test emphasizes arithmetic accuracy and indexing.
    a = (torch.randn(m, k, device="cuda") * 0.25).to(torch.float16).contiguous()
    b = (torch.randn(k, n, device="cuda") * 0.25).to(torch.float16).contiguous()
    return a, b


def check(ext):
    torch.manual_seed(2026)
    serious_failures = 0
    close = 0
    tested = 0
    print("\nNumerical stress against FP32 accumulated reference (reported in FP32)")
    print("Abs/relative tolerances for informational near-parity: 0.01 / 0.02")
    print("K1–K6 accumulate in FP16, so near-parity with FP32 is not guaranteed.")
    for m, n, k in SHAPES:
        a, b = inputs(m, n, k)
        # Native half GEMM baseline is also reported; FP32 source-of-truth
        # uses the exact FP16 input values without first rounding the result.
        ref = a.float() @ b.float()
        torch_ref = a @ b
        print(f"\nShape M={m}, N={n}, K={k}")
        for i in range(7):
            tested += 1
            try:
                result = getattr(ext, f"kernel_{i}")(a, b)
                torch.cuda.synchronize()
                if result.shape != (m, n):
                    raise ValueError(f"incorrect result shape {result.shape}")
                if not bool(torch.isfinite(result).all().item()):
                    raise ValueError("NaN or Inf output")
                difference = result.float() - ref
                error = difference.abs()
                max_abs = error.max().item()
                rmse = difference.square().mean().sqrt().item()
                near = bool(torch.allclose(result.float(), ref, atol=0.01, rtol=0.02))
                close += int(near)
                # Compare the same input to torch FP16 result for perspective.
                torch_max_abs = (result.float() - torch_ref.float()).abs().max().item()
                status = "close" if near else "FP16 rounding"
                if max_abs > CATASTROPHIC_MAX_ABS:
                    status = "SUSPECT"
                    serious_failures += 1
                print(f"K{i} {status:>13}  max_abs={max_abs:.5g}  "
                      f"rmse={rmse:.5g}  vs_torch_fp16={torch_max_abs:.5g}")
            except Exception as exc:
                serious_failures += 1
                print(f"K{i} ERROR: {exc}")
    print(f"\nNumerical stress: {tested-serious_failures}/{tested} valid outputs, "
          f"{close}/{tested} close to FP32 reference at stated tolerance")
    return serious_failures == 0


def bench(ext, warmup, iters, repeats):
    torch.manual_seed(2026)
    print(f"\nRaw pointer GEMM timing: warmup={warmup}, "
          f"iters={iters}, repeats={repeats}; median CUDA-event time in ms")
    print("Includes Python extension dispatch; excludes tensor allocation and JIT compilation.")
    for m, n, k in SHAPES[:3]:
        a, b = inputs(m, n, k)
        output = torch.empty((m, n), dtype=torch.float16, device="cuda")
        print(f"\nShape M={m}, N={n}, K={k}")
        for i in range(7):
            fn = getattr(ext, f"kernel_{i}_raw")
            args = (m, n, k, a.data_ptr(), b.data_ptr(), output.data_ptr())
            try:
                for _ in range(warmup):
                    fn(*args)
                torch.cuda.synchronize()
                trials = []
                for _ in range(repeats):
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(iters):
                        fn(*args)
                    end.record()
                    end.synchronize()
                    trials.append(start.elapsed_time(end) / iters)
                median_ms = statistics.median(trials)
                tflops = 2.0 * m * n * k / (median_ms * 1e9)
                print(f"K{i}: {median_ms:>9.5f} ms  {tflops:>8.3f} TFLOPS")
            except Exception as exc:
                print(f"K{i}: ERROR {exc}")
                return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(args.warmup, args.iters, args.repeats) < 1:
        parser.error("--warmup, --iters, and --repeats must be positive")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")
    ext = extension()
    good = check(ext)
    if not good:
        print("Skipping performance timing due to invalid numerical results.")
        return 1
    if args.benchmark and not bench(ext, args.warmup, args.iters, args.repeats):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
