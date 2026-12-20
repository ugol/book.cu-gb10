"""Correctness-first larger GEMM experiment and isolated Nsight Compute target.

From 4_optim/gemm:
  python profile.py --size 512
  python profile.py --size 1024 --iters 5
  python profile.py --size 512 --kernel 6 --ncu-target

Nsight Compute (only the marked GEMM launch):
  ncu --nvtx --nvtx-include 'GB10_GEMM/' --launch-count 1 \
      --set basic --target-processes all \
      python profile.py --size 512 --kernel 6 --ncu-target

For comparable K4/K6 profiling, repeat with --kernel 4.
CUDA-event timings include Python/C++ dispatch; Nsight measures device kernels.
"""
import argparse
import statistics
import sys
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

ALL_KERNELS = (0, 10, 11, 12, 13)


def extension():
    root = Path(__file__).resolve().parent
    return load(
        name="gemm_kernels_gb10_smoke",
        sources=[str(root / "wrapper.cpp"), str(root / "kernels" / "all_kernels.cu")],
        extra_cuda_cflags=["-std=c++20", "-O3", "-lineinfo"],
        extra_cflags=["-std=c++20", "-O2"],
        extra_ldflags=["-lcublas", "-lcuda"],
        verbose=False,
    )


def measure(fn, args, warmup, iters, repeats):
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn(*args)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / iters)
    return statistics.median(samples), min(samples), max(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=512, choices=(512, 1024))
    parser.add_argument("--kernel", type=int, choices=range(14),
                        help="Profile or benchmark one K0–K13 (default K0,K10–K13)")
    parser.add_argument("--ncu-target", action="store_true",
                        help="One isolated CUDA launch enclosed in NVTX; no timing loops")
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()
    if args.iters < 1 or args.repeats < 1 or args.warmup < 1:
        parser.error("iters, repeats, and warmup must be >= 1")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device not found")
    props = torch.cuda.get_device_properties(0)
    if (props.major, props.minor) != (12, 1):
        print(f"Warning: tested for GB10 SM121, running on SM{props.major}{props.minor}")
    torch.manual_seed(2026)

    print(f"GPU: {props.name}; size={args.size}³, dtype=FP16")
    print("Compiling/loading extension; compilation is not timed.", flush=True)
    ext = extension()
    n = args.size
    a = (torch.randn(n, n, device="cuda") * 0.125).half().contiguous()
    b = (torch.randn(n, n, device="cuda") * 0.125).half().contiguous()
    # FP32 reference of the exact half inputs; do not rely on FP16 GEMM output.
    ref = a.float() @ b.float()
    out = torch.empty((n, n), dtype=torch.float16, device="cuda")
    indices = [args.kernel] if args.kernel is not None else list(ALL_KERNELS)

    for i in indices:
        # Validate the SAME raw-pointer path which will be measured.
        fn = getattr(ext, f"kernel_{i}_raw")
        params = (n, n, n, a.data_ptr(), b.data_ptr(), out.data_ptr())
        out.fill_(float("nan"))
        fn(*params)
        torch.cuda.synchronize()

        if not bool(torch.isfinite(out).all().item()):
            print(f"K{i}: FAIL, nonfinite output or incomplete write", flush=True)
            return 1

        diff = out.float() - ref
        max_abs = diff.abs().max().item()
        rmse = diff.square().mean().sqrt().item()
        rel_rmse = rmse / ref.square().mean().sqrt().item()
        print(f"K{i}: FP32-reference max_abs={max_abs:.6g}, "
              f"RMSE={rmse:.6g}, relative_RMSE={rel_rmse:.6g}", flush=True)

        # FP16 accumulation is expected to cause differences; use a generous
        # relative RMSE guard only to catch major execution/layout failures.
        if rel_rmse > 0.1:
            print(f"K{i}: FAIL, relative RMSE exceeds gross 10% guard")
            return 1
        # FP32-accumulating implementations must satisfy a tighter
        # elementwise check than the FP16-accumulating baselines.
        if i in (12, 13) and not torch.allclose(
            out.float(), ref, atol=0.005, rtol=0.005
        ):
            print(f"K{i}: FAIL, FP32 accumulator precision check")
            return 1

        if args.ncu_target:
            # Warm the implementation and cuBLAS handle outside the NVTX
            # region. Only a single selected run appears in the profiler.
            for _ in range(args.warmup):
                fn(*params)
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_push("GB10_GEMM")
            fn(*params)
            torch.cuda.nvtx.range_pop()
            torch.cuda.synchronize()
            print(f"K{i}: NVTX-marked single launch finished", flush=True)
            continue

        median, lowest, highest = measure(
            fn, params, args.warmup, args.iters, args.repeats
        )
        tflops = 2.0 * n**3 / (median * 1e9)
        print(f"K{i}: median={median:.5f} ms  "
              f"range=[{lowest:.5f},{highest:.5f}] ms  "
              f"{tflops:.3f} TFLOPS", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
