"""GB10 Chapter 7: K7 cuBLAS, K8 WMMA versions, K9/K10/K11/K12 cooperative GB10 analogues.

Run from repository root:
  python 5_tensor_cores/gb10/run.py --size 256
  python 5_tensor_cores/gb10/run.py --size 512 --iters 20
  python 5_tensor_cores/gb10/run.py --size 1024 --kernel 11-sync
  python 5_tensor_cores/gb10/run.py --size 1024 --ptxas --kernel 12-gb10

Original Hopper K9-K12 WGMMA are deliberately NOT compiled by this runner.
"""
import argparse
import os
import statistics
from pathlib import Path

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.1")
os.environ.setdefault("MAX_JOBS", "2")

import torch
from torch.utils.cpp_extension import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--kernel", choices=("all", "7", "8", "8-original", "9-gb10", "10-gb10", "11-gb10", "11-sync", "12-gb10"),
                        default="all", help="Select one implementation or compare all")
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--ptxas", action="store_true",
                        help="Rebuild extension with ptxas register/spill report; display compiler output")
    args = parser.parse_args()
    if args.size <= 0 or args.size % 16 or min(args.iters, args.repeats, args.warmup) < 1:
        parser.error("--size must be positive and divisible by 16; iteration counts >= 1")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")

    device = torch.cuda.get_device_properties(0)
    print(f"GPU: {device.name}, SM{device.major}{device.minor}", flush=True)
    if (device.major, device.minor) != (12, 1):
        print("Warning: this test is designed for GB10 SM121", flush=True)

    here = Path(__file__).resolve().parent
    ext = load(
        name="chapter7_gb10_ptxas" if args.ptxas else "chapter7_gb10_baselines",
        sources=[str(here / "wrapper.cpp"), str(here / "kernels.cu")],
        extra_cuda_cflags=["-std=c++20", "-O3", "-lineinfo"] +
                          (["-Xptxas=-v"] if args.ptxas else []),
        extra_cflags=["-std=c++20", "-O2"],
        extra_ldflags=["-lcublas", "-lcuda"],
        verbose=args.ptxas,
    )
    n = args.size
    torch.manual_seed(2026)
    a = (torch.randn((n, n), device="cuda") * 0.125).half().contiguous()
    b = (torch.randn((n, n), device="cuda") * 0.125).half().contiguous()
    reference = a.float() @ b.float()
    out = torch.empty((n, n), device="cuda", dtype=torch.float16)
    params = (n, n, n, a.data_ptr(), b.data_ptr(), out.data_ptr())

    implementations = [
        (7, "original chapter cuBLAS", "kernel_7_raw", True),
        (8, "GB10 WMMA replacement", "kernel_8_raw", True),
        (8, "original chapter WMMA", "kernel_8_original_raw", False),
        (9, "GB10 cooperative WMMA analogue (not WGMMA)",
         "kernel_9_gb10_raw", True),
        (10, "GB10 larger-tile cooperative WMMA analogue (not WGMMA)",
         "kernel_10_gb10_raw", True),
        (11, "GB10 double-buffered cp.async WMMA analogue (not WGMMA/TMA)",
         "kernel_11_gb10_raw", True),
        (11, "K11 matched synchronous BK32 control (no cp.async)",
         "kernel_11_sync_raw", True),
        (12, "GB10 maximum-tile cp.async WMMA analogue (not WGMMA/TMA)",
         "kernel_12_gb10_raw", True),
    ]
    selectors = {"7": "kernel_7_raw", "8": "kernel_8_raw",
                 "8-original": "kernel_8_original_raw",
                 "9-gb10": "kernel_9_gb10_raw",
                 "10-gb10": "kernel_10_gb10_raw",
                 "11-gb10": "kernel_11_gb10_raw",
                 "11-sync": "kernel_11_sync_raw",
                 "12-gb10": "kernel_12_gb10_raw"}
    if args.kernel != "all":
        implementations = [item for item in implementations
                           if item[2] == selectors[args.kernel]]
    if n % 32 and any(item[0] == 11 for item in implementations):
        parser.error("K11 cp.async requires --size divisible by 32")
    passed = 0
    for kernel, name, fn_name, fp32_accum in implementations:
        fn = getattr(ext, fn_name)
        out.fill_(float("nan"))
        fn(*params)
        torch.cuda.synchronize()
        if not bool(torch.isfinite(out).all().item()):
            raise RuntimeError(f"K{kernel} {name}: nonfinite or unwritten output")
        diff = out.float() - reference
        max_abs = diff.abs().max().item()
        rmse = diff.square().mean().sqrt().item()
        rel_rmse = rmse / reference.square().mean().sqrt().item()
        # The original Chapter 7 K8 accumulates in FP16 WMMA fragments.
        # Do not incorrectly impose FP32-accumulator equivalence on it.
        if fp32_accum:
            if not torch.allclose(out.float(), reference, atol=0.005, rtol=0.005):
                raise RuntimeError(f"K{kernel} {name}: failed FP32-accumulator accuracy test")
        elif rel_rmse > 0.03 or max_abs > 0.05:
            raise RuntimeError(
                f"K{kernel} {name}: FP16 accumulation error too large "
                f"(relative RMSE={rel_rmse:.6g}, max_abs={max_abs:.6g})"
            )
        passed += 1
        print(f"PASS K{kernel} ({name}): max_abs={max_abs:.7g}, "
              f"RMSE={rmse:.7g}, rel_RMSE={rel_rmse:.7g}", flush=True)

        for _ in range(args.warmup):
            fn(*params)
        torch.cuda.synchronize()
        samples = []
        for _ in range(args.repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(args.iters):
                fn(*params)
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) / args.iters)
        median = statistics.median(samples)
        tflops = 2 * n**3 / (median * 1e9)
        print(f"K{kernel}: median={median:.5f} ms, "
              f"range=[{min(samples):.5f},{max(samples):.5f}] ms, "
              f"{tflops:.3f} TFLOPS", flush=True)

    print(f"Chapter 7 GB10: {passed}/{len(implementations)} numerical checks passed")


if __name__ == "__main__":
    main()
