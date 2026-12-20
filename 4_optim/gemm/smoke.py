"""Correctness-first smoke test for FP16 GEMM K0–K13 on DGX Spark.

From repository root:
    cd 4_optim/gemm
    python smoke.py

Avoids the 4096^3 benchmark. A tiny exact-binary-value input makes the naive
FP16-accumulation baseline comparable to more accurate implementations; general
random FP16 input may diverge more because K1 repeatedly rounds to FP16.
"""
import os
import sys
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.1")
os.environ.setdefault("MAX_JOBS", "2")

SIZES = (128, 256)
ABS_TOL = 0.02


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    device = torch.cuda.get_device_properties(0)
    print(f"GPU: {device.name}, SM{device.major}{device.minor}")
    here = Path(__file__).resolve().parent
    print("Compiling GEMM K0–K13 for", os.environ["TORCH_CUDA_ARCH_LIST"])
    ext = load(
        name="gemm_kernels_gb10_smoke",
        sources=[str(here / "wrapper.cpp"), str(here / "kernels" / "all_kernels.cu")],
        extra_cuda_cflags=["-std=c++20", "-O3"],
        extra_cflags=["-std=c++20", "-O2"],
        extra_ldflags=["-lcublas", "-lcuda"],
        verbose=False,
    )
    passed = 0
    failed = 0

    # Binary fractions and 128/256-term sums are representable exactly in
    # FP16 in this range. This tests indexing/launch/layout separately from
    # naive kernel K1's low-precision accumulation behavior.
    torch.manual_seed(42)
    for n in SIZES:
        a = (torch.randint(0, 3, (n, n), device="cuda", dtype=torch.int32) - 1).to(torch.float16) / 8
        b = (torch.randint(0, 3, (n, n), device="cuda", dtype=torch.int32) - 1).to(torch.float16) / 8
        expected = a @ b
        print(f"\nGEMM: M=N=K={n}")
        for kernel in range(14):
            fn = getattr(ext, f"kernel_{kernel}")
            try:
                result = fn(a, b)
                torch.cuda.synchronize()
                if result.shape != expected.shape:
                    raise RuntimeError(f"shape {tuple(result.shape)} != {tuple(expected.shape)}")
                delta = (result.float() - expected.float()).abs()
                error = delta.max().item()
                ok = bool(torch.isfinite(result).all().item()) and error <= ABS_TOL
                print(f"{'PASS' if ok else 'FAIL'} K{kernel}: max_abs={error:.6g}")
            except Exception as exc:
                ok = False
                print(f"FAIL K{kernel}: {exc}")
            passed += int(ok)
            failed += int(not ok)

    print(f"\nGEMM correctness: {passed}/{passed + failed} PASS")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
