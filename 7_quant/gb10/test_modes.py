#!/usr/bin/env python3
"""Independent CPU oracle for Chapter 9 symmetric/asymmetric and dynamic/static.

Builds the unchanged original CUDA kernels with a separate host-side
quantization oracle, checking INT8/UINT8 bytes, FP32 outputs, and the
GPU atomicMax bitwise-reduction result for dynamic scaling.

Examples:
  python3 7_quant/gb10/test_modes.py
  python3 7_quant/gb10/test_modes.py --case asymmetric
  python3 7_quant/gb10/test_modes.py --case dynamic
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

CASES = {"asymmetric": "GB10_ASYMMETRIC", "dynamic": "GB10_DYNAMIC"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["all", *CASES], default="all")
    parser.add_argument("--arch", default="sm_121")
    parser.add_argument("--nvcc", default="nvcc")
    args = parser.parse_args()
    nvcc = shutil.which(args.nvcc)
    if nvcc is None:
        parser.error(f"Cannot find NVCC: {args.nvcc}")

    folder = Path(__file__).resolve().parent
    output = folder / "bin"
    output.mkdir(parents=True, exist_ok=True)
    names = tuple(CASES) if args.case == "all" else (args.case,)

    for name in names:
        target = output / f"quant_cpu_oracle_{name}"
        print(f"Building {name} CPU oracle for original CUDA kernels...",
              flush=True)
        subprocess.run(
            [nvcc, "-O2", f"-arch={args.arch}", "-std=c++17",
             f"-D{CASES[name]}", str(folder / "test_modes.cu"),
             "-o", str(target)],
            cwd=folder, check=True,
        )
        print(f"Checking {name} GPU values against CPU reference...", flush=True)
        subprocess.run([str(target)], cwd=folder, check=True)

    print(f"Chapter 9 modes: {len(names)}/{len(names)} "
          "independent CPU-oracle variants completed successfully", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
