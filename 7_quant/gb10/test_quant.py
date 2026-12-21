#!/usr/bin/env python3
"""Independent CPU-reference checks for original INT8 and packed INT4 kernels.

Original `.cu` sources are included verbatim at NVCC compile time,
with only the original main function renamed; original CUDA kernels
are executed unchanged. Each path checks 16 lengths, including odd
INT4 packing lengths and GPU multi-block cases.

Run:
    python3 7_quant/gb10/test_quant.py
    python3 7_quant/gb10/test_quant.py --case int4
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("all", "int8", "int4"), default="all")
    parser.add_argument("--arch", default="sm_121")
    parser.add_argument("--nvcc", default="nvcc")
    args = parser.parse_args()
    nvcc = shutil.which(args.nvcc)
    if nvcc is None:
        parser.error(f"Cannot locate NVCC: {args.nvcc}")
    folder = Path(__file__).resolve().parent
    target_dir = folder / "bin"
    target_dir.mkdir(parents=True, exist_ok=True)
    names = ("int8", "int4") if args.case == "all" else (args.case,)

    for name in names:
        define = "GB10_TEST_INT8" if name == "int8" else "GB10_TEST_INT4"
        target = target_dir / f"quant_cpu_oracle_{name}"
        command = [
            nvcc, "-O2", f"-arch={args.arch}", "-std=c++17",
            f"-D{define}", str(folder / "test_quant.cu"),
            "-o", str(target),
        ]
        print(f"Building {name} original-kernel CPU-oracle test...", flush=True)
        subprocess.run(command, cwd=folder, check=True)
        print(f"Checking {name} against independent CPU values...", flush=True)
        subprocess.run([str(target)], cwd=folder, check=True)

    print(f"Chapter 9 independent CPU oracle: {len(names)}/{len(names)} "
          "kernel variants passed all 16 sizes", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
