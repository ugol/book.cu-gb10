#!/usr/bin/env python3
"""Build original Chapter 9 tensor/group/block/channel CUDA kernels with a CPU oracle.

Four independent binary variants, each exercising the original, unchanged
device kernels at four shapes. The C++ test compares quantized INT8 values
and dequantized FP32 output to a separately implemented host mapping.

From repo root:
    python3 7_quant/gb10/test_granularity.py
    python3 7_quant/gb10/test_granularity.py --case blockwise
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

CASES = {
    "tensorwise": "GB10_CASE_TENSOR",
    "groupwise": "GB10_CASE_GROUP",
    "blockwise": "GB10_CASE_BLOCK",
    "channelwise": "GB10_CASE_CHANNEL",
}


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
    target_dir = folder / "bin"
    target_dir.mkdir(parents=True, exist_ok=True)
    names = tuple(CASES) if args.case == "all" else (args.case,)

    for name in names:
        target = target_dir / f"quant_cpu_oracle_{name}"
        command = [
            nvcc, "-O2", f"-arch={args.arch}", "-std=c++17",
            f"-D{CASES[name]}", str(folder / "test_granularity.cu"),
            "-o", str(target),
        ]
        print(f"Building {name} original scale-granularity oracle...", flush=True)
        subprocess.run(command, cwd=folder, check=True)
        print(f"Comparing {name} GPU values with independent CPU oracle...",
              flush=True)
        subprocess.run([str(target)], cwd=folder, check=True)

    print(
        f"Chapter 9 scale granularity: {4 * len(names)}/{4 * len(names)} "
        "independent CPU-oracle shape checks passed", flush=True
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
