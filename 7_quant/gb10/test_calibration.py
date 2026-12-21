#!/usr/bin/env python3
"""Compare original calibration diagnostics and corrected GB10 GPU calibration."""
import argparse
from pathlib import Path
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", default="sm_121")
    parser.add_argument("--nvcc", default="nvcc")
    args = parser.parse_args()
    nvcc = shutil.which(args.nvcc)
    if not nvcc:
        parser.error(f"Cannot locate NVCC: {args.nvcc}")
    folder = Path(__file__).resolve().parent
    output = folder / "bin"
    output.mkdir(parents=True, exist_ok=True)
    target = output / "quant_calibration_oracle"
    print("Building original calibration diagnostic and corrected GB10 kernels...",
          flush=True)
    subprocess.run(
        [nvcc, "-O2", f"-arch={args.arch}", "-std=c++17",
         str(folder / "test_calibration.cu"), "-o", str(target)],
        cwd=folder, check=True,
    )
    print("Comparing corrected global min/max and actual abs p95 against CPU...",
          flush=True)
    subprocess.run([str(target)], cwd=folder, check=True)
    print("Chapter 9 calibration: 6/6 corrected GPU-vs-CPU shape checks passed",
          flush=True)


if __name__ == "__main__":
    main()
