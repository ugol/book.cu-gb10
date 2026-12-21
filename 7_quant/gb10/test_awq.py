#!/usr/bin/env python3
"""Build and validate original Chapter 9 AWQ and naive quantized GEMV on GB10."""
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
        parser.error(f"Cannot find {args.nvcc}")
    root = Path(__file__).resolve().parent
    target_dir = root / "bin"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / "quant_awq_cpu_oracle"
    print("Compiling original AWQ and naive kernels for CPU reference testing...",
          flush=True)
    subprocess.run(
        [nvcc, "-O2", f"-arch={args.arch}", "-std=c++17",
         str(root / "test_awq.cu"), "-o", str(target)],
        check=True, cwd=root
    )
    print("Running 5 CPU-reference shape checks...", flush=True)
    subprocess.run([str(target)], check=True, cwd=root)
    print("Chapter 9 AWQ oracle: 5/5 shapes passed", flush=True)


if __name__ == "__main__":
    main()
