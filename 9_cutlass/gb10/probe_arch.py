#!/usr/bin/env python3
"""Compile and run the standalone SM121a feature-macro probe."""
import argparse
from pathlib import Path
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvcc", default="nvcc")
    args = parser.parse_args()
    compiler = shutil.which(args.nvcc)
    if compiler is None:
        parser.error(f"Cannot locate NVCC: {args.nvcc}")
    directory = Path(__file__).resolve().parent
    binary = directory / "build-79a" / "probe_arch"
    binary.parent.mkdir(parents=True, exist_ok=True)
    cmd = [compiler, "-O2", "-std=c++17", "-arch=sm_121a",
           str(directory / "probe_arch.cu"), "-o", str(binary)]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    print("+", binary, flush=True)
    subprocess.run([str(binary)], check=True)


if __name__ == "__main__":
    main()
