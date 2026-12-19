#!/usr/bin/env bash
# Inspect prerequisites without modifying an existing CUDA-enabled PyTorch.
set -euo pipefail

printf '%s\n' '=== Chapter 5 / GB10 prerequisites ==='
command -v nvcc
nvcc --version | tail -n 4
python - <<'PY'
import os
import sys
import importlib.util
from pathlib import Path
import sysconfig
import torch

print("Python:", sys.version.split()[0])
include_dir = sysconfig.get_path("include")
python_h = Path(include_dir) / "Python.h"
print("Python development headers:", str(python_h), "found" if python_h.is_file() else "MISSING")
if not python_h.is_file():
    raise SystemExit(
        "ERROR: Missing Python.h for Python "
        + f"{sys.version_info.major}.{sys.version_info.minor}. "
        + f"On Ubuntu run: sudo apt install python{sys.version_info.major}.{sys.version_info.minor}-dev"
    )
print("PyTorch:", torch.__version__)
print("PyTorch CUDA:", torch.version.cuda)
print("PyTorch built architectures:", torch.cuda.get_arch_list())
print("CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("ERROR: CUDA is unavailable in this PyTorch environment")
p = torch.cuda.get_device_properties(0)
print("GPU:", p.name)
print("Compute capability:", f"{p.major}.{p.minor}")
if (p.major, p.minor) != (12, 1):
    raise SystemExit("ERROR: expected NVIDIA GB10 / sm_121")
for package in ("setuptools", "wheel", "ninja", "requests"):
    print(f"{package}: {'installed' if importlib.util.find_spec(package) else 'MISSING'}")
from torch.utils.cpp_extension import CUDA_HOME
print("CUDA_HOME:", CUDA_HOME or "NOT FOUND")
if not CUDA_HOME:
    raise SystemExit("ERROR: PyTorch cannot find CUDA toolkit")
print("TORCH_CUDA_ARCH_LIST:", os.environ.get("TORCH_CUDA_ARCH_LIST", "(not set)"))
print("MAX_JOBS:", os.environ.get("MAX_JOBS", "(not set)"))
PY
