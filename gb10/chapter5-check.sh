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
import torch

print("Python:", sys.version.split()[0])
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
