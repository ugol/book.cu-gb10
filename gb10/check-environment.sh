#!/usr/bin/env bash
set -euo pipefail

printf '%s\n' '=== GB10 environment ==='
uname -m
uname -sr
printf '\n%s\n' '--- NVIDIA driver ---'
if command -v nvidia-smi >/dev/null; then nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader; else echo 'nvidia-smi unavailable'; fi
printf '\n%s\n' '--- CUDA toolkit ---'
if command -v nvcc >/dev/null; then
  nvcc --version
  if nvcc --list-gpu-code 2>/dev/null | grep -qw sm_121; then
    echo 'nvcc advertises sm_121'
  else
    echo 'WARNING: sm_121 not advertised by this nvcc; check toolkit version'
  fi
else
  echo 'nvcc unavailable'
fi
printf '\n%s\n' '--- Optional tools ---'
for p in python3 uv ncu nsys cmake mpicc; do command -v "$p" || true; done
printf '\n%s\n' '--- Memory ---'
free -h || true
printf '\n%s\n' '--- Python/CUDA ---'
python3 - <<'PY'
try:
    import torch
    print('PyTorch:', torch.__version__)
    print('CUDA build:', torch.version.cuda)
    print('CUDA available:', torch.cuda.is_available())
    if torch.cuda.is_available():
        print('GPU:', torch.cuda.get_device_name(0))
        print('capability:', torch.cuda.get_device_capability(0))
except ImportError:
    print('PyTorch not installed (only required for Python examples)')
PY
