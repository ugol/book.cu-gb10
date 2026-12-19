#!/usr/bin/env bash
# Chapter 6 on DGX Spark: run operation-level correctness + benchmark scripts.
# Usage: bash gb10/chapter6-run.sh gemv
#        bash gb10/chapter6-run.sh layernorm softmax topK
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.1}"
export MAX_JOBS="${MAX_JOBS:-2}"

if (( $# == 0 )); then
  printf 'Usage: %s gemv [layernorm] [softmax] [topK]\n' "$0" >&2
  exit 2
fi

python - <<'PY'
import torch
from torch.utils.cpp_extension import CUDA_HOME
assert torch.cuda.is_available(), "CUDA unavailable"
p = torch.cuda.get_device_properties(0)
assert (p.major, p.minor) == (12, 1), f"Expected GB10 SM121, got {p.major}.{p.minor}"
assert CUDA_HOME, "CUDA_HOME missing"
import matplotlib
print(f"GPU: {p.name}; PyTorch: {torch.__version__}; CUDA toolkit: {CUDA_HOME}")
PY

for op in "$@"; do
  case "$op" in
    gemv|layernorm|softmax|topK) ;;
    *) printf 'Unsupported operation: %s\n' "$op" >&2; exit 2 ;;
  esac
  printf '\n=== Chapter 6: %s ===\n' "$op"
  (cd "$root/4_optim/$op" && python main.py)
done
