"""GB10 Chapter 8: compile and validate the ORIGINAL Flash Attention sources.

This runner deliberately leaves ../kernels/naive.cu and ../kernels/fa.cu
unchanged. It does NOT assume that the original WMMA Flash Attention
implementation is correct or race-free on SM121.

From the repository root:
  python 6_flash/gb10/run.py --kernel naive --seq-len 32
  python 6_flash/gb10/run.py --kernel fa --seq-len 32
  python 6_flash/gb10/run.py --kernel all --seq-len 64 --batch-size 2 --heads 2

The timed API includes PyTorch allocations and FP32->FP16 conversions,
not just device kernel execution. Do not compare it to raw device-kernel
latencies from Chapter 7.
"""

import argparse
import math
import os
import statistics
from pathlib import Path

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.1")
os.environ.setdefault("MAX_JOBS", "2")

import torch
from torch.utils.cpp_extension import load


def reference_attention(q, k, v):
    """FP32 baseline materializing scores, with no causal mask/dropout."""
    scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(q.size(-1)))
    probs = torch.softmax(scores, dim=-1)
    return probs @ v


def build(name, cpp, cu, folder, verbose):
    return load(
        name=name,
        sources=[str(folder / "kernels" / cpp), str(folder / "kernels" / cu)],
        extra_cflags=["-std=c++20", "-O2"],
        extra_cuda_cflags=["-std=c++20", "-O3", "-lineinfo"],
        verbose=verbose,
    )


def measure(fn, q, k, v, warmup, iters, repeats):
    for _ in range(warmup):
        fn(q, k, v)
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn(q, k, v)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / iters)
    return statistics.median(samples), min(samples), max(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", choices=["all", "naive", "fa"], default="all")
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--heads", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--verbose-build", action="store_true")
    args = parser.parse_args()

    if args.seq_len < 16 or args.seq_len % 16:
        parser.error("--seq-len must be a positive multiple of 16 (>=16)")
    if args.head_dim < 16 or args.head_dim % 16:
        parser.error("--head-dim must be a positive multiple of 16 (>=16)")
    if min(args.batch_size, args.heads, args.warmup, args.iters, args.repeats) < 1:
        parser.error("batch/head and timing counts must be positive")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")

    device = torch.cuda.get_device_properties(0)
    print(f"GPU: {device.name}, SM{device.major}{device.minor}", flush=True)
    if (device.major, device.minor) != (12, 1):
        print("Warning: this is designed for GB10 SM121", flush=True)

    folder = Path(__file__).resolve().parent.parent
    torch.manual_seed(2026)
    shape = (args.batch_size, args.heads, args.seq_len, args.head_dim)
    q, k, v = [
        (torch.randn(shape, device="cuda", dtype=torch.float32) * 0.125).contiguous()
        for _ in range(3)
    ]
    reference = reference_attention(q, k, v)
    print(f"Shape B={shape[0]} H={shape[1]} N={shape[2]} D={shape[3]}", flush=True)

    configs = {
        "naive": ("chapter8_gb10_original_naive", "build_naive.cpp", "naive.cu",
                  1e-4, 1e-4),
        "fa": ("chapter8_gb10_original_fa", "build_fa.cpp", "fa.cu",
               5e-3, 5e-3),
    }
    names = list(configs) if args.kernel == "all" else [args.kernel]

    successes = 0
    for name in names:
        module, cpp, cu, atol, rtol = configs[name]
        print(f"Building original {name} kernel...", flush=True)
        ext = build(module, cpp, cu, folder, args.verbose_build)
        output = ext.forward(q, k, v)
        torch.cuda.synchronize()
        if output.shape != reference.shape or output.dtype != reference.dtype:
            raise RuntimeError(
                f"{name}: output shape/dtype mismatch: "
                f"got {output.shape}/{output.dtype}, "
                f"expected {reference.shape}/{reference.dtype}"
            )
        if not bool(torch.isfinite(output).all()):
            raise RuntimeError(f"{name}: nonfinite output")
        error = output - reference
        max_abs = error.abs().max().item()
        rmse = error.square().mean().sqrt().item()
        relative_rmse = rmse / reference.square().mean().sqrt().item()
        if not torch.allclose(output, reference, atol=atol, rtol=rtol):
            raise RuntimeError(
                f"{name}: FAIL FP32-reference check "
                f"(max_abs={max_abs:.7g}, RMSE={rmse:.7g}, "
                f"rel_RMSE={relative_rmse:.7g}; atol={atol}, rtol={rtol})"
            )
        successes += 1
        print(
            f"PASS {name} (original): max_abs={max_abs:.7g}, "
            f"RMSE={rmse:.7g}, rel_RMSE={relative_rmse:.7g}",
            flush=True,
        )
        med, lo, hi = measure(
            ext.forward, q, k, v, args.warmup, args.iters, args.repeats
        )
        print(
            f"{name}: end-to-end CUDA-event median={med:.5f} ms, "
            f"range=[{lo:.5f},{hi:.5f}] ms", flush=True
        )

    print(f"Chapter 8 GB10 originals: {successes}/{len(names)} numerical checks passed")
    print(
        "Timing includes the original C++ wrappers' allocations, kernel "
        "launches and any FP32/FP16 conversions; not a device-kernel-only benchmark.",
        flush=True,
    )


if __name__ == "__main__":
    main()
