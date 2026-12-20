#!/usr/bin/env python3
"""Build and smoke-run original Chapter 9 CUDA quantization examples on GB10.

No original source files are edited. A successful smoke test means the program
compiled, exited cleanly and did not report known CUDA/runtime errors; it is
NOT an independent quantization numerical-correctness result.

Examples:
  python 7_quant/gb10/run.py
  python 7_quant/gb10/run.py --example fp32_int4
  python 7_quant/gb10/run.py --all
  python 7_quant/gb10/run.py --all --compile-only
"""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

# The source is intentionally preserved. This list is the ten standalone
# programs actually present in 7_quant/, including awq.cu, which the
# original chapter README's nine-example list omits.
PROGRAMS = (
    "fp32_int8",
    "fp32_int4",
    "dynamic_static",
    "int8_uint8",
    "calibrator",
    "tensorwise",
    "groupwise",
    "blockwise",
    "channelwise",
    "awq",
)

CUDA_ERROR = re.compile(
    r"(?im)(?:^|\n)\s*(?:CUDA error\b|CUDA ERROR\b|"
    r"an illegal memory access|unspecified launch failure|"
    r"invalid device function|device-side assert triggered|"
    r"Error: Something is still wrong)"
)
NONFINITE = re.compile(
    r"(?im)\b(?:nan|[-+]?inf(?:inity)?)\b"
)


def run_command(argv, *, cwd, timeout, env=None):
    started = time.monotonic()
    try:
        completed = subprocess.run(
            argv, cwd=cwd, env=env, text=True, errors="replace",
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            timeout=timeout, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or b""
        if isinstance(output, bytes):
            output = output.decode("utf-8", "replace")
        raise RuntimeError(
            f"timeout after {timeout} seconds\n{output}"
        ) from exc
    return completed.returncode, completed.stdout, time.monotonic() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selections = parser.add_mutually_exclusive_group()
    selections.add_argument("--all", action="store_true",
                            help="compile/run all ten original programs")
    selections.add_argument("--example", choices=PROGRAMS,
                            help="compile/run one named original program")
    parser.add_argument("--compile-only", action="store_true",
                        help="compile without executing any program")
    parser.add_argument("--arch", default="sm_121",
                        help="NVCC architecture target (default: sm_121)")
    parser.add_argument("--nvcc", default="nvcc", help="NVCC executable")
    parser.add_argument("--timeout", type=int, default=120,
                        help="maximum seconds per compilation or execution")
    parser.add_argument("--verbose", action="store_true",
                        help="print complete compilation output too")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")

    nvcc = shutil.which(args.nvcc)
    if not nvcc:
        parser.error(f"nvcc not found: {args.nvcc}; check CUDA PATH")
    root = Path(__file__).resolve().parent.parent
    build_dir = root / "gb10" / "bin"
    build_dir.mkdir(parents=True, exist_ok=True)

    examples = (PROGRAMS if args.all else (args.example,) if args.example
                else PROGRAMS[:2])
    print("Chapter 9 / GB10 original-source smoke runner", flush=True)
    print(f"NVCC: {nvcc}, target: {args.arch}", flush=True)
    print(f"Examples: {', '.join(examples)}", flush=True)
    print("Scope: compile and runtime smoke test only; no independent numerical oracle.",
          flush=True)

    results = []
    for name in examples:
        source = root / f"{name}.cu"
        target = build_dir / name
        command = [
            nvcc, "-O2", f"-arch={args.arch}", "-std=c++17",
            str(source), "-o", str(target),
        ]
        print(f"\n=== {name}: build ===", flush=True)
        try:
            status, output, duration = run_command(
                command, cwd=root, timeout=args.timeout
            )
            if args.verbose or status:
                if output.strip():
                    print(output.rstrip(), flush=True)
            if status:
                raise RuntimeError(f"nvcc exit code {status}")
            print(f"BUILD PASS {name} ({duration:.2f} s)", flush=True)

            if args.compile_only:
                results.append((name, "BUILD PASS"))
                continue

            print(f"=== {name}: run ===", flush=True)
            status, output, duration = run_command(
                [str(target)], cwd=root, timeout=args.timeout
            )
            if output.strip():
                print(output.rstrip(), flush=True)
            if status:
                raise RuntimeError(f"process exit code {status}")
            if CUDA_ERROR.search(output):
                raise RuntimeError(
                    "program printed CUDA/runtime/semantic error text"
                )
            if NONFINITE.search(output):
                raise RuntimeError(
                    "program printed NaN or Inf; inspect numerical behavior"
                )
            print(f"SMOKE PASS {name} ({duration:.3f} s)", flush=True)
            results.append((name, "SMOKE PASS"))
        except (RuntimeError, OSError) as exc:
            print(f"FAIL {name}: {exc}", flush=True)
            results.append((name, "FAIL"))

    passed = sum(status != "FAIL" for _, status in results)
    print("\n" + "=" * 58)
    for name, result in results:
        print(f"{name:<20} {result}")
    print(f"Chapter 9 GB10: {passed}/{len(results)} "
          f"{'build' if args.compile_only else 'runtime smoke'} checks passed",
          flush=True)
    print(
        "These checks are NOT proof of quantization accuracy: "
        "the chapter programs calculate their own approximate error metrics.",
        flush=True,
    )
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
