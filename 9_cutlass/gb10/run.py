#!/usr/bin/env python3
"""Build/check NVIDIA CUTLASS example 79a (SM120/SM121 NVFP4) on DGX Spark.

This harness deliberately leaves the original book's SM90/SM100
examples intact. It builds upstream example 79a out of tree.
No PyTorch required; CMake/NVCC/CUTLASS are required.

Typical setup:
  git clone --depth 1 --branch v4.6.0 https://github.com/NVIDIA/cutlass.git ~/src/cutlass
  python3 9_cutlass/gb10/run.py --cutlass ~/src/cutlass

Use --compile-only for the first build checkpoint.
"""
import argparse
from pathlib import Path
import re
import signal
import shutil
import subprocess
import sys

TARGET = "79a_blackwell_geforce_nvfp4_bf16_gemm"
RELATIVE_BINARY = Path("examples/79_blackwell_geforce_gemm") / TARGET


def run(cmd, **kwargs):
    print("+", " ".join(map(str, cmd)), flush=True)
    return subprocess.run(list(map(str, cmd)), check=True, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutlass", type=Path, default=Path.home() / "src/cutlass",
                        help="Existing upstream CUTLASS checkout")
    parser.add_argument("--build-dir", type=Path, default=None)
    parser.add_argument("--arch", default="121a",
                        help="CUTLASS_NVCC_ARCHS target; 121a for DGX Spark")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--m", type=int, default=1024)
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--k", type=int, default=1024)
    parser.add_argument("--iterations", type=int, default=0,
                        help="0 checks correctness without profiling")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()
    if args.jobs <= 0 or min(args.m, args.n, args.k) <= 0 or args.iterations < 0:
        parser.error("jobs, m, n, k must be positive; iterations nonnegative")
    if args.arch != "121a":
        parser.error("CUTLASS example 79a requires the architecture-specific SM121 target; use --arch 121a")

    cutlass = args.cutlass.expanduser().resolve()
    if not (cutlass / "CMakeLists.txt").is_file() or not (
        cutlass / "examples/79_blackwell_geforce_gemm" /
        f"{TARGET}.cu"
    ).is_file():
        parser.error(
            f"CUTLASS checkout with example 79a not found at {cutlass}. "
            "Clone NVIDIA/cutlass v4.6.0 or specify --cutlass."
        )
    for tool in ("cmake", "nvcc"):
        if shutil.which(tool) is None:
            parser.error(f"Required tool not found in PATH: {tool}")

    # Keep build files out of the vendored CUTLASS tree and project source.
    build = (args.build_dir.expanduser() if args.build_dir else
             Path(__file__).resolve().parent / "build-79a").resolve()

    if not args.skip_build:
        run(["cmake", "-S", cutlass, "-B", build,
             f"-DCUTLASS_NVCC_ARCHS={args.arch}",
             f"-DCUTLASS_NVCC_ARCHS_ENABLED={args.arch}",
             f"-DCMAKE_CUDA_ARCHITECTURES={args.arch}",
             "-DCUTLASS_ENABLE_EXAMPLES=ON",
             "-DCUTLASS_ENABLE_TESTS=OFF",
             "-DCUTLASS_ENABLE_TOOLS=ON",
             "-DCUTLASS_ENABLE_LIBRARY=OFF",
             "-DCMAKE_BUILD_TYPE=Release"])
        # CUTLASS v4.6.0 registers example 79a only for 120a, 120f,
        # or 121a. Fail with an actionable diagnostic if it is filtered.
        help_result = subprocess.run(
            ["cmake", "--build", str(build), "--target", "help"],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True,
        )
        if TARGET not in help_result.stdout:
            raise RuntimeError(
                f"CUTLASS CMake did not register target {TARGET}. "
                f"Check CUTLASS_NVCC_ARCHS={args.arch}: upstream example "
                "79 CMakeLists.txt requires 120a, 120f or 121a. "
                "A clean reconfigure with --arch 121a is required."
            )
        # CUTLASS caches CUTLASS_NVCC_ARCHS_ENABLED separately.
        # Reconfiguring an old build from 121 to 121a without overriding
        # this cache silently preserves plain SM121 device code.
        cache = build / "CMakeCache.txt"
        cache_text = cache.read_text() if cache.is_file() else ""
        if f"CUTLASS_NVCC_ARCHS_ENABLED:STRING={args.arch}" not in cache_text:
            raise RuntimeError(
                "CUTLASS effective architecture cache is not 121a. "
                "Check CUTLASS_NVCC_ARCHS_ENABLED in CMakeCache.txt."
            )
        flags_file = (build / "examples/79_blackwell_geforce_gemm" /
                      "CMakeFiles" / f"{TARGET}.dir" / "flags.make")
        if flags_file.is_file():
            flags = flags_file.read_text()
            if "sm_121a" not in flags:
                raise RuntimeError(
                    "Generated CUTLASS 79a device flags do NOT contain "
                    "sm_121a (likely stale cache/architecture override). "
                    f"Inspect {flags_file}. Refusing a misleading build."
                )
            print("Validated generated CUTLASS 79a target: sm_121a",
                  flush=True)
        run(["cmake", "--build", build, "--target", TARGET,
             "--parallel", args.jobs])

    candidates = [
        build / RELATIVE_BINARY,
        build / "examples" / TARGET,
    ]
    binary = next((p for p in candidates if p.is_file()), None)
    if binary is None:
        parser.error(
            f"Compiled example {TARGET} was not found. "
            f"Searched: {', '.join(map(str, candidates))}"
        )
    if args.compile_only:
        print(f"BUILD PASS (source-level only, no GPU execution): {binary}", flush=True)
        return 0

    # Upstream source returns exit code 0 on some unsupported devices/toolkits;
    # reject those informational no-op paths explicitly.
    command = [str(binary), f"--m={args.m}", f"--n={args.n}",
               f"--k={args.k}", f"--iterations={args.iterations}"]
    print("+", " ".join(command), flush=True)
    # Capture the verification marker but ALWAYS show output before evaluating
    # the return code. check=True raised first and suppressed diagnostics.
    result = subprocess.run(command, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    output = result.stdout or ""
    if output:
        print(output, end="" if output.endswith("\n") else "\n", flush=True)
    if result.returncode != 0:
        if result.returncode < 0:
            signum = -result.returncode
            try:
                name = signal.Signals(signum).name
            except ValueError:
                name = str(signum)
            raise RuntimeError(
                f"CUTLASS 79a was terminated by {name} ({signum}); "
                "see original program output above. This is NOT a "
                "GPU correctness pass. Reproduce with the raw binary "
                "to inspect messages or use gdb for a backtrace."
            )
        raise RuntimeError(
            f"CUTLASS 79a exited with status {result.returncode}; "
            "see original program output above. This is NOT a "
            "GPU correctness pass."
        )
    if re.search(r"\bDisposition:\s*Passed\b", output, re.I) is None:
        raise RuntimeError(
            "No explicit 'Disposition: Passed' verification marker in "
            "CUTLASS output; zero exit code alone is not a pass"
        )
    if re.search(r"\bDisposition:\s*Failed\b", output, re.I):
        raise RuntimeError("CUTLASS example reported failed verification")
    print(f"GB10 CUTLASS 79a NVFP4/BF16: correctness PASS "
          f"M={args.m} N={args.n} K={args.k}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (subprocess.CalledProcessError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
