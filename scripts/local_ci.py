#!/usr/bin/env python3
"""Cross-platform local CI matrix runner for imgProcess.

Runs configure/build/test for available compilers and SIMD modes.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str], cwd: Path, env: dict[str, str] | None = None) -> None:
    print(f"[run] {' '.join(cmd)}")
    completed = subprocess.run(cmd, cwd=str(cwd), env=env)
    if completed.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {completed.returncode}: {' '.join(cmd)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local CI matrix for imgProcess.")
    parser.add_argument(
        "--compilers",
        nargs="+",
        default=["gcc", "clang"],
        help="Compiler commands to test (default: gcc clang)",
    )
    parser.add_argument(
        "--simd",
        nargs="+",
        choices=["ON", "OFF"],
        default=["ON", "OFF"],
        help="SIMD modes to test (default: ON OFF)",
    )
    parser.add_argument(
        "--build-type",
        default="Release",
        help="CMake build type (default: Release)",
    )
    parser.add_argument(
        "--continue-on-failure",
        action="store_true",
        help="Continue remaining matrix legs after a failure",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    failures: list[str] = []

    for compiler in args.compilers:
        if shutil.which(compiler) is None:
            print(f"{compiler} not found; skipping {compiler} matrix legs")
            continue

        for simd in args.simd:
            leg = f"{compiler} SIMD={simd}"
            build_dir = repo_root / f"build-ci-{compiler}-{simd}"
            print(f"==> {leg}")

            env = os.environ.copy()
            env["CC"] = compiler

            try:
                run(
                    [
                        "cmake",
                        "-S",
                        str(repo_root),
                        "-B",
                        str(build_dir),
                        f"-DCMAKE_BUILD_TYPE={args.build_type}",
                        f"-DIMGPROC_ENABLE_SIMD={simd}",
                    ],
                    cwd=repo_root,
                    env=env,
                )
                run(["cmake", "--build", str(build_dir), "--parallel"], cwd=repo_root, env=env)
                run(["ctest", "--test-dir", str(build_dir), "--output-on-failure"], cwd=repo_root, env=env)
                print(f"PASS {leg}")
            except RuntimeError as exc:
                print(f"FAIL {leg}")
                print(str(exc))
                failures.append(leg)
                if not args.continue_on_failure:
                    print("Stopping on first failure.")
                    return 1

    if failures:
        print("Local CI matrix completed with failures:")
        for leg in failures:
            print(f"- {leg}")
        return 1

    print("Local CI matrix completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
