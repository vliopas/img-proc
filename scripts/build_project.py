#!/usr/bin/env python3
"""Cross-platform project build helper.

Default behavior:
- configure with CMake
- build
- run tests

This script is intended to be runnable directly, from shell wrappers, or by
Windows double-click via the .bat wrapper.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str], cwd: Path, env: dict[str, str] | None = None) -> None:
    printable = " ".join(cmd)
    print(f"[run] {printable}")
    completed = subprocess.run(cmd, cwd=str(cwd), env=env)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Configure, build, and optionally test imgProcess.")
    parser.add_argument("--build-dir", default="build-local", help="Build directory name (default: build-local)")
    parser.add_argument("--build-type", default="Release", help="CMake build type (default: Release)")
    parser.add_argument("--simd", choices=["ON", "OFF"], default="ON", help="Enable SIMD (default: ON)")
    parser.add_argument("--run-tests", action="store_true", default=True, help="Run ctest after build (default: enabled)")
    parser.add_argument("--no-tests", dest="run_tests", action="store_false", help="Skip ctest")
    parser.add_argument("--clean", action="store_true", help="Delete build directory before configure")
    parser.add_argument("--generator", default="", help="Optional CMake generator")
    parser.add_argument("--cc", default="", help="Optional C compiler executable, for example gcc or clang")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    build_dir = repo_root / args.build_dir

    if args.clean and build_dir.exists():
        print(f"[info] removing build directory: {build_dir}")
        shutil.rmtree(build_dir)

    env = os.environ.copy()
    if args.cc:
        env["CC"] = args.cc

    configure_cmd = [
        "cmake",
        "-S",
        str(repo_root),
        "-B",
        str(build_dir),
        f"-DCMAKE_BUILD_TYPE={args.build_type}",
        f"-DIMGPROC_ENABLE_SIMD={args.simd}",
    ]
    if args.generator:
        configure_cmd.extend(["-G", args.generator])

    build_cmd = ["cmake", "--build", str(build_dir), "--parallel"]
    test_cmd = ["ctest", "--test-dir", str(build_dir), "--output-on-failure"]

    run(configure_cmd, cwd=repo_root, env=env)
    run(build_cmd, cwd=repo_root, env=env)
    if args.run_tests:
        run(test_cmd, cwd=repo_root, env=env)

    print("[done] configure/build/test completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
