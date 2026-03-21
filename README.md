# imgProcess: SIMD Image Processing Library in C

Image processing library in pure C featuring scalar reference implementations, SIMD acceleration, multithreading, and workspace-based memory management.

## Table of Contents

- [Current Status](#current-status)
- [Memory Management](#memory-management)
- [Build](#build)
  - [Prerequisites](#prerequisites)
  - [Raw CMake build](#raw-cmake-build)
  - [Optional build modes](#optional-build-modes)
  - [Convenience scripts](#convenience-scripts)
- [Run](#run)
- [CLI Reference](#cli-reference)
- [Test](#test)
- [CI](#ci)
- [Benchmark](#benchmark)
- [Project Structure](#project-structure)

## Current Status
- Core image-processing pipeline implemented
- PNM and common image I/O via stb_image/stb_image_write
- image container and memory lifecycle
- scalar grayscale
- scalar Gaussian blur
- scalar Sobel edge detection
- histogram equalization
- morphology operations available through CLI
- SIMD acceleration for grayscale, Gaussian blur, Sobel, and default 3x3 morphology on x86 (SSE2 and AVX2)
- unit test target- approximate progress: 85% complete
- benchmark target

## Memory Management

Processing functions may use caller-supplied workspace memory through `imgproc_context`.

When a workspace is provided, supported algorithms use it for temporary storage. The optional `--strict-workspace` mode disables heap fallbacks and causes operations to fail with `IMGPROC_ERR_WORKSPACE_TOO_SMALL` when insufficient workspace is available.

Workspace support is currently implemented for:

- Morphological operations
- Sobel filtering
- Grayscale conversion
- Histogram equalization
- Scalar Gaussian blur

Workspace requirements can be queried with:

- `imgproc_morphology_workspace_required(...)`
- `imgproc_sobel_workspace_required(...)`

Optimized SIMD Gaussian blur paths are not yet fully workspace-backed.

## Build

### Prerequisites

Before building, install the following tools:

- `cmake` 3.20 or newer
- a C compiler such as `gcc` or `clang`
- `make` or another generator supported by CMake
- Python 3 if you want to use the convenience scripts

On Linux, install the same packages used by your distribution. On Windows, install `cmake` and a compiler toolchain such as Visual Studio, MinGW, or WSL.

### Raw CMake build

**If you prefer not to type CMake commands, use the convenience scripts described in the [Convenience scripts](#convenience-scripts) section below.**

The standard build flow is:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

This creates an out-of-source build directory at `build/` and compiles the project there.

Note: build directories such as `build/`, `build-local/`, `build-ci-gcc-ON/`, `build-ci-gcc-OFF/`, `build-asan/`, and `build-nosimd/` are generated artifacts and are ignored by `.gitignore`.

Common build folders:

- `build/` — primary default CMake build output.
- `build-local/` — helper script `build_project.sh` may use this for local quick builds.
- `build-ci-gcc-ON/` / `build-ci-gcc-OFF/` — local CI matrix legs for gcc with SIMD enabled/disabled.
- `build-asan/` — AddressSanitizer build output.
- `build-nosimd/` — a build without SIMD enabled.

If you want to run tests after building:

```bash
ctest --test-dir build --output-on-failure
```

If the build directory already exists and you want to start fresh:

```bash
rm -rf build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

On Windows with MinGW or a similar toolchain, use:

```bat
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

If using Visual Studio, replace the generator with the appropriate one for your installed version.

### Optional build modes

- Disable SIMD for a scalar-only build:

```bash
./build_project.sh --simd OFF
```

- Use a different build directory:

```bash
./build_project.sh --build-dir build-local
```

- Skip tests if you only want to compile:

```bash
./build_project.sh --no-tests
```

- Force a clean configure/build:

```bash
./build_project.sh --clean
```

### Convenience scripts

The repo includes helper scripts for quick build and local CI workflows.

#### Single-build helper

- Linux/macOS:

```bash
./build_project.sh
```

- Windows (cmd or double-click):

```bat
build_project.bat
```

This helper:

- configures with CMake
- builds the project
- runs `ctest` by default

Example options:

```bash
./build_project.sh --clean --build-dir build-local --simd ON
./build_project.sh --build-dir build-fast --no-tests
./build_project.sh --cc gcc --simd OFF
```

#### Local CI matrix helper

The local CI helper runs multiple build/test legs to simulate the CI matrix.

- Canonical command:

```bash
python scripts/local_ci.py
```

- Linux/macOS shortcut:

```bash
./run_ci.sh
```

- Windows shortcut:

```bat
run_ci.bat
```

Wrapper aliases:

- Linux/macOS:

```bash
./scripts/local_ci.sh
```

- Windows (cmd):

```bat
scripts\local_ci.bat
```

- Windows (PowerShell):

```powershell
powershell -ExecutionPolicy Bypass -File scripts/local_ci.ps1
```

The local CI helper builds and tests the repo for available compilers and both SIMD ON/OFF modes.

## Run
```bash
./build/apps/imgproc_cli --help
./build/apps/imgproc_cli input.ppm output.pgm grayscale
./build/apps/imgproc_cli input.ppm output.pgm sobel
./build/apps/imgproc_cli input.pgm output.pgm gaussian_blur 5 1.2
./build/apps/imgproc_cli input.ppm output.ppm histogram
./build/apps/imgproc_cli input.ppm output.ppm histogram_equalization
./build/apps/imgproc_cli input.ppm output.ppm erosion
./build/apps/imgproc_cli input.ppm output.ppm dilation
./build/apps/imgproc_cli input.ppm output.ppm opening
./build/apps/imgproc_cli input.ppm output.ppm closing
```

Use `./build/apps/imgproc_cli --help` or `./build/apps/imgproc_cli -h` to show command usage and available options.

## CLI Reference

### Help
- `./build/apps/imgproc_cli --help`
- `./build/apps/imgproc_cli -h`

Prints command usage, supported input/output formats, and available operations.

### Supported formats
- Input: `PNG`, `JPEG`, `BMP`, `TGA`, `PNM`
- Output: `PNG`, `JPG`/`JPEG`, `BMP`, `TGA`, `PNM`

### Operations
- `grayscale`
  - Converts input to 1-channel grayscale.
  - Best saved as `output.pgm` or `output.png`.

- `sobel`
  - Computes edge magnitude from the source image.
  - Produces a 1-channel output.

- `gaussian_blur [<kernel_size> <sigma> | --kernel <k> --sigma <s>]`
  - Applies a Gaussian blur.
  - Preserves the input channel count.
  - `kernel_size` should be a positive odd integer.
  - `sigma` controls blur strength.

- `histogram` / `histogram_equalization`
  - Enhances contrast by equalizing the histogram.
  - Preserves color ratios for RGB inputs.

- `erosion`, `dilation`, `opening`, `closing`
  - Morphological operations on binary or color images.
  - Default structuring element is a centered 3x3 square.
  - Optional arguments:
    - `--element square|cross|disk`
    - `--width <w>`
    - `--height <h>`
    - `--anchor-x <ax>`
    - `--anchor-y <ay>`

- `--strict-workspace`
  - When passed to the CLI, operations use a fixed workspace buffer and fail with `IMGPROC_ERR_WORKSPACE_TOO_SMALL` instead of allocating heap memory.
  - This is useful for memory-constrained or embedded-style validation.

### Examples
```bash
./build/apps/imgproc_cli samples/src.jpeg samples/blurred.jpg gaussian_blur 9 2.0
./build/apps/imgproc_cli samples/src.jpeg samples/sobel_edge.jpg sobel
./build/apps/imgproc_cli samples/src.jpeg samples/hist_eq.jpg histogram_equalization
```

## Visual examples

The repo includes `samples/src.jpeg` as a source image.

**Before**

![Original](samples/src.jpeg)

**After**

| Operation | Result |
| --- | --- |
| Gaussian blur | ![Gaussian blur](samples/blurred.jpg) |
| Sobel edge detection | ![Sobel edge detection](samples/sobel_edge.jpg) |
| Histogram equalization | ![Histogram equalization](samples/hist_eq.jpg) |

Run:
```bash
./build/apps/imgproc_cli samples/src.jpeg samples/blurred.jpg gaussian_blur 9 2.0
./build/apps/imgproc_cli samples/src.jpeg samples/sobel_edge.jpg sobel
./build/apps/imgproc_cli samples/src.jpeg samples/hist_eq.jpg histogram_equalization
```

If you want to show multiple effects from the same source image, it is usually best to display the original once and then show each result separately. That keeps the README readable without repeating the before image too often.

Notes:
- `grayscale` writes a 1-channel PGM output.
- `sobel` writes a 1-channel edge-magnitude PGM output.
- `gaussian_blur` preserves the input channel count and expects `kernel_size` to be a positive odd integer and `sigma` to be positive.
- `histogram` (alias: `histogram_equalization`) preserves channel count. On RGB input it equalizes luminance while preserving color ratios.
- `erosion`, `dilation`, `opening`, and `closing` use the default centered 3x3 structuring element and accept 1-channel or 3-channel binary images.
- The SIMD morphology fast path currently targets the default centered 3x3 case on 1-channel images; custom structuring elements and 3-channel morphology remain scalar.
- Image loading now uses `stb_image` and accepts formats such as PNG/JPEG/BMP/TGA/PNM.
- 2-channel and 4-channel inputs are safely converted to supported internal formats (GA->G and RGBA->RGB, alpha discarded).
- Extension-based output support via `stb_image_write` (`.png`, `.jpg`/`.jpeg`, `.bmp`, `.tga`).
- If no recognized extension is used, save falls back to binary PNM output (PGM/PPM).

## Test
```bash
ctest --test-dir build --output-on-failure
```

Golden-image regression fixtures are located in `tests/golden`.

Run only golden regression checks:
```bash
ctest --test-dir build -R imgproc_golden_tests --output-on-failure
```

## CI

GitHub Actions workflow is configured at `.github/workflows/ci.yml`.

The CI matrix runs:
- compilers: `gcc` and `clang`
- SIMD modes: `IMGPROC_ENABLE_SIMD=ON` and `IMGPROC_ENABLE_SIMD=OFF`
- checks: configure, build, and `ctest --output-on-failure`

## Benchmark
Representative release-build timings on 1920x1080 inputs:

| Benchmark | Iterations | Avg ms |
| --- | ---: | ---: |
| grayscale | 100 | 3.038 |
| gaussian_blur (k=5, sigma=1.2) | 25 | 13.912 |
| sobel | 50 | 2.641 |
| erosion_3x3 | 100 | 0.342 |
| dilation_3x3 | 100 | 0.624 |
| opening_3x3 | 100 | 1.217 |
| closing_3x3 | 100 | 0.889 |
| histogram_equalization | 100 | 2.014 |

Benchmark environment:

- CPU: Intel(R) Core(TM) i7-8700K CPU @ 3.70GHz
- Topology: 6 physical cores / 12 logical CPUs (SMT on)
- ISA support: SSE2, AVX2
- OS/arch: Linux x86_64
- Build dir used for these measurements: `build-local`

Current optimized paths covered by these benchmarks are grayscale, Gaussian blur, Sobel, and the default 3x3 morphology fast path.

```bash
./build/benchmarks/bench_grayscale
./build/benchmarks/bench_gaussian_blur
./build/benchmarks/bench_sobel
./build/benchmarks/bench_erosion
./build/benchmarks/bench_dilation
./build/benchmarks/bench_opening
./build/benchmarks/bench_closing
./build/benchmarks/bench_histogram_equalization
```

## Performance Notes

**SIMD Acceleration Coverage:**
- `grayscale`: SSE2 and AVX2 fast paths for 1-channel and 3-channel inputs
- `gaussian_blur`: SSE2 and AVX2 fast paths for 1-channel inputs; 3-channel uses planar decomposition
- `sobel`: SSE2 and AVX2 fast paths for 1-channel inputs; 3-channel converts to grayscale first
- `erosion`, `dilation`, `opening`, `closing`: SSE2 and AVX2 fast paths for default centered 3x3 1-channel images; custom structuring elements and 3-channel morphology remain scalar

**Benchmark Methodology:**
- Build type: Release (-O3)
- Platform: x86-64 with SSE2 and AVX2 support enabled
- Runtime CPU detection: OpenMP and SIMD paths are selected at runtime via `__builtin_cpu_supports()`
- Each benchmark runs over 1920x1080 images with deterministic iteration counts
- Results reflect local warm-cache behavior on this machine.
- OpenMP is enabled in the build; effective thread count depends on the runtime environment.

**Profiling:**
To profile a specific operation with perf:
```bash
perf record -g ./build/benchmarks/bench_grayscale
perf report
```

To measure SIMD vs scalar performance, rebuild with SIMD disabled:
```bash
cmake -S . -B build-nsimd -DCMAKE_BUILD_TYPE=Release -DIMGPROC_ENABLE_SIMD=OFF
cmake --build build-nsimd -j
```

## Project Structure
- include/imgproc: public API
- src/core: image data structures and memory
- src/io: image I/O
- src/algorithms: scalar kernels
- src/simd: SIMD kernels (SSE2/AVX2)
- apps: CLI tools
- tests: unit tests
- benchmarks: microbenchmarks
- docs: architecture and roadmap
