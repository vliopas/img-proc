cmake_minimum_required(VERSION 3.20)
project(imgproc VERSION 1.0.0 LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

option(IMGPROC_ENABLE_SIMD "Enable SIMD-specific code paths" ON)
option(IMGPROC_ENABLE_OPENMP "Enable OpenMP parallelization" ON)
option(IMGPROC_ENABLE_SANITIZERS "Enable ASan/UBSan for debug builds" OFF)

if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic -Wconversion)
endif()

if(IMGPROC_ENABLE_SANITIZERS AND CMAKE_BUILD_TYPE STREQUAL "Debug")
  if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-fsanitize=address,undefined)
    add_link_options(-fsanitize=address,undefined)
  endif()
endif()

if(IMGPROC_ENABLE_OPENMP)
  find_package(OpenMP)
endif()

enable_testing()

add_subdirectory(src)
add_subdirectory(apps)
add_subdirectory(tests)
add_subdirectory(benchmarks)
