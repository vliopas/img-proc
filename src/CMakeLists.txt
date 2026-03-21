set(IMGPROC_SOURCES
  core/image.c
  io/io.c
  algorithms/grayscale.c
  algorithms/gaussian_blur.c
  algorithms/sobel_edge.c
  algorithms/morphology_internal.c
  algorithms/morphology_composition.c
  algorithms/erosion.c
  algorithms/dilation.c
  algorithms/histogram_equalization.c
  utils/timer.c
)

set(IMGPROC_SIMD_X86 FALSE)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|X86_64|amd64|AMD64|i[3-6]86)$")
  set(IMGPROC_SIMD_X86 TRUE)
endif()

if(IMGPROC_ENABLE_SIMD AND IMGPROC_SIMD_X86)
  list(APPEND IMGPROC_SOURCES
    simd/grayscale_sse2.c
    simd/grayscale_avx2.c
    simd/gaussian_blur_sse2.c
    simd/gaussian_blur_avx2.c
    simd/morphology_sse2.c
    simd/morphology_avx2.c
    simd/sobel_edge_sse2.c
    simd/sobel_edge_avx2.c
  )
endif()

add_library(imgproc STATIC ${IMGPROC_SOURCES})

if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
  target_link_libraries(imgproc PUBLIC m)
endif()

target_include_directories(imgproc
  PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)

if(IMGPROC_ENABLE_SIMD AND IMGPROC_SIMD_X86)
  target_compile_definitions(imgproc PUBLIC IMGPROC_ENABLE_SIMD=1)
  if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    set_source_files_properties(simd/grayscale_sse2.c PROPERTIES COMPILE_OPTIONS "-msse2")
    set_source_files_properties(simd/grayscale_avx2.c PROPERTIES COMPILE_OPTIONS "-mavx2")
    set_source_files_properties(simd/gaussian_blur_sse2.c PROPERTIES COMPILE_OPTIONS "-msse2")
    set_source_files_properties(simd/gaussian_blur_avx2.c PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
    set_source_files_properties(simd/morphology_sse2.c PROPERTIES COMPILE_OPTIONS "-msse2")
    set_source_files_properties(simd/morphology_avx2.c PROPERTIES COMPILE_OPTIONS "-mavx2")
    set_source_files_properties(simd/sobel_edge_sse2.c PROPERTIES COMPILE_OPTIONS "-msse2")
    set_source_files_properties(simd/sobel_edge_avx2.c PROPERTIES COMPILE_OPTIONS "-mavx2")
  endif()
endif()

if(OpenMP_C_FOUND)
  target_link_libraries(imgproc PUBLIC OpenMP::OpenMP_C)
  target_compile_definitions(imgproc PUBLIC IMGPROC_ENABLE_OPENMP=1)
endif()
