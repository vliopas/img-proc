#ifdef IMGPROC_ENABLE_OPENMP
  #include <omp.h>
  #define IMGPROC_OMP_PRAGMA(x) _Pragma(#x)
  #define IMGPROC_OMP_PARALLEL_FOR IMGPROC_OMP_PRAGMA(omp parallel for)
  #define IMGPROC_OMP_PARALLEL_FOR_STATIC IMGPROC_OMP_PRAGMA(omp parallel for schedule(static))
#else
  #define IMGPROC_OMP_PARALLEL_FOR
  #define IMGPROC_OMP_PARALLEL_FOR_STATIC
#endif
