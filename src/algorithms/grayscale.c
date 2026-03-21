#include "imgproc/algorithms.h"
#include "imgproc/openmp.h"

#include <stddef.h>

#if defined(IMGPROC_ENABLE_SIMD)
int imgproc_grayscale_avx2(const imgproc_image *src, imgproc_image *dst);
int imgproc_grayscale_sse2(const imgproc_image *src, imgproc_image *dst);
#endif

int imgproc_grayscale(const imgproc_image *src, imgproc_image *dst, imgproc_context *ctx) {
  (void)ctx;
  if (!src || !dst || !src->data || !dst->data) {
    return -1;
  }
  if (src->width != dst->width || src->height != dst->height) {
    return -1;
  }
  if (dst->channels != 1) {
    return -1;
  }

#if defined(IMGPROC_ENABLE_SIMD) && (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
  if (__builtin_cpu_supports("avx2")) {
    return imgproc_grayscale_avx2(src, dst);
  }
  if (__builtin_cpu_supports("sse2")) {
    return imgproc_grayscale_sse2(src, dst);
  }
#endif

  if (src->channels == 1) {
    IMGPROC_OMP_PARALLEL_FOR
    for (int y = 0; y < src->height; ++y) {
      const uint8_t *s = src->data + (size_t)y * src->stride;
      uint8_t *d = dst->data + (size_t)y * dst->stride;
      for (int x = 0; x < src->width; ++x) {
        d[x] = s[x];
      }
    }
    return 0;
  }

  if (src->channels != 3) {
    return -1;
  }

  IMGPROC_OMP_PARALLEL_FOR_STATIC
  for (int y = 0; y < src->height; ++y) {
    const uint8_t *s = src->data + (size_t)y * src->stride;
    uint8_t *d = dst->data + (size_t)y * dst->stride;

    for (int x = 0; x < src->width; ++x) {
      size_t idx = (size_t)x * 3U;
      int r = s[idx + 0];
      int g = s[idx + 1];
      int b = s[idx + 2];
      int gray = (77 * r + 150 * g + 29 * b) >> 8;
      d[x] = (uint8_t)gray;
    }
  }

  return 0;
}
