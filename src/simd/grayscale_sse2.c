#include "imgproc/algorithms.h"
#include "imgproc/openmp.h"

#include <emmintrin.h>
#include <stddef.h>
#include <stdint.h>

int imgproc_grayscale_sse2(const imgproc_image *src, imgproc_image *dst) {
  if (!src || !dst || !src->data || !dst->data) {
    return -1;
  }
  if (src->width != dst->width || src->height != dst->height) {
    return -1;
  }
  if (dst->channels != 1) {
    return -1;
  }

  if(src->channels == 1)
  {
    const int limit = src->width - (src->width % 16);
    
    IMGPROC_OMP_PARALLEL_FOR_STATIC
    for(int y = 0; y < src->height; ++y)
    {
      const uint8_t *restrict s = src->data + (size_t)y * src->stride;
      uint8_t *restrict d = dst->data + (size_t)y * dst->stride;

      // process in 16-byte chunks using SSE2
      for (int x = 0; x < limit; x += 16) {
        __m128i pixels = _mm_loadu_si128((const __m128i *)(s + x));
        _mm_storeu_si128((__m128i *)(d + x), pixels);
      }

      // Tail loop for remaining pixels (if any)
      for (int x = limit; x < src->width; ++x) {
        d[x] = s[x];
      }
    }
    return 0;
  }

  if (src->channels == 3) {

    const __m128i wr = _mm_set1_epi16(77);
    const __m128i wg = _mm_set1_epi16(150);
    const __m128i wb = _mm_set1_epi16(29);
    const int limit = src->width - (src->width % 8);

    IMGPROC_OMP_PARALLEL_FOR_STATIC
    for(int y = 0; y < src->height; ++y)
    {
      const uint8_t *restrict s = src->data + (size_t)y * src->stride;
      uint8_t *restrict d = dst->data + (size_t)y * dst->stride;

      int x = 0;
      for (; x < limit; x += 8) {
        const uint8_t *p = s + (size_t)x * 3U;

        uint16_t rbuf[8];
        uint16_t gbuf[8];
        uint16_t bbuf[8];

        for (int i = 0; i < 8; ++i) {
          size_t idx = (size_t)i * 3U;
          rbuf[i] = p[idx + 0];
          gbuf[i] = p[idx + 1];
          bbuf[i] = p[idx + 2];
        }

        __m128i r = _mm_loadu_si128((const __m128i *)rbuf);
        __m128i g = _mm_loadu_si128((const __m128i *)gbuf);
        __m128i b = _mm_loadu_si128((const __m128i *)bbuf);

        __m128i gray16 = _mm_srli_epi16(
          _mm_add_epi16(
            _mm_add_epi16(_mm_mullo_epi16(r, wr), _mm_mullo_epi16(g, wg)),
            _mm_mullo_epi16(b, wb)
          ),
          8
        );

        __m128i gray8 = _mm_packus_epi16(gray16, _mm_setzero_si128());
        _mm_storel_epi64((__m128i *)(d + x), gray8);
      }

      // Tail loop for remaining pixels (if any)
      for (; x < src->width; ++x) {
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

  return -1;
}
