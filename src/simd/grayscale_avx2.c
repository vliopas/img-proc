#include "imgproc/algorithms.h"
#include "imgproc/openmp.h"

#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>

int imgproc_grayscale_avx2(const imgproc_image *src, imgproc_image *dst) {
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
    const int limit = src->width - (src->width % 32);
    
    IMGPROC_OMP_PARALLEL_FOR_STATIC
    for(int y = 0; y < src->height; ++y)
    {
      const uint8_t *restrict s = src->data + (size_t)y * src->stride;
      uint8_t *restrict d = dst->data + (size_t)y * dst->stride;

      // process in 32-byte chunks using AVX2
      for (int x = 0; x < limit; x += 32) {
        __m256i pixels = _mm256_loadu_si256((const __m256i *)(s + x));
        _mm256_storeu_si256((__m256i *)(d + x), pixels);
      }

      // Tail loop for remaining pixels (if any)
      for (int x = limit; x < src->width; ++x) {
        d[x] = s[x];
      }
    }
    return 0;
  }

  if (src->channels == 3) {

    const __m256i wr = _mm256_set1_epi32(77);
    const __m256i wg = _mm256_set1_epi32(150);
    const __m256i wb = _mm256_set1_epi32(29);
    const int limit = src->width - (src->width % 8);
    
    const __m128i mask_r_head = _mm_setr_epi8(0, 3, 6, 9, 12, 15, (char)0x80, (char)0x80,
                                              (char)0x80, (char)0x80, (char)0x80, (char)0x80,
                                              (char)0x80, (char)0x80, (char)0x80, (char)0x80);
    const __m128i mask_r_tail = _mm_setr_epi8(2, 5, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80,
                                              (char)0x80, (char)0x80, (char)0x80, (char)0x80,
                                              (char)0x80, (char)0x80, (char)0x80, (char)0x80);
    const __m128i mask_g_head = _mm_setr_epi8(1, 4, 7, 10, 13, (char)0x80, (char)0x80, (char)0x80,
                                              (char)0x80, (char)0x80, (char)0x80, (char)0x80,
                                              (char)0x80, (char)0x80, (char)0x80, (char)0x80);
    const __m128i mask_g_tail = _mm_setr_epi8(0, 3, 6, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80,
                                              (char)0x80, (char)0x80, (char)0x80, (char)0x80,
                                              (char)0x80, (char)0x80, (char)0x80, (char)0x80);
    const __m128i mask_b_head = _mm_setr_epi8(2, 5, 8, 11, 14, (char)0x80, (char)0x80, (char)0x80,
                                              (char)0x80, (char)0x80, (char)0x80, (char)0x80,
                                              (char)0x80, (char)0x80, (char)0x80, (char)0x80);
    const __m128i mask_b_tail = _mm_setr_epi8(1, 4, 7, (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x80,
                                              (char)0x80, (char)0x80, (char)0x80, (char)0x80,
                                              (char)0x80, (char)0x80, (char)0x80, (char)0x80);

    IMGPROC_OMP_PARALLEL_FOR_STATIC
    for(int y = 0; y < src->height; ++y)
    {
      const uint8_t *restrict s = src->data + (size_t)y * src->stride;
      uint8_t *restrict d = dst->data + (size_t)y * dst->stride;

      int x = 0;
      for (; x < limit; x += 8) {
        const uint8_t *p = s + (size_t)x * 3U;

        // Load 24 bytes safely: [0..15] and [16..23]
        __m128i head = _mm_loadu_si128((const __m128i *)p);           // bytes 0..15
        __m128i tail = _mm_loadl_epi64((const __m128i *)(p + 16));    // bytes 16..23 in low 8
        
        // low 8 bytes now hold R0..R7 / G0..G7 / B0..B7
        __m128i r8 = _mm_or_si128(_mm_shuffle_epi8(head, mask_r_head), _mm_slli_si128(_mm_shuffle_epi8(tail, mask_r_tail), 6));
        __m128i g8 = _mm_or_si128(_mm_shuffle_epi8(head, mask_g_head), _mm_slli_si128(_mm_shuffle_epi8(tail, mask_g_tail), 5));
        __m128i b8 = _mm_or_si128(_mm_shuffle_epi8(head, mask_b_head), _mm_slli_si128(_mm_shuffle_epi8(tail, mask_b_tail), 5));
        
        // Widen 8x u8 -> 8x i32 (as two 4-lane halves)
        __m128i r16 = _mm_cvtepu8_epi16(r8);
        __m128i g16 = _mm_cvtepu8_epi16(g8);
        __m128i b16 = _mm_cvtepu8_epi16(b8);
        
        __m128i r32_lo = _mm_cvtepu16_epi32(r16);
        __m128i r32_hi = _mm_cvtepu16_epi32(_mm_srli_si128(r16, 8));
        __m128i g32_lo = _mm_cvtepu16_epi32(g16);
        __m128i g32_hi = _mm_cvtepu16_epi32(_mm_srli_si128(g16, 8));
        __m128i b32_lo = _mm_cvtepu16_epi32(b16);
        __m128i b32_hi = _mm_cvtepu16_epi32(_mm_srli_si128(b16, 8));
        
        __m256i r = _mm256_set_m128i(r32_hi, r32_lo);
        __m256i g = _mm256_set_m128i(g32_hi, g32_lo);
        __m256i b = _mm256_set_m128i(b32_hi, b32_lo);

        __m256i gray32 = _mm256_srli_epi32(
          _mm256_add_epi32(
            _mm256_add_epi32(_mm256_mullo_epi32(r, wr), _mm256_mullo_epi32(g, wg)),
            _mm256_mullo_epi32(b, wb)
          ),
          8
        );

        __m128i lo32 = _mm256_castsi256_si128(gray32);
        __m128i hi32 = _mm256_extracti128_si256(gray32, 1);
        __m128i gray16 = _mm_packus_epi32(lo32, hi32);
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
