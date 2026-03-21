#include "imgproc/algorithms.h"

#include <immintrin.h>
#include "sobel_edge_common.h"

static void sobel_process_block_avx2(
    const uint8_t *s0,
    const uint8_t *s1,
    const uint8_t *s2,
    uint8_t *d,
    int x
) {
    __m128i tl8 = _mm_loadu_si128((const __m128i *)(s0 + x - 1));
    __m128i tc8 = _mm_loadu_si128((const __m128i *)(s0 + x));
    __m128i tr8 = _mm_loadu_si128((const __m128i *)(s0 + x + 1));
    __m128i ml8 = _mm_loadu_si128((const __m128i *)(s1 + x - 1));
    __m128i mr8 = _mm_loadu_si128((const __m128i *)(s1 + x + 1));
    __m128i bl8 = _mm_loadu_si128((const __m128i *)(s2 + x - 1));
    __m128i bc8 = _mm_loadu_si128((const __m128i *)(s2 + x));
    __m128i br8 = _mm_loadu_si128((const __m128i *)(s2 + x + 1));

    __m256i tl = _mm256_cvtepu8_epi16(tl8);
    __m256i tc = _mm256_cvtepu8_epi16(tc8);
    __m256i tr = _mm256_cvtepu8_epi16(tr8);
    __m256i ml = _mm256_cvtepu8_epi16(ml8);
    __m256i mr = _mm256_cvtepu8_epi16(mr8);
    __m256i bl = _mm256_cvtepu8_epi16(bl8);
    __m256i bc = _mm256_cvtepu8_epi16(bc8);
    __m256i br = _mm256_cvtepu8_epi16(br8);

    __m256i gx = _mm256_add_epi16(
        _mm256_add_epi16(_mm256_sub_epi16(tr, tl), _mm256_slli_epi16(_mm256_sub_epi16(mr, ml), 1)),
        _mm256_sub_epi16(br, bl)
    );

    __m256i gy = _mm256_sub_epi16(
        _mm256_add_epi16(_mm256_add_epi16(bl, br), _mm256_slli_epi16(bc, 1)),
        _mm256_add_epi16(_mm256_add_epi16(tl, tr), _mm256_slli_epi16(tc, 1))
    );

    int16_t gx_buf[16];
    int16_t gy_buf[16];
    _mm256_storeu_si256((__m256i *)gx_buf, gx);
    _mm256_storeu_si256((__m256i *)gy_buf, gy);

    for (int i = 0; i < 16; ++i) {
        int gxi = gx_buf[i];
        int gyi = gy_buf[i];
        int magnitude = (int)(sqrt((double)(gxi * gxi + gyi * gyi)) + 0.5);
        d[x + i] = (uint8_t)(magnitude > 255 ? 255 : magnitude);
    }
}

int imgproc_sobel_edge_detect_avx2(const imgproc_image *src, imgproc_image *dst) {
    return imgproc_sobel_edge_detect_dispatcher(src, dst, 16, sobel_process_block_avx2);
}