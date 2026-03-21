#include "imgproc/algorithms.h"

#include <emmintrin.h>
#include "sobel_edge_common.h"

static void sobel_process_block_sse2(
	const uint8_t *s0,
	const uint8_t *s1,
	const uint8_t *s2,
	uint8_t *d,
	int x
) {
	const __m128i zero = _mm_setzero_si128();
	__m128i tl8 = _mm_loadl_epi64((const __m128i *)(s0 + x - 1));
	__m128i tc8 = _mm_loadl_epi64((const __m128i *)(s0 + x));
	__m128i tr8 = _mm_loadl_epi64((const __m128i *)(s0 + x + 1));
	__m128i ml8 = _mm_loadl_epi64((const __m128i *)(s1 + x - 1));
	__m128i mr8 = _mm_loadl_epi64((const __m128i *)(s1 + x + 1));
	__m128i bl8 = _mm_loadl_epi64((const __m128i *)(s2 + x - 1));
	__m128i bc8 = _mm_loadl_epi64((const __m128i *)(s2 + x));
	__m128i br8 = _mm_loadl_epi64((const __m128i *)(s2 + x + 1));

	__m128i tl = _mm_unpacklo_epi8(tl8, zero);
	__m128i tc = _mm_unpacklo_epi8(tc8, zero);
	__m128i tr = _mm_unpacklo_epi8(tr8, zero);
	__m128i ml = _mm_unpacklo_epi8(ml8, zero);
	__m128i mr = _mm_unpacklo_epi8(mr8, zero);
	__m128i bl = _mm_unpacklo_epi8(bl8, zero);
	__m128i bc = _mm_unpacklo_epi8(bc8, zero);
	__m128i br = _mm_unpacklo_epi8(br8, zero);

	__m128i gx = _mm_add_epi16(
		_mm_add_epi16(_mm_sub_epi16(tr, tl), _mm_slli_epi16(_mm_sub_epi16(mr, ml), 1)),
		_mm_sub_epi16(br, bl)
	);

	__m128i gy = _mm_sub_epi16(
		_mm_add_epi16(_mm_add_epi16(bl, br), _mm_slli_epi16(bc, 1)),
		_mm_add_epi16(_mm_add_epi16(tl, tr), _mm_slli_epi16(tc, 1))
	);

	int16_t gx_buf[8];
	int16_t gy_buf[8];
	_mm_storeu_si128((__m128i *)gx_buf, gx);
	_mm_storeu_si128((__m128i *)gy_buf, gy);

	for (int i = 0; i < 8; ++i) {
		int gxi = gx_buf[i];
		int gyi = gy_buf[i];
		int magnitude = (int)(sqrt((double)(gxi * gxi + gyi * gyi)) + 0.5);
		d[x + i] = (uint8_t)(magnitude > 255 ? 255 : magnitude);
	}
}

int imgproc_sobel_edge_detect_sse2(const imgproc_image *src, imgproc_image *dst) {
	return imgproc_sobel_edge_detect_dispatcher(src, dst, 8, sobel_process_block_sse2);
}
