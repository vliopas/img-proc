#include "imgproc/algorithms.h"
#include "imgproc/openmp.h"

#include "../algorithms/morphology_internal.h"

#include <emmintrin.h>
#include <stddef.h>

static inline uint8_t morphology_scalar_pixel_3x3(const imgproc_image *src,
                                                  int x,
                                                  int y,
                                                  imgproc_morphology_op op)
{
    const int width = src->width;
    const int height = src->height;

    if (op == IMGPROC_MORPH_ERODE) {
        for (int dy = -1; dy <= 1; ++dy) {
            const int ny = y + dy;
            if (ny < 0 || ny >= height) {
                return 0;
            }

            const uint8_t *row = src->data + (size_t)ny * src->stride;
            for (int dx = -1; dx <= 1; ++dx) {
                const int nx = x + dx;
                if (nx < 0 || nx >= width || row[nx] == 0) {
                    return 0;
                }
            }
        }
        return 255;
    }

    for (int dy = -1; dy <= 1; ++dy) {
        const int ny = y + dy;
        if (ny < 0 || ny >= height) {
            continue;
        }

        const uint8_t *row = src->data + (size_t)ny * src->stride;
        for (int dx = -1; dx <= 1; ++dx) {
            const int nx = x + dx;
            if (nx < 0 || nx >= width) {
                continue;
            }
            if (row[nx] != 0) {
                return 255;
            }
        }
    }

    return 0;
}

static inline __m128i morphology_nonzero_mask_sse2(__m128i value)
{
    const __m128i zero = _mm_setzero_si128();
    const __m128i all_ones = _mm_cmpeq_epi8(zero, zero);
    return _mm_andnot_si128(_mm_cmpeq_epi8(value, zero), all_ones);
}

static void morphology_process_block_sse2(const uint8_t *row0,
                                          const uint8_t *row1,
                                          const uint8_t *row2,
                                          uint8_t *dst_row,
                                          int x,
                                          imgproc_morphology_op op)
{
    __m128i tl = _mm_loadu_si128((const __m128i *)(row0 + x - 1));
    __m128i tc = _mm_loadu_si128((const __m128i *)(row0 + x));
    __m128i tr = _mm_loadu_si128((const __m128i *)(row0 + x + 1));
    __m128i ml = _mm_loadu_si128((const __m128i *)(row1 + x - 1));
    __m128i mc = _mm_loadu_si128((const __m128i *)(row1 + x));
    __m128i mr = _mm_loadu_si128((const __m128i *)(row1 + x + 1));
    __m128i bl = _mm_loadu_si128((const __m128i *)(row2 + x - 1));
    __m128i bc = _mm_loadu_si128((const __m128i *)(row2 + x));
    __m128i br = _mm_loadu_si128((const __m128i *)(row2 + x + 1));

    __m128i tl_mask = morphology_nonzero_mask_sse2(tl);
    __m128i tc_mask = morphology_nonzero_mask_sse2(tc);
    __m128i tr_mask = morphology_nonzero_mask_sse2(tr);
    __m128i ml_mask = morphology_nonzero_mask_sse2(ml);
    __m128i mc_mask = morphology_nonzero_mask_sse2(mc);
    __m128i mr_mask = morphology_nonzero_mask_sse2(mr);
    __m128i bl_mask = morphology_nonzero_mask_sse2(bl);
    __m128i bc_mask = morphology_nonzero_mask_sse2(bc);
    __m128i br_mask = morphology_nonzero_mask_sse2(br);

    __m128i out;
    if (op == IMGPROC_MORPH_ERODE) {
        out = _mm_and_si128(tl_mask, tc_mask);
        out = _mm_and_si128(out, tr_mask);
        out = _mm_and_si128(out, ml_mask);
        out = _mm_and_si128(out, mc_mask);
        out = _mm_and_si128(out, mr_mask);
        out = _mm_and_si128(out, bl_mask);
        out = _mm_and_si128(out, bc_mask);
        out = _mm_and_si128(out, br_mask);
    } else {
        out = _mm_or_si128(tl_mask, tc_mask);
        out = _mm_or_si128(out, tr_mask);
        out = _mm_or_si128(out, ml_mask);
        out = _mm_or_si128(out, mc_mask);
        out = _mm_or_si128(out, mr_mask);
        out = _mm_or_si128(out, bl_mask);
        out = _mm_or_si128(out, bc_mask);
        out = _mm_or_si128(out, br_mask);
    }

    _mm_storeu_si128((__m128i *)(dst_row + x), out);
}

int imgproc_morphology_apply_sse2(const imgproc_image *src,
                                  imgproc_image *dst,
                                  imgproc_morphology_op op)
{
    if (!src || !dst || !src->data || !dst->data) {
        return -1;
    }

    if (src->width != dst->width || src->height != dst->height) {
        return -1;
    }

    if (src->channels != 1 || dst->channels != 1) {
        return -1;
    }

    if (op != IMGPROC_MORPH_ERODE && op != IMGPROC_MORPH_DILATE) {
        return -1;
    }

    const int width = src->width;
    const int height = src->height;

    if (width < 3 || height < 3) {
        for (int y = 0; y < height; ++y) {
            uint8_t *dst_row = dst->data + (size_t)y * dst->stride;
            for (int x = 0; x < width; ++x) {
                dst_row[x] = morphology_scalar_pixel_3x3(src, x, y, op);
            }
        }
        return 0;
    }

    IMGPROC_OMP_PARALLEL_FOR_STATIC
    for (int y = 0; y < height; ++y) {
        uint8_t *dst_row = dst->data + (size_t)y * dst->stride;

        if (y == 0 || y == height - 1) {
            for (int x = 0; x < width; ++x) {
                dst_row[x] = morphology_scalar_pixel_3x3(src, x, y, op);
            }
            continue;
        }

        const uint8_t *row0 = src->data + (size_t)(y - 1) * src->stride;
        const uint8_t *row1 = src->data + (size_t)y * src->stride;
        const uint8_t *row2 = src->data + (size_t)(y + 1) * src->stride;

        dst_row[0] = morphology_scalar_pixel_3x3(src, 0, y, op);

        int x = 1;
        const int vec_limit = width - 1 - 16;
        for (; x <= vec_limit; x += 16) {
            morphology_process_block_sse2(row0, row1, row2, dst_row, x, op);
        }

        for (; x < width - 1; ++x) {
            dst_row[x] = morphology_scalar_pixel_3x3(src, x, y, op);
        }

        dst_row[width - 1] = morphology_scalar_pixel_3x3(src, width - 1, y, op);
    }

    return 0;
}
