#include "imgproc/algorithms.h"
#include "imgproc/openmp.h"

#include "../algorithms/morphology_internal.h"

#include <immintrin.h>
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

static inline __m256i morphology_nonzero_mask_avx2(__m256i value)
{
    const __m256i zero = _mm256_setzero_si256();
    const __m256i all_ones = _mm256_set1_epi8((char)0xFF);
    return _mm256_andnot_si256(_mm256_cmpeq_epi8(value, zero), all_ones);
}

static void morphology_process_block_avx2(const uint8_t *row0,
                                          const uint8_t *row1,
                                          const uint8_t *row2,
                                          uint8_t *dst_row,
                                          int x,
                                          imgproc_morphology_op op)
{
    __m256i tl = _mm256_loadu_si256((const __m256i *)(row0 + x - 1));
    __m256i tc = _mm256_loadu_si256((const __m256i *)(row0 + x));
    __m256i tr = _mm256_loadu_si256((const __m256i *)(row0 + x + 1));
    __m256i ml = _mm256_loadu_si256((const __m256i *)(row1 + x - 1));
    __m256i mc = _mm256_loadu_si256((const __m256i *)(row1 + x));
    __m256i mr = _mm256_loadu_si256((const __m256i *)(row1 + x + 1));
    __m256i bl = _mm256_loadu_si256((const __m256i *)(row2 + x - 1));
    __m256i bc = _mm256_loadu_si256((const __m256i *)(row2 + x));
    __m256i br = _mm256_loadu_si256((const __m256i *)(row2 + x + 1));

    __m256i tl_mask = morphology_nonzero_mask_avx2(tl);
    __m256i tc_mask = morphology_nonzero_mask_avx2(tc);
    __m256i tr_mask = morphology_nonzero_mask_avx2(tr);
    __m256i ml_mask = morphology_nonzero_mask_avx2(ml);
    __m256i mc_mask = morphology_nonzero_mask_avx2(mc);
    __m256i mr_mask = morphology_nonzero_mask_avx2(mr);
    __m256i bl_mask = morphology_nonzero_mask_avx2(bl);
    __m256i bc_mask = morphology_nonzero_mask_avx2(bc);
    __m256i br_mask = morphology_nonzero_mask_avx2(br);

    __m256i out;
    if (op == IMGPROC_MORPH_ERODE) {
        out = _mm256_and_si256(tl_mask, tc_mask);
        out = _mm256_and_si256(out, tr_mask);
        out = _mm256_and_si256(out, ml_mask);
        out = _mm256_and_si256(out, mc_mask);
        out = _mm256_and_si256(out, mr_mask);
        out = _mm256_and_si256(out, bl_mask);
        out = _mm256_and_si256(out, bc_mask);
        out = _mm256_and_si256(out, br_mask);
    } else {
        out = _mm256_or_si256(tl_mask, tc_mask);
        out = _mm256_or_si256(out, tr_mask);
        out = _mm256_or_si256(out, ml_mask);
        out = _mm256_or_si256(out, mc_mask);
        out = _mm256_or_si256(out, mr_mask);
        out = _mm256_or_si256(out, bl_mask);
        out = _mm256_or_si256(out, bc_mask);
        out = _mm256_or_si256(out, br_mask);
    }

    _mm256_storeu_si256((__m256i *)(dst_row + x), out);
}

int imgproc_morphology_apply_avx2(const imgproc_image *src,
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
        const int vec_limit = width - 1 - 32;
        for (; x <= vec_limit; x += 32) {
            morphology_process_block_avx2(row0, row1, row2, dst_row, x, op);
        }

        for (; x < width - 1; ++x) {
            dst_row[x] = morphology_scalar_pixel_3x3(src, x, y, op);
        }

        dst_row[width - 1] = morphology_scalar_pixel_3x3(src, width - 1, y, op);
    }

    return 0;
}
