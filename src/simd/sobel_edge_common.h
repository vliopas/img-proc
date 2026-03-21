#ifndef IMGPROC_SIMD_SOBEL_EDGE_COMMON_H
#define IMGPROC_SIMD_SOBEL_EDGE_COMMON_H

#include "imgproc/algorithms.h"
#include "imgproc/openmp.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

typedef void (*imgproc_sobel_block_fn)(
    const uint8_t *s0,
    const uint8_t *s1,
    const uint8_t *s2,
    uint8_t *d,
    int x
);

static inline uint8_t imgproc_sobel_scalar_pixel(const imgproc_image *src, int x, int y) {
    int x0 = (x > 0) ? x - 1 : 0;
    int x1 = x;
    int x2 = (x + 1 < src->width) ? x + 1 : src->width - 1;
    int y0 = (y > 0) ? y - 1 : 0;
    int y1 = y;
    int y2 = (y + 1 < src->height) ? y + 1 : src->height - 1;

    const uint8_t *row0 = src->data + (size_t)y0 * src->stride;
    const uint8_t *row1 = src->data + (size_t)y1 * src->stride;
    const uint8_t *row2 = src->data + (size_t)y2 * src->stride;

    int gx = -row0[x0] + row0[x2]
        - (2 * row1[x0]) + (2 * row1[x2])
        - row2[x0] + row2[x2];

    int gy = -row0[x0] - (2 * row0[x1]) - row0[x2]
        + row2[x0] + (2 * row2[x1]) + row2[x2];

    int magnitude = (int)(sqrt((double)(gx * gx + gy * gy)) + 0.5);
    return (uint8_t)(magnitude > 255 ? 255 : magnitude);
}

static inline int imgproc_sobel_edge_detect_dispatcher(
    const imgproc_image *src,
    imgproc_image *dst,
    int block_width,
    imgproc_sobel_block_fn process_block
) {
    if (!src || !dst || !src->data || !dst->data) {
        return -1;
    }
    if (src->width != dst->width || src->height != dst->height) {
        return -1;
    }
    if (src->channels != 1 || dst->channels != 1) {
        return -1;
    }

    const int width = src->width;
    const int height = src->height;

    for (int y = 0; y < height; ++y) {
        uint8_t *drow = dst->data + (size_t)y * dst->stride;
        drow[0] = imgproc_sobel_scalar_pixel(src, 0, y);
        if (width > 1) {
            drow[width - 1] = imgproc_sobel_scalar_pixel(src, width - 1, y);
        }
    }

    if (width < 3 || height < 3) {
        for (int y = 0; y < height; ++y) {
            uint8_t *drow = dst->data + (size_t)y * dst->stride;
            for (int x = 1; x + 1 < width; ++x) {
                drow[x] = imgproc_sobel_scalar_pixel(src, x, y);
            }
        }
        return 0;
    }

    IMGPROC_OMP_PARALLEL_FOR
    for (int y = 1; y < height - 1; ++y) {
        const uint8_t *s0 = src->data + (size_t)(y - 1) * src->stride;
        const uint8_t *s1 = src->data + (size_t)y * src->stride;
        const uint8_t *s2 = src->data + (size_t)(y + 1) * src->stride;
        uint8_t *d = dst->data + (size_t)y * dst->stride;

        int x = 1;
        const int vec_limit = width - 1 - block_width;
        for (; x <= vec_limit; x += block_width) {
            process_block(s0, s1, s2, d, x);
        }

        for (; x + 1 < width; ++x) {
            d[x] = imgproc_sobel_scalar_pixel(src, x, y);
        }
    }

    for (int x = 1; x + 1 < width; ++x) {
        uint8_t *top = dst->data;
        uint8_t *bottom = dst->data + (size_t)(height - 1) * dst->stride;
        top[x] = imgproc_sobel_scalar_pixel(src, x, 0);
        bottom[x] = imgproc_sobel_scalar_pixel(src, x, height - 1);
    }

    return 0;
}

#endif