#include "imgproc/algorithms.h"
#include "imgproc/openmp.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#if defined(IMGPROC_ENABLE_SIMD)
int imgproc_sobel_edge_detect_avx2(const imgproc_image *src, imgproc_image *dst);
int imgproc_sobel_edge_detect_sse2(const imgproc_image *src, imgproc_image *dst);
#endif

static int imgproc_sobel_edge_detect_impl(const imgproc_image *src, imgproc_image *dst)
{
    const int width = src->width;
    const int height = src->height;

    IMGPROC_OMP_PARALLEL_FOR_STATIC
    for (int y = 0; y < height; ++y) {
        uint8_t* restrict d = dst->data + (size_t)y * dst->stride;
        for (int x = 0; x < width; ++x) {
            int x0 = (x > 0) ? x - 1 : 0;
            int x1 = x;
            int x2 = (x + 1 < width) ? x + 1 : width - 1;
            int y0 = (y > 0) ? y - 1 : 0;
            int y1 = y;
            int y2 = (y + 1 < height) ? y + 1 : height - 1;

            const uint8_t *row0 = src->data + (size_t)y0 * src->stride;
            const uint8_t *row1 = src->data + (size_t)y1 * src->stride;
            const uint8_t *row2 = src->data + (size_t)y2 * src->stride;

            int gx = -row0[x0] + row0[x2]
                - (2 * row1[x0]) + (2 * row1[x2])
                - row2[x0] + row2[x2];

            int gy = -row0[x0] - (2 * row0[x1]) - row0[x2]
                + row2[x0] + (2 * row2[x1]) + row2[x2];

            int magnitude = (int)(sqrt((double)(gx * gx + gy * gy)) + 0.5);
            d[x] = (uint8_t)(magnitude > 255 ? 255 : magnitude);
        }
    }

    return 0;
}

static int image_overlaps_ctx(const imgproc_image *img, const imgproc_context *ctx)
{
    if (!img || !img->data || !ctx || !ctx->data || ctx->size == 0) {
        return 0;
    }

    const uintptr_t ctx_begin = (uintptr_t)ctx->data;
    const uintptr_t ctx_end = ctx_begin + ctx->size;
    const uintptr_t img_begin = (uintptr_t)img->data;
    const uintptr_t img_end = img_begin + (img->stride * (size_t)img->height);
    return img_begin < ctx_end && ctx_begin < img_end;
}

static void *ctx_alloc(const imgproc_context *ctx, size_t bytes, size_t alignment)
{
    if (!ctx || !ctx->data || alignment == 0) {
        return NULL;
    }

    const uintptr_t base = (uintptr_t)ctx->data;
    const uintptr_t aligned = (base + (uintptr_t)(alignment - 1)) & ~(uintptr_t)(alignment - 1);
    const size_t padding = (size_t)(aligned - base);
    if (ctx->size < padding || (ctx->size - padding) < bytes) {
        return NULL;
    }

    return (void *)aligned;
}

size_t imgproc_sobel_workspace_required(const imgproc_image *src)
{
    if (!src || src->width <= 0 || src->height <= 0) {
        return 0;
    }

    if (src->channels == 3) {
        return (size_t)src->width * (size_t)src->height;
    }

    return 0;
}

int imgproc_sobel_edge_detect(const imgproc_image *src, imgproc_image *dst, imgproc_context *ctx) {
    if (!src || !dst || !src->data || !dst->data) {
        return -1;
    }

    if (src->width != dst->width || src->height != dst->height) {
        return -1;
    }

    if (dst->channels != 1) {
        return -1;
    }

    if (src->channels == 1) {
#if defined(IMGPROC_ENABLE_SIMD) && (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if (__builtin_cpu_supports("avx2")) {
            return imgproc_sobel_edge_detect_avx2(src, dst);
        }
        if (__builtin_cpu_supports("sse2")) {
            return imgproc_sobel_edge_detect_sse2(src, dst);
        }
#endif
        return imgproc_sobel_edge_detect_impl(src, dst);
    }

    if (src->channels == 3) {
        imgproc_image gray_ws = {0};
        imgproc_image *gray = &gray_ws;
        int gray_from_ws = 0;
        const int no_heap_fallback = (ctx && (ctx->flags & IMGPROC_CTX_F_NO_HEAP_FALLBACK) != 0);

        if (ctx && !image_overlaps_ctx(src, ctx) && !image_overlaps_ctx(dst, ctx)) {
            gray->width = src->width;
            gray->height = src->height;
            gray->channels = 1;
            gray->stride = (size_t)src->width;
            gray->data = (uint8_t *)ctx_alloc(ctx,
                                              gray->stride * (size_t)gray->height,
                                              _Alignof(uint8_t));
            if (gray->data) {
                gray_from_ws = 1;
            }
        }

        if (!gray_from_ws) {
            if (no_heap_fallback) {
                return IMGPROC_ERR_WORKSPACE_TOO_SMALL;
            }
            gray = imgproc_image_create(src->width, src->height, 1);
            if (!gray) {
                return -1;
            }
        }

        int rc = imgproc_grayscale(src, gray, NULL);
        if (rc == 0) {
#if defined(IMGPROC_ENABLE_SIMD) && (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
            if (__builtin_cpu_supports("avx2")) {
                rc = imgproc_sobel_edge_detect_avx2(gray, dst);
            } else if (__builtin_cpu_supports("sse2")) {
                rc = imgproc_sobel_edge_detect_sse2(gray, dst);
            } else {
                rc = imgproc_sobel_edge_detect_impl(gray, dst);
            }
#else
            rc = imgproc_sobel_edge_detect_impl(gray, dst);
#endif
        }

        if (!gray_from_ws) {
            imgproc_image_free(gray);
        }
        return rc;
    }

    return -1;
}