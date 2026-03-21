#include "morphology_internal.h"
#include "imgproc/openmp.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#if defined(IMGPROC_ENABLE_SIMD)
int imgproc_morphology_apply_avx2(const imgproc_image *src,
                                  imgproc_image *dst,
                                  imgproc_morphology_op op);
int imgproc_morphology_apply_sse2(const imgproc_image *src,
                                  imgproc_image *dst,
                                  imgproc_morphology_op op);
#endif

#define IMGPROC_MORPH_STACK_TAP_LIMIT 256

typedef struct {
    uint8_t *ptr;
    size_t remaining;
} workspace_arena;

static int is_centered_3x3_square(const imgproc_structuring_element *element)
{
    if (!element || !element->mask) {
        return 0;
    }

    if (element->width != 3 || element->height != 3) {
        return 0;
    }

    if (element->anchor_x != 1 || element->anchor_y != 1) {
        return 0;
    }

    for (size_t i = 0; i < 9; ++i) {
        if (element->mask[i] == 0) {
            return 0;
        }
    }

    return 1;
}

static int element_is_valid(const imgproc_structuring_element *element)
{
    if (!element || !element->mask) {
        return 0;
    }
    if (element->width <= 0 || element->height <= 0) {
        return 0;
    }
    if (element->anchor_x < 0 || element->anchor_x >= element->width) {
        return 0;
    }
    if (element->anchor_y < 0 || element->anchor_y >= element->height) {
        return 0;
    }
    return 1;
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

static void *arena_alloc(workspace_arena *arena, size_t bytes, size_t alignment)
{
    if (!arena || !arena->ptr || alignment == 0) {
        return NULL;
    }

    const uintptr_t base = (uintptr_t)arena->ptr;
    const uintptr_t aligned = (base + (uintptr_t)(alignment - 1)) & ~(uintptr_t)(alignment - 1);
    const size_t padding = (size_t)(aligned - base);
    if (arena->remaining < padding || (arena->remaining - padding) < bytes) {
        return NULL;
    }

    arena->ptr = (uint8_t *)(aligned + bytes);
    arena->remaining -= padding + bytes;
    return (void *)aligned;
}

const imgproc_structuring_element *imgproc_morphology_default_element_3x3(void)
{
    static const uint8_t mask3x3[9] = {
        1, 1, 1,
        1, 1, 1,
        1, 1, 1
    };
    static const imgproc_structuring_element default_element3x3 = {
        .width = 3,
        .height = 3,
        .anchor_x = 1,
        .anchor_y = 1,
        .mask = mask3x3,
    };
    return &default_element3x3;
}

int imgproc_morphology_apply(const imgproc_image *src,
                             imgproc_image *dst,
                             const imgproc_structuring_element *element,
                             imgproc_morphology_op op,
                             imgproc_context *ctx)
{
    if (!src || !dst || !src->data || !dst->data || !element_is_valid(element)) {
        return -1;
    }

    if (op != IMGPROC_MORPH_ERODE && op != IMGPROC_MORPH_DILATE) {
        return -1;
    }

    if (src == dst) {
        return -1;
    }

    if (src->width != dst->width || src->height != dst->height) {
        return -1;
    }

    if (src->channels != dst->channels || (src->channels != 1 && src->channels != 3)) {
        return -1;
    }

    if (src->channels == 1 && is_centered_3x3_square(element)) {
#if defined(IMGPROC_ENABLE_SIMD) && (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if (__builtin_cpu_supports("avx2")) {
            return imgproc_morphology_apply_avx2(src, dst, op);
        }
        if (__builtin_cpu_supports("sse2")) {
            return imgproc_morphology_apply_sse2(src, dst, op);
        }
#endif
    }

    const int channels = src->channels;
    const int tap_capacity = element->width * element->height;
    int dx_stack[IMGPROC_MORPH_STACK_TAP_LIMIT];
    int dy_stack[IMGPROC_MORPH_STACK_TAP_LIMIT];
    ptrdiff_t offsets_stack[IMGPROC_MORPH_STACK_TAP_LIMIT];

    int *dx = dx_stack;
    int *dy = dy_stack;
    ptrdiff_t *offsets = offsets_stack;
    int used_heap = 0;
    int used_ctx = 0;
    workspace_arena arena = {0};

    const int can_use_ctx = (ctx && !image_overlaps_ctx(src, ctx) && !image_overlaps_ctx(dst, ctx));
    const int no_heap_fallback = (ctx && (ctx->flags & IMGPROC_CTX_F_NO_HEAP_FALLBACK) != 0);
    if (can_use_ctx) {
        arena.ptr = (uint8_t *)ctx->data;
        arena.remaining = ctx->size;
    }

    if (tap_capacity > IMGPROC_MORPH_STACK_TAP_LIMIT) {
        if (can_use_ctx) {
            dx = (int *)arena_alloc(&arena, (size_t)tap_capacity * sizeof(int), _Alignof(int));
            dy = (int *)arena_alloc(&arena, (size_t)tap_capacity * sizeof(int), _Alignof(int));
            offsets = (ptrdiff_t *)arena_alloc(&arena,
                                               (size_t)tap_capacity * sizeof(ptrdiff_t),
                                               _Alignof(ptrdiff_t));
            if (dx && dy && offsets) {
                used_ctx = 1;
            }
        }

        if (!used_ctx) {
            if (no_heap_fallback) {
                return IMGPROC_ERR_WORKSPACE_TOO_SMALL;
            }
            dx = (int *)malloc((size_t)tap_capacity * sizeof(int));
            dy = (int *)malloc((size_t)tap_capacity * sizeof(int));
            offsets = (ptrdiff_t *)malloc((size_t)tap_capacity * sizeof(ptrdiff_t));
            if (!dx || !dy || !offsets) {
                free(dx);
                free(dy);
                free(offsets);
                return -1;
            }
            used_heap = 1;
        }
    }

    int tap_count = 0;
    for (int j = 0; j < element->height; ++j) {
        for (int i = 0; i < element->width; ++i) {
            if (element->mask[(size_t)j * (size_t)element->width + (size_t)i] == 0) {
                continue;
            }

            const int rel_x = i - element->anchor_x;
            const int rel_y = j - element->anchor_y;
            dx[tap_count] = rel_x;
            dy[tap_count] = rel_y;
            offsets[tap_count] = (ptrdiff_t)rel_y * (ptrdiff_t)src->stride + (ptrdiff_t)rel_x * (ptrdiff_t)channels;
            ++tap_count;
        }
    }

    if (tap_count == 0) {
        if (used_heap) {
            free(dx);
            free(dy);
            free(offsets);
        }
        return -1;
    }

    const int width = src->width;
    const int height = src->height;
    const int left = element->anchor_x;
    const int top = element->anchor_y;
    const int right = width - (element->width - element->anchor_x - 1);
    const int bottom = height - (element->height - element->anchor_y - 1);

    IMGPROC_OMP_PARALLEL_FOR_STATIC
    for (int y = 0; y < height; ++y) {
        uint8_t *drow = dst->data + (size_t)y * dst->stride;
        const uint8_t *src_row = src->data + (size_t)y * src->stride;

        for (int x = 0; x < width; ++x) {
            for (int c = 0; c < channels; ++c) {
                int out = (op == IMGPROC_MORPH_ERODE) ? 1 : 0;

                if (x >= left && x < right && y >= top && y < bottom) {
                    const uint8_t *base = src_row + (size_t)x * (size_t)channels + (size_t)c;
                    if (op == IMGPROC_MORPH_ERODE) {
                        for (int t = 0; t < tap_count; ++t) {
                            if (base[offsets[t]] == 0) {
                                out = 0;
                                break;
                            }
                        }
                    } else {
                        for (int t = 0; t < tap_count; ++t) {
                            if (base[offsets[t]] != 0) {
                                out = 1;
                                break;
                            }
                        }
                    }
                } else {
                    for (int t = 0; t < tap_count; ++t) {
                        const int nx = x + dx[t];
                        const int ny = y + dy[t];
                        if (ny < 0 || ny >= height || nx < 0 || nx >= width) {
                            if (op == IMGPROC_MORPH_ERODE) {
                                out = 0;
                                break;
                            }
                            continue;
                        }

                        const uint8_t v = src->data[(size_t)ny * src->stride + (size_t)nx * (size_t)channels + (size_t)c];
                        if (op == IMGPROC_MORPH_ERODE) {
                            if (v == 0) {
                                out = 0;
                                break;
                            }
                        } else if (v != 0) {
                            out = 1;
                            break;
                        }
                    }
                }

                drow[(size_t)x * (size_t)channels + (size_t)c] = (uint8_t)(out ? 255 : 0);
            }
        }
    }

    if (used_heap) {
        free(dx);
        free(dy);
        free(offsets);
    }
    return 0;
}

size_t imgproc_morphology_workspace_required(const imgproc_image *src,
                                             const imgproc_structuring_element *element,
                                             int include_temp_image)
{
    if (!src || src->width <= 0 || src->height <= 0 ||
        (src->channels != 1 && src->channels != 3)) {
        return 0;
    }

    const imgproc_structuring_element *active_element =
        element ? element : imgproc_morphology_default_element_3x3();
    if (!element_is_valid(active_element)) {
        return 0;
    }

    size_t bytes = 0;
    const int tap_capacity = active_element->width * active_element->height;
    if (tap_capacity > IMGPROC_MORPH_STACK_TAP_LIMIT) {
        bytes += (size_t)tap_capacity * sizeof(int);
        bytes += (size_t)tap_capacity * sizeof(int);
        bytes += (size_t)tap_capacity * sizeof(ptrdiff_t);
    }

    if (include_temp_image) {
        bytes += (size_t)src->height * src->stride;
    }

    return bytes;
}
