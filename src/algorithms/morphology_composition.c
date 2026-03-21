#include "imgproc/algorithms.h"

#include <stdint.h>

typedef struct {
    uint8_t *ptr;
    size_t remaining;
} workspace_arena;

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

static int bind_workspace_image(imgproc_image *image,
                                int width,
                                int height,
                                int channels,
                                workspace_arena *arena)
{
    if (!image || width <= 0 || height <= 0 || (channels != 1 && channels != 3)) {
        return -1;
    }

    image->width = width;
    image->height = height;
    image->channels = channels;
    image->stride = (size_t)width * (size_t)channels;

    const size_t bytes = image->stride * (size_t)height;
    image->data = (uint8_t *)arena_alloc(arena, bytes, _Alignof(uint8_t));
    return image->data ? 0 : -1;
}

static int validate_binary_pair(const imgproc_image *src, const imgproc_image *dst)
{
    if (!src || !dst || !src->data || !dst->data) {
        return 0;
    }
    if (src->width != dst->width || src->height != dst->height) {
        return 0;
    }
    if (src->channels != dst->channels || (src->channels != 1 && src->channels != 3)) {
        return 0;
    }
    return 1;
}

int imgproc_opening(const imgproc_image *src,
                    imgproc_image *dst,
                    const imgproc_structuring_element *element,
                    imgproc_context *ctx)
{
    if (!validate_binary_pair(src, dst)) {
        return -1;
    }

    imgproc_image tmp_ws = {0};
    imgproc_image *tmp = &tmp_ws;
    int tmp_from_ws = 0;
    const int no_heap_fallback = (ctx && (ctx->flags & IMGPROC_CTX_F_NO_HEAP_FALLBACK) != 0);
    workspace_arena arena = {0};
    if (ctx) {
        arena.ptr = (uint8_t *)ctx->data;
        arena.remaining = ctx->size;
    }

    if (ctx && !image_overlaps_ctx(src, ctx) && !image_overlaps_ctx(dst, ctx) &&
        bind_workspace_image(tmp, src->width, src->height, src->channels, &arena) == 0) {
        tmp_from_ws = 1;
    } else {
        if (no_heap_fallback) {
            return IMGPROC_ERR_WORKSPACE_TOO_SMALL;
        }
        tmp = imgproc_image_create(src->width, src->height, src->channels);
    }

    if (!tmp) {
        return -1;
    }

    int status = imgproc_erosion(src, tmp, element, NULL);
    if (status == 0) {
        status = imgproc_dilation(tmp, dst, element, NULL);
    }

    if (!tmp_from_ws) {
        imgproc_image_free(tmp);
    }
    return status;
}

int imgproc_closing(const imgproc_image *src,
                    imgproc_image *dst,
                    const imgproc_structuring_element *element,
                    imgproc_context *ctx)
{
    if (!validate_binary_pair(src, dst)) {
        return -1;
    }

    imgproc_image tmp_ws = {0};
    imgproc_image *tmp = &tmp_ws;
    int tmp_from_ws = 0;
    const int no_heap_fallback = (ctx && (ctx->flags & IMGPROC_CTX_F_NO_HEAP_FALLBACK) != 0);
    workspace_arena arena = {0};
    if (ctx) {
        arena.ptr = (uint8_t *)ctx->data;
        arena.remaining = ctx->size;
    }

    if (ctx && !image_overlaps_ctx(src, ctx) && !image_overlaps_ctx(dst, ctx) &&
        bind_workspace_image(tmp, src->width, src->height, src->channels, &arena) == 0) {
        tmp_from_ws = 1;
    } else {
        if (no_heap_fallback) {
            return IMGPROC_ERR_WORKSPACE_TOO_SMALL;
        }
        tmp = imgproc_image_create(src->width, src->height, src->channels);
    }

    if (!tmp) {
        return -1;
    }

    int status = imgproc_dilation(src, tmp, element, NULL);
    if (status == 0) {
        status = imgproc_erosion(tmp, dst, element, NULL);
    }

    if (!tmp_from_ws) {
        imgproc_image_free(tmp);
    }
    return status;
}
