#include "imgproc/algorithms.h"
#include "imgproc/openmp.h"

#include <stdlib.h>
#include <math.h>
#include <stdint.h>

#if defined(IMGPROC_ENABLE_SIMD)
int imgproc_gaussian_blur_avx2(const imgproc_image *src, imgproc_image *dst, int kernel_size, float sigma);
int imgproc_gaussian_blur_sse2(const imgproc_image *src, imgproc_image *dst, int kernel_size, float sigma);
#endif

typedef float kernel_t;

typedef struct {
    uint8_t *ptr;
    size_t remaining;
} workspace_arena;

static uint8_t clamp_to_u8(kernel_t value)
{
    if (value <= 0.0) {
        return 0;
    }
    if (value >= 255.0) {
        return 255;
    }
    return (uint8_t)(value + 0.5);
}

static void *arena_alloc(workspace_arena *arena, size_t bytes, size_t alignment)
{
    if (!arena || !arena->ptr || alignment == 0) {
        return NULL;
    }

    const uintptr_t base = (uintptr_t)arena->ptr;
    const uintptr_t aligned = (base + (uintptr_t)(alignment - 1)) & ~(uintptr_t)(alignment - 1);
    const size_t padding = (size_t)(aligned - base);
    if (arena->remaining < padding || arena->remaining - padding < bytes) {
        return NULL;
    }

    arena->ptr = (uint8_t *)(aligned + bytes);
    arena->remaining -= padding + bytes;
    return (void *)aligned;
}

static int bind_workspace_image(imgproc_image *image,
                                int width,
                                int height,
                                int channels,
                                workspace_arena *arena)
{
    if (!image || !arena || width <= 0 || height <= 0 || (channels != 1 && channels != 3)) {
        return -1;
    }

    image->width = width;
    image->height = height;
    image->channels = channels;
    image->stride = (size_t)width * (size_t)channels;

    const size_t bytes = image->stride * (size_t)height;
    image->data = (uint8_t *)arena_alloc(arena, bytes, _Alignof(uint8_t));
    if (!image->data) {
        return -1;
    }

    return 0;
}

static kernel_t* create_gaussian_kernel(int kernel_size,
                                        float sigma,
                                        workspace_arena *arena,
                                        int *kernel_from_workspace,
                                        int no_heap_fallback)
{
    if (kernel_size <= 0 || (kernel_size % 2) == 0 || sigma <= 0.0f) {
        return NULL;
    }

    if (kernel_from_workspace) {
        *kernel_from_workspace = 0;
    }

    const size_t kernel_bytes = (size_t)kernel_size * sizeof(kernel_t);
    kernel_t* kernel = NULL;

    if (arena) {
        kernel = (kernel_t *)arena_alloc(arena, kernel_bytes, _Alignof(kernel_t));
        if (kernel && kernel_from_workspace) {
            *kernel_from_workspace = 1;
        }
    }

    if (!kernel) {
        if (no_heap_fallback) {
            return NULL;
        }
        kernel = (kernel_t*)malloc(kernel_bytes);
    }

    if (!kernel) {
        return NULL;
    }

    int radius = kernel_size / 2;
    kernel_t sum = 0.0;
    const kernel_t inv_sigma_sqrt2 = 1.0f / (sigma * sqrtf(2.0f));

    for (int i = 0; i < kernel_size; ++i) {
        int x = i - radius;
        kernel[i] = 0.5f * (
            erff(((kernel_t)x + 0.5f) * inv_sigma_sqrt2) -
            erff(((kernel_t)x - 0.5f) * inv_sigma_sqrt2)
        );
        sum += kernel[i];
    }

    if (sum <= 0.0) {
        if (!(kernel_from_workspace && *kernel_from_workspace)) {
            free(kernel);
        }
        return NULL;
    }

    for (int i = 0; i < kernel_size; ++i) {
        kernel[i] /= sum;
    }

    return kernel;
}

static void blur_horizontal_image(
    const imgproc_image *src,
    imgproc_image *dst,
    const kernel_t *kernel,
    int radius)
{
    int width = src->width;
    int height = src->height;
    int channels = src->channels;
    size_t channel_stride = (size_t)channels;

    int left_end = (radius < width) ? radius : width;
    int center_start_x = left_end;
    int center_end_x = (width - radius < center_start_x) ? center_start_x : width - radius;
    int right_start = (center_end_x > left_end) ? center_end_x : left_end;

    IMGPROC_OMP_PARALLEL_FOR_STATIC
    for (int y = 0; y < height; ++y) {
        const uint8_t *srow = src->data + (size_t)y * src->stride;
        uint8_t *drow = dst->data + (size_t)y * dst->stride;

        for (int x = 0; x < left_end; ++x) {
            for (int c = 0; c < channels; ++c) {
                kernel_t sum = 0.0;
                for (int k = -radius; k <= radius; ++k) {
                    int idx = x + k;
                    if (idx < 0) {
                        idx = 0;
                    }
                    if (idx >= width) {
                        idx = width - 1;
                    }
                    sum += kernel[k + radius] * srow[(size_t)idx * channel_stride + (size_t)c];
                }
                drow[(size_t)x * channel_stride + (size_t)c] = clamp_to_u8(sum);
            }
        }

        for (int x = center_start_x; x < center_end_x; ++x) {
            for (int c = 0; c < channels; ++c) {
                kernel_t sum = 0.0;
                for (int k = -radius; k <= radius; ++k) {
                    int idx = x + k;
                    sum += kernel[k + radius] * srow[(size_t)idx * channel_stride + (size_t)c];
                }
                drow[(size_t)x * channel_stride + (size_t)c] = clamp_to_u8(sum);
            }
        }

        for (int x = right_start; x < width; ++x) {
            for (int c = 0; c < channels; ++c) {
                kernel_t sum = 0.0;
                for (int k = -radius; k <= radius; ++k) {
                    int idx = x + k;
                    if (idx < 0) {
                        idx = 0;
                    }
                    if (idx >= width) {
                        idx = width - 1;
                    }
                    sum += kernel[k + radius] * srow[(size_t)idx * channel_stride + (size_t)c];
                }
                drow[(size_t)x * channel_stride + (size_t)c] = clamp_to_u8(sum);
            }
        }
    }
}

static void blur_vertical_image(
    const imgproc_image *src,
    imgproc_image *dst,
    const kernel_t *kernel,
    int radius)
{
    int width = src->width;
    int height = src->height;
    int channels = src->channels;
    size_t channel_stride = (size_t)channels;

    int top_end = (radius < height) ? radius : height;
    int center_start_y = top_end;
    int center_end_y = (height - radius < center_start_y) ? center_start_y : height - radius;
    int bottom_start = (center_end_y > top_end) ? center_end_y : top_end;

    IMGPROC_OMP_PARALLEL_FOR_STATIC
    for (int y = 0; y < top_end; ++y) {
        uint8_t *drow = dst->data + (size_t)y * dst->stride;
        for (int x = 0; x < width; ++x) {
            for (int c = 0; c < channels; ++c) {
                kernel_t sum = 0.0;
                for (int k = -radius; k <= radius; ++k) {
                    int idy = y + k;
                    if (idy < 0) {
                        idy = 0;
                    }
                    if (idy >= height) {
                        idy = height - 1;
                    }
                    const uint8_t *srow = src->data + (size_t)idy * src->stride;
                    sum += kernel[k + radius] * srow[(size_t)x * channel_stride + (size_t)c];
                }
                drow[(size_t)x * channel_stride + (size_t)c] = clamp_to_u8(sum);
            }
        }
    }

    IMGPROC_OMP_PARALLEL_FOR_STATIC
    for (int y = center_start_y; y < center_end_y; ++y) {
        uint8_t *drow = dst->data + (size_t)y * dst->stride;
        for (int x = 0; x < width; ++x) {
            for (int c = 0; c < channels; ++c) {
                kernel_t sum = 0.0;
                for (int k = -radius; k <= radius; ++k) {
                    int idy = y + k;
                    const uint8_t *srow = src->data + (size_t)idy * src->stride;
                    sum += kernel[k + radius] * srow[(size_t)x * channel_stride + (size_t)c];
                }
                drow[(size_t)x * channel_stride + (size_t)c] = clamp_to_u8(sum);
            }
        }
    }

    IMGPROC_OMP_PARALLEL_FOR_STATIC
    for (int y = bottom_start; y < height; ++y) {
        uint8_t *drow = dst->data + (size_t)y * dst->stride;
        for (int x = 0; x < width; ++x) {
            for (int c = 0; c < channels; ++c) {
                kernel_t sum = 0.0;
                for (int k = -radius; k <= radius; ++k) {
                    int idy = y + k;
                    if (idy < 0) {
                        idy = 0;
                    }
                    if (idy >= height) {
                        idy = height - 1;
                    }
                    const uint8_t *srow = src->data + (size_t)idy * src->stride;
                    sum += kernel[k + radius] * srow[(size_t)x * channel_stride + (size_t)c];
                }
                drow[(size_t)x * channel_stride + (size_t)c] = clamp_to_u8(sum);
            }
        }
    }
}

int imgproc_gaussian_blur(const imgproc_image *src, imgproc_image *dst, int kernel_size, float sigma, imgproc_context *ctx)
{
    if (!src || !dst || !src->data || !dst->data) {
        return -1;
    }

    if (src->width != dst->width || src->height != dst->height) {
        return -1;
    }

    if (kernel_size <= 0 || (kernel_size % 2) == 0 || sigma <= 0.0f) {
        return -1;
    }

    if (src->channels != dst->channels || (src->channels != 1 && src->channels != 3)) {
        return -1;
    }

#if defined(IMGPROC_ENABLE_SIMD) && (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    if (!(ctx && ctx->data && ctx->size > 0) && src->channels == 1 && __builtin_cpu_supports("avx2")) {
        return imgproc_gaussian_blur_avx2(src, dst, kernel_size, sigma);
    }
    if (!(ctx && ctx->data && ctx->size > 0) && src->channels == 1 && __builtin_cpu_supports("sse2")) {
        return imgproc_gaussian_blur_sse2(src, dst, kernel_size, sigma);
    }
#endif

    const int no_heap_fallback = (ctx && (ctx->flags & IMGPROC_CTX_F_NO_HEAP_FALLBACK) != 0);
    workspace_arena arena = { 0 };
    workspace_arena *arena_ptr = NULL;
    if (ctx && ctx->data && ctx->size > 0) {
        arena.ptr = (uint8_t *)ctx->data;
        arena.remaining = ctx->size;
        arena_ptr = &arena;
    }

    int kernel_from_workspace = 0;
    kernel_t* kernel = create_gaussian_kernel(kernel_size, sigma, arena_ptr, &kernel_from_workspace, no_heap_fallback);
    if (!kernel) {
        return no_heap_fallback ? IMGPROC_ERR_WORKSPACE_TOO_SMALL : -1;
    }

    imgproc_image temp_image = { 0 };
    imgproc_image *temp = &temp_image;
    int temp_from_workspace = 0;
    if (arena_ptr && bind_workspace_image(temp, src->width, src->height, src->channels, arena_ptr) == 0) {
        temp_from_workspace = 1;
    } else {
        if (no_heap_fallback) {
            if (!kernel_from_workspace) {
                free(kernel);
            }
            return IMGPROC_ERR_WORKSPACE_TOO_SMALL;
        }
        temp = imgproc_image_create(src->width, src->height, src->channels);
        if (!temp) {
            if (!kernel_from_workspace) {
                free(kernel);
            }
            return -1;
        }
    }

    int radius = kernel_size / 2;
    blur_horizontal_image(src, temp, kernel, radius);

    blur_vertical_image(temp, dst, kernel, radius);

    if (!temp_from_workspace) {
        imgproc_image_free(temp);
    }
    if (!kernel_from_workspace) {
        free(kernel);
    }
    return 0;
}
