#include "imgproc/algorithms.h"
#include "imgproc/openmp.h"
#include "gaussian_blur_common.h"

#include <emmintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint8_t clamp_to_u8(float value)
{
    if (value <= 0.0f) {
        return 0;
    }
    if (value >= 255.0f) {
        return 255;
    }
    return (uint8_t)(value + 0.5f);
}

static inline __m128 mul_add_ps(__m128 acc, __m128 coeff, __m128 pixels)
{
    return _mm_add_ps(acc, _mm_mul_ps(coeff, pixels));
}

static inline __m128 load_4_u8_as_ps(const uint8_t *src)
{
    uint32_t packed_u32 = 0;
    __m128i zero = _mm_setzero_si128();
    memcpy(&packed_u32, src, sizeof(packed_u32));
    __m128i pix8 = _mm_cvtsi32_si128((int)packed_u32);
    __m128i pix16 = _mm_unpacklo_epi8(pix8, zero);
    __m128i pix32 = _mm_unpacklo_epi16(pix16, zero);
    return _mm_cvtepi32_ps(pix32);
}

static inline void store_4_clamped_u8(uint8_t *dst, __m128 values)
{
    const __m128 vzero = _mm_setzero_ps();
    const __m128 vmax = _mm_set1_ps(255.0f);
    __m128 clamped = _mm_min_ps(_mm_max_ps(values, vzero), vmax);

    __m128i i32 = _mm_cvtps_epi32(clamped);
    __m128i i16 = _mm_packs_epi32(i32, i32);
    __m128i i8 = _mm_packus_epi16(i16, i16);

    uint32_t packed = (uint32_t)_mm_cvtsi128_si32(i8);
    memcpy(dst, &packed, sizeof(packed));
}

static float *create_gaussian_kernel(int kernel_size, float sigma)
{
    if (kernel_size <= 0 || (kernel_size % 2) == 0 || sigma <= 0.0f) {
        return NULL;
    }

    float *kernel = (float *)malloc((size_t)kernel_size * sizeof(float));
    if (!kernel) {
        return NULL;
    }

    int radius = kernel_size / 2;
    float sum = 0.0f;
    const float inv_sigma_sqrt2 = 1.0f / (sigma * sqrtf(2.0f));

    for (int i = 0; i < kernel_size; ++i) {
        int x = i - radius;
        kernel[i] = 0.5f * (
            erff(((float)x + 0.5f) * inv_sigma_sqrt2) -
            erff(((float)x - 0.5f) * inv_sigma_sqrt2)
        );
        sum += kernel[i];
    }

    if (sum <= 0.0f) {
        free(kernel);
        return NULL;
    }

    for (int i = 0; i < kernel_size; ++i) {
        kernel[i] /= sum;
    }

    return kernel;
}

static __m128 *create_gaussian_kernel_vec(const float *kernel_f, int radius)
{
    int kernel_size = 2 * radius + 1;
    __m128 *kernel_v = (__m128 *)_mm_malloc((size_t)kernel_size * sizeof(__m128), 16);
    if (!kernel_v) {
        return NULL;
    }

    for (int i = 0; i < kernel_size; ++i) {
        kernel_v[i] = _mm_set1_ps(kernel_f[i]);
    }

    return kernel_v;
}

static void blur_vertical_scalar(
    const imgproc_image *temp,
    imgproc_image *dst,
    const float *kernel,
    int radius);

static void blur_horizontal_scalar(
    const imgproc_image *src,
    imgproc_image *temp,
    const float *kernel,
    int radius);

static void blur_horizontal_scalar_row(
    const uint8_t *srow,
    uint8_t *trow,
    int width,
    int channels,
    const float *kernel,
    int radius)
{
    size_t channel_stride = (size_t)channels;

    for (int x = 0; x < width; ++x) {
        for (int c = 0; c < channels; ++c) {
            float sum = 0.0f;
            for (int k = -radius; k <= radius; ++k) {
                int idx = x + k;
                if (idx < 0) {
                    idx = 0;
                } else if (idx >= width) {
                    idx = width - 1;
                }
                sum += kernel[k + radius] * (float)srow[(size_t)idx * channel_stride + (size_t)c];
            }
            trow[(size_t)x * channel_stride + (size_t)c] = clamp_to_u8(sum);
        }
    }
}

static void blur_horizontal_grayscale_sse2_row(
    const uint8_t *srow,
    uint8_t *trow,
    int width,
    const float *kernel_f,
    const __m128 *kernel_v,
    int radius)
{
    int left_end = (radius < width) ? radius : width;
    int center_start_x = left_end;
    int center_end_x = (width - radius < center_start_x) ? center_start_x : width - radius;
    int right_start = (center_end_x > left_end) ? center_end_x : left_end;

    for (int x = 0; x < left_end; ++x) {
        float sum = 0.0f;
        for (int k = -radius; k <= radius; ++k) {
            int idx = x + k;
            if (idx < 0) {
                idx = 0;
            } else if (idx >= width) {
                idx = width - 1;
            }
            sum += kernel_f[k + radius] * (float)srow[(size_t)idx];
        }
        trow[(size_t)x] = clamp_to_u8(sum);
    }

    const int vec_limit_8 = center_start_x + ((center_end_x - center_start_x) & ~7);
    const int vec_limit_4 = center_start_x + ((center_end_x - center_start_x) & ~3);

    for (int x = center_start_x; x < vec_limit_8; x += 8) {
        __m128 acc0 = _mm_setzero_ps();
        __m128 acc1 = _mm_setzero_ps();

        for (int k = -radius; k <= radius; ++k) {
            __m128 coeff = kernel_v[k + radius];
            __m128 pixels0 = load_4_u8_as_ps(srow + x + k);
            __m128 pixels1 = load_4_u8_as_ps(srow + x + 4 + k);
            acc0 = mul_add_ps(acc0, coeff, pixels0);
            acc1 = mul_add_ps(acc1, coeff, pixels1);
        }

        store_4_clamped_u8(trow + x, acc0);
        store_4_clamped_u8(trow + x + 4, acc1);
    }

    for (int x = vec_limit_8; x < vec_limit_4; x += 4) {
        __m128 acc = _mm_setzero_ps();

        for (int k = -radius; k <= radius; ++k) {
            __m128 coeff = kernel_v[k + radius];
            __m128 pixels = load_4_u8_as_ps(srow + x + k);
            acc = mul_add_ps(acc, coeff, pixels);
        }

        store_4_clamped_u8(trow + x, acc);
    }

    for (int x = vec_limit_4; x < center_end_x; ++x) {
        float sum = 0.0f;
        for (int k = -radius; k <= radius; ++k) {
            sum += kernel_f[k + radius] * (float)srow[(size_t)(x + k)];
        }
        trow[(size_t)x] = clamp_to_u8(sum);
    }

    for (int x = right_start; x < width; ++x) {
        float sum = 0.0f;
        for (int k = -radius; k <= radius; ++k) {
            int idx = x + k;
            if (idx < 0) {
                idx = 0;
            } else if (idx >= width) {
                idx = width - 1;
            }
            sum += kernel_f[k + radius] * (float)srow[(size_t)idx];
        }
        trow[(size_t)x] = clamp_to_u8(sum);
    }
}

static void blur_horizontal_grayscale_sse2(
    const imgproc_image *src,
    imgproc_image *temp,
    const float *kernel_f,
    int radius)
{
    __m128 *kernel_v = create_gaussian_kernel_vec(kernel_f, radius);
    if (!kernel_v) {
        blur_horizontal_scalar(src, temp, kernel_f, radius);
        return;
    }

    IMGPROC_OMP_PARALLEL_FOR_STATIC
    for (int y = 0; y < src->height; ++y) {
        const uint8_t *srow = src->data + (size_t)y * src->stride;
        uint8_t *trow = temp->data + (size_t)y * temp->stride;
        blur_horizontal_grayscale_sse2_row(srow, trow, src->width, kernel_f, kernel_v, radius);
    }

    _mm_free(kernel_v);
}

static void blur_vertical_grayscale_scalar_border_row(
    const imgproc_image *temp,
    uint8_t *drow,
    int y,
    int width,
    int height,
    const float *kernel_f,
    int radius)
{
    for (int x = 0; x < width; ++x) {
        float sum = 0.0f;
        for (int k = -radius; k <= radius; ++k) {
            int idy = y + k;
            if (idy < 0) {
                idy = 0;
            } else if (idy >= height) {
                idy = height - 1;
            }
            sum += kernel_f[k + radius] * (float)temp->data[(size_t)idy * temp->stride + (size_t)x];
        }
        drow[(size_t)x] = clamp_to_u8(sum);
    }
}

static void blur_vertical_grayscale_sse2_center_row(
    const imgproc_image *temp,
    uint8_t *drow,
    int y,
    int width,
    const float *kernel_f,
    const __m128 *kernel_v,
    int radius)
{
    const int vec_limit_8 = width & ~7;
    const int vec_limit_4 = width & ~3;

    for (int x = 0; x < vec_limit_8; x += 8) {
        __m128 acc0 = _mm_setzero_ps();
        __m128 acc1 = _mm_setzero_ps();

        for (int k = -radius; k <= radius; ++k) {
            const uint8_t *srow = temp->data + (size_t)(y + k) * temp->stride;
            __m128 coeff = kernel_v[k + radius];
            __m128 pixels0 = load_4_u8_as_ps(srow + x);
            __m128 pixels1 = load_4_u8_as_ps(srow + x + 4);
            acc0 = mul_add_ps(acc0, coeff, pixels0);
            acc1 = mul_add_ps(acc1, coeff, pixels1);
        }

        store_4_clamped_u8(drow + x, acc0);
        store_4_clamped_u8(drow + x + 4, acc1);
    }

    for (int x = vec_limit_8; x < vec_limit_4; x += 4) {
        __m128 acc = _mm_setzero_ps();

        for (int k = -radius; k <= radius; ++k) {
            const uint8_t *srow = temp->data + (size_t)(y + k) * temp->stride;
            __m128 coeff = kernel_v[k + radius];
            __m128 pixels = load_4_u8_as_ps(srow + x);
            acc = mul_add_ps(acc, coeff, pixels);
        }

        store_4_clamped_u8(drow + x, acc);
    }

    for (int x = vec_limit_4; x < width; ++x) {
        float sum = 0.0f;
        for (int k = -radius; k <= radius; ++k) {
            sum += kernel_f[k + radius] * (float)temp->data[(size_t)(y + k) * temp->stride + (size_t)x];
        }
        drow[(size_t)x] = clamp_to_u8(sum);
    }
}

static void blur_vertical_grayscale_sse2(
    const imgproc_image *temp,
    imgproc_image *dst,
    const float *kernel_f,
    int radius)
{
    int width = temp->width;
    int height = temp->height;

    int top_end = (radius < height) ? radius : height;
    int center_start_y = top_end;
    int center_end_y = (height - radius < center_start_y) ? center_start_y : height - radius;
    int bottom_start = (center_end_y > top_end) ? center_end_y : top_end;

    __m128 *kernel_v = create_gaussian_kernel_vec(kernel_f, radius);
    if (!kernel_v) {
        blur_vertical_scalar(temp, dst, kernel_f, radius);
        return;
    }

    IMGPROC_OMP_PARALLEL_FOR
    for (int y = 0; y < top_end; ++y) {
        uint8_t *drow = dst->data + (size_t)y * dst->stride;
        blur_vertical_grayscale_scalar_border_row(temp, drow, y, width, height, kernel_f, radius);
    }

    IMGPROC_OMP_PARALLEL_FOR
    for (int y = center_start_y; y < center_end_y; ++y) {
        uint8_t *drow = dst->data + (size_t)y * dst->stride;
        blur_vertical_grayscale_sse2_center_row(temp, drow, y, width, kernel_f, kernel_v, radius);
    }
    
    IMGPROC_OMP_PARALLEL_FOR
    for (int y = bottom_start; y < height; ++y) {
        uint8_t *drow = dst->data + (size_t)y * dst->stride;
        blur_vertical_grayscale_scalar_border_row(temp, drow, y, width, height, kernel_f, radius);
    }

    _mm_free(kernel_v);
}

static void blur_vertical_scalar_row(
    const imgproc_image *temp,
    uint8_t *drow,
    int y,
    int width,
    int channels,
    int height,
    const float *kernel,
    int radius,
    int clamp_y)
{
    size_t channel_stride = (size_t)channels;

    for (int x = 0; x < width; ++x) {
        for (int c = 0; c < channels; ++c) {
            float sum = 0.0f;
            size_t column_offset = (size_t)x * channel_stride + (size_t)c;

            for (int k = -radius; k <= radius; ++k) {
                int idy = y + k;
                if (clamp_y) {
                    if (idy < 0) {
                        idy = 0;
                    } else if (idy >= height) {
                        idy = height - 1;
                    }
                }
                sum += kernel[k + radius] * (float)temp->data[(size_t)idy * temp->stride + column_offset];
            }

            drow[column_offset] = clamp_to_u8(sum);
        }
    }
}

static void blur_vertical_scalar(
    const imgproc_image *temp,
    imgproc_image *dst,
    const float *kernel,
    int radius)
{
    int width = temp->width;
    int height = temp->height;
    int channels = temp->channels;

    int top_end = (radius < height) ? radius : height;
    int center_start_y = top_end;
    int center_end_y = (height - radius < center_start_y) ? center_start_y : height - radius;
    int bottom_start = (center_end_y > top_end) ? center_end_y : top_end;

    for (int y = 0; y < top_end; ++y) {
        uint8_t *drow = dst->data + (size_t)y * dst->stride;
        blur_vertical_scalar_row(temp, drow, y, width, channels, height, kernel, radius, 1);
    }

    for (int y = center_start_y; y < center_end_y; ++y) {
        uint8_t *drow = dst->data + (size_t)y * dst->stride;
        blur_vertical_scalar_row(temp, drow, y, width, channels, height, kernel, radius, 0);
    }

    for (int y = bottom_start; y < height; ++y) {
        uint8_t *drow = dst->data + (size_t)y * dst->stride;
        blur_vertical_scalar_row(temp, drow, y, width, channels, height, kernel, radius, 1);
    }
}

static void blur_horizontal_scalar(
    const imgproc_image *src,
    imgproc_image *temp,
    const float *kernel,
    int radius)
{
    for (int y = 0; y < src->height; ++y) {
        const uint8_t *srow = src->data + (size_t)y * src->stride;
        uint8_t *trow = temp->data + (size_t)y * temp->stride;
        blur_horizontal_scalar_row(srow, trow, src->width, src->channels, kernel, radius);
    }
}

static void blur_grayscale_sse2(
    const imgproc_image *src,
    imgproc_image *temp,
    imgproc_image *dst,
    const float *kernel,
    int radius)
{
    blur_horizontal_grayscale_sse2(src, temp, kernel, radius);
    blur_vertical_grayscale_sse2(temp, dst, kernel, radius);
}

int imgproc_gaussian_blur_sse2(const imgproc_image *src, imgproc_image *dst, int kernel_size, float sigma)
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

    float *kernel = create_gaussian_kernel(kernel_size, sigma);
    if (!kernel) {
        return -1;
    }

    int radius = kernel_size / 2;

    int rc = blur_gaussian_image(src, dst, kernel, radius, blur_grayscale_sse2);
    free(kernel);
    return rc;
}
