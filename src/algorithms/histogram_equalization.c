#include "imgproc/algorithms.h"

#include <stddef.h>
#include <stdlib.h>

#define HISTOGRAM_SIZE 256

static int compute_histogram_gray(const imgproc_image *src, int histogram[HISTOGRAM_SIZE])
{
    if (!src || !src->data || src->channels != 1) {
        return -1;
    }

    for (int i = 0; i < HISTOGRAM_SIZE; ++i) {
        histogram[i] = 0;
    }

    for (int y = 0; y < src->height; ++y) {
        const uint8_t *row = src->data + (size_t)y * src->stride;
        for (int x = 0; x < src->width; ++x) {
            histogram[row[x]]++;
        }
    }

    return 0;
}

static int compute_histogram_luminance_rgb(const imgproc_image *src, int histogram[HISTOGRAM_SIZE])
{
    if (!src || !src->data || src->channels != 3) {
        return -1;
    }

    for (int i = 0; i < HISTOGRAM_SIZE; ++i) {
        histogram[i] = 0;
    }

    for (int y = 0; y < src->height; ++y) {
        const uint8_t *row = src->data + (size_t)y * src->stride;
        for (int x = 0; x < src->width; ++x) {
            const size_t idx = (size_t)x * 3U;
            const int r = row[idx + 0];
            const int g = row[idx + 1];
            const int b = row[idx + 2];
            const int y_luma = (77 * r + 150 * g + 29 * b) >> 8;
            histogram[y_luma]++;
        }
    }

    return 0;
}

static uint8_t clamp_u8_from_int(int value)
{
    if (value < 0) {
        return 0;
    }
    if (value > 255) {
        return 255;
    }
    return (uint8_t)value;
}

static void build_equalization_lut(const int histogram[HISTOGRAM_SIZE], int total_pixels, uint8_t lut[HISTOGRAM_SIZE])
{
    int cdf_min = 0;
    int cumulative = 0;

    for (int i = 0; i < HISTOGRAM_SIZE; ++i) {
        cumulative += histogram[i];
        if (cdf_min == 0 && cumulative > 0) {
            cdf_min = cumulative;
        }
    }

    if (cdf_min == 0 || total_pixels <= cdf_min) {
        for (int i = 0; i < HISTOGRAM_SIZE; ++i) {
            lut[i] = (uint8_t)i;
        }
        return;
    }

    cumulative = 0;
    const int denom = total_pixels - cdf_min;
    for (int i = 0; i < HISTOGRAM_SIZE; ++i) {
        cumulative += histogram[i];
        const int num = cumulative - cdf_min;
        if (num <= 0) {
            lut[i] = 0;
        } else {
            lut[i] = clamp_u8_from_int((num * 255 + (denom / 2)) / denom);
        }
    }
}

static void apply_equalization_gray(const imgproc_image *src, imgproc_image *dst, const uint8_t lut[HISTOGRAM_SIZE])
{
    for (int y = 0; y < src->height; ++y) {
        const uint8_t *src_row = src->data + (size_t)y * src->stride;
        uint8_t *dst_row = dst->data + (size_t)y * dst->stride;
        for (int x = 0; x < src->width; ++x) {
            dst_row[x] = lut[src_row[x]];
        }
    }
}

static void apply_equalization_rgb_luminance(const imgproc_image *src,
                                             imgproc_image *dst,
                                             const uint8_t lut[HISTOGRAM_SIZE])
{
    for (int y = 0; y < src->height; ++y) {
        const uint8_t *src_row = src->data + (size_t)y * src->stride;
        uint8_t *dst_row = dst->data + (size_t)y * dst->stride;
        for (int x = 0; x < src->width; ++x) {
            const size_t idx = (size_t)x * 3U;
            const int r = src_row[idx + 0];
            const int g = src_row[idx + 1];
            const int b = src_row[idx + 2];
            const int y_old = (77 * r + 150 * g + 29 * b) >> 8;
            const int y_new = lut[y_old];

            if (y_old <= 0) {
                dst_row[idx + 0] = (uint8_t)y_new;
                dst_row[idx + 1] = (uint8_t)y_new;
                dst_row[idx + 2] = (uint8_t)y_new;
                continue;
            }

            const int scale_q12 = (y_new << 12) / y_old;
            dst_row[idx + 0] = clamp_u8_from_int((r * scale_q12 + 2048) >> 12);
            dst_row[idx + 1] = clamp_u8_from_int((g * scale_q12 + 2048) >> 12);
            dst_row[idx + 2] = clamp_u8_from_int((b * scale_q12 + 2048) >> 12);
        }
    }
}

int imgproc_histogram_equalization(const imgproc_image *src, imgproc_image *dst, imgproc_context *ctx)
{
    (void)ctx;
    if (!src || !dst || !src->data || !dst->data) {
        return -1;
    }
    if (src->width != dst->width || src->height != dst->height) {
        return -1;
    }
    if (src->channels != dst->channels) {
        return -1;
    }
    if (src->channels != 1 && src->channels != 3) {
        return -1;
    }

    if (src == dst) {
        return -1;
    }

    const int total_pixels = src->width * src->height;
    if (total_pixels <= 0) {
        return -1;
    }

    int histogram[HISTOGRAM_SIZE];
    uint8_t lut[HISTOGRAM_SIZE];

    if (src->channels == 1) {
        if (compute_histogram_gray(src, histogram) != 0) {
            return -1;
        }
        build_equalization_lut(histogram, total_pixels, lut);
        apply_equalization_gray(src, dst, lut);
        return 0;
    }

    if (compute_histogram_luminance_rgb(src, histogram) != 0) {
        return -1;
    }

    build_equalization_lut(histogram, total_pixels, lut);
    apply_equalization_rgb_luminance(src, dst, lut);
    return 0;
}
