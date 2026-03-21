#ifndef IMGPROC_SIMD_GAUSSIAN_BLUR_COMMON_H
#define IMGPROC_SIMD_GAUSSIAN_BLUR_COMMON_H

#include "imgproc/algorithms.h"

#include <stddef.h>
#include <stdint.h>

typedef void (*blur_gaussian_gray_fn)(
    const imgproc_image *src,
    imgproc_image *temp,
    imgproc_image *dst,
    const float *kernel,
    int radius);

static inline void blur_split_channel_row(
    const uint8_t *src_row,
    uint8_t *dst_row,
    int width,
    int channels,
    int channel_index)
{
    size_t channel_stride = (size_t)channels;
    for (int x = 0; x < width; ++x) {
        dst_row[(size_t)x] = src_row[(size_t)x * channel_stride + (size_t)channel_index];
    }
}

static inline void blur_split_channel_image(
    const imgproc_image *src,
    imgproc_image *dst,
    int channel_index)
{
    for (int y = 0; y < src->height; ++y) {
        const uint8_t *src_row = src->data + (size_t)y * src->stride;
        uint8_t *dst_row = dst->data + (size_t)y * dst->stride;
        blur_split_channel_row(src_row, dst_row, src->width, src->channels, channel_index);
    }
}

static inline void blur_merge_channel_row(
    const uint8_t *src_row,
    uint8_t *dst_row,
    int width,
    int channels,
    int channel_index)
{
    size_t channel_stride = (size_t)channels;
    for (int x = 0; x < width; ++x) {
        dst_row[(size_t)x * channel_stride + (size_t)channel_index] = src_row[(size_t)x];
    }
}

static inline void blur_merge_channel_image(
    const imgproc_image *src,
    imgproc_image *dst,
    int channel_index)
{
    for (int y = 0; y < dst->height; ++y) {
        const uint8_t *src_row = src->data + (size_t)y * src->stride;
        uint8_t *dst_row = dst->data + (size_t)y * dst->stride;
        blur_merge_channel_row(src_row, dst_row, dst->width, dst->channels, channel_index);
    }
}

static inline int blur_gaussian_channels_planar(
    const imgproc_image *src,
    imgproc_image *dst,
    const float *kernel,
    int radius,
    blur_gaussian_gray_fn blur_gray)
{
    int rc = -1;
    imgproc_image *plane_src = imgproc_image_create(src->width, src->height, 1);
    imgproc_image *plane_tmp = imgproc_image_create(src->width, src->height, 1);
    imgproc_image *plane_dst = imgproc_image_create(src->width, src->height, 1);
    if (!plane_src || !plane_tmp || !plane_dst) {
        imgproc_image_free(plane_src);
        imgproc_image_free(plane_tmp);
        imgproc_image_free(plane_dst);
        return -1;
    }

    for (int channel = 0; channel < 3; ++channel) {
        blur_split_channel_image(src, plane_src, channel);
        blur_gray(plane_src, plane_tmp, plane_dst, kernel, radius);
        blur_merge_channel_image(plane_dst, dst, channel);
    }

    imgproc_image_free(plane_src);
    imgproc_image_free(plane_tmp);
    imgproc_image_free(plane_dst);
    rc = 0;
    return rc;
}

static inline int blur_gaussian_image(
    const imgproc_image *src,
    imgproc_image *dst,
    const float *kernel,
    int radius,
    blur_gaussian_gray_fn blur_gray)
{
    if (src->channels == 1) {
        imgproc_image *temp = imgproc_image_create(src->width, src->height, 1);
        if (!temp) {
            return -1;
        }

        blur_gray(src, temp, dst, kernel, radius);
        imgproc_image_free(temp);
        return 0;
    }

    if (src->channels == 3) {
        return blur_gaussian_channels_planar(src, dst, kernel, radius, blur_gray);
    }

    return -1;
}

#endif