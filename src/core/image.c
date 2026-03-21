#include "imgproc/image.h"

#include <stdlib.h>
#include <string.h>

static int valid_shape(int width, int height, int channels) {
  return width > 0 && height > 0 && (channels == 1 || channels == 3);
}

imgproc_image *imgproc_image_create(int width, int height, int channels) {
  if (!valid_shape(width, height, channels)) {
    return NULL;
  }

  imgproc_image *img = (imgproc_image *)calloc(1, sizeof(*img));
  if (!img) {
    return NULL;
  }

  img->width = width;
  img->height = height;
  img->channels = channels;
  img->stride = (size_t)width * (size_t)channels;

  size_t bytes = img->stride * (size_t)height;
  img->data = (uint8_t *)malloc(bytes);
  if (!img->data) {
    free(img);
    return NULL;
  }

  memset(img->data, 0, bytes);
  return img;
}

imgproc_image *imgproc_image_clone(const imgproc_image *src) {
  if (!src || !src->data) {
    return NULL;
  }

  imgproc_image *dst = imgproc_image_create(src->width, src->height, src->channels);
  if (!dst) {
    return NULL;
  }

  size_t bytes = src->stride * (size_t)src->height;
  memcpy(dst->data, src->data, bytes);
  return dst;
}

void imgproc_image_free(imgproc_image *image) {
  if (!image) {
    return;
  }
  free(image->data);
  free(image);
}
