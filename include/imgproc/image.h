#ifndef IMGPROC_IMAGE_H
#define IMGPROC_IMAGE_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
  int width;
  int height;
  int channels;
  size_t stride;
  uint8_t *data;
} imgproc_image;

imgproc_image *imgproc_image_create(int width, int height, int channels);
imgproc_image *imgproc_image_clone(const imgproc_image *src);
void imgproc_image_free(imgproc_image *image);

#endif
