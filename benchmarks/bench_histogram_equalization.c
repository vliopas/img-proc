#include "imgproc/imgproc.h"

#include <stdio.h>
#include <stdlib.h>

static void fill_random_grayscale(imgproc_image *img) {
  for (int y = 0; y < img->height; ++y) {
    uint8_t *row = img->data + (size_t)y * img->stride;
    for (int x = 0; x < img->width; ++x) {
      row[x] = (uint8_t)(rand() & 0xFF);
    }
  }
}

int main(void) {
  const int width = 1920;
  const int height = 1080;
  const int iters = 100;
  uint8_t workspace[16384];
  imgproc_context ctx = {
    .data = workspace,
    .size = sizeof(workspace),
    .flags = 0u
  };

  imgproc_image *src = imgproc_image_create(width, height, 1);
  imgproc_image *dst = imgproc_image_create(width, height, 1);
  if (!src || !dst) {
    imgproc_image_free(src);
    imgproc_image_free(dst);
    return 1;
  }

  srand(12345);
  fill_random_grayscale(src);

  double t0 = imgproc_now_ms();
  for (int i = 0; i < iters; ++i) {
    if (imgproc_histogram_equalization(src, dst, &ctx) != 0) {
      imgproc_image_free(src);
      imgproc_image_free(dst);
      return 1;
    }
  }
  double t1 = imgproc_now_ms();

  printf("histogram_equalization %dx%d x %d: total=%.3f ms avg=%.3f ms\n",
         width,
         height,
         iters,
         t1 - t0,
         (t1 - t0) / (double)iters);

  imgproc_image_free(src);
  imgproc_image_free(dst);
  return 0;
}
