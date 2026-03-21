#include "imgproc/imgproc.h"

#include <stdio.h>
#include <stdlib.h>

static void fill_random(imgproc_image *img) {
  for (int y = 0; y < img->height; ++y) {
    for (int x = 0; x < (int)img->stride; ++x) {
      img->data[(size_t)y * img->stride + (size_t)x] = (unsigned char)(rand() & 255);
    }
  }
}

int main(void) {
  const int width = 1920;
  const int height = 1080;
  const int iters = 25;
  const int kernel_size = 5;
  const float sigma = 1.2f;
  uint8_t workspace[16384];
  imgproc_context ctx = {
    .data = workspace,
    .size = sizeof(workspace)
  };

  imgproc_image *src = imgproc_image_create(width, height, 1);
  imgproc_image *dst = imgproc_image_create(width, height, 1);
  if (!src || !dst) {
    imgproc_image_free(src);
    imgproc_image_free(dst);
    return 1;
  }

  fill_random(src);

  double t0 = imgproc_now_ms();
  for (int i = 0; i < iters; ++i) {
    if (imgproc_gaussian_blur(src, dst, kernel_size, sigma, &ctx) != 0) {
      imgproc_image_free(src);
      imgproc_image_free(dst);
      return 1;
    }
  }
  double t1 = imgproc_now_ms();

  printf("gaussian_blur %dx%d x %d (k=%d sigma=%.2f): total=%.3f ms avg=%.3f ms\n",
         width,
         height,
         iters,
         kernel_size,
         sigma,
         t1 - t0,
         (t1 - t0) / (double)iters);

  imgproc_image_free(src);
  imgproc_image_free(dst);
  return 0;
}