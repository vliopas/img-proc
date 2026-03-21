#include "imgproc/imgproc.h"

#include <stdio.h>
#include <string.h>

#define EXPECT_TRUE(x) do { \
  if (!(x)) { \
    fprintf(stderr, "EXPECT_TRUE failed at %s:%d\n", __FILE__, __LINE__); \
    return 1; \
  } \
} while (0)

static int images_equal(const imgproc_image *a, const imgproc_image *b)
{
  if (!a || !b || !a->data || !b->data) {
    return 0;
  }
  if (a->width != b->width || a->height != b->height || a->channels != b->channels) {
    return 0;
  }

  const size_t row_bytes = (size_t)a->width * (size_t)a->channels;
  for (int y = 0; y < a->height; ++y) {
    const uint8_t *ra = a->data + (size_t)y * a->stride;
    const uint8_t *rb = b->data + (size_t)y * b->stride;
    if (memcmp(ra, rb, row_bytes) != 0) {
      return 0;
    }
  }

  return 1;
}

typedef enum {
  OP_GRAYSCALE,
  OP_GAUSSIAN,
  OP_SOBEL,
  OP_OPENING,
  OP_HIST_EQ
} golden_op;

typedef struct {
  const char *name;
  const char *input_path;
  const char *expected_path;
  golden_op op;
  int kernel;
  float sigma;
} golden_case;

static int run_case(const golden_case *tc)
{
  uint8_t workspace[16384];
  imgproc_context ctx = {
    .data = workspace,
    .size = sizeof(workspace)
  };

  imgproc_image *src = imgproc_load_image(tc->input_path);
  imgproc_image *expected = imgproc_load_image(tc->expected_path);
  EXPECT_TRUE(src && expected);

  imgproc_image *dst = NULL;
  int rc = -1;

  switch (tc->op) {
    case OP_GRAYSCALE:
      dst = imgproc_image_create(src->width, src->height, 1);
      EXPECT_TRUE(dst);
      rc = imgproc_grayscale(src, dst, NULL);
      break;
    case OP_GAUSSIAN:
      dst = imgproc_image_create(src->width, src->height, src->channels);
      EXPECT_TRUE(dst);
      rc = imgproc_gaussian_blur(src, dst, tc->kernel, tc->sigma, &ctx);
      break;
    case OP_SOBEL:
      dst = imgproc_image_create(src->width, src->height, 1);
      EXPECT_TRUE(dst);
      rc = imgproc_sobel_edge_detect(src, dst, NULL);
      break;
    case OP_OPENING:
      dst = imgproc_image_create(src->width, src->height, src->channels);
      EXPECT_TRUE(dst);
      rc = imgproc_opening(src, dst, NULL, NULL);
      break;
    case OP_HIST_EQ:
      dst = imgproc_image_create(src->width, src->height, src->channels);
      EXPECT_TRUE(dst);
      rc = imgproc_histogram_equalization(src, dst, NULL);
      break;
    default:
      EXPECT_TRUE(0);
  }

  EXPECT_TRUE(rc == 0);
  if (!images_equal(dst, expected)) {
    fprintf(stderr, "Golden mismatch in case: %s\n", tc->name);
    imgproc_image_free(dst);
    imgproc_image_free(src);
    imgproc_image_free(expected);
    return 1;
  }

  imgproc_image_free(dst);
  imgproc_image_free(src);
  imgproc_image_free(expected);
  return 0;
}

int main(void)
{
  const golden_case cases[] = {
    {
      .name = "grayscale_rgb_8x8",
      .input_path = "tests/golden/input_rgb_8x8.ppm",
      .expected_path = "tests/golden/expected_grayscale_8x8.pgm",
      .op = OP_GRAYSCALE,
      .kernel = 0,
      .sigma = 0.0f,
    },
    {
      .name = "gaussian_rgb_8x8_k5_s1p2",
      .input_path = "tests/golden/input_rgb_8x8.ppm",
      .expected_path = "tests/golden/expected_gaussian_8x8.ppm",
      .op = OP_GAUSSIAN,
      .kernel = 5,
      .sigma = 1.2f,
    },
    {
      .name = "sobel_rgb_8x8",
      .input_path = "tests/golden/input_rgb_8x8.ppm",
      .expected_path = "tests/golden/expected_sobel_8x8.pgm",
      .op = OP_SOBEL,
      .kernel = 0,
      .sigma = 0.0f,
    },
    {
      .name = "opening_binary_8x8",
      .input_path = "tests/golden/input_binary_8x8.pgm",
      .expected_path = "tests/golden/expected_opening_8x8.pgm",
      .op = OP_OPENING,
      .kernel = 0,
      .sigma = 0.0f,
    },
    {
      .name = "hist_eq_rgb_8x8",
      .input_path = "tests/golden/input_rgb_8x8.ppm",
      .expected_path = "tests/golden/expected_hist_eq_8x8.ppm",
      .op = OP_HIST_EQ,
      .kernel = 0,
      .sigma = 0.0f,
    },
  };

  const size_t count = sizeof(cases) / sizeof(cases[0]);
  for (size_t i = 0; i < count; ++i) {
    if (run_case(&cases[i]) != 0) {
      return 1;
    }
  }

  printf("All golden tests passed.\n");
  return 0;
}
