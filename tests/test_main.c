#include "imgproc/imgproc.h"

#include <stdlib.h>
#include <stddef.h>
#include <stdio.h>

#if defined(IMGPROC_ENABLE_SIMD)
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
int imgproc_grayscale_avx2(const imgproc_image *src, imgproc_image *dst);
int imgproc_grayscale_sse2(const imgproc_image *src, imgproc_image *dst);
#define TEST_CAN_QUERY_X86_CPU_FEATURES 1
#else
#define TEST_CAN_QUERY_X86_CPU_FEATURES 0
#endif
#endif

#define EXPECT_TRUE(x) do { \
  if (!(x)) { \
    fprintf(stderr, "EXPECT_TRUE failed at %s:%d\\n", __FILE__, __LINE__); \
    return 1; \
  } \
} while (0)

static uint32_t lcg_next(uint32_t *state) {
  *state = (*state * 1664525u) + 1013904223u;
  return *state;
}

static void grayscale_scalar_reference(const imgproc_image *src, imgproc_image *dst) {
  if (src->channels == 1) {
    for (int y = 0; y < src->height; ++y) {
      const uint8_t *s = src->data + (size_t)y * src->stride;
      uint8_t *d = dst->data + (size_t)y * dst->stride;
      for (int x = 0; x < src->width; ++x) {
        d[x] = s[x];
      }
    }
    return;
  }

  for (int y = 0; y < src->height; ++y) {
    const uint8_t *s = src->data + (size_t)y * src->stride;
    uint8_t *d = dst->data + (size_t)y * dst->stride;
    for (int x = 0; x < src->width; ++x) {
      size_t idx = (size_t)x * 3U;
      int r = s[idx + 0];
      int g = s[idx + 1];
      int b = s[idx + 2];
      int gray = (77 * r + 150 * g + 29 * b) >> 8;
      d[x] = (uint8_t)gray;
    }
  }
}

static int buffers_match(const imgproc_image *a, const imgproc_image *b) {
  if (!a || !b) {
    return 0;
  }
  if (a->width != b->width || a->height != b->height || a->channels != b->channels) {
    return 0;
  }

  const size_t row_bytes = (size_t)a->width * (size_t)a->channels;
  for (int y = 0; y < a->height; ++y) {
    const uint8_t *pa = a->data + (size_t)y * a->stride;
    const uint8_t *pb = b->data + (size_t)y * b->stride;
    for (size_t i = 0; i < row_bytes; ++i) {
      if (pa[i] != pb[i]) {
        return 0;
      }
    }
  }
  return 1;
}

static int test_grayscale_simd_equivalence(void) {
#if !defined(IMGPROC_ENABLE_SIMD)
  return 0;
#elif !TEST_CAN_QUERY_X86_CPU_FEATURES
  return 0;
#else
  const int width = 53;
  const int height = 19;
  uint32_t rng = 0xC0FFEEu;

  imgproc_image *src_rgb = imgproc_image_create(width, height, 3);
  imgproc_image *src_gray = imgproc_image_create(width, height, 1);
  imgproc_image *ref_rgb = imgproc_image_create(width, height, 1);
  imgproc_image *ref_gray = imgproc_image_create(width, height, 1);
  imgproc_image *out_sse2 = imgproc_image_create(width, height, 1);
  imgproc_image *out_avx2 = imgproc_image_create(width, height, 1);
  EXPECT_TRUE(src_rgb && src_gray && ref_rgb && ref_gray && out_sse2 && out_avx2);

  for (int y = 0; y < height; ++y) {
    uint8_t *prgb = src_rgb->data + (size_t)y * src_rgb->stride;
    uint8_t *pgray = src_gray->data + (size_t)y * src_gray->stride;
    for (int x = 0; x < width; ++x) {
      size_t idx = (size_t)x * 3U;
      prgb[idx + 0] = (uint8_t)(lcg_next(&rng) & 0xFFu);
      prgb[idx + 1] = (uint8_t)(lcg_next(&rng) & 0xFFu);
      prgb[idx + 2] = (uint8_t)(lcg_next(&rng) & 0xFFu);
      pgray[x] = (uint8_t)(lcg_next(&rng) & 0xFFu);
    }
  }

  grayscale_scalar_reference(src_rgb, ref_rgb);
  grayscale_scalar_reference(src_gray, ref_gray);

  if (__builtin_cpu_supports("sse2")) {
    EXPECT_TRUE(imgproc_grayscale_sse2(src_rgb, out_sse2) == 0);
    EXPECT_TRUE(buffers_match(ref_rgb, out_sse2));
    EXPECT_TRUE(imgproc_grayscale_sse2(src_gray, out_sse2) == 0);
    EXPECT_TRUE(buffers_match(ref_gray, out_sse2));
  } else {
    printf("Skipping SSE2 equivalence test (CPU lacks SSE2 support).\n");
  }

  if (__builtin_cpu_supports("avx2")) {
    EXPECT_TRUE(imgproc_grayscale_avx2(src_rgb, out_avx2) == 0);
    EXPECT_TRUE(buffers_match(ref_rgb, out_avx2));
    EXPECT_TRUE(imgproc_grayscale_avx2(src_gray, out_avx2) == 0);
    EXPECT_TRUE(buffers_match(ref_gray, out_avx2));
  } else {
    printf("Skipping AVX2 equivalence test (CPU lacks AVX2 support).\n");
  }

  imgproc_image_free(src_rgb);
  imgproc_image_free(src_gray);
  imgproc_image_free(ref_rgb);
  imgproc_image_free(ref_gray);
  imgproc_image_free(out_sse2);
  imgproc_image_free(out_avx2);
  return 0;
#endif
}

static int test_grayscale_edge_dimensions_and_tails(void) {
  const int widths[] = {1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 53};
  const int heights[] = {1, 2, 5};

  for (size_t wi = 0; wi < sizeof(widths) / sizeof(widths[0]); ++wi) {
    for (size_t hi = 0; hi < sizeof(heights) / sizeof(heights[0]); ++hi) {
      for (int channels = 1; channels <= 3; channels += 2) {
        const int width = widths[wi];
        const int height = heights[hi];
        uint32_t rng = 0x12345678u ^ (uint32_t)width ^ ((uint32_t)height << 8) ^ ((uint32_t)channels << 16);

        imgproc_image *src = imgproc_image_create(width, height, channels);
        imgproc_image *dst = imgproc_image_create(width, height, 1);
        imgproc_image *ref = imgproc_image_create(width, height, 1);
        EXPECT_TRUE(src && dst && ref);

        for (int y = 0; y < height; ++y) {
          uint8_t *ps = src->data + (size_t)y * src->stride;
          if (channels == 1) {
            for (int x = 0; x < width; ++x) {
              ps[x] = (uint8_t)(lcg_next(&rng) & 0xFFu);
            }
          } else {
            for (int x = 0; x < width; ++x) {
              size_t idx = (size_t)x * 3U;
              ps[idx + 0] = (uint8_t)(lcg_next(&rng) & 0xFFu);
              ps[idx + 1] = (uint8_t)(lcg_next(&rng) & 0xFFu);
              ps[idx + 2] = (uint8_t)(lcg_next(&rng) & 0xFFu);
            }
          }
        }

        grayscale_scalar_reference(src, ref);
        EXPECT_TRUE(imgproc_grayscale(src, dst, NULL) == 0);
        EXPECT_TRUE(buffers_match(ref, dst));

        imgproc_image_free(src);
        imgproc_image_free(dst);
        imgproc_image_free(ref);
      }
    }
  }

  return 0;
}

static int test_grayscale_stride_padding(void) {
  const int width = 17;
  const int height = 4;
  const size_t src_stride = (size_t)width * 3U + 5U;
  const size_t dst_stride = (size_t)width + 7U;
  const size_t src_bytes = src_stride * (size_t)height;
  const size_t dst_bytes = dst_stride * (size_t)height;

  uint8_t *src_data = (uint8_t *)malloc(src_bytes);
  uint8_t *dst_data = (uint8_t *)malloc(dst_bytes);
  uint8_t *ref_data = (uint8_t *)malloc(dst_bytes);
  EXPECT_TRUE(src_data && dst_data && ref_data);

  for (size_t i = 0; i < src_bytes; ++i) {
    src_data[i] = 0xAA;
  }
  for (size_t i = 0; i < dst_bytes; ++i) {
    dst_data[i] = 0xDD;
    ref_data[i] = 0xDD;
  }

  uint32_t rng = 0xA55A5AA5u;
  for (int y = 0; y < height; ++y) {
    uint8_t *row = src_data + (size_t)y * src_stride;
    for (int x = 0; x < width; ++x) {
      size_t idx = (size_t)x * 3U;
      row[idx + 0] = (uint8_t)(lcg_next(&rng) & 0xFFu);
      row[idx + 1] = (uint8_t)(lcg_next(&rng) & 0xFFu);
      row[idx + 2] = (uint8_t)(lcg_next(&rng) & 0xFFu);
    }
  }

  imgproc_image src = {
    .width = width,
    .height = height,
    .channels = 3,
    .stride = src_stride,
    .data = src_data,
  };
  imgproc_image dst = {
    .width = width,
    .height = height,
    .channels = 1,
    .stride = dst_stride,
    .data = dst_data,
  };
  imgproc_image ref = {
    .width = width,
    .height = height,
    .channels = 1,
    .stride = dst_stride,
    .data = ref_data,
  };

  grayscale_scalar_reference(&src, &ref);
  EXPECT_TRUE(imgproc_grayscale(&src, &dst, NULL) == 0);
  EXPECT_TRUE(buffers_match(&ref, &dst));

  for (int y = 0; y < height; ++y) {
    const uint8_t *pd = dst_data + (size_t)y * dst_stride;
    const uint8_t *pr = ref_data + (size_t)y * dst_stride;
    for (size_t i = (size_t)width; i < dst_stride; ++i) {
      EXPECT_TRUE(pd[i] == 0xDD);
      EXPECT_TRUE(pr[i] == 0xDD);
    }
  }

  free(src_data);
  free(dst_data);
  free(ref_data);
  return 0;
}

static int test_grayscale_rgb(void) {
  imgproc_image *src = imgproc_image_create(2, 1, 3);
  imgproc_image *dst = imgproc_image_create(2, 1, 1);
  EXPECT_TRUE(src && dst);

  src->data[0] = 255; src->data[1] = 0; src->data[2] = 0;
  src->data[3] = 0; src->data[4] = 255; src->data[5] = 0;

  EXPECT_TRUE(imgproc_grayscale(src, dst, NULL) == 0);
  EXPECT_TRUE(dst->data[0] > 70 && dst->data[0] < 90);
  EXPECT_TRUE(dst->data[1] > 140 && dst->data[1] < 170);

  imgproc_image_free(src);
  imgproc_image_free(dst);
  return 0;
}

static int test_gaussian_blur(void) {
  imgproc_image *src = imgproc_image_create(5, 5, 1);
  imgproc_image *dst = imgproc_image_create(5, 5, 1);
  uint8_t workspace[16384];
  imgproc_context ctx = {
    .data = workspace,
    .size = sizeof(workspace)
  };
  EXPECT_TRUE(src && dst);

  for (int i = 0; i < 25; ++i) {
    src->data[i] = (i == 12) ? 255 : 0;
  }

  EXPECT_TRUE(imgproc_gaussian_blur(src, dst, 3, 1.0f, &ctx) == 0);
  EXPECT_TRUE(dst->data[12] < 255 && dst->data[12] > 0);
  EXPECT_TRUE(dst->data[12] > dst->data[11]);
  EXPECT_TRUE(dst->data[11] == dst->data[13]);
  EXPECT_TRUE(dst->data[7] == dst->data[17]);

  int sum = 0;
  for (int i = 0; i < 25; ++i) {
    sum += dst->data[i];
  }
  EXPECT_TRUE(sum >= 240 && sum <= 270);
  
  imgproc_image_free(src);
  imgproc_image_free(dst);
  return 0;
}

static int test_gaussian_blur_invalid_args(void) {
  imgproc_image *src = imgproc_image_create(5, 5, 1);
  imgproc_image *dst = imgproc_image_create(5, 5, 1);
  uint8_t workspace[16384];
  imgproc_context ctx = {
    .data = workspace,
    .size = sizeof(workspace)
  };
  EXPECT_TRUE(src && dst);

  EXPECT_TRUE(imgproc_gaussian_blur(src, dst, 4, 1.0f, &ctx) == -1);
  EXPECT_TRUE(imgproc_gaussian_blur(src, dst, 3, 0.0f, &ctx) == -1);

  imgproc_image *dst_rgb = imgproc_image_create(5, 5, 3);
  EXPECT_TRUE(dst_rgb);
  EXPECT_TRUE(imgproc_gaussian_blur(src, dst_rgb, 3, 1.0f, &ctx) == -1);

  EXPECT_TRUE(imgproc_gaussian_blur(NULL, dst, 3, 1.0f, &ctx) == -1);

  imgproc_image_free(src);
  imgproc_image_free(dst);
  imgproc_image_free(dst_rgb);
  return 0;
}

static int test_histogram_equalization_gray_constant(void) {
  imgproc_image *src = imgproc_image_create(8, 8, 1);
  imgproc_image *dst = imgproc_image_create(8, 8, 1);
  EXPECT_TRUE(src && dst);

  for (int i = 0; i < 64; ++i) {
    src->data[i] = 77;
  }

  EXPECT_TRUE(imgproc_histogram_equalization(src, dst, NULL) == 0);
  for (int i = 0; i < 64; ++i) {
    EXPECT_TRUE(dst->data[i] == 77);
  }

  imgproc_image_free(src);
  imgproc_image_free(dst);
  return 0;
}

static int test_histogram_equalization_gray_stretches_range(void) {
  imgproc_image *src = imgproc_image_create(4, 1, 1);
  imgproc_image *dst = imgproc_image_create(4, 1, 1);
  EXPECT_TRUE(src && dst);

  src->data[0] = 10;
  src->data[1] = 20;
  src->data[2] = 20;
  src->data[3] = 200;

  EXPECT_TRUE(imgproc_histogram_equalization(src, dst, NULL) == 0);
  EXPECT_TRUE(dst->data[0] == 0);
  EXPECT_TRUE(dst->data[1] == dst->data[2]);
  EXPECT_TRUE(dst->data[1] > 0 && dst->data[1] < 255);
  EXPECT_TRUE(dst->data[3] == 255);

  imgproc_image_free(src);
  imgproc_image_free(dst);
  return 0;
}

static int test_histogram_equalization_rgb_preserves_neutral_gray(void) {
  imgproc_image *src_rgb = imgproc_image_create(4, 1, 3);
  imgproc_image *src_gray = imgproc_image_create(4, 1, 1);
  imgproc_image *dst_rgb = imgproc_image_create(4, 1, 3);
  imgproc_image *dst_gray = imgproc_image_create(4, 1, 1);
  EXPECT_TRUE(src_rgb && src_gray && dst_rgb && dst_gray);

  const uint8_t values[4] = {16, 64, 128, 220};
  for (int x = 0; x < 4; ++x) {
    const size_t idx = (size_t)x * 3U;
    src_rgb->data[idx + 0] = values[x];
    src_rgb->data[idx + 1] = values[x];
    src_rgb->data[idx + 2] = values[x];
    src_gray->data[x] = values[x];
  }

  EXPECT_TRUE(imgproc_histogram_equalization(src_rgb, dst_rgb, NULL) == 0);
  EXPECT_TRUE(imgproc_histogram_equalization(src_gray, dst_gray, NULL) == 0);

  for (int x = 0; x < 4; ++x) {
    const size_t idx = (size_t)x * 3U;
    EXPECT_TRUE(dst_rgb->data[idx + 0] == dst_rgb->data[idx + 1]);
    EXPECT_TRUE(dst_rgb->data[idx + 1] == dst_rgb->data[idx + 2]);
    EXPECT_TRUE(dst_rgb->data[idx + 0] == dst_gray->data[x]);
  }

  imgproc_image_free(src_rgb);
  imgproc_image_free(src_gray);
  imgproc_image_free(dst_rgb);
  imgproc_image_free(dst_gray);
  return 0;
}

static int test_histogram_equalization_invalid_args(void) {
  imgproc_image *gray = imgproc_image_create(4, 4, 1);
  imgproc_image *gray_out = imgproc_image_create(4, 4, 1);
  imgproc_image *rgb = imgproc_image_create(4, 4, 3);
  imgproc_image *rgb_out = imgproc_image_create(4, 4, 3);
  imgproc_image *small = imgproc_image_create(3, 4, 1);
  EXPECT_TRUE(gray && gray_out && rgb && rgb_out && small);

  EXPECT_TRUE(imgproc_histogram_equalization(NULL, gray_out, NULL) == -1);
  EXPECT_TRUE(imgproc_histogram_equalization(gray, NULL, NULL) == -1);
  EXPECT_TRUE(imgproc_histogram_equalization(gray, rgb_out, NULL) == -1);
  EXPECT_TRUE(imgproc_histogram_equalization(gray, small, NULL) == -1);
  EXPECT_TRUE(imgproc_histogram_equalization(gray, gray, NULL) == -1);
  EXPECT_TRUE(imgproc_histogram_equalization(rgb, rgb_out, NULL) == 0);

  imgproc_image_free(gray);
  imgproc_image_free(gray_out);
  imgproc_image_free(rgb);
  imgproc_image_free(rgb_out);
  imgproc_image_free(small);
  return 0;
}

static int test_sobel_step_edge(void) {
  imgproc_image *src = imgproc_image_create(5, 5, 1);
  imgproc_image *dst = imgproc_image_create(5, 5, 1);
  EXPECT_TRUE(src && dst);

  for (int y = 0; y < 5; ++y) {
    uint8_t *row = src->data + (size_t)y * src->stride;
    row[0] = 0;
    row[1] = 0;
    row[2] = 255;
    row[3] = 255;
    row[4] = 255;
  }

  EXPECT_TRUE(imgproc_sobel_edge_detect(src, dst, NULL) == 0);
  EXPECT_TRUE(dst->data[0] == 0);
  EXPECT_TRUE(dst->data[4] == 0);
  EXPECT_TRUE(dst->data[2] == 255);
  EXPECT_TRUE(dst->data[7] == 255);
  EXPECT_TRUE(dst->data[12] == 255);
  EXPECT_TRUE(dst->data[17] == 255);
  EXPECT_TRUE(dst->data[22] == 255);

  imgproc_image_free(src);
  imgproc_image_free(dst);
  return 0;
}

static int test_sobel_flat_image(void) {
  imgproc_image *src = imgproc_image_create(4, 4, 1);
  imgproc_image *dst = imgproc_image_create(4, 4, 1);
  EXPECT_TRUE(src && dst);

  for (int i = 0; i < 16; ++i) {
    src->data[i] = 42;
  }

  EXPECT_TRUE(imgproc_sobel_edge_detect(src, dst, NULL) == 0);
  for (int i = 0; i < 16; ++i) {
    EXPECT_TRUE(dst->data[i] == 0);
  }

  imgproc_image_free(src);
  imgproc_image_free(dst);
  return 0;
}

static int test_sobel_rgb_matches_grayscale_path(void) {
  imgproc_image *src_rgb = imgproc_image_create(3, 3, 3);
  imgproc_image *src_gray = imgproc_image_create(3, 3, 1);
  imgproc_image *dst_rgb = imgproc_image_create(3, 3, 1);
  imgproc_image *dst_gray = imgproc_image_create(3, 3, 1);
  EXPECT_TRUE(src_rgb && src_gray && dst_rgb && dst_gray);

  for (int y = 0; y < 3; ++y) {
    for (int x = 0; x < 3; ++x) {
      uint8_t gray = (x < 1) ? 0 : 255;
      src_gray->data[(size_t)y * src_gray->stride + (size_t)x] = gray;

      size_t idx = (size_t)y * src_rgb->stride + (size_t)x * 3U;
      src_rgb->data[idx + 0] = gray;
      src_rgb->data[idx + 1] = gray;
      src_rgb->data[idx + 2] = gray;
    }
  }

  EXPECT_TRUE(imgproc_sobel_edge_detect(src_rgb, dst_rgb, NULL) == 0);
  EXPECT_TRUE(imgproc_sobel_edge_detect(src_gray, dst_gray, NULL) == 0);
  EXPECT_TRUE(buffers_match(dst_rgb, dst_gray));

  imgproc_image_free(src_rgb);
  imgproc_image_free(src_gray);
  imgproc_image_free(dst_rgb);
  imgproc_image_free(dst_gray);
  return 0;
}

static int test_sobel_invalid_args(void) {
  imgproc_image *src = imgproc_image_create(5, 5, 1);
  imgproc_image *dst = imgproc_image_create(5, 5, 1);
  imgproc_image *dst_rgb = imgproc_image_create(5, 5, 3);
  EXPECT_TRUE(src && dst && dst_rgb);

  EXPECT_TRUE(imgproc_sobel_edge_detect(NULL, dst, NULL) == -1);
  EXPECT_TRUE(imgproc_sobel_edge_detect(src, NULL, NULL) == -1);
  EXPECT_TRUE(imgproc_sobel_edge_detect(src, dst_rgb, NULL) == -1);

  imgproc_image *small = imgproc_image_create(4, 5, 1);
  EXPECT_TRUE(small);
  EXPECT_TRUE(imgproc_sobel_edge_detect(src, small, NULL) == -1);

  imgproc_image_free(src);
  imgproc_image_free(dst);
  imgproc_image_free(dst_rgb);
  imgproc_image_free(small);
  return 0;
}

static int test_sobel_strict_workspace_rgb_small_buffer(void) {
  imgproc_image *src = imgproc_image_create(8, 8, 3);
  imgproc_image *dst = imgproc_image_create(8, 8, 1);
  EXPECT_TRUE(src && dst);

  for (int y = 0; y < src->height; ++y) {
    uint8_t *row = src->data + (size_t)y * src->stride;
    for (int x = 0; x < src->width; ++x) {
      size_t idx = (size_t)x * 3U;
      row[idx + 0] = (uint8_t)(x * 17 + y * 7);
      row[idx + 1] = (uint8_t)(x * 11 + y * 13);
      row[idx + 2] = (uint8_t)(x * 5 + y * 3);
    }
  }

  uint8_t workspace[32];
  imgproc_context ctx = {
    .data = workspace,
    .size = sizeof(workspace),
    .flags = IMGPROC_CTX_F_NO_HEAP_FALLBACK
  };

  EXPECT_TRUE(imgproc_sobel_edge_detect(src, dst, &ctx) == IMGPROC_ERR_WORKSPACE_TOO_SMALL);

  imgproc_image_free(src);
  imgproc_image_free(dst);
  return 0;
}

static int test_gaussian_blur_strict_workspace_small_buffer(void) {
  imgproc_image *src = imgproc_image_create(8, 8, 3);
  imgproc_image *dst = imgproc_image_create(8, 8, 3);
  EXPECT_TRUE(src && dst);

  for (int y = 0; y < src->height; ++y) {
    uint8_t *row = src->data + (size_t)y * src->stride;
    for (int x = 0; x < src->width; ++x) {
      size_t idx = (size_t)x * 3U;
      row[idx + 0] = (uint8_t)(x * 17 + y * 7);
      row[idx + 1] = (uint8_t)(x * 11 + y * 13);
      row[idx + 2] = (uint8_t)(x * 5 + y * 3);
    }
  }

  uint8_t workspace[16];
  imgproc_context ctx = {
    .data = workspace,
    .size = sizeof(workspace),
    .flags = IMGPROC_CTX_F_NO_HEAP_FALLBACK
  };

  EXPECT_TRUE(imgproc_gaussian_blur(src, dst, 5, 1.2f, &ctx) == IMGPROC_ERR_WORKSPACE_TOO_SMALL);

  imgproc_image_free(src);
  imgproc_image_free(dst);
  return 0;
}

static int test_sobel_workspace_required_helper(void) {
  imgproc_image *src_gray = imgproc_image_create(7, 5, 1);
  imgproc_image *src_rgb = imgproc_image_create(7, 5, 3);
  EXPECT_TRUE(src_gray && src_rgb);

  EXPECT_TRUE(imgproc_sobel_workspace_required(src_gray) == 0);
  EXPECT_TRUE(imgproc_sobel_workspace_required(src_rgb) == 35);

  imgproc_image_free(src_gray);
  imgproc_image_free(src_rgb);
  return 0;
}

static int erosion_reference_with_element(const imgproc_image *src,
                                          imgproc_image *dst,
                                          const imgproc_structuring_element *element) {
  if (!src || !dst || !element || !element->mask) {
    return -1;
  }
  if (src->width != dst->width || src->height != dst->height || src->channels != dst->channels) {
    return -1;
  }
  if (src->channels != 1 && src->channels != 3) {
    return -1;
  }

  for (int y = 0; y < src->height; ++y) {
    uint8_t *drow = dst->data + (size_t)y * dst->stride;
    for (int x = 0; x < src->width; ++x) {
      for (int c = 0; c < src->channels; ++c) {
        int keep = 1;
        for (int j = 0; j < element->height && keep; ++j) {
          for (int i = 0; i < element->width; ++i) {
            if (element->mask[(size_t)j * (size_t)element->width + (size_t)i] == 0) {
              continue;
            }

            int nx = x + i - element->anchor_x;
            int ny = y + j - element->anchor_y;
            if (nx < 0 || nx >= src->width || ny < 0 || ny >= src->height
                || src->data[(size_t)ny * src->stride + (size_t)nx * (size_t)src->channels + (size_t)c] == 0) {
              keep = 0;
              break;
            }
          }
        }
        drow[(size_t)x * (size_t)src->channels + (size_t)c] = (uint8_t)(keep ? 255 : 0);
      }
    }
  }

  return 0;
}

static int dilation_reference_with_element(const imgproc_image *src,
                                           imgproc_image *dst,
                                           const imgproc_structuring_element *element) {
  if (!src || !dst || !element || !element->mask) {
    return -1;
  }
  if (src->width != dst->width || src->height != dst->height || src->channels != dst->channels) {
    return -1;
  }
  if (src->channels != 1 && src->channels != 3) {
    return -1;
  }

  for (int y = 0; y < src->height; ++y) {
    uint8_t *drow = dst->data + (size_t)y * dst->stride;
    for (int x = 0; x < src->width; ++x) {
      for (int c = 0; c < src->channels; ++c) {
        int hit = 0;
        for (int j = 0; j < element->height && !hit; ++j) {
          for (int i = 0; i < element->width; ++i) {
            if (element->mask[(size_t)j * (size_t)element->width + (size_t)i] == 0) {
              continue;
            }

            int nx = x + i - element->anchor_x;
            int ny = y + j - element->anchor_y;
            if (nx < 0 || nx >= src->width || ny < 0 || ny >= src->height) {
              continue;
            }
            if (src->data[(size_t)ny * src->stride + (size_t)nx * (size_t)src->channels + (size_t)c] != 0) {
              hit = 1;
              break;
            }
          }
        }
        drow[(size_t)x * (size_t)src->channels + (size_t)c] = (uint8_t)(hit ? 255 : 0);
      }
    }
  }

  return 0;
}

static int test_erosion_default_3x3(void) {
  imgproc_image *src = imgproc_image_create(7, 7, 1);
  imgproc_image *dst = imgproc_image_create(7, 7, 1);
  EXPECT_TRUE(src && dst);

  for (int y = 0; y < src->height; ++y) {
    uint8_t *row = src->data + (size_t)y * src->stride;
    for (int x = 0; x < src->width; ++x) {
      row[x] = 255;
    }
  }

  src->data[(size_t)3 * src->stride + 3] = 0;

  EXPECT_TRUE(imgproc_erosion(src, dst, NULL, NULL) == 0);

  for (int y = 0; y < dst->height; ++y) {
    const uint8_t *row = dst->data + (size_t)y * dst->stride;
    for (int x = 0; x < dst->width; ++x) {
      if (x == 0 || x == dst->width - 1 || y == 0 || y == dst->height - 1) {
        EXPECT_TRUE(row[x] == 0);
      }
    }
  }

  EXPECT_TRUE(dst->data[(size_t)3 * dst->stride + 3] == 0);
  EXPECT_TRUE(dst->data[(size_t)2 * dst->stride + 2] == 0);
  EXPECT_TRUE(dst->data[(size_t)1 * dst->stride + 1] == 255);

  imgproc_image_free(src);
  imgproc_image_free(dst);
  return 0;
}

static int test_erosion_custom_structuring_element(void) {
  const int width = 17;
  const int height = 13;
  uint32_t rng = 0x89ABCDEFu;

  static const uint8_t cross_5x5[25] = {
    0, 0, 1, 0, 0,
    0, 0, 1, 0, 0,
    1, 1, 1, 1, 1,
    0, 0, 1, 0, 0,
    0, 0, 1, 0, 0,
  };
  const imgproc_structuring_element cross = {
    .width = 5,
    .height = 5,
    .anchor_x = 2,
    .anchor_y = 2,
    .mask = cross_5x5,
  };

  imgproc_image *src = imgproc_image_create(width, height, 1);
  imgproc_image *dst = imgproc_image_create(width, height, 1);
  imgproc_image *ref = imgproc_image_create(width, height, 1);
  EXPECT_TRUE(src && dst && ref);

  for (int y = 0; y < height; ++y) {
    uint8_t *row = src->data + (size_t)y * src->stride;
    for (int x = 0; x < width; ++x) {
      row[x] = (lcg_next(&rng) & 3u) ? 255u : 0u;
    }
  }

  EXPECT_TRUE(erosion_reference_with_element(src, ref, &cross) == 0);
  EXPECT_TRUE(imgproc_erosion(src, dst, &cross, NULL) == 0);
  EXPECT_TRUE(buffers_match(ref, dst));

  imgproc_image_free(src);
  imgproc_image_free(dst);
  imgproc_image_free(ref);
  return 0;
}

static int test_erosion_invalid_args(void) {
  imgproc_image *src = imgproc_image_create(5, 5, 1);
  imgproc_image *dst = imgproc_image_create(5, 5, 1);
  imgproc_image *dst_rgb = imgproc_image_create(5, 5, 3);
  EXPECT_TRUE(src && dst && dst_rgb);

  static const uint8_t mask3x3[9] = {
    1, 1, 1,
    1, 1, 1,
    1, 1, 1,
  };
  const imgproc_structuring_element se = {
    .width = 3,
    .height = 3,
    .anchor_x = 1,
    .anchor_y = 1,
    .mask = mask3x3,
  };

  EXPECT_TRUE(imgproc_erosion(NULL, dst, NULL, NULL) == -1);
  EXPECT_TRUE(imgproc_erosion(src, NULL, NULL, NULL) == -1);
  EXPECT_TRUE(imgproc_erosion(src, dst_rgb, NULL, NULL) == -1);

  imgproc_image *small = imgproc_image_create(4, 5, 1);
  EXPECT_TRUE(small);
  EXPECT_TRUE(imgproc_erosion(src, small, NULL, NULL) == -1);

  EXPECT_TRUE(imgproc_erosion(src, dst, NULL, NULL) == 0);
  EXPECT_TRUE(imgproc_erosion(src, dst, &se, NULL) == 0);

  imgproc_structuring_element bad_anchor = se;
  bad_anchor.anchor_x = 3;
  EXPECT_TRUE(imgproc_erosion(src, dst, &bad_anchor, NULL) == -1);

  imgproc_structuring_element empty_mask = se;
  static const uint8_t zeros3x3[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  empty_mask.mask = zeros3x3;
  EXPECT_TRUE(imgproc_erosion(src, dst, &empty_mask, NULL) == -1);

  EXPECT_TRUE(imgproc_erosion(src, src, &se, NULL) == -1);

  imgproc_image_free(src);
  imgproc_image_free(dst);
  imgproc_image_free(dst_rgb);
  imgproc_image_free(small);
  return 0;
}

static int test_erosion_null_se_equals_default_square(void) {
  const int width = 23;
  const int height = 17;
  uint32_t rng = 0x2468ACE1u;

  static const uint8_t mask3x3[9] = {
    1, 1, 1,
    1, 1, 1,
    1, 1, 1,
  };
  const imgproc_structuring_element se3x3 = {
    .width = 3,
    .height = 3,
    .anchor_x = 1,
    .anchor_y = 1,
    .mask = mask3x3,
  };

  imgproc_image *src = imgproc_image_create(width, height, 1);
  imgproc_image *dst_null = imgproc_image_create(width, height, 1);
  imgproc_image *dst_explicit = imgproc_image_create(width, height, 1);
  EXPECT_TRUE(src && dst_null && dst_explicit);

  for (int y = 0; y < height; ++y) {
    uint8_t *row = src->data + (size_t)y * src->stride;
    for (int x = 0; x < width; ++x) {
      row[x] = (lcg_next(&rng) & 3u) ? 255u : 0u;
    }
  }

  EXPECT_TRUE(imgproc_erosion(src, dst_null, NULL, NULL) == 0);
  EXPECT_TRUE(imgproc_erosion(src, dst_explicit, &se3x3, NULL) == 0);
  EXPECT_TRUE(buffers_match(dst_null, dst_explicit));

  imgproc_image_free(src);
  imgproc_image_free(dst_null);
  imgproc_image_free(dst_explicit);
  return 0;
}

static int test_se_factory_shapes(void) {
  imgproc_structuring_element *square = imgproc_structuring_element_create(IMGPROC_ELEMENT_SQUARE, 3, 3, -1, -1, NULL);
  EXPECT_TRUE(square);
  for (int i = 0; i < 9; ++i) {
    EXPECT_TRUE(square->mask[i] == 1);
  }

  imgproc_structuring_element *cross = imgproc_structuring_element_create(IMGPROC_ELEMENT_CROSS, 5, 5, -1, -1, NULL);
  EXPECT_TRUE(cross);
  EXPECT_TRUE(cross->mask[2] == 1);
  EXPECT_TRUE(cross->mask[10] == 1);
  EXPECT_TRUE(cross->mask[12] == 1);
  EXPECT_TRUE(cross->mask[14] == 1);
  EXPECT_TRUE(cross->mask[22] == 1);
  EXPECT_TRUE(cross->mask[0] == 0);

  imgproc_structuring_element *hline = imgproc_structuring_element_create(IMGPROC_ELEMENT_HORIZONTAL, 5, 3, -1, -1, NULL);
  EXPECT_TRUE(hline);
  EXPECT_TRUE(hline->mask[5] == 1);
  EXPECT_TRUE(hline->mask[6] == 1);
  EXPECT_TRUE(hline->mask[7] == 1);
  EXPECT_TRUE(hline->mask[8] == 1);
  EXPECT_TRUE(hline->mask[9] == 1);
  EXPECT_TRUE(hline->mask[0] == 0);

  imgproc_structuring_element *vline = imgproc_structuring_element_create(IMGPROC_ELEMENT_VERTICAL, 3, 5, -1, -1, NULL);
  EXPECT_TRUE(vline);
  EXPECT_TRUE(vline->mask[1] == 1);
  EXPECT_TRUE(vline->mask[4] == 1);
  EXPECT_TRUE(vline->mask[7] == 1);
  EXPECT_TRUE(vline->mask[10] == 1);
  EXPECT_TRUE(vline->mask[13] == 1);
  EXPECT_TRUE(vline->mask[0] == 0);

  imgproc_structuring_element *disk = imgproc_structuring_element_create(IMGPROC_ELEMENT_DISK, 5, 5, -1, -1, NULL);
  EXPECT_TRUE(disk);
  EXPECT_TRUE(disk->mask[12] == 1);
  EXPECT_TRUE(disk->mask[2] == 1);
  EXPECT_TRUE(disk->mask[10] == 1);
  EXPECT_TRUE(disk->mask[14] == 1);
  EXPECT_TRUE(disk->mask[22] == 1);
  EXPECT_TRUE(disk->mask[0] == 0);

  static const uint8_t custom_data[9] = {
    1, 0, 1,
    0, 1, 0,
    1, 0, 1,
  };
  imgproc_structuring_element *custom = imgproc_structuring_element_create(IMGPROC_ELEMENT_CUSTOM, 3, 3, 1, 1, custom_data);
  EXPECT_TRUE(custom);
  EXPECT_TRUE(custom->mask[0] == 1 && custom->mask[1] == 0 && custom->mask[8] == 1);

  EXPECT_TRUE(imgproc_structuring_element_create(IMGPROC_ELEMENT_CUSTOM, 3, 3, 1, 1, NULL) == NULL);
  EXPECT_TRUE(imgproc_structuring_element_create(IMGPROC_ELEMENT_SQUARE, 3, 3, 99, 0, NULL) == NULL);

  imgproc_structuring_element_free(square);
  imgproc_structuring_element_free(cross);
  imgproc_structuring_element_free(hline);
  imgproc_structuring_element_free(vline);
  imgproc_structuring_element_free(disk);
  imgproc_structuring_element_free(custom);
  return 0;
}

static int test_erosion_with_factory_custom_selection(void) {
  const int width = 19;
  const int height = 11;
  uint32_t rng = 0xCAFEBABEu;

  imgproc_image *src = imgproc_image_create(width, height, 1);
  imgproc_image *dst = imgproc_image_create(width, height, 1);
  imgproc_image *ref = imgproc_image_create(width, height, 1);
  EXPECT_TRUE(src && dst && ref);

  for (int y = 0; y < height; ++y) {
    uint8_t *row = src->data + (size_t)y * src->stride;
    for (int x = 0; x < width; ++x) {
      row[x] = (lcg_next(&rng) & 7u) ? 255u : 0u;
    }
  }

  imgproc_structuring_element *element = imgproc_structuring_element_create(IMGPROC_ELEMENT_CROSS, 5, 5, -1, -1, NULL);
  EXPECT_TRUE(element);
  EXPECT_TRUE(erosion_reference_with_element(src, ref, element) == 0);
  EXPECT_TRUE(imgproc_erosion(src, dst, element, NULL) == 0);
  EXPECT_TRUE(buffers_match(ref, dst));

  imgproc_structuring_element_free(element);
  imgproc_image_free(src);
  imgproc_image_free(dst);
  imgproc_image_free(ref);
  return 0;
}

static int test_dilation_default_3x3(void) {
  imgproc_image *src = imgproc_image_create(7, 7, 1);
  imgproc_image *dst = imgproc_image_create(7, 7, 1);
  EXPECT_TRUE(src && dst);

  for (int y = 0; y < src->height; ++y) {
    uint8_t *row = src->data + (size_t)y * src->stride;
    for (int x = 0; x < src->width; ++x) {
      row[x] = 0;
    }
  }

  src->data[(size_t)3 * src->stride + 3] = 255;

  EXPECT_TRUE(imgproc_dilation(src, dst, NULL, NULL) == 0);

  for (int y = 0; y < dst->height; ++y) {
    const uint8_t *row = dst->data + (size_t)y * dst->stride;
    for (int x = 0; x < dst->width; ++x) {
      int expected = (x >= 2 && x <= 4 && y >= 2 && y <= 4) ? 255 : 0;
      EXPECT_TRUE(row[x] == expected);
    }
  }

  imgproc_image_free(src);
  imgproc_image_free(dst);
  return 0;
}

static int test_dilation_custom_structuring_element(void) {
  const int width = 17;
  const int height = 13;
  uint32_t rng = 0x13579BDFu;

  static const uint8_t cross_5x5[25] = {
    0, 0, 1, 0, 0,
    0, 0, 1, 0, 0,
    1, 1, 1, 1, 1,
    0, 0, 1, 0, 0,
    0, 0, 1, 0, 0,
  };
  const imgproc_structuring_element cross = {
    .width = 5,
    .height = 5,
    .anchor_x = 2,
    .anchor_y = 2,
    .mask = cross_5x5,
  };

  imgproc_image *src = imgproc_image_create(width, height, 1);
  imgproc_image *dst = imgproc_image_create(width, height, 1);
  imgproc_image *ref = imgproc_image_create(width, height, 1);
  EXPECT_TRUE(src && dst && ref);

  for (int y = 0; y < height; ++y) {
    uint8_t *row = src->data + (size_t)y * src->stride;
    for (int x = 0; x < width; ++x) {
      row[x] = (lcg_next(&rng) & 3u) ? 255u : 0u;
    }
  }

  EXPECT_TRUE(dilation_reference_with_element(src, ref, &cross) == 0);
  EXPECT_TRUE(imgproc_dilation(src, dst, &cross, NULL) == 0);
  EXPECT_TRUE(buffers_match(ref, dst));

  imgproc_image_free(src);
  imgproc_image_free(dst);
  imgproc_image_free(ref);
  return 0;
}

static int test_dilation_invalid_args(void) {
  imgproc_image *src = imgproc_image_create(5, 5, 1);
  imgproc_image *dst = imgproc_image_create(5, 5, 1);
  imgproc_image *dst_rgb = imgproc_image_create(5, 5, 3);
  EXPECT_TRUE(src && dst && dst_rgb);

  static const uint8_t mask3x3[9] = {
    1, 1, 1,
    1, 1, 1,
    1, 1, 1,
  };
  const imgproc_structuring_element se = {
    .width = 3,
    .height = 3,
    .anchor_x = 1,
    .anchor_y = 1,
    .mask = mask3x3,
  };

  EXPECT_TRUE(imgproc_dilation(NULL, dst, NULL, NULL) == -1);
  EXPECT_TRUE(imgproc_dilation(src, NULL, NULL, NULL) == -1);
  EXPECT_TRUE(imgproc_dilation(src, dst_rgb, NULL, NULL) == -1);

  imgproc_image *small = imgproc_image_create(4, 5, 1);
  EXPECT_TRUE(small);
  EXPECT_TRUE(imgproc_dilation(src, small, NULL, NULL) == -1);

  EXPECT_TRUE(imgproc_dilation(src, dst, NULL, NULL) == 0);
  EXPECT_TRUE(imgproc_dilation(src, dst, &se, NULL) == 0);

  imgproc_structuring_element bad_anchor = se;
  bad_anchor.anchor_x = 3;
  EXPECT_TRUE(imgproc_dilation(src, dst, &bad_anchor, NULL) == -1);

  imgproc_structuring_element empty_mask = se;
  static const uint8_t zeros3x3[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  empty_mask.mask = zeros3x3;
  EXPECT_TRUE(imgproc_dilation(src, dst, &empty_mask, NULL) == -1);

  EXPECT_TRUE(imgproc_dilation(src, src, &se, NULL) == -1);

  imgproc_image_free(src);
  imgproc_image_free(dst);
  imgproc_image_free(dst_rgb);
  imgproc_image_free(small);
  return 0;
}

static int test_opening_matches_explicit_composition(void) {
  const int width = 21;
  const int height = 15;
  uint32_t rng = 0x31415926u;

  imgproc_image *src = imgproc_image_create(width, height, 1);
  imgproc_image *tmp = imgproc_image_create(width, height, 1);
  imgproc_image *dst = imgproc_image_create(width, height, 1);
  imgproc_image *ref = imgproc_image_create(width, height, 1);
  EXPECT_TRUE(src && tmp && dst && ref);

  for (int y = 0; y < height; ++y) {
    uint8_t *row = src->data + (size_t)y * src->stride;
    for (int x = 0; x < width; ++x) {
      row[x] = (lcg_next(&rng) & 7u) ? 255u : 0u;
    }
  }

  imgproc_structuring_element *element = imgproc_structuring_element_create(IMGPROC_ELEMENT_CROSS, 5, 5, -1, -1, NULL);
  EXPECT_TRUE(element);

  EXPECT_TRUE(imgproc_erosion(src, tmp, element, NULL) == 0);
  EXPECT_TRUE(imgproc_dilation(tmp, ref, element, NULL) == 0);
  EXPECT_TRUE(imgproc_opening(src, dst, element, NULL) == 0);
  EXPECT_TRUE(buffers_match(ref, dst));

  imgproc_structuring_element_free(element);
  imgproc_image_free(src);
  imgproc_image_free(tmp);
  imgproc_image_free(dst);
  imgproc_image_free(ref);
  return 0;
}

static int test_closing_matches_explicit_composition(void) {
  const int width = 21;
  const int height = 15;
  uint32_t rng = 0x27182818u;

  imgproc_image *src = imgproc_image_create(width, height, 1);
  imgproc_image *tmp = imgproc_image_create(width, height, 1);
  imgproc_image *dst = imgproc_image_create(width, height, 1);
  imgproc_image *ref = imgproc_image_create(width, height, 1);
  EXPECT_TRUE(src && tmp && dst && ref);

  for (int y = 0; y < height; ++y) {
    uint8_t *row = src->data + (size_t)y * src->stride;
    for (int x = 0; x < width; ++x) {
      row[x] = (lcg_next(&rng) & 7u) ? 255u : 0u;
    }
  }

  imgproc_structuring_element *element = imgproc_structuring_element_create(IMGPROC_ELEMENT_CROSS, 5, 5, -1, -1, NULL);
  EXPECT_TRUE(element);

  EXPECT_TRUE(imgproc_dilation(src, tmp, element, NULL) == 0);
  EXPECT_TRUE(imgproc_erosion(tmp, ref, element, NULL) == 0);
  EXPECT_TRUE(imgproc_closing(src, dst, element, NULL) == 0);
  EXPECT_TRUE(buffers_match(ref, dst));

  imgproc_structuring_element_free(element);
  imgproc_image_free(src);
  imgproc_image_free(tmp);
  imgproc_image_free(dst);
  imgproc_image_free(ref);
  return 0;
}

static int test_opening_closing_invalid_args(void) {
  imgproc_image *src = imgproc_image_create(7, 7, 1);
  imgproc_image *dst = imgproc_image_create(7, 7, 1);
  imgproc_image *dst_rgb = imgproc_image_create(7, 7, 3);
  imgproc_image *small = imgproc_image_create(6, 7, 1);
  EXPECT_TRUE(src && dst && dst_rgb && small);

  EXPECT_TRUE(imgproc_opening(NULL, dst, NULL, NULL) == -1);
  EXPECT_TRUE(imgproc_opening(src, NULL, NULL, NULL) == -1);
  EXPECT_TRUE(imgproc_opening(src, dst_rgb, NULL, NULL) == -1);
  EXPECT_TRUE(imgproc_opening(src, small, NULL, NULL) == -1);

  EXPECT_TRUE(imgproc_closing(NULL, dst, NULL, NULL) == -1);
  EXPECT_TRUE(imgproc_closing(src, NULL, NULL, NULL) == -1);
  EXPECT_TRUE(imgproc_closing(src, dst_rgb, NULL, NULL) == -1);
  EXPECT_TRUE(imgproc_closing(src, small, NULL, NULL) == -1);

  EXPECT_TRUE(imgproc_opening(src, dst, NULL, NULL) == 0);
  EXPECT_TRUE(imgproc_closing(src, dst, NULL, NULL) == 0);

  imgproc_image_free(src);
  imgproc_image_free(dst);
  imgproc_image_free(dst_rgb);
  imgproc_image_free(small);
  return 0;
}

static int test_morphology_rgb_per_channel(void) {
  const int width = 19;
  const int height = 11;
  uint32_t rng = 0x55AA11EEu;

  imgproc_image *src = imgproc_image_create(width, height, 3);
  imgproc_image *tmp_ref = imgproc_image_create(width, height, 3);
  imgproc_image *dst = imgproc_image_create(width, height, 3);
  imgproc_image *ref = imgproc_image_create(width, height, 3);
  EXPECT_TRUE(src && tmp_ref && dst && ref);

  for (int y = 0; y < height; ++y) {
    uint8_t *row = src->data + (size_t)y * src->stride;
    for (int x = 0; x < width; ++x) {
      size_t idx = (size_t)x * 3U;
      row[idx + 0] = (lcg_next(&rng) & 3u) ? 255u : 0u;
      row[idx + 1] = (lcg_next(&rng) & 3u) ? 255u : 0u;
      row[idx + 2] = (lcg_next(&rng) & 3u) ? 255u : 0u;
    }
  }

  imgproc_structuring_element *element = imgproc_structuring_element_create(IMGPROC_ELEMENT_CROSS, 5, 5, -1, -1, NULL);
  EXPECT_TRUE(element);

  EXPECT_TRUE(erosion_reference_with_element(src, ref, element) == 0);
  EXPECT_TRUE(imgproc_erosion(src, dst, element, NULL) == 0);
  EXPECT_TRUE(buffers_match(ref, dst));

  EXPECT_TRUE(dilation_reference_with_element(src, ref, element) == 0);
  EXPECT_TRUE(imgproc_dilation(src, dst, element, NULL) == 0);
  EXPECT_TRUE(buffers_match(ref, dst));

  EXPECT_TRUE(erosion_reference_with_element(src, tmp_ref, element) == 0);
  EXPECT_TRUE(dilation_reference_with_element(tmp_ref, ref, element) == 0);
  EXPECT_TRUE(imgproc_opening(src, dst, element, NULL) == 0);
  EXPECT_TRUE(buffers_match(ref, dst));

  EXPECT_TRUE(dilation_reference_with_element(src, tmp_ref, element) == 0);
  EXPECT_TRUE(erosion_reference_with_element(tmp_ref, ref, element) == 0);
  EXPECT_TRUE(imgproc_closing(src, dst, element, NULL) == 0);
  EXPECT_TRUE(buffers_match(ref, dst));

  imgproc_structuring_element_free(element);
  imgproc_image_free(src);
  imgproc_image_free(tmp_ref);
  imgproc_image_free(dst);
  imgproc_image_free(ref);
  return 0;
}

static int test_morphology_strict_workspace_opening_small_buffer(void) {
  imgproc_image *src = imgproc_image_create(8, 8, 1);
  imgproc_image *dst = imgproc_image_create(8, 8, 1);
  EXPECT_TRUE(src && dst);

  for (int i = 0; i < 64; ++i) {
    src->data[i] = (i & 1) ? 255u : 0u;
  }

  uint8_t workspace[16];
  imgproc_context ctx = {
    .data = workspace,
    .size = sizeof(workspace),
    .flags = IMGPROC_CTX_F_NO_HEAP_FALLBACK
  };

  EXPECT_TRUE(imgproc_opening(src, dst, NULL, &ctx) == IMGPROC_ERR_WORKSPACE_TOO_SMALL);

  imgproc_image_free(src);
  imgproc_image_free(dst);
  return 0;
}

static int test_morphology_strict_workspace_large_element_small_buffer(void) {
  imgproc_image *src = imgproc_image_create(64, 64, 1);
  imgproc_image *dst = imgproc_image_create(64, 64, 1);
  EXPECT_TRUE(src && dst);

  for (int i = 0; i < 64 * 64; ++i) {
    src->data[i] = (i % 5 == 0) ? 255u : 0u;
  }

  imgproc_structuring_element *element = imgproc_structuring_element_create(
      IMGPROC_ELEMENT_SQUARE, 33, 33, -1, -1, NULL);
  EXPECT_TRUE(element);

  uint8_t workspace[32];
  imgproc_context ctx = {
    .data = workspace,
    .size = sizeof(workspace),
    .flags = IMGPROC_CTX_F_NO_HEAP_FALLBACK
  };

  EXPECT_TRUE(imgproc_erosion(src, dst, element, &ctx) == IMGPROC_ERR_WORKSPACE_TOO_SMALL);

  imgproc_structuring_element_free(element);
  imgproc_image_free(src);
  imgproc_image_free(dst);
  return 0;
}

static int test_morphology_workspace_required_helper(void) {
  imgproc_image *src = imgproc_image_create(13, 9, 1);
  EXPECT_TRUE(src);

  size_t base_required = imgproc_morphology_workspace_required(src, NULL, 0);
  size_t compose_required = imgproc_morphology_workspace_required(src, NULL, 1);
  EXPECT_TRUE(base_required == 0);
  EXPECT_TRUE(compose_required >= src->stride * (size_t)src->height);

  imgproc_structuring_element *large = imgproc_structuring_element_create(
      IMGPROC_ELEMENT_SQUARE, 33, 33, -1, -1, NULL);
  EXPECT_TRUE(large);

  size_t large_required = imgproc_morphology_workspace_required(src, large, 0);
  EXPECT_TRUE(large_required > 0);

  imgproc_structuring_element_free(large);
  imgproc_image_free(src);
  return 0;
}

int main(void) {
  if (test_grayscale_rgb() != 0) {
    return 1;
  }
  if (test_grayscale_simd_equivalence() != 0) {
    return 1;
  }
  if (test_grayscale_edge_dimensions_and_tails() != 0) {
    return 1;
  }
  if (test_grayscale_stride_padding() != 0) {
    return 1;
  }
  if (test_gaussian_blur() != 0) {
    return 1;
  }
  if (test_gaussian_blur_invalid_args() != 0) {
    return 1;
  }
  if (test_histogram_equalization_gray_constant() != 0) {
    return 1;
  }
  if (test_histogram_equalization_gray_stretches_range() != 0) {
    return 1;
  }
  if (test_histogram_equalization_rgb_preserves_neutral_gray() != 0) {
    return 1;
  }
  if (test_histogram_equalization_invalid_args() != 0) {
    return 1;
  }
  if (test_sobel_step_edge() != 0) {
    return 1;
  }
  if (test_sobel_flat_image() != 0) {
    return 1;
  }
  if (test_sobel_rgb_matches_grayscale_path() != 0) {
    return 1;
  }
  if (test_sobel_invalid_args() != 0) {
    return 1;
  }
  if (test_sobel_strict_workspace_rgb_small_buffer() != 0) {
    return 1;
  }
  if (test_gaussian_blur_strict_workspace_small_buffer() != 0) {
    return 1;
  }
  if (test_sobel_workspace_required_helper() != 0) {
    return 1;
  }
  if (test_erosion_default_3x3() != 0) {
    return 1;
  }
  if (test_erosion_custom_structuring_element() != 0) {
    return 1;
  }
  if (test_erosion_invalid_args() != 0) {
    return 1;
  }
  if (test_erosion_null_se_equals_default_square() != 0) {
    return 1;
  }
  if (test_se_factory_shapes() != 0) {
    return 1;
  }
  if (test_erosion_with_factory_custom_selection() != 0) {
    return 1;
  }
  if (test_dilation_default_3x3() != 0) {
    return 1;
  }
  if (test_dilation_custom_structuring_element() != 0) {
    return 1;
  }
  if (test_dilation_invalid_args() != 0) {
    return 1;
  }
  if (test_opening_matches_explicit_composition() != 0) {
    return 1;
  }
  if (test_closing_matches_explicit_composition() != 0) {
    return 1;
  }
  if (test_opening_closing_invalid_args() != 0) {
    return 1;
  }
  if (test_morphology_rgb_per_channel() != 0) {
    return 1;
  }
  if (test_morphology_strict_workspace_opening_small_buffer() != 0) {
    return 1;
  }
  if (test_morphology_strict_workspace_large_element_small_buffer() != 0) {
    return 1;
  }
  if (test_morphology_workspace_required_helper() != 0) {
    return 1;
  }
  printf("All tests passed.\n");
  return 0;
}
