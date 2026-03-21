#include "imgproc/imgproc.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int kernel;
    float sigma;
} gaussian_options;

typedef struct {
    imgproc_structuring_element_type type;
    int width;
    int height;
    int anchor_x;
    int anchor_y;
} morphology_options;

static void usage(const char *name) {
  fprintf(stderr,
          "Usage:\n"
          "  %s [--help|-h]\n"
          "  %s <input> <output> <operation> [options]\n"
          "\n"
          "Supported input formats: PNG, JPEG, BMP, TGA, PNM\n"
          "Supported output formats: PNG, JPG/JPEG, BMP, TGA, PNM\n"
          "\n"
          "Operations:\n"
          "  grayscale\n"
          "  sobel\n"
          "  gaussian_blur [<kernel_size> <sigma> | --kernel <k> --sigma <s>]\n"
          "    Optional: --strict-workspace\n"
          "  histogram\n"
          "  histogram_equalization\n"
          "  erosion [--element square|cross|disk --width <w> --height <h> --anchor-x <ax> --anchor-y <ay>]\n"
          "  dilation [--element square|cross|disk --width <w> --height <h> --anchor-x <ax> --anchor-y <ay>]\n"
          "  opening [--element square|cross|disk --width <w> --height <h> --anchor-x <ax> --anchor-y <ay>]\n"
          "  closing [--element square|cross|disk --width <w> --height <h> --anchor-x <ax> --anchor-y <ay>]\n"
          "    Optional for morphology ops: --strict-workspace\n",
          name,
          name);
}

static int has_strict_workspace_flag(int argc, char **argv)
{
  for (int i = 4; i < argc; ++i) {
    if (strcmp(argv[i], "--strict-workspace") == 0) {
      return 1;
    }
  }
  return 0;
}

static int validate_common_extra_args(int argc, char **argv)
{
  for (int i = 4; i < argc; ++i) {
    if (strcmp(argv[i], "--strict-workspace") == 0) {
      continue;
    }
    return -1;
  }
  return 0;
}

static int parse_gaussian_options(int argc, char **argv, gaussian_options *opts)
{
  if (!opts) {
    return -1;
  }

    opts->kernel = 3;
    opts->sigma = 1.0f;

  /* Backward-compatible positional args: gaussian_blur <kernel> <sigma> */
  if (argc == 6 && argv[4][0] != '-' && argv[5][0] != '-') {
    char *kernel_end = NULL;
    char *sigma_end = NULL;
    long kernel = strtol(argv[4], &kernel_end, 10);
    float sigma = strtof(argv[5], &sigma_end);
    if ((kernel_end && *kernel_end != '\0') || (sigma_end && *sigma_end != '\0')) {
      return -1;
    }
    opts->kernel = (int)kernel;
    opts->sigma = sigma;
    return 0;
  }

    for (int i = 4; i < argc; i++) {

        if (strcmp(argv[i], "--kernel") == 0) {
            if (++i >= argc) return -1;
      char *kernel_end = NULL;
      long kernel = strtol(argv[i], &kernel_end, 10);
      if (kernel_end && *kernel_end != '\0') {
        return -1;
      }
      opts->kernel = (int)kernel;
        }
        else if (strcmp(argv[i], "--sigma") == 0) {
            if (++i >= argc) return -1;
      char *sigma_end = NULL;
      float sigma = strtof(argv[i], &sigma_end);
      if (sigma_end && *sigma_end != '\0') {
        return -1;
      }
      opts->sigma = sigma;
        }
        else if (strcmp(argv[i], "--strict-workspace") == 0) {
          continue;
        }
        else {
            return -1;
        }
    }

    return 0;
}

static int parse_morphology_options(
    int argc,
    char **argv,
    morphology_options *opts)
{
    opts->type = IMGPROC_ELEMENT_SQUARE;
    opts->width = 3;
    opts->height = 3;
    opts->anchor_x = -1;
    opts->anchor_y = -1;

    for (int i = 4; i < argc; i++) {

        if (strcmp(argv[i], "--element") == 0) {

            if (++i >= argc)
                return -1;

            if (strcmp(argv[i], "square") == 0)
                opts->type = IMGPROC_ELEMENT_SQUARE;
            else if (strcmp(argv[i], "cross") == 0)
                opts->type = IMGPROC_ELEMENT_CROSS;
            else if (strcmp(argv[i], "disk") == 0)
                opts->type = IMGPROC_ELEMENT_DISK;
            else
                return -1;
        }

        else if (strcmp(argv[i], "--width") == 0) {

            if (++i >= argc)
                return -1;

            opts->width = atoi(argv[i]);
        }

        else if (strcmp(argv[i], "--height") == 0) {

            if (++i >= argc)
                return -1;

            opts->height = atoi(argv[i]);
        }

        else if (strcmp(argv[i], "--anchor-x") == 0) {

        if (++i >= argc)
              return -1;

          opts->anchor_x = atoi(argv[i]);
        }
        else if (strcmp(argv[i], "--anchor-y") == 0) {

            if (++i >= argc)
                return -1;

            opts->anchor_y = atoi(argv[i]);
        }

          else if (strcmp(argv[i], "--strict-workspace") == 0) {
            continue;
          }

        else {
            return -1;
        }
    }

    return 0;
}

int main(int argc, char **argv) {
  for (int i = 1; i < argc; ++i) {
    if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
      usage(argv[0]);
      return 0;
    }
  }

  if (argc < 4) {
    usage(argv[0]);
    return 1;
  }

  const char *in_path = argv[1];
  const char *out_path = argv[2];
  const char *op = argv[3];

  const int is_gaussian = strcmp(op, "gaussian_blur") == 0;
  const int is_morphology =
      strcmp(op, "erosion") == 0 ||
      strcmp(op, "dilation") == 0 ||
      strcmp(op, "opening") == 0 ||
      strcmp(op, "closing") == 0;

  if ((!is_gaussian && !is_morphology && validate_common_extra_args(argc, argv) != 0) ||
      (is_gaussian && argc < 4) ||
      (is_morphology && argc < 4)) {
    usage(argv[0]);
    return 1;
  }

  imgproc_image *src = imgproc_load_image(in_path);
  if (!src) {
    fprintf(stderr, "Failed to load input: %s\n", in_path);
    return 1;
  }

  uint8_t workspace[16384];
  imgproc_context ctx = {
    .data = workspace,
    .size = sizeof(workspace),
    .flags = has_strict_workspace_flag(argc, argv) ? IMGPROC_CTX_F_NO_HEAP_FALLBACK : 0u
  };

  int rc = 0;
  if (strcmp(op, "grayscale") == 0) {
    imgproc_image *dst = imgproc_image_create(src->width, src->height, 1);
    if (!dst) {
      imgproc_image_free(src);
      return 1;
    }

    double t0 = imgproc_now_ms();
    rc = imgproc_grayscale(src, dst, &ctx);
    double t1 = imgproc_now_ms();

    if (rc == 0) {
      fprintf(stdout, "grayscale took %.3f ms\n", t1 - t0);
      rc = imgproc_save_image(out_path, dst);
    }

    imgproc_image_free(dst);
  } else if (strcmp(op, "gaussian_blur") == 0) {

    imgproc_image *dst = imgproc_image_create(src->width, src->height, src->channels);
    if (!dst) {
        imgproc_image_free(src);
        return 1;
    }

    gaussian_options opts;
    if (parse_gaussian_options(argc, argv, &opts) != 0) {
        fprintf(stderr, "Invalid gaussian_blur arguments.\n");
      imgproc_image_free(dst);
        imgproc_image_free(src);
        return 1;
    }

    double t0 = imgproc_now_ms();
    rc = imgproc_gaussian_blur(src, dst, opts.kernel, opts.sigma, &ctx);
    double t1 = imgproc_now_ms();

    if (rc == 0) {
        fprintf(stdout, "gaussian_blur took %.3f ms\n", t1 - t0);
        rc = imgproc_save_image(out_path, dst);
    }

    imgproc_image_free(dst);
  } else if (strcmp(op, "sobel") == 0) {
    imgproc_image *dst = imgproc_image_create(src->width, src->height, 1);
    if (!dst) {
      imgproc_image_free(src);
      return 1;
    }

    double t0 = imgproc_now_ms();
    rc = imgproc_sobel_edge_detect(src, dst, &ctx);
    double t1 = imgproc_now_ms();

    if (rc == 0) {
      fprintf(stdout, "sobel took %.3f ms\n", t1 - t0);
      rc = imgproc_save_image(out_path, dst);
    }

    imgproc_image_free(dst);
  } else if (strcmp(op, "histogram") == 0 || strcmp(op, "histogram_equalization") == 0) {
    imgproc_image *dst = imgproc_image_create(src->width, src->height, src->channels);
    if (!dst) {
      imgproc_image_free(src);
      return 1;
    }

    double t0 = imgproc_now_ms();
    rc = imgproc_histogram_equalization(src, dst, &ctx);
    double t1 = imgproc_now_ms();

    if (rc == 0) {
      fprintf(stdout, "histogram_equalization took %.3f ms\n", t1 - t0);
      rc = imgproc_save_image(out_path, dst);
    }

    imgproc_image_free(dst);
  } else if (strcmp(op, "erosion") == 0) {
    imgproc_image *dst = imgproc_image_create(src->width, src->height, src->channels);
    if (!dst) {
      imgproc_image_free(src);
      return 1;
    }
    
    morphology_options morph_opts;
    if (parse_morphology_options(argc, argv, &morph_opts) != 0) {
      fprintf(stderr, "Invalid morphology options.\n");
      imgproc_image_free(dst);
      imgproc_image_free(src);
      return 1;
    }
    
    imgproc_structuring_element *element = imgproc_structuring_element_create(
        morph_opts.type,
        morph_opts.width,
        morph_opts.height,
        morph_opts.anchor_x,
        morph_opts.anchor_y,
        NULL);

    if (!element) {
      fprintf(stderr, "Failed to create structuring element.\n");
      imgproc_image_free(dst);
      imgproc_image_free(src);
      return 1;
    }
    
    double t0 = imgproc_now_ms();
    rc = imgproc_erosion(src, dst, element, &ctx);
    double t1 = imgproc_now_ms();

    if (rc == 0) {
      fprintf(stdout, "erosion took %.3f ms\n", t1 - t0);
      rc = imgproc_save_image(out_path, dst);
    }

    imgproc_structuring_element_free(element);
    imgproc_image_free(dst);
  } else if (strcmp(op, "dilation") == 0) {
    imgproc_image *dst = imgproc_image_create(src->width, src->height, src->channels);
    if (!dst) {
      imgproc_image_free(src);
      return 1;
    }

    morphology_options morph_opts;
    if (parse_morphology_options(argc, argv, &morph_opts) != 0) {
      fprintf(stderr, "Invalid morphology options.\n");
      imgproc_image_free(dst);
      imgproc_image_free(src);
      return 1;
    }

    imgproc_structuring_element *element = imgproc_structuring_element_create(
        morph_opts.type,
        morph_opts.width,
        morph_opts.height,
        morph_opts.anchor_x,
        morph_opts.anchor_y,
        NULL);

    if (!element) {
      fprintf(stderr, "Failed to create structuring element.\n");
      imgproc_image_free(dst);
      imgproc_image_free(src);
      return 1;
    }

    double t0 = imgproc_now_ms();
    rc = imgproc_dilation(src, dst, element, &ctx);
    double t1 = imgproc_now_ms();

    if (rc == 0) {
      fprintf(stdout, "dilation took %.3f ms\n", t1 - t0);
      rc = imgproc_save_image(out_path, dst);
    }

    imgproc_structuring_element_free(element);
    imgproc_image_free(dst);
  } else if (strcmp(op, "opening") == 0) {
    imgproc_image *dst = imgproc_image_create(src->width, src->height, src->channels);
    if (!dst) {
      imgproc_image_free(src);
      return 1;
    }

    morphology_options morph_opts;
    if (parse_morphology_options(argc, argv, &morph_opts) != 0) {
      fprintf(stderr, "Invalid morphology options.\n");
      imgproc_image_free(dst);
      imgproc_image_free(src);
      return 1;
    }

    imgproc_structuring_element *element = imgproc_structuring_element_create(
        morph_opts.type,
        morph_opts.width,
        morph_opts.height,
        morph_opts.anchor_x,
        morph_opts.anchor_y,
        NULL);

    if (!element) {
      fprintf(stderr, "Failed to create structuring element.\n");
      imgproc_image_free(dst);
      imgproc_image_free(src);
      return 1;
    }

    double t0 = imgproc_now_ms();
    rc = imgproc_opening(src, dst, element, &ctx);
    double t1 = imgproc_now_ms();

    if (rc == 0) {
      fprintf(stdout, "opening took %.3f ms\n", t1 - t0);
      rc = imgproc_save_image(out_path, dst);
    }

    imgproc_structuring_element_free(element);
    imgproc_image_free(dst);
  } else if (strcmp(op, "closing") == 0) {
    imgproc_image *dst = imgproc_image_create(src->width, src->height, src->channels);
    if (!dst) {
      imgproc_image_free(src);
      return 1;
    }

    morphology_options morph_opts;
    if (parse_morphology_options(argc, argv, &morph_opts) != 0) {
      fprintf(stderr, "Invalid morphology options.\n");
      imgproc_image_free(dst);
      imgproc_image_free(src);
      return 1;
    }

    imgproc_structuring_element *element = imgproc_structuring_element_create(
        morph_opts.type,
        morph_opts.width,
        morph_opts.height,
        morph_opts.anchor_x,
        morph_opts.anchor_y,
        NULL);

    if (!element) {
      fprintf(stderr, "Failed to create structuring element.\n");
      imgproc_image_free(dst);
      imgproc_image_free(src);
      return 1;
    }

    double t0 = imgproc_now_ms();
    rc = imgproc_closing(src, dst, element, &ctx);
    double t1 = imgproc_now_ms();

    if (rc == 0) {
      fprintf(stdout, "closing took %.3f ms\n", t1 - t0);
      rc = imgproc_save_image(out_path, dst);
    }

    imgproc_structuring_element_free(element);
    imgproc_image_free(dst);
  } else {
    fprintf(stderr, "Unknown operation: %s\n", op);
    rc = -1;
  }

  if (rc == IMGPROC_ERR_WORKSPACE_TOO_SMALL) {
    fprintf(stderr,
            "Workspace too small for operation. Increase workspace size or remove --strict-workspace.\n");
  }

  imgproc_image_free(src);
  return rc == 0 ? 0 : 1;
}
