#include "imgproc/io.h"

#include <ctype.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define STB_IMAGE_IMPLEMENTATION
#include "imgproc/stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "imgproc/stb_image_write.h"

static int ascii_tolower_char(char c) {
  if (c >= 'A' && c <= 'Z') {
    return c - 'A' + 'a';
  }
  return (unsigned char)c;
}

static int ext_equals_case_insensitive(const char *path, const char *ext) {
  if (!path || !ext) {
    return 0;
  }

  const char *dot = strrchr(path, '.');
  if (!dot) {
    return 0;
  }

  ++dot;
  while (*dot != '\0' && *ext != '\0') {
    if (ascii_tolower_char(*dot) != ascii_tolower_char(*ext)) {
      return 0;
    }
    ++dot;
    ++ext;
  }
  return *dot == '\0' && *ext == '\0';
}

static imgproc_image *imgproc_load_stb(const char *path) {
  int width = 0;
  int height = 0;
  int source_channels = 0;

  unsigned char *pixels = stbi_load(path, &width, &height, &source_channels, 0);
  if (!pixels) {
    return NULL;
  }

  if (width <= 0 || height <= 0 || source_channels <= 0) {
    stbi_image_free(pixels);
    return NULL;
  }

  if (width > INT_MAX / height) {
    stbi_image_free(pixels);
    return NULL;
  }

  int target_channels = 0;
  if (source_channels == 1 || source_channels == 2) {
    target_channels = 1;
  } else if (source_channels == 3 || source_channels == 4) {
    target_channels = 3;
  } else {
    stbi_image_free(pixels);
    return NULL;
  }

  imgproc_image *img = imgproc_image_create(width, height, target_channels);
  if (!img) {
    stbi_image_free(pixels);
    return NULL;
  }

  const size_t pixel_count = (size_t)width * (size_t)height;
  if (source_channels == target_channels) {
    memcpy(img->data, pixels, pixel_count * (size_t)target_channels);
  } else if (target_channels == 1) {
    for (size_t i = 0; i < pixel_count; ++i) {
      img->data[i] = pixels[i * 2U];
    }
  } else {
    for (size_t i = 0; i < pixel_count; ++i) {
      const size_t src = i * 4U;
      const size_t dst = i * 3U;
      img->data[dst + 0] = pixels[src + 0];
      img->data[dst + 1] = pixels[src + 1];
      img->data[dst + 2] = pixels[src + 2];
    }
  }

  stbi_image_free(pixels);
  return img;
}

imgproc_image *imgproc_load_image(const char *path) {
  if (!path) {
    return NULL;
  }
  return imgproc_load_stb(path);
}

int imgproc_save_image(const char *path, const imgproc_image *image) {
  if (!path) {
    return -1;
  }
  if (!image || !image->data) {
    return -1;
  }
  if (!(image->channels == 1 || image->channels == 3)) {
    return -1;
  }

  if (ext_equals_case_insensitive(path, "png")) {
    return stbi_write_png(path, image->width, image->height, image->channels, image->data, (int)image->stride) ? 0 : -1;
  }
  if (ext_equals_case_insensitive(path, "jpg") || ext_equals_case_insensitive(path, "jpeg")) {
    return stbi_write_jpg(path, image->width, image->height, image->channels, image->data, 95) ? 0 : -1;
  }
  if (ext_equals_case_insensitive(path, "bmp")) {
    return stbi_write_bmp(path, image->width, image->height, image->channels, image->data) ? 0 : -1;
  }
  if (ext_equals_case_insensitive(path, "tga")) {
    return stbi_write_tga(path, image->width, image->height, image->channels, image->data) ? 0 : -1;
  }

  FILE *f = fopen(path, "wb");
  if (!f) {
    return -1;
  }

  const char *magic = image->channels == 1 ? "P5" : "P6";
  if (fprintf(f, "%s\n%d %d\n255\n", magic, image->width, image->height) < 0) {
    fclose(f);
    return -1;
  }

  size_t bytes = image->stride * (size_t)image->height;
  if (fwrite(image->data, 1, bytes, f) != bytes) {
    fclose(f);
    return -1;
  }

  fclose(f);
  return 0;
}

imgproc_image *imgproc_load_pnm(const char *path) {
  return imgproc_load_image(path);
}

int imgproc_save_pnm(const char *path, const imgproc_image *image) {
  return imgproc_save_image(path, image);
}
