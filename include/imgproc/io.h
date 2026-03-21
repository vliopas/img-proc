#ifndef IMGPROC_IO_H
#define IMGPROC_IO_H

#include "imgproc/image.h"

/* Generic image I/O entry points. */
imgproc_image *imgproc_load_image(const char *path);
int imgproc_save_image(const char *path, const imgproc_image *image);

/* Backward-compatible aliases used by existing callers. */
imgproc_image *imgproc_load_pnm(const char *path);
int imgproc_save_pnm(const char *path, const imgproc_image *image);

#endif
