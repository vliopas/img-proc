#ifndef IMGPROC_MORPHOLOGY_INTERNAL_H
#define IMGPROC_MORPHOLOGY_INTERNAL_H

#include "imgproc/algorithms.h"

typedef enum {
    IMGPROC_MORPH_ERODE,
    IMGPROC_MORPH_DILATE
} imgproc_morphology_op;

int imgproc_morphology_apply(const imgproc_image *src,
                             imgproc_image *dst,
                             const imgproc_structuring_element *element,
                             imgproc_morphology_op op,
                             imgproc_context *ctx);

const imgproc_structuring_element *imgproc_morphology_default_element_3x3(void);

#endif
