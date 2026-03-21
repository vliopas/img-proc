#include "imgproc/algorithms.h"
#include "morphology_internal.h"

int imgproc_dilation(const imgproc_image *src,
                     imgproc_image *dst,
                     const imgproc_structuring_element *element,
                     imgproc_context *ctx)
{
    const imgproc_structuring_element *active_element = element ? element : imgproc_morphology_default_element_3x3();
    return imgproc_morphology_apply(src, dst, active_element, IMGPROC_MORPH_DILATE, ctx);
}