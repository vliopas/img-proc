#ifndef IMGPROC_ALGORITHMS_H
#define IMGPROC_ALGORITHMS_H

#include "imgproc/image.h"

typedef struct
{
    void* data;
    size_t size;
    unsigned int flags;
} imgproc_context;

#define IMGPROC_CTX_F_NO_HEAP_FALLBACK 0x1u

#define IMGPROC_ERR_INVALID_ARGUMENT   (-1)
#define IMGPROC_ERR_NO_MEMORY          (-2)
#define IMGPROC_ERR_WORKSPACE_TOO_SMALL (-3)

typedef struct {
	int width;
	int height;
	int anchor_x;
	int anchor_y;
	const uint8_t *mask;
} imgproc_structuring_element;

typedef enum {
    IMGPROC_ELEMENT_SQUARE,
    IMGPROC_ELEMENT_CROSS,
    IMGPROC_ELEMENT_HORIZONTAL,
    IMGPROC_ELEMENT_VERTICAL,
    IMGPROC_ELEMENT_DISK,
    IMGPROC_ELEMENT_CUSTOM
} imgproc_structuring_element_type;

imgproc_structuring_element *imgproc_structuring_element_create(imgproc_structuring_element_type type,
                                                                int width,
                                                                int height,
                                                                int anchor_x,
                                                                int anchor_y,
                                                                const uint8_t *custom_mask);
void imgproc_structuring_element_free(imgproc_structuring_element *element);

int imgproc_grayscale(const imgproc_image *src, imgproc_image *dst, imgproc_context *ctx);
int imgproc_gaussian_blur(const imgproc_image *src, imgproc_image *dst, int kernel_size, float sigma, imgproc_context *ctx);
int imgproc_sobel_edge_detect(const imgproc_image *src, imgproc_image *dst, imgproc_context *ctx);
/*
 * Binary erosion on 1-channel and 3-channel images (processed per channel).
 * If element is NULL, a default centered 3x3 square structuring element is used.
 */
int imgproc_erosion(const imgproc_image *src,
                    imgproc_image *dst,
                    const imgproc_structuring_element *element,
                    imgproc_context *ctx);

int imgproc_dilation(const imgproc_image *src,
                     imgproc_image *dst,
                     const imgproc_structuring_element *element,
                     imgproc_context *ctx);

/*
 * Binary opening on 1-channel and 3-channel images (erosion followed by dilation).
 * If element is NULL, a default centered 3x3 square structuring element is used.
 */
int imgproc_opening(const imgproc_image *src,
                    imgproc_image *dst,
                    const imgproc_structuring_element *element,
                    imgproc_context *ctx);

/*
 * Binary closing on 1-channel and 3-channel images (dilation followed by erosion).
 * If element is NULL, a default centered 3x3 square structuring element is used.
 */
int imgproc_closing(const imgproc_image *src,
                    imgproc_image *dst,
                    const imgproc_structuring_element *element,
                    imgproc_context *ctx);

int imgproc_histogram_equalization(const imgproc_image *src, imgproc_image *dst, imgproc_context *ctx);

/* Returns required workspace bytes for Sobel operation (RGB path needs temp gray image). */
size_t imgproc_sobel_workspace_required(const imgproc_image *src);

/*
 * Returns required workspace bytes for morphology operation.
 * If include_temp_image is non-zero, includes one full-size temporary image
 * (needed for opening/closing).
 */
size_t imgproc_morphology_workspace_required(const imgproc_image *src,
                                             const imgproc_structuring_element *element,
                                             int include_temp_image);

#endif
