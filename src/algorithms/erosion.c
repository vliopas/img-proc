#include "imgproc/algorithms.h"
#include "morphology_internal.h"

#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define IMGPROC_EROSION_STACK_TAP_LIMIT 256

static int normalize_anchor(int size, int anchor)
{
    if (anchor < 0) {
        return size / 2;
    }
    return anchor;
}

static int fill_mask_for_type(uint8_t *mask,
                              imgproc_structuring_element_type type,
                              int width,
                              int height,
                              int anchor_x,
                              int anchor_y,
                              const uint8_t *custom_mask)
{
    const size_t area = (size_t)width * (size_t)height;
    memset(mask, 0, area);

    if (type == IMGPROC_ELEMENT_CUSTOM) {
        if (!custom_mask) {
            return -1;
        }
        for (size_t i = 0; i < area; ++i) {
            mask[i] = custom_mask[i] ? 1u : 0u;
        }
        return 0;
    }

    if (type == IMGPROC_ELEMENT_SQUARE) {
        memset(mask, 1, area);
        return 0;
    }

    if (type == IMGPROC_ELEMENT_CROSS) {
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                if (x == anchor_x || y == anchor_y) {
                    mask[(size_t)y * (size_t)width + (size_t)x] = 1;
                }
            }
        }
        return 0;
    }

    if (type == IMGPROC_ELEMENT_HORIZONTAL) {
        for (int x = 0; x < width; ++x) {
            mask[(size_t)anchor_y * (size_t)width + (size_t)x] = 1;
        }
        return 0;
    }

    if (type == IMGPROC_ELEMENT_VERTICAL) {
        for (int y = 0; y < height; ++y) {
            mask[(size_t)y * (size_t)width + (size_t)anchor_x] = 1;
        }
        return 0;
    }

    if (type == IMGPROC_ELEMENT_DISK) {
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const int dx = x - anchor_x;
                const int dy = y - anchor_y;
                const int rx = (dx < 0) ? anchor_x : (width - 1 - anchor_x);
                const int ry = (dy < 0) ? anchor_y : (height - 1 - anchor_y);

                if (rx == 0 && dx != 0) {
                    continue;
                }
                if (ry == 0 && dy != 0) {
                    continue;
                }

                double x_term = (rx == 0) ? 0.0 : ((double)(dx * dx) / (double)(rx * rx));
                double y_term = (ry == 0) ? 0.0 : ((double)(dy * dy) / (double)(ry * ry));
                if ((x_term + y_term) <= 1.0) {
                    mask[(size_t)y * (size_t)width + (size_t)x] = 1;
                }
            }
        }
        return 0;
    }

    return -1;
}

imgproc_structuring_element *imgproc_structuring_element_create(imgproc_structuring_element_type type,
                                                                int width,
                                                                int height,
                                                                int anchor_x,
                                                                int anchor_y,
                                                                const uint8_t *custom_mask)
{
    if (width <= 0 || height <= 0) {
        return NULL;
    }

    const int resolved_anchor_x = normalize_anchor(width, anchor_x);
    const int resolved_anchor_y = normalize_anchor(height, anchor_y);
    if (resolved_anchor_x < 0 || resolved_anchor_x >= width) {
        return NULL;
    }
    if (resolved_anchor_y < 0 || resolved_anchor_y >= height) {
        return NULL;
    }

    imgproc_structuring_element *element = (imgproc_structuring_element *)malloc(sizeof(*element));
    if (!element) {
        return NULL;
    }

    uint8_t *mask = (uint8_t *)malloc((size_t)width * (size_t)height);
    if (!mask) {
        free(element);
        return NULL;
    }

    if (fill_mask_for_type(mask, type, width, height, resolved_anchor_x, resolved_anchor_y, custom_mask) != 0) {
        free(mask);
        free(element);
        return NULL;
    }

    element->width = width;
    element->height = height;
    element->anchor_x = resolved_anchor_x;
    element->anchor_y = resolved_anchor_y;
    element->mask = mask;
    return element;
}

void imgproc_structuring_element_free(imgproc_structuring_element *element)
{
    if (!element) {
        return;
    }

    free((void *)element->mask);
    free(element);
}

int imgproc_erosion(const imgproc_image *src,
                    imgproc_image *dst,
                    const imgproc_structuring_element *element,
                    imgproc_context *ctx)
{
    const imgproc_structuring_element *active_element = element ? element : imgproc_morphology_default_element_3x3();
    return imgproc_morphology_apply(src, dst, active_element, IMGPROC_MORPH_ERODE, ctx);
}