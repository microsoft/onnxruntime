// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <limits>

#include "core/common/common.h"
#include "core/common/safeint.h"
#include "core/framework/tensor_shape.h"

namespace onnxruntime {

// Verify and convert unknown dim during reshape
class ReshapeHelper {
 public:
  // Validate and resolve the target shape in-place without throwing.
  // Returns Status::OK() on success or an INVALID_ARGUMENT Status on failure.
  static Status TryComputeOutputShape(const TensorShape& input_shape,
                                      TensorShapeVector& requested_shape,
                                      bool allow_zero = false) {
    const auto input_shape_size = input_shape.Size();
    ORT_RETURN_IF(input_shape_size < 0,
                  "The input tensor must not have any dynamic (-1) dimensions. Input shape:", input_shape);

    const auto nDims = requested_shape.size();
    ptrdiff_t unknown_dim = -1;
    int64_t size = 1;
    int64_t size_for_inference = 1;
    bool has_zero_dim = false;
    for (size_t i = 0; i < nDims; ++i) {
      ORT_RETURN_IF(requested_shape[i] < -1, "A dimension cannot be less than -1, got ", requested_shape[i]);
      if (requested_shape[i] == -1) {
        ORT_RETURN_IF(unknown_dim != -1, "At most one dimension can be -1.");
        unknown_dim = static_cast<ptrdiff_t>(i);
      } else {
        if (!allow_zero && requested_shape[i] == 0) {
          ORT_RETURN_IF(i >= input_shape.NumDimensions(),
                        "The dimension with value zero exceeds the dimension size of the input tensor.");
          requested_shape[i] = input_shape[i];
        }
        const int64_t dim = requested_shape[i];
        ORT_RETURN_IF_NOT(SafeMultiply(size, dim, size),
                          "The requested shape has too many elements. Input shape:", input_shape,
                          ", requested shape:", TensorShape(requested_shape));
        if (dim == 0) {
          has_zero_dim = allow_zero;
        } else {
          ORT_RETURN_IF_NOT(SafeMultiply(size_for_inference, dim, size_for_inference),
                            "The requested shape has too many elements. Input shape:", input_shape,
                            ", requested shape:", TensorShape(requested_shape));
        }
      }
    }

    const auto requested_shape_size = size;

    if (unknown_dim != -1) {
      // calculate unknown dimension
      if (has_zero_dim) {
        ORT_RETURN_IF(input_shape_size != 0 || size_for_inference == 0,
                      "The input tensor cannot be reshaped to the requested shape. Input shape:", input_shape,
                      ", requested shape:", TensorShape(requested_shape));

        int64_t input_shape_non_zero_size = 1;
        for (size_t i = 0; i < input_shape.NumDimensions(); ++i) {
          if (input_shape[i] != 0) {
            ORT_RETURN_IF_NOT(SafeMultiply(input_shape_non_zero_size, input_shape[i], input_shape_non_zero_size),
                              "The input shape has too many elements. Input shape:", input_shape,
                              ", requested shape:", TensorShape(requested_shape));
          }
        }

        ORT_RETURN_IF((input_shape_non_zero_size % size_for_inference) != 0,
                      "The input tensor cannot be reshaped to the requested shape. Input shape:", input_shape,
                      ", requested shape:", TensorShape(requested_shape));
        requested_shape[static_cast<size_t>(unknown_dim)] = input_shape_non_zero_size / size_for_inference;
      } else {
        ORT_RETURN_IF(size == 0 || (input_shape_size % size) != 0,
                      "The input tensor cannot be reshaped to the requested shape. Input shape:", input_shape,
                      ", requested shape:", TensorShape(requested_shape));
        requested_shape[static_cast<size_t>(unknown_dim)] = input_shape_size / size;
      }
    } else {
      // check if the output shape is valid.
      ORT_RETURN_IF(input_shape_size != requested_shape_size,
                    "The input tensor cannot be reshaped to the requested shape. Input shape:", input_shape,
                    ", requested shape:", TensorShape(requested_shape));
    }

    return Status::OK();
  }

  ReshapeHelper(const TensorShape& input_shape, TensorShapeVector& requested_shape, bool allow_zero = false) {
    ORT_THROW_IF_ERROR(TryComputeOutputShape(input_shape, requested_shape, allow_zero));
  }
};

}  // namespace onnxruntime
