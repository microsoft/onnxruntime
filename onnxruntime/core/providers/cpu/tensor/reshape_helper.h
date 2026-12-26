// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <limits>

#include "core/common/common.h"
#if !defined(ORT_MINIMAL_BUILD)
#include "core/common/safeint.h"
#endif
#include "core/framework/tensor_shape.h"

namespace onnxruntime {

// Verify and convert unknown dim during reshape
class ReshapeHelper {
 public:
#if !defined(ORT_MINIMAL_BUILD)
  // Validate and resolve the target shape in-place without throwing.
  // Returns Status::OK() on success or an INVALID_ARGUMENT Status on failure.
  static Status TryComputeOutputShape(const TensorShape& input_shape,
                                      TensorShapeVector& requested_shape,
                                      bool allow_zero = false) {
    // Check for negative (dynamic) dims and zero dims first so valid 0-element tensors
    // (e.g., {2^40, 2^40, 0}) do not falsely report overflow before seeing the zero dim.
    bool input_has_zero = false;
    for (size_t i = 0; i < input_shape.NumDimensions(); ++i) {
      const int64_t dim = input_shape[i];
      if (dim < 0) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                               "The input tensor must not have any dynamic (-1) dimensions. Input shape:",
                               input_shape);
      }
      if (dim == 0) {
        input_has_zero = true;
      }
    }

    int64_t input_shape_size = input_has_zero ? 0 : 1;
    if (!input_has_zero) {
      for (size_t i = 0; i < input_shape.NumDimensions(); ++i) {
        if (!SafeMultiply(input_shape_size, input_shape[i], input_shape_size)) {
          return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                                 "The input shape has too many elements. Input shape:", input_shape,
                                 ", requested shape:", TensorShape(requested_shape));
        }
      }
    }

    const auto nDims = requested_shape.size();
    ptrdiff_t unknown_dim = -1;
    int64_t size = 1;
    int64_t size_for_inference = 1;
    bool has_zero_dim = false;
    for (size_t i = 0; i < nDims; ++i) {
      if (requested_shape[i] < -1) {
        return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                               "A dimension cannot be less than -1, got ", requested_shape[i]);
      }
      if (requested_shape[i] == -1) {
        if (unknown_dim != -1) {
          return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "At most one dimension can be -1.");
        }
        unknown_dim = static_cast<ptrdiff_t>(i);
      } else {
        if (!allow_zero && requested_shape[i] == 0) {
          if (i >= input_shape.NumDimensions()) {
            return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                                   "The dimension with value zero exceeds the dimension size of the input tensor.");
          }
          requested_shape[i] = input_shape[i];
        }
        const int64_t dim = requested_shape[i];
        if (!SafeMultiply(size, dim, size)) {
          return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                                 "The requested shape has too many elements. Input shape:", input_shape,
                                 ", requested shape:", TensorShape(requested_shape));
        }
        if (dim == 0) {
          has_zero_dim = allow_zero;
        } else if (!SafeMultiply(size_for_inference, dim, size_for_inference)) {
          return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                                 "The requested shape has too many elements. Input shape:", input_shape,
                                 ", requested shape:", TensorShape(requested_shape));
        }
      }
    }

    const auto requested_shape_size = size;

    if (unknown_dim != -1) {
      // calculate unknown dimension
      if (has_zero_dim) {
        if (input_shape_size != 0 || size_for_inference == 0) {
          return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                                 "The input tensor cannot be reshaped to the requested shape. Input shape:",
                                 input_shape, ", requested shape:", TensorShape(requested_shape));
        }

        int64_t input_shape_non_zero_size = 1;
        for (size_t i = 0; i < input_shape.NumDimensions(); ++i) {
          if (input_shape[i] != 0 &&
              !SafeMultiply(input_shape_non_zero_size, input_shape[i], input_shape_non_zero_size)) {
            return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                                   "The input shape has too many elements. Input shape:", input_shape,
                                   ", requested shape:", TensorShape(requested_shape));
          }
        }

        if ((input_shape_non_zero_size % size_for_inference) != 0) {
          return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                                 "The input tensor cannot be reshaped to the requested shape. Input shape:",
                                 input_shape, ", requested shape:", TensorShape(requested_shape));
        }
        requested_shape[static_cast<size_t>(unknown_dim)] = input_shape_non_zero_size / size_for_inference;
      } else {
        if (size == 0 || (input_shape_size % size) != 0) {
          return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                                 "The input tensor cannot be reshaped to the requested shape. Input shape:",
                                 input_shape, ", requested shape:", TensorShape(requested_shape));
        }
        requested_shape[static_cast<size_t>(unknown_dim)] = input_shape_size / size;
      }
    } else if (input_shape_size != requested_shape_size) {
      // check if the output shape is valid.
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "The input tensor cannot be reshaped to the requested shape. Input shape:",
                             input_shape, ", requested shape:", TensorShape(requested_shape));
    }

    return Status::OK();
  }
#endif  // !defined(ORT_MINIMAL_BUILD)

  ReshapeHelper(const TensorShape& input_shape, TensorShapeVector& requested_shape, bool allow_zero = false) {
#if !defined(ORT_MINIMAL_BUILD)
    const Status status = TryComputeOutputShape(input_shape, requested_shape, allow_zero);
    ORT_ENFORCE(status.IsOK(), status.ErrorMessage());
#else
    const auto input_shape_size = input_shape.Size();
    ORT_ENFORCE(input_shape_size != -1,
                "The input tensor must not have any dynamic (-1) dimensions. Input shape:", input_shape);

    auto nDims = requested_shape.size();
    ptrdiff_t unknown_dim = -1;
    int64_t size = 1;
    int64_t size_for_inference = 1;
    bool has_zero_dim = false;
    for (size_t i = 0; i < nDims; ++i) {
      ORT_ENFORCE(requested_shape[i] >= -1, "A dimension cannot be less than -1, got ", requested_shape[i]);
      if (requested_shape[i] == -1) {
        ORT_ENFORCE(unknown_dim == -1, "At most one dimension can be -1.");
        unknown_dim = i;
      } else {
        if (!allow_zero && requested_shape[i] == 0) {
          ORT_ENFORCE(i < input_shape.NumDimensions(),
                      "The dimension with value zero exceeds"
                      " the dimension size of the input tensor.");
          requested_shape[i] = input_shape[i];
        }
        const int64_t dim = requested_shape[i];
        if (dim != 0 && size > (std::numeric_limits<int64_t>::max() / dim)) {
          ORT_THROW("The requested shape has too many elements. Input shape:", input_shape,
                    ", requested shape:", TensorShape(requested_shape));
        }
        size *= dim;
        if (dim == 0) {
          has_zero_dim = allow_zero;
        } else {
          if (size_for_inference > (std::numeric_limits<int64_t>::max() / dim)) {
            ORT_THROW("The requested shape has too many elements. Input shape:", input_shape,
                      ", requested shape:", TensorShape(requested_shape));
          }
          size_for_inference *= dim;
        }
      }
    }

    const auto requested_shape_size = size;

    if (unknown_dim != -1) {
      // calculate unknown dimension
      if (has_zero_dim) {
        ORT_ENFORCE(input_shape_size == 0,
                    "The input tensor cannot be reshaped to the requested shape. Input shape:", input_shape,
                    ", requested shape:", TensorShape(requested_shape));
        ORT_ENFORCE(size_for_inference != 0,
                    "The input tensor cannot be reshaped to the requested shape. Input shape:", input_shape,
                    ", requested shape:", TensorShape(requested_shape));

        int64_t input_shape_non_zero_size = 1;
        for (size_t i = 0; i < input_shape.NumDimensions(); ++i) {
          if (input_shape[i] != 0) {
            if (input_shape_non_zero_size > (std::numeric_limits<int64_t>::max() / input_shape[i])) {
              ORT_THROW("The input shape has too many elements. Input shape:", input_shape,
                        ", requested shape:", TensorShape(requested_shape));
            }
            input_shape_non_zero_size *= input_shape[i];
          }
        }

        ORT_ENFORCE((input_shape_non_zero_size % size_for_inference) == 0,
                    "The input tensor cannot be reshaped to the requested shape. Input shape:", input_shape,
                    ", requested shape:", TensorShape(requested_shape));
        requested_shape[unknown_dim] = input_shape_non_zero_size / size_for_inference;
      } else {
        ORT_ENFORCE(size != 0 && (input_shape_size % size) == 0,
                    "The input tensor cannot be reshaped to the requested shape. Input shape:", input_shape,
                    ", requested shape:", TensorShape(requested_shape));
        requested_shape[unknown_dim] = input_shape_size / size;
      }
    } else {
      // check if the output shape is valid.
      ORT_ENFORCE(input_shape_size == requested_shape_size,
                  "The input tensor cannot be reshaped to the requested shape. Input shape:", input_shape,
                  ", requested shape:", TensorShape(requested_shape));
    }
#endif  // !defined(ORT_MINIMAL_BUILD)
  }
};

}  // namespace onnxruntime
