// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#ifndef SHARED_PROVIDER
#include "core/common/common.h"
#include "core/common/status.h"
#include "core/framework/tensor_shape.h"
#endif

#include <cstdint>

namespace onnxruntime {

// Decomposition of an ONNX GroupNormalization-21 input X of shape (N, C, D1, ..., Dn).
// Statistics are computed over (C / num_groups) * D1 * ... * Dn contiguous elements for each (n, group).
struct GroupNormParams {
  int64_t batch_size{0};          // N
  int64_t num_channels{0};        // C
  int64_t spatial_size{1};        // D1 * ... * Dn (1 when X is rank 2)
  int64_t num_groups{0};          // G
  int64_t channels_per_group{0};  // C / G
  int64_t group_size{0};          // channels_per_group * spatial_size, i.e. elements per normalization group
};

class GroupNormHelper {
 public:
  // Validates the attributes and input shapes. scale and bias must both have shape (C).
  static common::Status CheckInputs(const TensorShape& x_shape, const TensorShape& scale_shape,
                                    const TensorShape& bias_shape, int64_t num_groups,
                                    GroupNormParams& params) {
    const auto x_dims = x_shape.GetDims();
    if (x_dims.size() < 2) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "GroupNormalization: input X must have rank >= 2 (N x C x D1 ...), got rank ",
                             x_dims.size());
    }

    const int64_t channels = x_dims[1];
    if (num_groups <= 0 || channels % num_groups != 0) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "GroupNormalization: the number of channels must be divisible by num_groups. channels=",
                             channels, " num_groups=", num_groups);
    }

    if (scale_shape.NumDimensions() != 1 || scale_shape.GetDims()[0] != channels) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "GroupNormalization: scale must have shape (C) = (", channels, "), got ",
                             scale_shape.ToString());
    }

    if (bias_shape.NumDimensions() != 1 || bias_shape.GetDims()[0] != channels) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "GroupNormalization: bias must have shape (C) = (", channels, "), got ",
                             bias_shape.ToString());
    }

    params.batch_size = x_dims[0];
    params.num_channels = channels;
    params.spatial_size = x_shape.SizeFromDimension(2);
    params.num_groups = num_groups;
    params.channels_per_group = channels / num_groups;
    params.group_size = params.channels_per_group * params.spatial_size;
    return common::Status::OK();
  }

  // stash_type is a minimum precision for stage one. All values allowed by the ONNX function body are accepted:
  // FLOAT (1, the default), FLOAT16 (10), DOUBLE (11) and BFLOAT16 (16). The kernels compute in float, or in double
  // when stash_type is DOUBLE or the data type is double.
  static common::Status CheckStashType(int64_t stash_type) {
    if (stash_type != 1 && stash_type != 10 && stash_type != 11 && stash_type != 16) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                             "GroupNormalization: stash_type must be 1 (FLOAT), 10 (FLOAT16), 11 (DOUBLE) or "
                             "16 (BFLOAT16), got ",
                             stash_type);
    }
    return common::Status::OK();
  }
};

}  // namespace onnxruntime
