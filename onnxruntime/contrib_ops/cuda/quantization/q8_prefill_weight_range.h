// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <vector>

#include "core/common/float16.h"
#include "core/providers/cuda/cuda_common.h"

namespace onnxruntime::contrib::cuda {

// Sets `usable` to whether W8A8 prefill may replace the grouped Q8 weights (an FP16 scale per 32 rows of a column)
// with per-column INT8 weights for 16-bit type T. It may not when a group scale is non-finite; when T is float16 and a
// grouped decode q * scale (|q| <= 127) overflows to infinity, since the grouped path then yields NaN for 0 * Inf
// where W8A8 yields 0 (checked on 127 * scale, so a group whose largest |q| is smaller is also rejected); or when the
// smallest nonzero group scale of a column is below one INT8 step of the column's largest group scale.
template <typename T>
inline Status CheckQ8PrefillWeightRange(const void* device_scales, size_t groups, size_t cols, bool& usable) {
  static_assert(std::is_same_v<T, MLFloat16> || std::is_same_v<T, BFloat16>, "16-bit weights expected");
  std::vector<MLFloat16> scales(groups * cols);
  CUDA_RETURN_IF_ERROR(cudaMemcpy(scales.data(), device_scales, scales.size() * sizeof(MLFloat16),
                                  cudaMemcpyDeviceToHost));

  // float16 rounds magnitudes from 65520 up to infinity; bfloat16 represents every 127 * scale of a float16 scale.
  constexpr float kOverflowingDecode =
      std::is_same_v<T, MLFloat16> ? 65520.0f : std::numeric_limits<float>::infinity();
  usable = false;
  for (size_t col = 0; col < cols; ++col) {
    float min_scale = std::numeric_limits<float>::infinity();
    float max_scale = 0.0f;
    for (size_t g = 0; g < groups; ++g) {
      const float s = scales[g * cols + col].ToFloat();
      if (!std::isfinite(s) || std::fabs(s) * 127.0f >= kOverflowingDecode) return Status::OK();
      if (s > 0.0f) min_scale = std::min(min_scale, s);
      max_scale = std::max(max_scale, s);
    }
    // Keep group scales when the smallest nonzero group would occupy less than one column INT8 step.
    if (min_scale * 127.0f < max_scale) return Status::OK();
  }
  usable = true;
  return Status::OK();
}

}  // namespace onnxruntime::contrib::cuda
