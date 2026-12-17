// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "core/common/float16.h"
#include "core/providers/cuda/cuda_common.h"

namespace onnxruntime::contrib::cuda {

inline Status CheckQ8PrefillWeightRange(const void* device_scales, size_t groups, size_t cols, bool fp16,
                                        bool& usable) {
  std::vector<MLFloat16> scales(groups * cols);
  CUDA_RETURN_IF_ERROR(cudaMemcpy(scales.data(), device_scales, scales.size() * sizeof(MLFloat16),
                                  cudaMemcpyDeviceToHost));

  usable = false;
  for (size_t col = 0; col < cols; ++col) {
    float min_scale = std::numeric_limits<float>::infinity();
    float max_scale = 0.0f;
    for (size_t g = 0; g < groups; ++g) {
      const float s = scales[g * cols + col].ToFloat();
      if (!std::isfinite(s)) return Status::OK();
      if (fp16 && !std::isfinite(MLFloat16(s * 127.0f).ToFloat())) return Status::OK();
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
