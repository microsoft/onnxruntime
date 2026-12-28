// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/webgpu/vendor/intel/math/matmul_execution_planner.h"

#include <utility>

#include "core/graph/onnx_protobuf.h"
#include "core/providers/webgpu/vendor/intel/math/gemm_subgroup_utils.h"

namespace onnxruntime {
namespace webgpu {
namespace intel {

IntelMatMulExecutionPlanner::IntelMatMulExecutionPlanner(SplitKConfig split_k_config)
    : MatMulExecutionPlanner{std::move(split_k_config)} {}

std::optional<MatMulAlgorithm> IntelMatMulExecutionPlanner::SelectVendorAlgorithm(
    const MatMulAlgorithmSelectionParams& params) const {
  if (params.can_use_subgroup_matrix) {
    return MatMulAlgorithm::SubgroupMatrix;
  }
  if (params.can_run_small_kn && params.a_data_type == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16 &&
      params.adapter_architecture == "xe-2lpg" &&
      params.packed_m >= 64 && params.packed_m <= 9216 &&
      params.n >= 16 && params.k >= 8) {
    const bool small_grid = params.packed_m <= 576 && params.k <= 128 && params.n <= 128;
    const bool narrow_channels = params.k <= 16 && params.n <= 32;
    const bool medium_grid = params.packed_m <= 2304 && params.k <= 32 && params.n <= 96;
    if (small_grid || medium_grid || narrow_channels) {
      return MatMulAlgorithm::SmallKN;
    }
  }
  if (params.has_subgroup_capability &&
      params.m >= 64 && params.n >= 512 && params.k >= 32) {
    // Split-K beats the subgroup-16 kernel for small outputs with a long K.
    if (UseMatMulSubgroup16Kernel(params.adapter_architecture, params.subgroup_size) && ShouldUseSplitK(params)) {
      return std::nullopt;
    }
    return MatMulAlgorithm::Subgroup;
  }
  return std::nullopt;
}

}  // namespace intel
}  // namespace webgpu
}  // namespace onnxruntime
