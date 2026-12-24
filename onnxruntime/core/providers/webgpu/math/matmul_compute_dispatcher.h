// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <memory>
#include <mutex>
#include <vector>

#include "core/common/common.h"
#include "core/common/status.h"
#include "core/providers/webgpu/math/matmul_execution_planner.h"

namespace onnxruntime {

class Tensor;

namespace webgpu {

struct Activation;
class ComputeContext;
class ComputeContextBase;

// Stateful subgroup-matrix implementation owned independently from selection policy.
class SubgroupMatrixMatMulImpl {
 public:
  SubgroupMatrixMatMulImpl() = default;
  virtual ~SubgroupMatrixMatMulImpl() = default;
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(SubgroupMatrixMatMulImpl);

  virtual bool CanApply(const ComputeContext& context,
                        const std::vector<const Tensor*>& inputs,
                        bool is_channels_last,
                        bool b_is_constant) const = 0;

  virtual Status Compute(ComputeContext& context,
                         const std::vector<const Tensor*>& inputs,
                         Tensor* output,
                         const Activation& activation,
                         bool is_channels_last,
                         bool b_is_constant) = 0;
};

// Selects, validates, and dispatches one concrete implementation per invocation.
class MatMulComputeDispatcher {
 public:
  MatMulComputeDispatcher() = default;
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(MatMulComputeDispatcher);

  Status Compute(ComputeContext& context,
                 const Activation& activation,
                 const std::vector<const Tensor*>& inputs,
                 Tensor* output,
                 bool is_channels_last,
                 bool b_is_constant = false,
                 bool is_pointwise_conv = false);

 private:
  void Initialize(const ComputeContextBase& context);

  std::once_flag init_flag_;
  std::unique_ptr<SubgroupMatrixMatMulImpl> subgroup_matrix_impl_;
  std::unique_ptr<MatMulExecutionPlanner> planner_;
};

}  // namespace webgpu
}  // namespace onnxruntime
