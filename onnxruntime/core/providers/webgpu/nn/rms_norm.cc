// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/webgpu/webgpu_supported_types.h"
#include "core/providers/webgpu/nn/rms_norm.h"
#include "core/providers/webgpu/nn/layer_norm.h"

namespace onnxruntime {
namespace webgpu {

static size_t NormalizeAxis(int64_t axis, size_t tensor_rank) {
  int64_t rank = static_cast<int64_t>(tensor_rank);
  if (axis < -rank && axis >= rank) {
    ORT_THROW("invalid axis: ", axis);
  }
  return onnxruntime::narrow<size_t>(axis < 0 ? axis + rank : axis);
}

Status RMSNorm::ComputeInternal(onnxruntime::webgpu::ComputeContext& context) const {
  const auto* x = context.Input(0);
  const auto* scale = context.Input(1);

  const auto x_shape = x->Shape();

  const size_t axis = NormalizeAxis(axis_, x_shape.NumDimensions());
  const uint32_t norm_count = onnxruntime::narrow<uint32_t>(x_shape.SizeToDimension(axis));
  const int64_t norm_size = x_shape.SizeFromDimension(axis);

  const auto& scale_shape = scale->Shape();
  const auto scale_size = scale_shape.Size();
  if (scale_shape.NumDimensions() > x_shape.NumDimensions()) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "Scale and (optional) bias must match X.shape[axis:] or be NumPy-broadcastable to it."
                           " Scale/Bias rank cannot exceed Input rank.");
  }
  if (scale_size != norm_size) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                           "Size of X.shape()[axis:] == ", norm_size,
                           ". Size of scale must match this. Got scale size of ",
                           scale_size);
  }

  // RMSNormalization outputs: Y (index 0), InvStdDev (index 1, optional)
  auto* y = context.Output(0, x_shape);

  TensorShapeVector inv_std_dev_dim;
  for (size_t i = 0; i < x_shape.NumDimensions(); ++i) {
    if (i < axis) {
      inv_std_dev_dim.push_back(x_shape[i]);
    } else {
      inv_std_dev_dim.push_back(1);
    }
  }
  TensorShape inv_std_dev_shape(inv_std_dev_dim);
  auto* inv_std_dev = context.Output(1, inv_std_dev_shape);

  return RunLayerNormProgram(context, x, scale, /*bias=*/nullptr, epsilon_, norm_count, norm_size,
                             /*simplified=*/true, y, /*mean=*/nullptr, inv_std_dev);
}

ONNX_OPERATOR_KERNEL_EX(RMSNormalization, kOnnxDomain, 23, kWebGpuExecutionProvider,
                        (*KernelDefBuilder::Create())
                            .TypeConstraint("T", WebGpuSupportedFloatTypes())
                            .TypeConstraint("V", WebGpuSupportedFloatTypes()),
                        RMSNorm);

}  // namespace webgpu
}  // namespace onnxruntime
