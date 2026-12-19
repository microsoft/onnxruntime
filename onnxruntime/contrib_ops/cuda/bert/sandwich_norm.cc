// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/bert/sandwich_norm.h"

#include <limits>

#include "contrib_ops/cuda/bert/sandwich_norm_impl.h"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_type_conversion.h"

namespace onnxruntime::contrib::cuda {

using namespace onnxruntime::cuda;

#define REGISTER_SANDWICH_NORM_CUDA_KERNEL(T)                                                   \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                                                \
      SandwichNorm, kMSDomain, 1, T, kCudaExecutionProvider,                                    \
      (*KernelDefBuilder::Create()).TypeConstraint("T", DataTypeImpl::GetTensorType<T>()),      \
      SandwichNorm<T>);

REGISTER_SANDWICH_NORM_CUDA_KERNEL(float)
REGISTER_SANDWICH_NORM_CUDA_KERNEL(MLFloat16)
REGISTER_SANDWICH_NORM_CUDA_KERNEL(BFloat16)

#undef REGISTER_SANDWICH_NORM_CUDA_KERNEL

template <typename T>
SandwichNorm<T>::SandwichNorm(const OpKernelInfo& info)
    : CudaKernel(info),
      epsilon_(info.GetAttrOrDefault<float>("epsilon", 1e-5f)),
      post_epsilon_(info.GetAttrOrDefault<float>("post_epsilon", 1e-6f)) {
  ORT_ENFORCE(epsilon_ >= 0.0f && post_epsilon_ >= 0.0f, "SandwichNorm epsilons must be non-negative.");
  const Tensor* constant = nullptr;
  scale_is_constant_ = info.TryGetConstantInput(2, &constant);
  post_scale_is_constant_ = info.TryGetConstantInput(3, &constant);
}

template <typename T>
Status SandwichNorm<T>::ComputeInternal(OpKernelContext* context) const {
  using CudaT = typename OrtToCudaType<T>::type;
  const Tensor* residual = context->Input<Tensor>(0);
  const Tensor* update = context->Input<Tensor>(1);
  const Tensor* scale = context->Input<Tensor>(2);
  const Tensor* post_scale = context->Input<Tensor>(3);

  const auto& shape = residual->Shape();
  ORT_RETURN_IF_NOT(shape.NumDimensions() >= 1, "SandwichNorm: residual must have at least one dimension.");
  const int64_t hidden = shape[shape.NumDimensions() - 1];
  ORT_RETURN_IF_NOT(hidden > 0 && hidden <= std::numeric_limits<int>::max(),
                    "SandwichNorm: invalid hidden size ", hidden);
  ORT_RETURN_IF_NOT(scale->Shape().NumDimensions() == 1 && scale->Shape()[0] == hidden,
                    "SandwichNorm: scale must have shape [", hidden, "].");
  if (update != nullptr) {
    ORT_RETURN_IF_NOT(update->Shape() == shape, "SandwichNorm: update must have the residual's shape.");
    ORT_RETURN_IF_NOT(post_scale != nullptr, "SandwichNorm: post_scale is required with update.");
    ORT_RETURN_IF_NOT(post_scale->Shape().NumDimensions() == 1 && post_scale->Shape()[0] == hidden,
                      "SandwichNorm: post_scale must have shape [", hidden, "].");
  }

  Tensor* output = context->Output(0, shape);
  Tensor* residual_out = context->Output(1, shape);
  const int64_t rows = shape.Size() / hidden;
  if (rows == 0) {
    return Status::OK();
  }
  return LaunchSandwichNorm<CudaT>(
      Stream(context), reinterpret_cast<const CudaT*>(residual->Data<T>()),
      update == nullptr ? nullptr : reinterpret_cast<const CudaT*>(update->Data<T>()), scale->Data<float>(),
      (update == nullptr || post_scale == nullptr) ? nullptr : post_scale->Data<float>(),
      reinterpret_cast<CudaT*>(output->MutableData<T>()),
      residual_out == nullptr ? nullptr : reinterpret_cast<CudaT*>(residual_out->MutableData<T>()), rows,
      static_cast<int>(hidden), epsilon_, post_epsilon_,
      /*allow_pdl=*/scale_is_constant_ && (update == nullptr || post_scale_is_constant_));
}

template class SandwichNorm<float>;
template class SandwichNorm<MLFloat16>;
template class SandwichNorm<BFloat16>;

}  // namespace onnxruntime::contrib::cuda
