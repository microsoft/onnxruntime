// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/bert/wide_residual_norm.h"

#include <limits>

#include "contrib_ops/cuda/bert/wide_residual_norm_impl.h"
#include "core/providers/cuda/cuda_type_conversion.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

#define REGISTER_WIDE_RESIDUAL_KERNELS(T)                                                                   \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                                                            \
      WideResidualNorm, kMSDomain, 1, T, kCudaExecutionProvider,                                            \
      (*KernelDefBuilder::Create())                                                                         \
          .TypeConstraint("T", DataTypeImpl::GetTensorType<T>())                                            \
          .TypeConstraint("U", {DataTypeImpl::GetTensorType<float>(),                                       \
                                DataTypeImpl::GetTensorType<MLFloat16>(),                                   \
                                DataTypeImpl::GetTensorType<BFloat16>()})                                   \
          .MayInplace(0, 0),                                                                                \
      WideResidualNorm<T>);                                                                                 \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                                                            \
      SquaredRelu, kMSDomain, 1, T, kCudaExecutionProvider,                                                 \
      (*KernelDefBuilder::Create()).TypeConstraint("T", DataTypeImpl::GetTensorType<T>()).MayInplace(0, 0), \
      SquaredRelu<T>);                                                                                      \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                                                            \
      GatedGroupRMSNorm, kMSDomain, 1, T, kCudaExecutionProvider,                                           \
      (*KernelDefBuilder::Create()).TypeConstraint("T", DataTypeImpl::GetTensorType<T>()),                  \
      GatedGroupRMSNorm<T>);

REGISTER_WIDE_RESIDUAL_KERNELS(float)
REGISTER_WIDE_RESIDUAL_KERNELS(MLFloat16)
REGISTER_WIDE_RESIDUAL_KERNELS(BFloat16)

#undef REGISTER_WIDE_RESIDUAL_KERNELS

template <typename T>
WideResidualNorm<T>::WideResidualNorm(const OpKernelInfo& info) : CudaKernel(info) {
  epsilon_ = info.GetAttrOrDefault<float>("epsilon", 1e-5f);
}

template <typename T>
Status WideResidualNorm<T>::ComputeInternal(OpKernelContext* context) const {
  using CudaT = typename onnxruntime::cuda::OrtToCudaType<T>::type;
  const Tensor* streams = context->Input<Tensor>(0);
  const Tensor* read_weights = context->Input<Tensor>(1);
  const Tensor* norm_weights = context->Input<Tensor>(2);
  const Tensor* update = context->Input<Tensor>(3);
  const Tensor* retain = context->Input<Tensor>(4);
  const Tensor* write = context->Input<Tensor>(5);
  const Tensor* update1 = context->Input<Tensor>(6);

  const auto& s = streams->Shape();
  ORT_RETURN_IF_NOT(s.NumDimensions() == 3, "WideResidualNorm: streams must be (N, C, H).");
  const int64_t rows = s[0], num_streams = s[1], hidden = s[2];
  ORT_RETURN_IF_NOT(hidden % 4 == 0 && hidden > 0, "WideResidualNorm: hidden size must be a positive multiple of 4.");
  ORT_RETURN_IF_NOT(rows <= std::numeric_limits<int>::max() && hidden <= std::numeric_limits<int>::max(),
                    "WideResidualNorm: tensor too large.");
  const auto& rw = read_weights->Shape();
  ORT_RETURN_IF_NOT(rw.NumDimensions() == 2 && rw[1] == num_streams && (rw[0] == 1 || rw[0] == 2),
                    "WideResidualNorm: read_weights must be (R, C) with R in {1, 2}.");
  const int64_t num_reads = rw[0];
  const auto& nw = norm_weights->Shape();
  ORT_RETURN_IF_NOT(nw.NumDimensions() == 2 && nw[0] == num_reads && nw[1] == hidden,
                    "WideResidualNorm: norm_weights must be (R, H).");

  int update_dtype = 0;
  if (update != nullptr) {
    const auto& u = update->Shape();
    ORT_RETURN_IF_NOT(u.NumDimensions() == 2 && u[0] == rows && u[1] == hidden, "WideResidualNorm: update must be (N, H).");
    ORT_RETURN_IF_NOT(retain != nullptr && write != nullptr && retain->Shape().Size() == num_streams &&
                          write->Shape().Size() == num_streams,
                      "WideResidualNorm: retain and write must have C entries when update is given.");
    update_dtype = update->IsDataType<float>() ? 1 : update->IsDataType<MLFloat16>() ? 2
                                                                                     : 3;
    if (update1 != nullptr) {
      ORT_RETURN_IF_NOT(update1->Shape() == u, "WideResidualNorm: update_1 must have the shape of update.");
    }
  } else {
    ORT_RETURN_IF_NOT(update1 == nullptr, "WideResidualNorm: update_1 requires update.");
  }

  Tensor* streams_out = context->Output(0, s);
  TensorShape out_shape({rows, hidden});
  Tensor* output0 = context->Output(1, out_shape);
  Tensor* output1 = context->Output(2, out_shape);
  ORT_RETURN_IF_NOT(output0 != nullptr && (num_reads == 1 || output1 != nullptr),
                    "WideResidualNorm: every read needs an output.");

  return LaunchWideResidualNorm<CudaT>(
      Stream(context), streams->Data<float>(), read_weights->Data<float>(),
      reinterpret_cast<const CudaT*>(norm_weights->Data<T>()), update != nullptr ? update->DataRaw() : nullptr,
      update1 != nullptr ? update1->DataRaw() : nullptr, update_dtype, retain != nullptr ? retain->Data<float>() : nullptr,
      write != nullptr ? write->Data<float>() : nullptr,
      streams_out != nullptr ? streams_out->MutableData<float>() : nullptr,
      reinterpret_cast<CudaT*>(output0->MutableData<T>()),
      output1 != nullptr ? reinterpret_cast<CudaT*>(output1->MutableData<T>()) : nullptr, static_cast<int>(rows),
      static_cast<int>(num_streams), static_cast<int>(hidden), static_cast<int>(num_reads), epsilon_);
}

template <typename T>
SquaredRelu<T>::SquaredRelu(const OpKernelInfo& info) : CudaKernel(info) {
  clamp_ = info.GetAttrOrDefault<float>("clamp", 0.0f);
}

template <typename T>
Status SquaredRelu<T>::ComputeInternal(OpKernelContext* context) const {
  using CudaT = typename onnxruntime::cuda::OrtToCudaType<T>::type;
  const Tensor* x = context->Input<Tensor>(0);
  Tensor* y = context->Output(0, x->Shape());
  return LaunchSquaredRelu<CudaT>(Stream(context), reinterpret_cast<const CudaT*>(x->Data<T>()),
                                  reinterpret_cast<CudaT*>(y->MutableData<T>()), x->Shape().Size(), clamp_);
}

template <typename T>
GatedGroupRMSNorm<T>::GatedGroupRMSNorm(const OpKernelInfo& info) : CudaKernel(info) {
  group_size_ = info.GetAttrOrDefault<int64_t>("group_size", 64);
  epsilon_ = info.GetAttrOrDefault<float>("epsilon", 1e-5f);
}

template <typename T>
Status GatedGroupRMSNorm<T>::ComputeInternal(OpKernelContext* context) const {
  using CudaT = typename onnxruntime::cuda::OrtToCudaType<T>::type;
  const Tensor* x = context->Input<Tensor>(0);
  const Tensor* z = context->Input<Tensor>(1);
  const Tensor* scale = context->Input<Tensor>(2);
  const auto& shape = x->Shape();
  ORT_RETURN_IF_NOT(shape.NumDimensions() >= 1 && z->Shape() == shape, "GatedGroupRMSNorm: Z must match X.");
  const int64_t width = shape[shape.NumDimensions() - 1];
  ORT_RETURN_IF_NOT(scale->Shape().Size() == width, "GatedGroupRMSNorm: scale must have the last dimension of X.");
  ORT_RETURN_IF_NOT(group_size_ > 0 && group_size_ % 32 == 0 && group_size_ <= 256,
                    "GatedGroupRMSNorm: group_size must be a multiple of 32 in [32, 256].");
  ORT_RETURN_IF_NOT(width % group_size_ == 0 && width <= std::numeric_limits<int>::max(),
                    "GatedGroupRMSNorm: group_size must divide the last dimension.");
  Tensor* y = context->Output(0, shape);
  if (shape.Size() == 0) return Status::OK();
  return LaunchGatedGroupRMSNorm<CudaT>(Stream(context), reinterpret_cast<const CudaT*>(x->Data<T>()),
                                        reinterpret_cast<const CudaT*>(z->Data<T>()),
                                        reinterpret_cast<const CudaT*>(scale->Data<T>()),
                                        reinterpret_cast<CudaT*>(y->MutableData<T>()), shape.Size() / width,
                                        static_cast<int>(width), static_cast<int>(group_size_), epsilon_);
}

template class WideResidualNorm<float>;
template class WideResidualNorm<MLFloat16>;
template class WideResidualNorm<BFloat16>;
template class SquaredRelu<float>;
template class SquaredRelu<MLFloat16>;
template class SquaredRelu<BFloat16>;
template class GatedGroupRMSNorm<float>;
template class GatedGroupRMSNorm<MLFloat16>;
template class GatedGroupRMSNorm<BFloat16>;

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
