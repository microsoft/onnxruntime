// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/quantization/fast_walsh_hadamard.h"

#include <cmath>
#include <limits>
#include <type_traits>

#include "core/framework/allocator.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

#define REGISTER_FAST_WALSH_HADAMARD_CUDA(T)                               \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                           \
      FastWalshHadamard,                                                   \
      kMSDomain, 1,                                                        \
      T,                                                                   \
      kCudaExecutionProvider,                                              \
      (*KernelDefBuilder::Create())                                        \
          .MayInplace(0, 0)                                                \
          .TypeConstraint("T", DataTypeImpl::GetTensorType<T>())           \
          .TypeConstraint("Tscale", DataTypeImpl::GetTensorType<float>()), \
      FastWalshHadamard<T>);

REGISTER_FAST_WALSH_HADAMARD_CUDA(float)
REGISTER_FAST_WALSH_HADAMARD_CUDA(MLFloat16)
REGISTER_FAST_WALSH_HADAMARD_CUDA(BFloat16)

#undef REGISTER_FAST_WALSH_HADAMARD_CUDA

template <typename T>
FastWalshHadamard<T>::FastWalshHadamard(const OpKernelInfo& info) : CudaKernel(info) {
  ORT_ENFORCE(info.GetAttr<int64_t>("block_size", &block_size_).IsOK(),
              "FastWalshHadamard requires block_size attribute");
  ORT_ENFORCE(block_size_ >= 1 && block_size_ <= 4096 && (block_size_ & (block_size_ - 1)) == 0,
              "FastWalshHadamard block_size must be a power of two in [1, 4096], got ", block_size_);
  inv_sqrt_ = static_cast<float>(std::pow(static_cast<double>(block_size_), -0.5));
}

template <typename T>
Status FastWalshHadamard<T>::ComputeInternal(OpKernelContext* context) const {
  const Tensor* x = context->Input<Tensor>(0);
  const Tensor* pre_scale = context->InputCount() > 1 ? context->Input<Tensor>(1) : nullptr;
  const Tensor* post_scale = context->InputCount() > 2 ? context->Input<Tensor>(2) : nullptr;

  ORT_RETURN_IF_NOT(x != nullptr, "FastWalshHadamard requires input X");
  const auto& shape = x->Shape();
  ORT_RETURN_IF_NOT(shape.NumDimensions() >= 1, "FastWalshHadamard input X must have rank >= 1");

  const size_t last_axis = shape.NumDimensions() - 1;
  const int64_t k = shape[last_axis];
  const int64_t rows = shape.SizeToDimension(last_axis);
  ORT_RETURN_IF_NOT(k > 0 && (k % block_size_) == 0,
                    "FastWalshHadamard last dimension K=", k,
                    " must be positive and divisible by block_size=", block_size_);

  size_t row_bytes = 0, total_bytes = 0;
  ORT_RETURN_IF_NOT(
      rows >= 0 &&
          IAllocator::CalcMemSizeForArray(static_cast<size_t>(k), sizeof(T), &row_bytes) &&
          IAllocator::CalcMemSizeForArray(static_cast<size_t>(rows), row_bytes, &total_bytes) &&
          total_bytes <= static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max()),
      "FastWalshHadamard tensor byte size exceeds the supported address range");

  auto check_scale = [&](const Tensor* s, const char* name) -> Status {
    if (s == nullptr) return Status::OK();
    ORT_RETURN_IF_NOT(s->Shape().NumDimensions() == 1 && s->Shape()[0] == k,
                      "FastWalshHadamard ", name, " must have shape [K]");
    return Status::OK();
  };
  ORT_RETURN_IF_ERROR(check_scale(pre_scale, "pre_scale"));
  ORT_RETURN_IF_ERROR(check_scale(post_scale, "post_scale"));

  Tensor* y = context->Output(0, shape);
  if (rows == 0) return Status::OK();

  constexpr int kElemType =
      std::is_same_v<T, float> ? 1 : (std::is_same_v<T, MLFloat16> ? 10 : 16);
  return LaunchFastWalshHadamardCuda(
      Stream(context),
      x->DataRaw(),
      pre_scale ? pre_scale->Data<float>() : nullptr,
      post_scale ? post_scale->Data<float>() : nullptr,
      y->MutableDataRaw(),
      kElemType,
      rows,
      k,
      static_cast<int>(block_size_),
      inv_sqrt_);
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
