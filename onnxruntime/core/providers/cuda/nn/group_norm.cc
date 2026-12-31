// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/cuda/nn/group_norm.h"

#include <limits>
#include <type_traits>

#include "core/providers/cpu/nn/group_norm_helper.h"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/nn/group_norm_impl.h"

namespace onnxruntime {
namespace cuda {

#define REGISTER_KERNEL_TYPED(T)                                                           \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                                           \
      GroupNormalization,                                                                  \
      kOnnxDomain,                                                                         \
      21,                                                                                  \
      T,                                                                                   \
      kCudaExecutionProvider,                                                              \
      (*KernelDefBuilder::Create()).TypeConstraint("T", DataTypeImpl::GetTensorType<T>()), \
      GroupNorm<T>);

REGISTER_KERNEL_TYPED(float)
REGISTER_KERNEL_TYPED(double)
REGISTER_KERNEL_TYPED(MLFloat16)
REGISTER_KERNEL_TYPED(BFloat16)

template <typename T>
GroupNorm<T>::GroupNorm(const OpKernelInfo& info) : CudaKernel(info) {
  epsilon_ = info.GetAttrOrDefault<float>("epsilon", 1e-5f);
  ORT_ENFORCE(info.GetAttr<int64_t>("num_groups", &num_groups_).IsOK(), "Attribute num_groups is required.");
  ORT_ENFORCE(num_groups_ > 0, "Attribute num_groups must be > 0. num_groups=", num_groups_);
  stash_type_ = info.GetAttrOrDefault<int64_t>("stash_type", 1);
  ORT_THROW_IF_ERROR(GroupNormHelper::CheckStashType(stash_type_));
}

template <typename T>
Status GroupNorm<T>::ComputeInternal(OpKernelContext* context) const {
  using CudaT = typename ToCudaType<T>::MappedType;

  const Tensor* X = context->Input<Tensor>(0);
  const Tensor* scale = context->Input<Tensor>(1);
  const Tensor* bias = context->Input<Tensor>(2);

  GroupNormParams params;
  ORT_RETURN_IF_ERROR(GroupNormHelper::CheckInputs(X->Shape(), scale->Shape(), bias->Shape(), num_groups_, params));

  Tensor* Y = context->Output(0, X->Shape());
  if (X->Shape().Size() == 0) {
    return Status::OK();
  }

  // One thread block per (n, group), 32-bit indexing inside a group (the group base offset is 64-bit).
  // The margin keeps the block-strided loop counter from overflowing.
  constexpr int64_t kMaxInt = std::numeric_limits<int>::max() - 1024;
  ORT_RETURN_IF(params.group_size > kMaxInt || params.num_channels > kMaxInt ||
                    params.batch_size > kMaxInt / params.num_groups,
                "GroupNormalization: input is too large for the CUDA kernel. N=", params.batch_size,
                " C=", params.num_channels, " spatial_size=", params.spatial_size,
                " num_groups=", params.num_groups);

  const CudaT* x_data = reinterpret_cast<const CudaT*>(X->Data<T>());
  const CudaT* scale_data = reinterpret_cast<const CudaT*>(scale->Data<T>());
  const CudaT* bias_data = reinterpret_cast<const CudaT*>(bias->Data<T>());
  CudaT* y_data = reinterpret_cast<CudaT*>(Y->MutableData<T>());

  const int num_blocks = static_cast<int>(params.batch_size * params.num_groups);
  const int num_groups = static_cast<int>(params.num_groups);
  const int spatial_size = static_cast<int>(params.spatial_size);
  const int group_size = static_cast<int>(params.group_size);

  // Large groups are split across several blocks, which exchange per-chunk statistics (16 bytes per chunk).
  const int chunk_size = GroupNormChunkSize(num_blocks, group_size);
  IAllocatorUniquePtr<double2> chunk_stats;
  if (chunk_size < group_size) {
    chunk_stats = GetScratchBuffer<double2>(
        static_cast<size_t>(num_blocks) * GroupNormChunksPerGroup(group_size, chunk_size), GetComputeStream(context));
  }

  // stash_type is a minimum precision: double inputs are always computed in double.
  if constexpr (std::is_same_v<T, double>) {
    GroupNormImpl<CudaT, double>(Stream(context), x_data, scale_data, bias_data, y_data, chunk_stats.get(), num_blocks,
                                 num_groups, spatial_size, group_size, chunk_size, epsilon_);
  } else if (stash_type_ == 11) {
    GroupNormImpl<CudaT, double>(Stream(context), x_data, scale_data, bias_data, y_data, chunk_stats.get(), num_blocks,
                                 num_groups, spatial_size, group_size, chunk_size, epsilon_);
  } else {
    GroupNormImpl<CudaT, float>(Stream(context), x_data, scale_data, bias_data, y_data, chunk_stats.get(), num_blocks,
                                num_groups, spatial_size, group_size, chunk_size, epsilon_);
  }
  CUDA_RETURN_IF_ERROR(cudaGetLastError());
  return Status::OK();
}

}  // namespace cuda
}  // namespace onnxruntime
