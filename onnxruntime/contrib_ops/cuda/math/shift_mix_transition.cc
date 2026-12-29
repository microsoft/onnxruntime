// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/math/shift_mix_transition.h"

#include <type_traits>

#include "contrib_ops/cuda/math/shift_mix_transition_impl.h"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_type_conversion.h"
#include "core/providers/cuda/math/matmul_small_n_gemv.h"
#include "core/providers/cuda/shared_inc/fpgeneric.h"

using namespace onnxruntime::cuda;

namespace onnxruntime {
namespace contrib {
namespace cuda {

#define REGISTER_KERNEL_TYPED(T)                                  \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                  \
      ShiftMixTransition,                                         \
      kMSDomain,                                                  \
      1,                                                          \
      T,                                                          \
      kCudaExecutionProvider,                                     \
      (*KernelDefBuilder::Create())                               \
          .InputMemoryType(OrtMemTypeCPUInput, 6)                 \
          .TypeConstraint("T", DataTypeImpl::GetTensorType<T>()), \
      ShiftMixTransition<T>);

REGISTER_KERNEL_TYPED(BFloat16)
REGISTER_KERNEL_TYPED(MLFloat16)

#undef REGISTER_KERNEL_TYPED

template <typename T>
ShiftMixTransition<T>::ShiftMixTransition(const OpKernelInfo& info) : CudaKernel(info) {
  block_length_ = info.GetAttrOrDefault<int64_t>("block_length", 8);
  ORT_ENFORCE(block_length_ > 0, "ShiftMixTransition requires a positive block_length");
  epsilon_ = info.GetAttrOrDefault<float>("epsilon", 1e-6f);
  // The kernels read their weights before the producer of the rows has finished, which is only valid for constants.
  const Tensor* constant_input = nullptr;
  weights_are_constant_ = info.TryGetConstantInput(3, &constant_input) &&
                          (info.GetInputCount() <= 4 || (info.TryGetConstantInput(4, &constant_input) &&
                                                         info.TryGetConstantInput(5, &constant_input)));
}

template <typename T>
Status ShiftMixTransition<T>::ComputeInternal(OpKernelContext* context) const {
  using CudaT = std::conditional_t<std::is_same_v<T, MLFloat16>, half, __nv_bfloat16>;
  const Tensor* block_output = context->Input<Tensor>(0);
  const Tensor* finish_mix = context->Input<Tensor>(1);
  const Tensor* residual = context->Input<Tensor>(2);
  const Tensor* norm_weight = context->Input<Tensor>(3);
  const Tensor* mix_weight = context->InputCount() > 4 ? context->Input<Tensor>(4) : nullptr;
  const Tensor* base_mix = context->InputCount() > 5 ? context->Input<Tensor>(5) : nullptr;
  const Tensor* rows_per_block = context->InputCount() > 6 ? context->Input<Tensor>(6) : nullptr;
  int64_t block_length = block_length_;
  if (rows_per_block != nullptr) {
    ORT_RETURN_IF_NOT(rows_per_block->Shape().Size() == 1, "rows_per_block must have one value");
    block_length = *rows_per_block->Data<int64_t>();
    ORT_RETURN_IF_NOT(block_length > 0, "rows_per_block must be positive");
  }

  const TensorShape& shape = residual->Shape();
  ORT_RETURN_IF_NOT(shape.NumDimensions() == 2, "residual must have rank 2");
  const int64_t rows = shape[0];
  const int64_t hidden = shape[1];
  ORT_RETURN_IF_NOT(hidden > 0 && hidden % shift_mix::kVector == 0 && hidden <= shift_mix::kMaxHidden,
                    "ShiftMixTransition supports widths that are a multiple of 8 up to ", shift_mix::kMaxHidden);
  ORT_RETURN_IF_NOT(rows % block_length == 0, "The rows must form whole blocks of ", block_length);
  ORT_RETURN_IF_NOT(norm_weight->Shape().Size() == hidden, "norm_weight must have one value per column");
  ORT_RETURN_IF_NOT((block_output == nullptr) == (finish_mix == nullptr),
                    "block_output and finish_mix must be given together");
  ORT_RETURN_IF_NOT((mix_weight == nullptr) == (base_mix == nullptr), "mix_weight and base_mix must be given together");
  if (block_output != nullptr) {
    ORT_RETURN_IF_NOT(block_output->Shape() == shape, "block_output must have the shape of residual");
    ORT_RETURN_IF_NOT(finish_mix->Shape() == TensorShape({rows, 2, hidden}), "finish_mix must have shape (rows, 2, H)");
  }
  int64_t groups = 0;
  if (mix_weight != nullptr) {
    const TensorShape& w = mix_weight->Shape();
    ORT_RETURN_IF_NOT(w.NumDimensions() == 2 && w[0] == hidden && w[1] > 0 && w[1] % 4 == 0,
                      "mix_weight must have shape (H, 4 * G)");
    groups = w[1] / 4;
    ORT_RETURN_IF_NOT(hidden % groups == 0 && (hidden / groups) % shift_mix::kVector == 0,
                      "H / G must be a multiple of 8");
    ORT_RETURN_IF_NOT(base_mix->Shape().Size() == 4 * hidden, "base_mix must hold 4 * H values");
  }

  Tensor* output = context->Output(0, shape);
  Tensor* residual_out = context->Output(1, shape);
  Tensor* finish_mix_out = context->OutputCount() > 2 ? context->Output(2, TensorShape({rows, 2, hidden})) : nullptr;
  ORT_RETURN_IF_NOT(finish_mix_out == nullptr || mix_weight != nullptr, "finish_mix_out requires mix_weight");
  if (rows == 0) return Status::OK();

  const auto data = [](const Tensor* t) { return t ? reinterpret_cast<const CudaT*>(t->Data<T>()) : nullptr; };
  const auto mutable_data = [](Tensor* t) { return t ? reinterpret_cast<CudaT*>(t->MutableData<T>()) : nullptr; };
  const cudaStream_t stream = Stream(context);
  const int m = narrow<int>(rows);
  const int h = narrow<int>(hidden);
  const int block = narrow<int>(block_length);

  IAllocatorUniquePtr<T> scratch;
  CudaT* normed = mutable_data(output);
  CudaT* projection = nullptr;
  if (mix_weight != nullptr) {
    scratch = GetScratchBuffer<T>(static_cast<size_t>(rows * (hidden + 4 * groups)), GetComputeStream(context));
    normed = reinterpret_cast<CudaT*>(scratch.get());
    projection = normed + rows * hidden;
  }
  ORT_RETURN_IF_ERROR(shift_mix::LaunchFinishNorm<CudaT>(stream, data(block_output), data(finish_mix), data(residual),
                                                         data(norm_weight), normed, mutable_data(residual_out), m, h,
                                                         block, epsilon_, weights_are_constant_));
  if (mix_weight == nullptr) return Status::OK();

  const int columns = narrow<int>(4 * groups);
  int cluster = weights_are_constant_ && !cluster_failed_.load(std::memory_order_relaxed)
                    ? SmallMClusterGemvClusterSize(rows, columns, hidden, normed, data(mix_weight), projection)
                    : 0;
  if (cluster > 0 &&
      !LaunchSmallMClusterGemv<CudaT>(stream, normed, data(mix_weight), projection, m, columns, h, cluster).IsOK()) {
    static_cast<void>(cudaGetLastError());
    cluster_failed_.store(true, std::memory_order_relaxed);
    cluster = 0;
  }
  if (cluster == 0) {
    const CudaT one = onnxruntime::cuda::OrtToCudaType<T>::FromFloat(1.f);
    const CudaT zero = onnxruntime::cuda::OrtToCudaType<T>::FromFloat(0.f);
    CUBLAS_RETURN_IF_ERROR(cublasGemmHelper(GetCublasHandle(context), CUBLAS_OP_N, CUBLAS_OP_N, columns, m, h, &one,
                                            data(mix_weight), columns, normed, h, &zero, projection, columns,
                                            GetDeviceProp(), UseTF32()));
  }
  LOGS_DEFAULT(VERBOSE) << "ShiftMixTransition: using the " << (cluster > 0 ? "cluster" : "cuBLAS") << " projection";
  return shift_mix::LaunchPrepare<CudaT>(stream, normed, projection, data(base_mix), mutable_data(output),
                                         mutable_data(finish_mix_out), m, h, narrow<int>(groups), block,
                                         weights_are_constant_);
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime