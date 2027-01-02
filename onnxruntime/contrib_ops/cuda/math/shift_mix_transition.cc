// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/math/shift_mix_transition.h"

#include <type_traits>

#include "contrib_ops/cuda/math/shift_mix_transition_impl.h"
#include "core/platform/env_var_utils.h"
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
  const Tensor* value = nullptr;
  rows_per_block_is_constant_ = info.GetInputCount() > 6 && info.TryGetConstantInput(6, &value) && value != nullptr;
  norm_is_constant_ = info.TryGetConstantInput(3, &value);
  mix_is_constant_ = info.GetInputCount() > 5 && info.TryGetConstantInput(4, &value) && info.TryGetConstantInput(5, &value);
}

namespace {

constexpr int kMixWeightInput = 4;

class CudaDeviceGuard {
 public:
  Status SetDevice(int device_id) {
    CUDA_RETURN_IF_ERROR(cudaGetDevice(&previous_device_));
    if (previous_device_ != device_id) {
      CUDA_RETURN_IF_ERROR(cudaSetDevice(device_id));
      restore_device_ = true;
    }
    return Status::OK();
  }

  ~CudaDeviceGuard() {
    if (restore_device_) {
      ORT_IGNORE_RETURN_VALUE(CUDA_CALL(cudaSetDevice(previous_device_)));
    }
  }

 private:
  int previous_device_{-1};
  bool restore_device_{false};
};

template <typename T>
using CudaTypeOf = std::conditional_t<std::is_same_v<T, MLFloat16>, half, __nv_bfloat16>;

}  // namespace

template <typename T>
Status ShiftMixTransition<T>::PrePack(const Tensor& tensor, int input_idx, AllocatorPtr alloc, bool& is_packed,
                                      PrePackedWeights* /*prepacked_weights*/) {
  is_packed = false;
  // ORT_SHIFT_MIX_FUSED=0 keeps the three separate kernels, to compare the two on another GPU.
  const bool fused = ParseEnvironmentVariableWithDefault<int>("ORT_SHIFT_MIX_FUSED", 1) != 0;
  if (input_idx != kMixWeightInput || !norm_is_constant_ || !mix_is_constant_ || !fused) return Status::OK();
  CudaDeviceGuard device_guard;
  ORT_RETURN_IF_ERROR(device_guard.SetDevice(GetDeviceId()));
  const TensorShape& shape = tensor.Shape();
  if (shape.NumDimensions() != 2 || shape[1] <= 0 || shape[1] % 4 != 0 ||
      !shift_mix::SupportsFused(shape[0], shape[1] / 4)) {
    return Status::OK();
  }
  // The fused kernel has a thread block per group, which fills an SM. On a GPU with fewer SMs the blocks would wait for one
  // another, and two waves already take as long as the three kernels.
  if (shape[1] / 4 > GetDeviceProp().multiProcessorCount) return Status::OK();
  const size_t count = narrow<size_t>(shape.Size());
  packed_mix_ = IAllocator::MakeUniquePtr<T>(alloc, count, true);
  // The buffers of this function are released on return, so the kernel has to be done by then.
  const cudaStream_t stream = cudaStreamPerThread;
  const T* source = tensor.Data<T>();
  IAllocatorUniquePtr<T> staged;
  if (tensor.Location().device.Type() != OrtDevice::GPU) {
    staged = IAllocator::MakeUniquePtr<T>(alloc, count, true);
    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(staged.get(), source, count * sizeof(T), cudaMemcpyDefault, stream));
    source = staged.get();
  }
  ORT_RETURN_IF_ERROR(shift_mix::LaunchPackMix<CudaTypeOf<T>>(stream, reinterpret_cast<const CudaTypeOf<T>*>(source),
                                                              reinterpret_cast<CudaTypeOf<T>*>(packed_mix_.get()),
                                                              narrow<int>(shape[0]), narrow<int>(shape[1] / 4)));
  CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));
  // The three kernels for more rows read the weight as it is, so ORT has to keep it (is_packed stays false).
  return Status::OK();
}

template <typename T>
Status ShiftMixTransition<T>::ComputeInternal(OpKernelContext* context) const {
  using CudaT = CudaTypeOf<T>;
  const Tensor* block_output = context->Input<Tensor>(0);
  const Tensor* finish_mix = context->Input<Tensor>(1);
  const Tensor* residual = context->Input<Tensor>(2);
  const Tensor* norm_weight = context->Input<Tensor>(3);
  const Tensor* mix_weight = context->InputCount() > 4 ? context->Input<Tensor>(kMixWeightInput) : nullptr;
  const bool has_mix = mix_weight != nullptr;
  const Tensor* base_mix = context->InputCount() > 5 ? context->Input<Tensor>(5) : nullptr;
  const Tensor* rows_per_block = context->InputCount() > 6 ? context->Input<Tensor>(6) : nullptr;
  const cudaStream_t stream = Stream(context);
  const bool constant_weights = norm_is_constant_ && (!has_mix || mix_is_constant_);
  int64_t block_length = block_length_;
  if (rows_per_block != nullptr) {
    if (!rows_per_block_is_constant_) {
      cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
      CUDA_RETURN_IF_ERROR(cudaStreamIsCapturing(stream, &capture_status));
      ORT_RETURN_IF(capture_status != cudaStreamCaptureStatusNone,
                    "ShiftMixTransition cannot capture a nonconstant rows_per_block input because its value is "
                    "embedded in the kernel launch. Use a constant initializer or disable CUDA Graph capture.");
    }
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
  ORT_RETURN_IF_NOT(has_mix == (base_mix != nullptr), "mix_weight and base_mix must be given together");
  if (block_output != nullptr) {
    ORT_RETURN_IF_NOT(block_output->Shape() == shape, "block_output must have the shape of residual");
    ORT_RETURN_IF_NOT(finish_mix->Shape() == TensorShape({rows, 2, hidden}), "finish_mix must have shape (rows, 2, H)");
  }
  int64_t groups = 0;
  if (has_mix) {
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
  ORT_RETURN_IF_NOT(finish_mix_out == nullptr || has_mix, "finish_mix_out requires mix_weight");
  if (rows == 0) return Status::OK();

  const auto data = [](const Tensor* t) { return t ? reinterpret_cast<const CudaT*>(t->Data<T>()) : nullptr; };
  const auto mutable_data = [](Tensor* t) { return t ? reinterpret_cast<CudaT*>(t->MutableData<T>()) : nullptr; };
  const int m = narrow<int>(rows);
  const int h = narrow<int>(hidden);
  const int block = narrow<int>(block_length);

  if (packed_mix_ && rows <= shift_mix::kMaxFusedRows) {
    IAllocatorUniquePtr<T> sums;
    CudaT* running = mutable_data(residual_out);
    if (running == nullptr) {
      sums = GetScratchBuffer<T>(static_cast<size_t>(rows * hidden), GetComputeStream(context));
      running = reinterpret_cast<CudaT*>(sums.get());
    }
    auto inverse_rms = GetScratchBuffer<float>(static_cast<size_t>(rows), GetComputeStream(context));
    LOGS_DEFAULT(VERBOSE) << "ShiftMixTransition: using the fused projection";
    return shift_mix::LaunchFused<CudaT>(stream, data(block_output), data(finish_mix), data(residual), data(norm_weight),
                                         reinterpret_cast<const CudaT*>(packed_mix_.get()), data(base_mix),
                                         mutable_data(output), running, mutable_data(finish_mix_out), inverse_rms.get(), m, h,
                                         narrow<int>(groups), block, epsilon_, constant_weights);
  }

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
                                                         block, epsilon_, constant_weights));
  if (mix_weight == nullptr) return Status::OK();

  const int columns = narrow<int>(4 * groups);
  int cluster = constant_weights && !cluster_failed_.load(std::memory_order_relaxed)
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
                                         constant_weights);
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime