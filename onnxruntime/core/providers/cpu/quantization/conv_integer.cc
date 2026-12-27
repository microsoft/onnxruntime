// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>

#include "core/framework/op_kernel.h"
#include "core/providers/cpu/nn/conv_attributes.h"
#include "core/common/safeint.h"
#include "core/providers/common.h"
#include "core/util/math.h"
#include "core/util/math_cpuonly.h"
#include "core/util/qmath.h"

namespace onnxruntime {

using ConvPadVector = ConvAttributes::ConvPadVector;

class ConvInteger : public OpKernel {
 public:
  explicit ConvInteger(const OpKernelInfo& info) : OpKernel(info), conv_attrs_(info) {}

  Status Compute(OpKernelContext* context) const override;

  ConvAttributes conv_attrs_;

 private:
  static bool UseDepthwiseKernel(int64_t channels, gsl::span<const int64_t> kernel_shape, int64_t input_image_size,
                                 concurrency::ThreadPool* thread_pool);

  static Status ComputeDepthwise(OpKernelContext* context, const Tensor& X, const Tensor& W,
                                 uint8_t X_zero_point, uint8_t W_zero_point,
                                 gsl::span<const int64_t> kernel_shape, gsl::span<const int64_t> strides,
                                 gsl::span<const int64_t> dilations, gsl::span<const int64_t> pads, Tensor& Y);
};

ONNX_OPERATOR_KERNEL_EX(
    ConvInteger,
    kOnnxDomain,
    10,
    kCpuExecutionProvider,
    KernelDefBuilder()
        .TypeConstraint("T1", {DataTypeImpl::GetTensorType<uint8_t>(),
                               DataTypeImpl::GetTensorType<int8_t>()})
        .TypeConstraint("T2", {DataTypeImpl::GetTensorType<uint8_t>(),
                               DataTypeImpl::GetTensorType<int8_t>()})
        .TypeConstraint("T3", DataTypeImpl::GetTensorType<int32_t>()),
    ConvInteger);

Status ConvInteger::Compute(OpKernelContext* context) const {
  const auto input_defs = Node().InputDefs();
  size_t num_inputs = input_defs.size();
  const auto* X = context->Input<Tensor>(0);
  const auto* W = context->Input<Tensor>(1);
  uint8_t input_offset = 0;
  uint8_t filter_offset = 0;
  if (num_inputs >= 3 && input_defs[2]->Exists()) {
    const auto* X_Zero_Point = context->Input<Tensor>(2);
    ORT_ENFORCE(IsScalarOr1ElementVector(X_Zero_Point), "Must be a scalar or 1D tensor or size 1.");
    input_offset = *static_cast<const uint8_t*>(X_Zero_Point->DataRaw());
  }
  if (num_inputs >= 4 && input_defs[3]->Exists()) {
    const auto* W_Zero_Point = context->Input<Tensor>(3);
    ORT_ENFORCE(IsScalarOr1ElementVector(W_Zero_Point), "Non per-tensor quantization is not supported now.");
    filter_offset = *static_cast<const uint8_t*>(W_Zero_Point->DataRaw());
  }

  ORT_RETURN_IF_ERROR(conv_attrs_.ValidateInputShape(X, W));
  const int64_t N = X->Shape()[0];
  const int64_t C = X->Shape()[1];
  const int64_t M = W->Shape()[0];

  TensorShapeVector kernel_shape;
  ORT_RETURN_IF_ERROR(conv_attrs_.ComputeKernelShape(W->Shape(), kernel_shape));

  ConvPadVector pads(conv_attrs_.pads);
  if (pads.empty()) {
    pads.resize(kernel_shape.size() * 2, 0);
  }
  TensorShapeVector dilations(conv_attrs_.dilations);
  if (dilations.empty()) {
    dilations.resize(kernel_shape.size(), 1);
  }
  TensorShapeVector strides(conv_attrs_.strides);
  if (strides.empty()) {
    strides.resize(kernel_shape.size(), 1);
  }

  TensorShapeVector Y_dims({N, M});
  TensorShape input_shape = X->Shape().Slice(2);
  ORT_RETURN_IF_ERROR(conv_attrs_.InferPadsAndOutputShape(input_shape, kernel_shape, strides, dilations, pads, Y_dims));
  Tensor* Y = context->Output(0, TensorShape(Y_dims));
  TensorShape output_shape = Y->Shape().Slice(2);

  // Bail out early if one of the dimensions is zero.
  if (Y->Shape().Size() == 0) {
    return Status::OK();
  }

  const int64_t input_image_size = input_shape.Size();
  const int64_t output_image_size = output_shape.Size();
  const int64_t kernel_size = TensorShape(kernel_shape).Size();

  concurrency::ThreadPool* thread_pool = context->GetOperatorThreadPool();

  if (C == conv_attrs_.group && M == conv_attrs_.group &&
      UseDepthwiseKernel(C, kernel_shape, input_image_size, thread_pool)) {
    return ComputeDepthwise(context, *X, *W, input_offset, filter_offset, kernel_shape, strides, dilations, pads, *Y);
  }

  const int64_t X_offset = C / conv_attrs_.group * input_image_size;
  const int64_t Y_offset = Y->Shape().Size() / Y->Shape()[0] / conv_attrs_.group;
  const int64_t W_offset = W->Shape().Size() / conv_attrs_.group;
  const int64_t kernel_dim = C / conv_attrs_.group * kernel_size;
  const int64_t col_buffer_size = kernel_dim * output_image_size;

  const size_t kernel_rank = kernel_shape.size();

  BufferUniquePtr col_buffer;

  // Pointwise convolutions can use the original input tensor in place,
  // otherwise a temporary buffer is required for the im2col transform.
  if (kernel_size != 1 || !conv_attrs_.HasStridesOneAndNoPadding()) {
    AllocatorPtr alloc;
    ORT_RETURN_IF_ERROR(context->GetTempSpaceAllocator(&alloc));

    auto* col_data = alloc->Alloc(SafeInt<size_t>(sizeof(uint8_t)) * col_buffer_size);
    col_buffer = BufferUniquePtr(col_data, BufferDeleter(std::move(alloc)));
  }

  auto* col_buffer_data = static_cast<uint8_t*>(col_buffer.get());

  const auto* Xdata = static_cast<const uint8_t*>(X->DataRaw());
  const auto* Wdata = static_cast<const uint8_t*>(W->DataRaw());
  bool X_is_signed = X->IsDataType<int8_t>();
  auto* Ydata = Y->MutableData<int32_t>();

  for (int image_id = 0; image_id < N; ++image_id) {
    for (int group_id = 0; group_id < conv_attrs_.group; ++group_id) {
      if (col_buffer_data != nullptr) {
        if (kernel_rank == 2) {
          if (X_is_signed) {
            math::Im2col<int8_t, StorageOrder::NCHW>()(
                reinterpret_cast<const int8_t*>(Xdata),
                C / conv_attrs_.group,
                input_shape[0],
                input_shape[1],
                kernel_shape[0],
                kernel_shape[1],
                dilations[0],
                dilations[1],
                pads[0],
                pads[1],
                pads[2],
                pads[3],
                strides[0],
                strides[1],
                reinterpret_cast<int8_t*>(col_buffer_data),
                static_cast<int8_t>(input_offset));
          } else {
            math::Im2col<uint8_t, StorageOrder::NCHW>()(
                Xdata,
                C / conv_attrs_.group,
                input_shape[0],
                input_shape[1],
                kernel_shape[0],
                kernel_shape[1],
                dilations[0],
                dilations[1],
                pads[0],
                pads[1],
                pads[2],
                pads[3],
                strides[0],
                strides[1],
                col_buffer_data,
                input_offset);
          }
        } else {
          if (X_is_signed) {
            math::Im2col<int8_t, StorageOrder::NCHW>()(
                reinterpret_cast<const int8_t*>(Xdata),
                input_shape.GetDims().data(),
                output_shape.GetDims().data(),
                kernel_dim,
                kernel_shape.data(),
                strides.data(),
                dilations.data(),
                pads.data(),
                static_cast<int>(kernel_rank),
                reinterpret_cast<int8_t*>(col_buffer_data),
                false,
                static_cast<int8_t>(input_offset));
          } else {
            math::Im2col<uint8_t, StorageOrder::NCHW>()(
                Xdata,
                input_shape.GetDims().data(),
                output_shape.GetDims().data(),
                kernel_dim,
                kernel_shape.data(),
                strides.data(),
                dilations.data(),
                pads.data(),
                static_cast<int>(kernel_rank),
                col_buffer_data,
                false,
                input_offset);
          }
        }
      }

      MLAS_GEMM_QUANT_SHAPE_PARAMS gemm_shape;
      gemm_shape.M = static_cast<size_t>(M / conv_attrs_.group);
      gemm_shape.N = static_cast<size_t>(output_image_size);
      gemm_shape.K = static_cast<size_t>(kernel_dim);
      gemm_shape.AIsSigned = W->IsDataType<int8_t>();
      gemm_shape.BIsSigned = X_is_signed;

      MLAS_GEMM_QUANT_DATA_PARAMS gemm_params;
      gemm_params.A = Wdata + group_id * W_offset;
      gemm_params.lda = static_cast<size_t>(kernel_dim);
      gemm_params.ZeroPointA = filter_offset;
      gemm_params.B = (col_buffer_data == nullptr) ? Xdata : col_buffer_data;
      gemm_params.ldb = static_cast<size_t>(output_image_size);
      gemm_params.ZeroPointB = &input_offset;
      gemm_params.C = Ydata;
      gemm_params.ldc = static_cast<size_t>(output_image_size);

      MlasGemm(gemm_shape, gemm_params, thread_pool);

      Xdata += X_offset;
      Ydata += Y_offset;
    }
  }

  return Status::OK();
}

// MlasConvDepthwise computes 8 channels at a time and the remaining ones without vector instructions, which is slower
// than one MlasGemm per channel. It also needs the input and the output transposed. Measurements show that this isn't
// worth it for few channels, for 1D, narrow, and small kernels, or when the input or the filter is too large for the
// caches.
bool ConvInteger::UseDepthwiseKernel(int64_t channels, gsl::span<const int64_t> kernel_shape, int64_t input_image_size,
                                     concurrency::ThreadPool* thread_pool) {
#if defined(MLAS_TARGET_AMD64) || defined(MLAS_TARGET_ARM64)
  constexpr int64_t min_channels = 32;
  constexpr int64_t min_kernel_size = 9;
  constexpr int64_t max_filter_size = 64 * 1024;
  constexpr int64_t max_input_size = 8 * 1024 * 1024;
  constexpr int64_t max_single_thread_input_size = 512 * 1024;

  if (channels < min_channels || channels % 8 != 0 || kernel_shape.size() == 1 || kernel_shape.back() == 1) {
    return false;
  }

  const int64_t kernel_size = TensorShape(kernel_shape).Size();
  if (kernel_size < min_kernel_size || channels * kernel_size > max_filter_size) {
    return false;
  }

  const bool single_thread = concurrency::ThreadPool::DegreeOfParallelism(thread_pool) == 1;
  return channels * input_image_size <= (single_thread ? max_single_thread_input_size : max_input_size);
#else
  ORT_UNUSED_PARAMETER(channels);
  ORT_UNUSED_PARAMETER(kernel_shape);
  ORT_UNUSED_PARAMETER(input_image_size);
  ORT_UNUSED_PARAMETER(thread_pool);
  return false;
#endif
}

Status ConvInteger::ComputeDepthwise(OpKernelContext* context, const Tensor& X, const Tensor& W,
                                     uint8_t X_zero_point, uint8_t W_zero_point,
                                     gsl::span<const int64_t> kernel_shape, gsl::span<const int64_t> strides,
                                     gsl::span<const int64_t> dilations, gsl::span<const int64_t> pads, Tensor& Y) {
  const TensorShape input_shape = X.Shape().Slice(2);
  const TensorShape output_shape = Y.Shape().Slice(2);
  const size_t batch_size = narrow<size_t>(X.Shape()[0]);
  const size_t channels = narrow<size_t>(X.Shape()[1]);
  const size_t input_image_size = narrow<size_t>(input_shape.Size());
  const size_t output_image_size = narrow<size_t>(output_shape.Size());
  const size_t kernel_size = narrow<size_t>(TensorShape(kernel_shape).Size());

  AllocatorPtr alloc;
  ORT_RETURN_IF_ERROR(context->GetTempSpaceAllocator(&alloc));
  concurrency::ThreadPool* thread_pool = context->GetOperatorThreadPool();

  // MlasConvDepthwise expects the channels in the last dimension of the input and the filter.
  auto X_nhwc = IAllocator::MakeUniquePtr<uint8_t>(alloc, SafeInt<size_t>(channels) * input_image_size);
  auto W_hwc = IAllocator::MakeUniquePtr<uint8_t>(alloc, SafeInt<size_t>(channels) * kernel_size);
  MlasTranspose(static_cast<const uint8_t*>(W.DataRaw()), W_hwc.get(), channels, kernel_size, nullptr);

  const InlinedVector<uint8_t> padding(channels, X_zero_point);

  const auto* Xdata = static_cast<const uint8_t*>(X.DataRaw());
  auto* Ydata = Y.MutableData<int32_t>();

  const double input_bytes = static_cast<double>(channels);
  const double output_bytes = static_cast<double>(channels * sizeof(int32_t));
  const double filter_bytes = static_cast<double>(channels * kernel_size);
  const TensorOpCost transpose_cost{input_bytes, input_bytes, input_bytes / 4};
  const TensorOpCost conv_cost{filter_bytes, output_bytes, filter_bytes / 4};

  for (size_t image_id = 0; image_id < batch_size; ++image_id) {
    // MlasTranspose with a thread pool divides the channels, so that all threads write to the same cache lines.
    // Divide the image instead, in blocks that stay in the cache.
    auto transpose_worker = [&](ptrdiff_t first, ptrdiff_t last) {
      constexpr size_t max_block_size = 256;
      auto X_block = IAllocator::MakeUniquePtr<uint8_t>(alloc, SafeInt<size_t>(channels) * max_block_size);

      const size_t end = narrow<size_t>(last);
      size_t block_size;
      for (size_t start = narrow<size_t>(first); start < end; start += block_size) {
        block_size = std::min(max_block_size, end - start);
        for (size_t c = 0; c < channels; ++c) {
          std::copy_n(Xdata + c * input_image_size + start, block_size, X_block.get() + c * block_size);
        }
        MlasTranspose(X_block.get(), X_nhwc.get() + start * channels, channels, block_size, nullptr);
      }
    };

    concurrency::ThreadPool::TryParallelFor(thread_pool, narrow<ptrdiff_t>(input_image_size), transpose_cost,
                                            transpose_worker);

    auto conv_worker = [&](ptrdiff_t first, ptrdiff_t last) {
      // Up to 32 KB of output for each block, so that it stays in the cache.
      const size_t max_block_size = std::clamp<size_t>(8192 / channels, 16, 256);
      InlinedVector<const uint8_t*> indirection(max_block_size * kernel_size);
      auto Y_nhwc = IAllocator::MakeUniquePtr<int32_t>(alloc, SafeInt<size_t>(channels) * max_block_size);
      auto Y_nchw = IAllocator::MakeUniquePtr<int32_t>(alloc, SafeInt<size_t>(channels) * max_block_size);

      const size_t end = narrow<size_t>(last);
      size_t block_size;
      for (size_t start = narrow<size_t>(first); start < end; start += block_size) {
        block_size = std::min(max_block_size, end - start);

        math::Im2col<uint8_t, StorageOrder::NHWC>()(
            X_nhwc.get(),
            static_cast<int64_t>(channels),
            input_shape.GetDims().data(),
            output_shape.GetDims().data(),
            kernel_shape.data(),
            strides.data(),
            dilations.data(),
            pads.data(),
            static_cast<ptrdiff_t>(kernel_shape.size()),
            static_cast<int64_t>(start),
            static_cast<int64_t>(block_size),
            indirection.data(),
            padding.data());

        MlasConvDepthwise(
            reinterpret_cast<const void* const*>(indirection.data()),
            X_zero_point,
            X.IsDataType<int8_t>(),
            W_hwc.get(),
            W_zero_point,
            W.IsDataType<int8_t>(),
            Y_nhwc.get(),
            channels,
            block_size,
            kernel_size);

        MlasTranspose(
            reinterpret_cast<const uint32_t*>(Y_nhwc.get()),
            reinterpret_cast<uint32_t*>(Y_nchw.get()),
            block_size,
            channels,
            nullptr);
        for (size_t c = 0; c < channels; ++c) {
          std::copy_n(Y_nchw.get() + c * block_size, block_size, Ydata + c * output_image_size + start);
        }
      }
    };

    concurrency::ThreadPool::TryParallelFor(thread_pool, narrow<ptrdiff_t>(output_image_size), conv_cost, conv_worker);

    Xdata += channels * input_image_size;
    Ydata += channels * output_image_size;
  }

  return Status::OK();
}

}  // namespace onnxruntime
