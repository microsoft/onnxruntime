// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/math/matmul_block_scaled_fp4.h"
#include "contrib_ops/cuda/math/matmul_block_scaled_fp4_decode.h"
#include "contrib_ops/cuda/math/swiglu_impl.h"

#include <algorithm>
#include <type_traits>

#include "core/common/safeint.h"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/shared_inc/fpgeneric.h"
#include "core/providers/cpu/math/matmul_helper.h"
#include "core/platform/env_var_utils.h"

namespace onnxruntime::contrib::cuda {
using namespace onnxruntime::cuda;

ONNX_OPERATOR_KERNEL_EX(
    MatMulBlockQuantizedFp4Weight,
    kMSDomain,
    1,
    kCudaExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", BuildKernelDefConstraints<MLFloat16, BFloat16>())
        .TypeConstraint("T1", BuildKernelDefConstraints<uint8_t>())
        .TypeConstraint("T2", BuildKernelDefConstraints<uint8_t>())
        .TypeConstraint("T3", BuildKernelDefConstraints<float>()),
    MatMulBlockQuantizedFp4Weight);

namespace {

constexpr int kWeightScaleInputIndex = 2;

bool IsNativeSm120Fp4Enabled() {
  return ParseEnvironmentVariableWithDefault<bool>("ORT_MATMUL_BLOCK_SCALED_FP4_NATIVE_SM120", false);
}

// The kernel of matmul_block_scaled_fp4_decode.cuh. 0 goes back to the general GEMV kernel, to compare them on a device.
bool IsFp4DecodeGemvEnabled() {
  static const bool enabled = ParseEnvironmentVariableWithDefault<bool>("ORT_FP4_DECODE_GEMV", true);
  return enabled;
}

int64_t RoundUp(int64_t value, int64_t alignment) {
  return ((value + alignment - 1) / alignment) * alignment;
}

}  // namespace

MatMulBlockQuantizedFp4Weight::MatMulBlockQuantizedFp4Weight(const OpKernelInfo& info) : CudaKernel(info) {
  block_size_ = info.GetAttrOrDefault<int64_t>("block_size", static_cast<int64_t>(16));
  ORT_ENFORCE(block_size_ > 0, "block_size must be positive, got ", block_size_);
  sm_ = GetDeviceProp().major * 10 + GetDeviceProp().minor;
  const std::string activation = info.GetAttrOrDefault<std::string>("activation", "");
  ORT_ENFORCE(activation.empty() || activation == "swiglu", "unsupported activation '", activation, "'");
  swiglu_ = !activation.empty();
  const int64_t weight_prepacked = info.GetAttrOrDefault<int64_t>("weight_prepacked", 0);
  ORT_ENFORCE(weight_prepacked == 0 || weight_prepacked == 1, "weight_prepacked must be 0 or 1, got ", weight_prepacked);
  weight_prepacked_ = weight_prepacked == 1;
  ORT_ENFORCE(!weight_prepacked_ || block_size_ == 16, "weight_prepacked needs block_size 16, got ", block_size_);
  const Tensor* constant_input = nullptr;
  weights_are_constant_ = info.TryGetConstantInput(1, &constant_input) && info.TryGetConstantInput(2, &constant_input) &&
                          info.TryGetConstantInput(3, &constant_input);
  dequant_slice_elements_ = ParseEnvironmentVariableWithDefault<int64_t>("ORT_FP4_DEQUANT_SLICE_ELEMENTS",
                                                                         dequant_slice_elements_);
  ORT_ENFORCE(dequant_slice_elements_ > 0, "ORT_FP4_DEQUANT_SLICE_ELEMENTS must be positive.");
}

Status MatMulBlockQuantizedFp4Weight::PrePack(const Tensor& tensor, int input_idx, AllocatorPtr alloc,
                                              bool& is_packed, PrePackedWeights* /*prepacked_weights*/) {
  is_packed = false;

#if defined(ORT_ENABLE_BLOCKQUANT_SM120)
  if (input_idx != kWeightScaleInputIndex || !IsNativeSm120Fp4Enabled() || sm_ < 120 || sm_ >= 130 ||
      block_size_ != 16 || weight_prepacked_) {
    return Status::OK();
  }

  // N and K are derived from the scale shape [N, K / block_size]. This is exact only when K is a
  // multiple of block_size, which the native SM120 path requires anyway (K % 32 == 0).
  const auto& scale_shape = tensor.Shape();
  if (scale_shape.NumDimensions() != 2) {
    return Status::OK();
  }
  const int64_t n = scale_shape[0];
  const int64_t k_blocks = scale_shape[1];
  const int64_t k = k_blocks * block_size_;
  if (k % 32 != 0 || n % 32 != 0) {
    return Status::OK();
  }

  const int64_t rounded_k_blocks = RoundUp(k_blocks, 4);
  const int64_t rounded_n = RoundUp(n, 128);
  b_scale_prepacked_ = IAllocator::MakeUniquePtr<uint8_t>(
      alloc, SafeInt<size_t>(rounded_n) * SafeInt<size_t>(rounded_k_blocks), true);

  // PrePack runs once at session initialization and is not given an EP compute stream (the
  // OpKernel::PrePack contract has no stream parameter), so the repack is issued on the per-thread
  // default stream rather than on cudaStreamLegacy: the legacy default stream implicitly
  // synchronizes with every other blocking stream in the process, which would serialize unrelated
  // sessions initializing concurrently.
  //
  // The cudaStreamSynchronize below is required for correctness, not just ordering: the staging
  // buffer `weight_scale_device` and the source `tensor` are released as soon as this function
  // returns, and `b_scale_prepacked_` must be fully written before any Run() reads it from a
  // different stream. It costs one synchronization per session, outside the inference hot path.
  cudaStream_t stream = cudaStreamPerThread;
  const void* weight_scale = tensor.DataRaw();
  IAllocatorUniquePtr<uint8_t> weight_scale_device;
  if (tensor.Location().device.Type() != OrtDevice::GPU) {
    const size_t weight_scale_bytes = SafeInt<size_t>(n) * SafeInt<size_t>(k_blocks);
    weight_scale_device = IAllocator::MakeUniquePtr<uint8_t>(alloc, weight_scale_bytes, true);
    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(weight_scale_device.get(), weight_scale, weight_scale_bytes,
                                         cudaMemcpyDefault, stream));
    weight_scale = weight_scale_device.get();
  }

  ORT_RETURN_IF_ERROR(LaunchRepackWeightScaleNvFp4ForNativeSm120(
      b_scale_prepacked_.get(), weight_scale, SafeInt<int>(n), SafeInt<int>(k), SafeInt<int>(block_size_), stream));
  CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(stream));
#else
  ORT_UNUSED_PARAMETER(tensor);
  ORT_UNUSED_PARAMETER(input_idx);
  ORT_UNUSED_PARAMETER(alloc);
#endif

  return Status::OK();
}

template <typename T>
Status MatMulBlockQuantizedFp4Weight::ComputeImpl(OpKernelContext* context) const {
  typedef typename ToCudaType<T>::MappedType CudaT;

  const Tensor* a = context->Input<Tensor>(0);
  const Tensor* b = context->Input<Tensor>(1);
  const Tensor* weight_scale = context->Input<Tensor>(2);
  const Tensor* weight_scale_2 = context->Input<Tensor>(3);
  const Tensor* input_scale = context->Input<Tensor>(4);  // optional
  const Tensor* bias = context->Input<Tensor>(5);         // optional

  const auto& a_shape = a->Shape();
  ORT_ENFORCE(a_shape.NumDimensions() >= 1, "A must have rank at least 1.");

  // N and K are derived from the packed weight shape [N, K/2] instead of from attributes.
  const auto& b_shape = b->Shape();
  ORT_ENFORCE(b_shape.NumDimensions() == 2, "B must have shape [N, K/2], got ", b_shape.ToString(), ".");
  const int64_t n = b_shape[0];
  const int64_t k = b_shape[1] * 2;
  ORT_ENFORCE(a_shape[a_shape.NumDimensions() - 1] == k,
              "A's last dimension (", a_shape[a_shape.NumDimensions() - 1],
              ") must equal K (", k, ") derived from B's shape ", b_shape.ToString(), ".");

  ORT_ENFORCE(!weight_prepacked_ || (n % 16 == 0 && k % 128 == 0),
              "weight_prepacked needs N to be a multiple of 16 and K of 128, got N = ", n, ", K = ", k, ".");

  const int64_t k_blocks = (k + block_size_ - 1) / block_size_;
  const auto& weight_scale_shape = weight_scale->Shape();
  ORT_ENFORCE(weight_scale_shape.NumDimensions() == 2 && weight_scale_shape[0] == n &&
                  weight_scale_shape[1] == k_blocks,
              "weight_scale must have shape [N, ceil(K/block_size)] = [", n, ", ", k_blocks, "], got ",
              weight_scale_shape.ToString(), ".");
  ORT_ENFORCE(weight_scale_2->Shape().Size() == 1, "weight_scale_2 must be a scalar.");
  if (input_scale != nullptr) {
    ORT_ENFORCE(input_scale->Shape().Size() == 1, "input_scale must be a scalar.");
    // input_scale is used only by the opt-in native NVFP4 x NVFP4 path. The default
    // weight-only FP16/BF16 activation path keeps full-precision activations.
  }
  if (bias != nullptr) {
    ORT_ENFORCE(bias->Shape().NumDimensions() == 1 && bias->Shape()[0] == n,
                "bias must have shape [N] = [", n, "], got ", bias->Shape().ToString(), ".");
  }

  constexpr bool transa = false;
  constexpr bool transb = true;
  MatMulComputeHelper helper;
  TensorShape b_logical_shape({n, k});
  ORT_RETURN_IF_ERROR(helper.Compute(a_shape, b_logical_shape, transa, transb));

  TensorShape output_shape = helper.OutputShape();
  if (swiglu_) {
    ORT_ENFORCE(n % 8 == 0 && bias == nullptr, "activation='swiglu' needs N in whole blocks of 8 columns and no bias.");
    output_shape[output_shape.NumDimensions() - 1] = n / 2;
  }
  Tensor* Y = context->Output(0, output_shape);
  if (Y->Shape().Size() == 0) {
    return Status::OK();
  }

  const int m_i = SafeInt<int>(helper.M());
  const int n_i = SafeInt<int>(helper.N());
  const int k_i = SafeInt<int>(helper.K());

  // Degenerate K == 0 reduces to an empty sum, so Y is zero plus the optional bias. Handle it
  // here so that the specialized paths below can assume K > 0 (K % 32 == 0 is also true for 0).
  if (k_i == 0) {
    CUDA_RETURN_IF_ERROR(cudaMemsetAsync(Y->MutableDataRaw(), 0, Y->SizeInBytes(), Stream(context)));
    if (bias != nullptr) {
      ORT_RETURN_IF_ERROR(LaunchAddBiasNvFp4(
          Y->MutableDataRaw(),
          bias->DataRaw(),
          m_i,
          n_i,
          std::is_same<T, BFloat16>::value,
          Stream(context)));
    }
    return Status::OK();
  }

  // Prepacked weights have no other kernel for few rows, so the switch does not apply to them. Up to 128 rows take up to four
  // passes, each of which reads the packed weights once. The last route below writes the weights as BF16 and reads them again:
  // a prompt of 64 tokens takes a 30B model 21 ms this way and 43 ms that way on an H200, one of 200 tokens 60 and 50 ms.
  constexpr int kDecodeRowsPerPass = 32;
  const int decode_rows = weight_prepacked_ ? 4 * kDecodeRowsPerPass : 16;
  if (bias == nullptr && block_size_ == 16 && m_i <= decode_rows && (weight_prepacked_ || IsFp4DecodeGemvEnabled())) {
    fp4_decode::Params params;
    params.weight = b->Data<uint8_t>();
    params.scales = weight_scale->Data<uint8_t>();
    params.global_scale = weight_scale_2->Data<float>();
    params.is_bf16 = std::is_same_v<T, BFloat16>;
    params.n = n_i;
    params.k = k_i;
    params.swiglu = swiglu_;
    params.constant_weights = weights_are_constant_;
    params.prepacked = weight_prepacked_;
    params.device_sm = sm_;
    int row = 0;
    for (; row < m_i; row += params.m) {
      params.m = std::min(m_i - row, kDecodeRowsPerPass);
      params.act = a->Data<T>() + static_cast<int64_t>(row) * k;
      params.out = Y->MutableData<T>() + static_cast<int64_t>(row) * (swiglu_ ? n / 2 : n);
      if (!fp4_decode::LaunchDecodeGemv(params, Stream(context))) break;
    }
    if (row >= m_i) return Status::OK();
  }

  // The other routes compute the product of all columns, or with `swiglu` of a slice of them, before the activation.
  IAllocatorUniquePtr<CudaT> staging;
  const auto stage = [&](int64_t columns) {
    staging = GetScratchBuffer<CudaT>(SafeInt<size_t>(m_i) * SafeInt<size_t>(columns), GetComputeStream(context));
    return staging.get();
  };
  const auto activate = [&](int64_t first_column, int columns) {
    return LaunchSwiGLUBlock4<T>(Stream(context), m_i, columns, reinterpret_cast<const T*>(staging.get()), columns,
                                 Y->MutableData<T>() + first_column / 2, n / 2);
  };

  // Decode fast path: for small M (autoregressive generation) this is a memory-bound GEMV.
  // A fused warp-per-column kernel reads the packed NVFP4 weight directly, avoiding both the
  // [N, K] dequant scratch buffer and the cuBLAS GEMM (which is underutilized at M == 1). The
  // bound covers a speculative step, which packs several tokens per request into one M.
  const int gemv_max_m = MatMulBlockQuantizedFp4WeightGemvMaxM(k_i, GetDeviceProp());
  if (m_i > 0 && m_i <= gemv_max_m && block_size_ == 16 && (k_i % 32 == 0) && !weight_prepacked_) {
    ORT_RETURN_IF_ERROR(LaunchMatMulBlockQuantizedFp4WeightGemv(
        swiglu_ ? stage(n) : Y->MutableDataRaw(),
        a->DataRaw(),
        b->DataRaw(),
        weight_scale->DataRaw(),
        weight_scale_2->Data<float>(),
        bias != nullptr ? bias->DataRaw() : nullptr,
        m_i,
        n_i,
        k_i,
        SafeInt<int>(block_size_),
        std::is_same<T, BFloat16>::value,
        GetDeviceProp(),
        Stream(context)));
    return swiglu_ ? activate(0, n_i) : Status::OK();
  }

#if defined(ORT_ENABLE_BLOCKQUANT_SM120)
  if (IsNativeSm120Fp4Enabled() && sm_ >= 120 && sm_ < 130 && block_size_ == 16 &&
      (k_i % 32 == 0) && (n_i % 32 == 0) && !weight_prepacked_) {
    constexpr int64_t kScaleVectorSize = 16;
    const int64_t k_scale_blocks = RoundUp(k_i / kScaleVectorSize, 4);
    const int64_t rounded_m = RoundUp(m_i, 128);
    const int64_t rounded_n = RoundUp(n_i, 128);

    auto* stream = GetComputeStream(context);
    auto a_packed = GetScratchBuffer<uint8_t>(SafeInt<size_t>(m_i) * SafeInt<size_t>(k_i / 2), stream);
    auto a_scale = GetScratchBuffer<uint8_t>(SafeInt<size_t>(rounded_m) * SafeInt<size_t>(k_scale_blocks), stream);
    IAllocatorUniquePtr<uint8_t> b_scale;
    const void* b_scale_data = b_scale_prepacked_.get();
    if (b_scale_data == nullptr) {
      b_scale = GetScratchBuffer<uint8_t>(SafeInt<size_t>(rounded_n) * SafeInt<size_t>(k_scale_blocks), stream);
      ORT_RETURN_IF_ERROR(LaunchRepackWeightScaleNvFp4ForNativeSm120(
          b_scale.get(), weight_scale->DataRaw(), n_i, k_i, SafeInt<int>(block_size_), Stream(context)));
      b_scale_data = b_scale.get();
    }
    auto alpha = GetScratchBuffer<float>(1, stream);
    const size_t workspace_size = GetMatMulBlockQuantizedFp4WeightNativeSm120WorkspaceSize(
        m_i, n_i, k_i, std::is_same<T, BFloat16>::value);
    auto workspace = GetScratchBuffer<uint8_t>(workspace_size, stream);

    ORT_RETURN_IF_ERROR(LaunchMatMulBlockQuantizedFp4WeightNativeSm120(
        swiglu_ ? stage(n) : Y->MutableDataRaw(),
        a->DataRaw(),
        b->DataRaw(),
        weight_scale_2->Data<float>(),
        input_scale != nullptr ? input_scale->Data<float>() : nullptr,
        a_packed.get(),
        a_scale.get(),
        b_scale_data,
        alpha.get(),
        m_i,
        n_i,
        k_i,
        SafeInt<int>(block_size_),
        std::is_same<T, BFloat16>::value,
        workspace.get(),
        workspace_size,
        Stream(context)));

    if (bias != nullptr) {
      ORT_RETURN_IF_ERROR(LaunchAddBiasNvFp4(
          Y->MutableDataRaw(),
          bias->DataRaw(),
          m_i,
          n_i,
          std::is_same<T, BFloat16>::value,
          Stream(context)));
    }

    return swiglu_ ? activate(0, n_i) : Status::OK();
  }
#endif

  // Dequantize the weights of a slice of columns into a scratch buffer of the activation type and multiply. Wide matrices take
  // several slices, which bounds the scratch (a [39936, 6656] matrix has 532 MB). Smaller slices are slower on an H200.
  const int slice = static_cast<int>(std::min<int64_t>(n, std::max<int64_t>(dequant_slice_elements_ / k / 128, 1) * 128));
  IAllocatorUniquePtr<CudaT> b_dequant = GetScratchBuffer<CudaT>(SafeInt<size_t>(slice) * SafeInt<size_t>(k),
                                                                 GetComputeStream(context));
  if (swiglu_) stage(slice);
  const CudaT alpha = ToCudaType<T>::FromFloat(1.f);
  const CudaT zero = ToCudaType<T>::FromFloat(0.f);
  // A 64-bit counter: the step after the last slice can pass INT_MAX.
  for (int64_t first = 0; first < n; first += slice) {
    const int columns = static_cast<int>(std::min<int64_t>(slice, n - first));
    ORT_RETURN_IF_ERROR(LaunchDequantizeNvFp4(
        b_dequant.get(),
        b->Data<uint8_t>() + static_cast<int64_t>(first) * (k / 2),
        weight_scale->Data<uint8_t>() + static_cast<int64_t>(first) * k_blocks,
        weight_scale_2->Data<float>(),
        columns,
        k_i,
        SafeInt<int>(block_size_),
        std::is_same<T, BFloat16>::value,
        weight_prepacked_,
        Stream(context)));
    CUBLAS_RETURN_IF_ERROR(cublasGemmHelper(
        GetCublasHandle(context),
        CUBLAS_OP_T,  // transB: dequantized weight is [columns, K] row-major == K-major [K, columns]
        CUBLAS_OP_N,  // transA
        columns,
        m_i,
        k_i,
        &alpha,
        b_dequant.get(),
        k_i,
        reinterpret_cast<const CudaT*>(a->DataRaw()),
        k_i,
        &zero,
        swiglu_ ? staging.get() : reinterpret_cast<CudaT*>(Y->MutableDataRaw()) + first,
        swiglu_ ? columns : n_i,
        GetDeviceProp(),
        UseTF32()));
    if (swiglu_) ORT_RETURN_IF_ERROR(activate(first, columns));
  }

  if (bias != nullptr) {
    ORT_RETURN_IF_ERROR(LaunchAddBiasNvFp4(
        Y->MutableDataRaw(),
        bias->DataRaw(),
        m_i,
        n_i,
        std::is_same<T, BFloat16>::value,
        Stream(context)));
  }

  return Status::OK();
}

Status MatMulBlockQuantizedFp4Weight::ComputeInternal(OpKernelContext* context) const {
  const Tensor* a = context->Input<Tensor>(0);
  if (a->IsDataType<MLFloat16>()) {
    return ComputeImpl<MLFloat16>(context);
  }
  if (a->IsDataType<BFloat16>()) {
    return ComputeImpl<BFloat16>(context);
  }
  return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT,
                         "MatMulBlockQuantizedFp4Weight only supports FP16 or BF16 activations.");
}

}  // namespace onnxruntime::contrib::cuda
