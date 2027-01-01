// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/math/matmul_block_scaled_fp4.h"
#include "contrib_ops/cuda/math/matmul_block_scaled_fp4_decode.h"

#include <algorithm>
#include <type_traits>

#include "core/common/safeint.h"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/shared_inc/fpgeneric.h"
#include "core/providers/cpu/math/matmul_helper.h"
#include "core/platform/env_var_utils.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "contrib_ops/cuda/llm/common/tma_gemv.h"
#include "contrib_ops/cuda/math/swiglu_impl.h"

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

// The kernel of matmul_block_scaled_fp4_decode.cuh. 0 goes back to the general GEMV kernel, to compare them on a device.
bool IsFp4DecodeGemvEnabled() {
  static const bool enabled = ParseEnvironmentVariableWithDefault<bool>("ORT_FP4_DECODE_GEMV", true);
  return enabled;
}

// Rows from which the FP4 tensor cores run a product. Quantizing the activations and repacking the scales has to pay off.
constexpr int kW4A4MinRows = 65;

}  // namespace

MatMulBlockQuantizedFp4Weight::MatMulBlockQuantizedFp4Weight(const OpKernelInfo& info) : CudaKernel(info) {
  block_size_ = info.GetAttrOrDefault<int64_t>("block_size", static_cast<int64_t>(16));
  ORT_ENFORCE(block_size_ > 0, "block_size must be positive, got ", block_size_);
  sm_ = GetDeviceProp().major * 10 + GetDeviceProp().minor;
  const std::string activation = info.GetAttrOrDefault<std::string>("activation", "");
  ORT_ENFORCE(activation.empty() || activation == "swiglu", "unsupported activation '", activation, "'");
  swiglu_ = activation == "swiglu";
  const int64_t weight_prepacked = info.GetAttrOrDefault<int64_t>("weight_prepacked", 0);
  ORT_ENFORCE(weight_prepacked == 0 || weight_prepacked == 1, "weight_prepacked must be 0 or 1, got ", weight_prepacked);
  weight_prepacked_ = weight_prepacked == 1;
  ORT_ENFORCE(!weight_prepacked_ || block_size_ == 16, "weight_prepacked needs block_size 16, got ", block_size_);
  input_terms_ = info.GetAttrOrDefault<int64_t>("input_terms", static_cast<int64_t>(1));
  ORT_ENFORCE(input_terms_ == 1 || input_terms_ == 2, "input_terms must be 1 or 2, got ", input_terms_);
  const std::string w4a4 =
      info.GetConfigOptions()
          .GetConfigEntry(kOrtSessionOptionsCudaMatMulFp4W4A4Prefill)
          .value_or(ParseEnvironmentVariableWithDefault<std::string>("ORT_MATMUL_FP4_W4A4_PREFILL", "0"));
  ORT_ENFORCE(w4a4 == "0" || w4a4 == "1", "Invalid FP4 prefill option '", w4a4, "': expected 0 or 1.");
  const Tensor* constant = nullptr;
  constant_weights_ = info.TryGetConstantInput(1, &constant) && info.TryGetConstantInput(2, &constant) &&
                      info.TryGetConstantInput(3, &constant);
  constant_input_scale_ = info.TryGetConstantInput(4, &constant);
#if defined(ORT_ENABLE_BLOCKQUANT_SM120)
  w4a4_prefill_ = w4a4 == "1" && sm_ / 10 == 12 && block_size_ == 16;
#endif
  dequant_slice_elements_ = ParseEnvironmentVariableWithDefault<int64_t>("ORT_FP4_DEQUANT_SLICE_ELEMENTS",
                                                                         dequant_slice_elements_);
  ORT_ENFORCE(dequant_slice_elements_ > 0, "ORT_FP4_DEQUANT_SLICE_ELEMENTS must be positive.");
}

template <typename T>
Status MatMulBlockQuantizedFp4Weight::ComputeW4A4([[maybe_unused]] OpKernelContext* context,
                                                  [[maybe_unused]] const Tensor& a, [[maybe_unused]] const Tensor& b,
                                                  [[maybe_unused]] const Tensor& weight_scale,
                                                  [[maybe_unused]] const Tensor& weight_scale_2,
                                                  [[maybe_unused]] const Tensor& input_scale,
                                                  [[maybe_unused]] Tensor& y, [[maybe_unused]] int m,
                                                  [[maybe_unused]] int n, [[maybe_unused]] int k) const {
#if defined(ORT_ENABLE_BLOCKQUANT_SM120)
  const int terms = static_cast<int>(input_terms_);
  auto* stream = GetComputeStream(context);
  // Repacking the weight scales takes little of a prompt product; a second copy would take a ninth of the weights.
  auto scales = GetScratchBuffer<uint8_t>(GetNvFp4PromptScaleBytes(n, k), stream);
  auto rows = GetScratchBuffer<uint8_t>(GetNvFp4PromptRowBytes(m, k, terms), stream);
  NvFp4PromptParams params{};
  params.a = a.DataRaw();
  params.b = b.DataRaw();
  params.weight_scale = weight_scale.DataRaw();
  params.weight_scale_2 = weight_scale_2.Data<float>();
  params.input_scale = input_scale.Data<float>();
  params.y = y.MutableDataRaw();
  params.rows = rows.get();
  params.scales = scales.get();
  params.m = m;
  params.n = n;
  params.k = k;
  params.terms = terms;
  params.is_bf16 = std::is_same_v<T, BFloat16>;
  params.swiglu = swiglu_;
  return LaunchNvFp4PromptProduct(params, Stream(context));
#else
  return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED, "The FP4 tensor core path needs a build for SM 12.x.");
#endif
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
    // Used where the activations are encoded in NVFP4: prompts with the W4A4 option, and 17 to 64 rows on SM 12.x.
  }
  if (bias != nullptr) {
    ORT_ENFORCE(bias->Shape().NumDimensions() == 1 && bias->Shape()[0] == n,
                "bias must have shape [N] = [", n, "], got ", bias->Shape().ToString(), ".");
  }

  if (swiglu_) {
    ORT_RETURN_IF_NOT(n % 8 == 0 && bias == nullptr, "activation=swiglu needs N % 8 == 0 and no bias.");
  }

  constexpr bool transa = false;
  constexpr bool transb = true;
  MatMulComputeHelper helper;
  TensorShape b_logical_shape({n, k});
  ORT_RETURN_IF_ERROR(helper.Compute(a_shape, b_logical_shape, transa, transb));

  TensorShape y_shape = helper.OutputShape();
  if (swiglu_) y_shape[y_shape.NumDimensions() - 1] = n / 2;
  Tensor* Y = context->Output(0, y_shape);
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

#if defined(ORT_ENABLE_BLOCKQUANT_SM120)
  if (!weight_prepacked_ && constant_weights_ && bias == nullptr && block_size_ == 16) {
    namespace tma = onnxruntime::llm::kernels::tma_gemv;
    tma::Params params{};
    params.format = tma::WeightFormat::kNvfp4;
    params.act = a->DataRaw();
    params.weights = b->DataRaw();
    params.weight_scales = weight_scale->DataRaw();
    params.global_scale = weight_scale_2->Data<float>();
    params.out = Y->MutableDataRaw();
    params.m = m_i;
    params.n = n_i;
    params.k = k_i;
    params.is_bf16 = std::is_same_v<T, BFloat16>;
    params.swiglu = swiglu_;
    static const bool enabled = ParseEnvironmentVariableWithDefault<int>("ORT_TMA_GEMV", 1) != 0;
    // The verify kernel runs on every SM 12.x device (the RTX Spark is SM 12.1); the TMA GEMV below checks the device itself.
    if (enabled && constant_input_scale_ && sm_ / 10 == 12 &&
        IsNvFp4VerifyProductSupported(m_i, n_i, k_i, a->DataRaw(), b->DataRaw(), weight_scale->DataRaw())) {
      auto rows = GetScratchBuffer<uint8_t>(GetNvFp4VerifyRowBytes(m_i, k_i), GetComputeStream(context));
      NvFp4PromptParams verify{};
      verify.a = a->DataRaw();
      verify.b = b->DataRaw();
      verify.weight_scale = weight_scale->DataRaw();
      verify.weight_scale_2 = weight_scale_2->Data<float>();
      verify.y = Y->MutableDataRaw();
      verify.rows = rows.get();
      verify.m = m_i;
      verify.n = n_i;
      verify.k = k_i;
      verify.is_bf16 = std::is_same_v<T, BFloat16>;
      verify.swiglu = swiglu_;
      return LaunchNvFp4VerifyProduct(verify, Stream(context));
    }
    if (enabled && tma::IsSupported(params, sm_) && tma::Launch(params, Stream(context))) return Status::OK();
  }
#endif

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
    params.constant_weights = constant_weights_;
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

#if defined(ORT_ENABLE_BLOCKQUANT_SM120)
  // TMA copies B, and the scales are repacked four bytes at a time.
  const auto aligned = [](const void* ptr, uintptr_t bytes) { return reinterpret_cast<uintptr_t>(ptr) % bytes == 0; };
  if (!weight_prepacked_ && w4a4_prefill_ && input_scale != nullptr && bias == nullptr && m_i >= kW4A4MinRows &&
      aligned(b->DataRaw(), 16) && aligned(weight_scale->DataRaw(), 4) &&
      IsNvFp4PromptProductSupported(n_i, k_i, a->DataRaw(), Y->DataRaw())) {
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CUDA_RETURN_IF_ERROR(cudaStreamIsCapturing(Stream(context), &capture));
    if (capture == cudaStreamCaptureStatusNone) {
      return ComputeW4A4<T>(context, *a, *b, *weight_scale, *weight_scale_2, *input_scale, *Y, m_i, n_i, k_i);
    }
  }
#endif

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
