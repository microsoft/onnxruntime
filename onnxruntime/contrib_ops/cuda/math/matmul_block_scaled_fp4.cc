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
#include "contrib_ops/cuda/math/nvfp4_terms.h"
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

ONNX_OPERATOR_KERNEL_EX(
    GatedMlpBlockQuantizedFp4Weight,
    kMSDomain,
    1,
    kCudaExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", BuildKernelDefConstraints<MLFloat16, BFloat16>())
        .TypeConstraint("T1", BuildKernelDefConstraints<uint8_t>())
        .TypeConstraint("T2", BuildKernelDefConstraints<float>()),
    GatedMlpBlockQuantizedFp4Weight);

namespace {

// The kernel of matmul_block_scaled_fp4_decode.cuh. 0 goes back to the general GEMV kernel, to compare them on a device.
bool IsFp4DecodeGemvEnabled() {
  static const bool enabled = ParseEnvironmentVariableWithDefault<bool>("ORT_FP4_DECODE_GEMV", true);
  return enabled;
}

// Rows from which the FP4 tensor cores run a product. Quantizing the activations and repacking the scales has to pay off.
constexpr int kW4A4MinRows = 65;

}  // namespace

NvFp4Product::NvFp4Product(const OpKernelInfo& info) : CudaKernel(info) {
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
  const int64_t terms = info.GetAttrOrDefault<int64_t>("terms", static_cast<int64_t>(3));
  ORT_ENFORCE(terms == 2 || terms == 3, "terms must be 2 or 3, got ", terms);
  terms_ = static_cast<int>(terms);
  const std::string w4a4 =
      info.GetConfigOptions()
          .GetConfigEntry(kOrtSessionOptionsCudaMatMulFp4W4A4Prefill)
          .value_or(ParseEnvironmentVariableWithDefault<std::string>("ORT_MATMUL_FP4_W4A4_PREFILL", "0"));
  ORT_ENFORCE(w4a4 == "0" || w4a4 == "1", "Invalid FP4 prefill option '", w4a4, "': expected 0 or 1.");
#if defined(ORT_ENABLE_BLOCKQUANT_SM120)
  w4a4_prefill_ = w4a4 == "1" && sm_ / 10 == 12 && block_size_ == 16;
#endif
  dequant_slice_elements_ = ParseEnvironmentVariableWithDefault<int64_t>("ORT_FP4_DEQUANT_SLICE_ELEMENTS",
                                                                         dequant_slice_elements_);
  ORT_ENFORCE(dequant_slice_elements_ > 0, "ORT_FP4_DEQUANT_SLICE_ELEMENTS must be positive.");
}

bool NvFp4Product::AreConstant(const OpKernelInfo& info, int first) {
  const Tensor* constant = nullptr;
  return info.TryGetConstantInput(first, &constant) && info.TryGetConstantInput(first + 1, &constant) &&
         info.TryGetConstantInput(first + 2, &constant);
}

Status NvFp4Product::CheckOperands(const Operands& o, int64_t& n, int64_t& k) const {
  // N and K are derived from the packed weight shape [N, K/2] instead of from attributes.
  const auto& b_shape = o.b->Shape();
  ORT_ENFORCE(b_shape.NumDimensions() == 2, "B must have shape [N, K/2], got ", b_shape.ToString(), ".");
  n = b_shape[0];
  k = b_shape[1] * 2;
  ORT_ENFORCE(!weight_prepacked_ || (n % 16 == 0 && k % 128 == 0),
              "weight_prepacked needs N to be a multiple of 16 and K of 128, got N = ", n, ", K = ", k, ".");
  const int64_t k_blocks = (k + block_size_ - 1) / block_size_;
  const auto& weight_scale_shape = o.weight_scale->Shape();
  ORT_ENFORCE(weight_scale_shape.NumDimensions() == 2 && weight_scale_shape[0] == n &&
                  weight_scale_shape[1] == k_blocks,
              "weight_scale must have shape [N, ceil(K/block_size)] = [", n, ", ", k_blocks, "], got ",
              weight_scale_shape.ToString(), ".");
  ORT_ENFORCE(o.weight_scale_2->Shape().Size() == 1, "weight_scale_2 must be a scalar.");
  if (o.input_scale != nullptr) {
    ORT_ENFORCE(o.input_scale->Shape().Size() == 1, "input_scale must be a scalar.");
    // Used where the activations are encoded in NVFP4: prompts with the W4A4 option, and 2 to 64 rows on SM 12.x.
  }
  if (o.bias != nullptr) {
    ORT_ENFORCE(o.bias->Shape().NumDimensions() == 1 && o.bias->Shape()[0] == n,
                "bias must have shape [N] = [", n, "], got ", o.bias->Shape().ToString(), ".");
  }
  ORT_RETURN_IF_NOT(!o.swiglu || (n % 8 == 0 && o.bias == nullptr), "activation=swiglu needs N % 8 == 0 and no bias.");
  return Status::OK();
}

bool NvFp4Product::UsesTerms([[maybe_unused]] const Operands& o, [[maybe_unused]] const void* a, [[maybe_unused]] int m,
                             [[maybe_unused]] int n, [[maybe_unused]] int k) const {
#if defined(ORT_ENABLE_BLOCKQUANT_SM120)
  static const bool enabled = ParseEnvironmentVariableWithDefault<int>("ORT_TMA_GEMV", 1) != 0;
  return enabled && !weight_prepacked_ && sm_ / 10 == 12 && o.constant_weights && o.constant_input_scale &&
         o.bias == nullptr && block_size_ == 16 &&
         IsNvFp4TermsProductSupported(m, n, k, terms_, a, o.b->DataRaw(), o.weight_scale->DataRaw());
#else
  return false;
#endif
}

const void* NvFp4Product::EncodedInput(const Tensor* encoded_a, int m, int k) const {
  const size_t bytes = nvfp4_terms::Bytes(m, k, terms_);
  // The kernels copy the encoded rows in bulk, which needs 16-byte alignment; other rows are encoded again.
  return encoded_a != nullptr && bytes != 0 && encoded_a->SizeInBytes() == bytes &&
                 reinterpret_cast<uintptr_t>(encoded_a->DataRaw()) % 16 == 0
             ? encoded_a->DataRaw()
             : nullptr;
}

template <typename T>
Status NvFp4Product::MultiplyW4A4([[maybe_unused]] OpKernelContext* context, [[maybe_unused]] const Operands& o,
                                  [[maybe_unused]] const void* a, [[maybe_unused]] void* y, [[maybe_unused]] int m,
                                  [[maybe_unused]] int n, [[maybe_unused]] int k) const {
#if defined(ORT_ENABLE_BLOCKQUANT_SM120)
  const int terms = static_cast<int>(input_terms_);
  auto* stream = GetComputeStream(context);
  // Repacking the weight scales takes little of a prompt product; a second copy would take a ninth of the weights.
  auto scales = GetScratchBuffer<uint8_t>(GetNvFp4PromptScaleBytes(n, k), stream);
  auto rows = GetScratchBuffer<uint8_t>(GetNvFp4PromptRowBytes(m, k, terms), stream);
  NvFp4PromptParams params{};
  params.a = a;
  params.b = o.b->DataRaw();
  params.weight_scale = o.weight_scale->DataRaw();
  params.weight_scale_2 = o.weight_scale_2->Data<float>();
  params.input_scale = o.input_scale->Data<float>();
  params.y = y;
  params.rows = rows.get();
  params.scales = scales.get();
  params.m = m;
  params.n = n;
  params.k = k;
  params.terms = terms;
  params.is_bf16 = std::is_same_v<T, BFloat16>;
  params.swiglu = o.swiglu;
  return LaunchNvFp4PromptProduct(params, Stream(context));
#else
  return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED, "The FP4 tensor core path needs a build for SM 12.x.");
#endif
}

template <typename T>
Status NvFp4Product::Multiply(OpKernelContext* context, const Operands& o, const void* a,
                              [[maybe_unused]] const Tensor* encoded_a, void* y, int m_i, int n_i, int k_i) const {
  typedef typename ToCudaType<T>::MappedType CudaT;
  const Tensor *b = o.b, *weight_scale = o.weight_scale, *weight_scale_2 = o.weight_scale_2, *bias = o.bias;
  const bool swiglu = o.swiglu;
  const int64_t k_blocks = (static_cast<int64_t>(k_i) + block_size_ - 1) / block_size_;

  // Degenerate K == 0 reduces to an empty sum, so Y is zero plus the optional bias. Handle it
  // here so that the specialized paths below can assume K > 0 (K % 32 == 0 is also true for 0).
  if (k_i == 0) {
    CUDA_RETURN_IF_ERROR(cudaMemsetAsync(y, 0, sizeof(T) * m_i * (swiglu ? n_i / 2 : n_i), Stream(context)));
    if (bias != nullptr) {
      ORT_RETURN_IF_ERROR(LaunchAddBiasNvFp4(y, bias->DataRaw(), m_i, n_i, std::is_same<T, BFloat16>::value,
                                             Stream(context)));
    }
    return Status::OK();
  }

#if defined(ORT_ENABLE_BLOCKQUANT_SM120)
  if (!weight_prepacked_ && o.constant_weights && bias == nullptr && block_size_ == 16) {
    // Up to 16 rows the BF16 product is as fast, unless the activations come encoded. Encoding them here pays off from the
    // floor of tma_gemv::IsSupported on: smaller weights do not stream long enough (9 bytes hold 16 weights with their scale).
    constexpr int64_t kMinWeightBytes = 14'000'000;
    const void* encoded = EncodedInput(encoded_a, m_i, k_i);
    const bool encodes = m_i > 16 && static_cast<int64_t>(n_i) * k_i / 16 * 9 >= kMinWeightBytes;
    if ((encoded != nullptr || encodes) && UsesTerms(o, a, m_i, n_i, k_i)) {
      IAllocatorUniquePtr<uint8_t> rows;
      if (encoded == nullptr) {
        rows = GetScratchBuffer<uint8_t>(GetNvFp4TermsRowBytes(m_i, k_i, terms_), GetComputeStream(context));
      }
      NvFp4TermsParams params{a, b->DataRaw(), weight_scale->DataRaw(), weight_scale_2->Data<float>(),
                              o.input_scale->Data<float>(), y, encoded != nullptr ? const_cast<void*>(encoded) : rows.get(),
                              encoded != nullptr, m_i, n_i, k_i, terms_, std::is_same_v<T, BFloat16>, swiglu};
      return LaunchNvFp4TermsProduct(params, Stream(context));
    }
    namespace tma = onnxruntime::llm::kernels::tma_gemv;
    tma::Params params{};
    params.format = tma::WeightFormat::kNvfp4;
    params.act = a;
    params.weights = b->DataRaw();
    params.weight_scales = weight_scale->DataRaw();
    params.global_scale = weight_scale_2->Data<float>();
    params.out = y;
    params.m = m_i;
    params.n = n_i;
    params.k = k_i;
    params.is_bf16 = std::is_same_v<T, BFloat16>;
    params.swiglu = swiglu;
    static const bool enabled = ParseEnvironmentVariableWithDefault<int>("ORT_TMA_GEMV", 1) != 0;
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
    params.swiglu = swiglu;
    params.constant_weights = o.constant_weights;
    params.prepacked = weight_prepacked_;
    params.device_sm = sm_;
    int row = 0;
    for (; row < m_i; row += params.m) {
      params.m = std::min(m_i - row, kDecodeRowsPerPass);
      params.act = static_cast<const T*>(a) + static_cast<int64_t>(row) * k_i;
      params.out = static_cast<T*>(y) + static_cast<int64_t>(row) * (swiglu ? n_i / 2 : n_i);
      if (!fp4_decode::LaunchDecodeGemv(params, Stream(context))) break;
    }
    if (row >= m_i) return Status::OK();
  }

#if defined(ORT_ENABLE_BLOCKQUANT_SM120)
  // TMA copies B, and the scales are repacked four bytes at a time.
  const auto aligned = [](const void* ptr, uintptr_t bytes) { return reinterpret_cast<uintptr_t>(ptr) % bytes == 0; };
  if (!weight_prepacked_ && w4a4_prefill_ && o.input_scale != nullptr && bias == nullptr && m_i >= kW4A4MinRows &&
      aligned(b->DataRaw(), 16) && aligned(weight_scale->DataRaw(), 4) && IsNvFp4PromptProductSupported(n_i, k_i, a, y)) {
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CUDA_RETURN_IF_ERROR(cudaStreamIsCapturing(Stream(context), &capture));
    if (capture == cudaStreamCaptureStatusNone) return MultiplyW4A4<T>(context, o, a, y, m_i, n_i, k_i);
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
                                 static_cast<T*>(y) + first_column / 2, n_i / 2);
  };

  // Decode fast path: for small M (autoregressive generation) this is a memory-bound GEMV.
  // A fused warp-per-column kernel reads the packed NVFP4 weight directly, avoiding both the
  // [N, K] dequant scratch buffer and the cuBLAS GEMM (which is underutilized at M == 1). The
  // bound covers a speculative step, which packs several tokens per request into one M.
  const int gemv_max_m = MatMulBlockQuantizedFp4WeightGemvMaxM(k_i, GetDeviceProp());
  if (m_i > 0 && m_i <= gemv_max_m && block_size_ == 16 && (k_i % 32 == 0) && !weight_prepacked_) {
    ORT_RETURN_IF_ERROR(LaunchMatMulBlockQuantizedFp4WeightGemv(
        swiglu ? stage(n_i) : y,
        a,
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
    return swiglu ? activate(0, n_i) : Status::OK();
  }

  // Dequantize the weights of a slice of columns into a scratch buffer of the activation type and multiply. Wide matrices take
  // several slices, which bounds the scratch (a [39936, 6656] matrix has 532 MB). Smaller slices are slower on an H200.
  const int slice = static_cast<int>(std::min<int64_t>(n_i, std::max<int64_t>(dequant_slice_elements_ / k_i / 128, 1) * 128));
  IAllocatorUniquePtr<CudaT> b_dequant = GetScratchBuffer<CudaT>(SafeInt<size_t>(slice) * SafeInt<size_t>(k_i),
                                                                 GetComputeStream(context));
  if (swiglu) stage(slice);
  const CudaT alpha = ToCudaType<T>::FromFloat(1.f);
  const CudaT zero = ToCudaType<T>::FromFloat(0.f);
  // A 64-bit counter: the step after the last slice can pass INT_MAX.
  for (int64_t first = 0; first < n_i; first += slice) {
    const int columns = static_cast<int>(std::min<int64_t>(slice, n_i - first));
    ORT_RETURN_IF_ERROR(LaunchDequantizeNvFp4(
        b_dequant.get(),
        b->Data<uint8_t>() + static_cast<int64_t>(first) * (k_i / 2),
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
        reinterpret_cast<const CudaT*>(a),
        k_i,
        &zero,
        swiglu ? staging.get() : reinterpret_cast<CudaT*>(y) + first,
        swiglu ? columns : n_i,
        GetDeviceProp(),
        UseTF32()));
    if (swiglu) ORT_RETURN_IF_ERROR(activate(first, columns));
  }

  if (bias != nullptr) {
    ORT_RETURN_IF_ERROR(LaunchAddBiasNvFp4(
        y,
        bias->DataRaw(),
        m_i,
        n_i,
        std::is_same<T, BFloat16>::value,
        Stream(context)));
  }

  return Status::OK();
}

MatMulBlockQuantizedFp4Weight::MatMulBlockQuantizedFp4Weight(const OpKernelInfo& info) : NvFp4Product(info) {
  const Tensor* constant = nullptr;
  constant_weights_ = AreConstant(info, 1);
  constant_input_scale_ = info.TryGetConstantInput(4, &constant);
}

template <typename T>
Status MatMulBlockQuantizedFp4Weight::ComputeImpl(OpKernelContext* context) const {
  const Tensor* a = context->Input<Tensor>(0);
  const Operands operands{context->Input<Tensor>(1), context->Input<Tensor>(2), context->Input<Tensor>(3),
                          context->Input<Tensor>(4), context->Input<Tensor>(5), constant_weights_,
                          constant_input_scale_, swiglu_};
  const auto& a_shape = a->Shape();
  ORT_ENFORCE(a_shape.NumDimensions() >= 1, "A must have rank at least 1.");
  int64_t n = 0, k = 0;
  ORT_RETURN_IF_ERROR(CheckOperands(operands, n, k));
  ORT_ENFORCE(a_shape[a_shape.NumDimensions() - 1] == k,
              "A's last dimension (", a_shape[a_shape.NumDimensions() - 1],
              ") must equal K (", k, ") derived from B's shape ", operands.b->Shape().ToString(), ".");
  MatMulComputeHelper helper;
  ORT_RETURN_IF_ERROR(helper.Compute(a_shape, TensorShape({n, k}), /*transa=*/false, /*transb=*/true));
  TensorShape y_shape = helper.OutputShape();
  if (swiglu_) y_shape[y_shape.NumDimensions() - 1] = n / 2;
  Tensor* y = context->Output(0, y_shape);
  if (y->Shape().Size() == 0) return Status::OK();
  return Multiply<T>(context, operands, a->DataRaw(), context->Input<Tensor>(6), y->MutableDataRaw(),
                     SafeInt<int>(helper.M()), SafeInt<int>(helper.N()), SafeInt<int>(helper.K()));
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

GatedMlpBlockQuantizedFp4Weight::GatedMlpBlockQuantizedFp4Weight(const OpKernelInfo& info)
    : NvFp4Product(info), allocator_(info.GetAllocator(OrtMemTypeDefault)) {
  const Tensor* constant = nullptr;
  constant_weights_ = AreConstant(info, 1) && AreConstant(info, 5);
  constant_input_scales_ = info.TryGetConstantInput(4, &constant) && info.TryGetConstantInput(8, &constant);
}

Status GatedMlpBlockQuantizedFp4Weight::ReadyWords(cudaStream_t stream, int words, uint32_t*& ready) const {
  const std::lock_guard<std::mutex> lock(ready_mutex_);
  ready = nullptr;
  for (const auto& entry : ready_) {
    if (entry.stream == stream && entry.words >= words) {
      ready = entry.data.get();
      return Status::OK();
    }
  }
  // No memory may be allocated while a CUDA graph is captured: the caller takes the two products then.
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  CUDA_RETURN_IF_ERROR(cudaStreamIsCapturing(stream, &capture));
  if (capture != cudaStreamCaptureStatusNone) return Status::OK();
  ready_.push_back({stream, words, IAllocator::MakeUniquePtr<uint32_t>(allocator_, words, /*use_reserve=*/true)});
  ready = ready_.back().data.get();
  ORT_RETURN_IF(ready == nullptr, "GatedMlpBlockQuantizedFp4Weight: out of memory.");
  return Status::OK();
}

template <typename T>
Status GatedMlpBlockQuantizedFp4Weight::ComputeImpl(OpKernelContext* context) const {
  const Tensor* a = context->Input<Tensor>(0);
  const Operands gate_up{context->Input<Tensor>(1), context->Input<Tensor>(2), context->Input<Tensor>(3),
                         context->Input<Tensor>(4), nullptr, constant_weights_, constant_input_scales_, true};
  const Operands down{context->Input<Tensor>(5), context->Input<Tensor>(6), context->Input<Tensor>(7),
                      context->Input<Tensor>(8), nullptr, constant_weights_, constant_input_scales_, false};
  const Tensor* encoded_a = context->Input<Tensor>(9);
  int64_t gate_up_n = 0, k = 0, n = 0, down_k = 0;
  ORT_RETURN_IF_ERROR(CheckOperands(gate_up, gate_up_n, k));
  ORT_RETURN_IF_ERROR(CheckOperands(down, n, down_k));
  ORT_RETURN_IF_NOT(gate_up_n == 2 * down_k, "The gate and up projection must have twice as many outputs (", gate_up_n,
                    ") as the down projection has inputs (", down_k, ").");
  const auto& a_shape = a->Shape();
  ORT_RETURN_IF_NOT(a_shape.NumDimensions() >= 1 && a_shape[a_shape.NumDimensions() - 1] == k,
                    "A must have shape [..., ", k, "], got ", a_shape.ToString(), ".");
  TensorShape y_shape = a_shape;
  y_shape[y_shape.NumDimensions() - 1] = n;
  Tensor* y = context->Output(0, y_shape);
  if (y_shape.Size() == 0) return Status::OK();
  const int m_i = SafeInt<int>(y_shape.Size() / n), k_i = SafeInt<int>(k), gate_up_n_i = SafeInt<int>(gate_up_n);
  const int n_i = SafeInt<int>(n), down_k_i = SafeInt<int>(down_k);

#if defined(ORT_ENABLE_BLOCKQUANT_SM120)
  uint32_t* ready = nullptr;
  if (UsesTerms(gate_up, a->DataRaw(), m_i, gate_up_n_i, k_i) &&
      UsesTerms(down, y->DataRaw(), m_i, n_i, down_k_i) &&
      IsNvFp4GatedMlpSupported(m_i, gate_up_n_i, down_k_i, GetDeviceProp().multiProcessorCount)) {
    ORT_RETURN_IF_ERROR(ReadyWords(Stream(context), down_k_i / nvfp4_terms::kStepValues, ready));
  }
  if (ready != nullptr) {
    const void* encoded = EncodedInput(encoded_a, m_i, k_i);
    IAllocatorUniquePtr<uint8_t> rows;
    if (encoded == nullptr) {
      rows = GetScratchBuffer<uint8_t>(GetNvFp4TermsRowBytes(m_i, k_i, terms_), GetComputeStream(context));
    }
    auto product = GetScratchBuffer<uint8_t>(nvfp4_terms::Bytes(m_i, down_k_i, terms_), GetComputeStream(context));
    constexpr bool kIsBf16 = std::is_same_v<T, BFloat16>;
    const NvFp4TermsParams first{a->DataRaw(), gate_up.b->DataRaw(), gate_up.weight_scale->DataRaw(),
                                 gate_up.weight_scale_2->Data<float>(), gate_up.input_scale->Data<float>(), nullptr,
                                 encoded != nullptr ? const_cast<void*>(encoded) : rows.get(), encoded != nullptr,
                                 m_i, gate_up_n_i, k_i, terms_, kIsBf16, true};
    const NvFp4TermsParams second{nullptr, down.b->DataRaw(), down.weight_scale->DataRaw(),
                                  down.weight_scale_2->Data<float>(), down.input_scale->Data<float>(),
                                  y->MutableDataRaw(), product.get(), true, m_i, n_i, down_k_i, terms_, kIsBf16, false};
    return LaunchNvFp4GatedMlp(first, second, ready, Stream(context));
  }
#endif

  // Without intermediate columns the down projection is an empty sum, and there is no gate and up product to compute.
  auto product = GetScratchBuffer<T>(SafeInt<size_t>(m_i) * down_k_i, GetComputeStream(context));
  if (down_k_i > 0) {
    ORT_RETURN_IF_ERROR(Multiply<T>(context, gate_up, a->DataRaw(), encoded_a, product.get(), m_i, gate_up_n_i, k_i));
  }
  return Multiply<T>(context, down, product.get(), nullptr, y->MutableDataRaw(), m_i, n_i, down_k_i);
}

Status GatedMlpBlockQuantizedFp4Weight::ComputeInternal(OpKernelContext* context) const {
  return context->Input<Tensor>(0)->IsDataType<BFloat16>() ? ComputeImpl<BFloat16>(context)
                                                           : ComputeImpl<MLFloat16>(context);
}

}  // namespace onnxruntime::contrib::cuda
