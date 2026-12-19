// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/quantization/matmul_packed.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>

#include "contrib_ops/cpu/quantization/gguf_quant_tables.h"
#include "contrib_ops/cuda/moe/decode_l2_prefetch.h"
#include "contrib_ops/cuda/quantization/fast_walsh_hadamard.h"
#include "contrib_ops/cuda/quantization/matmul_packed_ptq1.h"
#include "core/common/safeint.h"
#include "core/framework/allocator.h"
#include "core/platform/env_var_utils.h"
#include "core/providers/cuda/cuda_common.h"
#include "core/session/onnxruntime_session_options_config_keys.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

namespace {
struct HostInputRegistry {
  std::mutex mutex;
  std::unordered_map<const void*, const uint32_t*> inputs;
  std::atomic<bool> nonempty{false};
};

HostInputRegistry& HostInputs() {
  static HostInputRegistry registry;
  return registry;
}

bool PackedTensorBytesFit(int64_t rows, int64_t columns, size_t element_bytes) {
  size_t row_bytes = 0;
  size_t bytes = 0;
  return rows >= 0 && columns >= 0 &&
         IAllocator::CalcMemSizeForArray(static_cast<size_t>(columns), element_bytes, &row_bytes) &&
         IAllocator::CalcMemSizeForArray(static_cast<size_t>(rows), row_bytes, &bytes) &&
         bytes <= static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max());
}
}  // namespace

#if defined(_WIN32)
extern "C" __declspec(dllexport)
#else
extern "C" __attribute__((visibility("default")))
#endif
int
OrtCudaMatMulPackedSetHostReady(const void* input, const uint32_t* ready) {
  if (!input) return 0;
  try {
    auto& registry = HostInputs();
    const std::lock_guard lock(registry.mutex);
    if (ready) {
      if (!registry.inputs.emplace(input, ready).second) return 0;
    } else {
      registry.inputs.erase(input);
    }
    registry.nonempty.store(!registry.inputs.empty(), std::memory_order_release);
    return 1;
  } catch (...) {
    return 0;
  }
}

#define REGISTER_MATMUL_PACKED_CUDA(T)                                     \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                           \
      MatMulPacked,                                                        \
      kMSDomain, 1,                                                        \
      T,                                                                   \
      kCudaExecutionProvider,                                              \
      (*KernelDefBuilder::Create())                                        \
          .TypeConstraint("T1", DataTypeImpl::GetTensorType<T>())          \
          .TypeConstraint("T2", DataTypeImpl::GetTensorType<uint8_t>())    \
          .TypeConstraint("Tscale", DataTypeImpl::GetTensorType<float>())  \
          .TypeConstraint("TOut", {DataTypeImpl::GetTensorType<T>(),       \
                                   DataTypeImpl::GetTensorType<float>()}), \
      MatMulPacked<T>);

REGISTER_MATMUL_PACKED_CUDA(MLFloat16)
REGISTER_MATMUL_PACKED_CUDA(BFloat16)

#undef REGISTER_MATMUL_PACKED_CUDA

template <typename T>
MatMulPacked<T>::MatMulPacked(const OpKernelInfo& info) : CudaKernel(info) {
  ORT_ENFORCE(info.GetAttr<int64_t>("K", &k_).IsOK() && k_ > 0, "MatMulPacked requires K > 0");
  ORT_ENFORCE(info.GetAttr<int64_t>("N", &n_).IsOK() && n_ > 0, "MatMulPacked requires N > 0");
  ORT_ENFORCE(k_ <= kMatMulPackedMaxDimension && n_ <= kMatMulPackedMaxDimension,
              "MatMulPacked requires K and N <= ", kMatMulPackedMaxDimension);
  ORT_ENFORCE(k_ % 32 == 0, "MatMulPacked requires K to be a multiple of 32");
  ORT_ENFORCE(info.GetAttr<int64_t>("packed_type", &ggml_type_).IsOK() && ggml_type_ >= 0,
              "MatMulPacked requires packed_type >= 0");
#ifdef USE_TRELLIS
  is_trellis_ = gguf_quant::IsTrellisType(ggml_type_);
  ORT_ENFORCE(gguf_quant::IsGgmlTypeSupported(ggml_type_) || ggml_type_ == gguf_quant::kGgmlTypeNVFP4 || is_trellis_,
              "MatMulPacked: unsupported packed_type=", ggml_type_);
#else
  ORT_ENFORCE(gguf_quant::IsGgmlTypeSupported(ggml_type_) || ggml_type_ == gguf_quant::kGgmlTypeNVFP4,
              "MatMulPacked: unsupported packed_type=", ggml_type_);
#endif
  ORT_ENFORCE(gguf_quant::GgmlRowBytes(static_cast<int>(ggml_type_), k_) > 0,
              "MatMulPacked: invalid K=", k_, " for packed_type=", ggml_type_);
#ifdef USE_TRELLIS
  if (is_trellis_) {
    ORT_ENFORCE(GetDeviceProp().major >= 8, "MatMulPacked EXL3 requires compute capability 8.0 or higher");
    bool trellis_kernel_supported = false;
    ORT_THROW_IF_ERROR(GetMatMulPackedTrellisKernelSupport(GetDeviceId(), trellis_kernel_supported));
    ORT_ENFORCE(trellis_kernel_supported,
                "MatMulPacked EXL3 requires kernels compiled for compute capability 8.0 or higher");
    ORT_ENFORCE((k_ % 128) == 0, "MatMulPacked EXL3 requires K to be a multiple of 128");
    ORT_ENFORCE((n_ % 16) == 0, "MatMulPacked EXL3 requires N to be a multiple of 16");
    ORT_ENFORCE(n_ <= 2097152, "MatMulPacked EXL3 requires N <= 2097152");
    std::vector<int64_t> raw_desc;
    ORT_IGNORE_RETURN_VALUE(info.GetAttrs<int64_t>("trellis_desc", raw_desc));
    ORT_ENFORCE(trellis_quant::ParseTrellisDesc(raw_desc, k_, n_, trellis_desc_),
                "MatMulPacked: invalid trellis_desc for native EXL3 K=", k_, ", N=", n_);
  }
#endif
  if constexpr (std::is_same_v<T, BFloat16>) {
    ORT_ENFORCE(GetDeviceProp().major >= 8, "MatMulPacked BF16 requires compute capability 8.0 or higher");
    ORT_THROW_IF_ERROR(GetMatMulPackedBf16KernelSupport(GetDeviceId(), bf16_tc_supported_, &sm90_wgmma_supported_));
  } else if (GetDeviceProp().major >= 8) {
    // FP16 never takes the BF16-only paths; the flag also gates the SM80+ PTQ1_0 / Q4_0 fast paths.
    ORT_THROW_IF_ERROR(GetMatMulPackedBf16KernelSupport(GetDeviceId(), bf16_tc_supported_));
  }
  const std::string policy = info.GetConfigOptions().GetConfigOrDefault(
      kOrtSessionOptionsCudaMatMulPackedAllowUnroundedGemv, "0");
  ORT_ENFORCE(policy == "0" || policy == "1",
              kOrtSessionOptionsCudaMatMulPackedAllowUnroundedGemv, " must be 0 or 1");
  allow_unrounded_gemv_ = policy == "1";
  const auto q8_w8a8_cfg =
      info.GetConfigOptions().GetConfigEntry(kOrtSessionOptionsCudaMatMulPackedQ8W8A8Prefill);
  const std::string q8_w8a8_opt =
      q8_w8a8_cfg.has_value()
          ? *q8_w8a8_cfg
          : ParseEnvironmentVariableWithDefault<std::string>("ORT_MATMUL_PACKED_Q8_W8A8_PREFILL", "");
  ORT_ENFORCE(q8_w8a8_opt.empty() || q8_w8a8_opt == "0" || q8_w8a8_opt == "1",
              kOrtSessionOptionsCudaMatMulPackedQ8W8A8Prefill, " must be 0 or 1");
#ifndef BUILD_CUDA_EP_AS_PLUGIN
  q8_w8a8_prefill_ = q8_w8a8_opt == "1" && !info.GetExecutionProvider()->IsGraphCaptureEnabled();
#endif
  const Tensor* constant_b = nullptr;
  b_is_constant_ = info.TryGetConstantInput(1, &constant_b);
  softcap_ = info.GetAttrOrDefault<float>("softcap", 0.0f);
  ORT_ENFORCE(std::isfinite(softcap_) && softcap_ >= 0.0f, "MatMulPacked requires finite softcap >= 0");
  output_dtype_ = info.GetAttrOrDefault<int64_t>("output_dtype", 0);
  if (output_dtype_ != 0) {
    constexpr int64_t kExpectedNative =
        std::is_same_v<T, BFloat16> ? ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16
                                    : ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
    ORT_ENFORCE(output_dtype_ == ONNX_NAMESPACE::TensorProto_DataType_FLOAT ||
                    output_dtype_ == kExpectedNative,
                "MatMulPacked unsupported output_dtype=", output_dtype_, " for activation type");
  }
  std::string act = info.GetAttrOrDefault<std::string>("activation_type", "none");
  if (act == "none" || act.empty()) {
    activation_type_ = (softcap_ > 0.0f) ? 3 : 0;
  } else if (act == "relu2" || act == "relu_squared") {
    ORT_ENFORCE(softcap_ == 0.0f, "MatMulPacked softcap > 0 is not supported with activation_type=", act);
    activation_type_ = 1;
  } else if (act == "silu" || act == "swish") {
    ORT_ENFORCE(softcap_ == 0.0f, "MatMulPacked softcap > 0 is not supported with activation_type=", act);
    activation_type_ = 2;
  } else if (act == "softcap") {
    ORT_ENFORCE(softcap_ > 0.0f, "MatMulPacked activation_type='softcap' requires softcap > 0");
    activation_type_ = 3;
  } else {
    ORT_THROW("MatMulPacked: unsupported activation_type=", act);
  }
  input_hadamard_block_size_ = info.GetAttrOrDefault<int64_t>("input_hadamard_block_size", 0);
  if (input_hadamard_block_size_ != 0) {
    ORT_ENFORCE(!is_trellis_, "MatMulPacked input_hadamard_block_size is not supported with trellis packed types");
    ORT_ENFORCE(input_hadamard_block_size_ > 0 && input_hadamard_block_size_ <= 4096 &&
                    (input_hadamard_block_size_ & (input_hadamard_block_size_ - 1)) == 0 &&
                    k_ % input_hadamard_block_size_ == 0,
                "MatMulPacked input_hadamard_block_size must be a power of two in [1, 4096] dividing K, got ",
                input_hadamard_block_size_);
    input_hadamard_inv_sqrt_ = static_cast<float>(std::pow(static_cast<double>(input_hadamard_block_size_), -0.5));
  }
}

template <typename T>
Status MatMulPacked<T>::ComputeInternal(OpKernelContext* context) const {
  const Tensor* a = context->Input<Tensor>(0);
  const Tensor* b = context->Input<Tensor>(1);
  const Tensor* global_scale = context->InputCount() > 2 ? context->Input<Tensor>(2) : nullptr;
  const Tensor* trellis_pre = context->InputCount() > 3 ? context->Input<Tensor>(3) : nullptr;
  const Tensor* trellis_post = context->InputCount() > 4 ? context->Input<Tensor>(4) : nullptr;
  const Tensor* hadamard_signs = context->InputCount() > 5 ? context->Input<Tensor>(5) : nullptr;
  ORT_RETURN_IF_NOT(a != nullptr && b != nullptr, "MatMulPacked requires inputs A and B");
  ORT_RETURN_IF_NOT(hadamard_signs == nullptr ||
                        (input_hadamard_block_size_ > 0 && hadamard_signs->Shape() == TensorShape({k_})),
                    "MatMulPacked input_hadamard_signs requires input_hadamard_block_size and shape [K]");
  if (!is_trellis_) {
    ORT_RETURN_IF_NOT(trellis_pre == nullptr && trellis_post == nullptr,
                      "MatMulPacked trellis side inputs require a supported native EXL3 packed_type");
  }
  ORT_RETURN_IF_NOT(!global_scale ||
                        (ggml_type_ == gguf_quant::kGgmlTypeNVFP4 &&
                         (global_scale->Shape().NumDimensions() == 0 ||
                          global_scale->Shape() == TensorShape({1}))),
                    "MatMulPacked global_scale requires NVFP4 and a scalar or [1] shape");

  const auto& a_shape = a->Shape();
  ORT_RETURN_IF_NOT(a_shape.NumDimensions() >= 1, "MatMulPacked input A must have rank >= 1");
  const size_t last_axis = a_shape.NumDimensions() - 1;
  ORT_RETURN_IF_NOT(a_shape[last_axis] == k_, "MatMulPacked A last dimension must equal K");

  const auto& b_shape = b->Shape();
  ORT_RETURN_IF_NOT(b_shape.NumDimensions() == 2, "MatMulPacked weight B must be 2D [N, row_bytes]");
  ORT_RETURN_IF_NOT(b_shape[0] == n_, "MatMulPacked B dim 0 (", b_shape[0], ") != N (", n_, ")");
  const int64_t expected_rb = gguf_quant::GgmlRowBytes(static_cast<int>(ggml_type_), k_);
  ORT_RETURN_IF_NOT(expected_rb > 0 && b_shape[1] == expected_rb,
                    "MatMulPacked weight B row_bytes=", b_shape[1], " != expected=", expected_rb);

  const int64_t m = a_shape.SizeToDimension(last_axis);
  ORT_RETURN_IF_NOT(m >= 0 && m <= std::numeric_limits<int>::max(),
                    "MatMulPacked requires M in 0..", std::numeric_limits<int>::max());
  ORT_RETURN_IF_NOT((n_ + 7) / 8 <= GetDeviceProp().maxGridSize[0],
                    "MatMulPacked N exceeds the CUDA grid limit");
  const int64_t scratch_rows = std::min<int64_t>(n_, kMatMulPackedPrefillNTile);
  const bool output_float = (output_dtype_ == ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  const size_t out_elem_bytes = output_float ? sizeof(float) : sizeof(T);
  ORT_RETURN_IF_NOT(PackedTensorBytesFit(m, k_, sizeof(T)) &&
                        PackedTensorBytesFit(n_, expected_rb, 1) &&
                        PackedTensorBytesFit(m, n_, out_elem_bytes) &&
                        (is_trellis_ || m <= 8 || PackedTensorBytesFit(scratch_rows, k_, sizeof(T))),
                    "MatMulPacked tensor byte size exceeds the supported address range");
  constexpr bool is_bf16 = std::is_same_v<T, BFloat16>;

  // The prefetch keeps the address for later decode steps, which only a constant B keeps valid.
  if (b_is_constant_ && b->Location().device.Type() == OrtDevice::GPU) {
    decode_l2_prefetch::NoteWeights(GetSessionKey(), this, b->Data<uint8_t>(), b->SizeInBytes());
  }
  TensorShapeVector y_dims = a_shape.AsShapeVector();
  y_dims[last_axis] = n_;
  Tensor* y = context->Output(0, TensorShape(y_dims));

  if (m == 0) return Status::OK();

  const void* a_data = a->DataRaw();
  IAllocatorUniquePtr<uint8_t> scratch_a;
  // Stage at the actual consumer. Letting the projection CTAs read host memory directly repeats
  // the same input transfers and can turn a small GEMM into a PCIe-bound one.
  auto& registry = HostInputs();
  if (registry.nonempty.load(std::memory_order_acquire)) {
    const uint32_t* ready = nullptr;
    {
      const std::lock_guard lock(registry.mutex);
      const auto it = registry.inputs.find(a->DataRaw());
      if (it != registry.inputs.end()) ready = it->second;
    }
    if (ready) {
      const size_t bytes = a->SizeInBytes();
      ORT_RETURN_IF_NOT(bytes % 16 == 0 && reinterpret_cast<uintptr_t>(a_data) % 16 == 0,
                        "MatMulPacked staged activation must be 16-byte aligned");
      scratch_a = GetScratchBuffer<uint8_t>(bytes, GetComputeStream(context));
      ORT_RETURN_IF_ERROR(StageMatMulPackedHostInput(Stream(context), ready, a_data, scratch_a.get(), bytes));
      a_data = scratch_a.get();
    }
  }

  if (is_trellis_) {
#ifdef USE_TRELLIS
    MatMulPackedTrellisParams tparams{};
    tparams.codes = b->Data<uint8_t>();
    IAllocatorUniquePtr<uint8_t> scratch_codes;
    if ((reinterpret_cast<uintptr_t>(tparams.codes) & 15u) != 0) {
      scratch_codes = GetScratchBuffer<uint8_t>(b->SizeInBytes(), GetComputeStream(context));
      CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(scratch_codes.get(), tparams.codes, b->SizeInBytes(),
                                           cudaMemcpyDeviceToDevice, Stream(context)));
      tparams.codes = scratch_codes.get();
    }
    if (trellis_pre != nullptr) {
      ORT_RETURN_IF_NOT(trellis_pre->Shape().NumDimensions() == 1 && trellis_pre->Shape()[0] == k_,
                        "MatMulPacked trellis_pre must have shape [K]");
      tparams.pre = trellis_pre->Data<float>();
    }
    if (trellis_post != nullptr) {
      ORT_RETURN_IF_NOT(trellis_post->Shape().NumDimensions() == 1 && trellis_post->Shape()[0] == n_,
                        "MatMulPacked trellis_post must have shape [N]");
      tparams.post = trellis_post->Data<float>();
    }
    const auto& dev_prop = GetDeviceProp();
    tparams.k = static_cast<int>(k_);
    tparams.n = static_cast<int>(n_);
    tparams.rate_code = gguf_quant::TrellisBits(ggml_type_);
    tparams.is_cptc = gguf_quant::IsCptcType(ggml_type_);
    tparams.had_in = trellis_desc_.had_in;
    tparams.had_out = trellis_desc_.had_out;
    tparams.activation_type = activation_type_;
    tparams.softcap = softcap_;
    tparams.output_float = output_float;
    tparams.sm_count = dev_prop.multiProcessorCount;
    tparams.sm_arch = dev_prop.major * 10 + dev_prop.minor;

    size_t workspace_bytes = 0;
    ORT_RETURN_IF_ERROR(GetMatMulPackedTrellisWorkspaceBytes(tparams, m, workspace_bytes));
    IAllocatorUniquePtr<uint8_t> scratch_w;
    if (workspace_bytes > 0) {
      scratch_w = GetScratchBuffer<uint8_t>(workspace_bytes, GetComputeStream(context));
    }
    return LaunchMatMulPackedTrellisCuda(
        GetCublasHandle(context),
        Stream(context),
        is_bf16,
        a_data,
        tparams,
        scratch_w ? scratch_w.get() : nullptr,
        workspace_bytes,
        y->MutableDataRaw(),
        m);
#else
    return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED, "MatMulPacked EXL3 support is disabled in this build");
#endif
  }

  MatMulPackedParams params{};
  params.b_data = b->Data<uint8_t>();
  params.b_is_constant = b_is_constant_;
  params.global_scale = global_scale ? global_scale->Data<float>() : nullptr;
  params.allow_unrounded_gemv = allow_unrounded_gemv_;
  params.k = static_cast<int>(k_);
  params.n = static_cast<int>(n_);
  params.row_bytes = expected_rb;
  params.ggml_type = static_cast<int>(ggml_type_);
  params.activation_type = activation_type_;
  params.l2_cache_bytes = GetDeviceProp().l2CacheSize;
  params.sm_arch = GetDeviceProp().major * 10 + GetDeviceProp().minor;
  params.deterministic = context->GetUseDeterministicCompute();
#ifndef BUILD_CUDA_EP_AS_PLUGIN
  params.q8_w8a8_prefill = q8_w8a8_prefill_;
  if (params.q8_w8a8_prefill && !params.deterministic) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    CUDA_RETURN_IF_ERROR(cudaStreamIsCapturing(Stream(context), &cap_status));
    params.is_capturing = cap_status != cudaStreamCaptureStatusNone;
  }
#endif  // The CUDA plugin's kernel context cannot report deterministic mode yet.
  params.softcap = softcap_;
  params.output_float = output_float;
  params.bf16_tc_supported = bf16_tc_supported_;
  params.sm90_wgmma_supported = sm90_wgmma_supported_;
  params.fp32_prefill = !is_bf16 && ggml_type_ != gguf_quant::kGgmlTypeF16;
  params.is_bf16 = is_bf16;

  IAllocatorUniquePtr<uint8_t> scratch_h;
  if (input_hadamard_block_size_ > 0) {
    const float* signs = hadamard_signs != nullptr ? hadamard_signs->Data<float>() : nullptr;
    if (matmul_packed_ptq1::CanFuseInputHadamard(params, input_hadamard_block_size_, m)) {
      params.input_hadamard_block = static_cast<int>(input_hadamard_block_size_);
      params.input_hadamard_signs = signs;
    } else {
      scratch_h = GetScratchBuffer<uint8_t>(a->SizeInBytes(), GetComputeStream(context));
      ORT_RETURN_IF_ERROR(LaunchFastWalshHadamardCuda(
          Stream(context), a_data, signs, nullptr, scratch_h.get(), is_bf16 ? 16 : 10, m, k_,
          static_cast<int>(input_hadamard_block_size_), input_hadamard_inv_sqrt_));
      a_data = scratch_h.get();
    }
  }
  size_t workspace_bytes = 0;
  ORT_RETURN_IF_ERROR(GetMatMulPackedWorkspaceBytes(params, m, workspace_bytes));

  IAllocatorUniquePtr<uint8_t> scratch_w;
  if (workspace_bytes > 0) {
    scratch_w = GetScratchBuffer<uint8_t>(workspace_bytes, GetComputeStream(context));
  }

  return LaunchMatMulPackedCuda(
      GetCublasHandle(context),
      Stream(context),
      is_bf16,
      a_data,
      params,
      scratch_w ? scratch_w.get() : nullptr,
      y->MutableDataRaw(),
      m);
}

#ifdef USE_TRELLIS
#define REGISTER_MATMUL_PACKED_TRELLIS_GROUP_CUDA(T)                     \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                         \
      MatMulPackedGroup,                                                 \
      kMSDomain, 1,                                                      \
      T,                                                                 \
      kCudaExecutionProvider,                                            \
      (*KernelDefBuilder::Create())                                      \
          .TypeConstraint("T", DataTypeImpl::GetTensorType<T>())         \
          .TypeConstraint("Tw", {DataTypeImpl::GetTensorType<uint8_t>(), \
                                 DataTypeImpl::GetTensorType<float>()}), \
      MatMulPackedGroup<T>);

REGISTER_MATMUL_PACKED_TRELLIS_GROUP_CUDA(MLFloat16)
REGISTER_MATMUL_PACKED_TRELLIS_GROUP_CUDA(BFloat16)

#undef REGISTER_MATMUL_PACKED_TRELLIS_GROUP_CUDA

template <typename T>
MatMulPackedGroup<T>::MatMulPackedGroup(const OpKernelInfo& info) : CudaKernel(info) {
  ORT_ENFORCE(GetDeviceProp().major >= 8, "MatMulPackedGroup requires compute capability 8.0 or higher");
  bool trellis_kernel_supported = false;
  ORT_THROW_IF_ERROR(GetMatMulPackedTrellisKernelSupport(GetDeviceId(), trellis_kernel_supported));
  ORT_ENFORCE(trellis_kernel_supported,
              "MatMulPackedGroup requires kernels compiled for compute capability 8.0 or higher");

  ORT_ENFORCE(info.GetAttr<int64_t>("K", &k_).IsOK() && k_ > 0 && k_ <= kMatMulPackedMaxDimension && (k_ % 128) == 0,
              "MatMulPackedGroup requires K > 0, K <= ", kMatMulPackedMaxDimension, ", K % 128 == 0");

  std::vector<int64_t> n_list, packed_types, had_flags, input_mask, output_map, activation_types;
  ORT_ENFORCE(info.GetAttrs<int64_t>("N_list", n_list).IsOK(), "MatMulPackedGroup requires N_list");
  ORT_ENFORCE(info.GetAttrs<int64_t>("packed_types", packed_types).IsOK(),
              "MatMulPackedGroup requires packed_types");
  ORT_ENFORCE(info.GetAttrs<int64_t>("had_flags", had_flags).IsOK(), "MatMulPackedGroup requires had_flags");
  ORT_ENFORCE(info.GetAttrs<int64_t>("input_mask", input_mask).IsOK(), "MatMulPackedGroup requires input_mask");
  ORT_ENFORCE(info.GetAttrs<int64_t>("output_map", output_map).IsOK(), "MatMulPackedGroup requires output_map");
  const bool has_act_types = info.GetAttrs<int64_t>("activation_types", activation_types).IsOK();

  const size_t g = n_list.size();
  ORT_ENFORCE(g >= 1 && g <= static_cast<size_t>(kMaxTrellisGroupMembers) &&
                  packed_types.size() == g && had_flags.size() == g && input_mask.size() == g && output_map.size() == g &&
                  (!has_act_types || activation_types.size() == g),
              "MatMulPackedGroup requires matching 1..", kMaxTrellisGroupMembers, "-entry member attributes");
  count_ = static_cast<int>(g);

  output_cols_.fill(0);
  int max_output_idx = -1;
  int next_input_idx = 1;
  int64_t total_cbs = 0;
  const Tensor* unused_const = nullptr;

  for (int i = 0; i < count_; ++i) {
    MemberMeta& m = members_[static_cast<size_t>(i)];
    const int64_t n = n_list[static_cast<size_t>(i)];
    const int64_t pt = packed_types[static_cast<size_t>(i)];
    const int64_t hf = had_flags[static_cast<size_t>(i)];
    const int64_t im = input_mask[static_cast<size_t>(i)];
    const int64_t om = output_map[static_cast<size_t>(i)];
    const int64_t act = has_act_types ? activation_types[static_cast<size_t>(i)] : 0;

    ORT_ENFORCE(n > 0 && n <= 2097152 && (n % 16) == 0,
                "MatMulPackedGroup invalid N=", n, " at member ", i);
    ORT_ENFORCE(act >= 0 && act <= 2,
                "MatMulPackedGroup invalid activation_type=", act, " at member ", i);
    ORT_ENFORCE(gguf_quant::IsTrellisType(pt),
                "MatMulPackedGroup unsupported packed_type=", pt, " at member ", i);
    ORT_ENFORCE(i == 0 || gguf_quant::IsCptcType(pt) == gguf_quant::IsCptcType(packed_types[0]),
                "MatMulPackedGroup cannot mix EXL3 and CPTC packed_types");
    ORT_ENFORCE((hf & ~int64_t{3}) == 0, "MatMulPackedGroup invalid had_flags=", hf, " at member ", i);
    ORT_ENFORCE((im & ~int64_t{3}) == 0, "MatMulPackedGroup invalid input_mask=", im, " at member ", i);
    ORT_ENFORCE(om >= 0 && om < kMaxTrellisGroupMembers,
                "MatMulPackedGroup invalid output_map=", om, " at member ", i);

    m.n = static_cast<int>(n);
    m.packed_type = pt;
    m.rate_code = gguf_quant::TrellisBits(pt);
    m.had_in = (hf & 1) != 0;
    m.had_out = (hf & 2) != 0;
    ORT_ENFORCE(!m.had_out || (m.n % 128) == 0,
                "MatMulPackedGroup HAD128_OUT requires N % 128 == 0 at member ", i);
    m.expected_rb = gguf_quant::GgmlRowBytes(static_cast<int>(pt), k_);
    ORT_ENFORCE(m.expected_rb > 0, "MatMulPackedGroup invalid row_bytes at member ", i);

    m.input_b = next_input_idx++;
    m.b_is_constant = info.TryGetConstantInput(m.input_b, &unused_const);
    m.input_pre = (im & 1) ? next_input_idx++ : -1;
    m.input_post = (im & 2) ? next_input_idx++ : -1;

    m.output_index = static_cast<int>(om);
    m.col_offset = static_cast<int>(output_cols_[static_cast<size_t>(om)]);
    m.activation_type = static_cast<int>(act);
    output_cols_[static_cast<size_t>(om)] += n;
    max_output_idx = std::max(max_output_idx, m.output_index);
    total_cbs += ((n / 16) + 7) / 8;
  }

  num_outputs_ = max_output_idx + 1;
  for (int o = 0; o < num_outputs_; ++o) {
    ORT_ENFORCE(output_cols_[static_cast<size_t>(o)] > 0 && output_cols_[static_cast<size_t>(o)] <= 2097152,
                "MatMulPackedGroup output ", o, " has invalid width ", output_cols_[static_cast<size_t>(o)]);
  }
  ORT_ENFORCE(total_cbs <= (65536 / static_cast<int64_t>(sizeof(int))),
              "MatMulPackedGroup total outputs exceed counter capacity");
  ORT_ENFORCE(static_cast<size_t>(next_input_idx) == static_cast<size_t>(info.GetInputCount()),
              "MatMulPackedGroup input count (", info.GetInputCount(), ") != expected (", next_input_idx, ")");
}

template <typename T>
Status MatMulPackedGroup<T>::ComputeInternal(OpKernelContext* context) const {
  const Tensor* a = context->Input<Tensor>(0);
  ORT_RETURN_IF_NOT(a != nullptr, "MatMulPackedGroup requires input A");
  const auto& a_shape = a->Shape();
  ORT_RETURN_IF_NOT(a_shape.NumDimensions() >= 1, "MatMulPackedGroup input A must have rank >= 1");
  const size_t last_axis = a_shape.NumDimensions() - 1;
  ORT_RETURN_IF_NOT(a_shape[last_axis] == k_, "MatMulPackedGroup A last dimension must equal K");

  const int64_t m = a_shape.SizeToDimension(last_axis);
  ORT_RETURN_IF_NOT(m >= 0 && m <= std::numeric_limits<int>::max(),
                    "MatMulPackedGroup requires M in 0..", std::numeric_limits<int>::max());
  ORT_RETURN_IF_NOT(PackedTensorBytesFit(m, k_, sizeof(T)),
                    "MatMulPackedGroup activation byte size exceeds supported range");

  ORT_RETURN_IF_NOT(static_cast<int>(context->OutputCount()) == num_outputs_,
                    "MatMulPackedGroup output count mismatch");
  std::array<void*, kMaxTrellisGroupMembers> out_ptrs{};
  TensorShapeVector y_dims = a_shape.AsShapeVector();
  for (int o = 0; o < num_outputs_; ++o) {
    const int64_t cols = output_cols_[static_cast<size_t>(o)];
    ORT_RETURN_IF_NOT(PackedTensorBytesFit(m, cols, sizeof(T)),
                      "MatMulPackedGroup output byte size exceeds supported range");
    y_dims[last_axis] = cols;
    Tensor* y = context->Output(o, TensorShape(y_dims));
    out_ptrs[static_cast<size_t>(o)] = y->MutableDataRaw();
  }

  // Validate every member's weight and scale shapes before the empty-batch return; only the copies and launches below
  // need work to do.
  for (int i = 0; i < count_; ++i) {
    const MemberMeta& meta = members_[static_cast<size_t>(i)];
    const Tensor* b = context->Input<Tensor>(meta.input_b);
    ORT_RETURN_IF_NOT(b != nullptr, "MatMulPackedGroup missing B tensor at member ", i);
    const auto& b_shape = b->Shape();
    ORT_RETURN_IF_NOT(b_shape.NumDimensions() == 2 && b_shape[0] == meta.n && b_shape[1] == meta.expected_rb,
                      "MatMulPackedGroup invalid B shape at member ", i);
    ORT_RETURN_IF_NOT(PackedTensorBytesFit(meta.n, meta.expected_rb, 1),
                      "MatMulPackedGroup B byte size exceeds supported range");
    if (meta.input_pre >= 0) {
      const Tensor* pre = context->Input<Tensor>(meta.input_pre);
      ORT_RETURN_IF_NOT(pre != nullptr && pre->Shape().NumDimensions() == 1 && pre->Shape()[0] == k_,
                        "MatMulPackedGroup pre must have shape [K] at member ", i);
    }
    if (meta.input_post >= 0) {
      const Tensor* post = context->Input<Tensor>(meta.input_post);
      ORT_RETURN_IF_NOT(post != nullptr && post->Shape().NumDimensions() == 1 && post->Shape()[0] == meta.n,
                        "MatMulPackedGroup post must have shape [N] at member ", i);
    }
  }

  if (m == 0) return Status::OK();

  const void* a_data = a->DataRaw();
  IAllocatorUniquePtr<uint8_t> scratch_a;
  auto& registry = HostInputs();
  if (registry.nonempty.load(std::memory_order_acquire)) {
    const uint32_t* ready = nullptr;
    {
      const std::lock_guard lock(registry.mutex);
      const auto it = registry.inputs.find(a->DataRaw());
      if (it != registry.inputs.end()) ready = it->second;
    }
    if (ready) {
      const size_t bytes = a->SizeInBytes();
      ORT_RETURN_IF_NOT(bytes % 16 == 0 && reinterpret_cast<uintptr_t>(a_data) % 16 == 0,
                        "MatMulPackedGroup staged activation must be 16-byte aligned");
      scratch_a = GetScratchBuffer<uint8_t>(bytes, GetComputeStream(context));
      ORT_RETURN_IF_ERROR(StageMatMulPackedHostInput(Stream(context), ready, a_data, scratch_a.get(), bytes));
      a_data = scratch_a.get();
    }
  }

  const auto& dev_prop = GetDeviceProp();
  MatMulPackedGroupParams gparams{};
  gparams.k = static_cast<int>(k_);
  gparams.count = count_;
  gparams.sm_count = dev_prop.multiProcessorCount;
  gparams.sm_arch = dev_prop.major * 10 + dev_prop.minor;
  std::array<IAllocatorUniquePtr<uint8_t>, kMaxTrellisGroupMembers> aligned_codes{};

  for (int i = 0; i < count_; ++i) {
    const MemberMeta& meta = members_[static_cast<size_t>(i)];
    const Tensor* b = context->Input<Tensor>(meta.input_b);

    if (meta.b_is_constant && b->Location().device.Type() == OrtDevice::GPU) {
      decode_l2_prefetch::NoteWeights(GetSessionKey(), &meta, b->Data<uint8_t>(), b->SizeInBytes());
    }

    MatMulPackedGroupMember& gm = gparams.members[i];
    gm.codes = b->Data<uint8_t>();
    if ((reinterpret_cast<uintptr_t>(gm.codes) & 15u) != 0) {
      aligned_codes[static_cast<size_t>(i)] = GetScratchBuffer<uint8_t>(b->SizeInBytes(), GetComputeStream(context));
      CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(aligned_codes[static_cast<size_t>(i)].get(), gm.codes, b->SizeInBytes(),
                                           cudaMemcpyDeviceToDevice, Stream(context)));
      gm.codes = aligned_codes[static_cast<size_t>(i)].get();
    }

    if (meta.input_pre >= 0) {
      const Tensor* pre = context->Input<Tensor>(meta.input_pre);
      gm.pre = pre->Data<float>();
    }
    if (meta.input_post >= 0) {
      const Tensor* post = context->Input<Tensor>(meta.input_post);
      gm.post = post->Data<float>();
    }

    gm.n = meta.n;
    gm.rate_code = meta.rate_code;
    gm.is_cptc = gguf_quant::IsCptcType(meta.packed_type);
    gm.had_in = meta.had_in;
    gm.had_out = meta.had_out;
    gm.output_index = meta.output_index;
    gm.col_offset = meta.col_offset;
    gm.out_stride = static_cast<int>(output_cols_[static_cast<size_t>(meta.output_index)]);
    gm.activation_type = meta.activation_type;
  }

  size_t workspace_bytes = 0;
  ORT_RETURN_IF_ERROR(GetMatMulPackedGroupWorkspaceBytes(gparams, m, workspace_bytes));
  IAllocatorUniquePtr<uint8_t> scratch_w;
  if (workspace_bytes > 0) {
    scratch_w = GetScratchBuffer<uint8_t>(workspace_bytes, GetComputeStream(context));
  }

  constexpr bool is_bf16 = std::is_same_v<T, BFloat16>;
  return LaunchMatMulPackedGroupCuda(
      GetCublasHandle(context),
      Stream(context),
      is_bf16,
      a_data,
      gparams,
      scratch_w ? scratch_w.get() : nullptr,
      workspace_bytes,
      out_ptrs.data(),
      m);
}
#endif

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
