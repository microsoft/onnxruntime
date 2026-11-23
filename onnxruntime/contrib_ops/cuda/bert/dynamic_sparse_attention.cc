// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/bert/dynamic_sparse_attention.h"

#include <cmath>
#include <limits>
#include <string>
#include <type_traits>

#include "contrib_ops/cuda/bert/dynamic_sparse_attention_impl.h"
#include "core/common/safeint.h"
#include "core/platform/env_var_utils.h"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_type_conversion.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

using namespace onnxruntime::cuda;

// Defined in moe/moe_packed.cc.
const int64_t* GetMoEPackedDecodeActiveRowsDevicePtr(int device_id, cudaStream_t stream) noexcept;

#define REGISTER_KERNEL_TYPED(T, ...)                                          \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                               \
      DynamicSparseAttention,                                                  \
      kMSDomain,                                                               \
      1,                                                                       \
      T,                                                                       \
      kCudaExecutionProvider,                                                  \
      (*KernelDefBuilder::Create())                                            \
          .TypeConstraint("T", DataTypeImpl::GetTensorType<T>())               \
          .TypeConstraint("TQuery", BuildKernelDefConstraints<T, MLFloat16>()) \
          .TypeConstraint("TValue", BuildKernelDefConstraints<T, MLFloat16>()) \
          .TypeConstraint("TCache", BuildKernelDefConstraints<__VA_ARGS__>())  \
          .TypeConstraint("S", DataTypeImpl::GetTensorType<float>())           \
          .TypeConstraint("M", DataTypeImpl::GetTensorType<int32_t>())         \
          .MayInplace(3, 1)                                                    \
          .MayInplace(4, 2)                                                    \
          .InputMemoryType(OrtMemTypeCPUInput, 10),                            \
      DynamicSparseAttention<T>);

REGISTER_KERNEL_TYPED(float, float, MLFloat16, int8_t)
REGISTER_KERNEL_TYPED(MLFloat16, MLFloat16, int8_t)
REGISTER_KERNEL_TYPED(BFloat16, BFloat16, MLFloat16, int8_t)

#undef REGISTER_KERNEL_TYPED

namespace {

// Enables synchronous device metadata checks for diagnosing malformed standalone inputs.
constexpr const char* kStrictValidation = "ORT_DYNAMIC_SPARSE_ATTENTION_STRICT_VALIDATION";

DynamicSparseAttentionMode ParseAttentionMode(const std::string& value) {
  ORT_ENFORCE(value == "selected_only" || value == "local_plus_selected",
              "DynamicSparseAttention: attention_mode must be selected_only or local_plus_selected.");
  return value == "selected_only" ? DynamicSparseAttentionMode::kSelectedOnly
                                  : DynamicSparseAttentionMode::kLocalPlusSelected;
}

DynamicSparseAttentionKvSource ParseKvSource(const std::string& value) {
  ORT_ENFORCE(value == "main" || value == "auxiliary",
              "DynamicSparseAttention: selected_kv_source must be main or auxiliary.");
  return value == "main" ? DynamicSparseAttentionKvSource::kMain
                         : DynamicSparseAttentionKvSource::kAuxiliary;
}

bool ParseBoolAttribute(const OpKernelInfo& info, const char* name, int64_t default_value) {
  const int64_t value = info.GetAttrOrDefault<int64_t>(name, default_value);
  ORT_ENFORCE(value == 0 || value == 1, "DynamicSparseAttention: ", name, " must be 0 or 1.");
  return value != 0;
}

}  // namespace

template <typename T>
DynamicSparseAttention<T>::DynamicSparseAttention(const OpKernelInfo& info)
    : CudaKernel(info) {
  int64_t num_heads = 0;
  int64_t kv_num_heads = 0;
  ORT_ENFORCE(info.GetAttr("num_heads", &num_heads).IsOK() &&
                  num_heads > 0 && num_heads <= std::numeric_limits<int>::max(),
              "DynamicSparseAttention: num_heads must be a positive int.");
  ORT_ENFORCE(info.GetAttr("kv_num_heads", &kv_num_heads).IsOK() &&
                  kv_num_heads > 0 && kv_num_heads <= std::numeric_limits<int>::max() &&
                  num_heads % kv_num_heads == 0,
              "DynamicSparseAttention: kv_num_heads must be positive and divide num_heads.");
  num_heads_ = static_cast<int>(num_heads);
  kv_num_heads_ = static_cast<int>(kv_num_heads);

  const int64_t is_causal = info.GetAttrOrDefault<int64_t>("is_causal", 1);
  ORT_ENFORCE(is_causal == 1, "DynamicSparseAttention only supports is_causal=1.");

  const int64_t local_window_size = info.GetAttrOrDefault<int64_t>("local_window_size", -1);
  ORT_ENFORCE(local_window_size == -1 ||
                  (local_window_size > 0 && local_window_size <= std::numeric_limits<int>::max()),
              "DynamicSparseAttention: local_window_size must be -1 or a positive int.");
  local_window_size_ = static_cast<int>(local_window_size);

  const int64_t rotary_offset = info.GetAttrOrDefault<int64_t>("rotary_offset", 0);
  ORT_ENFORCE(rotary_offset >= 0 && rotary_offset <= std::numeric_limits<int>::max(),
              "DynamicSparseAttention: rotary_offset must be a nonnegative int.");
  rotary_offset_ = static_cast<int>(rotary_offset);

  scale_ = 0.0f;
  has_scale_ = info.GetAttr("scale", &scale_).IsOK();
  qk_norm_epsilon_ = info.GetAttrOrDefault<float>("qk_norm_epsilon", 1e-6f);
  do_rotary_ = ParseBoolAttribute(info, "do_rotary", 0);
  rotary_interleaved_ = ParseBoolAttribute(info, "rotary_interleaved", 0);
  use_smooth_softmax_ = ParseBoolAttribute(info, "smooth_softmax", 0);
  auxiliary_kv_shared_ = ParseBoolAttribute(info, "auxiliary_kv_shared", 0);
  prefill_kernel_ = ReadCudaSessionSwitch(info, kOrtSessionOptionsCudaDsaPrefillKernel, "ORT_DSA_PREFILL_KERNEL", true);
  // Enable the tensor-core INT8-cache prefill and decode kernels by default on supported architectures (can still be
  // overridden via session options or ORT_DSA_PREFILL_INT8_TC / ORT_DSA_DECODE_INT8_TC).
  prefill_int8_tc_ =
      ReadCudaSessionSwitch(info, kOrtSessionOptionsCudaDsaPrefillInt8Tc, "ORT_DSA_PREFILL_INT8_TC", true);
  decode_int8_tc_ = ReadCudaSessionSwitch(info, kOrtSessionOptionsCudaDsaDecodeInt8Tc, "ORT_DSA_DECODE_INT8_TC", true);
  decode_int8_tc_tiles_per_split_ =
      ReadCudaSessionOption(info, kOrtSessionOptionsCudaDsaDecodeInt8TcTilesPerSplit,
                            "ORT_DSA_DECODE_INT8_TC_TILES_PER_SPLIT", 0, 0, std::numeric_limits<int>::max());
  strict_validation_ = ParseEnvironmentVariableWithDefault<bool>(kStrictValidation, false);
  // ORT_DSA_VALIDATION_SIDE_STREAM=0 keeps the input validation on the op's stream in captured graphs.
  validation_side_stream_ = ParseEnvironmentVariableWithDefault<int>("ORT_DSA_VALIDATION_SIDE_STREAM", 1) != 0;
  attention_mode_ = ParseAttentionMode(
      info.GetAttrOrDefault<std::string>("attention_mode", "selected_only"));
  selected_kv_source_ = ParseKvSource(
      info.GetAttrOrDefault<std::string>("selected_kv_source", "main"));
}

template <typename T>
DynamicSparseAttention<T>::~DynamicSparseAttention() {
  // Errors are ignored: at process exit the CUDA context may already be gone.
  if (validation_lane_.join != nullptr) static_cast<void>(cudaEventDestroy(validation_lane_.join));
  if (validation_lane_.fork != nullptr) static_cast<void>(cudaEventDestroy(validation_lane_.fork));
  if (validation_lane_.side != nullptr) static_cast<void>(cudaStreamDestroy(validation_lane_.side));
}

template <typename T>
typename DynamicSparseAttention<T>::ValidationLane* DynamicSparseAttention<T>::GetValidationLane(
    cudaStream_t stream) const {
  std::lock_guard<std::mutex> lock(validation_lane_mutex_);
  if (validation_lane_ready_) return &validation_lane_;
  if (validation_lane_failed_) return nullptr;
  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &capture_status) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return nullptr;
  }
  // Streams are created outside capture only; a capture before any uncaptured run keeps the validation in line.
  if (capture_status != cudaStreamCaptureStatusNone) return nullptr;
  if (cudaStreamCreateWithFlags(&validation_lane_.side, cudaStreamNonBlocking) != cudaSuccess ||
      cudaEventCreateWithFlags(&validation_lane_.fork, cudaEventDisableTiming) != cudaSuccess ||
      cudaEventCreateWithFlags(&validation_lane_.join, cudaEventDisableTiming) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    validation_lane_failed_ = true;
    return nullptr;
  }
  validation_lane_ready_ = true;
  return &validation_lane_;
}

template <typename T>
Status DynamicSparseAttention<T>::ComputeInternal(OpKernelContext* context) const {
  const Tensor* query = context->Input<Tensor>(0);
  const Tensor* key = context->Input<Tensor>(1);
  const Tensor* value = context->Input<Tensor>(2);
  const Tensor* past_key = context->Input<Tensor>(3);
  const Tensor* past_value = context->Input<Tensor>(4);
  const Tensor* auxiliary_key = context->Input<Tensor>(5);
  const Tensor* auxiliary_value = context->Input<Tensor>(6);
  const Tensor* selected_indices = context->Input<Tensor>(7);
  const Tensor* selected_counts = context->Input<Tensor>(8);
  const Tensor* seqlens_k = context->Input<Tensor>(9);
  const Tensor* total_sequence_length = context->Input<Tensor>(10);
  const Tensor* cos_cache = context->Input<Tensor>(11);
  const Tensor* sin_cache = context->Input<Tensor>(12);
  const Tensor* position_ids = context->Input<Tensor>(13);
  const Tensor* q_norm_weight = context->Input<Tensor>(14);
  const Tensor* k_norm_weight = context->Input<Tensor>(15);
  const Tensor* head_sink = context->Input<Tensor>(16);
  const Tensor* committed_length =
      context->InputCount() > 17 ? context->Input<Tensor>(17) : nullptr;
  const Tensor* key_scale = context->InputCount() > 18 ? context->Input<Tensor>(18) : nullptr;
  const Tensor* value_scale = context->InputCount() > 19 ? context->Input<Tensor>(19) : nullptr;
  const bool quantized_cache = past_key != nullptr && past_key->IsDataType<int8_t>();
  // Without past inputs, the schema infers the present cache type from query.
  const bool fp16_cache = !std::is_same_v<T, MLFloat16> &&
                          (past_key != nullptr ? past_key->IsDataType<MLFloat16>() : query->IsDataType<MLFloat16>());
  const bool query_fp16 = !std::is_same_v<T, MLFloat16> &&
                          query != nullptr && query->IsDataType<MLFloat16>();
  const bool key_fp16 = !std::is_same_v<T, MLFloat16> &&
                        key != nullptr && key->IsDataType<MLFloat16>();
  const bool value_fp16 = !std::is_same_v<T, MLFloat16> &&
                          value != nullptr && value->IsDataType<MLFloat16>();
  ORT_RETURN_IF_NOT((key_scale != nullptr) == (value_scale != nullptr),
                    "DynamicSparseAttention: key_scale and value_scale must be provided together.");
  ORT_RETURN_IF_NOT(quantized_cache == (key_scale != nullptr),
                    "DynamicSparseAttention: INT8 caches require per-channel key_scale and value_scale.");
  ORT_RETURN_IF_NOT((past_key == nullptr || past_key->IsDataType<T>() || quantized_cache || fp16_cache) &&
                        (past_value == nullptr || (quantized_cache ? past_value->IsDataType<int8_t>()
                                                   : fp16_cache    ? past_value->IsDataType<MLFloat16>()
                                                                   : past_value->IsDataType<T>())),
                    "DynamicSparseAttention: cache types must match activations or both be FP16 or INT8.");
  ORT_RETURN_IF_NOT((query->IsDataType<T>() || ((fp16_cache || quantized_cache) && query_fp16)) &&
                        (key == nullptr || key->IsDataType<T>() || ((fp16_cache || quantized_cache) && key_fp16)) &&
                        (value == nullptr || value->IsDataType<T>() || ((fp16_cache || quantized_cache) && value_fp16)),
                    "DynamicSparseAttention: query, key, and value types must match T or FP16/INT8 cache.");

  DynamicSparseAttentionParameters parameters;
  ORT_RETURN_IF_ERROR(dynamic_sparse_attention_helper::CheckInputs(
      query, key, value, past_key, past_value, auxiliary_key, auxiliary_value,
      selected_indices, selected_counts, seqlens_k, total_sequence_length,
      cos_cache, sin_cache, position_ids, q_norm_weight, k_norm_weight, head_sink,
      num_heads_, kv_num_heads_, local_window_size_, rotary_offset_, do_rotary_,
      auxiliary_kv_shared_, attention_mode_, selected_kv_source_, scale_, has_scale_,
      qk_norm_epsilon_, parameters));
  parameters.rotary_interleaved = rotary_interleaved_;
  parameters.use_smooth_softmax = use_smooth_softmax_ || head_sink != nullptr;
  if (quantized_cache) {
    ORT_RETURN_IF_NOT(past_value != nullptr &&
                          key_scale->Shape() == TensorShape({parameters.kv_num_heads * parameters.head_size}) &&
                          value_scale->Shape() == key_scale->Shape(),
                      "DynamicSparseAttention: INT8 cache scales must have shape [kv_num_heads * head_size].");
  }

  ORT_RETURN_IF_NOT(parameters.head_size <= GetDeviceProp().maxThreadsPerBlock,
                    "DynamicSparseAttention: head_size exceeds the CUDA device thread-block limit.");
  ORT_RETURN_IF(committed_length != nullptr &&
                    committed_length->Shape().Size() != 1 &&
                    committed_length->Shape().Size() != parameters.batch_size,
                "DynamicSparseAttention: committed_length must have 1 or batch_size int32 elements.");

  TensorShape output_shape({parameters.batch_size, parameters.sequence_length,
                            parameters.query_hidden_size});
  Tensor* output = context->Output(0, output_shape);
  ORT_RETURN_IF_NOT(output != nullptr, "DynamicSparseAttention: output is required.");

  TensorShape present_shape({parameters.batch_size, parameters.kv_num_heads,
                             parameters.cache_capacity, parameters.head_size});
  Tensor* present_key_output = context->OutputCount() > 1 ? context->Output(1, present_shape) : nullptr;
  Tensor* present_value_output = context->OutputCount() > 2 ? context->Output(2, present_shape) : nullptr;
  Tensor* validation_status_output =
      context->OutputCount() > 3 ? context->Output(3, TensorShape({1})) : nullptr;
  const size_t query_elements = SafeInt<size_t>(parameters.batch_size) *
                                parameters.sequence_length * parameters.query_hidden_size;
  auto prepared_query = GetScratchBuffer<T>(query_elements, GetComputeStream(context));

  const size_t cache_elements = SafeInt<size_t>(parameters.batch_size) *
                                parameters.kv_num_heads * parameters.cache_capacity *
                                parameters.head_size;
  const size_t cache_element_bytes =
      quantized_cache ? 1 : (fp16_cache ? sizeof(MLFloat16) : sizeof(T));
  const size_t cache_bytes = SafeInt<size_t>(cache_elements) * cache_element_bytes;
  IAllocatorUniquePtr<uint8_t> key_cache_scratch;
  IAllocatorUniquePtr<uint8_t> value_cache_scratch;
  void* key_cache = present_key_output == nullptr ? nullptr : present_key_output->MutableDataRaw();
  void* value_cache = present_value_output == nullptr ? nullptr : present_value_output->MutableDataRaw();
  if (key_cache == nullptr) {
    key_cache_scratch = GetScratchBuffer<uint8_t>(cache_bytes, GetComputeStream(context));
    key_cache = key_cache_scratch.get();
  }
  if (value_cache == nullptr) {
    value_cache_scratch = GetScratchBuffer<uint8_t>(cache_bytes, GetComputeStream(context));
    value_cache = value_cache_scratch.get();
  }

  using CudaT = typename OrtToCudaType<T>::type;
  DynamicSparseAttentionData<CudaT> data;
  data.prefill_kernel = prefill_kernel_;
  data.prefill_int8_tc = prefill_int8_tc_;
  data.decode_int8_tc = decode_int8_tc_;
  data.decode_int8_tc_tiles_per_split = decode_int8_tc_tiles_per_split_;
  data.query = reinterpret_cast<const CudaT*>(query->DataRaw());
  data.key = key == nullptr ? nullptr : reinterpret_cast<const CudaT*>(key->DataRaw());
  data.value = value == nullptr ? nullptr : reinterpret_cast<const CudaT*>(value->DataRaw());
  data.past_key = past_key == nullptr ? nullptr : reinterpret_cast<const CudaT*>(past_key->DataRaw());
  data.past_value = past_value == nullptr ? nullptr : reinterpret_cast<const CudaT*>(past_value->DataRaw());
  data.quantized_cache = quantized_cache;
  data.fp16_cache = fp16_cache;
  data.query_fp16 = query_fp16;
  data.key_fp16 = key_fp16;
  data.value_fp16 = value_fp16;
  data.key_scale = key_scale == nullptr ? nullptr : key_scale->Data<float>();
  data.value_scale = value_scale == nullptr ? nullptr : value_scale->Data<float>();
  data.auxiliary_key =
      auxiliary_key == nullptr ? nullptr : reinterpret_cast<const CudaT*>(auxiliary_key->Data<T>());
  data.auxiliary_value = auxiliary_value == nullptr
                             ? data.auxiliary_key
                             : reinterpret_cast<const CudaT*>(auxiliary_value->Data<T>());
  data.selected_indices = selected_indices->Data<int32_t>();
  data.selected_counts = selected_counts->Data<int32_t>();
  data.seqlens_k = seqlens_k->Data<int32_t>();
  data.cos_cache = cos_cache == nullptr ? nullptr : reinterpret_cast<const CudaT*>(cos_cache->Data<T>());
  data.sin_cache = sin_cache == nullptr ? nullptr : reinterpret_cast<const CudaT*>(sin_cache->Data<T>());
  data.position_ids = position_ids == nullptr ? nullptr : position_ids->Data<int64_t>();
  data.q_norm_weight =
      q_norm_weight == nullptr ? nullptr : reinterpret_cast<const CudaT*>(q_norm_weight->Data<T>());
  data.k_norm_weight =
      k_norm_weight == nullptr ? nullptr : reinterpret_cast<const CudaT*>(k_norm_weight->Data<T>());
  data.head_sink = head_sink == nullptr ? nullptr : reinterpret_cast<const CudaT*>(head_sink->Data<T>());
  data.prepared_query = reinterpret_cast<CudaT*>(prepared_query.get());
  data.present_key = reinterpret_cast<CudaT*>(key_cache);
  data.present_value = reinterpret_cast<CudaT*>(value_cache);
  data.output = reinterpret_cast<CudaT*>(output->MutableData<T>());
  // A batch-1 verify window only needs the rows the MoE offload computes (see DynamicSparseAttentionData). The QSA
  // indexer skips the same rows under the same switch, so their selections are never read.
  static const bool use_active_rows = ParseEnvironmentVariableWithDefault<int>("ORT_QSA_ACTIVE_ROWS", 1) != 0;
  if (use_active_rows && parameters.batch_size == 1 && parameters.sequence_length >= 2 &&
      parameters.sequence_length <= 8) {
    data.active_rows = GetMoEPackedDecodeActiveRowsDevicePtr(GetDeviceId(), Stream(context));
  }

  cudaStream_t stream = Stream(context);
  if (strict_validation_) {
    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    CUDA_RETURN_IF_ERROR(cudaStreamIsCapturing(stream, &capture_status));
    ORT_RETURN_IF_NOT(capture_status == cudaStreamCaptureStatusNone,
                      "DynamicSparseAttention strict validation is not supported during CUDA graph capture.");
  }

  IAllocatorUniquePtr<int32_t> validation_error_scratch;
  int32_t* validation_error = nullptr;
  if (validation_status_output != nullptr) {
    validation_error = validation_status_output->MutableData<int32_t>();
  } else if (strict_validation_) {
    validation_error_scratch = GetScratchBuffer<int32_t>(1, GetComputeStream(context));
    validation_error = validation_error_scratch.get();
  }
  // Nothing in this op reads the validation status: it is an output (aggregated over the layers and checked when
  // the speculative prefix is committed). So in captured graphs, which replay every decode step, its two kernels run
  // on a side stream next to the attention and join this stream before the op ends. The workspace stays allocated
  // until then.
  IAllocatorUniquePtr<uint32_t> validation_workspace;
  ValidationLane* validation_lane = nullptr;
  struct LaneJoin {
    cudaStream_t stream;
    ValidationLane* lane = nullptr;
    ~LaneJoin() {
      if (lane != nullptr) {
        static_cast<void>(cudaEventRecord(lane->join, lane->side));
        static_cast<void>(cudaStreamWaitEvent(stream, lane->join, 0));
      }
    }
  } lane_join{stream};
  if (validation_error != nullptr) {
    const size_t validation_workspace_elements =
        GetDynamicSparseAttentionValidationWorkspaceSize(
            parameters, GetDeviceProp().sharedMemPerBlock);
    validation_workspace = GetScratchBuffer<uint32_t>(validation_workspace_elements, GetComputeStream(context));
    const int committed_length_stride =
        (committed_length != nullptr && committed_length->Shape().Size() == parameters.batch_size &&
         parameters.batch_size > 1)
            ? 1
            : 0;
    cudaStream_t validation_stream = stream;
    if (validation_side_stream_ && !strict_validation_) {
      validation_lane = GetValidationLane(stream);
      cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
      CUDA_RETURN_IF_ERROR(cudaStreamIsCapturing(stream, &capture_status));
      if (validation_lane != nullptr && capture_status == cudaStreamCaptureStatusActive) {
        CUDA_RETURN_IF_ERROR(cudaEventRecord(validation_lane->fork, stream));
        CUDA_RETURN_IF_ERROR(cudaStreamWaitEvent(validation_lane->side, validation_lane->fork, 0));
        lane_join.lane = validation_lane;
        validation_stream = validation_lane->side;
      }
    }
    ORT_RETURN_IF_ERROR(ValidateDynamicSparseAttentionOnDevice(
        validation_stream, data.selected_indices, data.selected_counts, data.seqlens_k,
        data.position_ids, parameters, validation_error, validation_workspace.get(),
        GetDeviceProp().sharedMemPerBlock, strict_validation_, data.key_scale, data.value_scale,
        committed_length == nullptr ? nullptr : committed_length->Data<int32_t>(),
        committed_length_stride, data.active_rows));
  }

  const size_t attention_workspace_elements =
      GetDynamicSparseAttentionWorkspaceSize(
          parameters, sizeof(CudaT), GetDeviceProp().sharedMemPerBlock, quantized_cache, fp16_cache);
  auto attention_workspace =
      GetScratchBuffer<float>(attention_workspace_elements, GetComputeStream(context));
  data.attention_workspace = attention_workspace.get();

  const bool initialize_key_cache = data.past_key != data.present_key;
  const bool initialize_value_cache = data.past_value != data.present_value;
  return LaunchDynamicSparseAttention<CudaT>(
      stream, parameters, data, initialize_key_cache, initialize_value_cache, GetDeviceProp());
}

template class DynamicSparseAttention<float>;
template class DynamicSparseAttention<MLFloat16>;
template class DynamicSparseAttention<BFloat16>;

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
