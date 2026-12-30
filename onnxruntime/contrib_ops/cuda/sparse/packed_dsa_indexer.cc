// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/sparse/packed_dsa_indexer.h"

#include <algorithm>
#include <limits>

#include "contrib_ops/cuda/sparse/packed_dsa_indexer_impl.h"
#include "core/platform/env_var_utils.h"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_type_conversion.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

using namespace onnxruntime::cuda;

#define REGISTER_DSA_INDEXER(T)                                        \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                       \
      PackedDsaIndexer, kMSDomain, 1, T, kCudaExecutionProvider,       \
      (*KernelDefBuilder::Create())                                    \
          .TypeConstraint("T", DataTypeImpl::GetTensorType<T>())       \
          .TypeConstraint("M", DataTypeImpl::GetTensorType<int32_t>()) \
          .InputMemoryType(OrtMemTypeCPUInput, 8)                      \
          .MayInplace(5, 2)                                            \
          .MayInplace(6, 3)                                            \
          .MayInplace(7, 4),                                           \
      PackedDsaIndexer<T>);

REGISTER_DSA_INDEXER(MLFloat16)
REGISTER_DSA_INDEXER(BFloat16)
#undef REGISTER_DSA_INDEXER

#define REGISTER_FP8_ROUND_TRIP(T)                                \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                  \
      Fp8BlockRoundTrip, kMSDomain, 1, T, kCudaExecutionProvider, \
      (*KernelDefBuilder::Create())                               \
          .TypeConstraint("T", DataTypeImpl::GetTensorType<T>())  \
          .MayInplace(0, 0),                                      \
      Fp8BlockRoundTrip<T>);

REGISTER_FP8_ROUND_TRIP(float)
REGISTER_FP8_ROUND_TRIP(MLFloat16)
REGISTER_FP8_ROUND_TRIP(BFloat16)
#undef REGISTER_FP8_ROUND_TRIP

template <typename T>
PackedDsaIndexer<T>::PackedDsaIndexer(const OpKernelInfo& info) : CudaKernel(info) {
  int64_t topk = 0;
  ORT_ENFORCE(info.GetAttr<int64_t>("index_topk", &topk).IsOK() && topk > 0 &&
                  topk <= std::numeric_limits<int>::max(),
              "PackedDsaIndexer: index_topk must be a positive int32.");
  index_topk_ = static_cast<int>(topk);
  ORT_ENFORCE(info.GetAttr<int64_t>("state_capacity", &state_capacity_).IsOK() && state_capacity_ > 0 &&
                  state_capacity_ <= std::numeric_limits<int>::max(),
              "PackedDsaIndexer: state_capacity must be a positive int32.");
  fp8_round_ = info.GetAttrOrDefault<int64_t>("fp8_round", 0) != 0;
  scale_ = info.GetAttrOrDefault<float>("scale", 1.0f);
  const int64_t capture = info.GetAttrOrDefault<int64_t>("state_update_capacity", 0);
  ORT_ENFORCE(capture >= 0 && capture <= 64, "PackedDsaIndexer: state_update_capacity must be in [0, 64].");
  state_update_capacity_ = static_cast<int>(capture);
  query_chunk_ = std::max(1, ParseEnvironmentVariableWithDefault<int>("ORT_DSA_INDEXER_QUERY_CHUNK", 64));
}

template <typename T>
Status PackedDsaIndexer<T>::ComputeInternal(OpKernelContext* context) const {
  using CudaT = typename OrtToCudaType<T>::type;
  const Tensor* query = context->Input<Tensor>(0);
  const Tensor* key = context->Input<Tensor>(1);
  const Tensor* head_weights = context->Input<Tensor>(2);
  const Tensor* cu = context->Input<Tensor>(3);
  const Tensor* past = context->Input<Tensor>(4);
  const Tensor* key_state = context->Input<Tensor>(5);
  const Tensor* kv_buffer = context->Input<Tensor>(6);
  const Tensor* state_lengths = context->Input<Tensor>(7);
  // Input 8 (attention_metadata) is accepted for interface compatibility only; see score_stride below.
  const Tensor* capture_count = context->Input<Tensor>(9);

  const auto& q_dims = query->Shape().GetDims();
  const auto& k_dims = key->Shape().GetDims();
  const auto& w_dims = head_weights->Shape().GetDims();
  const auto& s_dims = key_state->Shape().GetDims();
  ORT_RETURN_IF_NOT(q_dims.size() == 2 && k_dims.size() == 2 && w_dims.size() == 2 && s_dims.size() == 3,
                    "PackedDsaIndexer: query/key/head_weights must be rank 2 and past_key_state rank 3.");
  const int64_t total_tokens = q_dims[0];
  const int64_t head_size = k_dims[1];
  const int64_t num_heads = w_dims[1];
  ORT_RETURN_IF_NOT(k_dims[0] == total_tokens && w_dims[0] == total_tokens,
                    "PackedDsaIndexer: query, key and head_weights must have the same number of rows.");
  ORT_RETURN_IF_NOT(head_size == 128, "PackedDsaIndexer: head_size must be 128.");
  ORT_RETURN_IF_NOT(num_heads == 1 || num_heads == 2 || num_heads == 4 || num_heads == 8,
                    "PackedDsaIndexer: num_heads must be 1, 2, 4 or 8.");
  ORT_RETURN_IF_NOT(q_dims[1] == num_heads * head_size, "PackedDsaIndexer: query width must be num_heads * head_size.");
  const int64_t batch_size = cu->Shape().Size() - 1;
  ORT_RETURN_IF_NOT(batch_size >= 1 && past->Shape().Size() == batch_size,
                    "PackedDsaIndexer: past_sequence_lengths must have batch_size entries.");
  ORT_RETURN_IF_NOT(s_dims[0] == batch_size && s_dims[1] == state_capacity_ && s_dims[2] == head_size,
                    "PackedDsaIndexer: past_key_state must have shape (batch_size, state_capacity, head_size).");
  if (state_lengths != nullptr) {
    ORT_RETURN_IF_NOT(state_lengths->Shape().Size() == 2 * batch_size,
                      "PackedDsaIndexer: past_state_lengths must have shape (batch_size, 2).");
  }

  Tensor* selected = context->Output(0, {total_tokens, index_topk_});
  Tensor* counts = context->Output(1, {total_tokens});
  Tensor* present_key_state = context->Output(2, key_state->Shape());
  Tensor* present_kv_buffer = kv_buffer != nullptr ? context->Output(3, kv_buffer->Shape()) : nullptr;
  Tensor* present_lengths = context->Output(4, {batch_size, 2});
  Tensor* state_update = nullptr;
  if (state_update_capacity_ > 0) {
    ORT_RETURN_IF_NOT(capture_count != nullptr && capture_count->Shape().Size() == batch_size,
                      "PackedDsaIndexer: capture_count (batch_size) is required when state_update_capacity > 0.");
    state_update = context->Output(5, {batch_size, static_cast<int64_t>(state_update_capacity_), head_size});
  } else {
    ORT_RETURN_IF_NOT(capture_count == nullptr, "PackedDsaIndexer: capture_count requires state_update_capacity > 0.");
  }

  cudaStream_t stream = Stream(context);
  if (present_key_state->MutableDataRaw() != key_state->DataRaw()) {
    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(present_key_state->MutableDataRaw(), key_state->DataRaw(),
                                         key_state->SizeInBytes(), cudaMemcpyDeviceToDevice, stream));
  }
  if (present_kv_buffer != nullptr && present_kv_buffer->MutableDataRaw() != kv_buffer->DataRaw()) {
    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(present_kv_buffer->MutableDataRaw(), kv_buffer->DataRaw(),
                                         kv_buffer->SizeInBytes(), cudaMemcpyDeviceToDevice, stream));
  }

  // The device-computed visible key count can reach state_capacity regardless of the host-side attention_metadata
  // bound, so the score rows are always sized for the full capacity.
  const int64_t score_stride = state_capacity_;

  PackedDsaIndexerParams params;
  params.total_tokens = static_cast<int>(total_tokens);
  params.batch_size = static_cast<int>(batch_size);
  params.num_heads = static_cast<int>(num_heads);
  params.head_size = static_cast<int>(head_size);
  params.state_capacity = state_capacity_;
  params.index_topk = index_topk_;
  params.score_stride = static_cast<int>(std::max<int64_t>(score_stride, 1));
  params.query_chunk = static_cast<int>(std::min<int64_t>(query_chunk_, std::max<int64_t>(total_tokens, 1)));
  // Bound the full-capacity score scratch (16M floats) by processing fewer queries per chunk for long states.
  constexpr int64_t kMaxScoreFloats = int64_t{16} << 20;
  params.query_chunk = static_cast<int>(
      std::max<int64_t>(1, std::min<int64_t>(params.query_chunk, kMaxScoreFloats / params.score_stride)));
  params.fp8_round = fp8_round_;
  params.scale = scale_;
  params.sm_major = GetDeviceProp().major;

  auto query_scratch = GetScratchBuffer<CudaT>(static_cast<size_t>(total_tokens * num_heads * head_size),
                                               GetComputeStream(context));
  auto position_scratch = GetScratchBuffer<int32_t>(static_cast<size_t>(2 * total_tokens), GetComputeStream(context));
  // Scores are only needed when some query can see more than index_topk keys.
  const bool needs_scores = score_stride > index_topk_;
  auto score_scratch =
      GetScratchBuffer<float>(needs_scores ? PackedDsaIndexerScoreFloats(params) : 0, GetComputeStream(context));

  ORT_RETURN_IF_ERROR(LaunchPackedDsaIndexer<CudaT>(
      stream, params, reinterpret_cast<const CudaT*>(query->Data<T>()),
      reinterpret_cast<const CudaT*>(key->Data<T>()), reinterpret_cast<const CudaT*>(head_weights->Data<T>()),
      cu->Data<int32_t>(), past->Data<int32_t>(), reinterpret_cast<CudaT*>(present_key_state->MutableData<T>()),
      present_lengths != nullptr ? present_lengths->MutableData<int32_t>() : nullptr,
      selected->MutableData<int32_t>(), counts->MutableData<int32_t>(), query_scratch.get(), position_scratch.get(),
      score_scratch.get()));
  if (state_update == nullptr) return Status::OK();
  return LaunchDsaCaptureKeys<CudaT>(stream, params, cu->Data<int32_t>(), past->Data<int32_t>(),
                                     capture_count->Data<int32_t>(),
                                     reinterpret_cast<const CudaT*>(present_key_state->Data<T>()),
                                     state_update_capacity_, reinterpret_cast<CudaT*>(state_update->MutableData<T>()));
}

template <typename T>
Fp8BlockRoundTrip<T>::Fp8BlockRoundTrip(const OpKernelInfo& info) : CudaKernel(info) {
  const int64_t block_size = info.GetAttrOrDefault<int64_t>("block_size", 128);
  ORT_ENFORCE(block_size > 0 && block_size % 32 == 0 && block_size <= 4096,
              "Fp8BlockRoundTrip: block_size must be a positive multiple of 32 up to 4096.");
  block_size_ = static_cast<int>(block_size);
}

template <typename T>
Status Fp8BlockRoundTrip<T>::ComputeInternal(OpKernelContext* context) const {
  using CudaT = typename OrtToCudaType<T>::type;
  const Tensor* input = context->Input<Tensor>(0);
  const auto& shape = input->Shape();
  ORT_RETURN_IF_NOT(shape.NumDimensions() >= 1 && shape[shape.NumDimensions() - 1] % block_size_ == 0,
                    "Fp8BlockRoundTrip: the last dimension must be divisible by block_size.");
  Tensor* output = context->Output(0, shape);
  return LaunchFp8BlockRoundTrip<CudaT>(Stream(context), reinterpret_cast<const CudaT*>(input->Data<T>()),
                                        reinterpret_cast<CudaT*>(output->MutableData<T>()),
                                        shape.Size() / block_size_, block_size_);
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
