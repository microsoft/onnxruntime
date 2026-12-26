// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/bert/cudnn_fmha/cudnn_flash_attention.h"
#include <cstring>
#include <memory>
#include <vector>
#include <unordered_map>
#include <cudnn.h>
#include "core/common/safeint.h"

#if CUDNN_MAJOR < 9
namespace onnxruntime::cudnn_sdpa {

bool is_stable() {
  return false;
}

bool is_supported(const cudaDeviceProp& /*dprops*/,
                  int /*num_heads_q*/,
                  int /*num_heads_kv*/,
                  int /*head_size_qk*/,
                  int /*head_size_v*/,
                  int /*sequence_length_q*/,
                  int /*sequence_length_kv*/,
                  bool /*is_causal*/) {
  return false;
}

void run(
    void* /*output*/,
    void* /*q*/,
    void* /*k*/,
    void* /*v*/,
    void* /*bias*/,
    int* /*mask_sequence_lengths_q*/,
    int* /*mask_sequence_lengths_kv*/,
    int /*batch_size*/,
    int /*num_heads_q*/,
    int /*num_heads_kv*/,
    int /*head_size_qk*/,
    int /*head_size_v*/,
    int /*sequence_length_q*/,
    int /*sequence_length_kv*/,
    float /*scale*/,
    bool /*is_causal*/,
    bool /*is_bf16*/,
    bool /*broadcast_attn_bias_dim_0*/,
    bool /*broadcast_attn_bias_dim_1*/,
    int /*sliding_window*/,
    AttentionQkvFormat /*qkv_format*/,
    cudnnHandle_t /*handle*/,
    Stream* /*stream*/,
    AllocatorPtr /*allocator*/,
    const std::function<IAllocatorUniquePtr<void>(size_t)>& /*scratch_allocator*/) {
  ORT_THROW("OnnxRuntime was not compiled with cuDNN Flash Attention.");
}

bool has_cached_graph(int /*batch_size*/,
                      int /*num_heads_q*/,
                      int /*num_heads_kv*/,
                      int /*head_size_qk*/,
                      int /*head_size_v*/,
                      int /*sequence_length_q*/,
                      int /*sequence_length_kv*/,
                      float /*scale*/,
                      bool /*is_causal*/,
                      bool /*is_bf16*/,
                      bool /*has_attn_bias*/,
                      bool /*broadcast_attn_bias_dim_0*/,
                      bool /*broadcast_attn_bias_dim_1*/,
                      bool /*has_padding_mask*/,
                      int /*sliding_window*/,
                      AttentionQkvFormat /*qkv_format*/,
                      cudnnHandle_t /*handle*/) {
  return false;
}

bool is_supported_paged(const cudaDeviceProp& /*dprops*/,
                        int /*num_heads_q*/,
                        int /*num_heads_kv*/,
                        int /*head_size_qk*/,
                        int /*head_size_v*/,
                        int /*sequence_length_q*/,
                        int /*block_size*/) {
  return false;
}

bool is_supported_prefill(const cudaDeviceProp& /*dprops*/, int /*num_heads_q*/, int /*num_heads_kv*/,
                          int /*head_size*/) {
  return false;
}

bool supports_prefill_host_lengths() {
  return false;
}

bool try_build_prefill_graph(const PrefillParams& /*params*/, cudnnHandle_t /*handle*/, cudaStream_t /*stream*/) {
  return false;
}

void run_prefill(const PrefillParams& /*params*/, void* /*output*/, const void* /*q*/, const void* /*k*/,
                 const void* /*v*/, const int* /*seq_lens*/, int /*host_s_q*/, int /*host_s_kv*/,
                 cudnnHandle_t /*handle*/, Stream* /*stream*/, AllocatorPtr /*allocator*/) {
  ORT_THROW("OnnxRuntime was not compiled with cuDNN Flash Attention.");
}

bool try_build_paged_graph(
    int /*batch_size*/,
    int /*num_heads_q*/,
    int /*num_heads_kv*/,
    int /*head_size_qk*/,
    int /*head_size_v*/,
    int /*cache_num_blocks*/,
    int /*block_size*/,
    int /*max_num_blocks_per_seq*/,
    float /*scale*/,
    bool /*is_bf16*/,
    cudnnHandle_t /*handle*/,
    Stream* /*stream*/) {
  return false;
}

bool run_paged(
    void* /*output*/,
    void* /*q*/,
    void* /*k_cache*/,
    void* /*v_cache*/,
    int* /*block_table*/,
    int* /*mask_sequence_lengths_kv*/,
    int /*batch_size*/,
    int /*num_heads_q*/,
    int /*num_heads_kv*/,
    int /*head_size_qk*/,
    int /*head_size_v*/,
    int /*cache_num_blocks*/,
    int /*block_size*/,
    int /*max_num_blocks_per_seq*/,
    float /*scale*/,
    bool /*is_bf16*/,
    cudnnHandle_t /*handle*/,
    Stream* /*stream*/,
    AllocatorPtr /*allocator*/,
    bool* cache_hit) {
  *cache_hit = false;
  return false;
}

}  // namespace onnxruntime::cudnn_sdpa

#else  // CUDNN_MAJOR >= 9

#include <cudnn_frontend.h>
#include "core/providers/cuda/shared_inc/cudnn_fe_call.h"
#include "core/providers/cuda/shared_inc/cuda_utils.h"
#include "core/providers/cuda/cuda_stream_handle.h"
#include "contrib_ops/cuda/llm/common/cuda_runtime_utils.h"

namespace onnxruntime::cudnn_sdpa {

bool is_stable() {
  // FP16/BF16 Flash Attention support in CUDNN backend:
  // version 8903 (8.9.3):
  //    Padding mask and causal mask
  //    Additive bias
  //    Multi-query attention (h_kv=1)
  //    Both self attention and cross attention
  //    (padded) variable sequence length
  //    Head dimensions 64 or 128
  // version 8903 (8.9.4):
  //    Alibi mask;
  // version 8907 (8.9.7):
  //    Grouped Query Attention
  // version 90100 (9.1.0):
  //    Head dimensions 256
  // version 90101 (9.1.1)
  //    Sliding window attention
  // version 90300 (9.3.0)
  //    Bug fixes; Variable sequence length supports zero-sequence-length values
  // version 90600 (9.6.0)
  //    Bottom-right causal mask no longer requires sequence lengths to be multiples of 64
  // For more information, please refer to cuDNN release notes, and the following links:
  //    https://docs.nvidia.com/deeplearning/cudnn/latest/developer/graph-api.html#fused-flash-attention-fprop
  //    https://github.com/NVIDIA/cudnn-frontend/blob/v1.24.0/docs/operations/Attention.md

  // For cuDNN version < 9.3, we will disable it by default.
  const size_t version = cudnnGetVersion();

  // cuDNN 9.10.0 and 9.10.1 have known bugs in the FP16/BF16 SDPA forward kernels, so skip them.
  if (version == 91000 || version == 91001) {
    return false;
  }

  return version >= 90300;
}

namespace fe = cudnn_frontend;

bool is_supported(const cudaDeviceProp& dprops,
                  int num_heads_q,
                  int num_heads_kv,
                  int head_size_qk,
                  int head_size_v,
                  int sequence_length_q,
                  int sequence_length_kv,
                  bool is_causal) {
  if (dprops.major < 8 ||
      (head_size_qk % 8 != 0) || (head_size_qk > 256) ||
      (head_size_v % 8 != 0) || (head_size_v > 256) ||
      (num_heads_kv == 0) || (num_heads_q % num_heads_kv != 0)) {
    return false;
  }

  // For a single query token (s_q == 1, e.g. decode) causal masking is a no-op: the token attends to
  // every key up to its own position, which the padding / kv sequence length already bounds. cuDNN is
  // therefore called without a causal mask in that case (see run()), so the causal-specific support
  // restrictions below do not apply.
  if (is_causal && sequence_length_q > 1) {
    // cuDNN expresses causal masking through diagonal alignment (cudnn_frontend >= 1.24):
    //   * s_q == s_kv : top-left aligned mask (standard self-attention causal, e.g. prefill).
    //   * s_q  < s_kv : bottom-right aligned mask (decode / cross attention with past KV).
    //   * s_q  > s_kv : not supported by cuDNN bottom-right causal masking.
    if (sequence_length_q > sequence_length_kv) {
      return false;
    }

    // Bottom-right causal masking requires s_q and s_kv to be multiples of 64 on cuDNN < 9.6.0.
    // Top-left causal masking (s_q == s_kv) has no such restriction.
    if (sequence_length_q != sequence_length_kv &&
        cudnnGetVersion() < 90600 &&
        (sequence_length_q % 64 != 0 || sequence_length_kv % 64 != 0)) {
      return false;
    }
  }

  return true;
}

// A helper function to set stride for q, k, v or output tensor.
// Strides are calculated based on logical tensor layout BNSH (batch_size, num_heads, sequence_length, head_size).
// The physical tensor layout could be either BSNH (is_bsnh=True) or BNSH (is_bsnh=False).
inline void set_stride(std::vector<int64_t>& stride,
                       int64_t num_heads,
                       int64_t sequence_length,
                       int64_t head_size,
                       bool is_bsnh) {
  stride = {num_heads * sequence_length * head_size,              // stride for batch.
            is_bsnh ? head_size : (head_size * sequence_length),  // stride for head.
            is_bsnh ? (num_heads * head_size) : head_size,        // stride for sequence.
            1};                                                   // stride for hidden dim of head, shall always be 1.
}

// It is used as a key for hash table to store cached graphs.
// It contains all parameters used in builing graph. Do not include data pointers that only needed in graph execution.
struct GraphParams {
  int batch_size;
  int num_heads_q;
  int num_heads_kv;
  int head_size_qk;
  int head_size_v;
  int sequence_length_q;
  int sequence_length_kv;
  float scale;
  bool is_causal;
  bool is_bf16;  // True if bfloat16, otherwise float16
  AttentionQkvFormat qkv_format;
  cudnnHandle_t handle;
  bool has_bias;
  bool broadcast_bias_dim_0;
  bool broadcast_bias_dim_1;
  bool has_padding_mask_q;
  bool has_padding_mask_kv;
  // Align the causal mask to the bottom-right of the (masked) sequence lengths even when the declared lengths agree.
  bool bottom_right;
  // The sequence lengths are capacities; each execution supplies the actual shapes (cuDNN override shapes).
  bool override_shapes;
  int sliding_window;

  bool operator==(const GraphParams& rhs) const {
    return batch_size == rhs.batch_size &&
           num_heads_q == rhs.num_heads_q &&
           num_heads_kv == rhs.num_heads_kv &&
           head_size_qk == rhs.head_size_qk &&
           head_size_v == rhs.head_size_v &&
           sequence_length_q == rhs.sequence_length_q &&
           sequence_length_kv == rhs.sequence_length_kv &&
           scale == rhs.scale &&
           is_causal == rhs.is_causal &&
           is_bf16 == rhs.is_bf16 &&
           qkv_format == rhs.qkv_format &&
           handle == rhs.handle &&
           has_bias == rhs.has_bias &&
           broadcast_bias_dim_0 == rhs.broadcast_bias_dim_0 &&
           broadcast_bias_dim_1 == rhs.broadcast_bias_dim_1 &&
           has_padding_mask_q == rhs.has_padding_mask_q &&
           has_padding_mask_kv == rhs.has_padding_mask_kv &&
           bottom_right == rhs.bottom_right &&
           override_shapes == rhs.override_shapes &&
           sliding_window == rhs.sliding_window;
  }
};

#define Q_UID 1
#define K_UID 2
#define V_UID 3
#define O_UID 4
#define BIAS_UID 5
#define SEQ_LEN_Q_UID 6
#define SEQ_LEN_KV_UID 7

std::shared_ptr<fe::graph::Graph> build_graph(GraphParams& params, bool throw_on_failure = true) {
  int batch_size = params.batch_size;
  int num_heads_q = params.num_heads_q;
  int num_heads_kv = params.num_heads_kv;
  int head_size_qk = params.head_size_qk;
  int head_size_v = params.head_size_v;
  int sequence_length_q = params.sequence_length_q;
  int sequence_length_kv = params.sequence_length_kv;
  float scale = params.scale;
  bool is_causal = params.is_causal;
  bool is_bf16 = params.is_bf16;
  AttentionQkvFormat qkv_format = params.qkv_format;
  cudnnHandle_t handle = params.handle;

  assert(qkv_format == contrib::AttentionQkvFormat::Q_K_V_BSNH ||
         qkv_format == contrib::AttentionQkvFormat::Q_K_V_BSNH_BNSH_BNSH ||
         qkv_format == contrib::AttentionQkvFormat::Q_K_V_BNSH);

  auto mha_graph = std::make_shared<fe::graph::Graph>();
  mha_graph->set_io_data_type(is_bf16 ? fe::DataType_t::BFLOAT16 : fe::DataType_t::HALF)
      .set_intermediate_data_type(fe::DataType_t::FLOAT)
      .set_compute_data_type(fe::DataType_t::FLOAT);
  if (params.override_shapes) {
    mha_graph->set_override_shape_enabled(true);
  }

  bool is_q_bsnh = (qkv_format == contrib::AttentionQkvFormat::Q_K_V_BSNH ||
                    qkv_format == contrib::AttentionQkvFormat::Q_K_V_BSNH_BNSH_BNSH);
  bool is_kv_bsnh = qkv_format == contrib::AttentionQkvFormat::Q_K_V_BSNH;

  std::vector<int64_t> stride;
  set_stride(stride, num_heads_q, sequence_length_q, head_size_qk, is_q_bsnh);

  auto Q = mha_graph->tensor(fe::graph::Tensor_attributes()
                                 .set_name("Q")
                                 .set_uid(Q_UID)
                                 .set_dim({batch_size, num_heads_q, sequence_length_q, head_size_qk})  // logical layout
                                 .set_stride(stride));

  set_stride(stride, num_heads_kv, sequence_length_kv, head_size_qk, is_kv_bsnh);
  auto K = mha_graph->tensor(fe::graph::Tensor_attributes()
                                 .set_name("K")
                                 .set_uid(K_UID)
                                 .set_dim({batch_size, num_heads_kv, sequence_length_kv, head_size_qk})
                                 .set_stride(stride));

  set_stride(stride, num_heads_kv, sequence_length_kv, head_size_v, is_kv_bsnh);
  auto V = mha_graph->tensor(fe::graph::Tensor_attributes()
                                 .set_name("V")
                                 .set_uid(V_UID)
                                 .set_dim({batch_size, num_heads_kv, sequence_length_kv, head_size_v})
                                 .set_stride(stride));

  auto attributes = fe::graph::SDPA_attributes()
                        .set_name("SDPA")
                        .set_generate_stats(false)
                        .set_attn_scale(scale);

  if (is_causal) {
    // Use diagonal-alignment based causal masking (cudnn_frontend >= 1.24). A right bound of 0 keeps
    // only the lower-triangular region. Standard self-attention (s_q == s_kv) is top-left aligned;
    // decode / cross attention (s_q < s_kv) is bottom-right aligned so the query rows line up with the
    // most recent keys.
    attributes.set_diagonal_alignment(params.bottom_right || sequence_length_q != sequence_length_kv
                                          ? fe::DiagonalAlignment_t::BOTTOM_RIGHT
                                          : fe::DiagonalAlignment_t::TOP_LEFT)
        .set_diagonal_band_right_bound(0);
  }

  if (params.sliding_window > 0) {
    // Sliding window length maps to the left bound of the attention diagonal band.
    attributes.set_diagonal_band_left_bound(params.sliding_window);
  }

  if (params.has_bias) {
    std::vector<int64_t> bias_shape = {params.broadcast_bias_dim_0 ? 1 : batch_size,
                                       params.broadcast_bias_dim_1 ? 1 : num_heads_q,
                                       sequence_length_q,
                                       sequence_length_kv};
    stride = {bias_shape[1] * bias_shape[2] * bias_shape[3], bias_shape[2] * bias_shape[3], bias_shape[3], 1};
    auto bias = mha_graph->tensor(fe::graph::Tensor_attributes()
                                      .set_name("bias")
                                      .set_uid(BIAS_UID)
                                      .set_dim(bias_shape)
                                      .set_stride(stride));
    attributes.set_bias(bias);
  }

  if (params.has_padding_mask_q || params.has_padding_mask_kv) {
    attributes.set_padding_mask(true);

    if (params.has_padding_mask_q) {
      auto seq_q = mha_graph->tensor(fe::graph::Tensor_attributes()
                                         .set_name("seq_q")
                                         .set_uid(SEQ_LEN_Q_UID)
                                         .set_dim({batch_size, 1, 1, 1})
                                         .set_stride({1, 1, 1, 1})
                                         .set_data_type(fe::DataType_t::INT32));
      attributes.set_seq_len_q(seq_q);
    }

    if (params.has_padding_mask_kv) {
      auto seq_kv = mha_graph->tensor(fe::graph::Tensor_attributes()
                                          .set_name("seq_kv")
                                          .set_uid(SEQ_LEN_KV_UID)
                                          .set_dim({batch_size, 1, 1, 1})
                                          .set_stride({1, 1, 1, 1})
                                          .set_data_type(fe::DataType_t::INT32));
      attributes.set_seq_len_kv(seq_kv);
    }
  }

  auto [O, Stats] = mha_graph->sdpa(Q, K, V, attributes);

  constexpr bool is_output_bsnh = true;
  set_stride(stride, num_heads_q, sequence_length_q, head_size_v, is_output_bsnh);

  O->set_output(true)
      .set_dim({batch_size, num_heads_q, sequence_length_q, head_size_v})
      .set_stride(stride)
      .set_uid(O_UID);

  if (!mha_graph->build(handle, {fe::HeurMode_t::A}).is_good()) {
    if (!throw_on_failure) {
      return nullptr;
    }
    ORT_THROW("Failed to build cuDNN graph for Flash Attention:", *mha_graph, "cudnn version:", cudnnGetVersion());
  }

  return mha_graph;
}

// Compute hash based on content in memory byte by byte. This can be moved to a common header file if needed.
template <typename T>
struct BytesHash {
  // Verify that Params is good to hash byte by byte.
  static_assert(std::is_standard_layout_v<T>, "Params is not standard layout");

  size_t operator()(const T& params) const {
    auto ptr = reinterpret_cast<const uint8_t*>(&params);
    // Fowler–Noll–Vo hash function
    uint32_t value = 0x811C9DC5;
    constexpr size_t bytes = sizeof(T);
    for (size_t i = 0; i < bytes; ++i) {
      value ^= ptr[i];
      value *= 0x01000193;
    }
    return static_cast<size_t>(value);
  }
};

// Use thread local caches because cuDNN execution plans are not guaranteed to be thread safe.
// TODO(tianleiwu): since the key includes sequence lengths, we may want to limit the cache size.
thread_local std::unordered_map<GraphParams, std::shared_ptr<fe::graph::Graph>, BytesHash<GraphParams> > mha_graph_cache;

// Fills the run() cache key. BytesHash hashes raw bytes, so padding is zeroed first; otherwise indeterminate padding
// makes equal keys miss. run() synthesizes a missing sequence-length side, so the padding mask covers both Q and KV
// or neither.
static void FillGraphParams(GraphParams& params,
                            int batch_size,
                            int num_heads_q,
                            int num_heads_kv,
                            int head_size_qk,
                            int head_size_v,
                            int sequence_length_q,
                            int sequence_length_kv,
                            float scale,
                            bool is_causal,
                            bool is_bf16,
                            bool has_bias,
                            bool broadcast_attn_bias_dim_0,
                            bool broadcast_attn_bias_dim_1,
                            bool has_padding_mask,
                            int sliding_window,
                            AttentionQkvFormat qkv_format,
                            cudnnHandle_t handle) {
  std::memset(&params, 0, sizeof(params));
  params.batch_size = batch_size;
  params.num_heads_q = num_heads_q;
  params.num_heads_kv = num_heads_kv;
  params.head_size_qk = head_size_qk;
  params.head_size_v = head_size_v;
  params.sequence_length_q = sequence_length_q;
  params.sequence_length_kv = sequence_length_kv;
  params.scale = scale;
  // A single query token (s_q == 1, e.g. decode) attends to all keys up to its own position, so causal
  // masking is a no-op and the padding / kv sequence length bounds the valid keys. Dropping the causal
  // mask here also avoids a cuDNN limitation where decode-only graphs (s_q == 1) with a causal
  // right-bound fail to build on cuDNN backend versions <= 9.9.0.
  params.is_causal = is_causal && (sequence_length_q > 1);
  params.is_bf16 = is_bf16;
  params.qkv_format = qkv_format;
  params.handle = handle;
  params.has_bias = has_bias;
  params.broadcast_bias_dim_0 = broadcast_attn_bias_dim_0;
  params.broadcast_bias_dim_1 = broadcast_attn_bias_dim_1;
  params.has_padding_mask_q = has_padding_mask;
  params.has_padding_mask_kv = has_padding_mask;
  params.sliding_window = sliding_window;
}

bool has_cached_graph(
    int batch_size,
    int num_heads_q,
    int num_heads_kv,
    int head_size_qk,
    int head_size_v,
    int sequence_length_q,
    int sequence_length_kv,
    float scale,
    bool is_causal,
    bool is_bf16,
    bool has_attn_bias,
    bool broadcast_attn_bias_dim_0,
    bool broadcast_attn_bias_dim_1,
    bool has_padding_mask,
    int sliding_window,
    AttentionQkvFormat qkv_format,
    cudnnHandle_t handle) {
  GraphParams params;
  FillGraphParams(params, batch_size, num_heads_q, num_heads_kv, head_size_qk, head_size_v, sequence_length_q,
                  sequence_length_kv, scale, is_causal, is_bf16, has_attn_bias, broadcast_attn_bias_dim_0,
                  broadcast_attn_bias_dim_1, has_padding_mask, sliding_window, qkv_format, handle);
  return mha_graph_cache.find(params) != mha_graph_cache.end();
}

// Allocate a device buffer of shape [batch_size] filled with a constant sequence length.
// Used to synthesize a no-op padding mask for one side when cuDNN requires both seq_len_q and
// seq_len_kv to be set (cudnn_frontend validates that both are present when padding mask is on).
// The buffer is filled with a stream-ordered Fill kernel (rather than a synchronous cudaMemcpy)
// so this path is safe to capture into a CUDA graph.
static IAllocatorUniquePtr<int> CreateConstantSeqLenBuffer(
    AllocatorPtr allocator,
    Stream* stream,
    int batch_size,
    int value) {
  IAllocatorUniquePtr<int> buffer =
      IAllocator::MakeUniquePtr<int>(allocator, static_cast<size_t>(batch_size), false, stream);
  cudaStream_t cuda_stream = stream ? static_cast<cudaStream_t>(stream->GetHandle()) : nullptr;
  onnxruntime::cuda::Fill<int>(cuda_stream, buffer.get(), value, static_cast<int64_t>(batch_size));
  return buffer;
}

static IAllocatorUniquePtr<void> CreateConstantSeqLenBuffer(
    AllocatorPtr allocator,
    Stream* stream,
    int batch_size,
    int value,
    const std::function<IAllocatorUniquePtr<void>(size_t)>& scratch_allocator) {
  const size_t bytes = SafeInt<size_t>(batch_size) * sizeof(int);
  IAllocatorUniquePtr<void> buffer =
      scratch_allocator ? scratch_allocator(bytes)
                        : IAllocator::MakeUniquePtr<void>(allocator, bytes, false, stream);
  cudaStream_t cuda_stream = stream ? static_cast<cudaStream_t>(stream->GetHandle()) : nullptr;
  onnxruntime::cuda::Fill<int>(cuda_stream, static_cast<int*>(buffer.get()), value, static_cast<int64_t>(batch_size));
  return buffer;
}

void run(
    void* output,
    void* q,
    void* k,
    void* v,
    void* attn_bias,
    int* mask_sequence_lengths_q,
    int* mask_sequence_lengths_kv,
    int batch_size,
    int num_heads_q,
    int num_heads_kv,
    int head_size_qk,
    int head_size_v,
    int sequence_length_q,
    int sequence_length_kv,
    float scale,
    bool is_causal,
    bool is_bf16,
    bool broadcast_attn_bias_dim_0,
    bool broadcast_attn_bias_dim_1,
    int sliding_window,
    AttentionQkvFormat qkv_format,
    cudnnHandle_t handle,
    Stream* stream,
    AllocatorPtr allocator,
    const std::function<IAllocatorUniquePtr<void>(size_t)>& scratch_allocator) {
  // cuDNN requires both seq_len_q and seq_len_kv to be present when a padding mask is used. When the
  // caller provides only one side, synthesize the other as the full (unpadded) sequence length so it
  // behaves as a no-op padding mask on that side.
  IAllocatorUniquePtr<void> synthesized_seq_len_q;
  IAllocatorUniquePtr<void> synthesized_seq_len_kv;
  if (mask_sequence_lengths_q != nullptr || mask_sequence_lengths_kv != nullptr) {
    if (mask_sequence_lengths_q == nullptr) {
      synthesized_seq_len_q =
          CreateConstantSeqLenBuffer(allocator, stream, batch_size, sequence_length_q, scratch_allocator);
      mask_sequence_lengths_q = static_cast<int*>(synthesized_seq_len_q.get());
    }
    if (mask_sequence_lengths_kv == nullptr) {
      synthesized_seq_len_kv =
          CreateConstantSeqLenBuffer(allocator, stream, batch_size, sequence_length_kv, scratch_allocator);
      mask_sequence_lengths_kv = static_cast<int*>(synthesized_seq_len_kv.get());
    }
  }

  GraphParams params;
  FillGraphParams(params, batch_size, num_heads_q, num_heads_kv, head_size_qk, head_size_v, sequence_length_q,
                  sequence_length_kv, scale, is_causal, is_bf16, attn_bias != nullptr, broadcast_attn_bias_dim_0,
                  broadcast_attn_bias_dim_1, mask_sequence_lengths_q != nullptr, sliding_window, qkv_format, handle);

  std::shared_ptr<fe::graph::Graph> mha_graph;
  auto it = mha_graph_cache.find(params);
  if (it != mha_graph_cache.end()) {
    mha_graph = it->second;
  } else {
    mha_graph = build_graph(params);
    mha_graph_cache[params] = mha_graph;
  }

  std::unordered_map<fe::graph::Tensor_attributes::uid_t, void*> variant_pack = {
      {Q_UID, q},
      {K_UID, k},
      {V_UID, v},
      {O_UID, output},
  };

  if (attn_bias != nullptr) {
    variant_pack[BIAS_UID] = attn_bias;
  }

  if (mask_sequence_lengths_q != nullptr) {
    variant_pack[SEQ_LEN_Q_UID] = mask_sequence_lengths_q;
  }

  if (mask_sequence_lengths_kv != nullptr) {
    variant_pack[SEQ_LEN_KV_UID] = mask_sequence_lengths_kv;
  }

  // Allocate workspace.
  auto bytes = mha_graph->get_workspace_size();

  IAllocatorUniquePtr<void> buffer =
      scratch_allocator ? scratch_allocator(bytes)
                        : IAllocator::MakeUniquePtr<void>(allocator, bytes, false, stream);

  CUDNN_FE_CALL_THROW(mha_graph->execute(handle, variant_pack, buffer.get()));
}

// ---------------------------------------------------------------------------
// Causal prefill of one sequence over padded shapes
// ---------------------------------------------------------------------------

bool is_supported_prefill(const cudaDeviceProp& dprops, int num_heads_q, int num_heads_kv, int head_size) {
  // A bottom-right causal mask of any length needs cuDNN 9.6. The padded-shape cost model and the 128-row key tile
  // behind the memory contract in the header were measured on Hopper.
  return is_stable() && cudnnGetVersion() >= 90600 && dprops.major == 9 &&
         is_supported(dprops, num_heads_q, num_heads_kv, head_size, head_size, 2, 2, /*is_causal=*/true);
}

bool supports_prefill_host_lengths() {
  // cuDNN before 9.21 cannot execute an SDPA graph with override shapes. From 9.26 on, every length tested gives the
  // output of a graph built for the actual shape bit for bit.
#if CUDNN_VERSION >= 92600
  return cudnnGetVersion() >= 92600;
#else
  return false;
#endif
}

static void FillPrefillGraphParams(GraphParams& graph_params, const PrefillParams& params, cudnnHandle_t handle) {
  // Override shapes with a sliding window give wrong results.
  ORT_ENFORCE(!params.host_lengths || params.sliding_window == 0,
              "cuDNN prefill: host lengths require full attention.");
  FillGraphParams(graph_params, /*batch_size=*/1, params.num_heads_q, params.num_heads_kv, params.head_size,
                  params.head_size, params.q_capacity, params.kv_capacity, params.scale, /*is_causal=*/true,
                  params.is_bf16, /*has_bias=*/false, false, false, /*has_padding_mask=*/!params.host_lengths,
                  params.sliding_window, AttentionQkvFormat::Q_K_V_BSNH, handle);
  graph_params.bottom_right = true;
  graph_params.override_shapes = params.host_lengths;
}

bool try_build_prefill_graph(const PrefillParams& params, cudnnHandle_t handle, cudaStream_t stream) {
  GraphParams graph_params;
  FillPrefillGraphParams(graph_params, params, handle);
  auto it = mha_graph_cache.find(graph_params);
  if (it == mha_graph_cache.end()) {
    if (onnxruntime::llm::common::isCapturing(stream)) {
      return false;
    }
    // A shape cuDNN cannot plan is remembered as such, so later steps go straight to another backend.
    it = mha_graph_cache.emplace(graph_params, build_graph(graph_params, /*throw_on_failure=*/false)).first;
  }
  return it->second != nullptr;
}

void run_prefill(const PrefillParams& params, void* output, const void* q, const void* k, const void* v,
                 const int* seq_lens, int host_s_q, int host_s_kv, cudnnHandle_t handle, Stream* stream,
                 AllocatorPtr allocator) {
  GraphParams graph_params;
  FillPrefillGraphParams(graph_params, params, handle);
  auto it = mha_graph_cache.find(graph_params);
  ORT_ENFORCE(it != mha_graph_cache.end() && it->second != nullptr,
              "cuDNN prefill graph was not built: call try_build_prefill_graph first.");
  const std::shared_ptr<fe::graph::Graph>& mha_graph = it->second;

  std::unordered_map<fe::graph::Tensor_attributes::uid_t, void*> variant_pack = {
      {Q_UID, const_cast<void*>(q)},
      {K_UID, const_cast<void*>(k)},
      {V_UID, const_cast<void*>(v)},
      {O_UID, output},
  };
  if (!params.host_lengths) {
    variant_pack[SEQ_LEN_Q_UID] = const_cast<int*>(seq_lens);
    variant_pack[SEQ_LEN_KV_UID] = const_cast<int*>(seq_lens + 1);
    auto bytes = mha_graph->get_workspace_size();
    IAllocatorUniquePtr<void> buffer = IAllocator::MakeUniquePtr<void>(allocator, bytes, false, stream);
    CUDNN_FE_CALL_THROW(mha_graph->execute(handle, variant_pack, buffer.get()));
    return;
  }

  ORT_ENFORCE(0 < host_s_q && host_s_q <= host_s_kv && host_s_q <= params.q_capacity &&
                  host_s_kv <= params.kv_capacity,
              "cuDNN prefill: lengths (", host_s_q, ", ", host_s_kv, ") do not fit the graph's (", params.q_capacity,
              ", ", params.kv_capacity, ").");
  std::vector<int64_t> q_stride;
  std::vector<int64_t> kv_stride;
  set_stride(q_stride, params.num_heads_q, host_s_q, params.head_size, /*is_bsnh=*/true);
  set_stride(kv_stride, params.num_heads_kv, host_s_kv, params.head_size, /*is_bsnh=*/true);
  const std::vector<int64_t> q_shape = {1, params.num_heads_q, host_s_q, params.head_size};
  const std::vector<int64_t> kv_shape = {1, params.num_heads_kv, host_s_kv, params.head_size};
  const std::vector<int64_t> uids = {Q_UID, K_UID, V_UID, O_UID};
  const std::vector<std::vector<int64_t> > shapes = {q_shape, kv_shape, kv_shape, q_shape};
  const std::vector<std::vector<int64_t> > strides = {q_stride, kv_stride, kv_stride, q_stride};
  int64_t bytes = 0;
  CUDNN_FE_CALL_THROW(mha_graph->get_workspace_size(handle, bytes, uids, shapes, strides));
  IAllocatorUniquePtr<void> buffer =
      IAllocator::MakeUniquePtr<void>(allocator, static_cast<size_t>(bytes), false, stream);
  CUDNN_FE_CALL_THROW(mha_graph->execute(handle, variant_pack, buffer.get(), uids, shapes, strides));
}

// ---------------------------------------------------------------------------
// Paged SDPA (decode-only, unquantized cache)
// ---------------------------------------------------------------------------
//
// The container tensor is presented to cuDNN as [num_blocks, num_heads_kv, block_size, head_size]
// but physically stored as [num_blocks, block_size, num_heads_kv, head_size] (ORT's KV cache
// layout). Strides express that transposition without a copy.
//
// The page table is presented as [batch_size, 1, table_size, 1] over an ORT block_table shape of
// [batch_size, max_num_blocks_per_seq]. table_size equals max_num_blocks_per_seq: cuDNN reads at
// most ceil(seq_len_kv[i] / block_size) entries per batch, and the padding-mask seq_len_kv bounds
// that inside the graph.

bool is_supported_paged(const cudaDeviceProp& dprops,
                        int num_heads_q,
                        int num_heads_kv,
                        int head_size_qk,
                        int head_size_v,
                        int sequence_length_q,
                        int block_size) {
  // Feature envelope from cuDNN release notes (paged SDPA landed in 9.5.0). Keep this in sync with
  // is_stable() so the paged tier is gated to versions we have actually validated.
  if (cudnnGetVersion() < 90500) {
    return false;
  }

  // cuDNN's paged SDPA planner is validated on Hopper+ (sm>=90). Refuse sm_8x uniformly rather
  // than relying on the planner to decline a shape we would then have no way to fall back from
  // (build_paged_graph returns nullptr on planner rejection, but the PagedAttention cascade
  // decides FA/MEA vs. cuDNN before Compute begins). Auto-enable in paged_attention.cc already
  // requires major>=9; this keeps the explicit-opt-in path aligned so
  // ORT_ENABLE_CUDNN_FLASH_ATTENTION=1 on sm_8x also skips the paged tier.
  if (dprops.major < 9 ||
      (head_size_qk % 8 != 0) || (head_size_qk > 256) ||
      (head_size_v % 8 != 0) || (head_size_v > 256) ||
      (num_heads_kv == 0) || (num_heads_q % num_heads_kv != 0)) {
    return false;
  }

  // First cut: decode only. Prefill / mixed batches go to another backend until we prove the
  // varlen-Q path works with cuDNN paged.
  if (sequence_length_q != 1) {
    return false;
  }

  if (block_size <= 0) {
    return false;
  }

  return true;
}

// Cache key. Same trick as build_graph's GraphParams: pack every graph-shape input into a POD so
// BytesHash can hash it byte-by-byte.
struct PagedGraphParams {
  int batch_size;
  int num_heads_q;
  int num_heads_kv;
  int head_size_qk;
  int head_size_v;
  int max_seq_len_kv;
  int cache_num_blocks;
  int block_size;
  int max_num_blocks_per_seq;
  float scale;
  bool is_bf16;
  cudnnHandle_t handle;

  bool operator==(const PagedGraphParams& rhs) const {
    return batch_size == rhs.batch_size &&
           num_heads_q == rhs.num_heads_q &&
           num_heads_kv == rhs.num_heads_kv &&
           head_size_qk == rhs.head_size_qk &&
           head_size_v == rhs.head_size_v &&
           max_seq_len_kv == rhs.max_seq_len_kv &&
           cache_num_blocks == rhs.cache_num_blocks &&
           block_size == rhs.block_size &&
           max_num_blocks_per_seq == rhs.max_num_blocks_per_seq &&
           scale == rhs.scale &&
           is_bf16 == rhs.is_bf16 &&
           handle == rhs.handle;
  }
};

#define PAGED_Q_UID 1
#define PAGED_KCACHE_UID 2
#define PAGED_VCACHE_UID 3
#define PAGED_O_UID 4
#define PAGED_SEQ_LEN_KV_UID 5
#define PAGED_PAGE_TABLE_K_UID 6
#define PAGED_PAGE_TABLE_V_UID 7
#define PAGED_SEQ_LEN_Q_UID 8

std::shared_ptr<fe::graph::Graph> build_paged_graph(PagedGraphParams& params) {
  const int batch_size = params.batch_size;
  const int num_heads_q = params.num_heads_q;
  const int num_heads_kv = params.num_heads_kv;
  const int head_size_qk = params.head_size_qk;
  const int head_size_v = params.head_size_v;
  const int max_seq_len_kv = params.max_seq_len_kv;
  const int cache_num_blocks = params.cache_num_blocks;
  const int block_size = params.block_size;
  const int max_num_blocks_per_seq = params.max_num_blocks_per_seq;
  const int seq_len_q = 1;  // decode-only in the first cut

  auto mha_graph = std::make_shared<fe::graph::Graph>();
  mha_graph->set_io_data_type(params.is_bf16 ? fe::DataType_t::BFLOAT16 : fe::DataType_t::HALF)
      .set_intermediate_data_type(fe::DataType_t::FLOAT)
      .set_compute_data_type(fe::DataType_t::FLOAT);

  // Q: logical [batch_size, num_heads_q, 1, head_size_qk], physical
  // [batch_size, num_heads_q, head_size_qk] (packed decode Q from PagedAttention).
  // The s_q dimension is size 1, so its stride does not matter; use head_size_qk for
  // conventional BNSH strides.
  auto Q = mha_graph->tensor(
      fe::graph::Tensor_attributes()
          .set_name("Q")
          .set_uid(PAGED_Q_UID)
          .set_dim({batch_size, num_heads_q, seq_len_q, head_size_qk})
          .set_stride({static_cast<int64_t>(num_heads_q) * head_size_qk, head_size_qk, head_size_qk, 1}));

  // K/V container: logical [num_blocks, num_heads_kv, block_size, head_size], physical
  // [num_blocks, block_size, num_heads_kv, head_size] (ORT paged cache layout). Strides pretend
  // "num_heads_kv" and "block_size" have been swapped: head stride is head_size, block-token
  // stride is num_heads_kv * head_size.
  const int64_t k_block_stride =
      static_cast<int64_t>(block_size) * num_heads_kv * head_size_qk;
  const int64_t v_block_stride =
      static_cast<int64_t>(block_size) * num_heads_kv * head_size_v;
  auto K = mha_graph->tensor(
      fe::graph::Tensor_attributes()
          .set_name("container_K")
          .set_uid(PAGED_KCACHE_UID)
          .set_dim({cache_num_blocks, num_heads_kv, block_size, head_size_qk})
          .set_stride({k_block_stride,
                       static_cast<int64_t>(head_size_qk),
                       static_cast<int64_t>(num_heads_kv) * head_size_qk,
                       1}));
  auto V = mha_graph->tensor(
      fe::graph::Tensor_attributes()
          .set_name("container_V")
          .set_uid(PAGED_VCACHE_UID)
          .set_dim({cache_num_blocks, num_heads_kv, block_size, head_size_v})
          .set_stride({v_block_stride,
                       static_cast<int64_t>(head_size_v),
                       static_cast<int64_t>(num_heads_kv) * head_size_v,
                       1}));

  auto sdpa_options = fe::graph::SDPA_attributes()
                          .set_name("SDPA_paged")
                          .set_generate_stats(false)
                          .set_attn_scale(params.scale);

  // Causal masking is a no-op for s_q == 1 (see the run() comment), so it is omitted here even
  // when the caller is running a causal model. The KV padding mask still bounds the valid keys.

  // KV padding mask + Q padding mask. cuDNN's validator requires BOTH seq_len_q and seq_len_kv to be
  // present when padding_mask is enabled, even when seq_len_q is uniformly 1. We wire a per-batch
  // seq_q descriptor here; run_paged() synthesizes the underlying buffer as all-ones (constant
  // decode step length).
  auto seq_kv = mha_graph->tensor(fe::graph::Tensor_attributes()
                                      .set_name("seq_kv")
                                      .set_uid(PAGED_SEQ_LEN_KV_UID)
                                      .set_dim({batch_size, 1, 1, 1})
                                      .set_stride({1, 1, 1, 1})
                                      .set_data_type(fe::DataType_t::INT32));
  auto seq_q = mha_graph->tensor(fe::graph::Tensor_attributes()
                                     .set_name("seq_q")
                                     .set_uid(PAGED_SEQ_LEN_Q_UID)
                                     .set_dim({batch_size, 1, 1, 1})
                                     .set_stride({1, 1, 1, 1})
                                     .set_data_type(fe::DataType_t::INT32));
  sdpa_options.set_padding_mask(true).set_seq_len_kv(seq_kv).set_seq_len_q(seq_q);

  // Page tables: logical [batch_size, 1, table_size, 1] over ORT's [batch_size,
  // max_num_blocks_per_seq] block_table. K and V share the block table in ORT's paged cache;
  // cuDNN needs two separate tensor descriptors but the underlying variant pack points both at
  // the same buffer.
  auto page_table_k = mha_graph->tensor(fe::graph::Tensor_attributes()
                                            .set_name("page_table_k")
                                            .set_uid(PAGED_PAGE_TABLE_K_UID)
                                            .set_dim({batch_size, 1, max_num_blocks_per_seq, 1})
                                            .set_stride({max_num_blocks_per_seq,
                                                         max_num_blocks_per_seq,
                                                         1,
                                                         1})
                                            .set_data_type(fe::DataType_t::INT32));
  auto page_table_v = mha_graph->tensor(fe::graph::Tensor_attributes()
                                            .set_name("page_table_v")
                                            .set_uid(PAGED_PAGE_TABLE_V_UID)
                                            .set_dim({batch_size, 1, max_num_blocks_per_seq, 1})
                                            .set_stride({max_num_blocks_per_seq,
                                                         max_num_blocks_per_seq,
                                                         1,
                                                         1})
                                            .set_data_type(fe::DataType_t::INT32));
  sdpa_options.set_paged_attention_k_table(page_table_k)
      .set_paged_attention_v_table(page_table_v)
      .set_paged_attention_max_seq_len_kv(max_seq_len_kv);

  auto [O, Stats] = mha_graph->sdpa(Q, K, V, sdpa_options);

  // Output: [batch_size, num_heads_q, 1, head_size_v], physical
  // [batch_size, num_heads_q, head_size_v] (packed decode output that PagedAttention emits).
  O->set_output(true)
      .set_dim({batch_size, num_heads_q, seq_len_q, head_size_v})
      .set_stride({static_cast<int64_t>(num_heads_q) * head_size_v, head_size_v, head_size_v, 1})
      .set_uid(PAGED_O_UID);

  // Diagnostic split: validate() catches shape/dtype errors before the heuristic planner runs,
  // so a validate-side failure vs build-side failure tells us whether the graph description is
  // malformed or the planner just has no kernel for this (arch, shape). Both are recoverable at
  // this layer: return nullptr and let the caller (try_build_paged_graph / run_paged) surface a
  // false result. PagedAttention's cascade probes on first Compute and falls back to
  // FlashAttention / MemoryEfficientAttention for the node when the probe is negative -- a
  // planner rejection here never kills user inference.
  if (!mha_graph->validate().is_good()) {
    return nullptr;
  }

  if (!mha_graph->build(params.handle, {fe::HeurMode_t::A}).is_good()) {
    return nullptr;
  }

  return mha_graph;
}

thread_local std::unordered_map<PagedGraphParams,
                                std::shared_ptr<fe::graph::Graph>,
                                BytesHash<PagedGraphParams> >
    paged_mha_graph_cache;
// TODO(tianleiwu): Bound this cache. Continuous batching can produce many combinations of
// batch_size, cache_num_blocks, and max_num_blocks_per_seq over a process lifetime.

// Fill a PagedGraphParams for both the probe and the run. Byte-zeros first so BytesHash covers
// the padding bytes deterministically; without this, the padding bytes are indeterminate and
// BytesHash misses on every call, which would silently rebuild the graph every decode step and
// erase the graph-cache benefit.
static void FillPagedGraphParams(PagedGraphParams& params,
                                 int batch_size,
                                 int num_heads_q,
                                 int num_heads_kv,
                                 int head_size_qk,
                                 int head_size_v,
                                 int cache_num_blocks,
                                 int block_size,
                                 int max_num_blocks_per_seq,
                                 float scale,
                                 bool is_bf16,
                                 cudnnHandle_t handle) {
  std::memset(&params, 0, sizeof(params));
  params.batch_size = batch_size;
  params.num_heads_q = num_heads_q;
  params.num_heads_kv = num_heads_kv;
  params.head_size_qk = head_size_qk;
  params.head_size_v = head_size_v;
  // cuDNN 9.12's paged SDPA planner requires `max_seq_len_kv == max_num_blocks_per_seq *
  // block_size`. Any smaller value (even one that is itself a multiple of block_size) leaves
  // the page_table trailing dimension larger than what max_seq_len_kv would index, and the
  // planner rejects the graph at build() time with no error message (only the graph JSON
  // dumped, sm_count reported as -1). Setting max_seq_len_kv to the natural page_table capacity
  // makes the invariant hold and coarsens the graph cache key so decode iterations within the
  // same page reuse the same compiled graph. max_seq_len_kv is a REPLAY-WIDE UPPER BOUND -- the
  // per-sequence lengths in seq_kv still bound actual attention range, so coarsening upward is
  // always semantically safe. Both operands are user-controlled shape attributes, so promote to
  // SafeInt<int> before narrowing: an overflowing product would silently wrap to a small value
  // and mis-key the graph cache.
  params.max_seq_len_kv = SafeInt<int>(max_num_blocks_per_seq) * block_size;
  params.cache_num_blocks = cache_num_blocks;
  params.block_size = block_size;
  params.max_num_blocks_per_seq = max_num_blocks_per_seq;
  params.scale = scale;
  params.is_bf16 = is_bf16;
  params.handle = handle;
}

bool try_build_paged_graph(
    int batch_size,
    int num_heads_q,
    int num_heads_kv,
    int head_size_qk,
    int head_size_v,
    int cache_num_blocks,
    int block_size,
    int max_num_blocks_per_seq,
    float scale,
    bool is_bf16,
    cudnnHandle_t handle,
    Stream* stream) {
  PagedGraphParams params;
  FillPagedGraphParams(params, batch_size, num_heads_q, num_heads_kv, head_size_qk, head_size_v,
                       cache_num_blocks, block_size, max_num_blocks_per_seq,
                       scale, is_bf16, handle);

  auto it = paged_mha_graph_cache.find(params);
  if (it != paged_mha_graph_cache.end()) {
    return it->second != nullptr;
  }
  // Cache miss during CUDA graph capture: cuDNN plan build is not capturable, so return false
  // rather than compile a plan that would corrupt the capture. The caller clears use_cudnn_paged
  // for this Run and the cascade falls back to FlashAttention / MemoryEfficientAttention.
  cudaStream_t cuda_stream = stream ? static_cast<cudaStream_t>(stream->GetHandle()) : nullptr;
  if (onnxruntime::llm::common::isCapturing(cuda_stream)) {
    return false;
  }
  auto mha_graph = build_paged_graph(params);
  if (mha_graph == nullptr) {
    return false;
  }
  paged_mha_graph_cache.emplace(params, mha_graph);
  return true;
}

bool run_paged(
    void* output,
    void* q,
    void* k_cache,
    void* v_cache,
    int* block_table,
    int* mask_sequence_lengths_kv,
    int batch_size,
    int num_heads_q,
    int num_heads_kv,
    int head_size_qk,
    int head_size_v,
    int cache_num_blocks,
    int block_size,
    int max_num_blocks_per_seq,
    float scale,
    bool is_bf16,
    cudnnHandle_t handle,
    Stream* stream,
    AllocatorPtr allocator,
    bool* cache_hit) {
  PagedGraphParams params;
  FillPagedGraphParams(params, batch_size, num_heads_q, num_heads_kv, head_size_qk, head_size_v,
                       cache_num_blocks, block_size, max_num_blocks_per_seq,
                       scale, is_bf16, handle);

  std::shared_ptr<fe::graph::Graph> mha_graph;
  auto it = paged_mha_graph_cache.find(params);
  if (it != paged_mha_graph_cache.end()) {
    *cache_hit = true;
    mha_graph = it->second;
  } else {
    *cache_hit = false;
    // Cache miss. cuDNN graph build is not capturable, and PagedAttention's cascade issues a
    // probe (try_build_paged_graph) on the first non-capturing Compute for this node so a
    // captured graph should never see a miss here. If it happens anyway, return false rather
    // than attempting build during capture; the caller propagates a Status without leaving
    // partial state.
    cudaStream_t cuda_stream = stream ? static_cast<cudaStream_t>(stream->GetHandle()) : nullptr;
    if (onnxruntime::llm::common::isCapturing(cuda_stream)) {
      return false;
    }
    mha_graph = build_paged_graph(params);
    if (mha_graph == nullptr) {
      return false;
    }
    paged_mha_graph_cache.emplace(params, mha_graph);
  }

  // cuDNN requires a seq_len_q buffer alongside seq_len_kv when padding_mask is on. Decode is
  // always exactly one token per sequence, so fill a stream-ordered [batch_size] int32 buffer with
  // ones. Kept alive through execute().
  IAllocatorUniquePtr<int> seq_len_q_buffer =
      CreateConstantSeqLenBuffer(allocator, stream, batch_size, /*value=*/1);

  std::unordered_map<fe::graph::Tensor_attributes::uid_t, void*> variant_pack = {
      {PAGED_Q_UID, q},
      {PAGED_KCACHE_UID, k_cache},
      {PAGED_VCACHE_UID, v_cache},
      {PAGED_O_UID, output},
      {PAGED_SEQ_LEN_KV_UID, mask_sequence_lengths_kv},
      {PAGED_SEQ_LEN_Q_UID, seq_len_q_buffer.get()},
      // K and V share the same page table in ORT: one block_table entry maps to the same block
      // index in both the K cache and the V cache. cuDNN takes two descriptors so it can support
      // asymmetric layouts, but the variant pack points both at the same buffer here.
      {PAGED_PAGE_TABLE_K_UID, block_table},
      {PAGED_PAGE_TABLE_V_UID, block_table},
  };

  auto bytes = mha_graph->get_workspace_size();
  IAllocatorUniquePtr<void> buffer =
      IAllocator::MakeUniquePtr<void>(allocator, bytes, false, stream);
  CUDNN_FE_CALL_THROW(mha_graph->execute(handle, variant_pack, buffer.get()));
  return true;
}

}  // namespace onnxruntime::cudnn_sdpa
#endif
