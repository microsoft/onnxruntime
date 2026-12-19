// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Small PagedAttention / SparsePagedAttention / DynamicSparseAttention models for KV cache format tests.

#pragma once

#if !defined(ORT_MINIMAL_BUILD) && !defined(DISABLE_CONTRIB_OPS)

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "core/common/status.h"
#include "core/graph/model.h"
#include "core/graph/onnx_protobuf.h"

namespace onnxruntime {
namespace test {

// A tensor type; a negative dim is symbolic, named by the matching entry of `dim_params` if there is one.
ONNX_NAMESPACE::TypeProto MakeKvTestType(int32_t elem_type, const std::vector<int64_t>& dims,
                                         const std::vector<std::string>& dim_params = {});

// One PagedAttention (or SparsePagedAttention) layer with native [num_blocks, block_size, kv_heads, head_dim] caches
// "past_key_values.0.key" / ".value" and present outputs "present.0.key" / ".value". `with_metadata` adds the CPU
// attention_metadata input (input 16).
std::unique_ptr<Model> BuildPagedAttentionTestModel(int32_t act_type, int64_t num_heads, int64_t kv_heads,
                                                    int64_t head_dim, int64_t block_size = 16,
                                                    bool sparse_paged = false, bool with_metadata = false);

// One DynamicSparseAttention layer with BF16 [1, kv_heads, capacity, head_dim] BNSH caches named as above.
std::unique_ptr<Model> BuildDynamicSparseAttentionTestModel(int64_t heads = 16, int64_t kv_heads = 2,
                                                            int64_t head_dim = 256, int64_t capacity = 64,
                                                            int64_t max_selected = 8, bool present_outputs = true,
                                                            bool head_sink = false,
                                                            const std::string& attention_mode = "");

// Attaches a new graph input to input slot `idx` of the last `op_type` node.
void AttachNodeInput(Graph& g, std::string_view op_type, size_t idx, const std::string& name,
                     const ONNX_NAMESPACE::TypeProto& tp);

// Gives every PagedAttention, SparsePagedAttention, and DynamicSparseAttention node of a model built above the KV
// cache format `pair_spec` (a preset or "k=<spec>|v=<spec>"), as an exporter would: the k/v_cache_format attributes and
// the legacy dtype and quantization attributes that agree with them, the storage type and width of the cache inputs
// and present outputs, and "<cache>_side" / "<present>_side" planes for formats that have one. A static FP8
// per-tensor scale becomes a 1.0 initializer; other static scales need calibrated inputs and are rejected.
Status SetKvCacheFormat(Graph& graph, std::string_view pair_spec);

// Gives every PagedAttention and SparsePagedAttention node of a model built above host-tier caches, as an exporter
// would for host-tiered KV streaming: a "<cache>_host" graph input for each cache input, and for each dynamic side
// plane graph input (PagedAttention only), typed like its device tensor with "num_host_blocks" leading blocks.
// Call it after SetKvCacheFormat.
Status AddKvCacheHostTier(Graph& graph);

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && !defined(DISABLE_CONTRIB_OPS)
