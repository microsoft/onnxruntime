// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Fuzzes single-operator graphs built with the Model Editor API, which is how WebNN builds ONNX Runtime graphs. The
// input selects an operator from kOps and then the opset, the input types, shapes and data, which inputs are
// initializers, and the attribute values. The graph is loaded into a CPU session and run once.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fuzzer/FuzzedDataProvider.h>

#include "fuzz_session.h"
#include "onnxruntime_cxx_api.h"

namespace {

constexpr int kMaxOnnxOpset = 28;
constexpr int kMaxOnnxMlOpset = 5;
constexpr const char* kOnnx = "";
constexpr const char* kOnnxMl = "ai.onnx.ml";
constexpr const char* kMs = "com.microsoft";

// Bounds on generated tensors, so that inputs are fast to run and memory exhaustion is rare.
constexpr size_t kMaxTensorElements = 4096;
constexpr size_t kMaxTotalElements = 16384;
constexpr size_t kMaxRank = 5;
constexpr size_t kMaxVariadic = 4;
constexpr size_t kMaxListAttributeLength = 8;

constexpr uint32_t Bit(ONNXTensorElementDataType type) { return uint32_t{1} << type; }

constexpr uint32_t kFloatTypes = Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) | Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) |
                                 Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16) | Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE);
constexpr uint32_t kHalfAndFloatTypes = Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) |
                                        Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) |
                                        Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
constexpr uint32_t kInt8Types = Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8) | Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);
constexpr uint32_t kIntTypes = kInt8Types | Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16) |
                               Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16) | Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) |
                               Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32) | Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) |
                               Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64);
constexpr uint32_t kNumericTypes = kFloatTypes | kIntTypes;
constexpr uint32_t kAllTypes = kNumericTypes | Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL);
constexpr uint32_t kQuantizedTypes = kInt8Types | Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16) |
                                     Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16) |
                                     Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4) | Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4) |
                                     Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN);
constexpr uint32_t kBlockQuantizedTypes = Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4) |
                                          Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4) |
                                          Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);
constexpr uint32_t kRangeTypes = Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) | Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE) |
                                 Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16) | Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) |
                                 Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
constexpr uint32_t kArrayFeatureExtractorTypes =
    Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) | Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE) |
    Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) | Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
// Data types for 't' attributes such as Cast's 'to', which also select float8 types.
constexpr uint32_t kAttributeTypes = kAllTypes | Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN) |
                                     Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FNUZ) |
                                     Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2) |
                                     Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2FNUZ);

// An operator to fuzz. It is generated with an opset from since_version to until_version, or to the latest opset if
// until_version is 0.
//
// inputs and outputs are space-separated value specs. Each is a type followed by an optional suffix: '?' for an
// optional value, '*' for a variadic one. Types:
//   T, U  the operator's type variables, chosen from t_types and u_types
//   I     an index type, int32 or int64
//   L     int64     N  int32     F  float     B  bool     Q  uint8
//   C     the type that the 'to' attribute selects (outputs only)
//
// attributes is a space-separated list of name:kind, with a '!' suffix for attributes that are always generated
// because the operator requires them. Kinds:
//   i  int        b  0 or 1     is  ints     f  float     fs  floats
//   s(a|b)  one of the strings  ss(a|b)  a list of them  t  a data type  e  an Einsum equation
struct OpDef {
  const char* domain;
  const char* op_type;
  int since_version;
  uint32_t t_types;
  uint32_t u_types;
  const char* inputs;
  const char* outputs;
  const char* attributes;
  int until_version = 0;
};

#define AUTO_PAD "auto_pad:s(NOTSET|SAME_UPPER|SAME_LOWER|VALID)"
#define CONV_ATTRIBUTES AUTO_PAD " dilations:is group:i kernel_shape:is pads:is strides:is"
#define POOL_ATTRIBUTES AUTO_PAD " ceil_mode:b dilations:is kernel_shape:is! pads:is strides:is"
#define REDUCE_ATTRIBUTES "keepdims:b noop_with_empty_axes:b"
#define ATTENTION_ATTRIBUTES "num_heads:i! scale:f mask_filter_value:f"

// Operators whose index, shape and layout handling is complex enough to hide memory errors, including those that
// WebNN uses.
const OpDef kOps[] = {
    // Indexing and data movement.
    {kOnnx, "Gather", 13, kAllTypes, 0, "T I", "T", "axis:i"},
    {kOnnx, "GatherElements", 13, kAllTypes, 0, "T I", "T", "axis:i"},
    {kOnnx, "GatherND", 13, kAllTypes, 0, "T L", "T", "batch_dims:i"},
    {kOnnx, "ScatterElements", 18, kAllTypes, 0, "T I T", "T", "axis:i reduction:s(none|add|mul|max|min)"},
    {kOnnx, "ScatterND", 18, kAllTypes, 0, "T L T", "T", "reduction:s(none|add|mul|max|min)"},
    {kOnnx, "TensorScatter", 24, kAllTypes, 0, "T T L?", "T", "axis:i mode:s(linear|circular)"},
    {kOnnx, "Slice", 13, kAllTypes, 0, "T I I I? I?", "T", ""},
    {kOnnx, "Pad", 19, kAllTypes, 0, "T L T? I?", "T", "mode:s(constant|reflect|edge|wrap)"},
    {kOnnx, "CenterCropPad", 18, kAllTypes, 0, "T I", "T", "axes:is"},
    {kOnnx, "Reshape", 14, kAllTypes, 0, "T L", "T", "allowzero:b"},
    {kOnnx, "Expand", 13, kAllTypes, 0, "T L", "T", ""},
    {kOnnx, "Tile", 13, kAllTypes, 0, "T L", "T", ""},
    {kOnnx, "Squeeze", 13, kAllTypes, 0, "T L?", "T", ""},
    {kOnnx, "Unsqueeze", 13, kAllTypes, 0, "T L", "T", ""},
    {kOnnx, "Flatten", 13, kAllTypes, 0, "T", "T", "axis:i"},
    {kOnnx, "Transpose", 13, kAllTypes, 0, "T", "T", "perm:is"},
    {kOnnx, "Concat", 13, kAllTypes, 0, "T*", "T", "axis:i!"},
    {kOnnx, "Split", 18, kAllTypes, 0, "T L?", "T*", "axis:i num_outputs:i"},
    {kOnnx, "Trilu", 14, kAllTypes, 0, "T L?", "T", "upper:b"},
    {kOnnx, "ReverseSequence", 10, kAllTypes, 0, "T L", "T", "batch_axis:i time_axis:i"},
    {kOnnx, "Compress", 11, kAllTypes, 0, "T B", "T", "axis:i"},
    {kOnnx, "DepthToSpace", 13, kAllTypes, 0, "T", "T", "blocksize:i! mode:s(DCR|CRD)"},
    {kOnnx, "SpaceToDepth", 13, kAllTypes, 0, "T", "T", "blocksize:i!"},
    {kOnnx, "OneHot", 11, kAllTypes, kNumericTypes, "U U T", "T", "axis:i"},
    {kOnnx, "Where", 16, kAllTypes, 0, "B T T", "T", ""},
    {kOnnx, "Cast", 21, kAllTypes, 0, "T", "C", "to:t! saturate:b"},
    {kOnnx, "Range", 11, kRangeTypes, 0, "T T T", "T", ""},
    {kOnnx, "Unique", 11, kAllTypes, 0, "T", "T L? L? L?", "axis:i sorted:b"},
    {kOnnx, "NonZero", 13, kAllTypes, 0, "T", "L", ""},
    {kOnnx, "Shape", 15, kAllTypes, 0, "T", "L", "start:i end:i"},
    {kOnnx, "TopK", 11, kNumericTypes, 0, "T L", "T L", "axis:i largest:b sorted:b"},
    {kOnnx, "CumSum", 14, kNumericTypes, 0, "T I", "T", "exclusive:b reverse:b"},
    {kOnnx, "ArgMax", 13, kNumericTypes, 0, "T", "L", "axis:i keepdims:b select_last_index:b"},
    {kOnnx, "ReduceSum", 13, kNumericTypes, 0, "T L?", "T", REDUCE_ATTRIBUTES},
    {kOnnx, "ReduceMax", 18, kAllTypes, 0, "T L?", "T", REDUCE_ATTRIBUTES},
    {kOnnx, "ReduceLogSumExp", 18, kFloatTypes, 0, "T L?", "T", REDUCE_ATTRIBUTES},
    {kOnnx, "Einsum", 12, kNumericTypes, 0, "T*", "T", "equation:e!"},
    // Convolution, pooling and resampling.
    {kOnnx, "Conv", 11, kFloatTypes, 0, "T T T?", "T", CONV_ATTRIBUTES},
    {kOnnx, "ConvTranspose", 11, kFloatTypes, 0, "T T T?", "T", CONV_ATTRIBUTES " output_padding:is output_shape:is"},
    {kOnnx, "ConvInteger", 10, kInt8Types, kInt8Types, "T U T? U?", "N", CONV_ATTRIBUTES},
    {kOnnx, "QLinearConv", 10, kInt8Types, kInt8Types, "T F T U F U F T N?", "T", CONV_ATTRIBUTES},
    {kOnnx, "MaxPool", 12, kFloatTypes | kInt8Types, 0, "T", "T L?", POOL_ATTRIBUTES " storage_order:b"},
    {kOnnx, "AveragePool", 19, kFloatTypes, 0, "T", "T", POOL_ATTRIBUTES " count_include_pad:b"},
    {kOnnx, "LpPool", 18, kFloatTypes, 0, "T", "T", POOL_ATTRIBUTES " p:i"},
    {kOnnx, "MaxUnpool", 11, kFloatTypes, 0, "T L L?", "T", "kernel_shape:is! pads:is strides:is"},
    {kOnnx, "MaxRoiPool", 1, kFloatTypes, 0, "T T", "T", "pooled_shape:is! spatial_scale:f"},
    {kOnnx, "RoiAlign", 16, kFloatTypes, 0, "T T L", "T",
     "coordinate_transformation_mode:s(half_pixel|output_half_pixel) mode:s(avg|max) output_height:i "
     "output_width:i sampling_ratio:i spatial_scale:f"},
    {kOnnx, "Resize", 19, kNumericTypes, kFloatTypes, "T U? F? L?", "T",
     "antialias:b axes:is coordinate_transformation_mode:s(half_pixel|half_pixel_symmetric|pytorch_half_pixel|"
     "align_corners|asymmetric|tf_crop_and_resize) cubic_coeff_a:f exclude_outside:b extrapolation_value:f "
     "keep_aspect_ratio_policy:s(stretch|not_larger|not_smaller) mode:s(nearest|linear|cubic) "
     "nearest_mode:s(round_prefer_floor|round_prefer_ceil|floor|ceil)"},
    {kOnnx, "GridSample", 20, kNumericTypes, kFloatTypes, "T U", "T",
     "align_corners:b mode:s(linear|nearest|cubic|bilinear|bicubic) padding_mode:s(zeros|border|reflection)"},
    {kOnnx, "AffineGrid", 20, kFloatTypes, 0, "T L", "T", "align_corners:b"},
    {kOnnx, "Col2Im", 18, kFloatTypes, 0, "T L L", "T", "dilations:is pads:is strides:is"},
    {kOnnx, "DFT", 20, kFloatTypes, 0, "T I? L?", "T", "inverse:b onesided:b"},
    // Matrix multiplication and normalization.
    {kOnnx, "Gemm", 13, kNumericTypes, 0, "T T T?", "T", "alpha:f beta:f transA:b transB:b"},
    {kOnnx, "MatMul", 13, kNumericTypes, 0, "T T", "T", ""},
    {kOnnx, "MatMulInteger", 10, kInt8Types, kInt8Types, "T U T? U?", "N", ""},
    {kOnnx, "QLinearMatMul", 21, kInt8Types, kInt8Types, "T F T U F U F T", "T", ""},
    {kOnnx, "Softmax", 13, kFloatTypes, 0, "T", "T", "axis:i"},
    {kOnnx, "LayerNormalization", 17, kFloatTypes, 0, "T T T?", "T F? F?", "axis:i epsilon:f stash_type:i"},
    {kOnnx, "RMSNormalization", 23, kFloatTypes, 0, "T T", "T", "axis:i epsilon:f stash_type:i"},
    {kOnnx, "GroupNormalization", 21, kFloatTypes, 0, "T T T", "T", "epsilon:f num_groups:i! stash_type:i"},
    {kOnnx, "InstanceNormalization", 6, kFloatTypes, 0, "T T T", "T", "epsilon:f"},
    {kOnnx, "BatchNormalization", 15, kFloatTypes, 0, "T T T T T", "T", "epsilon:f momentum:f"},
    {kOnnx, "LRN", 13, kFloatTypes, 0, "T", "T", "alpha:f beta:f bias:f size:i!"},
    // ai.onnx Attention gained its seventh input, nonpad_kv_seqlen, in opset 24.
    {kOnnx, "Attention", 23, kFloatTypes, kAllTypes, "T T T U? T? T?", "T T? T? T?",
     "is_causal:b kv_num_heads:i q_num_heads:i qk_matmul_output_mode:i scale:f softcap:f softmax_precision:t", 23},
    {kOnnx, "Attention", 24, kFloatTypes, kAllTypes, "T T T U? T? T? L?", "T T? T? T?",
     "is_causal:b kv_num_heads:i q_num_heads:i qk_matmul_output_mode:i scale:f softcap:f softmax_precision:t"},
    {kOnnx, "RotaryEmbedding", 23, kHalfAndFloatTypes, 0, "T T T L?", "T",
     "interleaved:b num_heads:i rotary_embedding_dim:i"},
    // Quantization.
    {kOnnx, "QuantizeLinear", 21, kFloatTypes, kQuantizedTypes, "T T U?", "U", "axis:i block_size:i saturate:b"},
    {kOnnx, "DequantizeLinear", 21, kQuantizedTypes, kFloatTypes, "T U T?", "U", "axis:i block_size:i"},
    {kOnnx, "DynamicQuantizeLinear", 11, 0, 0, "F", "Q F Q", ""},
    // Elementwise operators with broadcasting or integer edge cases.
    {kOnnx, "Add", 14, kNumericTypes, 0, "T T", "T", ""},
    {kOnnx, "Div", 14, kNumericTypes, 0, "T T", "T", ""},
    {kOnnx, "Mod", 13, kNumericTypes, 0, "T T", "T", "fmod:b"},
    {kOnnx, "Pow", 15, kNumericTypes, kNumericTypes, "T U", "T", ""},
    {kOnnx, "BitShift", 11, kIntTypes, 0, "T T", "T", "direction:s(LEFT|RIGHT)!"},
    {kOnnx, "Max", 13, kNumericTypes, 0, "T*", "T", ""},
    {kOnnx, "Clip", 13, kNumericTypes, 0, "T T? T?", "T", ""},
    {kOnnx, "PRelu", 16, kNumericTypes, 0, "T T", "T", ""},
    {kOnnx, "LeakyRelu", 16, kFloatTypes, 0, "T", "T", "alpha:f"},
    {kOnnx, "Elu", 6, kFloatTypes, 0, "T", "T", "alpha:f"},
    {kOnnx, "HardSigmoid", 6, kFloatTypes, 0, "T", "T", "alpha:f beta:f"},
    {kOnnx, "Gelu", 20, kFloatTypes, 0, "T", "T", "approximate:s(none|tanh)"},
    {kOnnx, "Det", 11, kFloatTypes, 0, "T", "T", ""},
    // Traditional machine learning, whose attributes describe data structures.
    {kOnnxMl, "ArrayFeatureExtractor", 1, kArrayFeatureExtractorTypes, 0, "T L", "T", ""},
    // TreeEnsembleRegressor is deprecated in ai.onnx.ml opset 5.
    {kOnnxMl, "TreeEnsembleRegressor", 3, kFloatTypes, 0, "T", "F",
     "aggregate_function:s(AVERAGE|SUM|MIN|MAX) base_values:fs n_targets:i nodes_falsenodeids:is "
     "nodes_featureids:is nodes_hitrates:fs nodes_missing_value_tracks_true:is "
     "nodes_modes:ss(BRANCH_LEQ|BRANCH_LT|BRANCH_GTE|BRANCH_GT|BRANCH_EQ|BRANCH_NEQ|LEAF) nodes_nodeids:is "
     "nodes_treeids:is nodes_truenodeids:is nodes_values:fs post_transform:s(NONE|SOFTMAX|LOGISTIC|SOFTMAX_ZERO|PROBIT) "
     "target_ids:is target_nodeids:is target_treeids:is target_weights:fs",
     4},
    // ONNX Runtime contrib operators.
    {kMs, "MatMulNBits", 1, kHalfAndFloatTypes,
     Bit(ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8) | kHalfAndFloatTypes, "T Q T U? N? T?", "T",
     "K:i! N:i! accuracy_level:i bits:i block_size:i!"},
    {kMs, "GatherBlockQuantized", 1, kBlockQuantizedTypes, kHalfAndFloatTypes, "T I U T?", "U",
     "bits:i block_size:i gather_axis:i quantize_axis:i"},
    {kMs, "DynamicQuantizeMatMul", 1, 0, kInt8Types, "F U F U? F?", "F", ""},
    {kMs, "MatMulIntegerToFloat", 1, kInt8Types, kInt8Types, "T U F F T? U? F?", "F", ""},
    {kMs, "FusedMatMul", 1, kFloatTypes, 0, "T T", "T", "alpha:f transA:b transB:b transBatchA:b transBatchB:b"},
    {kMs, "Attention", 1, kHalfAndFloatTypes, 0, "T T T? N? T? T? N?", "T T?",
     ATTENTION_ATTRIBUTES " do_rotary:b past_present_share_buffer:b qkv_hidden_sizes:is rotary_embedding_dim:i "
                          "unidirectional:b"},
    {kMs, "MultiHeadAttention", 1, kHalfAndFloatTypes, 0, "T T? T? T? N? T? T? T? N? N?", "T T? T? T?",
     ATTENTION_ATTRIBUTES " unidirectional:b"},
    {kMs, "GroupQueryAttention", 1, kHalfAndFloatTypes, 0, "T T? T? T? T? N N T? T? L? T? T?", "T T? T?",
     "num_heads:i! kv_num_heads:i! scale:f softcap:f local_window_size:i do_rotary:b rotary_interleaved:b "
     "smooth_softmax:b"},
    {kMs, "SparseAttention", 1, kHalfAndFloatTypes, 0, "T T? T? T T N N N N T? T?", "T T T",
     "num_heads:i! kv_num_heads:i! scale:f sparse_block_size:i! do_rotary:b rotary_interleaved:b"},
    {kMs, "DecoderMaskedMultiHeadAttention", 1, kHalfAndFloatTypes, 0, "T T? T? N? T? T? T? N? N? N? T?",
     "T T? T? T?", ATTENTION_ATTRIBUTES " output_qk:b past_present_share_buffer:b"},
    {kMs, "RotaryEmbedding", 1, kHalfAndFloatTypes, 0, "T L T T", "T",
     "interleaved:b is_packed_batching:b num_heads:i rotary_embedding_dim:i scale:f"},
    {kMs, "SkipLayerNormalization", 1, kHalfAndFloatTypes, 0, "T T T T? T?", "T F? F? T?", "epsilon:f"},
    {kMs, "SkipSimplifiedLayerNormalization", 1, kHalfAndFloatTypes, 0, "T T T T?", "T F? F? T?", "epsilon:f"},
    {kMs, "EmbedLayerNormalization", 1, kHalfAndFloatTypes, 0, "N N? T T T? T T N? N?", "T N? T?",
     "epsilon:f mask_index_type:i"},
    {kMs, "MoE", 1, kHalfAndFloatTypes, 0, "T T T T? T T? T? T?", "T",
     "activation_type:s(relu|gelu|silu|identity|swiglu) k:i normalize_routing_weights:b swiglu_fusion:i "
     "use_sparse_mixer:b"},
    {kMs, "QLinearSoftmax", 1, kInt8Types, 0, "T F T? F T", "T", "axis:i opset:i!"},
    {kMs, "CropAndResize", 1, kFloatTypes, 0, "T T N N", "T", "extrapolation_value:f mode:s(bilinear|nearest)"},
    {kMs, "CDist", 1, kFloatTypes, 0, "T T", "T", "metric:s(sqeuclidean|euclidean)"},
    {kMs, "ExpandDims", 1, kAllTypes, 0, "T N", "T", ""},
    {kMs, "Inverse", 1, kFloatTypes, 0, "T", "T", ""},
};

#undef AUTO_PAD
#undef CONV_ATTRIBUTES
#undef POOL_ATTRIBUTES
#undef REDUCE_ATTRIBUTES
#undef ATTENTION_ATTRIBUTES

struct ValueSpec {
  char type;
  bool optional;
  bool variadic;
};

struct AttributeSpec {
  std::string name;
  std::string kind;
  std::vector<std::string> choices;
  bool required;
};

struct Op {
  const OpDef* def;
  std::vector<ValueSpec> inputs;
  std::vector<ValueSpec> outputs;
  std::vector<AttributeSpec> attributes;
};

// A mistake in kOps would otherwise only make ONNX Runtime reject every graph of the operator.
[[noreturn]] void InvalidOpDef(const OpDef& def, std::string_view spec) {
  std::fprintf(stderr, "Invalid kOps entry for %s: '%.*s'\n", def.op_type, static_cast<int>(spec.size()),
               spec.data());
  std::abort();
}

std::vector<std::string_view> SplitSpaces(std::string_view spec) {
  std::vector<std::string_view> tokens;
  size_t start = 0;
  while (start < spec.size()) {
    size_t end = spec.find(' ', start);
    if (end == std::string_view::npos) {
      end = spec.size();
    }
    if (end > start) {
      tokens.push_back(spec.substr(start, end - start));
    }
    start = end + 1;
  }
  return tokens;
}

std::vector<ValueSpec> ParseValues(const OpDef& def, std::string_view spec, std::string_view types) {
  std::vector<ValueSpec> values;
  for (std::string_view token : SplitSpaces(spec)) {
    if (token.size() > 2 || types.find(token[0]) == std::string_view::npos ||
        (token.size() == 2 && token[1] != '?' && token[1] != '*')) {
      InvalidOpDef(def, token);
    }
    values.push_back({token[0], token.size() > 1 && token[1] == '?', token.size() > 1 && token[1] == '*'});
  }
  return values;
}

std::vector<AttributeSpec> ParseAttributes(const OpDef& def, std::string_view spec) {
  constexpr std::string_view kKinds[] = {"i", "b", "is", "f", "fs", "s", "ss", "t", "e"};
  std::vector<AttributeSpec> attributes;
  for (std::string_view token : SplitSpaces(spec)) {
    const size_t colon = token.find(':');
    if (colon == std::string_view::npos || colon == 0) {
      InvalidOpDef(def, token);
    }
    std::string_view kind = token.substr(colon + 1);
    const bool required = !kind.empty() && kind.back() == '!';
    if (required) {
      kind.remove_suffix(1);
    }
    std::vector<std::string> choices;
    const size_t paren = kind.find('(');
    if (paren != std::string_view::npos) {
      if (kind.back() != ')') {
        InvalidOpDef(def, token);
      }
      std::string_view list = kind.substr(paren + 1, kind.size() - paren - 2);
      kind = kind.substr(0, paren);
      size_t start = 0;
      while (start <= list.size()) {
        size_t end = std::min(list.find('|', start), list.size());
        choices.emplace_back(list.substr(start, end - start));
        start = end + 1;
      }
    }
    const bool has_choices = kind == "s" || kind == "ss";
    if (std::find(std::begin(kKinds), std::end(kKinds), kind) == std::end(kKinds) || choices.empty() == has_choices) {
      InvalidOpDef(def, token);
    }
    attributes.push_back({std::string(token.substr(0, colon)), std::string(kind), std::move(choices), required});
  }
  return attributes;
}

const std::vector<Op>& GetOps() {
  static const std::vector<Op> ops = [] {
    std::vector<Op> result;
    for (const OpDef& def : kOps) {
      const std::string_view domain = def.domain;
      if ((domain != kOnnx && domain != kOnnxMl && domain != kMs) ||
          (def.until_version != 0 && def.until_version < def.since_version)) {
        InvalidOpDef(def, def.domain);
      }
      result.push_back({&def, ParseValues(def, def.inputs, "TUILNFBQ"), ParseValues(def, def.outputs, "TUILNFBQC"),
                        ParseAttributes(def, def.attributes)});
    }
    return result;
  }();
  return ops;
}

// Set the ORT_FUZZ_PRINT_GRAPH environment variable to print each graph, for example to see what a crash input
// builds. An input builds the same graph only with the version of this file that it was found with.
bool PrintGraphs() {
  static const bool print = [] {
#ifdef _WIN32
    size_t length = 0;
    return getenv_s(&length, nullptr, 0, "ORT_FUZZ_PRINT_GRAPH") == 0 && length > 0;
#else
    return std::getenv("ORT_FUZZ_PRINT_GRAPH") != nullptr;
#endif
  }();
  return print;
}

std::string Format(int64_t value) { return std::to_string(value); }

std::string Format(float value) {
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "%.9g", value);
  return buffer;
}

std::string Format(const std::string& value) { return '"' + value + '"'; }

template <typename T>
std::string Format(const std::vector<T>& values) {
  std::string result = "[";
  for (const T& value : values) {
    result += (result.size() > 1 ? ", " : "") + Format(value);
  }
  return result + "]";
}

class GraphGenerator {
 public:
  explicit GraphGenerator(FuzzedDataProvider& provider) : provider_(provider), describe_(PrintGraphs()) {}

  void Run() {
    const auto& ops = GetOps();
    const Op& op = ops[provider_.ConsumeIntegralInRange<size_t>(0, ops.size() - 1)];
    const OpDef& def = *op.def;

    const std::string_view domain = def.domain;
    const int onnx_opset = domain == kOnnx ? ConsumeOpset(def, kMaxOnnxOpset)
                                           : provider_.ConsumeIntegralInRange(17, kMaxOnnxOpset);
    const int onnx_ml_opset = domain == kOnnxMl ? ConsumeOpset(def, kMaxOnnxMlOpset) : kMaxOnnxMlOpset;
    if (describe_) {
      description_ = std::string(domain.empty() ? "ai.onnx" : domain) + "." + def.op_type + ", opsets " +
                     std::to_string(onnx_opset) + " and ai.onnx.ml " + std::to_string(onnx_ml_opset) + "\n";
    }

    for (int64_t& dim : dims_) {
      dim = provider_.PickValueInArray<int64_t>({1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 16, 32, 64});
    }
    t_type_ = PickType(def.t_types);
    u_type_ = PickType(def.u_types);
    index_type_ = provider_.ConsumeBool() ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 : ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
    list_length_ = provider_.ConsumeIntegralInRange<size_t>(0, kMaxListAttributeLength);

    std::vector<Ort::ValueInfo> graph_inputs;
    std::vector<std::string> node_inputs;
    std::vector<Tensor> tensors;
    for (const ValueSpec& spec : op.inputs) {
      const size_t count = spec.variadic ? provider_.ConsumeIntegralInRange<size_t>(1, kMaxVariadic) : 1;
      for (size_t i = 0; i < count; ++i) {
        if (spec.optional && !provider_.ConsumeBool()) {
          node_inputs.emplace_back();
          continue;
        }
        std::string name = "input" + std::to_string(node_inputs.size());
        if (!AddInput(name, ResolveType(spec.type), graph_inputs, tensors)) {
          return;
        }
        node_inputs.push_back(std::move(name));
      }
    }
    TrimTrailingEmptyNames(node_inputs);

    std::vector<Ort::OpAttr> attributes;
    for (const AttributeSpec& spec : op.attributes) {
      if (spec.required || provider_.ConsumeBool()) {
        attributes.push_back(CreateAttribute(spec));
      }
    }

    std::vector<Ort::ValueInfo> graph_outputs;
    std::vector<std::string> node_outputs;
    for (const ValueSpec& spec : op.outputs) {
      const size_t count = spec.variadic ? provider_.ConsumeIntegralInRange<size_t>(1, kMaxVariadic) : 1;
      for (size_t i = 0; i < count; ++i) {
        if (spec.optional && !provider_.ConsumeBool()) {
          node_outputs.emplace_back();
          continue;
        }
        const ONNXTensorElementDataType type = ResolveType(spec.type);
        if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED) {
          return;
        }
        std::string name = "output" + std::to_string(node_outputs.size());
        if (describe_) {
          description_ += "  " + name + ": type " + std::to_string(type) + "\n";
        }
        graph_outputs.emplace_back(name, CreateTypeInfo(type).GetConst());
        output_names_.push_back(name);
        node_outputs.push_back(std::move(name));
      }
    }
    TrimTrailingEmptyNames(node_outputs);
    if (graph_outputs.empty()) {
      return;
    }

    // Tensor data is read last, so that an input that runs out of bytes still builds the graph that it describes,
    // with zeros for the missing data.
    Ort::Graph graph;
    for (Tensor& tensor : tensors) {
      Fill(tensor.value, tensor.type, tensor.element_count);
      if (tensor.initializer) {
        graph.AddInitializer(tensor.name, tensor.value, tensor.external);
      } else {
        feeds_.push_back(std::move(tensor.value));
      }
    }

    Ort::Node node(def.op_type, def.domain, "node", node_inputs, node_outputs, attributes);
    graph.AddNode(node);
    if (!graph_inputs.empty()) {
      graph.SetInputs(graph_inputs);
    }
    graph.SetOutputs(graph_outputs);

    Ort::Model model({{kOnnx, onnx_opset}, {kOnnxMl, onnx_ml_opset}, {kMs, 1}});
    model.AddGraph(graph);

    if (describe_) {
      std::fprintf(stderr, "%s", description_.c_str());
    }
    Ort::Session session(onnxruntime::fuzzing::GetEnv(), model,
                         onnxruntime::fuzzing::GetSessionOptions(onnxruntime::fuzzing::ModelFormat::kOnnx));

    std::vector<const char*> feed_names;
    for (const std::string& name : feed_names_) {
      feed_names.push_back(name.c_str());
    }
    std::vector<const char*> output_names;
    for (const std::string& name : output_names_) {
      output_names.push_back(name.c_str());
    }
    session.Run(Ort::RunOptions{nullptr}, feed_names.data(), feeds_.data(), feeds_.size(), output_names.data(),
                output_names.size());
  }

 private:
  // A node input whose data is generated after the graph's structure.
  struct Tensor {
    std::string name;
    ONNXTensorElementDataType type;
    Ort::Value value;
    size_t element_count;
    bool initializer;
    bool external;
  };

  int ConsumeOpset(const OpDef& def, int max_opset) {
    return provider_.ConsumeIntegralInRange(def.since_version, def.until_version != 0 ? def.until_version : max_opset);
  }

  ONNXTensorElementDataType PickType(uint32_t types) {
    ONNXTensorElementDataType candidates[32];
    size_t count = 0;
    for (int type = 0; type < 32; ++type) {
      if (types & (uint32_t{1} << type)) {
        candidates[count++] = static_cast<ONNXTensorElementDataType>(type);
      }
    }
    return count == 0 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
                      : candidates[provider_.ConsumeIntegralInRange<size_t>(0, count - 1)];
  }

  ONNXTensorElementDataType ResolveType(char type) const {
    switch (type) {
      case 'T':
        return t_type_;
      case 'U':
        return u_type_;
      case 'I':
        return index_type_;
      case 'L':
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
      case 'N':
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
      case 'F':
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
      case 'B':
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL;
      case 'Q':
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
      case 'C':
        return cast_type_;
      default:
        return ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    }
  }

  // Integers are usually small, possibly negative, or one of the dimension sizes, so that they are plausible axes,
  // indices and sizes. Exhausted input yields 0.
  int64_t ConsumeInt() {
    const auto selector = provider_.ConsumeIntegral<uint8_t>();
    if (selector < 208) {
      const int64_t value = selector % 13;
      return value <= 8 ? value : 8 - value;
    }
    if (selector < 240) {
      return dims_[selector % 4];
    }
    return provider_.ConsumeIntegral<int64_t>();
  }

  // Usually a typical value, otherwise a finite value in a small range or an arbitrary bit pattern, which includes
  // infinities, NaNs and denormals. Exhausted input yields 0.
  float ConsumeFloat() {
    const int selector = provider_.ConsumeIntegralInRange(0, 3);
    if (selector <= 1) {
      return provider_.PickValueInArray<float>({0.0f, 1.0f, -1.0f, 0.5f, 2.0f, 1e-5f, 128.0f});
    }
    if (selector == 2) {
      return static_cast<float>(provider_.ConsumeIntegralInRange(-4096, 4096)) / 256.0f;
    }
    const uint32_t bits = provider_.ConsumeIntegral<uint32_t>();
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
  }

  // Dimensions mostly come from a small set of sizes so that the shapes of different inputs are often compatible.
  int64_t ConsumeDim() {
    const auto selector = provider_.ConsumeIntegral<uint8_t>();
    if (selector < 176) {
      return dims_[selector % 4];
    }
    if (selector < 240) {
      return 1;
    }
    return selector < 248 ? 0 : provider_.ConsumeIntegralInRange<int64_t>(0, 256);
  }

  bool AddInput(const std::string& name, ONNXTensorElementDataType type, std::vector<Ort::ValueInfo>& graph_inputs,
                std::vector<Tensor>& tensors) {
    const size_t rank = provider_.ConsumeIntegralInRange<size_t>(0, kMaxRank);
    std::vector<int64_t> shape(rank);
    size_t element_count = 1;
    for (int64_t& dim : shape) {
      dim = ConsumeDim();
      element_count *= static_cast<size_t>(dim);
      if (element_count > kMaxTensorElements) {
        return false;
      }
    }
    total_elements_ += element_count;
    if (total_elements_ > kMaxTotalElements) {
      return false;
    }

    Ort::AllocatorWithDefaultOptions allocator;
    Tensor tensor{name, type, Ort::Value::CreateTensor(allocator, shape.data(), shape.size(), type), element_count,
                  provider_.ConsumeBool(), false};
    if (tensor.initializer) {
      // The Model Editor API can use the data of initializers of at least 128 bytes in place instead of copying it.
      tensor.external = tensor.value.GetTensorSizeInBytes() >= 128 && provider_.ConsumeBool();
      if (describe_) {
        description_ += "  " + name + ": type " + std::to_string(type) + ", shape " + Format(shape) +
                        (tensor.external ? ", external initializer\n" : ", initializer\n");
      }
      tensors.push_back(std::move(tensor));
      return true;
    }

    // Graph inputs may declare dimensions as symbolic or unknown, while the value fed at run time is concrete.
    std::vector<int64_t> declared_shape = shape;
    std::vector<std::string> symbolic_dims(rank);
    for (size_t i = 0; i < rank; ++i) {
      const auto selector = provider_.ConsumeIntegralInRange<int>(0, 3);
      if (selector >= 2) {
        declared_shape[i] = -1;
        if (selector == 2) {
          symbolic_dims[i] = "d" + std::to_string(shape[i]);
        }
      }
    }
    if (describe_) {
      description_ += "  " + name + ": type " + std::to_string(type) + ", shape " + Format(shape) + ", declared " +
                      Format(declared_shape) + " " + Format(symbolic_dims) + "\n";
    }
    Ort::TensorTypeAndShapeInfo tensor_info(type, declared_shape, &symbolic_dims);
    graph_inputs.emplace_back(name, Ort::TypeInfo::CreateTensorInfo(tensor_info.GetConst()).GetConst());
    feed_names_.push_back(name);
    tensors.push_back(std::move(tensor));
    return true;
  }

  void Fill(Ort::Value& value, ONNXTensorElementDataType type, size_t element_count) {
    const size_t size_in_bytes = value.GetTensorSizeInBytes();
    if (size_in_bytes == 0) {
      return;
    }
    auto* bytes = static_cast<uint8_t*>(value.GetTensorMutableRawData());
    switch (type) {
      case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
        for (size_t i = 0; i < size_in_bytes; ++i) {
          bytes[i] = provider_.ConsumeBool() ? 1 : 0;
        }
        return;
      case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
      case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
      case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
      case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
      case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
      case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:
      case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
      case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64: {
        const size_t element_size = size_in_bytes / element_count;
        for (size_t i = 0; i < element_count; ++i) {
          const int64_t element = ConsumeInt();
          // Little-endian truncation to the element size.
          std::memcpy(bytes + i * element_size, &element, element_size);
        }
        return;
      }
      default: {
        // Floating point and packed types get arbitrary bit patterns.
        const std::vector<uint8_t> data = provider_.ConsumeBytes<uint8_t>(size_in_bytes);
        std::copy(data.begin(), data.end(), bytes);
        std::fill(bytes + data.size(), bytes + size_in_bytes, uint8_t{0});
        return;
      }
    }
  }

  std::string ConsumeChoice(const std::vector<std::string>& choices) {
    // Occasionally use an arbitrary string to exercise attribute validation.
    if (choices.empty() || provider_.ConsumeIntegralInRange<int>(0, 15) == 0) {
      return provider_.ConsumeRandomLengthString(16);
    }
    return choices[provider_.ConsumeIntegralInRange<size_t>(0, choices.size() - 1)];
  }

  std::string ConsumeEquation() {
    if (provider_.ConsumeBool()) {
      return provider_.PickValueInArray<std::string>({"ij,jk->ik", "bij,bjk->bik", "ii->i", "ij->ji", "i,i->",
                                                      "...ij,...jk->...ik", "bhqd,bhkd->bhqk", "ij->", "i,j->ij"});
    }
    static constexpr char kCharacters[] = "abcij,->. ";
    std::string equation(provider_.ConsumeIntegralInRange<size_t>(0, 16), ' ');
    for (char& c : equation) {
      c = kCharacters[provider_.ConsumeIntegralInRange<size_t>(0, sizeof(kCharacters) - 2)];
    }
    return equation;
  }

  // The lists of an operator usually describe the same axes or nodes, so they usually get the same length. pads lists
  // the start and the end of each axis.
  size_t ConsumeListLength(const AttributeSpec& spec) {
    if (provider_.ConsumeIntegralInRange(0, 3) == 3) {
      return provider_.ConsumeIntegralInRange<size_t>(0, kMaxListAttributeLength);
    }
    return spec.name == "pads" ? 2 * list_length_ : list_length_;
  }

  template <typename T>
  void DescribeAttribute(const std::string& name, const T& value) {
    if (describe_) {
      description_ += "  attribute " + name + " = " + Format(value) + "\n";
    }
  }

  Ort::OpAttr CreateAttribute(const AttributeSpec& spec) {
    const char* name = spec.name.c_str();
    const std::string& kind = spec.kind;
    if (kind == "i" || kind == "b" || kind == "t") {
      int64_t value;
      if (kind == "i") {
        value = ConsumeInt();
      } else if (kind == "b") {
        value = provider_.ConsumeBool() ? 1 : 0;
      } else {
        cast_type_ = PickType(kAttributeTypes);
        value = cast_type_;
      }
      DescribeAttribute(spec.name, value);
      return Ort::OpAttr(name, &value, 1, ORT_OP_ATTR_INT);
    }
    if (kind == "is") {
      std::vector<int64_t> values(ConsumeListLength(spec));
      for (int64_t& value : values) {
        value = ConsumeInt();
      }
      DescribeAttribute(spec.name, values);
      return Ort::OpAttr(name, values.data(), static_cast<int>(values.size()), ORT_OP_ATTR_INTS);
    }
    if (kind == "f") {
      const float value = ConsumeFloat();
      DescribeAttribute(spec.name, value);
      return Ort::OpAttr(name, &value, 1, ORT_OP_ATTR_FLOAT);
    }
    if (kind == "fs") {
      std::vector<float> values(ConsumeListLength(spec));
      for (float& value : values) {
        value = ConsumeFloat();
      }
      DescribeAttribute(spec.name, values);
      return Ort::OpAttr(name, values.data(), static_cast<int>(values.size()), ORT_OP_ATTR_FLOATS);
    }
    if (kind == "ss") {
      std::vector<std::string> values(ConsumeListLength(spec));
      std::vector<const char*> pointers;
      for (std::string& value : values) {
        value = ConsumeChoice(spec.choices);
        pointers.push_back(value.c_str());
      }
      DescribeAttribute(spec.name, values);
      return Ort::OpAttr(name, pointers.data(), static_cast<int>(pointers.size()), ORT_OP_ATTR_STRINGS);
    }
    const std::string value = kind == "e" ? ConsumeEquation() : ConsumeChoice(spec.choices);
    DescribeAttribute(spec.name, value);
    return Ort::OpAttr(name, value.data(), static_cast<int>(value.size()), ORT_OP_ATTR_STRING);
  }

  static Ort::TypeInfo CreateTypeInfo(ONNXTensorElementDataType type) {
    // No shape, so that the declared output does not constrain the inferred one.
    OrtTensorTypeAndShapeInfo* info = nullptr;
    Ort::ThrowOnError(Ort::GetApi().CreateTensorTypeAndShapeInfo(&info));
    Ort::TensorTypeAndShapeInfo tensor_info(info);
    Ort::ThrowOnError(Ort::GetApi().SetTensorElementType(tensor_info, type));
    return Ort::TypeInfo::CreateTensorInfo(tensor_info.GetConst());
  }

  static void TrimTrailingEmptyNames(std::vector<std::string>& names) {
    while (!names.empty() && names.back().empty()) {
      names.pop_back();
    }
  }

  FuzzedDataProvider& provider_;
  const bool describe_;
  std::string description_;
  int64_t dims_[4] = {};
  ONNXTensorElementDataType t_type_ = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  ONNXTensorElementDataType u_type_ = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  ONNXTensorElementDataType index_type_ = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  ONNXTensorElementDataType cast_type_ = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  size_t list_length_ = 0;
  size_t total_elements_ = 0;
  std::vector<std::string> feed_names_;
  std::vector<Ort::Value> feeds_;
  std::vector<std::string> output_names_;
};

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  FuzzedDataProvider provider(data, size);
  try {
    GraphGenerator(provider).Run();
  } catch (const Ort::Exception&) {
    // ONNX Runtime rejected the graph or failed to run it, which is the expected outcome for most inputs.
  }
  return 0;
}
