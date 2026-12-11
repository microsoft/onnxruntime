// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/optimizer/multi_head_attention_fusion.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>

#include "core/common/float16.h"
#include "core/framework/tensorprotoutils.h"
#include "core/graph/graph_utils.h"
#include "core/optimizer/initializer.h"
#include "core/optimizer/utils.h"

namespace onnxruntime {

namespace {

constexpr std::initializer_list<ONNX_NAMESPACE::OperatorSetVersion> kTransposeVersions = {1, 13, 21, 23, 24, 25};
constexpr std::initializer_list<ONNX_NAMESPACE::OperatorSetVersion> kReshapeVersions = {5, 13, 14, 19, 21, 23, 24, 25};
constexpr std::initializer_list<ONNX_NAMESPACE::OperatorSetVersion> kMatMulVersions = {1, 9, 13};
constexpr std::initializer_list<ONNX_NAMESPACE::OperatorSetVersion> kBinaryVersions = {7, 13, 14};

bool IsTransposeWithPerm(const Node& node, const std::vector<int64_t>& perm) {
  return graph_utils::IsSupportedOptypeVersionAndDomain(node, "Transpose", kTransposeVersions) &&
         optimizer_utils::IsAttributeWithExpectedValues(node, "perm", perm);
}

bool IsReshapeWithoutAllowZero(const Node& node) {
  return graph_utils::IsSupportedOptypeVersionAndDomain(node, "Reshape", kReshapeVersions) &&
         node.InputDefs().size() == 2 &&
         !optimizer_utils::IsAttributeWithExpectedValue(node, "allowzero", static_cast<int64_t>(1));
}

bool GetConstantShape(const Graph& graph, const Node& reshape, InlinedVector<int64_t>& shape) {
  return optimizer_utils::AppendTensorFromInitializer(graph, *reshape.InputDefs()[1], shape, true);
}

// Reads a scalar float/float16 constant.
std::optional<float> GetScalarConstant(const Graph& graph, const NodeArg& arg) {
  if (!optimizer_utils::IsScalar(arg)) {
    return std::nullopt;
  }
  const auto* tensor_proto = graph_utils::GetConstantInitializer(graph, arg.Name());
  if (tensor_proto == nullptr) {
    return std::nullopt;
  }
  Initializer init{graph, *tensor_proto, graph.ModelPath()};
  if (init.size() != 1) {
    return std::nullopt;
  }
  switch (tensor_proto->data_type()) {
    case ONNX_NAMESPACE::TensorProto_DataType_FLOAT:
      return *init.data<float>();
    case ONNX_NAMESPACE::TensorProto_DataType_FLOAT16:
      return static_cast<float>(*init.data<MLFloat16>());
    default:
      return std::nullopt;
  }
}

// Peels a single-consumer scalar Mul/Div node if present, multiplying its scalar factor into `scale`.
// Returns the peeled scale node (or nullptr if not a scalar Mul/Div) and updates `input_arg` to the data input.
const Node* TryPeelScalarScale(const Graph& graph, const NodeArg*& input_arg, float& scale) {
  const Node* node = graph.GetProducerNode(input_arg->Name());
  if (node == nullptr ||
      (!graph_utils::IsSupportedOptypeVersionAndDomain(*node, "Div", kBinaryVersions) &&
       !graph_utils::IsSupportedOptypeVersionAndDomain(*node, "Mul", kBinaryVersions)) ||
      !optimizer_utils::CheckOutputEdges(graph, *node, 1)) {
    return nullptr;
  }
  const bool is_div = node->OpType() == "Div";
  int scalar_index = 1;
  std::optional<float> value = GetScalarConstant(graph, *node->InputDefs()[1]);
  if (!value.has_value() && !is_div) {
    scalar_index = 0;
    value = GetScalarConstant(graph, *node->InputDefs()[0]);
  }
  if (!value.has_value() || *value == 0.0f || !std::isfinite(*value)) {
    return nullptr;
  }
  const float factor = is_div ? 1.0f / *value : *value;
  if (!std::isfinite(factor) || factor == 0.0f || std::abs(factor) > 1.0f) {
    return nullptr;
  }
  const float new_scale = scale * factor;
  if (!std::isfinite(new_scale) || new_scale == 0.0f) {
    return nullptr;
  }
  scale = new_scale;
  input_arg = node->InputDefs()[1 - scalar_index];
  return node;
}

bool AreDimsEqual(const ONNX_NAMESPACE::TensorShapeProto_Dimension& a,
                  const ONNX_NAMESPACE::TensorShapeProto_Dimension& b) {
  if (utils::HasDimValue(a) && utils::HasDimValue(b)) {
    return a.dim_value() == b.dim_value();
  }
  if (utils::HasDimParam(a) && utils::HasDimParam(b)) {
    return a.dim_param() == b.dim_param();
  }
  return false;
}

// Adds an edge from the producer of `arg` (if any) to `dst_node` at `dst_input_idx`.
void AddProducerEdge(Graph& graph, const NodeArg* arg, Node& dst_node, int dst_input_idx) {
  const Node* producer = graph.GetProducerNode(arg->Name());
  if (producer == nullptr) {
    return;
  }
  const auto& out_defs = producer->OutputDefs();
  for (size_t i = 0; i < out_defs.size(); ++i) {
    if (out_defs[i] == arg) {
      graph.AddEdge(producer->Index(), dst_node.Index(), static_cast<int>(i), dst_input_idx);
      return;
    }
  }
}

NodeArg& AddInt64ShapeInitializer(Graph& graph, const std::string& base_name,
                                  gsl::span<const int64_t> dims) {
  ONNX_NAMESPACE::TensorProto shape_proto;
  shape_proto.set_name(graph.GenerateNodeArgName(base_name));
  shape_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  shape_proto.add_dims(static_cast<int64_t>(dims.size()));
  utils::SetRawDataInTensorProto(shape_proto, dims.data(), dims.size() * sizeof(int64_t));
  return graph_utils::AddInitializerWithOrtValue(graph, shape_proto);
}

// Checks whether `node` is a single-consumer `Transpose(perm)` of a 4D `[S, 1, N, H]` tensor
// (PyTorch `nn.MultiheadAttention` SBNH layout with static batch == 1).
const Node* MatchBatch1SbnhTranspose(const Graph& graph, const NodeArg* arg, const std::vector<int64_t>& perm,
                                     const NodeArg*& sbnh_arg, int64_t& num_heads, int64_t& head_size) {
  const Node* transpose = graph.GetProducerNode(arg->Name());
  if (transpose == nullptr || !IsTransposeWithPerm(*transpose, perm) ||
      !optimizer_utils::CheckOutputEdges(graph, *transpose, 1)) {
    return nullptr;
  }
  const NodeArg* in_arg = transpose->InputDefs()[0];
  const auto* in_shape = in_arg->Shape();
  if (in_shape == nullptr || in_shape->dim_size() != 4 ||
      !utils::HasDimValue(in_shape->dim(1)) || in_shape->dim(1).dim_value() != 1 ||
      !utils::HasDimValue(in_shape->dim(2)) || in_shape->dim(2).dim_value() <= 0 ||
      !utils::HasDimValue(in_shape->dim(3)) || in_shape->dim(3).dim_value() <= 0) {
    return nullptr;
  }
  sbnh_arg = in_arg;
  num_heads = in_shape->dim(2).dim_value();
  head_size = in_shape->dim(3).dim_value();
  return transpose;
}

// Matches general 4D BNSH SDPA (including post-RoPE BS-RoFormer and PyTorch nn.MultiheadAttention
// with SBNH B==1 layout such as HTDemucs) and rewrites it to com.microsoft::MultiHeadAttention.
bool TryFuse4DSdpa(Graph& graph, Node& softmax, const Node& qk_matmul, const Node* post_scale_node,
                   float scale, Node& pv_matmul, NodeArg*& bsd_shape_arg, const logging::Logger& logger) {
  if (graph.NodeProducesGraphOutput(pv_matmul)) {
    return false;
  }

  const NodeArg* q_arg = qk_matmul.InputDefs()[0];
  const NodeArg* k_t_arg = qk_matmul.InputDefs()[1];
  const NodeArg* v_arg = pv_matmul.InputDefs()[1];

  // Peel optional pre-MatMul scalar scaling on Q and/or K (e.g. PyTorch nn.MultiheadAttention scales both by d^-0.25).
  const Node* q_scale_node = TryPeelScalarScale(graph, q_arg, scale);
  const Node* k_scale_node = TryPeelScalarScale(graph, k_t_arg, scale);

  if (!std::isfinite(scale) || scale == 0.0f || std::abs(scale) > 1.0f) {
    return false;
  }

  // Check element type consistency (FLOAT or FLOAT16).
  const auto* q_type = q_arg->TypeAsProto();
  const auto* k_t_type = k_t_arg->TypeAsProto();
  const auto* v_type = v_arg->TypeAsProto();
  if (q_type == nullptr || !q_type->has_tensor_type() ||
      k_t_type == nullptr || !k_t_type->has_tensor_type() ||
      v_type == nullptr || !v_type->has_tensor_type()) {
    return false;
  }
  const int32_t elem_type = q_type->tensor_type().elem_type();
  if ((elem_type != ONNX_NAMESPACE::TensorProto_DataType_FLOAT &&
       elem_type != ONNX_NAMESPACE::TensorProto_DataType_FLOAT16) ||
      k_t_type->tensor_type().elem_type() != elem_type ||
      v_type->tensor_type().elem_type() != elem_type) {
    return false;
  }
  // FlashAttention converts uniforms.alpha to the input element type before scaling Q.
  // Reject folded scales that underflow to zero or subnormal (which GPUs may flush to zero) in the
  // input type (e.g. two 2^-13 FLOAT16 pre-scales -> 2^-26, or two 2^-65 FLOAT32 pre-scales -> 2^-130),
  // which would zero all logits and make attention uniform.
  constexpr float kMinNormalFloat16 = 6.103515625e-5f;  // 2^-14
  if (elem_type == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16) {
    if (MLFloat16(scale).ToFloat() == 0.0f || std::abs(scale) < kMinNormalFloat16) {
      return false;
    }
  } else if (std::abs(scale) < std::numeric_limits<float>::min()) {
    return false;
  }

  // All 3 MatMul operands must have inferred 4D shapes:
  //   Q:   [B, N, Sq, H]
  //   K^T: [B, N, H, Sk]
  //   V:   [B, N, Sk, H]
  const auto* q_shape = q_arg->Shape();
  const auto* k_t_shape = k_t_arg->Shape();
  const auto* v_shape = v_arg->Shape();
  if (q_shape == nullptr || q_shape->dim_size() != 4 ||
      k_t_shape == nullptr || k_t_shape->dim_size() != 4 ||
      v_shape == nullptr || v_shape->dim_size() != 4) {
    return false;
  }

  // Validate static num_heads and head_size, and matching batch / kv_seq dims.
  if (!utils::HasDimValue(q_shape->dim(1)) || !utils::HasDimValue(q_shape->dim(3)) ||
      !utils::HasDimValue(k_t_shape->dim(1)) || !utils::HasDimValue(k_t_shape->dim(2)) ||
      !utils::HasDimValue(v_shape->dim(1)) || !utils::HasDimValue(v_shape->dim(3))) {
    return false;
  }
  const int64_t num_heads = q_shape->dim(1).dim_value();
  const int64_t head_size = q_shape->dim(3).dim_value();
  if (num_heads <= 0 || head_size <= 0 ||
      k_t_shape->dim(1).dim_value() != num_heads || v_shape->dim(1).dim_value() != num_heads ||
      k_t_shape->dim(2).dim_value() != head_size || v_shape->dim(3).dim_value() != head_size) {
    return false;
  }
  if (!AreDimsEqual(q_shape->dim(0), k_t_shape->dim(0)) ||
      !AreDimsEqual(q_shape->dim(0), v_shape->dim(0)) ||
      !AreDimsEqual(k_t_shape->dim(3), v_shape->dim(2))) {
    return false;
  }
  // Reject statically empty batch or KV sequence dims (WebGPU FlashAttention assumes non-empty dispatch/KV).
  if ((utils::HasDimValue(q_shape->dim(0)) && q_shape->dim(0).dim_value() <= 0) ||
      (utils::HasDimValue(k_t_shape->dim(3)) && k_t_shape->dim(3).dim_value() <= 0)) {
    return false;
  }

  // Mirror WebGPU dense FlashAttention prefill guards.
  if (num_heads > 256 || head_size % 8 != 0) {
    return false;
  }
  const int64_t element_size = elem_type == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16 ? 2 : 4;
  if (2 * 16 * head_size * element_size > 16384) {
    return false;
  }
  if (utils::HasDimValue(q_shape->dim(2)) && q_shape->dim(2).dim_value() < 32) {
    return false;
  }
  const bool is_static_batch_1 = utils::HasDimValue(q_shape->dim(0)) && q_shape->dim(0).dim_value() == 1;

  // K^T must be produced by a single-consumer Transpose so we can recover K without inserting an extra Transpose.
  const NodeArg* k_bnsh_arg = nullptr;
  const NodeArg* k_sbnh_arg = nullptr;
  const Node* k_transpose = graph.GetProducerNode(k_t_arg->Name());
  if (k_transpose == nullptr || !optimizer_utils::CheckOutputEdges(graph, *k_transpose, 1)) {
    return false;
  }
  if (IsTransposeWithPerm(*k_transpose, {0, 1, 3, 2})) {
    k_bnsh_arg = k_transpose->InputDefs()[0];
  } else if (is_static_batch_1) {
    int64_t kh = 0, kd = 0;
    if (MatchBatch1SbnhTranspose(graph, k_t_arg, {1, 2, 3, 0}, k_sbnh_arg, kh, kd) == nullptr ||
        kh != num_heads || kd != head_size) {
      return false;
    }
  } else {
    return false;
  }

  // Check if Q or V can bypass an upstream Transpose.
  const NodeArg* q_bsnh_arg = nullptr;
  const NodeArg* q_sbnh_arg = nullptr;
  const Node* q_transpose = graph.GetProducerNode(q_arg->Name());
  if (q_transpose != nullptr && optimizer_utils::CheckOutputEdges(graph, *q_transpose, 1)) {
    if (IsTransposeWithPerm(*q_transpose, {0, 2, 1, 3})) {
      q_bsnh_arg = q_transpose->InputDefs()[0];
    } else if (is_static_batch_1) {
      int64_t qh = 0, qd = 0;
      if (MatchBatch1SbnhTranspose(graph, q_arg, {1, 2, 0, 3}, q_sbnh_arg, qh, qd) != nullptr &&
          qh == num_heads && qd == head_size) {
        // Matched SBNH B==1 transpose.
      } else {
        q_transpose = nullptr;
      }
    } else {
      q_transpose = nullptr;
    }
  } else {
    q_transpose = nullptr;
  }

  const NodeArg* v_sbnh_arg = nullptr;
  const Node* v_transpose = nullptr;
  if (k_sbnh_arg != nullptr) {
    int64_t vh = 0, vd = 0;
    v_transpose = MatchBatch1SbnhTranspose(graph, v_arg, {1, 2, 0, 3}, v_sbnh_arg, vh, vd);
    if (v_transpose == nullptr || vh != num_heads || vd != head_size) {
      // Fall back to keeping V in BNSH only if K is also BNSH; here K is SBNH, so require matching V SBNH.
      return false;
    }
  }

  // Check if downstream of pv_matmul has a fusable Transpose -> Reshape.
  Node* out_transpose = nullptr;
  if (optimizer_utils::CheckOutputEdges(graph, pv_matmul, 1)) {
    Node* candidate = graph.GetNode(pv_matmul.OutputNodesBegin()->Index());
    if (candidate != nullptr && optimizer_utils::CheckOutputEdges(graph, *candidate, 1) &&
        (IsTransposeWithPerm(*candidate, {0, 2, 1, 3}) ||
         (is_static_batch_1 && IsTransposeWithPerm(*candidate, {2, 0, 1, 3})))) {
      const Node* out_reshape = graph.GetNode(candidate->OutputNodesBegin()->Index());
      InlinedVector<int64_t> out_shape;
      if (out_reshape != nullptr && IsReshapeWithoutAllowZero(*out_reshape) &&
          out_reshape->InputDefs()[0] == candidate->OutputDefs()[0] &&
          GetConstantShape(graph, *out_reshape, out_shape)) {
        bool valid_reshape = true;
        // For Transpose(2,0,1,3) on B==1, output is [Sq, 1, N, H] while MHA outputs [1, Sq, N*H],
        // so even index 0/1 '0' dims would copy the wrong dim; disallow any '0' dim in that case.
        const size_t zero_check_start = IsTransposeWithPerm(*candidate, {0, 2, 1, 3}) ? 2 : 0;
        for (size_t i = zero_check_start; i < out_shape.size(); ++i) {
          if (out_shape[i] == 0) {
            valid_reshape = false;
            break;
          }
        }
        if (valid_reshape) {
          out_transpose = candidate;
        }
      }
    }
  }

  // Verify EP consistency across every node we will remove.
  const auto& provider = softmax.GetExecutionProviderType();
  for (const Node* node : {&qk_matmul, post_scale_node, q_scale_node, k_scale_node,
                           static_cast<const Node*>(&pv_matmul), k_transpose, q_transpose, v_transpose,
                           static_cast<const Node*>(out_transpose)}) {
    if (node != nullptr && node->GetExecutionProviderType() != provider) {
      return false;
    }
  }

  ONNX_NAMESPACE::TypeProto tensor_type;
  tensor_type.mutable_tensor_type()->set_elem_type(elem_type);

  auto get_bsd_shape_arg = [&]() -> NodeArg* {
    if (bsd_shape_arg == nullptr) {
      const std::array<int64_t, 3> bsd_shape{0, 0, -1};
      bsd_shape_arg = &AddInt64ShapeInitializer(graph, "mha_fusion_bsd_shape", bsd_shape);
    }
    return bsd_shape_arg;
  };

  auto add_reshape = [&](const NodeArg* src_arg, NodeArg* shape_arg, const std::string& suffix) -> Node& {
    NodeArg* mutable_src = graph.GetNodeArg(src_arg->Name());
    NodeArg& dst_arg = graph.GetOrCreateNodeArg(graph.GenerateNodeArgName(src_arg->Name() + suffix), &tensor_type);
    Node& node = graph.AddNode(graph.GenerateNodeName(softmax.Name() + suffix), "Reshape",
                               "Reshape for MultiHeadAttention fusion", {mutable_src, shape_arg}, {&dst_arg});
    node.SetExecutionProviderType(provider);
    AddProducerEdge(graph, src_arg, node, 0);
    return node;
  };

  auto add_transpose_0213 = [&](const NodeArg* src_arg, const std::string& suffix) -> Node& {
    NodeArg* mutable_src = graph.GetNodeArg(src_arg->Name());
    NodeArg& dst_arg = graph.GetOrCreateNodeArg(graph.GenerateNodeArgName(src_arg->Name() + suffix), &tensor_type);
    Node& node = graph.AddNode(graph.GenerateNodeName(softmax.Name() + suffix), "Transpose",
                               "Transpose for MultiHeadAttention fusion", {mutable_src}, {&dst_arg});
    node.AddAttribute("perm", std::vector<int64_t>{0, 2, 1, 3});
    node.SetExecutionProviderType(provider);
    AddProducerEdge(graph, src_arg, node, 0);
    return node;
  };

  // Build Q in 3D [B, Sq, N*H].
  NodeArg* mha_q_arg = nullptr;
  NodeArg* sbnh_bsd_shape_arg = nullptr;
  auto get_sbnh_bsd_shape_arg = [&]() -> NodeArg* {
    if (sbnh_bsd_shape_arg == nullptr) {
      const std::array<int64_t, 3> sbnh_bsd_shape{1, -1, num_heads * head_size};
      sbnh_bsd_shape_arg = &AddInt64ShapeInitializer(graph, "mha_fusion_b1_bsd_shape", sbnh_bsd_shape);
    }
    return sbnh_bsd_shape_arg;
  };

  if (q_bsnh_arg != nullptr) {
    mha_q_arg = add_reshape(q_bsnh_arg, get_bsd_shape_arg(), "/MhaQBsd").MutableOutputDefs()[0];
  } else if (q_sbnh_arg != nullptr) {
    mha_q_arg = add_reshape(q_sbnh_arg, get_sbnh_bsd_shape_arg(), "/MhaQBsd").MutableOutputDefs()[0];
  } else {
    Node& q_tr = add_transpose_0213(q_arg, "/MhaQTranspose");
    mha_q_arg = add_reshape(q_tr.OutputDefs()[0], get_bsd_shape_arg(), "/MhaQBsd").MutableOutputDefs()[0];
  }

  // Build K and V: either both 4D BNSH (zero-copy via FlashAttention) or both 3D BSD (B==1 SBNH).
  NodeArg* mha_k_arg = nullptr;
  NodeArg* mha_v_arg = nullptr;
  if (k_bnsh_arg != nullptr) {
    mha_k_arg = graph.GetNodeArg(k_bnsh_arg->Name());
    mha_v_arg = graph.GetNodeArg(v_arg->Name());
  } else {
    mha_k_arg = add_reshape(k_sbnh_arg, get_sbnh_bsd_shape_arg(), "/MhaKBsd").MutableOutputDefs()[0];
    mha_v_arg = add_reshape(v_sbnh_arg, get_sbnh_bsd_shape_arg(), "/MhaVBsd").MutableOutputDefs()[0];
  }

  NodeArg& mha_output = graph.GetOrCreateNodeArg(graph.GenerateNodeArgName("mha_fusion_output"), &tensor_type);
  Node& mha = graph.AddNode(graph.GenerateNodeName(softmax.Name() + "/MultiHeadAttention"), "MultiHeadAttention",
                            "Fused scaled dot-product attention",
                            {mha_q_arg, mha_k_arg, mha_v_arg}, {&mha_output}, nullptr, kMSDomain);
  mha.AddAttribute("num_heads", num_heads);
  mha.AddAttribute("scale", scale);
  mha.SetExecutionProviderType(provider);
  AddProducerEdge(graph, mha_q_arg, mha, 0);
  AddProducerEdge(graph, mha_k_arg, mha, 1);
  AddProducerEdge(graph, mha_v_arg, mha, 2);

  if (out_transpose != nullptr) {
    graph_utils::ReplaceDownstreamNodeInput(graph, *out_transpose, 0, mha, 0);
  } else {
    const std::array<int64_t, 4> bsnh_shape{0, 0, num_heads, head_size};
    NodeArg& bsnh_shape_arg = AddInt64ShapeInitializer(graph, "mha_fusion_bsnh_shape", bsnh_shape);
    Node& out_bsnh = add_reshape(mha.OutputDefs()[0], &bsnh_shape_arg, "/MhaOutBsnh");
    Node& out_bnsh = add_transpose_0213(out_bsnh.OutputDefs()[0], "/MhaOutBnsh");
    graph_utils::ReplaceDownstreamNodeInput(graph, pv_matmul, 0, out_bnsh, 0);
  }

  InlinedVector<NodeIndex> nodes_to_remove{qk_matmul.Index(), softmax.Index(), pv_matmul.Index(), k_transpose->Index()};
  if (post_scale_node != nullptr) nodes_to_remove.push_back(post_scale_node->Index());
  if (q_scale_node != nullptr) nodes_to_remove.push_back(q_scale_node->Index());
  if (k_scale_node != nullptr) nodes_to_remove.push_back(k_scale_node->Index());
  if (q_transpose != nullptr) nodes_to_remove.push_back(q_transpose->Index());
  if (v_transpose != nullptr) nodes_to_remove.push_back(v_transpose->Index());
  if (out_transpose != nullptr) nodes_to_remove.push_back(out_transpose->Index());

  graph.NotifyNodeReplacement(nodes_to_remove, mha.Index());
  for (NodeIndex index : nodes_to_remove) {
    Node* node = graph.GetNode(index);
    graph_utils::RemoveNodeOutputEdges(graph, *node);
    graph.RemoveNode(index);
  }

  LOGS(logger, VERBOSE) << "MultiHeadAttentionFusion: fused 4D SDPA at " << mha.Name();
  return true;
}

// Matches `Reshape[*,*,N,H] -> Transpose(perm)` feeding `consumer` at `input_index`.
const Node* MatchHeadSplit(const Graph& graph, const Node& consumer, int input_index, const std::vector<int64_t>& perm,
                           int64_t& num_heads, int64_t& head_size, const Node*& reshape) {
  const Node* transpose = graph_utils::GetInputNode(consumer, input_index);
  if (transpose == nullptr || !IsTransposeWithPerm(*transpose, perm) ||
      !optimizer_utils::CheckOutputEdges(graph, *transpose, 1)) {
    return nullptr;
  }

  reshape = graph_utils::GetInputNode(*transpose, 0);
  if (reshape == nullptr || !IsReshapeWithoutAllowZero(*reshape)) {
    return nullptr;
  }

  InlinedVector<int64_t> shape;
  if (!GetConstantShape(graph, *reshape, shape) || shape.size() != 4 || shape[2] <= 0 || shape[3] <= 0) {
    return nullptr;
  }

  num_heads = shape[2];
  head_size = shape[3];
  return transpose;
}

bool HasRankAtMost(const NodeArg& arg, int rank) {
  const auto* shape = arg.Shape();
  return shape != nullptr && shape->dim_size() <= rank;
}

// Walks up from a head-split Reshape through an optional bias Add and a MatMul to the tensor the projection reads, and
// returns the projection's output width. Only projections whose output shape is fixed by that tensor and the width are
// followed: a 2D constant weight with a static output dim and a bias of rank 1 or less, since higher-rank constants
// could broadcast new leading dims. The width is taken after the Add, which broadcasts a width-1 weight output to the
// bias length; it comes from the constants because the inferred shapes are often missing with dynamic axes. Gemm
// projections are not followed: the MatMulAddFusion that produces them requires static shapes, whose batch dims are
// compared directly.
const NodeArg* GetProjectionSource(const Graph& graph, const Node& head_split_reshape, int64_t& width) {
  const Node* node = graph_utils::GetInputNode(head_split_reshape, 0);
  int64_t bias_length = 1;
  if (node != nullptr && node->OpType() == "Add" && node->InputDefs().size() == 2) {
    const int data_index = graph_utils::IsConstantInitializer(graph, node->InputDefs()[1]->Name(), true) ? 0 : 1;
    const NodeArg& bias = *node->InputDefs()[1 - data_index];
    if (!graph_utils::IsConstantInitializer(graph, bias.Name(), true) || !HasRankAtMost(bias, 1)) {
      return nullptr;
    }
    const auto& bias_shape = *bias.Shape();
    if (bias_shape.dim_size() == 1) {
      if (!utils::HasDimValue(bias_shape.dim(0))) {
        return nullptr;
      }
      bias_length = bias_shape.dim(0).dim_value();
    }
    node = graph_utils::GetInputNode(*node, data_index);
  }
  if (node == nullptr || !graph_utils::IsSupportedOptypeVersionAndDomain(*node, "MatMul", kMatMulVersions)) {
    return nullptr;
  }
  const NodeArg& weight = *node->InputDefs()[1];
  const auto* weight_shape = weight.Shape();
  if (!graph_utils::IsConstantInitializer(graph, weight.Name(), true) || weight_shape == nullptr ||
      weight_shape->dim_size() != 2 || !utils::HasDimValue(weight_shape->dim(1))) {
    return nullptr;
  }
  // Broadcasting only allows equal sizes or a size of 1, so the larger one is the width after the Add.
  width = std::max(weight_shape->dim(1).dim_value(), bias_length);
  return node->InputDefs()[0];
}

// Whether two head-split Reshapes produce the same batch dim. Statically comparable inferred dims decide it. When
// they are unknown (dynamic axes), it still holds if both Reshapes provably see the same input shape and use the same
// shape: they project the same tensor to the same width through shape-preserving projections, as in self-attention.
// That covers a -1 in the shape too, which otherwise absorbs a projection width that can differ between Q, K and V.
bool HaveSameBatchDim(const Graph& graph, const Node& a, const Node& b) {
  const auto* a_shape = a.OutputDefs()[0]->Shape();
  const auto* b_shape = b.OutputDefs()[0]->Shape();
  if (a_shape != nullptr && b_shape != nullptr && a_shape->dim_size() == 4 && b_shape->dim_size() == 4) {
    const auto& a_dim = a_shape->dim(0);
    const auto& b_dim = b_shape->dim(0);
    if (utils::HasDimValue(a_dim) && utils::HasDimValue(b_dim)) {
      return a_dim.dim_value() == b_dim.dim_value();
    }
    if (utils::HasDimParam(a_dim) && utils::HasDimParam(b_dim) && a_dim.dim_param() == b_dim.dim_param()) {
      return true;
    }
  }

  int64_t a_width = 0;
  int64_t b_width = 0;
  const NodeArg* a_source = GetProjectionSource(graph, a, a_width);
  if (a_source == nullptr || a_source != GetProjectionSource(graph, b, b_width) || a_width != b_width) {
    return false;
  }
  InlinedVector<int64_t> a_dims, b_dims;
  return GetConstantShape(graph, a, a_dims) && GetConstantShape(graph, b, b_dims) && a_dims == b_dims;
}

bool TryFuse(Graph& graph, Node& softmax, const InlinedHashSet<std::string_view>& compatible_eps,
             NodeArg*& bsd_shape_arg, const logging::Logger& logger) {
  if (!graph_utils::IsSupportedOptypeVersionAndDomain(softmax, "Softmax", {1, 11, 13}) ||
      !graph_utils::IsSupportedProvider(softmax, compatible_eps) ||
      !optimizer_utils::CheckOutputEdges(graph, softmax, 1)) {
    return false;
  }

  // Before opset 13 Softmax coerces the input to 2D at `axis` (default 1), so only the last axis of the 4D score
  // tensor matches MultiHeadAttention.
  const auto* axis_attr = graph_utils::GetNodeAttribute(softmax, "axis");
  const int64_t axis = axis_attr != nullptr ? axis_attr->i() : (softmax.SinceVersion() >= 13 ? -1 : 1);
  if (axis != -1 && axis != 3) {
    return false;
  }

  float scale = 1.0f;
  const Node* scale_node = nullptr;
  const Node* qk_matmul = graph_utils::GetInputNode(softmax, 0);
  if (qk_matmul != nullptr &&
      (graph_utils::IsSupportedOptypeVersionAndDomain(*qk_matmul, "Div", kBinaryVersions) ||
       graph_utils::IsSupportedOptypeVersionAndDomain(*qk_matmul, "Mul", kBinaryVersions))) {
    scale_node = qk_matmul;
    const bool is_div = scale_node->OpType() == "Div";
    if (!optimizer_utils::CheckOutputEdges(graph, *scale_node, 1)) {
      return false;
    }
    // For Mul the scalar may be either operand; for Div it must be the divisor.
    int scalar_index = 1;
    std::optional<float> value = GetScalarConstant(graph, *scale_node->InputDefs()[1]);
    if (!value.has_value() && !is_div) {
      scalar_index = 0;
      value = GetScalarConstant(graph, *scale_node->InputDefs()[0]);
    }
    if (!value.has_value() || *value == 0.0f || !std::isfinite(*value)) {
      return false;
    }
    scale = is_div ? 1.0f / *value : *value;
    // A tiny divisor's reciprocal can overflow. A zero scale can only come from an infinite divisor, which is already
    // rejected, but it must never be emitted: MultiHeadAttention reads scale 0 as the default 1/sqrt(head_size).
    if (!std::isfinite(scale) || scale == 0.0f) {
      return false;
    }
    qk_matmul = graph_utils::GetInputNode(*scale_node, 1 - scalar_index);
  }

  if (qk_matmul == nullptr || !graph_utils::IsSupportedOptypeVersionAndDomain(*qk_matmul, "MatMul", kMatMulVersions) ||
      !optimizer_utils::CheckOutputEdges(graph, *qk_matmul, 1)) {
    return false;
  }

  Node* pv_matmul = graph.GetNode(softmax.OutputNodesBegin()->Index());
  if (pv_matmul == nullptr || !graph_utils::IsSupportedOptypeVersionAndDomain(*pv_matmul, "MatMul", kMatMulVersions) ||
      pv_matmul->InputDefs()[0] != softmax.OutputDefs()[0]) {
    return false;
  }

  // First try the existing ViT head-split pattern (which requires single-consumer pv_matmul -> Transpose(0,2,1,3) -> Reshape).
  Node* out_transpose = optimizer_utils::CheckOutputEdges(graph, *pv_matmul, 1)
                            ? graph.GetNode(pv_matmul->OutputNodesBegin()->Index())
                            : nullptr;
  if (out_transpose == nullptr || !IsTransposeWithPerm(*out_transpose, {0, 2, 1, 3}) ||
      !optimizer_utils::CheckOutputEdges(graph, *out_transpose, 1)) {
    return TryFuse4DSdpa(graph, softmax, *qk_matmul, scale_node, scale, *pv_matmul, bsd_shape_arg, logger);
  }

  // The output Reshape is kept and now reads the [B, S, N*H] MultiHeadAttention output instead of the
  // [B, S, N, H] Transpose output. Both tensors hold the same elements in the same order, so explicit dims and -1
  // keep their meaning, but a 0 copies the input dim at that index, which only matches for the two leading dims.
  // The shape therefore has to be a constant without zeros past index 1.
  const Node* out_reshape = graph.GetNode(out_transpose->OutputNodesBegin()->Index());
  InlinedVector<int64_t> out_shape;
  if (out_reshape == nullptr || !IsReshapeWithoutAllowZero(*out_reshape) ||
      out_reshape->InputDefs()[0] != out_transpose->OutputDefs()[0] ||
      !GetConstantShape(graph, *out_reshape, out_shape)) {
    return TryFuse4DSdpa(graph, softmax, *qk_matmul, scale_node, scale, *pv_matmul, bsd_shape_arg, logger);
  }
  for (size_t i = 2; i < out_shape.size(); ++i) {
    if (out_shape[i] == 0) {
      return TryFuse4DSdpa(graph, softmax, *qk_matmul, scale_node, scale, *pv_matmul, bsd_shape_arg, logger);
    }
  }

  int64_t q_heads = 0, q_head_size = 0, k_heads = 0, k_head_size = 0, v_heads = 0, v_head_size = 0;
  const Node *q_reshape = nullptr, *k_reshape = nullptr, *v_reshape = nullptr;
  const Node* q_transpose = MatchHeadSplit(graph, *qk_matmul, 0, {0, 2, 1, 3}, q_heads, q_head_size, q_reshape);
  const Node* k_transpose = MatchHeadSplit(graph, *qk_matmul, 1, {0, 2, 3, 1}, k_heads, k_head_size, k_reshape);
  const Node* v_transpose = MatchHeadSplit(graph, *pv_matmul, 1, {0, 2, 1, 3}, v_heads, v_head_size, v_reshape);
  if (q_transpose == nullptr || k_transpose == nullptr || v_transpose == nullptr) {
    return TryFuse4DSdpa(graph, softmax, *qk_matmul, scale_node, scale, *pv_matmul, bsd_shape_arg, logger);
  }
  // Unequal head counts also cover multi-query attention, where K/V have one head that MatMul broadcasts.
  if (q_heads != k_heads || q_heads != v_heads || q_head_size != k_head_size || q_head_size != v_head_size) {
    LOGS(logger, VERBOSE) << "MultiHeadAttentionFusion[" << softmax.Name() << "]: mismatched Q/K/V head shapes";
    return false;
  }
  // MatMul broadcasts the batch dim, but MultiHeadAttention requires Q, K and V to share it.
  if (!HaveSameBatchDim(graph, *q_reshape, *k_reshape) || !HaveSameBatchDim(graph, *q_reshape, *v_reshape)) {
    return false;
  }

  const auto* q_type = q_reshape->OutputDefs()[0]->TypeAsProto();
  if (q_type == nullptr || !q_type->has_tensor_type() ||
      (q_type->tensor_type().elem_type() != ONNX_NAMESPACE::TensorProto_DataType_FLOAT &&
       q_type->tensor_type().elem_type() != ONNX_NAMESPACE::TensorProto_DataType_FLOAT16)) {
    return false;
  }
  // The WebGPU kernel multiplies Q by the scale in the input type before the dot product, whereas the original graph
  // scales the logits. A scale above 1 can overflow there even when the logits are finite; one of at most 1 cannot.
  if (std::abs(scale) > 1.0f) {
    return false;
  }

  // The remaining checks keep the fused node on the WebGPU kernel's dense FlashAttention prefill path. Its fallbacks
  // are slower than the unfused graph, and the non-flash one does not support graph capture. They mirror kernel logic
  // in contrib_ops/webgpu/bert/flash_attention.cc and contrib_ops/cpu/bert/multihead_attention_helper.h, so keep them
  // in sync with the functions named below.
  // multihead_attention_helper::CheckInputs rejects more heads than maxComputeInvocationsPerWorkgroup, whose
  // guaranteed minimum is 256.
  if (q_heads > 256) {
    return false;
  }
  // CanApplyFlashAttention requires a head size that is a multiple of 8 on every adapter.
  if (q_head_size % 8 != 0) {
    return false;
  }
  // CanApplyDensePrefill needs K/V tiles of 16 keys to fit in the 16 KB of workgroup storage every adapter
  // guarantees (DensePrefillFitsWorkgroupStorage, SelectDensePrefillMaxKStep). That matches the kernel except on
  // Qualcomm, whose extra output tile can exceed 16 KB on 16 KB adapters; the adapter is
  // unknown here, and missing dense prefill only costs speed, so the bound is not tightened for that case.
  const int64_t element_size =
      q_type->tensor_type().elem_type() == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16 ? 2 : 4;
  if (2 * 16 * q_head_size * element_size > 16384) {
    return false;
  }
  // CanApplyDensePrefill sends queries shorter than 32 to the split-reduce decode kernel, and they leave only a small
  // score tensor to avoid.
  // A symbolic query length cannot be checked here, so it is fused.
  const auto* q_bnsh_shape = q_transpose->OutputDefs()[0]->Shape();
  if (q_bnsh_shape != nullptr && q_bnsh_shape->dim_size() == 4 && utils::HasDimValue(q_bnsh_shape->dim(2)) &&
      q_bnsh_shape->dim(2).dim_value() < 32) {
    return false;
  }

  const auto& provider = softmax.GetExecutionProviderType();
  for (const Node* node : {qk_matmul, scale_node, static_cast<const Node*>(pv_matmul),
                           static_cast<const Node*>(out_transpose), q_transpose, k_transpose, v_transpose,
                           q_reshape, k_reshape, v_reshape, out_reshape}) {
    if (node != nullptr && node->GetExecutionProviderType() != provider) {
      return false;
    }
  }

  if (bsd_shape_arg == nullptr) {
    ONNX_NAMESPACE::TensorProto shape_proto;
    shape_proto.set_name(graph.GenerateNodeArgName("mha_fusion_bsd_shape"));
    shape_proto.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
    shape_proto.add_dims(3);
    const std::array<int64_t, 3> bsd_shape{0, 0, -1};
    utils::SetRawDataInTensorProto(shape_proto, bsd_shape.data(), bsd_shape.size() * sizeof(int64_t));
    bsd_shape_arg = &graph_utils::AddInitializerWithOrtValue(graph, shape_proto);
  }

  // Only the element type is set; shape inference fills in the shapes when the graph is resolved.
  ONNX_NAMESPACE::TypeProto tensor_type;
  tensor_type.mutable_tensor_type()->set_elem_type(q_type->tensor_type().elem_type());

  auto add_to_bsd = [&](const Node& reshape) -> Node& {
    NodeArg* bsnh = graph.GetNode(reshape.Index())->MutableOutputDefs()[0];
    NodeArg& bsd = graph.GetOrCreateNodeArg(graph.GenerateNodeArgName(bsnh->Name() + "_bsd"), &tensor_type);
    Node& node = graph.AddNode(graph.GenerateNodeName(reshape.Name() + "/MhaBsd"), "Reshape",
                               "Fold heads into the hidden dim for MultiHeadAttention", {bsnh, bsd_shape_arg}, {&bsd});
    node.SetExecutionProviderType(provider);
    graph.AddEdge(reshape.Index(), node.Index(), 0, 0);
    return node;
  };
  Node& q_bsd = add_to_bsd(*q_reshape);
  Node& k_bsd = add_to_bsd(*k_reshape);
  Node& v_bsd = add_to_bsd(*v_reshape);

  NodeArg& mha_output = graph.GetOrCreateNodeArg(graph.GenerateNodeArgName("mha_fusion_output"), &tensor_type);
  Node& mha = graph.AddNode(graph.GenerateNodeName(softmax.Name() + "/MultiHeadAttention"), "MultiHeadAttention",
                            "Fused scaled dot-product attention",
                            {q_bsd.MutableOutputDefs()[0], k_bsd.MutableOutputDefs()[0], v_bsd.MutableOutputDefs()[0]},
                            {&mha_output}, nullptr, kMSDomain);
  mha.AddAttribute("num_heads", q_heads);
  mha.AddAttribute("scale", scale);
  mha.SetExecutionProviderType(provider);
  graph.AddEdge(q_bsd.Index(), mha.Index(), 0, 0);
  graph.AddEdge(k_bsd.Index(), mha.Index(), 0, 1);
  graph.AddEdge(v_bsd.Index(), mha.Index(), 0, 2);

  graph_utils::ReplaceDownstreamNodeInput(graph, *out_transpose, 0, mha, 0);

  InlinedVector<NodeIndex> nodes_to_remove{q_transpose->Index(), k_transpose->Index(), v_transpose->Index(),
                                           qk_matmul->Index(), softmax.Index(), pv_matmul->Index(),
                                           out_transpose->Index()};
  if (scale_node != nullptr) {
    nodes_to_remove.push_back(scale_node->Index());
  }
  graph.NotifyNodeReplacement(nodes_to_remove, mha.Index());
  for (NodeIndex index : nodes_to_remove) {
    Node* node = graph.GetNode(index);
    graph_utils::RemoveNodeOutputEdges(graph, *node);
    graph.RemoveNode(index);
  }

  LOGS(logger, VERBOSE) << "MultiHeadAttentionFusion: fused attention at " << mha.Name();
  return true;
}

}  // namespace

Status MultiHeadAttentionFusion::ApplyImpl(Graph& graph, bool& modified, int graph_level,
                                           const logging::Logger& logger) const {
  GraphViewer graph_viewer(graph);
  const auto& node_topology_list = graph_viewer.GetNodesInTopologicalOrder();

  NodeArg* bsd_shape_arg = nullptr;
  int fused_count = 0;
  for (auto node_index : node_topology_list) {
    Node* node = graph.GetNode(node_index);
    if (node == nullptr) {
      continue;
    }

    ORT_RETURN_IF_ERROR(Recurse(*node, modified, graph_level, logger));

    if (TryFuse(graph, *node, GetCompatibleExecutionProviders(), bsd_shape_arg, logger)) {
      ++fused_count;
      modified = true;
    }
  }

  if (fused_count > 0) {
    LOGS(logger, INFO) << "Total fused MultiHeadAttention node count: " << fused_count;
  }

  return Status::OK();
}

}  // namespace onnxruntime
