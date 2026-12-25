// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/graph/graph_utils.h"
#include "core/graph/node_attr_utils.h"
#include "core/optimizer/graph_transformer_mgr.h"
#include "core/optimizer/matmul_nbits_mlp_fusion.h"
#include "core/optimizer/utils.h"
#include "core/providers/webgpu/webgpu_provider_options.h"
#include "core/session/onnxruntime_session_options_config_keys.h"

#include "test/util/include/asserts.h"
#include "test/util/include/default_providers.h"
#include "test/unittest_util/framework_test_utils.h"
#include "test/unittest_util/graph_transform_test_builder.h"
#include "test/optimizer/graph_transform_test_fixture.h"
#include "test/optimizer/webgpu_fusion_test_util.h"

#include "gtest/gtest.h"

namespace onnxruntime {
namespace test {

#if !defined(DISABLE_CONTRIB_OPS)

namespace {

constexpr const char* kExpectedActivation = "silu";

enum class NormAnchorKind {
  kSimplified,
  kSkipSimplified,
};

enum class SkipOutputKind {
  kNone,
  kGraphOutput,
};

enum class BiasKind {
  kWithBias,
  kNoBias,
};

// Selects the gate-activation subgraph emitted by the test builder.
//   kSilu      : gate -> Sigmoid -+
//                gate ------------+-> Mul -> final_mul
//   kQuickGelu : gate -> com.microsoft::QuickGelu(alpha=1.0) -> final_mul
//                (the shape QuickGeluFusion produces after PR #28410.)
enum class ActivationShape {
  kSilu,
  kQuickGelu,
};

enum class SkipNormVariant {
  kDefault,
  kWithBiasInput,
  kAxisZero,
};

void SetWebGpuProvider(Node& node) {
  node.SetExecutionProviderType(kWebGpuExecutionProvider);
}

NodeAttributes MakeMatMulNBitsAttrs(int64_t k, int64_t n, int64_t block_size, int64_t bits, int64_t accuracy_level) {
  NodeAttributes attrs;
  utils::SetNodeAttribute(utils::MakeAttribute("K", k), attrs);
  utils::SetNodeAttribute(utils::MakeAttribute("N", n), attrs);
  utils::SetNodeAttribute(utils::MakeAttribute("block_size", block_size), attrs);
  utils::SetNodeAttribute(utils::MakeAttribute("bits", bits), attrs);
  utils::SetNodeAttribute(utils::MakeAttribute("accuracy_level", accuracy_level), attrs);
  return attrs;
}

Status CheckMatMulNBitsMlpFusedGraphImpl(const Graph& graph, NormAnchorKind norm_anchor_kind) {
  const auto op_to_count = CountOpsInGraph(graph);
  if (OpCount(op_to_count, "com.microsoft.MatMulNBitsMlp") != 1 ||
      OpCount(op_to_count, "com.microsoft.MatMulNBits") != 0 ||
      OpCount(op_to_count, "SimplifiedLayerNormalization") != 0 ||
      OpCount(op_to_count, "com.microsoft.SkipSimplifiedLayerNormalization") != 0 ||
      OpCount(op_to_count, "Sigmoid") != 0 ||
      OpCount(op_to_count, "com.microsoft.QuickGelu") != 0 ||
      OpCount(op_to_count, "Mul") != 0) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Unexpected operator counts after MatMulNBitsMlpFusion.");
  }

  for (const auto& node : graph.Nodes()) {
    if (node.OpType() == "MatMulNBitsMlp") {
      ORT_RETURN_IF_NOT(node.Domain() == kMSDomain, "Fused node must be in com.microsoft domain.");
      ORT_RETURN_IF_NOT(node.GetExecutionProviderType() == kWebGpuExecutionProvider,
                        "Fused node must be assigned to WebGPU EP.");
      ORT_RETURN_IF_NOT(node.InputDefs().size() == 9u, "Fused node must have 9 inputs.");
      const bool has_skip = node.InputDefs()[1] != nullptr && !node.InputDefs()[1]->Name().empty();
      const bool has_norm_scale = node.InputDefs()[2] != nullptr && !node.InputDefs()[2]->Name().empty();
      ORT_RETURN_IF_NOT(has_skip == (norm_anchor_kind == NormAnchorKind::kSkipSimplified),
                        "Unexpected skip input presence on fused node.");
      ORT_RETURN_IF_NOT(has_norm_scale,
                        "Expected norm_scale input on fused node.");
      ORT_RETURN_IF_NOT(node.OutputDefs().size() == 1u,
                        "Non-passthrough fusion should expose only the Y output.");

      const auto* activation_attr = graph_utils::GetNodeAttribute(node, "activation");
      ORT_RETURN_IF_NOT(activation_attr != nullptr && activation_attr->s() == kExpectedActivation,
                        "Fused node must carry activation='silu'.");
    }
  }

  return Status::OK();
}

Status CheckMatMulNBitsMlpSimplifiedFusedGraph(const Graph& graph) {
  return CheckMatMulNBitsMlpFusedGraphImpl(graph, NormAnchorKind::kSimplified);
}

Status CheckMatMulNBitsMlpSkipFusedGraph(const Graph& graph) {
  return CheckMatMulNBitsMlpFusedGraphImpl(graph, NormAnchorKind::kSkipSimplified);
}

Status CheckMatMulNBitsMlpSkipOutputPassthroughFusedGraph(const Graph& graph) {
  const auto op_to_count = CountOpsInGraph(graph);
  if (OpCount(op_to_count, "com.microsoft.MatMulNBitsMlp") != 1 ||
      OpCount(op_to_count, "com.microsoft.MatMulNBits") != 0 ||
      OpCount(op_to_count, "SimplifiedLayerNormalization") != 0 ||
      OpCount(op_to_count, "com.microsoft.SkipSimplifiedLayerNormalization") != 0 ||
      OpCount(op_to_count, "Sigmoid") != 0 ||
      OpCount(op_to_count, "com.microsoft.QuickGelu") != 0 ||
      OpCount(op_to_count, "Mul") != 0) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                           "Unexpected operator counts after MatMulNBitsMlpFusion with skip output passthrough.");
  }

  bool found_fused_node = false;
  for (const auto& node : graph.Nodes()) {
    if (node.OpType() != "MatMulNBitsMlp") {
      continue;
    }

    found_fused_node = true;
    ORT_RETURN_IF_NOT(node.Domain() == kMSDomain, "Fused node must be in com.microsoft domain.");
    ORT_RETURN_IF_NOT(node.GetExecutionProviderType() == kWebGpuExecutionProvider,
                      "Fused node must be assigned to WebGPU EP.");
    ORT_RETURN_IF_NOT(node.InputDefs().size() == 9u, "Fused node must have 9 inputs.");
    ORT_RETURN_IF_NOT(node.OutputDefs().size() == 2u,
                      "Fused node must expose Y and the passthrough residual output.");
    const bool has_skip = node.InputDefs()[1] != nullptr && !node.InputDefs()[1]->Name().empty();
    const bool has_norm_scale = node.InputDefs()[2] != nullptr && !node.InputDefs()[2]->Name().empty();
    ORT_RETURN_IF_NOT(has_skip && has_norm_scale,
                      "Skip output passthrough should remain fused into MatMulNBitsMlp.");
    ORT_RETURN_IF_NOT(node.OutputDefs()[1] != nullptr && !node.OutputDefs()[1]->Name().empty(),
                      "Expected fused node to preserve the residual passthrough output.");

    const auto* activation_attr = graph_utils::GetNodeAttribute(node, "activation");
    ORT_RETURN_IF_NOT(activation_attr != nullptr && activation_attr->s() == kExpectedActivation,
                      "Fused node must carry activation='silu'.");
  }

  ORT_RETURN_IF_NOT(found_fused_node, "Expected a MatMulNBitsMlp node in the transformed graph.");
  return Status::OK();
}

Status CheckMatMulNBitsMlpSkipPatternNotFusedGraph(const Graph& graph) {
  const auto op_to_count = CountOpsInGraph(graph);
  if (OpCount(op_to_count, "com.microsoft.MatMulNBitsMlp") != 0 ||
      OpCount(op_to_count, "com.microsoft.SkipSimplifiedLayerNormalization") != 1 ||
      OpCount(op_to_count, "com.microsoft.MatMulNBits") != 2) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                           "Expected unfused skip MLP pattern (SkipSimplifiedLayerNormalization + 2 MatMulNBits).");
  }

  return Status::OK();
}

Status CheckMatMulNBitsMlpSimplifiedPatternNotFusedGraph(const Graph& graph) {
  const auto op_to_count = CountOpsInGraph(graph);
  if (OpCount(op_to_count, "com.microsoft.MatMulNBitsMlp") != 0 ||
      OpCount(op_to_count, "SimplifiedLayerNormalization") != 1 ||
      OpCount(op_to_count, "com.microsoft.MatMulNBits") != 2) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                           "Expected unfused simplified MLP pattern (SimplifiedLayerNormalization + 2 MatMulNBits).");
  }

  return Status::OK();
}

void BuildMatMulNBitsMlpWebGpuPatternImpl(ModelTestBuilder& builder,
                                          NormAnchorKind norm_anchor_kind,
                                          SkipOutputKind skip_output_kind = SkipOutputKind::kNone,
                                          BiasKind bias_kind = BiasKind::kWithBias,
                                          ActivationShape activation_shape = ActivationShape::kSilu,
                                          SkipNormVariant skip_norm_variant = SkipNormVariant::kDefault,
                                          bool qlora = false, bool empty_adapter = false,
                                          bool projections_use_residual = false) {
  constexpr int64_t k = 32;
  constexpr int64_t n = 8;
  constexpr int64_t block_size = 32;
  constexpr int64_t bits = 4;
  constexpr int64_t accuracy_level = 4;
  constexpr int64_t blob_size = block_size * bits / 8;

  NodeArg* input = builder.MakeInput<MLFloat16>(
      std::vector<int64_t>{1, k},
      std::vector<MLFloat16>{
          MLFloat16(-1.0f), MLFloat16(-0.875f), MLFloat16(-0.75f), MLFloat16(-0.625f),
          MLFloat16(-0.5f), MLFloat16(-0.375f), MLFloat16(-0.25f), MLFloat16(-0.125f),
          MLFloat16(0.125f), MLFloat16(0.25f), MLFloat16(0.375f), MLFloat16(0.5f),
          MLFloat16(0.625f), MLFloat16(0.75f), MLFloat16(0.875f), MLFloat16(1.0f),
          MLFloat16(-1.0f), MLFloat16(-0.875f), MLFloat16(-0.75f), MLFloat16(-0.625f),
          MLFloat16(-0.5f), MLFloat16(-0.375f), MLFloat16(-0.25f), MLFloat16(-0.125f),
          MLFloat16(0.125f), MLFloat16(0.25f), MLFloat16(0.375f), MLFloat16(0.5f),
          MLFloat16(0.625f), MLFloat16(0.75f), MLFloat16(0.875f), MLFloat16(1.0f)});
  NodeArg* optional_tensor = builder.MakeOptionalTensor();

  NodeArg* gate_weight = builder.MakeInitializer<uint8_t>({n, 1, blob_size}, uint8_t{0}, uint8_t{15});
  NodeArg* gate_scale = builder.MakeInitializer<MLFloat16>({n, 1}, MLFloat16(1.0f), MLFloat16(1.0f));
  NodeArg* gate_bias = (bias_kind == BiasKind::kWithBias)
                           ? builder.MakeInitializer<MLFloat16>({n}, MLFloat16(0.0f), MLFloat16(0.0f))
                           : optional_tensor;
  NodeArg* up_weight = builder.MakeInitializer<uint8_t>({n, 1, blob_size}, uint8_t{0}, uint8_t{15});
  NodeArg* up_scale = builder.MakeInitializer<MLFloat16>({n, 1}, MLFloat16(1.0f), MLFloat16(1.0f));
  NodeArg* up_bias = (bias_kind == BiasKind::kWithBias)
                         ? builder.MakeInitializer<MLFloat16>({n}, MLFloat16(0.0f), MLFloat16(0.0f))
                         : optional_tensor;

  NodeArg* normalized_input = builder.MakeIntermediate<MLFloat16>(std::vector<int64_t>{1, k});
  NodeArg* projection_input = normalized_input;
  NodeArg* gate_out = builder.MakeIntermediate<MLFloat16>(std::vector<int64_t>{1, n});
  NodeArg* up_out = builder.MakeIntermediate<MLFloat16>(std::vector<int64_t>{1, n});
  NodeArg* activated_out = builder.MakeIntermediate<MLFloat16>(std::vector<int64_t>{1, n});
  NodeArg* output = builder.MakeOutput<MLFloat16>(std::vector<int64_t>{1, n});

  NodeAttributes matmul_attrs = MakeMatMulNBitsAttrs(k, n, block_size, bits, accuracy_level);
  if (qlora) {
    utils::SetNodeAttribute(utils::MakeAttribute("lora_bits", int64_t{8}), matmul_attrs);
    utils::SetNodeAttribute(utils::MakeAttribute("lora_block_size", int64_t{32}), matmul_attrs);
  }
  Node* norm = nullptr;
  if (norm_anchor_kind == NormAnchorKind::kSkipSimplified) {
    NodeArg* skip_input = builder.MakeInput<MLFloat16>(
        std::vector<int64_t>{1, k},
        std::vector<MLFloat16>(static_cast<size_t>(k), MLFloat16(0.25f)));
    NodeArg* norm_scale = builder.MakeInitializer<MLFloat16>({k}, MLFloat16(1.0f), MLFloat16(1.0f));
    NodeArg* norm_bias = (skip_norm_variant == SkipNormVariant::kWithBiasInput)
                             ? builder.MakeInitializer<MLFloat16>({k}, MLFloat16(0.0f), MLFloat16(0.0f))
                             : nullptr;
    NodeArg* optional_norm_output_1 = builder.MakeOptionalTensor();
    NodeArg* optional_norm_output_2 = builder.MakeOptionalTensor();
    std::vector<NodeArg*> norm_outputs{normalized_input};
    if (skip_output_kind == SkipOutputKind::kGraphOutput) {
      NodeArg* residual_output = builder.MakeOutput<MLFloat16>(std::vector<int64_t>{1, k});
      norm_outputs.push_back(optional_norm_output_1);
      norm_outputs.push_back(optional_norm_output_2);
      norm_outputs.push_back(residual_output);
      if (projections_use_residual) projection_input = residual_output;
    }
    std::vector<NodeArg*> norm_inputs{input, skip_input, norm_scale};
    if (norm_bias != nullptr) {
      norm_inputs.push_back(norm_bias);
    }
    norm = &builder.AddNode("SkipSimplifiedLayerNormalization", norm_inputs, norm_outputs, kMSDomain);
    if (skip_norm_variant == SkipNormVariant::kAxisZero) {
      norm->AddAttribute("axis", static_cast<int64_t>(0));
    }
  } else {
    NodeArg* norm_scale = builder.MakeInitializer<MLFloat16>({k}, MLFloat16(1.0f), MLFloat16(1.0f));
    norm = &builder.AddNode("SimplifiedLayerNormalization", {input, norm_scale}, {normalized_input});
    if (skip_norm_variant == SkipNormVariant::kAxisZero) {
      norm->AddAttribute("axis", static_cast<int64_t>(0));
    }
  }

  std::vector<NodeArg*> gate_inputs{projection_input, gate_weight, gate_scale};
  std::vector<NodeArg*> up_inputs{projection_input, up_weight, up_scale};
  if (qlora) {
    const std::vector<int64_t> down_shape{32, 1, 32};
    const std::vector<int64_t> up_shape{n, empty_adapter ? 0 : 1, 32};
    for (auto* inputs : {&gate_inputs, &up_inputs}) {
      inputs->push_back(builder.MakeInitializer<uint8_t>(down_shape, uint8_t{130}, uint8_t{131}));
      inputs->push_back(builder.MakeInitializer<MLFloat16>({32, 1}, MLFloat16(0.01f), MLFloat16(0.01f)));
      inputs->push_back(builder.MakeInitializer<uint8_t>(up_shape, uint8_t{130}, uint8_t{131}));
      inputs->push_back(builder.MakeInitializer<MLFloat16>({n, 1}, MLFloat16(0.01f), MLFloat16(0.01f)));
    }
  } else {
    gate_inputs.insert(gate_inputs.end(), {optional_tensor, optional_tensor, gate_bias});
    up_inputs.insert(up_inputs.end(), {optional_tensor, optional_tensor, up_bias});
  }
  Node& gate_matmul = builder.AddNode(qlora ? "MatMulNBitsQLoRA" : "MatMulNBits",
                                      gate_inputs, {gate_out}, kMSDomain, &matmul_attrs);
  Node& up_matmul = builder.AddNode(qlora ? "MatMulNBitsQLoRA" : "MatMulNBits",
                                    up_inputs, {up_out}, kMSDomain, &matmul_attrs);

  Node* sigmoid = nullptr;
  Node* silu_mul = nullptr;
  Node* quick_gelu = nullptr;
  if (activation_shape == ActivationShape::kSilu) {
    NodeArg* sigmoid_out = builder.MakeIntermediate<MLFloat16>(std::vector<int64_t>{1, n});
    sigmoid = &builder.AddNode("Sigmoid", {gate_out}, {sigmoid_out});
    silu_mul = &builder.AddNode("Mul", {gate_out, sigmoid_out}, {activated_out});
  } else {
    NodeAttributes quick_gelu_attrs;
    utils::SetNodeAttribute(utils::MakeAttribute("alpha", 1.0f), quick_gelu_attrs);
    quick_gelu = &builder.AddNode("QuickGelu", {gate_out}, {activated_out}, kMSDomain, &quick_gelu_attrs);
  }
  Node& final_mul = builder.AddNode("Mul", {activated_out, up_out}, {output});

  if (norm != nullptr) {
    SetWebGpuProvider(*norm);
  }
  SetWebGpuProvider(gate_matmul);
  SetWebGpuProvider(up_matmul);
  if (sigmoid != nullptr) {
    SetWebGpuProvider(*sigmoid);
  }
  if (silu_mul != nullptr) {
    SetWebGpuProvider(*silu_mul);
  }
  if (quick_gelu != nullptr) {
    SetWebGpuProvider(*quick_gelu);
  }
  SetWebGpuProvider(final_mul);
}

void BuildMatMulNBitsMlpSimplifiedWebGpuPattern(ModelTestBuilder& builder) {
  BuildMatMulNBitsMlpWebGpuPatternImpl(builder, NormAnchorKind::kSimplified);
}

void BuildMatMulNBitsMlpSkipWebGpuPattern(ModelTestBuilder& builder) {
  BuildMatMulNBitsMlpWebGpuPatternImpl(builder, NormAnchorKind::kSkipSimplified);
}

void BuildMatMulNBitsMlpSkipOutputPassthroughWebGpuPattern(ModelTestBuilder& builder) {
  BuildMatMulNBitsMlpWebGpuPatternImpl(builder, NormAnchorKind::kSkipSimplified, SkipOutputKind::kGraphOutput);
}

void BuildMatMulNBitsMlpSimplifiedWebGpuPatternNoBias(ModelTestBuilder& builder) {
  BuildMatMulNBitsMlpWebGpuPatternImpl(builder, NormAnchorKind::kSimplified, SkipOutputKind::kNone,
                                       BiasKind::kNoBias);
}

void BuildMatMulNBitsMlpSkipWebGpuPatternNoBias(ModelTestBuilder& builder) {
  BuildMatMulNBitsMlpWebGpuPatternImpl(builder, NormAnchorKind::kSkipSimplified, SkipOutputKind::kNone,
                                       BiasKind::kNoBias);
}

void BuildMatMulNBitsMlpSkipOutputPassthroughWebGpuPatternNoBias(ModelTestBuilder& builder) {
  BuildMatMulNBitsMlpWebGpuPatternImpl(builder, NormAnchorKind::kSkipSimplified, SkipOutputKind::kGraphOutput,
                                       BiasKind::kNoBias);
}

void BuildMatMulNBitsMlpSimplifiedQuickGeluWebGpuPattern(ModelTestBuilder& builder) {
  BuildMatMulNBitsMlpWebGpuPatternImpl(builder, NormAnchorKind::kSimplified, SkipOutputKind::kNone,
                                       BiasKind::kWithBias, ActivationShape::kQuickGelu);
}

void BuildMatMulNBitsMlpSkipQuickGeluWebGpuPattern(ModelTestBuilder& builder) {
  BuildMatMulNBitsMlpWebGpuPatternImpl(builder, NormAnchorKind::kSkipSimplified, SkipOutputKind::kNone,
                                       BiasKind::kWithBias, ActivationShape::kQuickGelu);
}

void BuildQLoRAMlpActive(ModelTestBuilder& builder) {
  BuildMatMulNBitsMlpWebGpuPatternImpl(builder, NormAnchorKind::kSimplified, SkipOutputKind::kNone,
                                       BiasKind::kNoBias, ActivationShape::kSilu, SkipNormVariant::kDefault,
                                       true, false);
}

void BuildQLoRAMlpEmpty(ModelTestBuilder& builder) {
  BuildMatMulNBitsMlpWebGpuPatternImpl(builder, NormAnchorKind::kSimplified, SkipOutputKind::kNone,
                                       BiasKind::kNoBias, ActivationShape::kSilu, SkipNormVariant::kDefault,
                                       true, true);
}

void BuildQLoRAMlpSkipActive(ModelTestBuilder& builder) {
  BuildMatMulNBitsMlpWebGpuPatternImpl(builder, NormAnchorKind::kSkipSimplified, SkipOutputKind::kGraphOutput,
                                       BiasKind::kNoBias, ActivationShape::kSilu, SkipNormVariant::kDefault,
                                       true, false);
}

void BuildQLoRAMlpResidualAsProjectionInput(ModelTestBuilder& builder) {
  BuildMatMulNBitsMlpWebGpuPatternImpl(builder, NormAnchorKind::kSkipSimplified,
                                       SkipOutputKind::kGraphOutput, BiasKind::kNoBias,
                                       ActivationShape::kSilu, SkipNormVariant::kDefault,
                                       true, false, true);
}

void BuildQLoRAMlpSkipEmpty(ModelTestBuilder& builder) {
  BuildMatMulNBitsMlpWebGpuPatternImpl(builder, NormAnchorKind::kSkipSimplified, SkipOutputKind::kGraphOutput,
                                       BiasKind::kNoBias, ActivationShape::kSilu, SkipNormVariant::kDefault,
                                       true, true);
}

void BuildQLoRAMlpQuickGeluActive(ModelTestBuilder& builder) {
  BuildMatMulNBitsMlpWebGpuPatternImpl(builder, NormAnchorKind::kSkipSimplified, SkipOutputKind::kGraphOutput,
                                       BiasKind::kNoBias, ActivationShape::kQuickGelu, SkipNormVariant::kDefault,
                                       true, false);
}

void BuildQLoRAMlpQuickGeluEmpty(ModelTestBuilder& builder) {
  BuildMatMulNBitsMlpWebGpuPatternImpl(builder, NormAnchorKind::kSkipSimplified, SkipOutputKind::kGraphOutput,
                                       BiasKind::kNoBias, ActivationShape::kQuickGelu, SkipNormVariant::kDefault,
                                       true, true);
}

Status CheckQLoRAMlpFusedGraph(const Graph& graph) {
  const auto counts = CountOpsInGraph(graph);
  ORT_RETURN_IF_NOT(OpCount(counts, "com.microsoft.MatMulNBitsQLoRAMlp") == 1 &&
                        OpCount(counts, "com.microsoft.MatMulNBitsQLoRA") == 0 &&
                        OpCount(counts, "SimplifiedLayerNormalization") == 0 &&
                        OpCount(counts, "Mul") == 0,
                    "Expected one fused QLoRA MLP.");
  for (const auto& node : graph.Nodes()) {
    if (node.OpType() == "MatMulNBitsQLoRAMlp") {
      ORT_RETURN_IF_NOT(node.InputDefs().size() == 17, "Fused QLoRA MLP input count differs.");
    }
  }
  return Status::OK();
}

Status CheckQLoRAMlpUnfusedGraph(const Graph& graph) {
  const auto counts = CountOpsInGraph(graph);
  ORT_RETURN_IF_NOT(OpCount(counts, "com.microsoft.MatMulNBitsQLoRAMlp") == 0 &&
                        OpCount(counts, "com.microsoft.MatMulNBitsQLoRA") == 2,
                    "QLoRA MLP must remain unfused without its WebGPU kernel.");
  return Status::OK();
}

void BuildMatMulNBitsMlpSkipWebGpuPatternWithSkipNormBias(ModelTestBuilder& builder) {
  BuildMatMulNBitsMlpWebGpuPatternImpl(builder, NormAnchorKind::kSkipSimplified, SkipOutputKind::kNone,
                                       BiasKind::kWithBias, ActivationShape::kSilu,
                                       SkipNormVariant::kWithBiasInput);
}

void BuildMatMulNBitsMlpSimplifiedWebGpuPatternWithNormAxisZero(ModelTestBuilder& builder) {
  BuildMatMulNBitsMlpWebGpuPatternImpl(builder, NormAnchorKind::kSimplified, SkipOutputKind::kNone,
                                       BiasKind::kWithBias, ActivationShape::kSilu,
                                       SkipNormVariant::kAxisZero);
}

}  // namespace

TEST_F(GraphTransformationTests, MatMulNBitsMlpFusionFusesQLoRA) {
  ASSERT_STATUS_OK(TestGraphTransformer(
      BuildQLoRAMlpActive, 21, *logger_,
      std::make_unique<MatMulNBitsMlpFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}, true),
      TransformerLevel::Level2, 1, nullptr, CheckQLoRAMlpFusedGraph));
}

TEST_F(GraphTransformationTests, MatMulNBitsMlpFusionLeavesQLoRAWithoutKernel) {
  ASSERT_STATUS_OK(TestGraphTransformer(
      BuildQLoRAMlpActive, 21, *logger_,
      std::make_unique<MatMulNBitsMlpFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
      TransformerLevel::Level2, 0, nullptr, CheckQLoRAMlpUnfusedGraph));
}

TEST_F(GraphTransformationTests, MatMulNBitsMlpFusionRejectsResidualProjectionInput) {
  ASSERT_STATUS_OK(TestGraphTransformer(
      BuildQLoRAMlpResidualAsProjectionInput, 21, *logger_,
      std::make_unique<MatMulNBitsMlpFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}, true),
      TransformerLevel::Level2, 0, nullptr, CheckQLoRAMlpUnfusedGraph));
}

TEST_F(GraphTransformationTests, MatMulNBitsMlpFusionQLoRANumerics) {
  if (!DefaultWebGpuExecutionProvider()) GTEST_SKIP() << "WebGPU EP unavailable in this build.";
  for (auto build : {BuildQLoRAMlpActive, BuildQLoRAMlpEmpty,
                     BuildQLoRAMlpSkipActive, BuildQLoRAMlpSkipEmpty,
                     BuildQLoRAMlpQuickGeluActive, BuildQLoRAMlpQuickGeluEmpty}) {
    RunWebGpuFusionTransformerTest(
        build,
        [](InferenceSessionWrapper& session) { ASSERT_STATUS_OK(CheckQLoRAMlpFusedGraph(session.GetGraph())); },
        TransformerLevel::Level1, TransformerLevel::Level2, 21, 1e-3, 1e-3,
        std::make_unique<MatMulNBitsMlpFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}, true),
        [] { return DefaultWebGpuExecutionProvider(); });
  }
}

TEST_F(GraphTransformationTests, MatMulNBitsMlpFusionFusesSimplifiedWebGpuPattern) {
  ASSERT_STATUS_OK(TestGraphTransformer(
      BuildMatMulNBitsMlpSimplifiedWebGpuPattern,
      21,
      *logger_,
      std::make_unique<MatMulNBitsMlpFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
      TransformerLevel::Level2,
      1,
      nullptr,
      CheckMatMulNBitsMlpSimplifiedFusedGraph));
}

TEST_F(GraphTransformationTests, MatMulNBitsMlpFusionFusesSkipWebGpuPattern) {
  ASSERT_STATUS_OK(TestGraphTransformer(
      BuildMatMulNBitsMlpSkipWebGpuPattern,
      21,
      *logger_,
      std::make_unique<MatMulNBitsMlpFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
      TransformerLevel::Level2,
      1,
      nullptr,
      CheckMatMulNBitsMlpSkipFusedGraph));
}

TEST_F(GraphTransformationTests, MatMulNBitsMlpFusionFusesSkipWebGpuPatternWithResidualOutputPassthrough) {
  ASSERT_STATUS_OK(TestGraphTransformer(
      BuildMatMulNBitsMlpSkipOutputPassthroughWebGpuPattern,
      21,
      *logger_,
      std::make_unique<MatMulNBitsMlpFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
      TransformerLevel::Level2,
      1,
      nullptr,
      CheckMatMulNBitsMlpSkipOutputPassthroughFusedGraph));
}

TEST_F(GraphTransformationTests, MatMulNBitsMlpFusionMatchesUnfusedSimplifiedWebGpuResults) {
  if (!DefaultWebGpuExecutionProvider()) {
    GTEST_SKIP() << "WebGPU EP unavailable in this build.";
  }

  auto check_transformed_graph = [](InferenceSessionWrapper& session) {
    ASSERT_STATUS_OK(CheckMatMulNBitsMlpSimplifiedFusedGraph(session.GetGraph()));
  };

  RunWebGpuFusionTransformerTest(
      BuildMatMulNBitsMlpSimplifiedWebGpuPattern,
      check_transformed_graph,
      TransformerLevel::Level1,
      TransformerLevel::Level2,
      21,
      1e-3,
      1e-3,
      std::make_unique<MatMulNBitsMlpFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
      []() { return DefaultWebGpuExecutionProvider(); });
}

TEST_F(GraphTransformationTests, MatMulNBitsMlpFusionMatchesUnfusedSkipWebGpuResults) {
  if (!DefaultWebGpuExecutionProvider()) {
    GTEST_SKIP() << "WebGPU EP unavailable in this build.";
  }

  auto check_transformed_graph = [](InferenceSessionWrapper& session) {
    ASSERT_STATUS_OK(CheckMatMulNBitsMlpSkipFusedGraph(session.GetGraph()));
  };

  RunWebGpuFusionTransformerTest(
      BuildMatMulNBitsMlpSkipWebGpuPattern,
      check_transformed_graph,
      TransformerLevel::Level1,
      TransformerLevel::Level2,
      21,
      1e-3,
      1e-3,
      std::make_unique<MatMulNBitsMlpFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
      []() { return DefaultWebGpuExecutionProvider(); });
}

TEST_F(GraphTransformationTests, MatMulNBitsMlpFusionMatchesUnfusedSkipWebGpuResultsWithResidualOutputPassthrough) {
  if (!DefaultWebGpuExecutionProvider()) {
    GTEST_SKIP() << "WebGPU EP unavailable in this build.";
  }

  auto add_session_options = [](SessionOptions& so) {
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsDisableSpecifiedOptimizers,
                                                      "EliminateIdentity"));
  };

  auto check_transformed_graph = [](InferenceSessionWrapper& session) {
    ASSERT_STATUS_OK(CheckMatMulNBitsMlpSkipOutputPassthroughFusedGraph(session.GetGraph()));
  };

  RunWebGpuFusionTransformerTest(
      BuildMatMulNBitsMlpSkipOutputPassthroughWebGpuPattern,
      check_transformed_graph,
      TransformerLevel::Level1,
      TransformerLevel::Level2,
      21,
      1e-3,
      1e-3,
      std::make_unique<MatMulNBitsMlpFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
      []() { return DefaultWebGpuExecutionProvider(); },
      add_session_options);
}

TEST_F(GraphTransformationTests, MatMulNBitsMlpFusionMatchesUnfusedSimplifiedWebGpuResultsNoBias) {
  if (!DefaultWebGpuExecutionProvider()) {
    GTEST_SKIP() << "WebGPU EP unavailable in this build.";
  }

  auto check_transformed_graph = [](InferenceSessionWrapper& session) {
    ASSERT_STATUS_OK(CheckMatMulNBitsMlpSimplifiedFusedGraph(session.GetGraph()));
  };

  RunWebGpuFusionTransformerTest(
      BuildMatMulNBitsMlpSimplifiedWebGpuPatternNoBias,
      check_transformed_graph,
      TransformerLevel::Level1,
      TransformerLevel::Level2,
      21,
      1e-3,
      1e-3,
      std::make_unique<MatMulNBitsMlpFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
      []() { return DefaultWebGpuExecutionProvider(); });
}

TEST_F(GraphTransformationTests, MatMulNBitsMlpFusionMatchesUnfusedSkipWebGpuResultsNoBias) {
  if (!DefaultWebGpuExecutionProvider()) {
    GTEST_SKIP() << "WebGPU EP unavailable in this build.";
  }

  auto check_transformed_graph = [](InferenceSessionWrapper& session) {
    ASSERT_STATUS_OK(CheckMatMulNBitsMlpSkipFusedGraph(session.GetGraph()));
  };

  RunWebGpuFusionTransformerTest(
      BuildMatMulNBitsMlpSkipWebGpuPatternNoBias,
      check_transformed_graph,
      TransformerLevel::Level1,
      TransformerLevel::Level2,
      21,
      1e-3,
      1e-3,
      std::make_unique<MatMulNBitsMlpFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
      []() { return DefaultWebGpuExecutionProvider(); });
}

TEST_F(GraphTransformationTests, MatMulNBitsMlpFusionMatchesUnfusedSkipWebGpuResultsWithResidualOutputPassthroughNoBias) {
  if (!DefaultWebGpuExecutionProvider()) {
    GTEST_SKIP() << "WebGPU EP unavailable in this build.";
  }

  auto add_session_options = [](SessionOptions& so) {
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsDisableSpecifiedOptimizers,
                                                      "EliminateIdentity"));
  };

  auto check_transformed_graph = [](InferenceSessionWrapper& session) {
    ASSERT_STATUS_OK(CheckMatMulNBitsMlpSkipOutputPassthroughFusedGraph(session.GetGraph()));
  };

  RunWebGpuFusionTransformerTest(
      BuildMatMulNBitsMlpSkipOutputPassthroughWebGpuPatternNoBias,
      check_transformed_graph,
      TransformerLevel::Level1,
      TransformerLevel::Level2,
      21,
      1e-3,
      1e-3,
      std::make_unique<MatMulNBitsMlpFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
      []() { return DefaultWebGpuExecutionProvider(); },
      add_session_options);
}

// QuickGelu-shape tests: after PR #28410, QuickGeluFusion collapses the
// Sigmoid+Mul subgraph in SwiGLU MLPs into a single com.microsoft::QuickGelu
// node (with alpha=1.0). MatMulNBitsMlpFusion must still recognize this shape
// so the fused MLP kernel keeps firing on WebGPU models.
TEST_F(GraphTransformationTests, MatMulNBitsMlpFusionFusesSimplifiedQuickGeluWebGpuPattern) {
  ASSERT_STATUS_OK(TestGraphTransformer(
      BuildMatMulNBitsMlpSimplifiedQuickGeluWebGpuPattern,
      21,
      *logger_,
      std::make_unique<MatMulNBitsMlpFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
      TransformerLevel::Level2,
      1,
      nullptr,
      CheckMatMulNBitsMlpSimplifiedFusedGraph));
}

TEST_F(GraphTransformationTests, MatMulNBitsMlpFusionFusesSkipQuickGeluWebGpuPattern) {
  ASSERT_STATUS_OK(TestGraphTransformer(
      BuildMatMulNBitsMlpSkipQuickGeluWebGpuPattern,
      21,
      *logger_,
      std::make_unique<MatMulNBitsMlpFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
      TransformerLevel::Level2,
      1,
      nullptr,
      CheckMatMulNBitsMlpSkipFusedGraph));
}

TEST_F(GraphTransformationTests, MatMulNBitsMlpFusionMatchesUnfusedSimplifiedQuickGeluWebGpuResults) {
  if (!DefaultWebGpuExecutionProvider()) {
    GTEST_SKIP() << "WebGPU EP unavailable in this build.";
  }

  auto check_transformed_graph = [](InferenceSessionWrapper& session) {
    ASSERT_STATUS_OK(CheckMatMulNBitsMlpSimplifiedFusedGraph(session.GetGraph()));
  };

  // The unfused baseline runs the WebGPU `QuickGelu` kernel (a branchy
  // sigmoid-by-cases implementation), while the fused kernel evaluates SiLU
  // directly via `1 / (1 + exp(-x))`. The two decompositions are
  // mathematically equivalent but produce slightly different fp16 rounding
  // around the SiLU midpoint, so we use a marginally looser tolerance here.
  RunWebGpuFusionTransformerTest(
      BuildMatMulNBitsMlpSimplifiedQuickGeluWebGpuPattern,
      check_transformed_graph,
      TransformerLevel::Level1,
      TransformerLevel::Level2,
      21,
      1.5e-2,
      1.5e-2,
      std::make_unique<MatMulNBitsMlpFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
      []() { return DefaultWebGpuExecutionProvider(); });
}

TEST_F(GraphTransformationTests, MatMulNBitsMlpFusionMatchesUnfusedSkipQuickGeluWebGpuResults) {
  if (!DefaultWebGpuExecutionProvider()) {
    GTEST_SKIP() << "WebGPU EP unavailable in this build.";
  }

  auto check_transformed_graph = [](InferenceSessionWrapper& session) {
    ASSERT_STATUS_OK(CheckMatMulNBitsMlpSkipFusedGraph(session.GetGraph()));
  };

  RunWebGpuFusionTransformerTest(
      BuildMatMulNBitsMlpSkipQuickGeluWebGpuPattern,
      check_transformed_graph,
      TransformerLevel::Level1,
      TransformerLevel::Level2,
      21,
      5e-3,
      5e-3,
      std::make_unique<MatMulNBitsMlpFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
      []() { return DefaultWebGpuExecutionProvider(); });
}

TEST_F(GraphTransformationTests, MatMulNBitsMlpFusionDoesNotFuseSkipWebGpuPatternWithSkipNormBiasInput) {
  ASSERT_STATUS_OK(TestGraphTransformer(
      BuildMatMulNBitsMlpSkipWebGpuPatternWithSkipNormBias,
      21,
      *logger_,
      std::make_unique<MatMulNBitsMlpFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
      TransformerLevel::Level2,
      0,
      nullptr,
      CheckMatMulNBitsMlpSkipPatternNotFusedGraph));
}

// The fused MLP kernel reads the enableMatmulFp32Accumulation provider option, and it is only
// reachable through this fusion, so the MatMulNBits op tests cannot exercise it. This is the same
// comparison as MatMulNBitsMlpFusionMatchesUnfusedSimplifiedWebGpuResults with the option on for both
// the baseline and the fused session: it fails if the f32 variant of the shader does not compile, if
// the template parameter is not propagated, or if the cache hint cannot separate the two variants.
//
// The tolerance is looser than the option-off version of this test, and turning the option on is the
// reason. On the decode fast path the fused kernel downcasts once, at the final store: with
// acc_element_t = f32 the gate and up sums, the biases, the SiLU and the gate * up product all stay
// in f32. The unfused baseline cannot follow it there whatever the option says, because it
// materializes gate_out, up_out, the Sigmoid output and the SiLU Mul output as f16 tensors, so it
// rounds four times where the fused kernel rounds once, with the nonlinearity sitting in the middle
// spreading the difference. On the D3D12 lanes that comes out as a ~1.2% relative gap on the
// largest outputs (4.10156 unfused against 4.15234 fused) where the option-off run agrees to 1e-3. The QKV version of this test keeps
// 2e-3/5e-3 because that fusion is three matmuls with no activation between them.
TEST_F(GraphTransformationTests, MatMulNBitsMlpFusionMatchesUnfusedSimplifiedWebGpuResultsWithFp32Accumulation) {
  auto make_ep = []() {
    ConfigOptions config_options{};
    ORT_THROW_IF_ERROR(config_options.AddConfigEntry(webgpu::options::kEnableMatmulFp32Accumulation,
                                                     webgpu::options::kEnableMatmulFp32Accumulation_ON));
    return WebGpuExecutionProviderWithOptions(config_options);
  };

  if (!make_ep()) {
    GTEST_SKIP() << "WebGPU EP unavailable in this build.";
  }

  auto check_transformed_graph = [](InferenceSessionWrapper& session) {
    ASSERT_STATUS_OK(CheckMatMulNBitsMlpSimplifiedFusedGraph(session.GetGraph()));
  };

  RunWebGpuFusionTransformerTest(
      BuildMatMulNBitsMlpSimplifiedWebGpuPattern,
      check_transformed_graph,
      TransformerLevel::Level1,
      TransformerLevel::Level2,
      21,
      2e-2,
      2e-2,
      std::make_unique<MatMulNBitsMlpFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
      make_ep);
}

TEST_F(GraphTransformationTests, MatMulNBitsMlpFusionDoesNotFuseSimplifiedWebGpuPatternWithNonDefaultAxis) {
  ASSERT_STATUS_OK(TestGraphTransformer(
      BuildMatMulNBitsMlpSimplifiedWebGpuPatternWithNormAxisZero,
      21,
      *logger_,
      std::make_unique<MatMulNBitsMlpFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
      TransformerLevel::Level2,
      0,
      nullptr,
      CheckMatMulNBitsMlpSimplifiedPatternNotFusedGraph));
}

TEST_F(GraphTransformationTests, MatMulNBitsMlpFusionMaintainsGraphInvariantsUnderDeferredResolve) {
  class InvariantObserver final : public GraphTransformer {
   public:
    explicit InvariantObserver(bool& verified)
        : GraphTransformer("MatMulNBitsMlpInvariantObserver"), verified_(verified) {}

    bool CanDeferGraphResolve() const override { return true; }

   private:
    Status ApplyImpl(Graph& graph, bool& modified, int /*graph_level*/,
                     const logging::Logger& /*logger*/) const override {
      modified = false;
      ORT_RETURN_IF_NOT(graph.GraphResolveNeeded(),
                        "Expected deferred Graph::Resolve() to still be pending before InvariantObserver.");
      const Node* fused = nullptr;
      for (const auto& node : graph.Nodes()) {
        if (node.OpType() == "MatMulNBitsMlp") {
          fused = &node;
          break;
        }
      }
      ORT_RETURN_IF(fused == nullptr, "Expected fused MatMulNBitsMlp node.");
      ORT_RETURN_IF(fused->Op() == nullptr, "Fused MatMulNBitsMlp node must have bound OpSchema before Resolve().");
      for (const NodeArg* input_arg : fused->InputDefs()) {
        if (input_arg != nullptr && input_arg->Exists()) {
          const auto consumers = graph.GetConsumerNodes(input_arg->Name());
          bool found_fused = false;
          for (const Node* consumer : consumers) {
            ORT_RETURN_IF(consumer == nullptr,
                          "GetConsumerNodes returned stale null consumer for ", input_arg->Name());
            if (consumer == fused) {
              found_fused = true;
            }
          }
          ORT_RETURN_IF_NOT(found_fused, "Fused node missing from GetConsumerNodes for ", input_arg->Name());
        }
      }
      for (const NodeArg* output_arg : fused->OutputDefs()) {
        if (output_arg != nullptr && output_arg->Exists()) {
          ORT_RETURN_IF(graph.GetProducerNode(output_arg->Name()) != fused,
                        "GetProducerNode mismatch for ", output_arg->Name());
        }
      }
      verified_ = true;
      return Status::OK();
    }

    bool& verified_;
  };

  std::unordered_map<std::string, int> domain_to_version{{kOnnxDomain, 21}, {kMSDomain, 1}};
  Model model("matmul_nbits_mlp_deferred_invariants", false, ModelMetaData(), PathString(),
              IOnnxRuntimeOpSchemaRegistryList(), domain_to_version, {}, *logger_);
  ModelTestBuilder builder(model.MainGraph());
  BuildMatMulNBitsMlpSimplifiedWebGpuPattern(builder);
  builder.SetGraphOutputs();
  ASSERT_STATUS_OK(model.MainGraph().Resolve());

  bool observer_verified = false;
  GraphTransformerManager mgr{1};
  ASSERT_STATUS_OK(mgr.Register(
      std::make_unique<MatMulNBitsMlpFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
      TransformerLevel::Level2));
  ASSERT_STATUS_OK(mgr.Register(std::make_unique<InvariantObserver>(observer_verified), TransformerLevel::Level2));
  ASSERT_STATUS_OK(mgr.ApplyTransformers(model.MainGraph(), TransformerLevel::Level2, *logger_));
  EXPECT_TRUE(observer_verified);
  EXPECT_FALSE(model.MainGraph().GraphResolveNeeded());
  ASSERT_STATUS_OK(CheckMatMulNBitsMlpSimplifiedFusedGraph(model.MainGraph()));
}

#endif  // !defined(DISABLE_CONTRIB_OPS)

}  // namespace test
}  // namespace onnxruntime
