// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/graph/node_attr_utils.h"
#include "core/graph/model.h"
#include "core/optimizer/graph_transformer_mgr.h"
#include "core/optimizer/matmul_nbits_qkv_fusion.h"
#include "core/optimizer/utils.h"
#include "core/providers/webgpu/webgpu_provider_options.h"
#include "core/session/onnxruntime_session_options_config_keys.h"

#include "test/util/include/asserts.h"
#include "test/test_environment.h"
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

enum class SkipNormVariant {
  kDefault,
  kWithBiasInput,
  kAxisZero,
};

enum class MatMulBiasVariant {
  kNone,
  kQOnly,
  kKOnly,
  kVOnly,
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

Status CheckMatMulNBitsQkvFusedGraphImpl(const Graph& graph, bool expect_skip_sln_output, bool expect_skip_input) {
  const auto op_to_count = CountOpsInGraph(graph);
  if (OpCount(op_to_count, "com.microsoft.MatMulNBitsQkv") != 1 ||
      OpCount(op_to_count, "SimplifiedLayerNormalization") != 0 ||
      OpCount(op_to_count, "com.microsoft.SkipSimplifiedLayerNormalization") != 0 ||
      OpCount(op_to_count, "com.microsoft.MatMulNBits") != 0) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                           "Unexpected operator counts after MatMulNBitsQkvFusion.");
  }

  for (const auto& node : graph.Nodes()) {
    if (node.OpType() == "MatMulNBitsQkv") {
      ORT_RETURN_IF_NOT(node.Domain() == kMSDomain, "Fused node must be in com.microsoft domain.");
      ORT_RETURN_IF_NOT(node.GetExecutionProviderType() == kWebGpuExecutionProvider,
                        "Fused node must be assigned to WebGPU EP.");
      ORT_RETURN_IF_NOT(node.InputDefs().size() == 12, "Fused node must expose the 12-input contract.");
      ORT_RETURN_IF_NOT(node.OutputDefs().size() == (expect_skip_sln_output ? 4u : 3u),
                        "Fused node outputs did not match the expected simplified vs skip-simplified contract.");
      // skip is at input index 1; for the SkipSimplifiedLayerNormalization-anchored pattern it
      // must be wired to a real NodeArg, otherwise it must be the empty optional.
      const auto* skip_def = node.InputDefs()[1];
      const bool skip_present = skip_def != nullptr && skip_def->Exists();
      ORT_RETURN_IF_NOT(skip_present == expect_skip_input,
                        "Fused node skip-input presence did not match the expected pattern variant.");
    }
  }

  return Status::OK();
}

Status CheckMatMulNBitsQkvFusedGraph(Graph& graph) {
  return CheckMatMulNBitsQkvFusedGraphImpl(static_cast<const Graph&>(graph),
                                           /*expect_skip_sln_output=*/false,
                                           /*expect_skip_input=*/false);
}

Status CheckMatMulNBitsQkvSkipFusedGraph(Graph& graph) {
  return CheckMatMulNBitsQkvFusedGraphImpl(static_cast<const Graph&>(graph),
                                           /*expect_skip_sln_output=*/false,
                                           /*expect_skip_input=*/true);
}

Status CheckMatMulNBitsQkvSkipOutputPassthroughFusedGraph(Graph& graph) {
  return CheckMatMulNBitsQkvFusedGraphImpl(static_cast<const Graph&>(graph),
                                           /*expect_skip_sln_output=*/true,
                                           /*expect_skip_input=*/true);
}

Status CheckMatMulNBitsQkvSkipPatternNotFusedGraph(Graph& graph) {
  const auto op_to_count = CountOpsInGraph(graph);
  if (OpCount(op_to_count, "com.microsoft.MatMulNBitsQkv") != 0 ||
      OpCount(op_to_count, "com.microsoft.SkipSimplifiedLayerNormalization") != 1 ||
      OpCount(op_to_count, "com.microsoft.MatMulNBits") != 3) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                           "Expected unfused skip QKV pattern (SkipSimplifiedLayerNormalization + 3 MatMulNBits).");
  }

  return Status::OK();
}

Status CheckMatMulNBitsQkvPatternNotFusedGraph(Graph& graph) {
  const auto op_to_count = CountOpsInGraph(graph);
  if (OpCount(op_to_count, "com.microsoft.MatMulNBitsQkv") != 0 ||
      OpCount(op_to_count, "SimplifiedLayerNormalization") != 1 ||
      OpCount(op_to_count, "com.microsoft.MatMulNBits") != 3) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                           "Expected unfused simplified QKV pattern (SimplifiedLayerNormalization + 3 MatMulNBits).");
  }

  return Status::OK();
}

void BuildMatMulNBitsQkvWebGpuPatternImpl(ModelTestBuilder& builder, bool with_skip_input, bool with_skip_output,
                                          SkipNormVariant skip_norm_variant = SkipNormVariant::kDefault,
                                          MatMulBiasVariant matmul_bias_variant = MatMulBiasVariant::kNone,
                                          bool qlora = false, bool empty_adapter = false, int64_t multirow_m = 0) {
  const int64_t k = multirow_m != 0 ? 128 : (qlora ? 32 : 16);
  const int64_t q_n = multirow_m != 0 ? 32 : 8;
  const int64_t kv_n = multirow_m != 0 ? 16 : 4;
  constexpr int64_t block_size = 32;
  constexpr int64_t bits = 4;
  constexpr int64_t accuracy_level = 4;
  constexpr int64_t blob_size = block_size * bits / 8;

  const std::vector<int64_t> input_shape = multirow_m != 0 ? std::vector<int64_t>{2, multirow_m, k}
                                                           : std::vector<int64_t>{1, k};
  NodeArg* input = (qlora || multirow_m != 0)
                       ? builder.MakeInput<MLFloat16>(input_shape, MLFloat16(-1.0f), MLFloat16(1.0f))
                       : builder.MakeInput<MLFloat16>(
                             std::vector<int64_t>{1, k},
                             std::vector<MLFloat16>{
                                 MLFloat16(-1.0f), MLFloat16(-0.875f), MLFloat16(-0.75f), MLFloat16(-0.625f),
                                 MLFloat16(-0.5f), MLFloat16(-0.375f), MLFloat16(-0.25f), MLFloat16(-0.125f),
                                 MLFloat16(0.125f), MLFloat16(0.25f), MLFloat16(0.375f), MLFloat16(0.5f),
                                 MLFloat16(0.625f), MLFloat16(0.75f), MLFloat16(0.875f), MLFloat16(1.0f)});
  std::vector<MLFloat16> skip_values{
      MLFloat16(1.0f), MLFloat16(0.875f), MLFloat16(0.75f), MLFloat16(0.625f),
      MLFloat16(0.5f), MLFloat16(0.375f), MLFloat16(0.25f), MLFloat16(0.125f),
      MLFloat16(-0.125f), MLFloat16(-0.25f), MLFloat16(-0.375f), MLFloat16(-0.5f),
      MLFloat16(-0.625f), MLFloat16(-0.75f), MLFloat16(-0.875f), MLFloat16(-1.0f)};
  skip_values.resize(static_cast<size_t>(k), MLFloat16(0.125f));
  NodeArg* skip_input = with_skip_input ? builder.MakeInput<MLFloat16>(input_shape, skip_values) : nullptr;

  NodeArg* norm_scale = builder.MakeInitializer<MLFloat16>({k}, MLFloat16(1.0f), MLFloat16(1.0f));
  const int64_t blocks_per_col = (k + block_size - 1) / block_size;
  NodeArg* q_weight = builder.MakeInitializer<uint8_t>({q_n, blocks_per_col, blob_size}, uint8_t{0}, uint8_t{15});
  NodeArg* q_scale = builder.MakeInitializer<MLFloat16>({q_n, blocks_per_col}, MLFloat16(1.0f), MLFloat16(1.0f));
  NodeArg* q_bias = (matmul_bias_variant == MatMulBiasVariant::kQOnly)
                        ? builder.MakeInitializer<MLFloat16>({q_n}, MLFloat16(0.0f), MLFloat16(0.0f))
                        : builder.MakeOptionalTensor();
  NodeArg* k_weight = builder.MakeInitializer<uint8_t>({kv_n, blocks_per_col, blob_size}, uint8_t{0}, uint8_t{15});
  NodeArg* k_scale = builder.MakeInitializer<MLFloat16>({kv_n, blocks_per_col}, MLFloat16(1.0f), MLFloat16(1.0f));
  NodeArg* k_bias = (matmul_bias_variant == MatMulBiasVariant::kKOnly)
                        ? builder.MakeInitializer<MLFloat16>({kv_n}, MLFloat16(0.0f), MLFloat16(0.0f))
                        : builder.MakeOptionalTensor();
  NodeArg* v_weight = builder.MakeInitializer<uint8_t>({kv_n, blocks_per_col, blob_size}, uint8_t{0}, uint8_t{15});
  NodeArg* v_scale = builder.MakeInitializer<MLFloat16>({kv_n, blocks_per_col}, MLFloat16(1.0f), MLFloat16(1.0f));
  NodeArg* v_bias = (matmul_bias_variant == MatMulBiasVariant::kVOnly)
                        ? builder.MakeInitializer<MLFloat16>({kv_n}, MLFloat16(0.0f), MLFloat16(0.0f))
                        : builder.MakeOptionalTensor();
  NodeArg* optional_tensor = builder.MakeOptionalTensor();

  NodeArg* norm_out = builder.MakeIntermediate<MLFloat16>(input_shape);
  NodeArg* optional_norm_output_1 = builder.MakeOptionalTensor();
  NodeArg* optional_norm_output_2 = builder.MakeOptionalTensor();
  NodeArg* residual_out = (with_skip_input && with_skip_output) ? builder.MakeIntermediate<MLFloat16>(input_shape) : nullptr;
  const std::vector<int64_t> q_output_shape = multirow_m != 0 ? std::vector<int64_t>{2, multirow_m, q_n}
                                                              : std::vector<int64_t>{1, q_n};
  const std::vector<int64_t> kv_output_shape = multirow_m != 0 ? std::vector<int64_t>{2, multirow_m, kv_n}
                                                               : std::vector<int64_t>{1, kv_n};
  NodeArg* q_output = builder.MakeOutput<MLFloat16>(q_output_shape);
  NodeArg* k_output = builder.MakeOutput<MLFloat16>(kv_output_shape);
  NodeArg* v_output = builder.MakeOutput<MLFloat16>(kv_output_shape);
  NodeArg* residual_passthrough = (with_skip_input && with_skip_output) ? builder.MakeOutput<MLFloat16>(input_shape) : nullptr;

  NodeAttributes q_attrs = MakeMatMulNBitsAttrs(k, q_n, block_size, bits, accuracy_level);
  NodeAttributes kv_attrs = MakeMatMulNBitsAttrs(k, kv_n, block_size, bits, accuracy_level);
  if (qlora) {
    for (auto* attrs : {&q_attrs, &kv_attrs}) {
      utils::SetNodeAttribute(utils::MakeAttribute("lora_bits", int64_t{8}), *attrs);
      utils::SetNodeAttribute(utils::MakeAttribute("lora_block_size", int64_t{32}), *attrs);
    }
  }

  NodeArg* norm_bias = (with_skip_input && skip_norm_variant == SkipNormVariant::kWithBiasInput)
                           ? builder.MakeInitializer<MLFloat16>({k}, MLFloat16(0.0f), MLFloat16(0.0f))
                           : nullptr;
  std::vector<NodeArg*> skip_norm_inputs{input, skip_input, norm_scale};
  if (norm_bias != nullptr) {
    skip_norm_inputs.push_back(norm_bias);
  }

  Node& norm = with_skip_input
                   ? builder.AddNode("SkipSimplifiedLayerNormalization",
                                     skip_norm_inputs,
                                     with_skip_output ? std::vector<NodeArg*>{norm_out, optional_norm_output_1, optional_norm_output_2, residual_out}
                                                      : std::vector<NodeArg*>{norm_out},
                                     kMSDomain)
                   : builder.AddNode("SimplifiedLayerNormalization", {input, norm_scale}, {norm_out});
  norm.AddAttribute("epsilon", 1e-6f);
  if (!with_skip_input && skip_norm_variant == SkipNormVariant::kAxisZero) {
    norm.AddAttribute("axis", static_cast<int64_t>(0));
  }

  auto projection_inputs = [&](NodeArg* weight, NodeArg* scale, NodeArg* bias, int64_t n) {
    std::vector<NodeArg*> inputs{norm_out, weight, scale};
    if (qlora) {
      inputs.push_back(builder.MakeInitializer<uint8_t>({32, 1, 32}, uint8_t{130}, uint8_t{131}));
      inputs.push_back(builder.MakeInitializer<MLFloat16>({32, 1}, MLFloat16(0.01f), MLFloat16(0.01f)));
      inputs.push_back(builder.MakeInitializer<uint8_t>({n, empty_adapter ? 0 : 1, 32}, uint8_t{130}, uint8_t{131}));
      inputs.push_back(builder.MakeInitializer<MLFloat16>({n, 1}, MLFloat16(0.01f), MLFloat16(0.01f)));
    } else {
      inputs.insert(inputs.end(), {optional_tensor, optional_tensor, bias});
    }
    return inputs;
  };
  const char* projection_op = qlora ? "MatMulNBitsQLoRA" : "MatMulNBits";
  Node& q_matmul = builder.AddNode(projection_op, projection_inputs(q_weight, q_scale, q_bias, q_n),
                                   {q_output}, kMSDomain, &q_attrs);
  Node& k_matmul = builder.AddNode(projection_op, projection_inputs(k_weight, k_scale, k_bias, kv_n),
                                   {k_output}, kMSDomain, &kv_attrs);
  Node& v_matmul = builder.AddNode(projection_op, projection_inputs(v_weight, v_scale, v_bias, kv_n),
                                   {v_output}, kMSDomain, &kv_attrs);

  SetWebGpuProvider(norm);
  SetWebGpuProvider(q_matmul);
  SetWebGpuProvider(k_matmul);
  SetWebGpuProvider(v_matmul);

  if (with_skip_output) {
    Node& residual_identity = builder.AddNode("Identity", {residual_out}, {residual_passthrough});
    SetWebGpuProvider(residual_identity);
  }
}

void BuildMatMulNBitsQkvWebGpuPattern(ModelTestBuilder& builder) {
  BuildMatMulNBitsQkvWebGpuPatternImpl(builder, false, false);
}

void BuildMatMulNBitsQkvWebGpuMultirowM2(ModelTestBuilder& builder) {
  BuildMatMulNBitsQkvWebGpuPatternImpl(builder, false, false, SkipNormVariant::kDefault,
                                       MatMulBiasVariant::kNone, false, false, 2);
}

void BuildMatMulNBitsQkvWebGpuMultirowM4(ModelTestBuilder& builder) {
  BuildMatMulNBitsQkvWebGpuPatternImpl(builder, false, false, SkipNormVariant::kDefault,
                                       MatMulBiasVariant::kNone, false, false, 4);
}

void BuildQLoRAQkvActive(ModelTestBuilder& builder) {
  BuildMatMulNBitsQkvWebGpuPatternImpl(builder, false, false, SkipNormVariant::kDefault,
                                       MatMulBiasVariant::kNone, true, false);
}

void BuildQLoRAQkvEmpty(ModelTestBuilder& builder) {
  BuildMatMulNBitsQkvWebGpuPatternImpl(builder, false, false, SkipNormVariant::kDefault,
                                       MatMulBiasVariant::kNone, true, true);
}

void BuildQLoRAQkvSkipActive(ModelTestBuilder& builder) {
  BuildMatMulNBitsQkvWebGpuPatternImpl(builder, true, true, SkipNormVariant::kDefault,
                                       MatMulBiasVariant::kNone, true, false);
}

void BuildQLoRAQkvSkipEmpty(ModelTestBuilder& builder) {
  BuildMatMulNBitsQkvWebGpuPatternImpl(builder, true, true, SkipNormVariant::kDefault,
                                       MatMulBiasVariant::kNone, true, true);
}

Status CheckQLoRAQkvFusedGraph(const Graph& graph) {
  const auto counts = CountOpsInGraph(graph);
  ORT_RETURN_IF_NOT(OpCount(counts, "com.microsoft.MatMulNBitsQLoRAQkv") == 1 &&
                        OpCount(counts, "com.microsoft.MatMulNBitsQLoRA") == 0 &&
                        OpCount(counts, "SimplifiedLayerNormalization") == 0,
                    "Expected one fused QLoRA QKV node.");
  for (const auto& node : graph.Nodes()) {
    if (node.OpType() == "MatMulNBitsQLoRAQkv") {
      ORT_RETURN_IF_NOT(node.InputDefs().size() == 24, "Fused QLoRA QKV input count differs.");
    }
  }
  return Status::OK();
}

Status CheckQLoRAQkvUnfusedGraph(const Graph& graph) {
  const auto counts = CountOpsInGraph(graph);
  ORT_RETURN_IF_NOT(OpCount(counts, "com.microsoft.MatMulNBitsQLoRAQkv") == 0 &&
                        OpCount(counts, "com.microsoft.MatMulNBitsQLoRA") == 3,
                    "QLoRA QKV must remain unfused without its WebGPU kernel.");
  return Status::OK();
}

void BuildMatMulNBitsQkvSkipWebGpuPattern(ModelTestBuilder& builder) {
  BuildMatMulNBitsQkvWebGpuPatternImpl(builder, true, false);
}

void BuildMatMulNBitsQkvSkipOutputPassthroughWebGpuPattern(ModelTestBuilder& builder) {
  BuildMatMulNBitsQkvWebGpuPatternImpl(builder, true, true);
}

void BuildMatMulNBitsQkvSkipWebGpuPatternWithSkipNormBias(ModelTestBuilder& builder) {
  BuildMatMulNBitsQkvWebGpuPatternImpl(builder, true, false, SkipNormVariant::kWithBiasInput);
}

void BuildMatMulNBitsQkvWebGpuPatternWithNormAxisZero(ModelTestBuilder& builder) {
  BuildMatMulNBitsQkvWebGpuPatternImpl(builder, false, false, SkipNormVariant::kAxisZero);
}

void BuildMatMulNBitsQkvWebGpuPatternWithQBias(ModelTestBuilder& builder) {
  BuildMatMulNBitsQkvWebGpuPatternImpl(builder, false, false,
                                       SkipNormVariant::kDefault,
                                       MatMulBiasVariant::kQOnly);
}

void BuildMatMulNBitsQkvWebGpuPatternWithKBias(ModelTestBuilder& builder) {
  BuildMatMulNBitsQkvWebGpuPatternImpl(builder, false, false,
                                       SkipNormVariant::kDefault,
                                       MatMulBiasVariant::kKOnly);
}

void BuildMatMulNBitsQkvWebGpuPatternWithVBias(ModelTestBuilder& builder) {
  BuildMatMulNBitsQkvWebGpuPatternImpl(builder, false, false,
                                       SkipNormVariant::kDefault,
                                       MatMulBiasVariant::kVOnly);
}

}  // namespace

TEST(MatMulNBitsQkvSchemaTest, EmptyResidualOutputWithoutSkip) {
  for (const bool qlora : {false, true}) {
    SCOPED_TRACE(qlora ? "QLoRA QKV" : "base QKV");
    std::unordered_map<std::string, int> domain_to_version{{kOnnxDomain, 21}, {kMSDomain, 1}};
    Model model("matmul_nbits_qkv_optional_output", false, ModelMetaData(), PathString(),
                IOnnxRuntimeOpSchemaRegistryList(), domain_to_version, {},
                DefaultLoggingManager().DefaultLogger());
    ModelTestBuilder builder(model.MainGraph());
    NodeArg* empty = builder.MakeOptionalTensor();
    NodeArg* a = builder.MakeInput<MLFloat16>({1, 32}, MLFloat16(1.0f), MLFloat16(1.0f));
    NodeArg* norm_scale = builder.MakeInitializer<MLFloat16>({32}, MLFloat16(1.0f), MLFloat16(1.0f));
    std::vector<NodeArg*> inputs{a, empty, norm_scale};
    for (int64_t n : {8, 4, 4}) {
      inputs.push_back(builder.MakeInitializer<uint8_t>({n, 1, 16}, uint8_t{0}, uint8_t{15}));
      inputs.push_back(builder.MakeInitializer<MLFloat16>({n, 1}, MLFloat16(1.0f), MLFloat16(1.0f)));
      inputs.push_back(empty);
    }
    if (qlora) {
      for (int64_t n : {8, 4, 4}) {
        inputs.push_back(builder.MakeInitializer<uint8_t>({32, 1, 32}, uint8_t{0}, uint8_t{255}));
        inputs.push_back(builder.MakeInitializer<MLFloat16>({32, 1}, MLFloat16(1.0f), MLFloat16(1.0f)));
        inputs.push_back(builder.MakeInitializer<uint8_t>({n, 1, 32}, uint8_t{0}, uint8_t{255}));
        inputs.push_back(builder.MakeInitializer<MLFloat16>({n, 1}, MLFloat16(1.0f), MLFloat16(1.0f)));
      }
    }

    NodeArg* q = builder.MakeOutput<MLFloat16>(std::nullopt);
    NodeArg* k = builder.MakeOutput<MLFloat16>(std::nullopt);
    NodeArg* v = builder.MakeOutput<MLFloat16>(std::nullopt);
    Node& node = builder.AddNode(qlora ? "MatMulNBitsQLoRAQkv" : "MatMulNBitsQkv",
                                 inputs, {q, k, v, empty}, kMSDomain);
    node.AddAttribute("K", int64_t{32});
    node.AddAttribute("Nq", int64_t{8});
    node.AddAttribute("Nkv", int64_t{4});
    node.AddAttribute("bits", int64_t{4});
    node.AddAttribute("block_size", int64_t{32});
    if (qlora) {
      node.AddAttribute("lora_bits", int64_t{8});
      node.AddAttribute("lora_block_size", int64_t{32});
    }
    builder.SetGraphOutputs();
    ASSERT_STATUS_OK(model.MainGraph().Resolve());
  }
}

TEST_F(GraphTransformationTests, MatMulNBitsQkvFusionFusesQLoRA) {
  ASSERT_STATUS_OK(TestGraphTransformer(
      BuildQLoRAQkvActive, 21, *logger_,
      std::make_unique<MatMulNBitsQkvFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}, true),
      TransformerLevel::Level2, 1, nullptr, CheckQLoRAQkvFusedGraph));
}

TEST_F(GraphTransformationTests, MatMulNBitsQkvFusionLeavesQLoRAWithoutKernel) {
  ASSERT_STATUS_OK(TestGraphTransformer(
      BuildQLoRAQkvActive, 21, *logger_,
      std::make_unique<MatMulNBitsQkvFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
      TransformerLevel::Level2, 0, nullptr, CheckQLoRAQkvUnfusedGraph));
}

TEST_F(GraphTransformationTests, MatMulNBitsQkvFusionQLoRANumerics) {
  if (!DefaultWebGpuExecutionProvider()) GTEST_SKIP() << "WebGPU EP unavailable in this build.";
  int case_index = 0;
  for (auto build : {BuildQLoRAQkvActive, BuildQLoRAQkvEmpty,
                     BuildQLoRAQkvSkipActive, BuildQLoRAQkvSkipEmpty}) {
    SCOPED_TRACE(case_index++);
    RunWebGpuFusionTransformerTest(
        build,
        [](InferenceSessionWrapper& session) { ASSERT_STATUS_OK(CheckQLoRAQkvFusedGraph(session.GetGraph())); },
        // The extra FP16 adapter projection can double the base QKV reduction-order difference on Metal.
        TransformerLevel::Level1, TransformerLevel::Level2, 21, 2e-3, 1e-2,
        std::make_unique<MatMulNBitsQkvFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}, true),
        [] { return DefaultWebGpuExecutionProvider(); });
  }
}

TEST_F(GraphTransformationTests, MatMulNBitsQkvFusionFusesWebGpuPattern) {
  ASSERT_STATUS_OK(TestGraphTransformer(
      BuildMatMulNBitsQkvWebGpuPattern,
      21,
      *logger_,
      std::make_unique<MatMulNBitsQkvFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
      TransformerLevel::Level2,
      1,
      nullptr,
      CheckMatMulNBitsQkvFusedGraph));
}

TEST_F(GraphTransformationTests, MatMulNBitsQkvFusionMatchesUnfusedWebGpuResults) {
  if (!DefaultWebGpuExecutionProvider()) {
    GTEST_SKIP() << "WebGPU EP unavailable in this build.";
  }

  auto check_transformed_graph = [](InferenceSessionWrapper& session) {
    ASSERT_STATUS_OK(CheckMatMulNBitsQkvFusedGraphImpl(session.GetGraph(),
                                                       /*expect_skip_sln_output=*/false,
                                                       /*expect_skip_input=*/false));
  };

  // Tolerance sized to the FP16 accumulation envelope of these kernels across Dawn/Tint versions;
  // baseline (3x MatMulNBits) and fused (single QKV decode) use different reduction trees.
  RunWebGpuFusionTransformerTest(
      BuildMatMulNBitsQkvWebGpuPattern,
      check_transformed_graph,
      TransformerLevel::Level1,
      TransformerLevel::Level2,
      21,
      2e-3,
      5e-3,
      std::make_unique<MatMulNBitsQkvFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
      []() { return DefaultWebGpuExecutionProvider(); });
}

TEST_F(GraphTransformationTests, MatMulNBitsQkvFusionMatchesUnfusedSmallMResults) {
  if (!DefaultWebGpuExecutionProvider()) {
    GTEST_SKIP() << "WebGPU EP unavailable in this build.";
  }

  auto check_transformed_graph = [](InferenceSessionWrapper& session) {
    ASSERT_STATUS_OK(CheckMatMulNBitsQkvFusedGraphImpl(session.GetGraph(),
                                                       /*expect_skip_sln_output=*/false,
                                                       /*expect_skip_input=*/false));
  };

  for (const auto& build_test_case : {BuildMatMulNBitsQkvWebGpuMultirowM2,
                                      BuildMatMulNBitsQkvWebGpuMultirowM4}) {
    RunWebGpuFusionTransformerTest(
        build_test_case, check_transformed_graph, TransformerLevel::Level1, TransformerLevel::Level2,
        21, 3e-2, 1e-2,
        std::make_unique<MatMulNBitsQkvFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
        []() { return DefaultWebGpuExecutionProvider(); });
  }
}

TEST_F(GraphTransformationTests, MatMulNBitsQkvFusionFusesSkipWebGpuPattern) {
  ASSERT_STATUS_OK(TestGraphTransformer(
      BuildMatMulNBitsQkvSkipWebGpuPattern,
      21,
      *logger_,
      std::make_unique<MatMulNBitsQkvFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
      TransformerLevel::Level2,
      1,
      nullptr,
      CheckMatMulNBitsQkvSkipFusedGraph));
}

TEST_F(GraphTransformationTests, MatMulNBitsQkvFusionMatchesUnfusedSkipWebGpuResults) {
  if (!DefaultWebGpuExecutionProvider()) {
    GTEST_SKIP() << "WebGPU EP unavailable in this build.";
  }

  auto check_transformed_graph = [](InferenceSessionWrapper& session) {
    ASSERT_STATUS_OK(CheckMatMulNBitsQkvFusedGraphImpl(session.GetGraph(),
                                                       /*expect_skip_sln_output=*/false,
                                                       /*expect_skip_input=*/true));
  };

  RunWebGpuFusionTransformerTest(
      BuildMatMulNBitsQkvSkipWebGpuPattern,
      check_transformed_graph,
      TransformerLevel::Level1,
      TransformerLevel::Level2,
      21,
      2e-3,
      5e-3,
      std::make_unique<MatMulNBitsQkvFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
      []() { return DefaultWebGpuExecutionProvider(); });
}

TEST_F(GraphTransformationTests, MatMulNBitsQkvFusionFusesSkipWebGpuPatternWithResidualOutputPassthrough) {
  ASSERT_STATUS_OK(TestGraphTransformer(
      BuildMatMulNBitsQkvSkipOutputPassthroughWebGpuPattern,
      21,
      *logger_,
      std::make_unique<MatMulNBitsQkvFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
      TransformerLevel::Level2,
      1,
      nullptr,
      CheckMatMulNBitsQkvSkipOutputPassthroughFusedGraph));
}

TEST_F(GraphTransformationTests, MatMulNBitsQkvFusionMatchesUnfusedSkipWebGpuResultsWithResidualOutputPassthrough) {
  if (!DefaultWebGpuExecutionProvider()) {
    GTEST_SKIP() << "WebGPU EP unavailable in this build.";
  }

  auto add_session_options = [](SessionOptions& so) {
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsDisableSpecifiedOptimizers,
                                                      "EliminateIdentity"));
  };

  auto check_transformed_graph = [](InferenceSessionWrapper& session) {
    ASSERT_STATUS_OK(CheckMatMulNBitsQkvFusedGraphImpl(session.GetGraph(),
                                                       /*expect_skip_sln_output=*/true,
                                                       /*expect_skip_input=*/true));
  };

  RunWebGpuFusionTransformerTest(
      BuildMatMulNBitsQkvSkipOutputPassthroughWebGpuPattern,
      check_transformed_graph,
      TransformerLevel::Level1,
      TransformerLevel::Level2,
      21,
      2e-3,
      5e-3,
      std::make_unique<MatMulNBitsQkvFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
      []() { return DefaultWebGpuExecutionProvider(); },
      add_session_options);
}

TEST_F(GraphTransformationTests, MatMulNBitsQkvFusionDoesNotFuseSkipWebGpuPatternWithSkipNormBiasInput) {
  ASSERT_STATUS_OK(TestGraphTransformer(
      BuildMatMulNBitsQkvSkipWebGpuPatternWithSkipNormBias,
      21,
      *logger_,
      std::make_unique<MatMulNBitsQkvFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
      TransformerLevel::Level2,
      0,
      nullptr,
      CheckMatMulNBitsQkvSkipPatternNotFusedGraph));
}

TEST_F(GraphTransformationTests, MatMulNBitsQkvFusionDoesNotFuseWebGpuPatternWithNonDefaultAxis) {
  ASSERT_STATUS_OK(TestGraphTransformer(
      BuildMatMulNBitsQkvWebGpuPatternWithNormAxisZero,
      21,
      *logger_,
      std::make_unique<MatMulNBitsQkvFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
      TransformerLevel::Level2,
      0,
      nullptr,
      CheckMatMulNBitsQkvPatternNotFusedGraph));
}

TEST_F(GraphTransformationTests, MatMulNBitsQkvFusionDoesNotFuseWebGpuPatternWithQMatMulBias) {
  ASSERT_STATUS_OK(TestGraphTransformer(
      BuildMatMulNBitsQkvWebGpuPatternWithQBias,
      21,
      *logger_,
      std::make_unique<MatMulNBitsQkvFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
      TransformerLevel::Level2,
      0,
      nullptr,
      CheckMatMulNBitsQkvPatternNotFusedGraph));
}

TEST_F(GraphTransformationTests, MatMulNBitsQkvFusionDoesNotFuseWebGpuPatternWithKMatMulBias) {
  ASSERT_STATUS_OK(TestGraphTransformer(
      BuildMatMulNBitsQkvWebGpuPatternWithKBias,
      21,
      *logger_,
      std::make_unique<MatMulNBitsQkvFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
      TransformerLevel::Level2,
      0,
      nullptr,
      CheckMatMulNBitsQkvPatternNotFusedGraph));
}

TEST_F(GraphTransformationTests, MatMulNBitsQkvFusionDoesNotFuseWebGpuPatternWithVMatMulBias) {
  ASSERT_STATUS_OK(TestGraphTransformer(
      BuildMatMulNBitsQkvWebGpuPatternWithVBias,
      21,
      *logger_,
      std::make_unique<MatMulNBitsQkvFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
      TransformerLevel::Level2,
      0,
      nullptr,
      CheckMatMulNBitsQkvPatternNotFusedGraph));
}

// The fused QKV decode kernel reads the enableMatmulFp32Accumulation provider option, and it is only
// reachable through this fusion, so the MatMulNBits op tests cannot exercise it. This is the same
// comparison as MatMulNBitsQkvFusionMatchesUnfusedWebGpuResults with the option on for both the
// baseline and the fused session: it fails if the f32 variant of the shader does not compile, if the
// template parameter is not propagated, or if the cache hint cannot separate the two variants.
TEST_F(GraphTransformationTests, MatMulNBitsQkvFusionMatchesUnfusedWebGpuResultsWithFp32Accumulation) {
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
    ASSERT_STATUS_OK(CheckMatMulNBitsQkvFusedGraphImpl(session.GetGraph(),
                                                       /*expect_skip_sln_output=*/false,
                                                       /*expect_skip_input=*/false));
  };

  RunWebGpuFusionTransformerTest(
      BuildMatMulNBitsQkvWebGpuPattern,
      check_transformed_graph,
      TransformerLevel::Level1,
      TransformerLevel::Level2,
      21,
      2e-3,
      5e-3,
      std::make_unique<MatMulNBitsQkvFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
      make_ep);
}

TEST_F(GraphTransformationTests, MatMulNBitsQkvFusionMaintainsGraphInvariantsUnderDeferredResolve) {
  class InvariantObserver final : public GraphTransformer {
   public:
    explicit InvariantObserver(bool& verified)
        : GraphTransformer("MatMulNBitsQkvInvariantObserver"), verified_(verified) {}

    bool CanDeferGraphResolve() const override { return true; }

   private:
    Status ApplyImpl(Graph& graph, bool& modified, int /*graph_level*/,
                     const logging::Logger& /*logger*/) const override {
      modified = false;
      ORT_RETURN_IF_NOT(graph.GraphResolveNeeded(),
                        "Expected deferred Graph::Resolve() to still be pending before InvariantObserver.");
      const Node* fused = nullptr;
      for (const auto& node : graph.Nodes()) {
        if (node.OpType() == "MatMulNBitsQkv") {
          fused = &node;
          break;
        }
      }
      ORT_RETURN_IF(fused == nullptr, "Expected fused MatMulNBitsQkv node.");
      ORT_RETURN_IF(fused->Op() == nullptr, "Fused MatMulNBitsQkv node must have bound OpSchema before Resolve().");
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
  Model model("matmul_nbits_qkv_deferred_invariants", false, ModelMetaData(), PathString(),
              IOnnxRuntimeOpSchemaRegistryList(), domain_to_version, {}, *logger_);
  ModelTestBuilder builder(model.MainGraph());
  BuildMatMulNBitsQkvWebGpuPattern(builder);
  builder.SetGraphOutputs();
  ASSERT_STATUS_OK(model.MainGraph().Resolve());

  bool observer_verified = false;
  GraphTransformerManager mgr{1};
  ASSERT_STATUS_OK(mgr.Register(
      std::make_unique<MatMulNBitsQkvFusion>(InlinedHashSet<std::string_view>{kWebGpuExecutionProvider}),
      TransformerLevel::Level2));
  ASSERT_STATUS_OK(mgr.Register(std::make_unique<InvariantObserver>(observer_verified), TransformerLevel::Level2));
  ASSERT_STATUS_OK(mgr.ApplyTransformers(model.MainGraph(), TransformerLevel::Level2, *logger_));
  EXPECT_TRUE(observer_verified);
  EXPECT_FALSE(model.MainGraph().GraphResolveNeeded());
  ASSERT_STATUS_OK(CheckMatMulNBitsQkvFusedGraphImpl(model.MainGraph(),
                                                     /*expect_skip_sln_output=*/false,
                                                     /*expect_skip_input=*/false));
}

#endif  // !defined(DISABLE_CONTRIB_OPS)

}  // namespace test
}  // namespace onnxruntime
