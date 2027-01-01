// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Cross-level agreement test (Major 1, Phase-A memory roadmap, issue microsoft/onnxruntime#29775)
// for the two-level MatMulNBits workspace-estimation pilot: it proves that the workspace *estimator
// function* agrees with the kernel-instance estimate and with the real runtime workspace request.
//
//   Level 1  : EstimateMatMulNBitsMemory(node, [shape,] device_prop) -- the same estimator function
//                                                                          that GetCapability() calls at
//                                                                          partition time; here it is invoked
//                                                                          DIRECTLY (no kernel).
//   Level 2  : OpKernel::DeclareWorkspaceRequirements(shapes)     -- constructed kernel instance
//                                                                    (virtual dispatch into MatMulNBits).
//   Runtime  : MatMulNBits<MLFloat16>::LastComputeWorkspaceBytes  -- recorded inside the CUTLASS GEMM
//                                                                    branch of the real Compute()
//                                                                    (read through the provider-world
//                                                                    probe in the .cc companion TU).
//
// The agreement tests exercise the estimator directly. GetCapabilityBudgetUsesLevel1Estimate separately
// drives the full estimator -> CUDA GetCapability -> resource-accountant budget path and verifies
// acceptance/rejection around the structured estimate.
//
// This translation unit runs a real InferenceSession, so it includes the core framework headers.
// Those cannot coexist with the CUDA-provider (shared-provider bridge) headers in one TU, so the two
// provider-world pieces it needs (the Level-1 estimate and the runtime probe) are reached through
// statically linked test adapters with opaque Node pointers. It lives in the CUDA-only unit-test module because that is the only
// place these provider-internal symbols are linkable. Requires a real CUDA device; skips otherwise.

#include "gtest/gtest.h"

#if !defined(USE_CUDA_MINIMAL) && !defined(DISABLE_CONTRIB_OPS)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>

#include "core/common/inlined_containers.h"
#include "core/framework/max_shape_inference.h"
#include "core/framework/max_shape_override.h"
#include "core/framework/node_shape_resolver.h"
#include "core/framework/op_kernel.h"
#include "core/framework/session_state.h"
#include "core/framework/tensor_shape.h"
#include "core/framework/workspace_requirement.h"
#include "core/graph/graph.h"
#include "core/graph/onnx_protobuf.h"
#include "core/providers/cuda/cuda_execution_provider.h"
#include "core/providers/cuda/cuda_execution_provider_info.h"
#include "core/session/onnxruntime_run_options_config_keys.h"
#include "core/session/onnxruntime_session_options_config_keys.h"

#include "contrib_ops/cuda/quantization/matmul_nbits_fp8_prefill.h"
#include "contrib_ops/cuda/quantization/matmul_nbits_workspace_estimate.h"

#include "test/providers/cuda/test_cases/cuda_test_bridge.h"
#include "test/providers/cuda/test_cases/matmul_nbits_workspace_test_probe.h"
#include "test/test_environment.h"
#include "test/unittest_util/framework_test_utils.h"
#include "test/util/include/asserts.h"
#include "test/util/include/inference_session_wrapper.h"
#include "test/util/include/scoped_env_vars.h"

namespace onnxruntime {
namespace test {

namespace {

// Representative fpA_intB-eligible configuration (matches the .cc file's CheckDefault): fp16 A, int4
// weights, block_size 32, N/K aligned. M is chosen >= 16 so the tactic profiler selects the CUTLASS
// GEMM tactic (not the GEMV cuda kernel); the GEMM branch is the one that records the runtime
// workspace size.
constexpr int64_t kE2eN = 256;
constexpr int64_t kE2eK = 1024;
constexpr int64_t kE2eM = 256;
constexpr int64_t kE2eBlockSize = 32;
constexpr int64_t kE2eBits = 4;
#if USE_FPA_INTB_GEMM
constexpr int64_t kWeightPrepackedSm80 = 1;
#endif
constexpr uint16_t kHalfOne = 0x3C00;    // 1.0 in IEEE-754 half precision.
constexpr uint16_t kBFloatOne = 0x3F80;  // 1.0 in bfloat16.

// Builds a minimal single-node MatMulNBits model and returns its serialized ModelProto bytes.
// The compact fpA_intB path does not support bias. Other builds use the valid optional-input
// layout [A, B, scales, "", "", bias] to exercise positional Level-2 shape resolution.
//
// When `m_dim_param` is null (default), input A's leading dimension is `m_dim_value` (default `kE2eM`),
// a concrete dim_value. When `m_dim_param` is non-null, that leading dimension is instead a *symbolic*
// dim (dim_param, e.g. "seq") with NO dim_value -- a genuinely dynamic shape. This is used by Test D
// (dynamic, no override -> graceful fallback) and by Test C, where a FreeDimensionOverrideByName later
// rewrites the symbolic dim into a concrete value at session init.
std::string BuildMatMulNBitsModelBytes(const char* m_dim_param = nullptr,
                                       int64_t weight_prepacked = 0,
                                       int64_t m_dim_value = kE2eM,
                                       int64_t n = kE2eN,
                                       int64_t k = kE2eK,
                                       uint8_t packed_weight_byte = 0,
                                       [[maybe_unused]] bool include_bias = true,
                                       int64_t bits = kE2eBits,
                                       int32_t elem_type = ONNX_NAMESPACE::TensorProto_DataType_FLOAT16,
                                       bool swiglu = false) {
  const int64_t k_blocks = (k + kE2eBlockSize - 1) / kE2eBlockSize;
  const int64_t blob_size = (kE2eBlockSize * bits + 7) / 8;  // 16 for int4, 32 for int8

  ONNX_NAMESPACE::ModelProto model;
  model.set_ir_version(ONNX_NAMESPACE::IR_VERSION);
  {
    auto* onnx_opset = model.add_opset_import();
    onnx_opset->set_domain("");
    onnx_opset->set_version(17);
    auto* ms_opset = model.add_opset_import();
    ms_opset->set_domain("com.microsoft");
    ms_opset->set_version(1);
  }

  auto* graph = model.mutable_graph();
  graph->set_name("matmul_nbits_workspace_e2e");

  // Sets a rank-2 fp16 (or bf16) shape. The leading dim is symbolic (dim_param) when `d0_param` is non-null,
  // otherwise it is the concrete value `d0`. The trailing dim is always the concrete value `d1`.
  auto set_fp16_shape = [elem_type](ONNX_NAMESPACE::ValueInfoProto* vi, const char* d0_param, int64_t d0,
                                    int64_t d1) {
    auto* tt = vi->mutable_type()->mutable_tensor_type();
    tt->set_elem_type(elem_type);
    auto* shape = tt->mutable_shape();
    auto* dim0 = shape->add_dim();
    if (d0_param != nullptr) {
      dim0->set_dim_param(d0_param);
    } else {
      dim0->set_dim_value(d0);
    }
    shape->add_dim()->set_dim_value(d1);
  };

  // Graph input A and output Y (both fp16). A's leading dim mirrors `m_dim_param`; Y's leading dim
  // mirrors it too so the declared output shape stays consistent with shape inference.
  auto* a = graph->add_input();
  a->set_name("A");
  set_fp16_shape(a, m_dim_param, m_dim_value, k);
  auto* y = graph->add_output();
  y->set_name("Y");
  set_fp16_shape(y, m_dim_param, m_dim_value, swiglu ? n / 2 : n);

  // B initializer: uint8 {N, k_blocks, blob_size}, filled with `packed_weight_byte`.
  auto* b = graph->add_initializer();
  b->set_name("B");
  b->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_UINT8);
  b->add_dims(n);
  b->add_dims(k_blocks);
  b->add_dims(blob_size);
  b->mutable_raw_data()->assign(static_cast<size_t>(n * k_blocks * blob_size),
                                static_cast<char>(packed_weight_byte));

  // scales initializer: fp16 (or bf16) {N, k_blocks}, all 1.0.
  auto* scales = graph->add_initializer();
  scales->set_name("scales");
  scales->set_data_type(elem_type);
  scales->add_dims(n);
  scales->add_dims(k_blocks);
  const size_t n_scales = static_cast<size_t>(n * k_blocks);
  const uint16_t one = elem_type == ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16 ? kBFloatOne : kHalfOne;
  std::string scale_raw(n_scales * sizeof(uint16_t), '\0');
  for (size_t i = 0; i < n_scales; ++i) {
    std::memcpy(&scale_raw[i * sizeof(uint16_t)], &one, sizeof(uint16_t));
  }
  *scales->mutable_raw_data() = std::move(scale_raw);

#if !USE_COMPACT_FPA_INTB_GEMM
  // Bias initializer: fp16 {N}, zero-filled. Supplying it after two omitted optional inputs is the
  // regression layout for positional Level-2 input-shape resolution.
  if (include_bias) {
    auto* bias = graph->add_initializer();
    bias->set_name("bias");
    bias->set_data_type(elem_type);
    bias->add_dims(n);
    bias->mutable_raw_data()->assign(static_cast<size_t>(n * sizeof(uint16_t)), '\0');
  }
#endif

  // MatMulNBits node.
  auto* node = graph->add_node();
  node->set_op_type("MatMulNBits");
  node->set_domain("com.microsoft");
  node->set_name("matmul_nbits");
  node->add_input("A");
  node->add_input("B");
  node->add_input("scales");
  node->add_input("");
  node->add_input("");
#if USE_COMPACT_FPA_INTB_GEMM
  node->add_input("");
#else
  node->add_input(include_bias ? "bias" : "");
#endif
  node->add_output("Y");
  auto add_int_attr = [node](const char* name, int64_t v) {
    auto* attr = node->add_attribute();
    attr->set_name(name);
    attr->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_INT);
    attr->set_i(v);
  };
  add_int_attr("K", k);
  add_int_attr("N", n);
  add_int_attr("block_size", kE2eBlockSize);
  add_int_attr("bits", bits);
  add_int_attr("accuracy_level", 0);
  if (weight_prepacked != 0) {
    add_int_attr("weight_prepacked", weight_prepacked);
  }
  if (swiglu) {
    auto* attr = node->add_attribute();
    attr->set_name("activation");
    attr->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_STRING);
    attr->set_s("swiglu");
  }

  std::string bytes;
  model.SerializeToString(&bytes);
  return bytes;
}

#if USE_FPA_INTB_GEMM
// Builds a trivial single-node fp32 Add model (X + Y -> Z, all [kAddM, kAddN]) and returns its
// serialized ModelProto bytes. Used by Test E as a control: Add does NOT override
// DeclareWorkspaceRequirements, so it must hit the OpKernel base-class no-op.
constexpr int64_t kAddM = 4;
constexpr int64_t kAddN = 8;

std::string BuildAddModelBytes() {
  ONNX_NAMESPACE::ModelProto model;
  model.set_ir_version(ONNX_NAMESPACE::IR_VERSION);
  auto* onnx_opset = model.add_opset_import();
  onnx_opset->set_domain("");
  onnx_opset->set_version(17);

  auto* graph = model.mutable_graph();
  graph->set_name("add_workspace_control");

  auto set_fp32_shape = [](ONNX_NAMESPACE::ValueInfoProto* vi, int64_t d0, int64_t d1) {
    auto* tt = vi->mutable_type()->mutable_tensor_type();
    tt->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
    auto* shape = tt->mutable_shape();
    shape->add_dim()->set_dim_value(d0);
    shape->add_dim()->set_dim_value(d1);
  };

  auto* x = graph->add_input();
  x->set_name("X");
  set_fp32_shape(x, kAddM, kAddN);
  auto* y = graph->add_input();
  y->set_name("Y");
  set_fp32_shape(y, kAddM, kAddN);
  auto* z = graph->add_output();
  z->set_name("Z");
  set_fp32_shape(z, kAddM, kAddN);

  auto* node = graph->add_node();
  node->set_op_type("Add");
  node->set_domain("");
  node->set_name("add");
  node->add_input("X");
  node->add_input("Y");
  node->add_output("Z");

  std::string bytes;
  model.SerializeToString(&bytes);
  return bytes;
}

#endif  // USE_FPA_INTB_GEMM

// fpA_intB eligibility requires compute capability >= 7.5 (see CheckFpAIntBEligibility in
// matmul_nbits.cc). Returns the compute capability (major*10+minor) of CUDA device 0, or -1 when no
// device is present. Tests that exercise the fpA_intB-eligible path must skip on older GPUs (rather
// than fail) so they stay portable across the varying-compute-capability CI GPUs.
int CudaDeviceComputeCapabilityOrNegative() {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    return -1;
  }
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
    return -1;
  }
  return prop.major * 10 + prop.minor;
}

#if USE_FPA_INTB_GEMM
// Minimum compute capability for the fpA_intB path (mirrors the production eligibility gate).
constexpr int kMinFpAIntBSm = 75;
#endif

// Returns the first node in `graph` whose op type matches `op_type`, or nullptr if none.
const Node* FindNodeByOpType(const Graph& graph, const std::string& op_type) {
  for (const auto& node : graph.Nodes()) {
    if (node.OpType() == op_type) {
      return &node;
    }
  }
  return nullptr;
}

std::optional<Level1MemoryEstimate> EstimateMemoryFromGraphProtoShape(
    gsl::span<const int64_t> input_a_shape,
    contrib::cuda::MatMulNBitsMemoryEstimateOptions options = {},
    gsl::span<const int64_t> inferred_shape = {},
    int64_t bits = kE2eBits,
    int device_major = 8,
    int l2_cache_bytes = 0,
    int32_t elem_type = ONNX_NAMESPACE::TensorProto_DataType_FLOAT16,
    int device_minor = 0) {
  ONNX_NAMESPACE::TypeProto input_type;
  auto* tensor_type = input_type.mutable_tensor_type();
  tensor_type->set_elem_type(elem_type);
  auto* shape = tensor_type->mutable_shape();
  for (const int64_t dimension : input_a_shape) {
    shape->add_dim()->set_dim_value(dimension);
  }
  NodeArg input_a{"A", &input_type};

  NodeAttributes attributes;
  auto add_int_attribute = [&attributes](const char* name, int64_t value) {
    ONNX_NAMESPACE::AttributeProto attribute;
    attribute.set_name(name);
    attribute.set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_INT);
    attribute.set_i(value);
    attributes.emplace(name, std::move(attribute));
  };
  add_int_attribute("N", kE2eN);
  add_int_attribute("K", kE2eK);
  add_int_attribute("block_size", kE2eBlockSize);
  add_int_attribute("bits", bits);

  const std::vector<NodeArg*> inputs{&input_a};
  const std::vector<NodeArg*> outputs;
  Node node{"matmul_nbits", "MatMulNBits", "", inputs, outputs, &attributes, "com.microsoft"};

  cudaDeviceProp device_prop{};
  device_prop.major = device_major;
  device_prop.minor = device_minor;
  device_prop.multiProcessorCount = 108;
  device_prop.l2CacheSize = l2_cache_bytes;
  return inferred_shape.empty()
             ? EstimateMatMulNBitsMemoryForTest(&node, device_prop, options)
             : EstimateMatMulNBitsMemoryForTest(&node, inferred_shape, device_prop, options);
}

#if USE_FPA_INTB_GEMM
std::optional<size_t> EstimateWorkspaceFromGraphProtoShape(
    gsl::span<const int64_t> input_a_shape) {
  const auto estimate = EstimateMemoryFromGraphProtoShape(input_a_shape);
  return estimate.has_value() ? estimate->runtime_workspace_bytes : std::nullopt;
}
#endif

}  // namespace

#if USE_FPA_INTB_GEMM
// Charge lazy prefill scratch without adding decode's constructor-only rotating buffers.
TEST(MatMulNBitsWorkspace, GetCapabilityBudgetChargesLazyProfileScratch) {
  const int device_sm = CudaDeviceComputeCapabilityOrNegative();
  if (device_sm < 0) {
    GTEST_SKIP() << "No CUDA device available; skipping budget integration test.";
  }
  if (device_sm < kMinFpAIntBSm) {
    GTEST_SKIP() << "Device compute capability " << device_sm << " < " << kMinFpAIntBSm
                 << "; MatMulNBits fpA_intB path is not eligible.";
  }

  // Prove that Level 1 and the kernel constructor both honor session config
  // over conflicting process-wide environment variables.
  ScopedEnvironmentVariables scoped_env(
      EnvVarMap{{"ORT_FPA_INTB_GEMM", optional<std::string>{"0"}},
                {"ORT_FPA_INTB_PROFILE_M", optional<std::string>{"2048"}}});
  const std::string model_bytes = BuildMatMulNBitsModelBytes(
      nullptr, 0, kE2eM, kE2eN, kE2eK, 0, false);

  // profile_m=1,16 limits constructor profiling to M=1 and M=16. The first M=256 run performs lazy
  // profiling. Its scratch is runtime transient memory and must be included in the hard budget,
  // while constructor-profile and PrePack_B scratch remain a non-additive initialization peak.
  {
    SessionOptions so;
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(
        kOrtSessionOptionsCudaFpAIntBGemm, "1"));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(
        kOrtSessionOptionsCudaFpAIntBProfileM, "1,16"));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(
        kOrtSessionOptionsResourceCudaPartitioningSettings, "2048,"));
    InferenceSessionWrapper session(so, GetEnvironment());
    auto cuda_ep = std::make_shared<CUDAExecutionProvider>(CUDAExecutionProviderInfo{});
    ASSERT_STATUS_OK(session.RegisterExecutionProvider(cuda_ep));
    ASSERT_STATUS_OK(session.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
    ASSERT_STATUS_OK(session.Initialize());

    const Node* mm_node = FindNodeByOpType(session.GetGraph(), "MatMulNBits");
    ASSERT_NE(mm_node, nullptr);
    EXPECT_EQ(mm_node->GetExecutionProviderType(), kCudaExecutionProvider);

    const auto estimate = EstimateMatMulNBitsMemoryForTest(
        mm_node, cuda_ep->GetDeviceProp(),
        {/*fpa_intb_gemm=*/std::string_view{"1"}, /*profile_m=*/std::string_view{"1,16"}});
    ASSERT_TRUE(estimate.has_value());
    ASSERT_TRUE(estimate->runtime_workspace_bytes.has_value());
    const size_t packed_weight_bytes = static_cast<size_t>(kE2eN * kE2eK) / 2;
    const size_t scale_bytes = static_cast<size_t>(kE2eN * kE2eK / kE2eBlockSize) * sizeof(uint16_t);
    const size_t matrix_bytes = packed_weight_bytes + scale_bytes;
    const size_t l2_bytes = static_cast<size_t>(cuda_ep->GetDeviceProp().l2CacheSize);
    ASSERT_LE(matrix_bytes, l2_bytes);
    const auto expected_profile_scratch = [&](size_t profile_m, size_t streaming_l2_bytes) {
      const size_t copies = streaming_l2_bytes == 0 ? 1 : 2 * streaming_l2_bytes / matrix_bytes + 1;
      const size_t runner_workspace = ((profile_m + 15) / 16) * ((kE2eN + 63) / 64) * 7 * sizeof(float);
      const std::array<size_t, 7> buffers{
          profile_m * kE2eK * sizeof(uint16_t), packed_weight_bytes * copies, scale_bytes * copies,
          scale_bytes, kE2eN * sizeof(uint16_t), profile_m * kE2eN * sizeof(uint16_t), runner_workspace};
      size_t scratch = 0;
      for (size_t bytes : buffers) {
        scratch += (bytes + 127) / 128 * 128;
      }
      return scratch;
    };
    const size_t streaming_decode_scratch = expected_profile_scratch(1, l2_bytes);
    const size_t larger_bucket_scratch = expected_profile_scratch(16, 0);
    const size_t prepack_scratch = packed_weight_bytes + 32 * sizeof(int32_t);
    ASSERT_GT(streaming_decode_scratch, larger_bucket_scratch);
    EXPECT_EQ(estimate->initialization_scratch_bytes,
              std::max({streaming_decode_scratch, larger_bucket_scratch, prepack_scratch}));
    EXPECT_EQ(estimate->runtime_transient_bytes, expected_profile_scratch(kE2eM, 0));
    EXPECT_LT(estimate->runtime_transient_bytes, expected_profile_scratch(kE2eM, l2_bytes));

    std::vector<MLFloat16> a_data(static_cast<size_t>(kE2eM * kE2eK), MLFloat16(0.0f));
    OrtValue a_value;
    CreateMLValue<MLFloat16>(std::array<int64_t, 2>{kE2eM, kE2eK}, a_data.data(), OrtMemoryInfo(), &a_value);
    NameMLValMap feeds;
    feeds.emplace("A", a_value);
    const std::vector<std::string> output_names{"Y"};
    std::vector<OrtValue> fetches;
    ASSERT_STATUS_OK(session.Run(feeds, output_names, &fetches));
  }

  // This budget admitted the node before lazy-profile scratch was charged.
  {
    SessionOptions so;
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(
        kOrtSessionOptionsCudaFpAIntBGemm, "1"));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(
        kOrtSessionOptionsCudaFpAIntBProfileM, "1,16"));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(
        kOrtSessionOptionsResourceCudaPartitioningSettings, "430,"));
    InferenceSessionWrapper session(so, GetEnvironment());
    ASSERT_STATUS_OK(session.RegisterExecutionProvider(
        std::make_shared<CUDAExecutionProvider>(CUDAExecutionProviderInfo{})));
    ASSERT_STATUS_OK(session.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
    ASSERT_STATUS_OK(session.Initialize());

    const Node* mm_node = FindNodeByOpType(session.GetGraph(), "MatMulNBits");
    ASSERT_NE(mm_node, nullptr);
    EXPECT_NE(mm_node->GetExecutionProviderType(), kCudaExecutionProvider);
  }
}

#endif  // USE_FPA_INTB_GEMM

TEST(MatMulNBitsWorkspace, LegacyLevel1EstimateRemainsAvailableWithoutFpA) {
  ScopedEnvironmentVariables scoped_env(
      EnvVarMap{{"ORT_MATMULNBITS_FORCE_CHUNKED", optional<std::string>{"0"}}});
  const std::array<int64_t, 2> shape{kE2eM, kE2eK};
  const auto estimate = EstimateMemoryFromGraphProtoShape(
      shape, {/*fpa_intb_gemm=*/std::string_view{"0"}});
  ASSERT_TRUE(estimate.has_value());
  EXPECT_EQ(estimate->runtime_workspace_bytes,
            std::optional<size_t>{kE2eN * kE2eK * sizeof(MLFloat16)});
  EXPECT_EQ(estimate->runtime_transient_bytes, 0U);
  EXPECT_EQ(estimate->persistent_prepack_bytes, 0U);
  EXPECT_EQ(estimate->initialization_scratch_bytes, 0U);
}

TEST(MatMulNBitsWorkspace, LegacyLevel2MatchesLevel1AndResolvedChunkPolicy) {
  if (CudaDeviceComputeCapabilityOrNegative() < 0) {
    GTEST_SKIP() << "A CUDA device is required to construct the kernel.";
  }

  for (const bool force_chunked : {false, true}) {
    SCOPED_TRACE(force_chunked ? "chunked" : "unchunked");
    ScopedEnvironmentVariables scoped_env(
        EnvVarMap{{"ORT_FPA_INTB_GEMM", optional<std::string>{"1"}},
                  {"ORT_MATMULNBITS_FORCE_CHUNKED", optional<std::string>{force_chunked ? "1" : "0"}},
                  {"ORT_MATMULNBITS_CHUNK_SIZE", optional<std::string>{"64"}}});
    const std::string model_bytes = BuildMatMulNBitsModelBytes("seq", 0, kE2eM, kE2eN, kE2eK, 0, false);
    SessionOptions so;
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBGemm, "0"));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaMatMulNBitsMChunkSize, "1"));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsResourceCudaPartitioningSettings, "4096,"));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsStrictWorkspaceVerification, "1"));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    InferenceSessionWrapper session(so, GetEnvironment());
    auto cuda_ep = std::make_shared<CUDAExecutionProvider>(CUDAExecutionProviderInfo{});
    ASSERT_STATUS_OK(session.RegisterExecutionProvider(cuda_ep));
    ASSERT_STATUS_OK(session.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
    ASSERT_STATUS_OK(session.Initialize());

    const Node* node = FindNodeByOpType(session.GetGraph(), "MatMulNBits");
    ASSERT_NE(node, nullptr);
    ASSERT_EQ(node->GetExecutionProviderType(), kCudaExecutionProvider);
    const auto estimate = EstimateMatMulNBitsMemoryForTest(
        node, cuda_ep->GetDeviceProp(), {/*fpa_intb_gemm=*/std::string_view{"0"}});
    ASSERT_TRUE(estimate.has_value());
    const size_t expected_workspace = static_cast<size_t>(force_chunked ? 64 : kE2eN) * kE2eK * sizeof(MLFloat16);
    EXPECT_EQ(estimate->runtime_workspace_bytes, std::optional<size_t>{expected_workspace});

    const OpKernel* kernel = session.GetSessionState().GetKernel(node->Index());
    ASSERT_NE(kernel, nullptr);
    const std::array<WorkspaceInputShape, 1> shapes{WorkspaceInputShape::PresentWithoutShape()};
    InlinedVector<WorkspaceRequirement> requirements;
    ASSERT_STATUS_OK(kernel->DeclareWorkspaceRequirements(gsl::make_span(shapes), requirements));
    ASSERT_EQ(requirements.size(), 1u);
    EXPECT_EQ(requirements[0].size_bytes, expected_workspace);
  }
}

TEST(MatMulNBitsWorkspace, GetCapabilityBudgetChargesLegacyDequantWorkspace) {
  if (CudaDeviceComputeCapabilityOrNegative() < 0) {
    GTEST_SKIP() << "No CUDA device available; skipping budget integration test.";
  }

  ScopedEnvironmentVariables scoped_env(
      EnvVarMap{{"ORT_FPA_INTB_GEMM", optional<std::string>{"0"}},
                {"ORT_MATMULNBITS_FORCE_CHUNKED", optional<std::string>{"0"}}});
  const std::string model_bytes = BuildMatMulNBitsModelBytes(
      nullptr, 0, kE2eM, kE2eN, kE2eK, 0, false);

  auto make_session_options = [](size_t memory_limit_kb) {
    SessionOptions session_options;
    ORT_THROW_IF_ERROR(session_options.config_options.AddConfigEntry(
        kOrtSessionOptionsCudaFpAIntBGemm, "0"));
    const std::string partitioning_settings =
        std::to_string(memory_limit_kb) + ",";
    ORT_THROW_IF_ERROR(session_options.config_options.AddConfigEntry(
        kOrtSessionOptionsResourceCudaPartitioningSettings,
        partitioning_settings.c_str()));
    return session_options;
  };

  {
    InferenceSessionWrapper session(make_session_options(1024),
                                    GetEnvironment());
    auto cuda_ep =
        std::make_shared<CUDAExecutionProvider>(
            CUDAExecutionProviderInfo{});
    ASSERT_STATUS_OK(session.RegisterExecutionProvider(cuda_ep));
    ASSERT_STATUS_OK(session.Load(
        model_bytes.data(), static_cast<int>(model_bytes.size())));
    ASSERT_STATUS_OK(session.Initialize());

    const Node* node =
        FindNodeByOpType(session.GetGraph(), "MatMulNBits");
    ASSERT_NE(node, nullptr);
    ASSERT_EQ(node->GetExecutionProviderType(),
              kCudaExecutionProvider);
    const auto estimate = EstimateMatMulNBitsMemoryForTest(
        node, cuda_ep->GetDeviceProp(),
        {/*fpa_intb_gemm=*/std::string_view{"0"}});
    ASSERT_TRUE(estimate.has_value());
    ASSERT_TRUE(estimate->runtime_workspace_bytes.has_value());
    EXPECT_EQ(*estimate->runtime_workspace_bytes,
              size_t{kE2eN * kE2eK * sizeof(MLFloat16)});
    EXPECT_EQ(estimate->persistent_prepack_bytes, 0U);
    EXPECT_EQ(estimate->initialization_scratch_bytes, 0U);
  }

  {
    // Static accounting plus the generic 50% fallback is below 500 KiB.
    // The route-complete legacy dequant estimate is above it.
    InferenceSessionWrapper session(make_session_options(500),
                                    GetEnvironment());
    ASSERT_STATUS_OK(session.RegisterExecutionProvider(
        std::make_shared<CUDAExecutionProvider>(
            CUDAExecutionProviderInfo{})));
    ASSERT_STATUS_OK(session.Load(
        model_bytes.data(), static_cast<int>(model_bytes.size())));
    ASSERT_STATUS_OK(session.Initialize());

    const Node* node =
        FindNodeByOpType(session.GetGraph(), "MatMulNBits");
    ASSERT_NE(node, nullptr);
    EXPECT_NE(node->GetExecutionProviderType(),
              kCudaExecutionProvider);
  }
}

#if USE_FPA_INTB_GEMM

TEST(MatMulNBitsWorkspace, RuntimeTransientPeakCoversRetainedWorkspaceDuringLazyTailProfiling) {
  ScopedEnvironmentVariables scoped_env(
      EnvVarMap{{"ORT_MATMULNBITS_FORCE_CHUNKED", optional<std::string>{"1"}}});
  struct TestCase {
    int64_t m;
    const char* chunk_size;
    const char* profile_m;
    size_t workspace_bytes;
    size_t preparation_peak_bytes;
  };
  const TestCase cases[]{
      // The 4096-row GEMM retains 28,672 bytes while the 2048-row tail profiles with 5,421,568 bytes.
      {6144, "4096", "1,4096", 28672, 5450240},
      {384, "256", "1,256", 1792, 494720},
      // Dynamic M can also encounter an unprofiled partial tail.
      {-1, "4096", "1,4096", 28672, 5450240},
      // A single launch profiles before allocating its ordinary workspace.
      {2048, "4096", "1,4096", 14336, 5421568},
      {384, "256", "1,2,4,8,16,32,64,128,256", 1792, 0},
  };
  for (const auto& test_case : cases) {
    SCOPED_TRACE(MakeString("M=", test_case.m, ", chunk_size=", test_case.chunk_size,
                            ", profile_m=", test_case.profile_m));
    const std::array<int64_t, 2> shape{test_case.m, kE2eK};
    const auto estimate = EstimateMemoryFromGraphProtoShape(
        shape,
        {/*fpa_intb_gemm=*/std::string_view{"1"},
         /*profile_m=*/std::string_view{test_case.profile_m},
         /*input_shape_is_upper_bound=*/false,
         /*m_chunk_size=*/std::string_view{test_case.chunk_size}});
    ASSERT_TRUE(estimate.has_value());
    EXPECT_EQ(estimate->runtime_workspace_bytes,
              std::optional<size_t>{test_case.workspace_bytes});
    EXPECT_EQ(estimate->runtime_transient_bytes, test_case.preparation_peak_bytes);
  }
}

TEST(MatMulNBitsWorkspace, Level1ChunkOptionsOverrideEnvironmentAndCapConstructorProfiling) {
  ScopedEnvironmentVariables scoped_env(
      EnvVarMap{{"ORT_FPA_INTB_GEMM", optional<std::string>{"0"}},
                {"ORT_FPA_INTB_PROFILE_M", optional<std::string>{"1,4096"}},
                {"ORT_MATMULNBITS_M_CHUNK_SIZE", optional<std::string>{"4096"}},
                {"ORT_MATMULNBITS_FORCE_CHUNKED", optional<std::string>{"1"}}});
  const std::array<int64_t, 2> shape{512, kE2eK};
  const auto estimate = EstimateMemoryFromGraphProtoShape(
      shape, {/*fpa_intb_gemm=*/std::string_view{"1"},
              /*profile_m=*/std::string_view{"1,2,4,8,16,32,64,128,256"},
              /*input_shape_is_upper_bound=*/false,
              /*m_chunk_size=*/std::string_view{"256"}});
  ASSERT_TRUE(estimate.has_value());
  EXPECT_EQ(estimate->runtime_workspace_bytes, std::optional<size_t>{1792});
  EXPECT_EQ(estimate->runtime_transient_bytes, 0U);

  const auto capped = EstimateMemoryFromGraphProtoShape(
      shape, {/*fpa_intb_gemm=*/std::string_view{"1"},
              /*profile_m=*/std::string_view{"1,4096"},
              /*input_shape_is_upper_bound=*/false,
              /*m_chunk_size=*/std::string_view{"256"}});
  const auto unchunked = EstimateMemoryFromGraphProtoShape(
      shape, {/*fpa_intb_gemm=*/std::string_view{"1"},
              /*profile_m=*/std::string_view{"1,4096"},
              /*input_shape_is_upper_bound=*/false,
              /*m_chunk_size=*/std::string_view{"0"}});
  ASSERT_TRUE(capped.has_value());
  ASSERT_TRUE(unchunked.has_value());
  EXPECT_LT(capped->initialization_scratch_bytes, unchunked->initialization_scratch_bytes);
}

TEST(MatMulNBitsWorkspace, Level1UpperBoundIncludesUnchunkedRowsBelowSizeGate) {
  ScopedEnvironmentVariables scoped_env(
      EnvVarMap{{"ORT_MATMULNBITS_FORCE_CHUNKED", optional<std::string>{"0"}}});
  // For N=256/K=1024 FP16, M=104857 is still unchunked; M=104858 is split into 256-row launches.
  const std::array<int64_t, 2> max_shape{104858, kE2eK};
  const std::array<int64_t, 2> dynamic_shape{-1, kE2eK};
  const auto bounded = EstimateMemoryFromGraphProtoShape(
      dynamic_shape, {/*fpa_intb_gemm=*/std::string_view{"1"},
                      /*profile_m=*/std::string_view{"1,256"},
                      /*input_shape_is_upper_bound=*/true,
                      /*m_chunk_size=*/std::string_view{"256"}},
      max_shape);
  const auto exact = EstimateMemoryFromGraphProtoShape(
      max_shape, {/*fpa_intb_gemm=*/std::string_view{"1"},
                  /*profile_m=*/std::string_view{"1,256"},
                  /*input_shape_is_upper_bound=*/false,
                  /*m_chunk_size=*/std::string_view{"256"}});
  ASSERT_TRUE(bounded.has_value());
  ASSERT_TRUE(exact.has_value());
  EXPECT_EQ(bounded->runtime_workspace_bytes, std::optional<size_t>{734048});
  EXPECT_EQ(exact->runtime_workspace_bytes, std::optional<size_t>{1792});
}

TEST(MatMulNBitsWorkspace, Level2CoversUnchunkedRowsBelowShapeHintAndUnknownM) {
  if (CudaDeviceComputeCapabilityOrNegative() < kMinFpAIntBSm) {
    GTEST_SKIP() << "The fpA_intB path requires a compatible CUDA device.";
  }

  ScopedEnvironmentVariables scoped_env(
      EnvVarMap{{"ORT_MATMULNBITS_FORCE_CHUNKED", optional<std::string>{"0"}}});
  const std::string model_bytes = BuildMatMulNBitsModelBytes("seq");
  SessionOptions so;
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBGemm, "1"));
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBProfileM, "1"));
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaMatMulNBitsMChunkSize, "256"));
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsMaxShapeOverride, "A:[104858,1024]"));
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsResourceCudaPartitioningSettings, "262144,"));
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsStrictWorkspaceVerification, "1"));
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  InferenceSessionWrapper session(so, GetEnvironment());
  auto cuda_ep = std::make_shared<CUDAExecutionProvider>(CUDAExecutionProviderInfo{});
  ASSERT_STATUS_OK(session.RegisterExecutionProvider(cuda_ep));
  ASSERT_STATUS_OK(session.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
  ASSERT_STATUS_OK(session.Initialize());

  const Node* node = FindNodeByOpType(session.GetGraph(), "MatMulNBits");
  ASSERT_NE(node, nullptr);
  ASSERT_EQ(node->GetExecutionProviderType(), kCudaExecutionProvider);
  const TensorShape max_shape({104858, kE2eK});
  const auto estimate = EstimateMatMulNBitsMemoryForTest(
      node, max_shape.GetDims(), cuda_ep->GetDeviceProp(),
      {/*fpa_intb_gemm=*/std::string_view{"1"},
       /*profile_m=*/std::string_view{"1"},
       /*input_shape_is_upper_bound=*/true,
       /*m_chunk_size=*/std::string_view{"256"}});
  ASSERT_TRUE(estimate.has_value());
  ASSERT_EQ(estimate->runtime_workspace_bytes, std::optional<size_t>{734048});

  const OpKernel* kernel = session.GetSessionState().GetKernel(node->Index());
  ASSERT_NE(kernel, nullptr);
  for (const auto& shape : {WorkspaceInputShape::PresentWithShape(max_shape),
                            WorkspaceInputShape::PresentWithoutShape()}) {
    const std::array<WorkspaceInputShape, 1> shapes{shape};
    InlinedVector<WorkspaceRequirement> requirements;
    ASSERT_STATUS_OK(kernel->DeclareWorkspaceRequirements(gsl::make_span(shapes), requirements));
    ASSERT_EQ(requirements.size(), 1u);
    EXPECT_EQ(requirements[0].size_bytes, *estimate->runtime_workspace_bytes);
  }
}

TEST(MatMulNBitsWorkspace, Level2DistinguishesStaticEmptyShapeFromZeroHint) {
  if (CudaDeviceComputeCapabilityOrNegative() < kMinFpAIntBSm) {
    GTEST_SKIP() << "The fpA_intB path requires a compatible CUDA device.";
  }

  for (const bool static_empty : {false, true}) {
    SCOPED_TRACE(static_empty ? "static empty shape" : "zero hint");
    const std::string model_bytes = BuildMatMulNBitsModelBytes(static_empty ? nullptr : "seq", 0, 0);
    SessionOptions so;
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBGemm, "1"));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBProfileM, "1"));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaMatMulNBitsMChunkSize, "0"));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    InferenceSessionWrapper session(so, GetEnvironment());
    ASSERT_STATUS_OK(session.RegisterExecutionProvider(
        std::make_shared<CUDAExecutionProvider>(CUDAExecutionProviderInfo{})));
    ASSERT_STATUS_OK(session.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
    ASSERT_STATUS_OK(session.Initialize());

    const Node* node = FindNodeByOpType(session.GetGraph(), "MatMulNBits");
    ASSERT_NE(node, nullptr);
    ASSERT_EQ(node->GetExecutionProviderType(), kCudaExecutionProvider);
    const OpKernel* kernel = session.GetSessionState().GetKernel(node->Index());
    ASSERT_NE(kernel, nullptr);
    const std::array<WorkspaceInputShape, 1> shapes{
        WorkspaceInputShape::PresentWithShape(TensorShape({0, kE2eK}))};
    InlinedVector<WorkspaceRequirement> requirements;
    ASSERT_STATUS_OK(kernel->DeclareWorkspaceRequirements(gsl::make_span(shapes), requirements));
    if (static_empty) {
      ASSERT_EQ(requirements.size(), 1u);
      EXPECT_EQ(requirements[0].size_bytes, 0u);
    } else {
      EXPECT_TRUE(requirements.empty());
    }
  }
}

TEST(MatMulNBitsWorkspace, Level2DequantScratchCoversChunkedShapeHintsAndUnknownM) {
  if (CudaDeviceComputeCapabilityOrNegative() < kMinFpAIntBSm) {
    GTEST_SKIP() << "The fpA_intB path requires a compatible CUDA device.";
  }

  ScopedEnvironmentVariables scoped_env(
      EnvVarMap{{"ORT_MATMULNBITS_FORCE_CHUNKED", optional<std::string>{"1"}}});
  const std::string model_bytes = BuildMatMulNBitsModelBytes(
      "seq", 0, kE2eM, kE2eN, kE2eK, 0, /*include_bias=*/false, /*bits=*/8);
  SessionOptions so;
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBGemm, "1"));
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBProfileM, "1"));
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaMatMulNBitsMChunkSize, "256"));
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBDequantGemmMinM, "512"));
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsMaxShapeOverride, "A:[1024,1024]"));
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsResourceCudaPartitioningSettings, "262144,"));
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsStrictWorkspaceVerification, "1"));
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  InferenceSessionWrapper session(so, GetEnvironment());
  auto cuda_ep = std::make_shared<CUDAExecutionProvider>(CUDAExecutionProviderInfo{});
  ASSERT_STATUS_OK(session.RegisterExecutionProvider(cuda_ep));
  ASSERT_STATUS_OK(session.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
  ASSERT_STATUS_OK(session.Initialize());

  const Node* node = FindNodeByOpType(session.GetGraph(), "MatMulNBits");
  ASSERT_NE(node, nullptr);
  ASSERT_EQ(node->GetExecutionProviderType(), kCudaExecutionProvider);
  const OpKernel* kernel = session.GetSessionState().GetKernel(node->Index());
  ASSERT_NE(kernel, nullptr);

  constexpr size_t kScratchBytes = static_cast<size_t>(kE2eN * kE2eK) * sizeof(MLFloat16);
  for (const int64_t rows : {int64_t{511}, int64_t{512}, int64_t{1024}, int64_t{-1}}) {
    SCOPED_TRACE(rows);
    const TensorShape shape({rows, kE2eK});
    const std::array<WorkspaceInputShape, 1> shapes{
        rows < 0 ? WorkspaceInputShape::PresentWithoutShape() : WorkspaceInputShape::PresentWithShape(shape)};
    InlinedVector<WorkspaceRequirement> requirements;
    ASSERT_STATUS_OK(kernel->DeclareWorkspaceRequirements(gsl::make_span(shapes), requirements));
    ASSERT_EQ(requirements.size(), 1u);
    EXPECT_EQ(requirements[0].size_bytes, rows == 511 ? 1792u : kScratchBytes);
  }
}

// At or above ep.cuda.fpa_intb_dequant_gemm_min_m the INT8 kernel dequantizes the weights into an [N, K] scratch matrix
// instead of requesting the CUTLASS GEMM workspace, so Level 1 reports the larger of the two. The threshold resolves
// like the kernel's: explicit option, else ORT_FPA_INTB_DEQUANT_GEMM_MIN_M, else 512 on SM 9.0 and 0 elsewhere.
TEST(MatMulNBitsWorkspace, Level1DequantGemmScratch) {
  constexpr size_t kScratchBytes = static_cast<size_t>(kE2eN * kE2eK) * sizeof(MLFloat16);
  // SM80 formula ceil(M / 16) * ceil(N / 64) * 7 * 4 with N = 256.
  constexpr size_t kCutlass256 = 1792;
  constexpr size_t kCutlass512 = 3584;
  constexpr size_t kCutlass4096 = 28672;

  ScopedEnvironmentVariables scoped_env(
      EnvVarMap{{"ORT_FPA_INTB_DEQUANT_GEMM_MIN_M", optional<std::string>{}},
                {"ORT_MATMULNBITS_M_CHUNK_SIZE", optional<std::string>{}},
                {"ORT_MATMULNBITS_FORCE_CHUNKED", optional<std::string>{"0"}}});

  const auto estimate = [](int64_t rows, int64_t bits, int device_major, std::optional<std::string_view> min_m,
                           std::optional<std::string_view> chunk_size = std::nullopt) {
    const std::array<int64_t, 2> shape{rows, kE2eK};
    return EstimateMemoryFromGraphProtoShape(
        shape,
        {/*fpa_intb_gemm=*/std::string_view{"1"}, /*profile_m=*/std::nullopt,
         /*input_shape_is_upper_bound=*/false, chunk_size, min_m},
        {}, bits, device_major);
  };
  const auto workspace = [&estimate](int64_t rows, int64_t bits, int device_major,
                                     std::optional<std::string_view> min_m,
                                     std::optional<std::string_view> chunk_size = std::nullopt) {
    const auto result = estimate(rows, bits, device_major, min_m, chunk_size);
    return result.has_value() ? result->runtime_workspace_bytes : std::nullopt;
  };

  // Default: on from 512 rows on SM 9.0, off elsewhere.
  EXPECT_EQ(workspace(512, 8, 9, std::nullopt), std::optional<size_t>{kScratchBytes});
  EXPECT_EQ(workspace(511, 8, 9, std::nullopt), std::optional<size_t>{kCutlass512});
  EXPECT_EQ(workspace(512, 8, 8, std::nullopt), std::optional<size_t>{kCutlass512});

  // Explicit thresholds; the scratch replaces the workspace only when it is larger.
  EXPECT_EQ(workspace(512, 8, 8, "512"), std::optional<size_t>{kScratchBytes});
  EXPECT_EQ(workspace(512, 8, 9, "0"), std::optional<size_t>{kCutlass512});
  EXPECT_EQ(workspace(512, 8, 9, "513"), std::optional<size_t>{kCutlass512});
  EXPECT_EQ(workspace(513, 8, 9, "513"), std::optional<size_t>{kScratchBytes});
  EXPECT_EQ(workspace(4096, 8, 8, "512"), std::optional<size_t>{kScratchBytes});
  EXPECT_EQ(workspace(4096, 8, 8, "8192"), std::optional<size_t>{kCutlass4096});

  // Symmetric INT4 in the SM80 layout (block 32 / 64 / 128) takes the route too; its scratch is the dequantized
  // [N, K] slice, which covers all 256 columns here.
  EXPECT_EQ(workspace(512, 4, 9, "512"), std::optional<size_t>{kScratchBytes});
  EXPECT_EQ(workspace(511, 4, 9, "512"), std::optional<size_t>{kCutlass512});

  // The dequantized copy serves every row, so it also replaces the chunked workspace, whether or not M is known.
  {
    ScopedEnvironmentVariables forced(EnvVarMap{{"ORT_MATMULNBITS_FORCE_CHUNKED", optional<std::string>{"1"}}});
    EXPECT_EQ(workspace(4096, 8, 8, "0", "256"), std::optional<size_t>{kCutlass256});
    EXPECT_EQ(workspace(4096, 8, 8, "512", "256"), std::optional<size_t>{kScratchBytes});
    EXPECT_EQ(workspace(-1, 8, 8, "0", "256"), std::optional<size_t>{kCutlass256});
    EXPECT_EQ(workspace(-1, 8, 8, "512", "256"), std::optional<size_t>{kScratchBytes});
    EXPECT_EQ(workspace(256, 8, 8, "512", "256"), std::optional<size_t>{kCutlass256});
  }

  // The environment variable applies only without an option, and an invalid one is not consulted when an option exists.
  {
    ScopedEnvironmentVariables env(EnvVarMap{{"ORT_FPA_INTB_DEQUANT_GEMM_MIN_M", optional<std::string>{"512"}}});
    EXPECT_EQ(workspace(512, 8, 8, std::nullopt), std::optional<size_t>{kScratchBytes});
    EXPECT_EQ(workspace(512, 8, 8, "0"), std::optional<size_t>{kCutlass512});
  }
  {
    ScopedEnvironmentVariables env(EnvVarMap{{"ORT_FPA_INTB_DEQUANT_GEMM_MIN_M", optional<std::string>{"invalid"}}});
    EXPECT_EQ(workspace(512, 8, 8, "512"), std::optional<size_t>{kScratchBytes});
    EXPECT_FALSE(estimate(512, 8, 8, std::nullopt).has_value());
  }

  // Values the kernel rejects at construction leave the node without a route-complete estimate.
  for (const char* invalid : {"-1", "", "1x", "many", "2147483648"}) {
    SCOPED_TRACE(std::string("value='") + invalid + "'");
    EXPECT_FALSE(estimate(512, 8, 8, std::string_view{invalid}).has_value());
  }
}

// The estimate charges rotating copies of the weights exactly where the tactic profiler makes them: INT4 weights for one
// row, and INT8 weights for up to eight rows if the tensor-core GEMV runs, which needs BF16 activations and SM 8.9.
TEST(MatMulNBitsWorkspace, Level1ProfileScratchMatchesTheTacticProfiler) {
  constexpr int kL2Bytes = 64 << 20;
  constexpr int32_t kFp16 = ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
  constexpr int32_t kBf16 = ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16;
  struct Case {
    int32_t elem_type;
    int bits;
    int device_sm;
    const char* disable_gemv_tc;
    bool one_row_rotates;
    bool eight_rows_rotate;
  };
  for (const Case& c : {Case{kBf16, 8, 90, "0", true, true}, Case{kBf16, 8, 89, "0", true, true},
                        Case{kBf16, 8, 90, "1", false, false}, Case{kBf16, 8, 86, "0", false, false},
                        Case{kBf16, 8, 80, "0", false, false}, Case{kFp16, 8, 90, "0", false, false},
                        Case{kFp16, 8, 80, "0", false, false}, Case{kBf16, 4, 90, "0", true, false},
                        Case{kFp16, 4, 80, "0", true, false}, Case{kFp16, 4, 80, "1", true, false}}) {
    SCOPED_TRACE(testing::Message() << (c.elem_type == kBf16 ? "bf16" : "fp16") << " bits=" << c.bits
                                    << " device_sm=" << c.device_sm << " disable_gemv_tc=" << c.disable_gemv_tc);
    // The constructor profiles M=1, and the first run with eight rows profiles M=8.
    const std::array<int64_t, 2> shape{8, kE2eK};
    contrib::cuda::MatMulNBitsMemoryEstimateOptions options{/*fpa_intb_gemm=*/std::string_view{"1"},
                                                            /*profile_m=*/std::string_view{"1"}};
    options.disable_gemv_tc = c.disable_gemv_tc;
    const auto estimate = EstimateMemoryFromGraphProtoShape(shape, options, {}, c.bits, c.device_sm / 10, kL2Bytes,
                                                            c.elem_type, c.device_sm % 10);
    ASSERT_TRUE(estimate.has_value());
    const TacticProfilerProblem problem{c.elem_type == kBf16, c.bits, static_cast<int>(kE2eN), static_cast<int>(kE2eK),
                                        c.device_sm, kL2Bytes, /*tensor_core_gemv=*/c.disable_gemv_tc[0] == '0'};
    EXPECT_EQ(estimate->initialization_scratch_bytes, GetTacticProfilerScratchBytes(problem, 1));
    EXPECT_EQ(estimate->runtime_transient_bytes, GetTacticProfilerScratchBytes(problem, 8));
    // One matrix is far smaller than L2 and its copies overflow it.
    EXPECT_EQ(estimate->initialization_scratch_bytes > size_t{kL2Bytes}, c.one_row_rotates);
    EXPECT_EQ(estimate->runtime_transient_bytes > size_t{kL2Bytes}, c.eight_rows_rotate);
  }

  // The environment variable applies without the option, and a value that the kernel rejects leaves no estimate.
  const auto transient_bytes = [](const char* env) {
    ScopedEnvironmentVariables scoped_env(EnvVarMap{{"ORT_DISABLE_FPA_INTB_GEMV_TC", optional<std::string>{env}}});
    const std::array<int64_t, 2> shape{8, kE2eK};
    const auto estimate = EstimateMemoryFromGraphProtoShape(
        shape, {/*fpa_intb_gemm=*/std::string_view{"1"}, /*profile_m=*/std::string_view{"1"}}, {}, /*bits=*/8,
        /*device_major=*/9, kL2Bytes, kBf16);
    return estimate.has_value() ? std::optional<size_t>{estimate->runtime_transient_bytes} : std::nullopt;
  };
  EXPECT_GT(transient_bytes("0").value_or(0), size_t{kL2Bytes});
  EXPECT_LT(transient_bytes("1").value_or(kL2Bytes), size_t{kL2Bytes});
  EXPECT_FALSE(transient_bytes("invalid").has_value());
}

// The hard budget charges the rotating copies only to a node whose profiler makes them, and GetCapability passes
// ep.cuda.disable_fpa_intb_gemv_tc on to the estimate. No other provider has a BF16 MatMulNBits, so the session fails to
// initialize without the CUDA kernel.
TEST(MatMulNBitsWorkspace, GetCapabilityBudgetChargesRotatingWeightsOnlyToTheTensorCoreGemv) {
  const int device_sm = CudaDeviceComputeCapabilityOrNegative();
  if (device_sm < 80) {
    GTEST_SKIP() << "BF16 MatMulNBits requires a CUDA device with sm >= 80";
  }
  const std::string model_bytes =
      BuildMatMulNBitsModelBytes(nullptr, 0, /*m_dim_value=*/8, kE2eN, kE2eK, 0, /*include_bias=*/false, /*bits=*/8,
                                 ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16);
  // Initializers, packed copies, output and the scratch with one weight matrix come to less than 1 MiB. The copies take
  // more than four times the L2 size.
  const auto fits_budget = [&](const char* disable_gemv_tc) {
    SessionOptions so;
    ORT_THROW_IF_ERROR(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBGemm, "1"));
    ORT_THROW_IF_ERROR(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBProfileM, "1"));
    ORT_THROW_IF_ERROR(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaDisableFpAIntBGemvTc, disable_gemv_tc));
    ORT_THROW_IF_ERROR(
        so.config_options.AddConfigEntry(kOrtSessionOptionsResourceCudaPartitioningSettings, "2048,"));
    InferenceSessionWrapper session(so, GetEnvironment());
    ORT_THROW_IF_ERROR(session.RegisterExecutionProvider(
        std::make_shared<CUDAExecutionProvider>(CUDAExecutionProviderInfo{})));
    ORT_THROW_IF_ERROR(session.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
    return session.Initialize().IsOK();
  };
  EXPECT_TRUE(fits_budget("1"));
  EXPECT_EQ(fits_budget("0"), device_sm < 89);
}

// The profiler times small row counts of INT8 weights on rotating copies of the weights, so one of those buckets can need
// more scratch than the largest one.
TEST(MatMulNBitsWorkspace, Level1LazyProfileScratchCoversEveryMissingBucket) {
  ScopedEnvironmentVariables scoped_env(
      EnvVarMap{{"ORT_MATMULNBITS_M_CHUNK_SIZE", optional<std::string>{}},
                {"ORT_MATMULNBITS_FORCE_CHUNKED", optional<std::string>{"0"}}});
  const auto transient_bytes = [](int64_t rows, std::string_view profile_m, bool rows_are_upper_bound = false) {
    const std::array<int64_t, 2> planning_shape{rows, kE2eK};
    const std::array<int64_t, 2> dynamic_shape{-1, kE2eK};
    const auto estimate = EstimateMemoryFromGraphProtoShape(
        rows_are_upper_bound ? dynamic_shape : planning_shape,
        {/*fpa_intb_gemm=*/std::string_view{"1"}, profile_m, rows_are_upper_bound},
        rows_are_upper_bound ? gsl::make_span(planning_shape) : gsl::span<const int64_t>{},
        /*bits=*/8, /*device_major=*/9, /*l2_cache_bytes=*/64 << 20, ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16);
    return estimate.has_value() ? estimate->runtime_transient_bytes : size_t{0};
  };

  const size_t bucket_8 = transient_bytes(8, "1");
  ASSERT_GT(bucket_8, transient_bytes(256, "1,2,4,8"));
  EXPECT_EQ(transient_bytes(256, "1", /*rows_are_upper_bound=*/true), bucket_8);
  EXPECT_EQ(transient_bytes(-1, "1"), bucket_8);
}

TEST(MatMulNBitsWorkspace, MaxShapeBudgetChargesMissingSmallerProfileBucket) {
  const int device_sm = CudaDeviceComputeCapabilityOrNegative();
  if (device_sm < 0) {
    GTEST_SKIP() << "No CUDA device available; skipping budget integration test.";
  }
  if (device_sm < kMinFpAIntBSm) {
    GTEST_SKIP() << "Device compute capability " << device_sm << " < " << kMinFpAIntBSm
                 << "; MatMulNBits fpA_intB path is not eligible.";
  }

  ScopedEnvironmentVariables scoped_env(
      EnvVarMap{{"ORT_FPA_INTB_GEMM", optional<std::string>{"0"}},
                {"ORT_FPA_INTB_PROFILE_M", optional<std::string>{"2048"}}});
  const std::string model_bytes = BuildMatMulNBitsModelBytes("seq");

  // Construction profiles only {1, 256}. The maximum-shape hint is a planning bound, not an exact
  // runtime shape, so M=64 remains valid and must reserve lazy-profile scratch in the hard budget.
  {
    SessionOptions so;
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBGemm, "1"));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBProfileM, "256"));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsMaxShapeOverride, "A:[256,1024]"));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(
        kOrtSessionOptionsResourceCudaPartitioningSettings, "1024,"));
    InferenceSessionWrapper session(so, GetEnvironment());
    auto cuda_ep = std::make_shared<CUDAExecutionProvider>(CUDAExecutionProviderInfo{});
    ASSERT_STATUS_OK(session.RegisterExecutionProvider(cuda_ep));
    ASSERT_STATUS_OK(session.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
    ASSERT_STATUS_OK(session.Initialize());

    const Node* mm_node = FindNodeByOpType(session.GetGraph(), "MatMulNBits");
    ASSERT_NE(mm_node, nullptr);
    EXPECT_EQ(mm_node->GetExecutionProviderType(), kCudaExecutionProvider);

    const TensorShape planning_shape({256, kE2eK});
    const auto estimate = EstimateMatMulNBitsMemoryForTest(
        mm_node, planning_shape.GetDims(), cuda_ep->GetDeviceProp(),
        {/*fpa_intb_gemm=*/std::string_view{"1"},
         /*profile_m=*/std::string_view{"256"},
         /*input_shape_is_upper_bound=*/true});
    ASSERT_TRUE(estimate.has_value());
    const TensorShape missing_bucket_shape({128, kE2eK});
    const auto missing_bucket_estimate = EstimateMatMulNBitsMemoryForTest(
        mm_node, missing_bucket_shape.GetDims(), cuda_ep->GetDeviceProp(),
        {/*fpa_intb_gemm=*/std::string_view{"1"},
         /*profile_m=*/std::string_view{"256"}});
    ASSERT_TRUE(missing_bucket_estimate.has_value());
    EXPECT_EQ(estimate->runtime_transient_bytes, missing_bucket_estimate->runtime_transient_bytes);
    EXPECT_GT(estimate->runtime_transient_bytes, size_t{0});

    constexpr int64_t runtime_m = 64;
    std::vector<MLFloat16> a_data(static_cast<size_t>(runtime_m * kE2eK), MLFloat16(0.0f));
    OrtValue a_value;
    CreateMLValue<MLFloat16>(std::array<int64_t, 2>{runtime_m, kE2eK}, a_data.data(), OrtMemoryInfo(), &a_value);
    NameMLValMap feeds;
    feeds.emplace("A", a_value);
    const std::vector<std::string> output_names{"Y"};
    std::vector<OrtValue> fetches;
    ASSERT_STATUS_OK(session.Run(feeds, output_names, &fetches));
  }

  {
    SessionOptions so;
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBGemm, "1"));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBProfileM, "256"));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsMaxShapeOverride, "A:[256,1024]"));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(
        kOrtSessionOptionsResourceCudaPartitioningSettings, "430,"));
    InferenceSessionWrapper session(so, GetEnvironment());
    ASSERT_STATUS_OK(session.RegisterExecutionProvider(
        std::make_shared<CUDAExecutionProvider>(CUDAExecutionProviderInfo{})));
    ASSERT_STATUS_OK(session.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
    ASSERT_STATUS_OK(session.Initialize());

    const Node* mm_node = FindNodeByOpType(session.GetGraph(), "MatMulNBits");
    ASSERT_NE(mm_node, nullptr);
    EXPECT_NE(mm_node->GetExecutionProviderType(), kCudaExecutionProvider);
  }
}

TEST(MatMulNBitsWorkspace, GetCapabilityBudgetDoesNotDuplicateOfflinePrepackedGpuWeight) {
  const int device_sm = CudaDeviceComputeCapabilityOrNegative();
  if (device_sm < 0) {
    GTEST_SKIP() << "No CUDA device available; skipping budget integration test.";
  }
  if (device_sm < kMinFpAIntBSm) {
    GTEST_SKIP() << "Device compute capability " << device_sm << " < " << kMinFpAIntBSm
                 << "; MatMulNBits fpA_intB path is not eligible.";
  }

  const std::string model_bytes =
      BuildMatMulNBitsModelBytes(nullptr, kWeightPrepackedSm80);

  ScopedEnvironmentVariables scoped_env(
      EnvVarMap{{"ORT_FPA_INTB_PROFILE_M", optional<std::string>{"256"}}});

  // Profile the static M=256 bucket up front so lazy-profile scratch does not
  // affect this threshold. The 500 KiB budget is above initializer + output +
  // scale destination + runtime workspace, but below that value plus a duplicate
  // packed-weight destination. CUDA must accept the node because PrePack_B reuses
  // the already GPU-resident offline-prepacked initializer.
  SessionOptions so;
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(
      kOrtSessionOptionsResourceCudaPartitioningSettings, "500,"));
  InferenceSessionWrapper session(so, GetEnvironment());
  ASSERT_STATUS_OK(session.RegisterExecutionProvider(
      std::make_shared<CUDAExecutionProvider>(CUDAExecutionProviderInfo{})));
  ASSERT_STATUS_OK(session.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
  ASSERT_STATUS_OK(session.Initialize());

  const Node* mm_node = FindNodeByOpType(session.GetGraph(), "MatMulNBits");
  ASSERT_NE(mm_node, nullptr);
  EXPECT_EQ(mm_node->GetExecutionProviderType(), kCudaExecutionProvider);
}

TEST(MatMulNBitsWorkspace, KnownZeroPartialLeadingShapesLevel1GraphProto) {
  ScopedEnvironmentVariables scoped_env(EnvVarMap{{"ORT_FPA_INTB_GEMM", optional<std::string>{"1"}}});

  const std::vector<TensorShapeVector> known_zero_shapes{
      {0, -1, kE2eK},
      {-1, 0, kE2eK},
      {std::numeric_limits<int64_t>::max(), 2, 0, kE2eK},
  };
  for (const auto& shape : known_zero_shapes) {
    SCOPED_TRACE(TensorShape{shape}.ToString());
    EXPECT_EQ(EstimateWorkspaceFromGraphProtoShape(shape), std::optional<size_t>{0});
  }

  const TensorShapeVector unknown_shape{-1, 2, kE2eK};
  EXPECT_FALSE(EstimateWorkspaceFromGraphProtoShape(unknown_shape).has_value());
  const TensorShapeVector overflowing_shape{
      std::numeric_limits<int64_t>::max(), 2, kE2eK};
  EXPECT_FALSE(EstimateWorkspaceFromGraphProtoShape(overflowing_shape).has_value());
}

TEST(MatMulNBitsWorkspace, KnownZeroPartialLeadingShapesLevel2TensorShape) {
  const std::vector<TensorShapeVector> known_zero_shapes{
      {0, -1, kE2eK},
      {-1, 0, kE2eK},
      {std::numeric_limits<int64_t>::max(), 2, 0, kE2eK},
  };
  for (const auto& dimensions : known_zero_shapes) {
    const TensorShape shape{dimensions};
    SCOPED_TRACE(shape.ToString());
    EXPECT_EQ(onnxruntime::contrib::cuda::ComputeMatMulNBitsLeadingDimProduct(shape.GetDims()),
              std::optional<int64_t>{0});
  }

  const TensorShape unknown_shape({-1, 2, kE2eK});
  EXPECT_FALSE(onnxruntime::contrib::cuda::ComputeMatMulNBitsLeadingDimProduct(
                   unknown_shape.GetDims())
                   .has_value());
  const TensorShape overflowing_shape(
      {std::numeric_limits<int64_t>::max(), 2, kE2eK});
  EXPECT_FALSE(onnxruntime::contrib::cuda::ComputeMatMulNBitsLeadingDimProduct(
                   overflowing_shape.GetDims())
                   .has_value());
}

TEST(MatMulNBitsWorkspace, EndToEndWorkspaceAgreement) {
  const int device_sm = CudaDeviceComputeCapabilityOrNegative();
  if (device_sm < 0) {
    GTEST_SKIP() << "No CUDA device available; skipping end-to-end workspace test.";
  }
  if (device_sm < kMinFpAIntBSm) {
    GTEST_SKIP() << "Device compute capability " << device_sm << " < " << kMinFpAIntBSm
                 << "; MatMulNBits fpA_intB path is not eligible, so the eligible-path assertions "
                    "cannot hold. Skipping.";
  }

  // Enable the fpA_intB path via the environment so the direct Level-1 estimate and
  // the kernel constructor observe the same eligibility setting.
  ScopedEnvironmentVariables scoped_env(EnvVarMap{{"ORT_FPA_INTB_GEMM", optional<std::string>{"1"}}});

  // Keep M dynamic so the same session and kernel instance can execute both the ordinary and
  // empty-output cases.
  const std::string model_bytes = BuildMatMulNBitsModelBytes("seq");

  SessionOptions so;
  so.session_logid = "MatMulNBitsWorkspaceE2E";
  InferenceSessionWrapper session(so, GetEnvironment());

  auto cuda_ep = std::make_shared<CUDAExecutionProvider>(CUDAExecutionProviderInfo{});
  ASSERT_STATUS_OK(session.RegisterExecutionProvider(cuda_ep));
  ASSERT_STATUS_OK(session.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));

  // Production computes estimation-only shadow shapes before initialization can prepack and remove
  // initializer data from the executable graph. Do the same for the ordinary and empty shapes.
  const TensorShape positive_a_shape({kE2eM, kE2eK});
  MaxShapeOverrideMap positive_shape_override;
  positive_shape_override.emplace("A", positive_a_shape);
  MaxShapeInferenceResult positive_inferred_shapes;
  ASSERT_STATUS_OK(InferMaxShapes(session.GetGraph(), positive_shape_override, positive_inferred_shapes));

  const TensorShape zero_m_a_shape({0, kE2eK});
  MaxShapeOverrideMap zero_m_shape_override;
  zero_m_shape_override.emplace("A", zero_m_a_shape);
  MaxShapeInferenceResult zero_m_inferred_shapes;
  ASSERT_STATUS_OK(InferMaxShapes(session.GetGraph(), zero_m_shape_override, zero_m_inferred_shapes));

  ASSERT_STATUS_OK(session.Initialize());

  // Locate the MatMulNBits node and confirm it was assigned to the CUDA EP (fpA_intB eligible).
  const Graph& graph = session.GetGraph();
  const Node* mm_node = FindNodeByOpType(graph, "MatMulNBits");
  ASSERT_NE(mm_node, nullptr) << "MatMulNBits node not found in the graph.";
  ASSERT_EQ(mm_node->GetExecutionProviderType(), onnxruntime::kCudaExecutionProvider)
      << "MatMulNBits node was not assigned to the CUDA EP.";

  // ---- Level 1: the estimator function GetCapability() uses, invoked directly on the node + device
  //      properties and the concrete estimation shape for this run. ----
  const std::optional<Level1MemoryEstimate> level1 =
      EstimateMatMulNBitsMemoryForTest(
          mm_node, positive_a_shape.GetDims(), cuda_ep->GetDeviceProp());
  ASSERT_TRUE(level1.has_value()) << "Level-1 estimate returned nullopt for an eligible node.";
  const auto static_shape_with_bound_option =
      EstimateMatMulNBitsMemoryForTest(
          mm_node, positive_a_shape.GetDims(), cuda_ep->GetDeviceProp(),
          {/*fpa_intb_gemm=*/std::string_view{"1"},
           /*profile_m=*/std::string_view{"256"},
           /*input_shape_is_upper_bound=*/true});
  ASSERT_TRUE(static_shape_with_bound_option.has_value());
  // The initial profile set is {1, 256}; an upper bound of M=256 must reserve
  // lazy-profile scratch for the largest missing rounded bucket, M=128.
  EXPECT_EQ(static_shape_with_bound_option->runtime_transient_bytes, size_t{492928});
  ASSERT_TRUE(level1->runtime_workspace_bytes.has_value())
      << "Level-1 runtime workspace was not estimable for a static input shape.";
  const size_t level1_runtime_workspace = *level1->runtime_workspace_bytes;
  EXPECT_EQ(level1_runtime_workspace, 1792u);

  // ---- Level 2: instance-level estimate from the constructed kernel and production positional
  //      shape resolver. The two internal missing inputs must not prevent the override from being
  //      reached, and the known bias after those holes must retain index 5. ----
  const OpKernel* op_kernel = session.GetSessionState().GetKernel(mm_node->Index());
  ASSERT_NE(op_kernel, nullptr) << "No kernel constructed for the MatMulNBits node.";

  const auto input_shapes =
      ResolveNodeInputShapes(*mm_node, &graph, positive_inferred_shapes);
  ASSERT_NE(input_shapes[0].GetShape(), nullptr);
  EXPECT_EQ(*input_shapes[0].GetShape(), TensorShape({kE2eM, kE2eK}));
  ASSERT_EQ(input_shapes.size(), 6u);
  EXPECT_EQ(input_shapes[3].GetState(), WorkspaceInputShapeState::Missing);
  EXPECT_EQ(input_shapes[4].GetState(), WorkspaceInputShapeState::Missing);
#if USE_COMPACT_FPA_INTB_GEMM
  EXPECT_EQ(input_shapes[5].GetState(), WorkspaceInputShapeState::Missing);
#else
  EXPECT_EQ(input_shapes[5].GetState(), WorkspaceInputShapeState::PresentWithShape);
#endif
  InlinedVector<WorkspaceRequirement> requirements;
  // DeclareWorkspaceRequirements is virtual on OpKernel; this dispatches into the MatMulNBits override.
  ASSERT_STATUS_OK(op_kernel->DeclareWorkspaceRequirements(gsl::make_span(input_shapes), requirements));
  ASSERT_EQ(requirements.size(), static_cast<size_t>(1))
      << "Level-2 DeclareWorkspaceRequirements did not report exactly one workspace slot.";
  const size_t level2 = requirements[0].size_bytes;
  EXPECT_EQ(level2, 1792u);

  auto shapeless_optional_shapes = input_shapes;
  shapeless_optional_shapes[3] = WorkspaceInputShape::PresentWithoutShape();
  InlinedVector<WorkspaceRequirement> shapeless_optional_requirements;
  ASSERT_STATUS_OK(op_kernel->DeclareWorkspaceRequirements(
      gsl::make_span(shapeless_optional_shapes), shapeless_optional_requirements));
  ASSERT_EQ(shapeless_optional_requirements.size(), 1u);
  EXPECT_EQ(shapeless_optional_requirements[0].size_bytes, level2);

  // K comes from the kernel attribute, so a partial input-A shape with an unknown final K dimension
  // remains estimable as long as every leading dimension is known.
  const std::array<WorkspaceInputShape, 1> unknown_k_shapes{
      WorkspaceInputShape::PresentWithShape(TensorShape({4, -1}))};
  InlinedVector<WorkspaceRequirement> unknown_k_requirements;
  ASSERT_STATUS_OK(op_kernel->DeclareWorkspaceRequirements(
      gsl::make_span(unknown_k_shapes), unknown_k_requirements));
  ASSERT_EQ(unknown_k_requirements.size(), 1u);
  EXPECT_GT(unknown_k_requirements[0].size_bytes, 0u);

  // Zero-shaped hints do not prove this dynamic node has an empty runtime output.
  const std::vector<TensorShapeVector> known_zero_partial_shapes{
      {0, -1, kE2eK},
      {-1, 0, kE2eK},
      {std::numeric_limits<int64_t>::max(), 2, 0, kE2eK},
  };
  for (const auto& dimensions : known_zero_partial_shapes) {
    SCOPED_TRACE(TensorShape{dimensions}.ToString());
    const std::array<WorkspaceInputShape, 1> shapes{
        WorkspaceInputShape::PresentWithShape(TensorShape{dimensions})};
    InlinedVector<WorkspaceRequirement> known_zero_requirements;
    ASSERT_STATUS_OK(op_kernel->DeclareWorkspaceRequirements(
        gsl::make_span(shapes), known_zero_requirements));
    EXPECT_TRUE(known_zero_requirements.empty());
  }

  const std::array<WorkspaceInputShape, 1> shapeless_a{
      WorkspaceInputShape::PresentWithoutShape()};
  InlinedVector<WorkspaceRequirement> shapeless_a_requirements;
  ASSERT_STATUS_OK(op_kernel->DeclareWorkspaceRequirements(
      gsl::make_span(shapeless_a), shapeless_a_requirements));
  EXPECT_TRUE(shapeless_a_requirements.empty());

  const std::array<WorkspaceInputShape, 1> missing_a{WorkspaceInputShape{}};
  InlinedVector<WorkspaceRequirement> missing_a_requirements;
  ASSERT_STATUS_OK(op_kernel->DeclareWorkspaceRequirements(
      gsl::make_span(missing_a), missing_a_requirements));
  EXPECT_TRUE(missing_a_requirements.empty());

  // ---- Runtime: run once and read the workspace size the CUTLASS runner actually requested. ----
  std::vector<MLFloat16> a_data(static_cast<size_t>(kE2eM * kE2eK), MLFloat16(0.0f));
  OrtValue a_value;
  CreateMLValue<MLFloat16>(std::array<int64_t, 2>{kE2eM, kE2eK}, a_data.data(), OrtMemoryInfo(), &a_value);

  NameMLValMap feeds;
  feeds.emplace("A", a_value);
  const std::vector<std::string> output_names{"Y"};
  std::vector<OrtValue> fetches;
  ASSERT_STATUS_OK(session.Run(feeds, output_names, &fetches));

  const size_t runtime = GetMatMulNBitsLastComputeWorkspaceBytes(op_kernel);

  std::cout << "[ WORKSPACE ] Level1(runtime)=" << level1_runtime_workspace
            << " bytes, Level1(runtime transient)=" << level1->runtime_transient_bytes
            << " bytes, Level1(persistent prepack)=" << level1->persistent_prepack_bytes
            << " bytes, Level1(initialization scratch)=" << level1->initialization_scratch_bytes
            << " bytes, Level2(declare)=" << level2
            << " bytes, runtime(request)=" << runtime << " bytes" << std::endl;

  // Guard against a trivially-satisfied 0 == 0 == 0: a real CUTLASS GEMM workspace for this config is
  // strictly positive (ceil(M/16)*ceil(N/64)*SPLIT_K_LIMIT*sizeof(float) on SM80). A zero here would
  // mean the GEMV path was taken (runtime never recorded) or the estimate degenerated.
  EXPECT_GT(runtime, static_cast<size_t>(0))
      << "Runtime workspace request was 0 - the CUTLASS GEMM branch did not run (GEMV path?).";

  // The whole point of the pilot: all three must be exactly equal.
  EXPECT_EQ(level1_runtime_workspace, level2)
      << "Level 1 runtime workspace (" << level1_runtime_workspace << ") != Level 2 (" << level2 << ")";
  EXPECT_EQ(level2, runtime)
      << "Level 2 (" << level2 << ") != runtime request (" << runtime << "). A runtime value of 0 "
      << "usually means the GEMV path was taken instead of the CUTLASS GEMM branch.";
  EXPECT_EQ(level1_runtime_workspace, runtime)
      << "Level 1 runtime workspace (" << level1_runtime_workspace
      << ") != runtime request (" << runtime << ")";

  // ---- Empty-output parity on the same dynamic-shape session and kernel. ----
  // Level 1 knows that m == 0 and must return a known zero, including for native SM90.
  const std::optional<size_t> zero_m_level1 =
      EstimateMatMulNBitsWorkspaceForTest(
          mm_node, zero_m_a_shape.GetDims(), cuda_ep->GetDeviceProp());
  ASSERT_TRUE(zero_m_level1.has_value());
  EXPECT_EQ(*zero_m_level1, 0u);

  // Resolve the concrete empty shape through the same production shadow-inference and positional
  // resolver used for shape hints. The two optional holes and the bias must retain their positions.
  const auto zero_m_input_shapes =
      ResolveNodeInputShapes(*mm_node, &graph, zero_m_inferred_shapes);
  ASSERT_NE(zero_m_input_shapes[0].GetShape(), nullptr);
  EXPECT_EQ(*zero_m_input_shapes[0].GetShape(), zero_m_a_shape);
  ASSERT_EQ(zero_m_input_shapes.size(), 6u);
  EXPECT_EQ(zero_m_input_shapes[3].GetState(), WorkspaceInputShapeState::Missing);
  EXPECT_EQ(zero_m_input_shapes[4].GetState(), WorkspaceInputShapeState::Missing);
#if USE_COMPACT_FPA_INTB_GEMM
  EXPECT_EQ(zero_m_input_shapes[5].GetState(), WorkspaceInputShapeState::Missing);
#else
  EXPECT_EQ(zero_m_input_shapes[5].GetState(), WorkspaceInputShapeState::PresentWithShape);
#endif

  InlinedVector<WorkspaceRequirement> zero_m_requirements;
  ASSERT_STATUS_OK(op_kernel->DeclareWorkspaceRequirements(
      gsl::make_span(zero_m_input_shapes), zero_m_requirements));
  EXPECT_TRUE(zero_m_requirements.empty());

  MLFloat16 unused_zero_m_storage{};
  OrtValue zero_m_a_value;
  CreateMLValue<MLFloat16>(std::array<int64_t, 2>{0, kE2eK}, &unused_zero_m_storage,
                           OrtMemoryInfo(), &zero_m_a_value);
  NameMLValMap zero_m_feeds;
  zero_m_feeds.emplace("A", zero_m_a_value);
  std::vector<OrtValue> zero_m_fetches;
  ASSERT_STATUS_OK(session.Run(zero_m_feeds, output_names, &zero_m_fetches));
  ASSERT_EQ(zero_m_fetches.size(), 1u);
  ASSERT_TRUE(zero_m_fetches[0].IsTensor());
  EXPECT_EQ(zero_m_fetches[0].Get<Tensor>().Shape(), TensorShape({0, kE2eN}));

  const size_t zero_m_runtime = GetMatMulNBitsLastComputeWorkspaceBytes(op_kernel);
  std::cout << "[ WORKSPACE ZERO-M ] Level1=" << *zero_m_level1
            << " bytes, Level2=empty, runtime(request)=" << zero_m_runtime << " bytes" << std::endl;
  EXPECT_EQ(zero_m_runtime, 0u)
      << "The same kernel must replace its prior positive capture with zero for an m == 0 run.";
}

// ---------------------------------------------------------------------------
// M chunking is size-gated: this small node (M x (N + K) far below 256 MiB) keeps the unchunked
// workspace even with a chunk size set; ORT_MATMULNBITS_FORCE_CHUNKED bypasses the gate.
// ---------------------------------------------------------------------------
TEST(MatMulNBitsWorkspace, MChunkSizeGate) {
  const int device_sm = CudaDeviceComputeCapabilityOrNegative();
  if (device_sm < kMinFpAIntBSm) {
    GTEST_SKIP() << "MatMulNBits fpA_intB path requires a CUDA device with sm >= " << kMinFpAIntBSm;
  }

  const std::string model_bytes = BuildMatMulNBitsModelBytes();
  for (const bool force : {false, true}) {
    SCOPED_TRACE(force ? "forced" : "size-gated");
    ScopedEnvironmentVariables scoped_env(
        EnvVarMap{{"ORT_FPA_INTB_GEMM", optional<std::string>{"1"}},
                  {"ORT_MATMULNBITS_M_CHUNK_SIZE", optional<std::string>{"32"}},
                  {"ORT_MATMULNBITS_FORCE_CHUNKED", optional<std::string>{force ? "1" : "0"}}});

    SessionOptions so;
    InferenceSessionWrapper session(so, GetEnvironment());
    auto cuda_ep = std::make_shared<CUDAExecutionProvider>(CUDAExecutionProviderInfo{});
    ASSERT_STATUS_OK(session.RegisterExecutionProvider(cuda_ep));
    ASSERT_STATUS_OK(session.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
    ASSERT_STATUS_OK(session.Initialize());

    const Node* mm_node = FindNodeByOpType(session.GetGraph(), "MatMulNBits");
    ASSERT_NE(mm_node, nullptr);
    const OpKernel* op_kernel = session.GetSessionState().GetKernel(mm_node->Index());
    ASSERT_NE(op_kernel, nullptr);

    const std::array<WorkspaceInputShape, 1> shapes{
        WorkspaceInputShape::PresentWithShape(TensorShape({kE2eM, kE2eK}))};
    InlinedVector<WorkspaceRequirement> requirements;
    ASSERT_STATUS_OK(op_kernel->DeclareWorkspaceRequirements(gsl::make_span(shapes), requirements));
    ASSERT_EQ(requirements.size(), 1u);

    std::vector<MLFloat16> a_data(static_cast<size_t>(kE2eM * kE2eK), MLFloat16(0.0f));
    OrtValue a_value;
    CreateMLValue<MLFloat16>(std::array<int64_t, 2>{kE2eM, kE2eK}, a_data.data(), OrtMemoryInfo(), &a_value);
    NameMLValMap feeds;
    feeds.emplace("A", a_value);
    std::vector<OrtValue> fetches;
    const std::vector<std::string> output_names{"Y"};
    ASSERT_STATUS_OK(session.Run(feeds, output_names, &fetches));
    const size_t runtime = GetMatMulNBitsLastComputeWorkspaceBytes(op_kernel);

    // SM80 formula ceil(M / 16) * ceil(N / 64) * 7 * 4: 256 rows -> 1792 bytes, one 32-row chunk -> 224. (Chunks of
    // up to 16 rows may take the tensor-core GEMV, which needs no workspace.)
    const size_t expected = force ? 224u : 1792u;
    EXPECT_EQ(requirements[0].size_bytes, expected);
    EXPECT_EQ(runtime, expected);
  }
}

// N+K gives a raw 256 MiB cutoff of 8160 rows, but M=4097 rounds to an 8192-row profiler bucket whose
// A/C scratch exceeds that limit. The launch must therefore use the 4096-row chunk and a 1-row tail.
TEST(MatMulNBitsWorkspace, MChunkSizeGateRoundsDownAtProfilerBoundary) {
  const int device_sm = CudaDeviceComputeCapabilityOrNegative();
  if (device_sm < kMinFpAIntBSm) {
    GTEST_SKIP() << "MatMulNBits fpA_intB path requires a CUDA device with sm >= " << kMinFpAIntBSm;
  }

  constexpr int64_t kGateM = 4097;
  constexpr int64_t kGateN = 16384;
  constexpr int64_t kGateK = 64;  // The SM80 INT4 GEMM layout requires K to be a multiple of 64.
  constexpr int64_t kChunkRows = 4096;
  constexpr uint8_t kPackedWeightByte = 0x99;  // Every int4 value is 9; implicit zero point is 8.

  ScopedEnvironmentVariables scoped_env(
      EnvVarMap{{"ORT_FPA_INTB_GEMM", optional<std::string>{"0"}},
                {"ORT_FPA_INTB_PROFILE_M", optional<std::string>{"1"}},
                {"ORT_MATMULNBITS_M_CHUNK_SIZE", optional<std::string>{"0"}},
                {"ORT_MATMULNBITS_FORCE_CHUNKED", optional<std::string>{"0"}}});

  const std::string model_bytes =
      BuildMatMulNBitsModelBytes(nullptr, 0, kGateM, kGateN, kGateK, kPackedWeightByte);
  SessionOptions so;
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBGemm, "1"));
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBProfileM, "1"));
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaMatMulNBitsMChunkSize, "4096"));
  // Keep the CUTLASS route: on SM 9.0 the dequantize + cuBLAS route would otherwise take this INT4 node from 512 rows
  // and declare its weight scratch instead of the chunked GEMM workspace checked here.
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBDequantGemmMinM, "0"));

  InferenceSessionWrapper session(so, GetEnvironment());
  CUDAExecutionProviderInfo cuda_info{};
  cuda_info.enable_cuda_graph = true;
  auto cuda_ep = std::make_shared<CUDAExecutionProvider>(cuda_info);
  ASSERT_STATUS_OK(session.RegisterExecutionProvider(cuda_ep));
  ASSERT_STATUS_OK(session.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
  ASSERT_STATUS_OK(session.Initialize());

  const Node* mm_node = FindNodeByOpType(session.GetGraph(), "MatMulNBits");
  ASSERT_NE(mm_node, nullptr);
  ASSERT_EQ(mm_node->GetExecutionProviderType(), kCudaExecutionProvider);
  const OpKernel* op_kernel = session.GetSessionState().GetKernel(mm_node->Index());
  ASSERT_NE(op_kernel, nullptr);

  const std::array<WorkspaceInputShape, 1> input_shapes{
      WorkspaceInputShape::PresentWithShape(TensorShape({kGateM, kGateK}))};
  InlinedVector<WorkspaceRequirement> requirements;
  ASSERT_STATUS_OK(op_kernel->DeclareWorkspaceRequirements(gsl::make_span(input_shapes), requirements));
  ASSERT_EQ(requirements.size(), 1u);

  // SM80 formula: ceil(M/16) * ceil(N/64) * 7 * 4 bytes, evaluated for one 4096-row chunk.
  const size_t expected_workspace =
      static_cast<size_t>((kChunkRows + 15) / 16) * static_cast<size_t>((kGateN + 63) / 64) * 7 * 4;
  EXPECT_EQ(requirements[0].size_bytes, expected_workspace);

  std::vector<MLFloat16> a_data(static_cast<size_t>(kGateM * kGateK), MLFloat16(1.0f));
  OrtValue a_value;
  CreateMLValue<MLFloat16>(std::array<int64_t, 2>{kGateM, kGateK}, a_data.data(), OrtMemoryInfo(), &a_value);
  NameMLValMap feeds;
  feeds.emplace("A", a_value);
  std::vector<OrtValue> fetches;
  const std::vector<std::string> output_names{"Y"};
  // CUDA graph replay reuses the captured output allocation.
  for (int run = 0; run < 3; ++run) {
    ASSERT_STATUS_OK(session.Run(feeds, output_names, &fetches));
  }
  EXPECT_TRUE(cuda_ep->IsGraphCaptured(0));
  ASSERT_EQ(fetches.size(), 1u);
  ASSERT_TRUE(fetches[0].IsTensor());

  const Tensor& output = fetches[0].Get<Tensor>();
  ASSERT_EQ(output.Shape(), TensorShape({kGateM, kGateN}));
  const MLFloat16* output_data = output.Data<MLFloat16>();
  for (const int64_t row : std::array<int64_t, 4>{0, kChunkRows - 1, kChunkRows, kGateM - 1}) {
    for (const int64_t column : std::array<int64_t, 3>{0, kGateN / 2, kGateN - 1}) {
      EXPECT_NEAR(static_cast<float>(output_data[row * kGateN + column]), static_cast<float>(kGateK), 0.1f)
          << "row=" << row << ", column=" << column;
    }
  }

  const size_t runtime_workspace = GetMatMulNBitsLastComputeWorkspaceBytes(op_kernel);
  EXPECT_EQ(runtime_workspace, expected_workspace);
}

// Large-M INT8 route (ep.cuda.fpa_intb_dequant_gemm_min_m): ComputeInternal dequantizes the weights into an [N, K]
// scratch matrix instead of requesting the CUTLASS GEMM workspace. Level 1, Level 2 and the runtime request must agree
// on that scratch, and on the CUTLASS workspace below the threshold or when the route is off.
TEST(MatMulNBitsWorkspace, DequantGemmScratchAgreementAcrossLevels) {
  const int device_sm = CudaDeviceComputeCapabilityOrNegative();
  if (device_sm < kMinFpAIntBSm) {
    GTEST_SKIP() << "MatMulNBits fpA_intB path requires a CUDA device with sm >= " << kMinFpAIntBSm;
  }

  constexpr int64_t kRows = 512;
  constexpr int64_t kInt8 = 8;
  constexpr uint8_t kPackedWeightByte = 0x88;  // 136 minus the implicit zero point 128 dequantizes to 8.
  constexpr size_t kScratchBytes = static_cast<size_t>(kE2eN * kE2eK) * sizeof(MLFloat16);
  const auto cutlass_bytes = [](int64_t rows) {
    // SM80 formula: ceil(M / 16) * ceil(N / 64) * 7 * sizeof(float).
    return static_cast<size_t>((rows + 15) / 16) * static_cast<size_t>((kE2eN + 63) / 64) * 7 * sizeof(float);
  };

  // The session options must win over these conflicting environment values in the estimator and in the kernel.
  ScopedEnvironmentVariables scoped_env(
      EnvVarMap{{"ORT_FPA_INTB_GEMM", optional<std::string>{"0"}},
                {"ORT_FPA_INTB_DEQUANT_GEMM_MIN_M", optional<std::string>{"1"}},
                {"ORT_MATMULNBITS_M_CHUNK_SIZE", optional<std::string>{"0"}},
                {"ORT_MATMULNBITS_FORCE_CHUNKED", optional<std::string>{"0"}}});

  const std::string model_bytes = BuildMatMulNBitsModelBytes(
      nullptr, 0, kRows, kE2eN, kE2eK, kPackedWeightByte, /*include_bias=*/false, kInt8);

  for (const int64_t min_m : {int64_t{512}, int64_t{513}, int64_t{0}}) {
    const std::string min_m_option = std::to_string(min_m);
    SCOPED_TRACE("ep.cuda.fpa_intb_dequant_gemm_min_m=" + min_m_option);
    const auto expected_bytes = [&](int64_t rows) {
      return min_m > 0 && rows >= min_m ? std::max(cutlass_bytes(rows), kScratchBytes) : cutlass_bytes(rows);
    };

    SessionOptions so;
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBGemm, "1"));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(
        kOrtSessionOptionsCudaFpAIntBDequantGemmMinM, min_m_option.c_str()));
    InferenceSessionWrapper session(so, GetEnvironment());
    auto cuda_ep = std::make_shared<CUDAExecutionProvider>(CUDAExecutionProviderInfo{});
    ASSERT_STATUS_OK(session.RegisterExecutionProvider(cuda_ep));
    ASSERT_STATUS_OK(session.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
    ASSERT_STATUS_OK(session.Initialize());

    const Node* mm_node = FindNodeByOpType(session.GetGraph(), "MatMulNBits");
    ASSERT_NE(mm_node, nullptr);
    ASSERT_EQ(mm_node->GetExecutionProviderType(), kCudaExecutionProvider);
    const OpKernel* op_kernel = session.GetSessionState().GetKernel(mm_node->Index());
    ASSERT_NE(op_kernel, nullptr);

    for (const int64_t rows : {int64_t{511}, kRows, int64_t{513}, int64_t{4096}}) {
      SCOPED_TRACE("M=" + std::to_string(rows));
      const std::array<int64_t, 2> a_shape{rows, kE2eK};
      const auto level1 = EstimateMatMulNBitsMemoryForTest(
          mm_node, a_shape, cuda_ep->GetDeviceProp(),
          {/*fpa_intb_gemm=*/std::string_view{"1"}, /*profile_m=*/std::nullopt,
           /*input_shape_is_upper_bound=*/false, /*m_chunk_size=*/std::nullopt,
           /*dequant_gemm_min_m=*/std::string_view{min_m_option}});
      ASSERT_TRUE(level1.has_value());
      ASSERT_TRUE(level1->runtime_workspace_bytes.has_value());
      EXPECT_EQ(*level1->runtime_workspace_bytes, expected_bytes(rows));

      const std::array<WorkspaceInputShape, 1> input_shapes{
          WorkspaceInputShape::PresentWithShape(TensorShape({rows, kE2eK}))};
      InlinedVector<WorkspaceRequirement> requirements;
      ASSERT_STATUS_OK(op_kernel->DeclareWorkspaceRequirements(gsl::make_span(input_shapes), requirements));
      ASSERT_EQ(requirements.size(), 1u);
      EXPECT_EQ(requirements[0].size_bytes, expected_bytes(rows));
    }

    // A = 1 and every weight = 8 give Y = 8 * K, which both routes compute exactly.
    std::vector<MLFloat16> a_data(static_cast<size_t>(kRows * kE2eK), MLFloat16(1.0f));
    OrtValue a_value;
    CreateMLValue<MLFloat16>(std::array<int64_t, 2>{kRows, kE2eK}, a_data.data(), OrtMemoryInfo(), &a_value);
    NameMLValMap feeds;
    feeds.emplace("A", a_value);
    const std::vector<std::string> output_names{"Y"};
    std::vector<OrtValue> fetches;
    ASSERT_STATUS_OK(session.Run(feeds, output_names, &fetches));
    ASSERT_EQ(fetches.size(), 1u);
    ASSERT_TRUE(fetches[0].IsTensor());

    EXPECT_EQ(GetMatMulNBitsLastComputeWorkspaceBytes(op_kernel), expected_bytes(kRows));
    const Tensor& output = fetches[0].Get<Tensor>();
    ASSERT_EQ(output.Shape(), TensorShape({kRows, kE2eN}));
    const MLFloat16* output_data = output.Data<MLFloat16>();
    size_t mismatches = 0;
    for (int64_t i = 0; i < kRows * kE2eN; ++i) {
      mismatches += static_cast<float>(output_data[i]) != static_cast<float>(8 * kE2eK) ? 1 : 0;
    }
    EXPECT_EQ(mismatches, 0u);
  }
}

// Runs A = 1 with `rows` rows from CUDA memory, `offset` bytes after an aligned address, through a node whose weights
// all have the value `weight`, checks Y = weight * K, and returns the scratch that the kernel asked for.
size_t RunFromCudaMemory(InferenceSessionWrapper& session, const RunOptions& run_options, const OpKernel* op_kernel,
                         int64_t rows, size_t offset, float weight) {
  const auto allocator = session.GetSessionState().GetAllocator(
      OrtDevice(OrtDevice::GPU, OrtDevice::MemType::DEFAULT, OrtDevice::VendorIds::NVIDIA, 0));
  ORT_ENFORCE(allocator != nullptr);
  const std::vector<MLFloat16> ones(static_cast<size_t>(rows * kE2eK), MLFloat16(1.0f));
  const size_t a_bytes = ones.size() * sizeof(MLFloat16);
  const auto a_buffer = IAllocator::MakeUniquePtr<uint8_t>(allocator, a_bytes + offset);
  ORT_ENFORCE(reinterpret_cast<uintptr_t>(a_buffer.get()) % 256 == 0);
  ORT_ENFORCE(cudaMemcpy(a_buffer.get() + offset, ones.data(), a_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
  // cudaMemcpy returns before the last data from pageable memory has arrived, and the provider's stream does not wait for it.
  ORT_ENFORCE(cudaStreamSynchronize(nullptr) == cudaSuccess);
  OrtValue a_value;
  Tensor::InitOrtValue(DataTypeImpl::GetType<MLFloat16>(), TensorShape({rows, kE2eK}), a_buffer.get() + offset,
                       allocator->Info(), a_value);
  const std::vector<std::string> output_names{"Y"};
  std::vector<OrtValue> fetches;
  ORT_THROW_IF_ERROR(session.Run(run_options, NameMLValMap{{"A", a_value}}, output_names, &fetches));

  const Tensor& output = fetches[0].Get<Tensor>();
  ORT_ENFORCE(output.Shape() == TensorShape({rows, kE2eN}));
  const float expected = weight * kE2eK;
  size_t mismatches = 0;
  for (const MLFloat16 value : output.DataAsSpan<MLFloat16>()) {
    mismatches += std::abs(value.ToFloat() - expected) <= 1e-3f * expected ? 0 : 1;
  }
  EXPECT_EQ(mismatches, 0u);
  return GetMatMulNBitsLastComputeWorkspaceBytes(op_kernel);
}

// W8A8 INT8 prefill route with the cuBLAS GEMM (ep.cuda.matmul_nbits_w8a8_prefill): its INT8 weight copy plus one chunk of
// INT8 activations and INT32 output must be reserved by Level 1 and Level 2, matching the runtime request. The kernel
// and both levels have to change to the route at the same row count.
TEST(MatMulNBitsWorkspace, W8A8ScratchAgreementAcrossLevels) {
  const int compute_capability = CudaDeviceComputeCapabilityOrNegative();
  if (compute_capability < 80) {
    GTEST_SKIP() << "The MatMulNBits W8A8 prefill route is tested on SM 8.0 and later";
  }
  // SM 12.0 and SM 8.9 take the route from 512 rows by default. The others need the environment variable.
  const bool on_by_default = compute_capability == 120 || compute_capability == 89;

  constexpr int64_t kRows = 512;
  constexpr uint8_t kPackedWeightByte = 0x88;  // 136 minus the implicit zero point 128 dequantizes to 8.
  const auto align256 = [](size_t v) { return (v + 255u) & ~size_t{255u}; };
  const auto cutlass_bytes = [](int64_t rows) {
    return static_cast<size_t>((rows + 15) / 16) * static_cast<size_t>((kE2eN + 63) / 64) * 7 * sizeof(float);
  };
  // N = 256 keeps the INT32 output chunk (128 MiB) above every M used here, so one chunk covers all rows.
  const auto w8a8_bytes = [&](int64_t rows) {
    const size_t r = static_cast<size_t>(rows);
    return align256(static_cast<size_t>(kE2eN * kE2eK)) + align256(kE2eN * sizeof(float)) + align256(r * kE2eK) +
           align256(r * sizeof(float)) + align256(r * kE2eN * sizeof(int32_t));
  };

  // The session option must win over the conflicting environment value in the estimator and in the kernel.
  ScopedEnvironmentVariables scoped_env(
      EnvVarMap{{"ORT_FPA_INTB_GEMM", optional<std::string>{"0"}},
                {"ORT_MATMUL_NBITS_W8A8_PREFILL", optional<std::string>{"1"}},
                {"ORT_FPA_INTB_W8A8_MIN_M", on_by_default ? std::nullopt : optional<std::string>{"512"}},
                {"ORT_FPA_INTB_W8A8_FUSED", optional<std::string>{"0"}},
                {"ORT_FPA_INTB_DEQUANT_GEMM_MIN_M", std::nullopt},
                {"ORT_MATMULNBITS_M_CHUNK_SIZE", optional<std::string>{"0"}},
                {"ORT_MATMULNBITS_FORCE_CHUNKED", optional<std::string>{"0"}}});

  const std::string model_bytes = BuildMatMulNBitsModelBytes(
      "seq", 0, kRows, kE2eN, kE2eK, kPackedWeightByte, /*include_bias=*/false, /*bits=*/8);

  for (const char* prefill : {"1", "0"}) {
    SCOPED_TRACE(std::string{"ep.cuda.matmul_nbits_w8a8_prefill="} + prefill);
    const bool enabled = prefill[0] == '1';
    const auto expected_bytes = [&](int64_t rows) {
      return enabled && rows >= 512 ? std::max(cutlass_bytes(rows), w8a8_bytes(rows)) : cutlass_bytes(rows);
    };

    SessionOptions so;
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBGemm, "1"));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaMatMulNBitsW8A8Prefill, prefill));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBProfileM, "16"));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBDequantGemmMinM, "0"));
    InferenceSessionWrapper session(so, GetEnvironment());
    CUDAExecutionProviderInfo cuda_info{};
    cuda_info.enable_cuda_graph = enabled;
    auto cuda_ep = std::make_shared<CUDAExecutionProvider>(cuda_info);
    ASSERT_STATUS_OK(session.RegisterExecutionProvider(cuda_ep));
    ASSERT_STATUS_OK(session.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
    ASSERT_STATUS_OK(session.Initialize());

    const Node* mm_node = FindNodeByOpType(session.GetGraph(), "MatMulNBits");
    ASSERT_NE(mm_node, nullptr);
    ASSERT_EQ(mm_node->GetExecutionProviderType(), kCudaExecutionProvider);
    const OpKernel* op_kernel = session.GetSessionState().GetKernel(mm_node->Index());
    ASSERT_NE(op_kernel, nullptr);

    for (const int64_t rows : {int64_t{511}, kRows, int64_t{4096}}) {
      SCOPED_TRACE("M=" + std::to_string(rows));
      const std::array<int64_t, 2> a_shape{rows, kE2eK};
      contrib::cuda::MatMulNBitsMemoryEstimateOptions options{};
      options.fpa_intb_gemm = std::string_view{"1"};
      options.dequant_gemm_min_m = std::string_view{"0"};
      options.w8a8_prefill = std::string_view{prefill};
      const auto level1 = EstimateMatMulNBitsMemoryForTest(mm_node, a_shape, cuda_ep->GetDeviceProp(), options);
      ASSERT_TRUE(level1.has_value());
      ASSERT_TRUE(level1->runtime_workspace_bytes.has_value());
      EXPECT_EQ(*level1->runtime_workspace_bytes, expected_bytes(rows));

      const std::array<WorkspaceInputShape, 1> input_shapes{
          WorkspaceInputShape::PresentWithShape(TensorShape({rows, kE2eK}))};
      InlinedVector<WorkspaceRequirement> requirements;
      ASSERT_STATUS_OK(op_kernel->DeclareWorkspaceRequirements(gsl::make_span(input_shapes), requirements));
      ASSERT_EQ(requirements.size(), 1u);
      EXPECT_EQ(requirements[0].size_bytes, expected_bytes(rows));
    }

    // A = 1 and every weight = 8 give Y = 8 * K; INT8 rounding of these values is exact.
    std::vector<MLFloat16> a_data(static_cast<size_t>(kRows * kE2eK), MLFloat16(1.0f));
    OrtValue a_value;
    CreateMLValue<MLFloat16>(std::array<int64_t, 2>{kRows, kE2eK}, a_data.data(), OrtMemoryInfo(), &a_value);
    NameMLValMap feeds;
    feeds.emplace("A", a_value);
    const std::vector<std::string> output_names{"Y"};
    std::vector<OrtValue> fetches;
    const auto check_output = [&]() {
      ASSERT_EQ(fetches.size(), 1u);
      const Tensor& output = fetches[0].Get<Tensor>();
      ASSERT_EQ(output.Shape(), TensorShape({kRows, kE2eN}));
      const MLFloat16* output_data = output.Data<MLFloat16>();
      size_t mismatches = 0;
      for (int64_t i = 0; i < kRows * kE2eN; ++i) {
        const float error = std::abs(static_cast<float>(output_data[i]) - static_cast<float>(8 * kE2eK));
        mismatches += error <= 8.0f ? 0 : 1;
      }
      EXPECT_EQ(mismatches, 0u);
    };
    if (enabled) {
      // Run performs warmup and capture internally. Only M=16 was pre-profiled, so the W8A8 warmup must prepare
      // the M=512 CUTLASS tactic before capture.
      ASSERT_STATUS_OK(session.Run(feeds, output_names, &fetches));
      ASSERT_TRUE(cuda_ep->IsGraphCaptured(0));
      EXPECT_EQ(GetMatMulNBitsLastComputeWorkspaceBytes(op_kernel), cutlass_bytes(kRows));
      check_output();
      ASSERT_STATUS_OK(session.Run(feeds, output_names, &fetches));
      check_output();
    }

    RunOptions eager_options;
    ASSERT_STATUS_OK(eager_options.config_options.AddConfigEntry(kOrtRunOptionsConfigCudaGraphAnnotation, "-1"));
    ASSERT_STATUS_OK(session.Run(eager_options, feeds, output_names, &fetches));
    EXPECT_EQ(GetMatMulNBitsLastComputeWorkspaceBytes(op_kernel), expected_bytes(kRows));
    check_output();
    EXPECT_EQ(RunFromCudaMemory(session, eager_options, op_kernel, kRows - 1, /*offset=*/0, 8.0f),
              expected_bytes(kRows - 1));
    EXPECT_EQ(RunFromCudaMemory(session, eager_options, op_kernel, kRows, /*offset=*/16, 8.0f), expected_bytes(kRows));
  }
}

// On SM 12.x the W8A8 route runs in one kernel whose scratch is the INT8 copies and 128 KiB of partial sums per SM.
// With less aligned tensors, 8-bit weights take the cuBLAS route instead, so both levels reserve the larger of the two.
TEST(MatMulNBitsWorkspace, FusedW8A8ScratchAgreementAcrossLevels) {
  if (!HasFusedW8A8Kernel(/*device_id=*/0, CudaDeviceComputeCapabilityOrNegative())) {
    GTEST_SKIP() << "Requires an SM 12.x device and a build with the fused W8A8 prefill kernel for it";
  }

  ScopedEnvironmentVariables scoped_env(
      EnvVarMap{{"ORT_FPA_INTB_W8A8_MIN_M", optional<std::string>{"512"}},
                {"ORT_FPA_INTB_W8A8_FUSED", std::nullopt},
                {"ORT_FPA_INTB_DEQUANT_GEMM_MIN_M", std::nullopt},
                {"ORT_MATMULNBITS_M_CHUNK_SIZE", optional<std::string>{"0"}},
                {"ORT_MATMULNBITS_FORCE_CHUNKED", optional<std::string>{"0"}}});
  for (const int64_t bits : {8, 4}) {
    SCOPED_TRACE("bits=" + std::to_string(bits));
    // Without their implicit zero points, 136 is 8 and a nibble of 9 is 1.
    const float weight = bits == 8 ? 8.0f : 1.0f;
    const std::string model_bytes = BuildMatMulNBitsModelBytes(
        "seq", 0, /*m_dim_value=*/0, kE2eN, kE2eK, bits == 8 ? 0x88 : 0x99, /*include_bias=*/false, bits);
    SessionOptions so;
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBGemm, "1"));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaMatMulNBitsW8A8Prefill, "2"));
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBProfileM, "16"));
    InferenceSessionWrapper session(so, GetEnvironment());
    auto cuda_ep = std::make_shared<CUDAExecutionProvider>(CUDAExecutionProviderInfo{});
    ASSERT_STATUS_OK(session.RegisterExecutionProvider(cuda_ep));
    ASSERT_STATUS_OK(session.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
    ASSERT_STATUS_OK(session.Initialize());
    const Node* mm_node = FindNodeByOpType(session.GetGraph(), "MatMulNBits");
    ASSERT_NE(mm_node, nullptr);
    const OpKernel* op_kernel = session.GetSessionState().GetKernel(mm_node->Index());
    ASSERT_NE(op_kernel, nullptr);

    // At 512 rows the partial sums make the scratch of the fused kernel the larger one, at 32768 rows the INT32 output
    // does it for the cuBLAS route on GPUs with fewer than 256 SMs. The last row count is more than one launch takes.
    for (const int64_t rows : {int64_t{512}, int64_t{32768}, int64_t{1} << 20}) {
      SCOPED_TRACE("M=" + std::to_string(rows));
      const std::array<int64_t, 2> a_shape{rows, kE2eK};
      contrib::cuda::MatMulNBitsMemoryEstimateOptions options{};
      options.fpa_intb_gemm = std::string_view{"1"};
      options.w8a8_prefill = std::string_view{"2"};
      const auto level1 = EstimateMatMulNBitsMemoryForTest(mm_node, a_shape, cuda_ep->GetDeviceProp(), options);
      ASSERT_TRUE(level1.has_value());
      ASSERT_TRUE(level1->runtime_workspace_bytes.has_value());
      const std::array<WorkspaceInputShape, 1> input_shapes{
          WorkspaceInputShape::PresentWithShape(TensorShape({rows, kE2eK}))};
      InlinedVector<WorkspaceRequirement> requirements;
      ASSERT_STATUS_OK(op_kernel->DeclareWorkspaceRequirements(gsl::make_span(input_shapes), requirements));
      ASSERT_EQ(requirements.size(), 1u);
      const size_t declared_bytes = requirements[0].size_bytes;
      EXPECT_EQ(*level1->runtime_workspace_bytes, declared_bytes);
      if (rows > 32768) {
        continue;
      }
      const size_t fused_bytes = RunFromCudaMemory(session, RunOptions{}, op_kernel, rows, /*offset=*/0, weight);
      EXPECT_GE(fused_bytes, static_cast<size_t>(cuda_ep->GetDeviceProp().multiProcessorCount) * 128 * 1024);
      const size_t offset_bytes = RunFromCudaMemory(session, RunOptions{}, op_kernel, rows, /*offset=*/16, weight);
      EXPECT_EQ(declared_bytes, std::max(fused_bytes, offset_bytes));
      EXPECT_EQ(offset_bytes > fused_bytes, bits == 8 && rows == 32768);
    }
  }
}

TEST(MatMulNBitsWorkspace, FusedW8A8SwiGluStagingExceedsGemmChunk) {
  if (!HasFusedW8A8Kernel(/*device_id=*/0, CudaDeviceComputeCapabilityOrNegative())) {
    GTEST_SKIP() << "Requires an SM 12.x device and a build with the fused W8A8 prefill kernel for it";
  }

  ScopedEnvironmentVariables scoped_env(
      EnvVarMap{{"ORT_FPA_INTB_W8A8_MIN_M", "512"},
                {"ORT_FPA_INTB_W8A8_FUSED", "1"},
                {"ORT_MATMULNBITS_FORCE_CHUNKED", "1"}});
  const std::string model_bytes = BuildMatMulNBitsModelBytes(
      "seq", 0, 0, kE2eN, kE2eK, 0x99, /*include_bias=*/false, /*bits=*/4,
      ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, /*swiglu=*/true);
  SessionOptions so;
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBGemm, "1"));
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBProfileM, "16"));
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaMatMulNBitsMChunkSize, "256"));
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaMatMulNBitsW8A8Prefill, "2"));
  InferenceSessionWrapper session(so, GetEnvironment());
  auto cuda_ep = std::make_shared<CUDAExecutionProvider>(CUDAExecutionProviderInfo{});
  ASSERT_STATUS_OK(session.RegisterExecutionProvider(cuda_ep));
  ASSERT_STATUS_OK(session.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
  ASSERT_STATUS_OK(session.Initialize());
  const Node* node = FindNodeByOpType(session.GetGraph(), "MatMulNBits");
  ASSERT_NE(node, nullptr);
  const OpKernel* kernel = session.GetSessionState().GetKernel(node->Index());
  ASSERT_NE(kernel, nullptr);

  contrib::cuda::MatMulNBitsMemoryEstimateOptions options{};
  options.fpa_intb_gemm = std::string_view{"1"};
  options.m_chunk_size = std::string_view{"256"};
  options.w8a8_prefill = std::string_view{"2"};
  for (const auto& [rows, staged_rows] : {std::pair{511, 256}, std::pair{512, 512}, std::pair{2049, 1024}}) {
    SCOPED_TRACE(MakeString("M=", rows));
    const TensorShape shape({rows, kE2eK});
    const auto level1 = EstimateMatMulNBitsMemoryForTest(node, shape.GetDims(), cuda_ep->GetDeviceProp(), options);
    ASSERT_TRUE(level1.has_value());
    const std::array<WorkspaceInputShape, 1> shapes{WorkspaceInputShape::PresentWithShape(shape)};
    InlinedVector<WorkspaceRequirement> requirements;
    ASSERT_STATUS_OK(kernel->DeclareWorkspaceRequirements(gsl::make_span(shapes), requirements));
    ASSERT_EQ(requirements.size(), 2u);
    const size_t staging_bytes = static_cast<size_t>(staged_rows) * kE2eN * sizeof(MLFloat16);
    EXPECT_EQ(requirements[1].size_bytes, staging_bytes);
    EXPECT_EQ(level1->runtime_workspace_bytes, std::optional<size_t>{requirements[0].size_bytes + staging_bytes});
  }
}

// Level 1 charges the W8A8 route from the default minimum of the provider's device on: 512 rows on SM 12.0, while the
// route is off on SM 9.0.
TEST(MatMulNBitsWorkspace, Level1W8A8DefaultMinimumRows) {
  ScopedEnvironmentVariables scoped_env(EnvVarMap{{"ORT_FPA_INTB_W8A8_MIN_M", std::nullopt},
                                                  {"ORT_MATMULNBITS_M_CHUNK_SIZE", std::nullopt},
                                                  {"ORT_MATMULNBITS_FORCE_CHUNKED", optional<std::string>{"0"}}});
  const auto workspace = [](int64_t rows, int device_major) {
    contrib::cuda::MatMulNBitsMemoryEstimateOptions options{};
    options.fpa_intb_gemm = std::string_view{"1"};
    options.dequant_gemm_min_m = std::string_view{"0"};
    options.w8a8_prefill = std::string_view{"1"};
    const auto estimate = EstimateMemoryFromGraphProtoShape(std::array<int64_t, 2>{rows, kE2eK}, options, {},
                                                            /*bits=*/8, device_major);
    return estimate.has_value() ? estimate->runtime_workspace_bytes.value_or(0) : 0;
  };
  constexpr size_t kCutlass512 = 3584;  // ceil(M / 16) * ceil(N / 64) * 7 * 4 with N = 256, also for M = 511
  EXPECT_EQ(workspace(511, 12), kCutlass512);
  EXPECT_GT(workspace(512, 12), static_cast<size_t>(kE2eN * kE2eK));  // at least the INT8 weights
  EXPECT_EQ(workspace(512, 9), kCutlass512);
}

// The W8A8 estimates depend on the kernel images of a device. GetCapability can run on a thread that has another device
// selected than the provider's: they have to be those of the provider's device, and the thread has to keep its own.
TEST(MatMulNBitsWorkspace, W8A8EstimateIsForTheProviderDevice) {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 2) {
    GTEST_SKIP() << "Requires two CUDA devices";
  }
  int initial_device = 0;
  ASSERT_EQ(cudaGetDevice(&initial_device), cudaSuccess);
  auto restore_device = gsl::finally([initial_device]() { static_cast<void>(cudaSetDevice(initial_device)); });
  ScopedEnvironmentVariables scoped_env(EnvVarMap{{"ORT_FPA_INTB_W8A8_MIN_M", optional<std::string>{"512"}},
                                                  {"ORT_FPA_INTB_W8A8_FUSED", std::nullopt}});
  // 4-bit weights take the route with the fused kernel only, which needs much more scratch than CUTLASS.
  const std::string model_bytes = BuildMatMulNBitsModelBytes(
      "seq", 0, /*m_dim_value=*/0, kE2eN, kE2eK, 0x99, /*include_bias=*/false, /*bits=*/4);
  InferenceSessionWrapper session(SessionOptions{}, GetEnvironment());
  ASSERT_STATUS_OK(session.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
  const Node* mm_node = FindNodeByOpType(session.GetGraph(), "MatMulNBits");
  ASSERT_NE(mm_node, nullptr);
  const std::array<int64_t, 2> a_shape{512, kE2eK};
  contrib::cuda::MatMulNBitsMemoryEstimateOptions options{};
  options.fpa_intb_gemm = std::string_view{"1"};
  options.w8a8_prefill = std::string_view{"2"};

  for (const int provider_device : {0, 1}) {
    cudaDeviceProp device_prop{};
    ASSERT_EQ(cudaGetDeviceProperties(&device_prop, provider_device), cudaSuccess);
    // As SM 12.0 the estimator looks for the fused kernel on every device if the build has it.
    for (const bool as_sm120 : {false, true}) {
      if (as_sm120) {
        device_prop.major = 12;
        device_prop.minor = 0;
      }
      SCOPED_TRACE("provider device " + std::to_string(provider_device) + (as_sm120 ? " as SM 12.0" : ""));
      std::array<std::optional<size_t>, 2> estimates;
      for (const int current_device : {1 - provider_device, provider_device}) {
        ASSERT_EQ(cudaSetDevice(current_device), cudaSuccess);
        const auto estimate =
            EstimateMatMulNBitsMemoryForTest(mm_node, a_shape, device_prop, options, provider_device);
        ASSERT_TRUE(estimate.has_value());
        estimates[current_device == provider_device] = estimate->runtime_workspace_bytes;
        int device = -1;
        ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
        EXPECT_EQ(device, current_device);
      }
      EXPECT_EQ(estimates[0], estimates[1]);
    }
  }
}

// SM 9.0 FP8 prefill route (ep.cuda.matmul_nbits_fp8_prefill): from the dequantize + cuBLAS threshold on, Level 1 and
// Level 2 must reserve its E4M3 weight slice, column scales, one chunk of E4M3 activation rows and the cuBLASLt
// workspace, which is what the runtime requests.
TEST(MatMulNBitsWorkspace, Fp8PrefillScratchAgreementAcrossLevels) {
  if (CudaDeviceComputeCapabilityOrNegative() != 90) {
    GTEST_SKIP() << "The MatMulNBits FP8 prefill route runs on SM 9.0";
  }
  constexpr int64_t kRows = 512;
  constexpr uint8_t kPackedWeightByte = 0x99;  // 9 minus the implicit zero point 8: every weight is 1.
  const auto align256 = [](size_t v) { return (v + 255u) & ~size_t{255u}; };
  const auto fp8_bytes = [&](int64_t rows) {
    const size_t r = static_cast<size_t>(rows);
    return align256(static_cast<size_t>(kE2eN * kE2eK)) + 2 * align256(kE2eN * sizeof(float)) + align256(r * kE2eK) +
           align256(r * sizeof(float)) + (size_t{4} << 20);
  };

  // The session option must win over the conflicting environment value in the estimator and in the kernel.
  ScopedEnvironmentVariables scoped_env(
      EnvVarMap{{"ORT_FPA_INTB_GEMM", optional<std::string>{"0"}},
                {"ORT_MATMUL_NBITS_FP8_PREFILL", optional<std::string>{"0"}},
                {"ORT_FPA_INTB_DEQUANT_GEMM_MIN_M", std::nullopt},
                {"ORT_MATMULNBITS_M_CHUNK_SIZE", optional<std::string>{"0"}},
                {"ORT_MATMULNBITS_FORCE_CHUNKED", optional<std::string>{"0"}}});
  const std::string model_bytes =
      BuildMatMulNBitsModelBytes(nullptr, 0, kRows, kE2eN, kE2eK, kPackedWeightByte, /*include_bias=*/false);

  SessionOptions so;
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBGemm, "1"));
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaMatMulNBitsFp8Prefill, "1"));
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBProfileM, "16"));
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBDequantGemmMinM, "512"));
  InferenceSessionWrapper session(so, GetEnvironment());
  auto cuda_ep = std::make_shared<CUDAExecutionProvider>(CUDAExecutionProviderInfo{});
  ASSERT_STATUS_OK(session.RegisterExecutionProvider(cuda_ep));
  ASSERT_STATUS_OK(session.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
  ASSERT_STATUS_OK(session.Initialize());
  const Node* mm_node = FindNodeByOpType(session.GetGraph(), "MatMulNBits");
  ASSERT_NE(mm_node, nullptr);
  ASSERT_EQ(mm_node->GetExecutionProviderType(), kCudaExecutionProvider);
  const OpKernel* op_kernel = session.GetSessionState().GetKernel(mm_node->Index());
  ASSERT_NE(op_kernel, nullptr);

  [[maybe_unused]] size_t requested_bytes = 0;  // for kRows
  for (const int64_t rows : {int64_t{511}, kRows, int64_t{4096}}) {
    SCOPED_TRACE("M=" + std::to_string(rows));
    const std::array<int64_t, 2> a_shape{rows, kE2eK};
    contrib::cuda::MatMulNBitsMemoryEstimateOptions options{};
    options.fpa_intb_gemm = std::string_view{"1"};
    options.dequant_gemm_min_m = std::string_view{"512"};
    options.fp8_prefill = std::string_view{"0"};
    const auto without_fp8 = EstimateMatMulNBitsMemoryForTest(mm_node, a_shape, cuda_ep->GetDeviceProp(), options);
    options.fp8_prefill = std::string_view{"1"};
    const auto level1 = EstimateMatMulNBitsMemoryForTest(mm_node, a_shape, cuda_ep->GetDeviceProp(), options);
    ASSERT_TRUE(without_fp8.has_value() && without_fp8->runtime_workspace_bytes.has_value());
    ASSERT_TRUE(level1.has_value() && level1->runtime_workspace_bytes.has_value());
    const size_t expected = rows >= 512 ? std::max(*without_fp8->runtime_workspace_bytes, fp8_bytes(rows))
                                        : *without_fp8->runtime_workspace_bytes;
    EXPECT_EQ(*level1->runtime_workspace_bytes, expected);

    const std::array<WorkspaceInputShape, 1> input_shapes{
        WorkspaceInputShape::PresentWithShape(TensorShape({rows, kE2eK}))};
    InlinedVector<WorkspaceRequirement> requirements;
    ASSERT_STATUS_OK(op_kernel->DeclareWorkspaceRequirements(gsl::make_span(input_shapes), requirements));
    ASSERT_EQ(requirements.size(), 1u);
    EXPECT_EQ(requirements[0].size_bytes, expected);
    if (rows == kRows) requested_bytes = expected;
  }

  // A = 1 and every weight = 1 give Y = K, exact in E4M3 and FP16.
  std::vector<MLFloat16> a_data(static_cast<size_t>(kRows * kE2eK), MLFloat16(1.0f));
  OrtValue a_value;
  CreateMLValue<MLFloat16>(std::array<int64_t, 2>{kRows, kE2eK}, a_data.data(), OrtMemoryInfo(), &a_value);
  NameMLValMap feeds;
  feeds.emplace("A", a_value);
  std::vector<OrtValue> fetches;
  ASSERT_STATUS_OK(session.Run(feeds, std::vector<std::string>{"Y"}, &fetches));
#if ORT_MATMUL_NBITS_FP8_PREFILL
  EXPECT_EQ(GetMatMulNBitsLastComputeWorkspaceBytes(op_kernel), fp8_bytes(kRows));
#else
  // Without the route the node runs an exact one, inside the scratch that the estimate still reserves for FP8.
  EXPECT_LE(GetMatMulNBitsLastComputeWorkspaceBytes(op_kernel), requested_bytes);
#endif
  ASSERT_EQ(fetches.size(), 1u);
  const Tensor& output = fetches[0].Get<Tensor>();
  ASSERT_EQ(output.Shape(), TensorShape({kRows, kE2eN}));
  const MLFloat16* output_data = output.Data<MLFloat16>();
  size_t mismatches = 0;
  for (int64_t i = 0; i < kRows * kE2eN; ++i) {
    mismatches += static_cast<float>(output_data[i]) != static_cast<float>(kE2eK) ? 1 : 0;
  }
  EXPECT_EQ(mismatches, 0u);
}

// The hard budget charges the dequantized-weight scratch: with the route off the node fits, and with it on the same
// budget no longer does. Constructor profiling covers M=16, so no lazy-profile scratch competes with the copy.
TEST(MatMulNBitsWorkspace, GetCapabilityBudgetChargesDequantGemmScratch) {
  const int device_sm = CudaDeviceComputeCapabilityOrNegative();
  if (device_sm < kMinFpAIntBSm) {
    GTEST_SKIP() << "MatMulNBits fpA_intB path requires a CUDA device with sm >= " << kMinFpAIntBSm;
  }

  constexpr int64_t kRows = 16;
  const std::string model_bytes = BuildMatMulNBitsModelBytes(
      nullptr, 0, kRows, kE2eN, kE2eK, 0, /*include_bias=*/false, /*bits=*/8);

  // Initializers, the packed copies and the output come to about 552 KiB; the 512 KiB scratch raises that to about
  // 1064 KiB.
  const auto assigned_provider = [&](const char* min_m, const char* budget_kib) {
    SessionOptions so;
    ORT_THROW_IF_ERROR(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBGemm, "1"));
    ORT_THROW_IF_ERROR(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBProfileM, "1,16"));
    ORT_THROW_IF_ERROR(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBDequantGemmMinM, min_m));
    ORT_THROW_IF_ERROR(so.config_options.AddConfigEntry(
        kOrtSessionOptionsResourceCudaPartitioningSettings, budget_kib));
    InferenceSessionWrapper session(so, GetEnvironment());
    ORT_THROW_IF_ERROR(session.RegisterExecutionProvider(
        std::make_shared<CUDAExecutionProvider>(CUDAExecutionProviderInfo{})));
    ORT_THROW_IF_ERROR(session.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
    ORT_THROW_IF_ERROR(session.Initialize());
    const Node* mm_node = FindNodeByOpType(session.GetGraph(), "MatMulNBits");
    return mm_node == nullptr ? std::string{} : mm_node->GetExecutionProviderType();
  };

  EXPECT_EQ(assigned_provider("0", "800,"), kCudaExecutionProvider);
  EXPECT_NE(assigned_provider("16", "800,"), kCudaExecutionProvider);
  EXPECT_EQ(assigned_provider("16", "1400,"), kCudaExecutionProvider);
}

// ---------------------------------------------------------------------------
// Test C - fixed-shape specialization via free-dimension override.
// Input A is declared with a symbolic leading dim ("seq"); SessionOptions overrides "seq" -> 512
// before Initialize(). The override rewrites the NodeArg shape into a concrete value that flows into
// BOTH Level 1 (reads the node shape) and Level 2 (given the same static shape), and matches the
// real runtime request. This is *fixed-shape* specialization (exactly 512, not an upper bound).
// ---------------------------------------------------------------------------
TEST(MatMulNBitsWorkspace, FixedShapeViaFreeDimensionOverride) {
  const int device_sm = CudaDeviceComputeCapabilityOrNegative();
  if (device_sm < 0) {
    GTEST_SKIP() << "No CUDA device available; skipping free-dimension-override workspace test.";
  }
  if (device_sm < kMinFpAIntBSm) {
    GTEST_SKIP() << "Device compute capability " << device_sm << " < " << kMinFpAIntBSm
                 << "; MatMulNBits fpA_intB path is not eligible, so the eligible-path assertions "
                    "cannot hold. Skipping.";
  }

  constexpr int64_t kOverrideM = 512;
  constexpr const char* kSeqDim = "seq";

  ScopedEnvironmentVariables scoped_env(EnvVarMap{{"ORT_FPA_INTB_GEMM", optional<std::string>{"1"}}});

  // A declared as ["seq", K] -- genuinely dynamic until the override is applied.
  const std::string model_bytes = BuildMatMulNBitsModelBytes(kSeqDim);

  SessionOptions so;
  so.session_logid = "MatMulNBitsWorkspaceFixedOverride";
  // Fixed-shape specialization: bind the symbolic "seq" dim to exactly kOverrideM at session init.
  so.free_dimension_overrides.push_back(
      FreeDimensionOverride{kSeqDim, FreeDimensionOverrideType::Name, kOverrideM});

  InferenceSessionWrapper session(so, GetEnvironment());
  auto cuda_ep = std::make_shared<CUDAExecutionProvider>(CUDAExecutionProviderInfo{});
  ASSERT_STATUS_OK(session.RegisterExecutionProvider(cuda_ep));
  ASSERT_STATUS_OK(session.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
  ASSERT_STATUS_OK(session.Initialize());

  const Graph& graph = session.GetGraph();
  const Node* mm_node = FindNodeByOpType(graph, "MatMulNBits");
  ASSERT_NE(mm_node, nullptr) << "MatMulNBits node not found in the graph.";
  ASSERT_EQ(mm_node->GetExecutionProviderType(), onnxruntime::kCudaExecutionProvider)
      << "MatMulNBits node was not assigned to the CUDA EP.";

  // Confirm the override actually rewrote the symbolic leading dim into the concrete value: this is
  // what makes Level 1 estimable (StaticLeadingDimProduct requires a dim_value).
  const NodeArg* a_arg = mm_node->InputDefs()[0];
  ASSERT_NE(a_arg, nullptr);
  const ONNX_NAMESPACE::TensorShapeProto* a_shape = a_arg->Shape();
  ASSERT_NE(a_shape, nullptr);
  ASSERT_EQ(a_shape->dim_size(), 2);
  ASSERT_TRUE(a_shape->dim(0).has_dim_value())
      << "Free-dimension override did not rewrite the symbolic 'seq' dim into a concrete value.";
  ASSERT_EQ(a_shape->dim(0).dim_value(), kOverrideM);

  // ---- Level 1: estimator reads the (now-overridden) node shape directly. ----
  const std::optional<Level1MemoryEstimate> level1 =
      EstimateMatMulNBitsMemoryForTest(mm_node, cuda_ep->GetDeviceProp());
  ASSERT_TRUE(level1.has_value())
      << "Level-1 estimate returned nullopt after the fixed override made the shape static.";
  ASSERT_TRUE(level1->runtime_workspace_bytes.has_value());
  const size_t level1_runtime_workspace = *level1->runtime_workspace_bytes;

  // ---- Level 2: constructed-kernel estimate for the same fixed shape, using the production
  //      positional shape resolver.
  const OpKernel* op_kernel = session.GetSessionState().GetKernel(mm_node->Index());
  ASSERT_NE(op_kernel, nullptr) << "No kernel constructed for the MatMulNBits node.";
  MaxShapeInferenceResult inferred_shapes;
  const auto input_shapes = ResolveNodeInputShapes(*mm_node, &graph, inferred_shapes);
  ASSERT_FALSE(input_shapes.empty());
  const TensorShape* resolved_a_shape = input_shapes[0].GetShape();
  ASSERT_NE(resolved_a_shape, nullptr);
  ASSERT_EQ(resolved_a_shape->NumDimensions(), static_cast<size_t>(2));
  ASSERT_EQ((*resolved_a_shape)[0], kOverrideM)
      << "Overridden NodeArg leading dim did not convert to the fixed value " << kOverrideM << ".";
  InlinedVector<WorkspaceRequirement> requirements;
  ASSERT_STATUS_OK(op_kernel->DeclareWorkspaceRequirements(gsl::make_span(input_shapes), requirements));
  ASSERT_EQ(requirements.size(), static_cast<size_t>(1))
      << "Level-2 DeclareWorkspaceRequirements did not report exactly one workspace slot.";
  // MatMulNBits::DeclareWorkspaceRequirements assigns the single split-K workspace slot_id 0.
  EXPECT_EQ(requirements[0].slot_id, 0) << "Unexpected workspace slot_id.";
  const size_t level2 = requirements[0].size_bytes;

  // ---- Runtime: run once at the fixed M and read the workspace the CUTLASS runner requested. ----
  std::vector<MLFloat16> a_data(static_cast<size_t>(kOverrideM * kE2eK), MLFloat16(0.0f));
  OrtValue a_value;
  CreateMLValue<MLFloat16>(std::array<int64_t, 2>{kOverrideM, kE2eK}, a_data.data(), OrtMemoryInfo(),
                           &a_value);
  NameMLValMap feeds;
  feeds.emplace("A", a_value);
  const std::vector<std::string> output_names{"Y"};
  std::vector<OrtValue> fetches;
  ASSERT_STATUS_OK(session.Run(feeds, output_names, &fetches));

  const size_t runtime = GetMatMulNBitsLastComputeWorkspaceBytes(op_kernel);

  std::cout << "[ WORKSPACE ] (fixed override seq=" << kOverrideM
            << ") Level1 runtime=" << level1_runtime_workspace
            << " bytes, Level2=" << level2 << " bytes, runtime=" << runtime << " bytes" << std::endl;

  EXPECT_GT(runtime, static_cast<size_t>(0))
      << "Runtime workspace request was 0 - the CUTLASS GEMM branch did not run (GEMV path?).";
  EXPECT_EQ(level1_runtime_workspace, level2)
      << "Level 1 runtime workspace (" << level1_runtime_workspace << ") != Level 2 (" << level2 << ")";
  EXPECT_EQ(level2, runtime) << "Level 2 (" << level2 << ") != runtime request (" << runtime << ")";
  EXPECT_EQ(level1_runtime_workspace, runtime)
      << "Level 1 runtime workspace (" << level1_runtime_workspace
      << ") != runtime request (" << runtime << ")";
}

// ---------------------------------------------------------------------------
// Test D - dynamic, no override -> graceful fallback.
// Input A declared ["seq", K] with NO override. Level 1 returns nullopt (leading dim is symbolic);
// Level 2 returns empty requirements (symbolic dim -> negative extent -> fallback); and the kernel
// still runs correctly using its live GetScratchBuffer path.
// ---------------------------------------------------------------------------
TEST(MatMulNBitsWorkspace, DynamicShapeNoOverrideFallsBack) {
  const int device_sm = CudaDeviceComputeCapabilityOrNegative();
  if (device_sm < 0) {
    GTEST_SKIP() << "No CUDA device available; skipping dynamic-shape fallback workspace test.";
  }
  if (device_sm < kMinFpAIntBSm) {
    GTEST_SKIP() << "Device compute capability " << device_sm << " < " << kMinFpAIntBSm
                 << "; MatMulNBits fpA_intB path is not eligible, so the runtime>0 assertion cannot "
                    "hold. Skipping.";
  }

  ScopedEnvironmentVariables scoped_env(EnvVarMap{{"ORT_FPA_INTB_GEMM", optional<std::string>{"1"}}});

  // A declared as ["seq", K] and NO free-dimension override -> stays dynamic.
  const std::string model_bytes = BuildMatMulNBitsModelBytes("seq");

  SessionOptions so;
  so.session_logid = "MatMulNBitsWorkspaceDynamicFallback";
  InferenceSessionWrapper session(so, GetEnvironment());
  auto cuda_ep = std::make_shared<CUDAExecutionProvider>(CUDAExecutionProviderInfo{});
  ASSERT_STATUS_OK(session.RegisterExecutionProvider(cuda_ep));
  ASSERT_STATUS_OK(session.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
  ASSERT_STATUS_OK(session.Initialize());

  const Graph& graph = session.GetGraph();
  const Node* mm_node = FindNodeByOpType(graph, "MatMulNBits");
  ASSERT_NE(mm_node, nullptr) << "MatMulNBits node not found in the graph.";
  ASSERT_EQ(mm_node->GetExecutionProviderType(), onnxruntime::kCudaExecutionProvider)
      << "MatMulNBits node was not assigned to the CUDA EP.";

  // Sanity: the leading dim really is still symbolic (no dim_value), i.e. genuinely dynamic.
  const NodeArg* a_arg = mm_node->InputDefs()[0];
  ASSERT_NE(a_arg, nullptr);
  const ONNX_NAMESPACE::TensorShapeProto* a_shape = a_arg->Shape();
  ASSERT_NE(a_shape, nullptr);
  ASSERT_EQ(a_shape->dim_size(), 2);
  ASSERT_FALSE(a_shape->dim(0).has_dim_value())
      << "Leading dim unexpectedly became static; the dynamic-fallback path would not be exercised.";

  // ---- Level 1: dynamic leading dim leaves runtime workspace unknown, while shape-independent
  //      prepack memory remains estimable. ----
  const std::optional<Level1MemoryEstimate> level1 =
      EstimateMatMulNBitsMemoryForTest(mm_node, cuda_ep->GetDeviceProp());
  ASSERT_TRUE(level1.has_value());
  EXPECT_FALSE(level1->runtime_workspace_bytes.has_value())
      << "Level-1 runtime workspace must be unknown for a dynamic (symbolic) leading dim.";
  EXPECT_GT(level1->persistent_prepack_bytes, size_t{0});
  EXPECT_GT(level1->initialization_scratch_bytes, size_t{0});
  EXPECT_GT(level1->runtime_transient_bytes, size_t{0});

  // A separately inferred maximum shape makes the same dynamic node estimable without
  // modifying its canonical shape metadata.
  const TensorShape max_input_shape({256, kE2eK});
  const std::optional<Level1MemoryEstimate> bounded_level1 =
      EstimateMatMulNBitsMemoryForTest(
          mm_node, max_input_shape.GetDims(), cuda_ep->GetDeviceProp());
  ASSERT_TRUE(bounded_level1.has_value());
  EXPECT_TRUE(bounded_level1->runtime_workspace_bytes.has_value());

  // ---- Level 2: the production resolver preserves rank and converts the symbolic leading
  //      dimension to -1, which drives the dynamic fallback -> empty requirements. ----
  const OpKernel* op_kernel = session.GetSessionState().GetKernel(mm_node->Index());
  ASSERT_NE(op_kernel, nullptr) << "No kernel constructed for the MatMulNBits node.";
  MaxShapeInferenceResult inferred_shapes;
  const auto input_shapes = ResolveNodeInputShapes(*mm_node, &graph, inferred_shapes);
  ASSERT_FALSE(input_shapes.empty());
  EXPECT_EQ(input_shapes[0].GetState(), WorkspaceInputShapeState::PresentWithShape);
  const TensorShape* resolved_a_shape = input_shapes[0].GetShape();
  ASSERT_NE(resolved_a_shape, nullptr);
  ASSERT_EQ(resolved_a_shape->NumDimensions(), static_cast<size_t>(2));
  ASSERT_LT((*resolved_a_shape)[0], 0)
      << "Symbolic NodeArg leading dim did not convert to a negative (unknown) extent.";
  EXPECT_EQ((*resolved_a_shape)[1], kE2eK);
  InlinedVector<WorkspaceRequirement> requirements;
  ASSERT_STATUS_OK(op_kernel->DeclareWorkspaceRequirements(gsl::make_span(input_shapes), requirements));
  EXPECT_TRUE(requirements.empty())
      << "Level-2 DeclareWorkspaceRequirements must be empty for an unknown (symbolic) leading dim.";

  // ---- Runtime: with a concrete feed the kernel still runs via the live GetScratchBuffer path. ----
  constexpr int64_t kRunM = 256;
  std::vector<MLFloat16> a_data(static_cast<size_t>(kRunM * kE2eK), MLFloat16(0.0f));
  OrtValue a_value;
  CreateMLValue<MLFloat16>(std::array<int64_t, 2>{kRunM, kE2eK}, a_data.data(), OrtMemoryInfo(), &a_value);
  NameMLValMap feeds;
  feeds.emplace("A", a_value);
  const std::vector<std::string> output_names{"Y"};
  std::vector<OrtValue> fetches;
  ASSERT_STATUS_OK(session.Run(feeds, output_names, &fetches));

  // The runtime still allocated its scratch dynamically (behavior unchanged); it must be > 0 for the
  // CUTLASS GEMM branch, proving Run() works even though both static levels declined to pre-size it.
  const size_t runtime = GetMatMulNBitsLastComputeWorkspaceBytes(op_kernel);
  std::cout << "[ WORKSPACE ] (dynamic, no override) Level1=nullopt, Level2=empty, runtime=" << runtime
            << " bytes (live GetScratchBuffer)" << std::endl;
  EXPECT_GT(runtime, static_cast<size_t>(0))
      << "Runtime workspace request was 0 - the CUTLASS GEMM branch did not run (GEMV path?).";
}

// ---------------------------------------------------------------------------
// Test E - regression safety / control.
// A non-MatMulNBits kernel (Add) does not override DeclareWorkspaceRequirements, so calling it must
// hit the OpKernel base-class default: Status::OK() with an empty requirements vector. This confirms
// the base default is a true no-op and that the new virtual does not affect unrelated kernels.
// ---------------------------------------------------------------------------
TEST(MatMulNBitsWorkspace, NonMatMulNBitsKernelDeclaresNoWorkspace) {
  // Add is a plain elementwise kernel available on every CUDA GPU, so this control test only needs a
  // device to be present -- it deliberately does NOT apply the SM>=7.5 fpA_intB guard used by the
  // MatMulNBits tests, because Add has no compute-capability requirement.
  if (CudaDeviceComputeCapabilityOrNegative() < 0) {
    GTEST_SKIP() << "No CUDA device available; skipping Add control workspace test.";
  }

  const std::string model_bytes = BuildAddModelBytes();

  SessionOptions so;
  so.session_logid = "AddWorkspaceControl";
  InferenceSessionWrapper session(so, GetEnvironment());
  auto cuda_ep = std::make_shared<CUDAExecutionProvider>(CUDAExecutionProviderInfo{});
  ASSERT_STATUS_OK(session.RegisterExecutionProvider(cuda_ep));
  ASSERT_STATUS_OK(session.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
  ASSERT_STATUS_OK(session.Initialize());

  const Graph& graph = session.GetGraph();
  const Node* add_node = FindNodeByOpType(graph, "Add");
  ASSERT_NE(add_node, nullptr) << "Add node not found in the graph.";
  ASSERT_EQ(add_node->GetExecutionProviderType(), onnxruntime::kCudaExecutionProvider)
      << "Add node was not assigned to the CUDA EP.";

  const OpKernel* op_kernel = session.GetSessionState().GetKernel(add_node->Index());
  ASSERT_NE(op_kernel, nullptr) << "No kernel constructed for the Add node.";

  // Add does not override DeclareWorkspaceRequirements -> base-class no-op: OK() + empty output.
  MaxShapeInferenceResult inferred_shapes;
  const auto input_shapes = ResolveNodeInputShapes(*add_node, &graph, inferred_shapes);
  ASSERT_EQ(input_shapes.size(), 2u);
  InlinedVector<WorkspaceRequirement> requirements;
  // Pre-populate to prove the no-op default clears rather than appends.
  requirements.push_back(WorkspaceRequirement{123, /*slot_id=*/7, /*alignment_bytes=*/0});
  ASSERT_STATUS_OK(op_kernel->DeclareWorkspaceRequirements(gsl::make_span(input_shapes), requirements));
  EXPECT_TRUE(requirements.empty())
      << "A kernel that does not override DeclareWorkspaceRequirements must report no workspace.";
}

#endif  // USE_FPA_INTB_GEMM

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(USE_CUDA_MINIMAL) && !defined(DISABLE_CONTRIB_OPS)
