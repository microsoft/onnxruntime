// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/framework/kernel_type_str_resolver_utils.h"

#include <algorithm>
#include <iostream>
#include <sstream>
#include <iomanip>
#include "gtest/gtest.h"

#include "core/flatbuffers/schema/ort.fbs.h"
#include "core/graph/constants.h"
#include "core/graph/model.h"
#include "core/graph/schema_registry.h"
#include "core/optimizer/layout_transformation/layout_transformation_potentially_added_ops.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/test_environment.h"
#include "test/util/include/asserts.h"
#include "test/util/include/inference_session_wrapper.h"

#include <filesystem>
#include <fstream>

namespace onnxruntime::test {

static Status LoadLayoutTransformationRequiredOpsFromOpSchemas(KernelTypeStrResolver& kernel_type_str_resolver) {
  const auto schema_registry = SchemaRegistryManager{};
  for (const auto& op_id : kLayoutTransformationPotentiallyAddedOps) {
    const auto* op_schema = schema_registry.GetSchema(std::string{op_id.op_type}, op_id.since_version,
                                                      std::string{op_id.domain});
    ORT_RETURN_IF(op_schema == nullptr,
                  "Failed to get op schema for domain='", op_id.domain,
                  "', op_type='", op_id.op_type,
                  "', since_version=", op_id.since_version, ".");
    ORT_RETURN_IF_ERROR(kernel_type_str_resolver.RegisterOpSchema(*op_schema));
  }
  return Status::OK();
}

TEST(KernelTypeStrResolverUtilsTest, VerifyLayoutTransformationRequiredOpsResolver) {
  KernelTypeStrResolver expected_resolver;
  ASSERT_STATUS_OK(LoadLayoutTransformationRequiredOpsFromOpSchemas(expected_resolver));

  KernelTypeStrResolver actual_resolver;
  ASSERT_STATUS_OK(
      kernel_type_str_resolver_utils::AddLayoutTransformationRequiredOpsToKernelTypeStrResolver(actual_resolver));

#if !defined(DISABLE_CONTRIB_OPS)
  ASSERT_EQ(actual_resolver.GetOpKernelTypeStrMap(), expected_resolver.GetOpKernelTypeStrMap());
#else   // !defined(DISABLE_CONTRIB_OPS)
  // check that each element of expected_resolver is present and equivalent in actual_resolver
  const auto& expected_op_kernel_type_str_map = expected_resolver.GetOpKernelTypeStrMap();
  const auto& actual_op_kernel_type_str_map = actual_resolver.GetOpKernelTypeStrMap();

  for (const auto& [expected_op_id, expected_kernel_type_str_map] : expected_op_kernel_type_str_map) {
    const auto actual_op_kernel_type_str_map_it = actual_op_kernel_type_str_map.find(expected_op_id);
    ASSERT_NE(actual_op_kernel_type_str_map_it, actual_op_kernel_type_str_map.end());
    ASSERT_EQ(actual_op_kernel_type_str_map_it->second, expected_kernel_type_str_map);
  }
#endif  // !defined(DISABLE_CONTRIB_OPS)
}

#if !defined(ORT_MINIMAL_BUILD) && !defined(DISABLE_CONTRIB_OPS)
TEST(KernelTypeStrResolverUtilsTest, ResolveNhwcFusedConvFromLayoutTransformationRequiredOps) {
  KernelTypeStrResolver resolver;
  ASSERT_STATUS_OK(kernel_type_str_resolver_utils::AddLayoutTransformationRequiredOpsToKernelTypeStrResolver(resolver));

  Model model("nhwc_fused_conv_layout_transform_resolver_test", false, DefaultLoggingManager().DefaultLogger());
  auto& graph = model.MainGraph();

  ONNX_NAMESPACE::TypeProto float_tensor;
  auto* tensor_type = float_tensor.mutable_tensor_type();
  tensor_type->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  tensor_type->mutable_shape()->add_dim()->set_dim_value(1);

  auto& x = graph.GetOrCreateNodeArg("x", &float_tensor);
  auto& w = graph.GetOrCreateNodeArg("w", &float_tensor);
  auto& y = graph.GetOrCreateNodeArg("y", &float_tensor);

  auto& nhwc_fused_conv = graph.AddNode(
      "nhwc_fused_conv", "NhwcFusedConv", "test node", {&x, &w}, {&y}, nullptr, kMSDomain);
  nhwc_fused_conv.SetSinceVersion(1);

  gsl::span<const ArgTypeAndIndex> resolved_args;
  ASSERT_STATUS_OK(resolver.ResolveKernelTypeStr(nhwc_fused_conv, "T", resolved_args));
  ASSERT_FALSE(resolved_args.empty());
}

// ORT format models saved before PagedAttention / SparsePagedAttention / DynamicSparseAttention split their cache and
// scale type constraints into key and value constraints store the old kernel type strings. Loading them must map the
// old strings onto the current ones so the current kernels still resolve.
TEST(KernelTypeStrResolverUtilsTest, LoadsLegacyKvCacheKernelTypeStrsFromOrtFormat) {
  using ArgList = std::vector<std::pair<fbs::ArgType, uint32_t>>;
  constexpr auto kIn = fbs::ArgType::INPUT;
  constexpr auto kOut = fbs::ArgType::OUTPUT;
  // Entries as an earlier runtime recorded them from the opset 1 schemas.
  const std::vector<std::pair<std::string, std::vector<std::pair<std::string, ArgList>>>> legacy = {
      {"PagedAttention",
       {{"T", {{kIn, 0}, {kIn, 1}, {kIn, 2}, {kOut, 0}}},
        {"T_CACHE", {{kIn, 3}, {kIn, 4}, {kOut, 1}, {kOut, 2}}},
        {"T_KV_SCALE", {{kIn, 14}, {kIn, 15}}}}},
      {"SparsePagedAttention",
       {{"T_CACHE", {{kIn, 3}, {kIn, 4}, {kOut, 1}, {kOut, 2}}}, {"T_KV_SCALE", {{kIn, 19}, {kIn, 20}}}}},
      {"DynamicSparseAttention",
       {{"TCache", {{kIn, 3}, {kIn, 4}, {kOut, 1}, {kOut, 2}}}, {"S", {{kIn, 18}, {kIn, 19}}}}},
  };
  flatbuffers::FlatBufferBuilder builder;
  std::vector<flatbuffers::Offset<fbs::OpIdKernelTypeStrArgsEntry>> op_entries;
  for (const auto& [op_type, type_strs] : legacy) {
    std::vector<flatbuffers::Offset<fbs::KernelTypeStrArgsEntry>> entries;
    for (const auto& [type_str, args] : type_strs) {
      std::vector<flatbuffers::Offset<fbs::ArgTypeAndIndex>> fbs_args;
      for (const auto& [arg_type, index] : args) {
        fbs_args.push_back(fbs::CreateArgTypeAndIndex(builder, arg_type, index));
      }
      entries.push_back(fbs::CreateKernelTypeStrArgsEntry(builder, builder.CreateString(type_str),
                                                          builder.CreateVector(fbs_args)));
    }
    const std::string op_id = std::string(kMSDomain) + ":" + op_type + ":1";
    op_entries.push_back(fbs::CreateOpIdKernelTypeStrArgsEntry(builder, builder.CreateString(op_id),
                                                               builder.CreateVectorOfSortedTables(&entries)));
  }
  builder.Finish(fbs::CreateKernelTypeStrResolver(builder, builder.CreateVectorOfSortedTables(&op_entries)));

  KernelTypeStrResolver resolver;
  ASSERT_STATUS_OK(resolver.LoadFromOrtFormat(
      *flatbuffers::GetRoot<fbs::KernelTypeStrResolver>(builder.GetBufferPointer())));

  // The migrated strings name the same args as the current schemas do, restricted to the args that existed before.
  const auto schema_registry = SchemaRegistryManager{};
  KernelTypeStrResolver schema_resolver;
  const auto& map = resolver.GetOpKernelTypeStrMap();
  const auto expect_args = [&](const std::string& op_type, const std::string& type_str,
                               InlinedVector<ArgTypeAndIndex> expected) {
    SCOPED_TRACE(op_type + " " + type_str);
    const auto op_it = map.find(OpIdentifier{std::string(kMSDomain), op_type, 1});
    ASSERT_NE(op_it, map.end());
    const auto it = op_it->second.find(type_str);
    ASSERT_NE(it, op_it->second.end());
    EXPECT_EQ(it->second, expected);
    const auto* schema = schema_registry.GetSchema(op_type, 1, kMSDomain);
    ASSERT_NE(schema, nullptr);
    ASSERT_STATUS_OK(schema_resolver.RegisterOpSchema(*schema));
    const auto& schema_args =
        schema_resolver.GetOpKernelTypeStrMap().at(OpIdentifier{std::string(kMSDomain), op_type, 1}).at(type_str);
    for (const auto& arg : expected) {
      EXPECT_NE(std::find(schema_args.begin(), schema_args.end(), arg), schema_args.end()) << arg.second;
    }
  };
  using A = ArgType;
  expect_args("PagedAttention", "T_CACHE_K", {{A::kInput, 3}, {A::kOutput, 1}});
  expect_args("PagedAttention", "T_CACHE_V", {{A::kInput, 4}, {A::kOutput, 2}});
  expect_args("PagedAttention", "T_K_SCALE", {{A::kInput, 14}});
  expect_args("PagedAttention", "T_V_SCALE", {{A::kInput, 15}});
  expect_args("PagedAttention", "T", {{A::kInput, 0}, {A::kInput, 1}, {A::kInput, 2}, {A::kOutput, 0}});
  expect_args("SparsePagedAttention", "T_CACHE_K", {{A::kInput, 3}, {A::kOutput, 1}});
  expect_args("SparsePagedAttention", "T_CACHE_V", {{A::kInput, 4}, {A::kOutput, 2}});
  expect_args("SparsePagedAttention", "T_K_SCALE", {{A::kInput, 19}});
  expect_args("SparsePagedAttention", "T_V_SCALE", {{A::kInput, 20}});
  expect_args("DynamicSparseAttention", "TCacheK", {{A::kInput, 3}, {A::kOutput, 1}});
  expect_args("DynamicSparseAttention", "TCacheV", {{A::kInput, 4}, {A::kOutput, 2}});
  expect_args("DynamicSparseAttention", "SK", {{A::kInput, 18}});
  expect_args("DynamicSparseAttention", "SV", {{A::kInput, 19}});
  // The legacy strings stay resolvable for kernels of older CUDA plugin EP builds.
  expect_args("PagedAttention", "T_CACHE", {{A::kInput, 3}, {A::kInput, 4}, {A::kOutput, 1}, {A::kOutput, 2}});
  expect_args("DynamicSparseAttention", "S", {{A::kInput, 18}, {A::kInput, 19}});
}

// A separately built CUDA plugin EP from before the split still registers its kernels with the legacy constraint
// names, so the current schemas also resolve each legacy name to the union of the strings it was split into.
TEST(KernelTypeStrResolverUtilsTest, SchemaResolvesLegacyKvCacheKernelTypeStrs) {
  const auto schema_registry = SchemaRegistryManager{};
  KernelTypeStrResolver resolver;
  const auto expect_union = [&](const std::string& op_type, const std::string& legacy_str, const std::string& first,
                                const std::string& second) {
    SCOPED_TRACE(op_type + " " + legacy_str);
    const auto* schema = schema_registry.GetSchema(op_type, 1, kMSDomain);
    ASSERT_NE(schema, nullptr);
    ASSERT_STATUS_OK(resolver.RegisterOpSchema(*schema));
    const auto& type_strs = resolver.GetOpKernelTypeStrMap().at(OpIdentifier{std::string(kMSDomain), op_type, 1});
    InlinedVector<ArgTypeAndIndex> expected = type_strs.at(first);
    expected.insert(expected.end(), type_strs.at(second).begin(), type_strs.at(second).end());
    ASSERT_FALSE(expected.empty());
    EXPECT_EQ(type_strs.at(legacy_str), expected);
  };
  expect_union("PagedAttention", "T_CACHE", "T_CACHE_K", "T_CACHE_V");
  expect_union("PagedAttention", "T_KV_SCALE", "T_K_SCALE", "T_V_SCALE");
  expect_union("SparsePagedAttention", "T_CACHE", "T_CACHE_K", "T_CACHE_V");
  expect_union("SparsePagedAttention", "T_KV_SCALE", "T_K_SCALE", "T_V_SCALE");
  expect_union("DynamicSparseAttention", "TCache", "TCacheK", "TCacheV");
  expect_union("DynamicSparseAttention", "S", "SK", "SV");
}

#endif  // !defined(ORT_MINIMAL_BUILD) && !defined(DISABLE_CONTRIB_OPS)

// run this test manually to output a hard-coded byte array.
// update AddLayoutTransformationRequiredOpsToKernelTypeStrResolver in
// onnxruntime/core/framework/kernel_type_str_resolver_utils.cc
TEST(KernelTypeStrResolverUtilsTest, DISABLED_PrintExpectedLayoutTransformationRequiredOpsResolverByteArray) {
#if defined(DISABLE_CONTRIB_OPS)
  FAIL() << "Contrib ops must be enabled.";
#else   // defined(DISABLE_CONTRIB_OPS)
  KernelTypeStrResolver expected_resolver;
  ASSERT_STATUS_OK(LoadLayoutTransformationRequiredOpsFromOpSchemas(expected_resolver));

  flatbuffers::DetachedBuffer buffer;
  gsl::span<const uint8_t> buffer_span;
  ASSERT_STATUS_OK(kernel_type_str_resolver_utils::SaveKernelTypeStrResolverToBuffer(expected_resolver,
                                                                                     buffer, buffer_span));

  constexpr size_t kBytesPerLine = 16;
  std::ostringstream os;
  os << std::hex << std::setfill('0')
     << "  constexpr uint8_t kLayoutTransformationRequiredOpsKernelTypeStrResolverBytes[] = {\n      ";
  for (size_t i = 0; i < buffer_span.size(); ++i) {
    os << "0x" << std::setw(2) << static_cast<int32_t>(buffer_span[i]) << ",";
    if (i < buffer_span.size() - 1) {
      os << ((i % kBytesPerLine == kBytesPerLine - 1) ? "\n      " : " ");
    }
  }
  os << "\n  };\n";

  std::cout << os.str();
#endif  // defined(DISABLE_CONTRIB_OPS)
}

}  // namespace onnxruntime::test
