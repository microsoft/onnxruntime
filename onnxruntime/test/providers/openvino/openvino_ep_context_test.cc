// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/framework/provider_options.h"
#include "core/framework/tensor_shape.h"
#include "core/common/float16.h"
#include "core/common/cpuid_info.h"

#include "test/util/include/test_utils.h"
#include "test/util/include/test/test_environment.h"
#include "test/util/include/default_providers.h"
#include "test/unittest_util/qdq_test_utils.h"

#include "core/session/onnxruntime_cxx_api.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "core/session/inference_session.h"
#include "core/graph/model_saving_options.h"

#include "gtest/gtest.h"
#include "gmock/gmock.h"
#include "gsl/gsl"
#include "nlohmann/json.hpp"

using namespace ONNX_NAMESPACE;
using namespace onnxruntime::logging;

extern std::unique_ptr<Ort::Env> ort_env;

namespace {

using onnxruntime::MLFloat16;

constexpr size_t kOpenVINOEpContextTestMaxDataSize = size_t{1} << 30;

// Returns true only on Intel CPUs.
//
// The OVIR EP context tests are gated on this because that path is currently
// validated only on Intel silicon. In particular, embed_mode = 0 dumps the
// compiled model to a separate .bin file and memory-maps it back on reload;
// this round-trip is unsupported on non-Intel CPUs (e.g. AMD), where it can
// crash. On those CPUs the OVIR EP context tests are skipped.
bool IsIntelCPU() {
  return onnxruntime::CPUIDInfo::GetCPUIDInfo().GetCPUVendor() == "Intel";
}

struct OpenVINOEpContextCallbackState {
  bool write_called = false;
  bool read_called = false;
  size_t write_count = 0;
  size_t read_count = 0;
  size_t allocation_count = 0;
  size_t max_data_size = kOpenVINOEpContextTestMaxDataSize;
  bool fail_write = false;
  bool fail_read = false;
  bool return_empty = false;
  std::string name;
  std::vector<char> payload;
  std::unordered_map<std::string, std::vector<char>> payloads_by_name;
  std::vector<std::string> read_names;
  std::vector<std::vector<char>> written_payloads;
};

OrtStatus* ORT_API_CALL StoreOpenVINOEpContextData(void* state, const char* name, const void* buffer,
                                                   size_t buffer_size) {
  auto& callback_state = *static_cast<OpenVINOEpContextCallbackState*>(state);
  callback_state.write_called = true;
  ++callback_state.write_count;
  callback_state.name = name;
  if (callback_state.fail_write) {
    return Ort::GetApi().CreateStatus(ORT_FAIL, "synthetic OpenVINO EPContext write callback failure");
  }
  callback_state.payload.clear();
  if (buffer_size != 0) {
    if (buffer == nullptr) {
      return Ort::GetApi().CreateStatus(ORT_INVALID_ARGUMENT,
                                        "OpenVINO EPContext write callback received a null non-empty payload");
    }
    callback_state.payload.assign(static_cast<const char*>(buffer), static_cast<const char*>(buffer) + buffer_size);
  }
  callback_state.written_payloads.push_back(callback_state.payload);
  return nullptr;
}

OrtStatus* ORT_API_CALL LoadOpenVINOEpContextData(void* state, const char* name, OrtAllocator* allocator,
                                                  void** buffer, size_t* buffer_size) {
  auto& callback_state = *static_cast<OpenVINOEpContextCallbackState*>(state);
  callback_state.read_called = true;
  ++callback_state.read_count;
  callback_state.read_names.emplace_back(name);
  *buffer = nullptr;
  *buffer_size = 0;
  if (callback_state.fail_read) {
    return Ort::GetApi().CreateStatus(ORT_FAIL, "synthetic OpenVINO EPContext read callback failure");
  }

  const std::vector<char>* payload = &callback_state.payload;
  if (!callback_state.payloads_by_name.empty()) {
    const auto payload_it = callback_state.payloads_by_name.find(name);
    if (payload_it == callback_state.payloads_by_name.end()) {
      return Ort::GetApi().CreateStatus(ORT_INVALID_ARGUMENT, "Unexpected OpenVINO EPContext data name");
    }
    payload = &payload_it->second;
  } else if (callback_state.name != name) {
    return Ort::GetApi().CreateStatus(ORT_INVALID_ARGUMENT, "Unexpected OpenVINO EPContext data name");
  }

  if (callback_state.return_empty) {
    return nullptr;
  }
  if (payload->size() > callback_state.max_data_size) {
    return Ort::GetApi().CreateStatus(ORT_INVALID_ARGUMENT,
                                      "OpenVINO application callback rejected payload exceeding its allocation limit");
  }
  *buffer_size = payload->size();
  if (payload->empty()) {
    return nullptr;
  }

  ++callback_state.allocation_count;
  OrtStatus* status = Ort::GetApi().AllocatorAlloc(allocator, payload->size(), buffer);
  if (status == nullptr) {
    std::copy(payload->begin(), payload->end(), static_cast<char*>(*buffer));
  }
  return status;
}

TEST(OpenVINOEpContextCallbackTest, ApplicationReadLimitIsCheckedBeforeAllocation) {
  OpenVINOEpContextCallbackState callback_state;
  callback_state.name = "context.bin";
  callback_state.payload = {'o', 'v'};
  callback_state.max_data_size = callback_state.payload.size() - 1;
  Ort::AllocatorWithDefaultOptions allocator;
  void* buffer = nullptr;
  size_t buffer_size = 0;
  Ort::Status status{LoadOpenVINOEpContextData(&callback_state, "context.bin", allocator, &buffer, &buffer_size)};
  EXPECT_EQ(status.GetErrorCode(), ORT_INVALID_ARGUMENT);
  EXPECT_THAT(status.GetErrorMessage(), testing::HasSubstr("application callback"));
  EXPECT_EQ(callback_state.allocation_count, 0u);
  EXPECT_EQ(buffer, nullptr);
  EXPECT_EQ(buffer_size, 0u);

  callback_state.max_data_size = callback_state.payload.size();
  status = Ort::Status{LoadOpenVINOEpContextData(&callback_state, "context.bin", allocator, &buffer, &buffer_size)};
  std::unique_ptr<void, Ort::detail::AllocatedFree> buffer_guard{buffer, Ort::detail::AllocatedFree{allocator}};
  ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  EXPECT_EQ(callback_state.allocation_count, 1u);
  ASSERT_EQ(buffer_size, callback_state.payload.size());
  ASSERT_NE(buffer, nullptr);
  EXPECT_EQ(std::vector<char>(static_cast<char*>(buffer), static_cast<char*>(buffer) + buffer_size),
            callback_state.payload);
}

std::string GetExternalEpContextDataName(const std::filesystem::path& model_path) {
  ONNX_NAMESPACE::ModelProto model_proto;
  ORT_THROW_IF_ERROR(onnxruntime::Model::Load(model_path, model_proto));
  for (const auto& node : model_proto.graph().node()) {
    if (node.op_type() != "EPContext") {
      continue;
    }

    bool is_external = false;
    std::string name;
    for (const auto& attr : node.attribute()) {
      if (attr.name() == "embed_mode") {
        is_external = attr.i() == 0;
      } else if (attr.name() == "ep_cache_context") {
        name = attr.s();
      }
    }
    if (is_external && !name.empty()) {
      return name;
    }
  }
  ORT_THROW("External EPContext data name not found in ", model_path.string());
}

// OpenVINO native context payloads start with a 5 x uint64 header whose fields 3 and 4 hold the
// BSON metadata offset and size.
using OpenVINOContextHeader = std::array<uint64_t, 5>;

nlohmann::json ReadOpenVINOContextMetadata(const std::vector<char>& payload, OpenVINOContextHeader& header) {
  ORT_ENFORCE(payload.size() >= sizeof(header));
  std::memcpy(header.data(), payload.data(), sizeof(header));
  ORT_ENFORCE(header[3] <= payload.size() && header[4] <= payload.size() - header[3]);
  return nlohmann::json::from_bson(payload.begin() + header[3], payload.begin() + header[3] + header[4]);
}

std::vector<std::string> GetOpenVINOContextBlobNames(const std::vector<char>& payload) {
  OpenVINOContextHeader header{};
  const auto metadata = ReadOpenVINOContextMetadata(payload, header);
  std::vector<std::string> names;
  for (const auto& [name, entry] : metadata.at("blob_metadata_map").items()) {
    names.push_back(name);
  }
  return names;
}

// Rewrites a single-blob payload so the blob is stored under `new_name`.
std::vector<char> RenameOpenVINOContextBlob(const std::vector<char>& payload, const std::string& new_name) {
  OpenVINOContextHeader header{};
  const auto metadata = ReadOpenVINOContextMetadata(payload, header);
  const auto& blobs = metadata.at("blob_metadata_map");
  ORT_ENFORCE(blobs.size() == 1u);
  const auto& entry = blobs.begin().value();
  const auto offset = entry.at("data_offset").get<size_t>();
  const auto size = entry.at("size").get<size_t>();
  ORT_ENFORCE(offset <= payload.size() && size <= payload.size() - offset);

  std::vector<char> result(sizeof(header));
  nlohmann::json new_metadata = metadata;
  new_metadata["blob_metadata_map"] = {{new_name, {{"data_offset", result.size()}, {"size", size}}}};
  result.insert(result.end(), payload.begin() + offset, payload.begin() + offset + size);
  const auto bson = nlohmann::json::to_bson(new_metadata);
  header[3] = result.size();
  header[4] = bson.size();
  result.insert(result.end(), bson.begin(), bson.end());
  std::memcpy(result.data(), header.data(), sizeof(header));
  return result;
}

std::vector<std::string> GetEpContextPartitionNames(const std::filesystem::path& model_path) {
  ONNX_NAMESPACE::ModelProto model_proto;
  ORT_THROW_IF_ERROR(onnxruntime::Model::Load(model_path, model_proto));
  std::vector<std::string> names;
  for (const auto& node : model_proto.graph().node()) {
    for (const auto& attr : node.attribute()) {
      if (node.op_type() == "EPContext" && attr.name() == "partition_name") {
        names.push_back(attr.s());
      }
    }
  }
  return names;
}

bool IsValidUtf8(const std::string& data) {
  size_t i = 0;
  while (i < data.size()) {
    const auto c = static_cast<unsigned char>(data[i]);
    size_t length = 0;
    if (c < 0x80) {
      length = 1;
    } else if ((c >> 5) == 0x6) {
      length = 2;
    } else if ((c >> 4) == 0xE) {
      length = 3;
    } else if ((c >> 3) == 0x1E) {
      length = 4;
    } else {
      return false;
    }
    if (i + length > data.size()) {
      return false;
    }
    for (size_t j = 1; j < length; ++j) {
      if ((static_cast<unsigned char>(data[i + j]) >> 6) != 0x2) {
        return false;
      }
    }
    i += length;
  }
  return true;
}

// Runs a model computing `output = input * {1,...,6} * scale` over [3,2] inputs of 2.0f, and validates
// the result against the expected scale.
void RunAndValidateScaled(Ort::Session& session, const std::vector<std::string>& input_names,
                          const std::vector<std::string>& output_names, const std::vector<float>& scales) {
  ASSERT_EQ(output_names.size(), scales.size());
  const std::array<int64_t, 2> input_shape = {3, 2};
  std::vector<float> input_data(6, 2.0f);
  Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtAllocatorType::OrtDeviceAllocator, OrtMemTypeDefault);
  std::vector<Ort::Value> inputs;
  std::vector<const char*> input_name_ptrs;
  for (const auto& name : input_names) {
    inputs.push_back(Ort::Value::CreateTensor<float>(mem_info, input_data.data(), input_data.size(),
                                                     input_shape.data(), input_shape.size()));
    input_name_ptrs.push_back(name.c_str());
  }
  std::vector<const char*> output_name_ptrs;
  for (const auto& name : output_names) {
    output_name_ptrs.push_back(name.c_str());
  }
  auto outputs = session.Run(Ort::RunOptions{nullptr}, input_name_ptrs.data(), inputs.data(), inputs.size(),
                             output_name_ptrs.data(), output_name_ptrs.size());
  ASSERT_EQ(outputs.size(), output_names.size());
  for (size_t i = 0; i < outputs.size(); ++i) {
    ASSERT_EQ(outputs[i].GetTensorTypeAndShapeInfo().GetElementCount(), 6u);
    const float* data = outputs[i].GetTensorData<float>();
    std::vector<float> expected;
    for (int k = 1; k <= 6; ++k) {
      expected.push_back(2.0f * static_cast<float>(k) * scales[i]);
    }
    EXPECT_THAT(std::vector<float>(data, data + 6), ::testing::ElementsAreArray(expected))
        << "output " << output_names[i];
  }
}

// Runs a mul_1-style model (X[3,2] -> Y[3,2], Y = X * {1,2,3,4,5,6}) with
// X = all 2.0f and validates that Y == {2,4,6,8,10,12}.
void RunAndValidate(Ort::Session& session) {
  const std::array<int64_t, 2> input_shape = {3, 2};
  std::vector<float> input_data(6, 2.0f);
  Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtAllocatorType::OrtDeviceAllocator, OrtMemTypeDefault);
  Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
      mem_info, input_data.data(), input_data.size(), input_shape.data(), input_shape.size());

  const std::array<const char*, 1> input_names = {"X"};
  const std::array<const char*, 1> output_names = {"Y"};
  std::vector<Ort::Value> output_tensors(1);

  session.Run(Ort::RunOptions{nullptr}, input_names.data(), &input_tensor, 1,
              output_names.data(), output_tensors.data(), 1);

  ASSERT_TRUE(output_tensors[0].IsTensor());
  ASSERT_EQ(output_tensors[0].GetTensorTypeAndShapeInfo().GetElementCount(), 6u);

  const float* out_data = output_tensors[0].GetTensorData<float>();
  EXPECT_THAT(std::vector<float>(out_data, out_data + 6),
              ::testing::ElementsAre(2.f, 4.f, 6.f, 8.f, 10.f, 12.f));
}

void AddFloat16Initializer(ONNX_NAMESPACE::GraphProto* graph,
                           const std::string& name,
                           std::span<const int64_t> shape,
                           std::span<const float> values) {
  auto* init = graph->add_initializer();
  init->set_name(name);
  init->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);
  for (int64_t d : shape) {
    init->add_dims(d);
  }
  std::vector<uint16_t> bits;
  bits.reserve(values.size());
  for (float v : values) {
    bits.push_back(MLFloat16(v).val);
  }
  init->set_raw_data(bits.data(), bits.size() * sizeof(uint16_t));
}

void AddValueInfo(ONNX_NAMESPACE::ValueInfoProto* vi,
                  const std::string& name,
                  ONNX_NAMESPACE::TensorProto_DataType elem_type,
                  std::span<const int64_t> shape) {
  vi->set_name(name);
  auto* type = vi->mutable_type()->mutable_tensor_type();
  type->set_elem_type(elem_type);
  auto* vi_shape = type->mutable_shape();
  for (int64_t d : shape) {
    vi_shape->add_dim()->set_dim_value(d);
  }
}

ONNX_NAMESPACE::NodeProto* AddNode(ONNX_NAMESPACE::GraphProto* graph,
                                   const std::string& op_type,
                                   const std::string& name,
                                   const std::vector<std::string>& inputs,
                                   const std::string& output) {
  auto* n = graph->add_node();
  n->set_op_type(op_type);
  n->set_name(name);
  for (const auto& in : inputs) {
    n->add_input(in);
  }
  n->add_output(output);
  return n;
}

// Adds a RandomUniformLike sink so the graph is not wholly supported by OVEP;
// this forces partitioning, which is what runs the constant folding pass that
// populates the constant-output map exercised by tests.
void AddUnsupportedSink(ONNX_NAMESPACE::GraphProto* graph, const std::string& input) {
  auto* n = AddNode(graph, "RandomUniformLike", "unsupported_sink", {input}, "Z");
  auto* attr = n->add_attribute();
  attr->set_name("dtype");
  attr->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_INT);
  attr->set_i(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
}

// Runs an OVEP constant-output model and returns the requested f16 output as
// floats. Uses "AUTO:CPU" (not plain "CPU"): plain "CPU" takes OVEP's unified-
// compile fast path and never reaches CreateOVModel where the folding lives.
// ORT-side optimizations are disabled so OVEP (not ORT) folds the constants,
// which is what routes them through the constant-output fill path under test.
// The runtime input's values never affect the constant outputs, so it is fed
// as an all-zero tensor of the given shape. Asserts the output is f16.
std::vector<float> RunConstantOutput(const std::string& model_data,
                                     const std::string& input_name,
                                     std::span<const int64_t> input_shape,
                                     const char* output_name,
                                     size_t& out_element_count) {
  Ort::SessionOptions session_options;
  session_options.SetGraphOptimizationLevel(ORT_DISABLE_ALL);
  std::unordered_map<std::string, std::string> ov_options = {{"device_type", "AUTO:CPU"}};
  session_options.AppendExecutionProvider_OpenVINO_V2(ov_options);
  Ort::Session session(*ort_env, model_data.data(), model_data.size(), session_options);

  int64_t input_count = 1;
  for (int64_t d : input_shape) {
    input_count *= d;
  }
  Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtAllocatorType::OrtDeviceAllocator, OrtMemTypeDefault);
  std::vector<uint16_t> input_bits(static_cast<size_t>(input_count), MLFloat16(0.0f).val);
  Ort::Value input_tensor = Ort::Value::CreateTensor(
      mem_info, input_bits.data(), input_bits.size() * sizeof(uint16_t),
      input_shape.data(), input_shape.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);

  const std::array<const char*, 1> input_names = {input_name.c_str()};
  const std::array<const char*, 1> output_names = {output_name};
  std::vector<Ort::Value> output_tensors(1);
  session.Run(Ort::RunOptions{nullptr}, input_names.data(), &input_tensor, 1,
              output_names.data(), output_tensors.data(), 1);

  EXPECT_TRUE(output_tensors[0].IsTensor());
  auto type_shape = output_tensors[0].GetTensorTypeAndShapeInfo();
  EXPECT_EQ(type_shape.GetElementType(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
  out_element_count = type_shape.GetElementCount();
  const MLFloat16* out_data = output_tensors[0].GetTensorData<MLFloat16>();
  std::vector<float> result;
  result.reserve(out_element_count);
  for (size_t i = 0; i < out_element_count; ++i) {
    result.push_back(out_data[i].ToFloat());
  }
  return result;
}

}  // namespace

class OVEPEPContextTests : public ::testing::Test {
};

namespace onnxruntime {
namespace test {

// Test if folder path given to ep_context_file_path throws an error
TEST_F(OVEPEPContextTests, OVEPEPContextFolderPath) {
  Ort::SessionOptions sessionOptions;
  std::unordered_map<std::string, std::string> ov_options;

  // The below line could fail the test in non NPU platforms.Commenting it out so that the device used for building OVEP will be used.
  // ov_options["device_type"] = "NPU";

  const std::unordered_map<std::string, int> domain_to_version = {{"", 13}, {kMSDomain, 1}};

  auto& logging_manager = DefaultLoggingManager();
  logging_manager.SetDefaultLoggerSeverity(logging::Severity::kERROR);

  onnxruntime::Model model("OVEP_Test_Model", false, ModelMetaData(), PathString(),
                           IOnnxRuntimeOpSchemaRegistryList(), domain_to_version, {},
                           logging_manager.DefaultLogger());

  ASSERT_STATUS_OK(model.MainGraph().Resolve());

  // Serialize the model to a string.
  std::string model_data;
  model.ToProto().SerializeToString(&model_data);

  const auto model_data_span = AsByteSpan(model_data.data(), model_data.size());

  const std::string ep_context_file_path = "./ep_context_folder_path/";

  sessionOptions.AddConfigEntry(kOrtSessionOptionEpContextEnable, "1");
  sessionOptions.AddConfigEntry(kOrtSessionOptionEpContextFilePath, ep_context_file_path.c_str());
  sessionOptions.AppendExecutionProvider_OpenVINO_V2(ov_options);

  try {
    Ort::Session session(*ort_env, model_data_span.data(), model_data_span.size(), sessionOptions);
    FAIL();  // Should not get here!
  } catch (const Ort::Exception& excpt) {
    ASSERT_EQ(excpt.GetOrtErrorCode(), ORT_INVALID_ARGUMENT);
    ASSERT_THAT(excpt.what(), testing::HasSubstr("context_file_path should not point to a folder."));
  }
}

// Runs an existing OVIR-encapsulated EP context model: "mul_1_ep_ctx_ovir.onnx"
// wraps a single EPContext node whose "ep_cache_context" points to a sibling
// OpenVINO IR (".xml" + ".bin"), so OVEP imports it via read_model()/
// compile_model() instead of a pre-compiled blob.
//
// OVIR detection is filename-based (".onnx" -> ".xml"), so the model must be
// loaded from a path with the ".xml"/".bin" siblings next to it.
//
// CPU only.
class OVEPEPContextOVIRTests : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!IsIntelCPU()) {
      GTEST_SKIP() << "OVIR EP context is only validated on Intel CPUs; skipping on non-Intel silicon.";
    }
  }

  static constexpr const char* kDevice = "CPU";
  static constexpr const ORTCHAR_T* kOvirModelPath = ORT_TSTR("testdata/mul_1_ep_ctx_ovir.onnx");
};

TEST_F(OVEPEPContextOVIRTests, RunEpCtxOvirModel) {
  ASSERT_TRUE(std::filesystem::exists(kOvirModelPath))
      << "Missing OVIR EP context model. Expected testdata/mul_1_ep_ctx_ovir.onnx "
         "(with sibling .xml and .bin files).";

  // Set up session options targeting CPU.
  Ort::SessionOptions session_options;
  std::unordered_map<std::string, std::string> ov_options = {{"device_type", kDevice}};
  session_options.AppendExecutionProvider_OpenVINO_V2(ov_options);

  // Load the OVIR EP context model from disk (path-based load is required for
  // OVIR encapsulation detection).
  Ort::Session session(*ort_env, kOvirModelPath, session_options);

  RunAndValidate(session);
}

TEST_F(OVEPEPContextOVIRTests, RunEpCtxOvirModelFromArray) {
  std::ifstream model_stream(kOvirModelPath, std::ios::binary);
  ASSERT_TRUE(model_stream);
  const std::string model_data{std::istreambuf_iterator<char>{model_stream},
                               std::istreambuf_iterator<char>{}};

  Ort::SessionOptions session_options;
  const std::filesystem::path absolute_model_path = std::filesystem::absolute(kOvirModelPath);
  session_options.AddConfigEntry(kOrtSessionOptionEpContextFilePath, absolute_model_path.string().c_str());
  std::unordered_map<std::string, std::string> ov_options = {{"device_type", kDevice}};
  session_options.AppendExecutionProvider_OpenVINO_V2(ov_options);

  Ort::Session session(*ort_env, model_data.data(), model_data.size(), session_options);
  RunAndValidate(session);
}

TEST_F(OVEPEPContextOVIRTests, RunEpCtxOvirModelWithMixedCaseExtension) {
  const std::filesystem::path out_dir = std::filesystem::path("testdata") / "ovir_epctx_mixed_case";
  std::filesystem::remove_all(out_dir);
  std::filesystem::create_directories(out_dir);
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(out_dir); });

  const std::filesystem::path model_path = out_dir / "mixed_case.onnx";
  const std::filesystem::path xml_path = out_dir / "mixed_case.XML";
  const std::filesystem::path bin_path = out_dir / "mixed_case.bin";
  std::filesystem::copy_file("testdata/mul_1_ep_ctx_ovir.xml", xml_path);
  std::filesystem::copy_file("testdata/mul_1_ep_ctx_ovir.bin", bin_path);

  ONNX_NAMESPACE::ModelProto model_proto;
  ASSERT_STATUS_OK(Model::Load(kOvirModelPath, model_proto));
  bool updated_context_name = false;
  for (auto& node : *model_proto.mutable_graph()->mutable_node()) {
    if (node.op_type() != "EPContext") {
      continue;
    }
    for (auto& attribute : *node.mutable_attribute()) {
      if (attribute.name() == "ep_cache_context") {
        attribute.set_s(xml_path.filename().string());
        updated_context_name = true;
      }
    }
  }
  ASSERT_TRUE(updated_context_name);
  {
    std::ofstream output_stream(model_path, std::ios::binary);
    ASSERT_TRUE(output_stream);
    ASSERT_TRUE(model_proto.SerializeToOstream(&output_stream));
  }

  Ort::SessionOptions session_options;
  std::unordered_map<std::string, std::string> ov_options = {{"device_type", kDevice}};
  session_options.AppendExecutionProvider_OpenVINO_V2(ov_options);
  Ort::Session session(*ort_env, model_path.c_str(), session_options);
  RunAndValidate(session);
}

TEST_F(OVEPEPContextOVIRTests, ReadCallbackIsRejectedBeforeFilesystemFallback) {
  OpenVINOEpContextCallbackState callback_state;
  Ort::SessionOptions session_options;
  session_options.SetEpContextDataReadFunc(LoadOpenVINOEpContextData, &callback_state);
  std::unordered_map<std::string, std::string> ov_options = {{"device_type", kDevice}};
  session_options.AppendExecutionProvider_OpenVINO_V2(ov_options);

  std::string error;
  try {
    Ort::Session session(*ort_env, kOvirModelPath, session_options);
    FAIL() << "Expected OVIR EPContext read callback rejection";
  } catch (const Ort::Exception& ex) {
    error = ex.what();
  }

  EXPECT_THAT(error,
              testing::HasSubstr("OpenVINO OVIR EPContext does not support EPContext data read callbacks"));
  EXPECT_FALSE(callback_state.read_called);
}

// Negative / security test: an OVIR-encapsulated EP context model whose
// "ep_cache_context" attribute points outside the model directory via "../"
// traversal (e.g. "../../../etc/evil.xml") must be rejected at session-creation
// time rather than silently reading an arbitrary file off disk.

TEST_F(OVEPEPContextOVIRTests, RejectsEpCacheContextPathTraversal) {
  ASSERT_TRUE(std::filesystem::exists(kOvirModelPath))
      << "Missing OVIR EP context model. Expected testdata/mul_1_ep_ctx_ovir.onnx "
         "(with sibling .xml and .bin files).";

  // Load the known-good OVIR EP context model and rewrite its EPContext node so
  // that ep_cache_context escapes the model directory.
  ONNX_NAMESPACE::ModelProto model_proto;
  ASSERT_STATUS_OK(Model::Load(kOvirModelPath, model_proto));

  // Malicious relative path that escapes the model directory. The ".xml"
  // extension routes validation through the OVIR ".xml" branch in
  // EPCtxHandler::Initialize() (validated against the input model's directory),
  // and "evil.xml" matches the "evil.onnx" output stem below so the node is also
  // recognized as OVIR-encapsulated.
  const std::string malicious_xml_path = "../../../etc/evil.xml";

  bool patched = false;
  for (auto& node : *model_proto.mutable_graph()->mutable_node()) {
    if (node.op_type() != "EPContext") {
      continue;
    }
    for (auto& attr : *node.mutable_attribute()) {
      if (attr.name() == "embed_mode") {
        attr.set_i(0);  // force non-embed so the path (not an inline blob) is validated
      } else if (attr.name() == "ep_cache_context") {
        attr.set_s(malicious_xml_path);
        patched = true;
      }
    }
  }
  ASSERT_TRUE(patched) << "Test model did not contain an EPContext ep_cache_context attribute to patch.";

  // Write the tampered model to a dedicated subfolder. The malicious ".xml" is
  // intentionally never created on disk: validation must reject the path before
  // any attempt to read it.
  const std::filesystem::path out_dir = std::filesystem::path("testdata") / "ovir_epctx_path_traversal";
  std::filesystem::remove_all(out_dir);
  std::filesystem::create_directories(out_dir);
  const std::filesystem::path malicious_model = out_dir / "evil.onnx";
  {
    std::ofstream ofs(malicious_model, std::ios::binary);
    ASSERT_TRUE(ofs.is_open()) << "Failed to open " << malicious_model;
    ASSERT_TRUE(model_proto.SerializeToOstream(&ofs)) << "Failed to serialize tampered model.";
  }

  Ort::SessionOptions session_options;
  std::unordered_map<std::string, std::string> ov_options = {{"device_type", kDevice}};
  session_options.AppendExecutionProvider_OpenVINO_V2(ov_options);

  bool threw = false;
  std::string error_message;
  try {
    Ort::Session session(*ort_env, malicious_model.c_str(), session_options);
  } catch (const Ort::Exception& ex) {
    threw = true;
    error_message = ex.what();
  }

  std::filesystem::remove_all(out_dir);

  ASSERT_TRUE(threw)
      << "Session creation should have rejected the path-traversal ep_cache_context, but it succeeded.";
  EXPECT_THAT(error_message, ::testing::HasSubstr("escapes model directory"))
      << "Expected a path-escape rejection. Actual error: " << error_message;
}

// Generates an EP context model from the OVIR-encapsulated source model and
// then loads + runs the generated model, covering both EP context embed modes:
//   embed_mode = 1: the compiled context is serialized INLINE into the .onnx.
//   embed_mode = 0: the compiled context is dumped to a separate file and only
//                   its filename is stored in the .onnx EPContext node.
//
// embed_mode is only honored during generation (it is written into the
// EPContext node), so it must be exercised via a generate-then-run flow rather
// than by setting the option on a run-only session.
//
// CPU only. Parameter: embed_mode_enabled.
class OVEPOVIRModelsExportEPContextTests : public ::testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    if (!IsIntelCPU()) {
      GTEST_SKIP() << "OVIR EP context export is only validated on Intel CPUs; skipping on non-Intel silicon.";
    }
  }

  static constexpr const char* kDevice = "CPU";
  static constexpr const ORTCHAR_T* kOvirModelPath = ORT_TSTR("testdata/mul_1_ep_ctx_ovir.onnx");
};

TEST_P(OVEPOVIRModelsExportEPContextTests, ExportEpCtxFromOVIRModel) {
  const bool embed_mode = GetParam();

  ASSERT_TRUE(std::filesystem::exists(kOvirModelPath))
      << "Missing OVIR EP context model. Expected testdata/mul_1_ep_ctx_ovir.onnx "
         "(with sibling .xml and .bin files).";

  // Generate the EP context model into a dedicated subfolder so that the
  // separately-dumped blob (embed_mode = 0) doesn't collide with testdata.
  const std::filesystem::path out_dir =
      std::filesystem::path("testdata") / (std::string("ovir_epctx_export_embed_") + (embed_mode ? "on" : "off"));
  std::filesystem::remove_all(out_dir);
  std::filesystem::create_directories(out_dir);
  const std::filesystem::path epctx_model = out_dir / "mul_1_ovir_epctx_export.onnx";

  // --- Generate EP context model ---
  {
    Ort::SessionOptions session_options;
    session_options.AddConfigEntry(kOrtSessionOptionEpContextEnable, "1");
    session_options.AddConfigEntry(kOrtSessionOptionEpContextFilePath, epctx_model.string().c_str());
    session_options.AddConfigEntry(kOrtSessionOptionEpContextEmbedMode, embed_mode ? "1" : "0");
    std::unordered_map<std::string, std::string> ov_options = {{"device_type", kDevice}};
    session_options.AppendExecutionProvider_OpenVINO_V2(ov_options);

    // Creating the session triggers EP context export to epctx_model.
    Ort::Session session(*ort_env, kOvirModelPath, session_options);
  }

  ASSERT_TRUE(std::filesystem::exists(epctx_model))
      << "EP context model was not generated at " << epctx_model;

  OpenVINOEpContextCallbackState callback_state;
  if (!embed_mode) {
    callback_state.name = GetExternalEpContextDataName(epctx_model);
    const std::filesystem::path sidecar_path = epctx_model.parent_path() / callback_state.name;
    std::ifstream sidecar_stream(sidecar_path, std::ios::binary);
    ASSERT_TRUE(sidecar_stream);
    callback_state.payload.assign(std::istreambuf_iterator<char>{sidecar_stream}, std::istreambuf_iterator<char>{});
    sidecar_stream.close();
    ASSERT_FALSE(callback_state.payload.empty());
    ASSERT_TRUE(std::filesystem::remove(sidecar_path));
  }

  // --- Load + run the generated EP context model ---
  {
    Ort::SessionOptions session_options;
    session_options.SetEpContextDataReadFunc(LoadOpenVINOEpContextData, &callback_state);
    std::unordered_map<std::string, std::string> ov_options = {{"device_type", kDevice}};
    session_options.AppendExecutionProvider_OpenVINO_V2(ov_options);

    Ort::Session session(*ort_env, epctx_model.c_str(), session_options);

    RunAndValidate(session);
  }

  EXPECT_EQ(callback_state.read_called, !embed_mode);
  EXPECT_EQ(callback_state.read_count, embed_mode ? 0u : 1u);

  if (!embed_mode) {
    // Restore the sidecar to exercise the independent filesystem-path tests below.
    {
      std::ofstream sidecar_stream(epctx_model.parent_path() / callback_state.name, std::ios::binary);
      ASSERT_TRUE(sidecar_stream);
      sidecar_stream.write(callback_state.payload.data(), gsl::narrow<std::streamsize>(callback_state.payload.size()));
      sidecar_stream.close();
      ASSERT_TRUE(sidecar_stream);
    }

    const std::filesystem::path external_initializers_dir = out_dir / "external_initializers";
    std::filesystem::create_directories(external_initializers_dir);

    {
      Ort::SessionOptions session_options;
      session_options.AddConfigEntry(kOrtSessionOptionsModelExternalInitializersFileFolderPath,
                                     external_initializers_dir.string().c_str());
      std::unordered_map<std::string, std::string> ov_options = {{"device_type", kDevice}};
      session_options.AppendExecutionProvider_OpenVINO_V2(ov_options);

      try {
        Ort::Session session(*ort_env, epctx_model.c_str(), session_options);
        FAIL() << "Session creation should fail when the EP context binary is resolved from the initializer folder.";
      } catch (const Ort::Exception& ex) {
        EXPECT_THAT(ex.what(), ::testing::HasSubstr("External data path does not exist"));
        EXPECT_THAT(ex.what(), ::testing::Not(::testing::HasSubstr("validate_status.IsOK()")));
        EXPECT_THAT(ex.what(), ::testing::HasSubstr("session.model_external_initializers_file_folder_path"));
        EXPECT_THAT(ex.what(), ::testing::HasSubstr("ep.context_file_path"));
      }
    }

    {
      Ort::SessionOptions session_options;
      session_options.AddConfigEntry(kOrtSessionOptionsModelExternalInitializersFileFolderPath,
                                     external_initializers_dir.string().c_str());
      session_options.AddConfigEntry(kOrtSessionOptionEpContextFilePath, epctx_model.string().c_str());
      std::unordered_map<std::string, std::string> ov_options = {{"device_type", kDevice}};
      session_options.AppendExecutionProvider_OpenVINO_V2(ov_options);

      Ort::Session session(*ort_env, epctx_model.c_str(), session_options);
      RunAndValidate(session);
    }
  }

  std::filesystem::remove_all(out_dir);
}

TEST_F(OVEPOVIRModelsExportEPContextTests, CompileApiExternalDataUsesCallbacks) {
  const std::filesystem::path out_dir = std::filesystem::path("testdata") / "ovir_epctx_compile_callbacks";
  std::filesystem::remove_all(out_dir);
  std::filesystem::create_directories(out_dir);
  const std::filesystem::path epctx_model = out_dir / "mul_1_ovir_epctx_compile.onnx";
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(out_dir); });

  Ort::SessionOptions session_options;
  std::unordered_map<std::string, std::string> ov_options = {{"device_type", kDevice}};
  session_options.AppendExecutionProvider_OpenVINO_V2(ov_options);

  OpenVINOEpContextCallbackState callback_state;
  Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
  compile_options.SetInputModelPath(kOvirModelPath);
  compile_options.SetOutputModelPath(epctx_model.c_str());
  compile_options.SetEpContextEmbedMode(false);
  compile_options.SetEpContextDataWriteFunc(StoreOpenVINOEpContextData, &callback_state);

  Ort::Status compile_status = Ort::CompileModel(*ort_env, compile_options);
  ASSERT_TRUE(compile_status.IsOK()) << compile_status.GetErrorMessage();
  ASSERT_TRUE(std::filesystem::exists(epctx_model));
  ASSERT_TRUE(callback_state.write_called);
  ASSERT_EQ(callback_state.write_count, 1u);
  ASSERT_FALSE(callback_state.name.empty());
  ASSERT_FALSE(callback_state.payload.empty());
  ASSERT_FALSE(std::filesystem::exists(epctx_model.parent_path() / callback_state.name));

  callback_state.max_data_size = callback_state.payload.size() - 1;
  session_options.SetEpContextDataReadFunc(LoadOpenVINOEpContextData, &callback_state);
  std::string oversized_error;
  try {
    Ort::Session session(*ort_env, epctx_model.c_str(), session_options);
    FAIL() << "Expected application callback allocation-limit rejection";
  } catch (const Ort::Exception& ex) {
    oversized_error = ex.what();
    EXPECT_EQ(ex.GetOrtErrorCode(), ORT_INVALID_ARGUMENT);
  }
  EXPECT_TRUE(callback_state.read_called);
  EXPECT_EQ(callback_state.read_count, 1u);
  EXPECT_EQ(callback_state.allocation_count, 0u);
  EXPECT_THAT(oversized_error,
              testing::HasSubstr("OpenVINO application callback rejected payload exceeding its allocation limit"));
  EXPECT_FALSE(std::filesystem::exists(epctx_model.parent_path() / callback_state.name));

  callback_state.read_called = false;
  callback_state.max_data_size = callback_state.payload.size();
  callback_state.return_empty = true;
  std::string empty_error;
  try {
    Ort::Session session(*ort_env, epctx_model.c_str(), session_options);
    FAIL() << "Expected empty OpenVINO EPContext callback payload rejection";
  } catch (const Ort::Exception& ex) {
    empty_error = ex.what();
    EXPECT_EQ(ex.GetOrtErrorCode(), ORT_INVALID_ARGUMENT);
  }
  EXPECT_TRUE(callback_state.read_called);
  EXPECT_EQ(callback_state.read_count, 2u);
  EXPECT_THAT(empty_error, testing::HasSubstr("OpenVINO EPContext read callback returned an empty payload"));
  EXPECT_FALSE(std::filesystem::exists(epctx_model.parent_path() / callback_state.name));

  callback_state.return_empty = false;
  callback_state.read_called = false;
  callback_state.fail_read = true;
  std::string read_error;
  try {
    Ort::Session session(*ort_env, epctx_model.c_str(), session_options);
    FAIL() << "Expected OpenVINO EPContext read callback failure";
  } catch (const Ort::Exception& ex) {
    read_error = ex.what();
  }
  EXPECT_TRUE(callback_state.read_called);
  EXPECT_EQ(callback_state.read_count, 3u);
  EXPECT_THAT(read_error, testing::HasSubstr("synthetic OpenVINO EPContext read callback failure"));
  EXPECT_FALSE(std::filesystem::exists(epctx_model.parent_path() / callback_state.name));

  callback_state.fail_read = false;
  callback_state.read_called = false;
  Ort::Session session(*ort_env, epctx_model.c_str(), session_options);
  EXPECT_TRUE(callback_state.read_called);
  EXPECT_EQ(callback_state.read_count, 4u);
  EXPECT_EQ(callback_state.allocation_count, 1u);
  RunAndValidate(session);

  ONNX_NAMESPACE::ModelProto model_proto;
  ASSERT_STATUS_OK(Model::Load(epctx_model, model_proto));
  const std::filesystem::path substring_model = out_dir / "native_callback_name.onnx";
  const std::string substring_name = "native_callback_name.xml_native.bin";
  bool updated_context_name = false;
  for (auto& node : *model_proto.mutable_graph()->mutable_node()) {
    if (node.op_type() != "EPContext") {
      continue;
    }
    for (auto& attribute : *node.mutable_attribute()) {
      if (attribute.name() == "ep_cache_context") {
        attribute.set_s(substring_name);
        updated_context_name = true;
      }
    }
  }
  ASSERT_TRUE(updated_context_name);
  {
    std::ofstream model_stream(substring_model, std::ios::binary);
    ASSERT_TRUE(model_stream);
    ASSERT_TRUE(model_proto.SerializeToOstream(&model_stream));
  }

  callback_state.name = substring_name;
  callback_state.read_called = false;
  ASSERT_NO_THROW((Ort::Session(*ort_env, substring_model.c_str(), session_options)));
  EXPECT_TRUE(callback_state.read_called);
  EXPECT_FALSE(std::filesystem::exists(substring_model.parent_path() / substring_name));

  const auto valid_payload = callback_state.payload;
  const auto expect_invalid_payload = [&](const std::vector<char>& payload, const char* error) {
    callback_state.payload = payload;
    callback_state.max_data_size = payload.size();
    try {
      Ort::Session invalid_session(*ort_env, substring_model.c_str(), session_options);
      ADD_FAILURE() << "Expected malformed callback payload rejection";
    } catch (const Ort::Exception& ex) {
      EXPECT_THAT(ex.what(), testing::HasSubstr(error));
      EXPECT_THAT(ex.what(), testing::Not(testing::HasSubstr("bad_alloc")));
    }
  };
  std::array<uint64_t, 5> malformed_header{};
  ASSERT_GE(valid_payload.size(), sizeof(malformed_header));
  std::memcpy(malformed_header.data(), valid_payload.data(), sizeof(malformed_header));
  for (const size_t field : {size_t{3}, size_t{4}}) {
    auto header = malformed_header;
    header[field] = std::numeric_limits<uint64_t>::max();
    auto payload = valid_payload;
    std::memcpy(payload.data(), header.data(), sizeof(header));
    expect_invalid_payload(payload, "Binary data range exceeds stream size");
  }
  expect_invalid_payload(std::vector<char>(valid_payload.begin(), valid_payload.begin() + 1),
                         "Binary data range exceeds stream size");
  for (const auto& [offset, size] : std::array<std::pair<int64_t, int64_t>, 4>{{
           {0, std::numeric_limits<int64_t>::max()},
           {std::numeric_limits<int64_t>::max(), 1},
           {-1, 1},
           {0, -1},
       }}) {
    const nlohmann::json metadata = {
        {"version", "1.0.0"},
        {"blob_metadata_map", {{"blob", {{"data_offset", offset}, {"size", size}}}}}};
    const auto bson = nlohmann::json::to_bson(metadata);
    auto header = malformed_header;
    header[3] = sizeof(header);
    header[4] = bson.size();
    std::vector<char> payload(sizeof(header) + bson.size());
    std::memcpy(payload.data(), header.data(), sizeof(header));
    std::memcpy(payload.data() + sizeof(header), bson.data(), bson.size());
    expect_invalid_payload(payload, offset < 0 || size < 0 ? "non-negative integers"
                                                           : "Binary data range exceeds stream size");
  }
  {
    nlohmann::json metadata = {
        {"version", "1.0.0"},
        {"blob_metadata_map", {
                                  {"first", {{"data_offset", 0}, {"size", 1}}},
                                  {"second", {{"data_offset", 0}, {"size", 1}}},
                              }}};
    const auto payload_size = sizeof(malformed_header) + nlohmann::json::to_bson(metadata).size();
    for (auto& blob : metadata["blob_metadata_map"]) {
      blob["size"] = payload_size;
    }
    const auto bson = nlohmann::json::to_bson(metadata);
    auto header = malformed_header;
    header[3] = sizeof(header);
    header[4] = bson.size();
    std::vector<char> payload(sizeof(header) + bson.size());
    std::memcpy(payload.data(), header.data(), sizeof(header));
    std::memcpy(payload.data() + sizeof(header), bson.data(), bson.size());
    expect_invalid_payload(payload, "Total blob data size exceeds stream size");
  }
  callback_state.payload = valid_payload;

  // Keep the native-format header but supply shared-weight metadata without enabling session sharing.
  std::array<uint64_t, 5> header{};
  ASSERT_GE(callback_state.payload.size(), sizeof(header));
  std::memcpy(header.data(), callback_state.payload.data(), sizeof(header));
  const nlohmann::json metadata = {
      {"version", "1.0.0"},
      {"weights_metadata_map", {{"weight", {{"location", "missing_shared_weights.bin"}, {"data_offset", 0}, {"size", 1}}}}},
      {"blob_metadata_map", nlohmann::json::object()}};
  const auto bson = nlohmann::json::to_bson(metadata);
  header[3] = sizeof(header);
  header[4] = bson.size();
  callback_state.payload.resize(sizeof(header) + bson.size());
  std::memcpy(callback_state.payload.data(), header.data(), sizeof(header));
  std::memcpy(callback_state.payload.data() + sizeof(header), bson.data(), bson.size());
  callback_state.max_data_size = callback_state.payload.size();
  callback_state.read_called = false;
  try {
    Ort::Session shared_weight_session(*ort_env, substring_model.c_str(), session_options);
    FAIL() << "Expected callback-backed external shared weights to be rejected";
  } catch (const Ort::Exception& ex) {
    EXPECT_THAT(ex.what(),
                testing::HasSubstr("OpenVINO callback-backed EPContext does not support external shared weights"));
    EXPECT_THAT(ex.what(), testing::Not(testing::HasSubstr("Failed to open weight file")));
  }
  EXPECT_TRUE(callback_state.read_called);
  EXPECT_FALSE(std::filesystem::exists(out_dir / "missing_shared_weights.bin"));
}

TEST_F(OVEPOVIRModelsExportEPContextTests, ReadCallbackDeduplicatesNamesWithinOneSession) {
  const std::filesystem::path out_dir = std::filesystem::path("testdata") / "ovir_epctx_distinct_callbacks";
  std::filesystem::remove_all(out_dir);
  std::filesystem::create_directories(out_dir);
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(out_dir); });

  ONNX_NAMESPACE::ModelProto source_model;
  ASSERT_STATUS_OK(Model::Load(kOvirModelPath, source_model));
  auto combined_model = source_model;
  auto* combined_graph = combined_model.mutable_graph();
  combined_graph->clear_node();
  combined_graph->clear_input();
  combined_graph->clear_output();
  combined_graph->clear_value_info();
  std::ifstream xml_stream(std::filesystem::path(kOvirModelPath).replace_extension(".xml"));
  ASSERT_TRUE(xml_stream);
  const std::string source_xml{std::istreambuf_iterator<char>(xml_stream), std::istreambuf_iterator<char>()};
  std::array<uint64_t, 5> combined_header{};
  std::vector<char> combined_payload(sizeof(combined_header));
  nlohmann::json combined_metadata = {{"version", "1.0.0"}, {"blob_metadata_map", nlohmann::json::object()}};
  Ort::SessionOptions session_options;
  std::unordered_map<std::string, std::string> ov_options = {{"device_type", kDevice}};
  session_options.AppendExecutionProvider_OpenVINO_V2(ov_options);
  // Rename the OVIR tensor names as well: native imports retain their compiled input/output bindings.
  for (size_t i = 0; i < 3; ++i) {
    auto branch_model = source_model;
    auto* branch_graph = branch_model.mutable_graph();
    const auto prefix = "branch_" + std::to_string(i) + "_";
    auto xml = source_xml;
    for (const auto& name : {"X", "Y"}) {
      const auto old_name = "\"" + std::string(name) + "\"";
      const auto new_name = "\"" + prefix + name + "\"";
      size_t position = 0;
      while ((position = xml.find(old_name, position)) != std::string::npos) {
        xml.replace(position, old_name.size(), new_name);
        position += new_name.size();
      }
    }
    const auto xml_path = out_dir / (prefix + "model.xml");
    std::ofstream renamed_xml(xml_path);
    ASSERT_TRUE(renamed_xml);
    renamed_xml << xml;
    renamed_xml.close();
    std::filesystem::copy_file(std::filesystem::path(kOvirModelPath).replace_extension(".bin"),
                               out_dir / (prefix + "model.bin"));
    for (auto& branch_node : *branch_graph->mutable_node()) {
      auto* node = &branch_node;
      node->set_name(prefix + node->name());
      for (auto& input : *node->mutable_input()) {
        if (!input.empty()) input = prefix + input;
      }
      for (auto& output : *node->mutable_output()) {
        if (!output.empty()) output = prefix + output;
      }
      for (auto& attribute : *node->mutable_attribute()) {
        if (attribute.name() == "ep_cache_context") attribute.set_s(xml_path.filename().string());
      }
    }
    for (auto& input : *branch_graph->mutable_input()) {
      input.set_name(prefix + input.name());
    }
    for (auto& output : *branch_graph->mutable_output()) {
      output.set_name(prefix + output.name());
    }
    const auto source_path = out_dir / (prefix + "model.onnx");
    {
      std::ofstream model_stream(source_path, std::ios::binary);
      ASSERT_TRUE(branch_model.SerializeToOstream(&model_stream));
    }
    const auto native_path = out_dir / (prefix + "native.onnx");
    OpenVINOEpContextCallbackState write_state;
    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetInputModelPath(source_path.c_str());
    compile_options.SetOutputModelPath(native_path.c_str());
    compile_options.SetEpContextEmbedMode(false);
    compile_options.SetEpContextDataWriteFunc(StoreOpenVINOEpContextData, &write_state);
    Ort::Status compile_status = Ort::CompileModel(*ort_env, compile_options);
    ASSERT_TRUE(compile_status.IsOK()) << compile_status.GetErrorMessage();
    ASSERT_EQ(write_state.write_count, 1u);
    const auto& payload = write_state.payload;
    ASSERT_GE(payload.size(), sizeof(combined_header));
    std::array<uint64_t, 5> header{};
    std::memcpy(header.data(), payload.data(), sizeof(header));
    const auto metadata = nlohmann::json::from_bson(payload.begin() + header[3],
                                                    payload.begin() + header[3] + header[4]);
    for (const auto& [name, entry] : metadata.at("blob_metadata_map").items()) {
      const auto offset = entry.at("data_offset").get<size_t>();
      const auto size = entry.at("size").get<size_t>();
      ASSERT_LE(offset, payload.size());
      ASSERT_LE(size, payload.size() - offset);
      combined_metadata["blob_metadata_map"][prefix + name] =
          {{"data_offset", combined_payload.size()}, {"size", size}};
      combined_payload.insert(combined_payload.end(), payload.begin() + offset, payload.begin() + offset + size);
    }
    combined_header = header;
    ONNX_NAMESPACE::ModelProto native_model;
    ASSERT_STATUS_OK(Model::Load(native_path, native_model));
    for (const auto& source_node : native_model.graph().node()) {
      auto* node = combined_graph->add_node();
      *node = source_node;
      node->set_name(prefix + node->name());
      for (auto& attribute : *node->mutable_attribute()) {
        if (attribute.name() == "partition_name") attribute.set_s(prefix + attribute.s());
        if (attribute.name() == "ep_cache_context") attribute.set_s("first_native.bin");
      }
    }
    for (const auto& input : native_model.graph().input()) *combined_graph->add_input() = input;
    for (const auto& output : native_model.graph().output()) *combined_graph->add_output() = output;
  }
  combined_header[3] = combined_payload.size();
  const auto bson = nlohmann::json::to_bson(combined_metadata);
  combined_header[4] = bson.size();
  combined_payload.insert(combined_payload.end(), bson.begin(), bson.end());
  std::memcpy(combined_payload.data(), combined_header.data(), sizeof(combined_header));
  ASSERT_EQ(combined_graph->node_size(), 3);
  const std::string second_name = "second_native.bin";
  bool updated_name = false;
  for (auto& attribute : *combined_graph->mutable_node(2)->mutable_attribute()) {
    if (attribute.name() == "ep_cache_context") {
      attribute.set_s(second_name);
      updated_name = true;
    }
  }
  ASSERT_TRUE(updated_name);
  const auto combined_path = out_dir / "combined_epctx.onnx";
  {
    std::ofstream model_stream(combined_path, std::ios::binary);
    ASSERT_TRUE(combined_model.SerializeToOstream(&model_stream));
  }
  OpenVINOEpContextCallbackState read_state;
  read_state.payloads_by_name.emplace("first_native.bin", combined_payload);
  read_state.payloads_by_name.emplace(second_name, combined_payload);
  session_options.SetEpContextDataReadFunc(LoadOpenVINOEpContextData, &read_state);
  ASSERT_NO_THROW((Ort::Session(*ort_env, combined_path.c_str(), session_options)));
  EXPECT_EQ(read_state.read_count, 2u);
  EXPECT_THAT(read_state.read_names,
              testing::UnorderedElementsAre("first_native.bin", second_name));
}

namespace {

// Compiles a copy of the OVIR mul model whose tensors are prefixed with `prefix` and whose constant is
// scaled by `scale`, using the write callback. Returns the compiled EPContext model.
ONNX_NAMESPACE::ModelProto CompilePrefixedOvirModel(const ORTCHAR_T* ovir_model_path,
                                                    const std::filesystem::path& out_dir,
                                                    const std::string& prefix, float scale,
                                                    Ort::SessionOptions& session_options,
                                                    OpenVINOEpContextCallbackState& write_state) {
  ONNX_NAMESPACE::ModelProto model;
  ORT_THROW_IF_ERROR(Model::Load(ovir_model_path, model));
  const auto xml_source_path = std::filesystem::path(ovir_model_path).replace_extension(".xml");
  std::ifstream xml_stream(xml_source_path);
  ORT_ENFORCE(xml_stream, "Failed to open ", xml_source_path.string());
  std::string xml{std::istreambuf_iterator<char>(xml_stream), std::istreambuf_iterator<char>()};
  // Native imports retain their compiled input/output bindings, so the OVIR tensor names are renamed too.
  for (const auto& name : {"X", "Y"}) {
    const auto old_name = "\"" + std::string(name) + "\"";
    const auto new_name = "\"" + prefix + name + "\"";
    for (size_t position = 0; (position = xml.find(old_name, position)) != std::string::npos;
         position += new_name.size()) {
      xml.replace(position, old_name.size(), new_name);
    }
  }
  const auto xml_path = out_dir / (prefix + "model.xml");
  {
    std::ofstream renamed_xml(xml_path);
    renamed_xml << xml;
  }
  {
    std::ifstream bin_stream(std::filesystem::path(ovir_model_path).replace_extension(".bin"), std::ios::binary);
    std::array<float, 6> weights{};
    bin_stream.read(reinterpret_cast<char*>(weights.data()), sizeof(weights));
    ORT_ENFORCE(bin_stream, "Failed to read OVIR weights");
    for (auto& weight : weights) {
      weight *= scale;
    }
    std::ofstream scaled_bin(out_dir / (prefix + "model.bin"), std::ios::binary);
    scaled_bin.write(reinterpret_cast<const char*>(weights.data()), sizeof(weights));
  }
  for (auto& node : *model.mutable_graph()->mutable_node()) {
    node.set_name(prefix + node.name());
    for (auto& input : *node.mutable_input()) {
      if (!input.empty()) input = prefix + input;
    }
    for (auto& output : *node.mutable_output()) {
      if (!output.empty()) output = prefix + output;
    }
    for (auto& attribute : *node.mutable_attribute()) {
      if (attribute.name() == "ep_cache_context") attribute.set_s(xml_path.filename().string());
    }
  }
  for (auto& input : *model.mutable_graph()->mutable_input()) {
    input.set_name(prefix + input.name());
  }
  for (auto& output : *model.mutable_graph()->mutable_output()) {
    output.set_name(prefix + output.name());
  }
  const auto source_path = out_dir / (prefix + "model.onnx");
  {
    std::ofstream model_stream(source_path, std::ios::binary);
    ORT_ENFORCE(model.SerializeToOstream(&model_stream));
  }

  const auto native_path = out_dir / (prefix + "native.onnx");
  Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
  compile_options.SetInputModelPath(source_path.c_str());
  compile_options.SetOutputModelPath(native_path.c_str());
  compile_options.SetEpContextEmbedMode(false);
  compile_options.SetEpContextDataWriteFunc(StoreOpenVINOEpContextData, &write_state);
  Ort::ThrowOnError(Ort::CompileModel(*ort_env, compile_options));
  ORT_ENFORCE(write_state.write_count == 1u);

  ONNX_NAMESPACE::ModelProto native_model;
  ORT_THROW_IF_ERROR(Model::Load(native_path, native_model));
  return native_model;
}

void SetEpContextNodeAttribute(ONNX_NAMESPACE::NodeProto& node, const std::string& name, const std::string& value) {
  for (auto& attribute : *node.mutable_attribute()) {
    if (attribute.name() == name) {
      attribute.set_s(value);
      return;
    }
  }
  ORT_THROW("EPContext attribute not found: ", name);
}

void AddOnnxOpsetIfMissing(ONNX_NAMESPACE::ModelProto& model) {
  for (const auto& opset : model.opset_import()) {
    if (opset.domain().empty() || opset.domain() == "ai.onnx") {
      return;
    }
  }
  auto* opset = model.add_opset_import();
  opset->set_domain("");
  opset->set_version(17);
}

void SaveModel(const ONNX_NAMESPACE::ModelProto& model, const std::filesystem::path& path) {
  std::ofstream model_stream(path, std::ios::binary);
  ORT_ENFORCE(model_stream && model.SerializeToOstream(&model_stream), "Failed to save ", path.string());
}

// Builds `X -> Relu -> cached EPContext -> ...` from a compiled single-node model. The Relu output feeds the
// cached node, and `add_inputs` names the inputs of a trailing ordinary `Add` that produces graph output Z.
ONNX_NAMESPACE::ModelProto MakeGraphAroundCachedNode(ONNX_NAMESPACE::ModelProto model,
                                                     const std::vector<std::string>& add_inputs) {
  auto* graph = model.mutable_graph();
  ORT_ENFORCE(graph->node_size() == 1 && graph->input_size() == 1 && graph->output_size() == 1);
  const std::string cached_input = graph->input(0).name();
  const std::string cached_output = graph->output(0).name();
  const std::array<int64_t, 2> shape = {3, 2};
  graph->clear_input();
  graph->clear_output();
  AddValueInfo(graph->add_input(), "X", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, shape);
  AddValueInfo(graph->add_value_info(), cached_input, ONNX_NAMESPACE::TensorProto_DataType_FLOAT, shape);
  AddValueInfo(graph->add_value_info(), cached_output, ONNX_NAMESPACE::TensorProto_DataType_FLOAT, shape);
  AddValueInfo(graph->add_output(), "Z", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, shape);
  AddNode(graph, "Relu", "ordinary_relu", {"X"}, cached_input);
  std::vector<std::string> resolved_inputs;
  for (const auto& input : add_inputs) {
    resolved_inputs.push_back(input == "cached_input" ? cached_input : cached_output);
  }
  AddNode(graph, "Add", "ordinary_add", resolved_inputs, "Z");
  AddOnnxOpsetIfMissing(model);
  return model;
}

std::vector<float> RunSingleOutput(Ort::Session& session, const char* input_name, const char* output_name) {
  const std::array<int64_t, 2> input_shape = {3, 2};
  std::vector<float> input_data(6, 2.0f);
  Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtAllocatorType::OrtDeviceAllocator, OrtMemTypeDefault);
  Ort::Value input = Ort::Value::CreateTensor<float>(mem_info, input_data.data(), input_data.size(),
                                                     input_shape.data(), input_shape.size());
  auto outputs = session.Run(Ort::RunOptions{nullptr}, &input_name, &input, 1, &output_name, 1);
  const float* data = outputs[0].GetTensorData<float>();
  return std::vector<float>(data, data + outputs[0].GetTensorTypeAndShapeInfo().GetElementCount());
}

}  // namespace

TEST_F(OVEPOVIRModelsExportEPContextTests, CompileApiWriteCallbackReceivesOnlyItsOwnPartitions) {
  const std::filesystem::path out_dir = std::filesystem::path("testdata") / "ovir_epctx_private_write_state";
  std::filesystem::remove_all(out_dir);
  std::filesystem::create_directories(out_dir);
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(out_dir); });
  // Both compilations target the same output path, so their default context bin paths are identical.
  const std::filesystem::path epctx_model = out_dir / "same_output.onnx";

  Ort::SessionOptions session_options;
  std::unordered_map<std::string, std::string> ov_options = {{"device_type", kDevice}};
  session_options.AppendExecutionProvider_OpenVINO_V2(ov_options);
  // A live OpenVINO session keeps the process-wide context manager alive, so the compilations overlap with it.
  Ort::Session overlapping_session(*ort_env, kOvirModelPath, session_options);

  const auto compile = [&](OpenVINOEpContextCallbackState& state) {
    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetInputModelPath(kOvirModelPath);
    compile_options.SetOutputModelPath(epctx_model.c_str());
    compile_options.SetEpContextEmbedMode(false);
    compile_options.SetEpContextDataWriteFunc(StoreOpenVINOEpContextData, &state);
    Ort::Status status = Ort::CompileModel(*ort_env, compile_options);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
    ASSERT_EQ(state.write_count, 1u);
  };

  OpenVINOEpContextCallbackState first_state;
  ASSERT_NO_FATAL_FAILURE(compile(first_state));
  const auto first_partitions = GetEpContextPartitionNames(epctx_model);
  ASSERT_EQ(first_partitions.size(), 1u);
  EXPECT_THAT(GetOpenVINOContextBlobNames(first_state.payload), testing::ElementsAreArray(first_partitions));

  OpenVINOEpContextCallbackState second_state;
  ASSERT_NO_FATAL_FAILURE(compile(second_state));
  const auto second_partitions = GetEpContextPartitionNames(epctx_model);
  ASSERT_EQ(second_partitions.size(), 1u);
  EXPECT_THAT(GetOpenVINOContextBlobNames(second_state.payload), testing::ElementsAreArray(second_partitions));
  EXPECT_EQ(first_state.name, second_state.name);

  session_options.SetEpContextDataReadFunc(LoadOpenVINOEpContextData, &second_state);
  Ort::Session session(*ort_env, epctx_model.c_str(), session_options);
  EXPECT_EQ(second_state.read_count, 1u);
  RunAndValidate(session);
}

TEST_F(OVEPOVIRModelsExportEPContextTests, ReadCallbackScopesPartitionsByArchive) {
  const std::filesystem::path out_dir = std::filesystem::path("testdata") / "ovir_epctx_archive_scoped_partitions";
  std::filesystem::remove_all(out_dir);
  std::filesystem::create_directories(out_dir);
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(out_dir); });

  Ort::SessionOptions session_options;
  std::unordered_map<std::string, std::string> ov_options = {{"device_type", kDevice}};
  session_options.AppendExecutionProvider_OpenVINO_V2(ov_options);

  // Two distinct archives that each store their partition under the same partition name.
  const std::string partition_name = "same_partition";
  const std::array<std::string, 2> archive_names = {"first_native.bin", "second_native.bin"};
  const std::array<float, 2> scales = {1.0f, 10.0f};
  OpenVINOEpContextCallbackState read_state;
  ONNX_NAMESPACE::ModelProto combined_model;
  for (size_t i = 0; i < archive_names.size(); ++i) {
    OpenVINOEpContextCallbackState write_state;
    auto native_model = CompilePrefixedOvirModel(kOvirModelPath, out_dir, "branch_" + std::to_string(i) + "_",
                                                 scales[i], session_options, write_state);
    ASSERT_EQ(native_model.graph().node_size(), 1);
    if (i == 0) {
      combined_model = native_model;
      combined_model.mutable_graph()->clear_node();
      combined_model.mutable_graph()->clear_input();
      combined_model.mutable_graph()->clear_output();
      combined_model.mutable_graph()->clear_value_info();
    }
    auto* node = combined_model.mutable_graph()->add_node();
    *node = native_model.graph().node(0);
    SetEpContextNodeAttribute(*node, "partition_name", partition_name);
    SetEpContextNodeAttribute(*node, "ep_cache_context", archive_names[i]);
    for (const auto& input : native_model.graph().input()) *combined_model.mutable_graph()->add_input() = input;
    for (const auto& output : native_model.graph().output()) *combined_model.mutable_graph()->add_output() = output;
    read_state.payloads_by_name.emplace(archive_names[i],
                                        RenameOpenVINOContextBlob(write_state.payload, partition_name));
  }
  ASSERT_NE(read_state.payloads_by_name.at(archive_names[0]), read_state.payloads_by_name.at(archive_names[1]));

  const auto combined_path = out_dir / "combined_epctx.onnx";
  {
    std::ofstream model_stream(combined_path, std::ios::binary);
    ASSERT_TRUE(combined_model.SerializeToOstream(&model_stream));
  }
  session_options.SetEpContextDataReadFunc(LoadOpenVINOEpContextData, &read_state);
  Ort::Session session(*ort_env, combined_path.c_str(), session_options);
  EXPECT_THAT(read_state.read_names, testing::UnorderedElementsAreArray(archive_names));
  RunAndValidateScaled(session, {"branch_0_X", "branch_1_X"}, {"branch_0_Y", "branch_1_Y"},
                       {scales[0], scales[1]});
}

TEST_F(OVEPOVIRModelsExportEPContextTests, ReadCallbackImportsCachedNodeInMixedGraph) {
  const std::filesystem::path out_dir = std::filesystem::path("testdata") / "ovir_epctx_mixed_graph";
  std::filesystem::remove_all(out_dir);
  std::filesystem::create_directories(out_dir);
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(out_dir); });

  Ort::SessionOptions session_options;
  std::unordered_map<std::string, std::string> ov_options = {{"device_type", kDevice}};
  session_options.AppendExecutionProvider_OpenVINO_V2(ov_options);

  OpenVINOEpContextCallbackState callback_state;
  auto model = CompilePrefixedOvirModel(kOvirModelPath, out_dir, "cached_", 1.0f, session_options, callback_state);
  ASSERT_EQ(model.graph().node_size(), 1);
  ASSERT_EQ(model.graph().output_size(), 1);

  // Append an ordinary ONNX node after the cached partition: Z = Y + Y.
  auto* graph = model.mutable_graph();
  const std::string cached_output = graph->output(0).name();
  auto* add = graph->add_node();
  add->set_op_type("Add");
  add->set_name("ordinary_add");
  add->add_input(cached_output);
  add->add_input(cached_output);
  add->add_output("Z");
  auto output_info = graph->output(0);
  output_info.set_name("Z");
  *graph->add_value_info() = graph->output(0);
  graph->clear_output();
  *graph->add_output() = output_info;
  bool has_onnx_opset = false;
  for (const auto& opset : model.opset_import()) {
    has_onnx_opset |= opset.domain().empty() || opset.domain() == "ai.onnx";
  }
  if (!has_onnx_opset) {
    auto* opset = model.add_opset_import();
    opset->set_domain("");
    opset->set_version(17);
  }

  const auto mixed_path = out_dir / "mixed_epctx.onnx";
  {
    std::ofstream model_stream(mixed_path, std::ios::binary);
    ASSERT_TRUE(model.SerializeToOstream(&model_stream));
  }
  session_options.SetEpContextDataReadFunc(LoadOpenVINOEpContextData, &callback_state);
  Ort::Session session(*ort_env, mixed_path.c_str(), session_options);
  EXPECT_EQ(callback_state.read_count, 1u);
  RunAndValidateScaled(session, {"cached_X"}, {"Z"}, {2.0f});
}

TEST_F(OVEPOVIRModelsExportEPContextTests, EmbeddedBinaryContextIsNotTreatedAsPath) {
  const std::filesystem::path out_dir = std::filesystem::path("testdata") / "ovir_epctx_embedded_binary";
  std::filesystem::remove_all(out_dir);
  std::filesystem::create_directories(out_dir);
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(out_dir); });
  const std::filesystem::path epctx_model = out_dir / "mul_1_ovir_epctx_embedded.onnx";

  Ort::SessionOptions session_options;
  std::unordered_map<std::string, std::string> ov_options = {{"device_type", kDevice}};
  session_options.AppendExecutionProvider_OpenVINO_V2(ov_options);
  {
    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetInputModelPath(kOvirModelPath);
    compile_options.SetOutputModelPath(epctx_model.c_str());
    compile_options.SetEpContextEmbedMode(true);
    Ort::Status status = Ort::CompileModel(*ort_env, compile_options);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  }

  // The embedded context is binary data. Converting it to a filesystem path fails when the process code page
  // is UTF-8 on Windows, so it must never be interpreted as a filename.
  ONNX_NAMESPACE::ModelProto model_proto;
  ASSERT_STATUS_OK(Model::Load(epctx_model, model_proto));
  bool found_embedded_context = false;
  for (const auto& node : model_proto.graph().node()) {
    for (const auto& attr : node.attribute()) {
      if (node.op_type() == "EPContext" && attr.name() == "ep_cache_context" && !attr.s().empty()) {
        found_embedded_context = true;
        EXPECT_FALSE(IsValidUtf8(attr.s()));
      }
    }
  }
  ASSERT_TRUE(found_embedded_context);

  Ort::Session session(*ort_env, epctx_model.c_str(), session_options);
  RunAndValidate(session);
}

// Partition boundaries around a cached node: Relu feeds the cached node, and an ordinary Add consumes its output.
// With CPU fallback disabled every ordinary node must stay on OpenVINO in its own partition.
class OVEPCachedNodeBoundaryTests : public OVEPOVIRModelsExportEPContextTests {
 protected:
  std::vector<float> RunAroundCachedNode(const std::string& test_name, const std::vector<std::string>& add_inputs) {
    const std::filesystem::path out_dir = std::filesystem::path("testdata") / test_name;
    std::filesystem::remove_all(out_dir);
    std::filesystem::create_directories(out_dir);
    auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(out_dir); });

    Ort::SessionOptions session_options;
    std::unordered_map<std::string, std::string> ov_options = {{"device_type", kDevice}};
    session_options.AppendExecutionProvider_OpenVINO_V2(ov_options);
    OpenVINOEpContextCallbackState callback_state;
    auto model = MakeGraphAroundCachedNode(
        CompilePrefixedOvirModel(kOvirModelPath, out_dir, "cached_", 1.0f, session_options, callback_state),
        add_inputs);
    const auto model_path = out_dir / "boundary_epctx.onnx";
    SaveModel(model, model_path);

    session_options.SetEpContextDataReadFunc(LoadOpenVINOEpContextData, &callback_state);
    session_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
    Ort::Session session(*ort_env, model_path.c_str(), session_options);
    EXPECT_EQ(callback_state.read_count, 1u);
    return RunSingleOutput(session, "X", "Z");
  }
};

TEST_F(OVEPCachedNodeBoundaryTests, ProducerSharedWithCachedNodeIsNotMergedAcrossIt) {
  // Z = Relu(X) + cached(Relu(X)); merging Relu with Add would form a cycle through the cached node.
  EXPECT_THAT(RunAroundCachedNode("ovir_epctx_boundary_shared_producer", {"cached_input", "cached_output"}),
              ::testing::ElementsAre(4.f, 6.f, 8.f, 10.f, 12.f, 14.f));
}

TEST_F(OVEPCachedNodeBoundaryTests, SingletonSplitByCachedNodeStaysOnOpenVINO) {
  // Z = cached(Relu(X)) * 2; Relu has no direct edge to Add and is isolated only by the cached node.
  EXPECT_THAT(RunAroundCachedNode("ovir_epctx_boundary_singleton", {"cached_output", "cached_output"}),
              ::testing::ElementsAre(4.f, 8.f, 12.f, 16.f, 20.f, 24.f));
}

TEST_F(OVEPOVIRModelsExportEPContextTests, WriteCallbackRejectsNativeEpContextInput) {
  const std::filesystem::path out_dir = std::filesystem::path("testdata") / "ovir_epctx_reject_native_recompile";
  std::filesystem::remove_all(out_dir);
  std::filesystem::create_directories(out_dir);
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(out_dir); });

  Ort::SessionOptions session_options;
  std::unordered_map<std::string, std::string> ov_options = {{"device_type", kDevice}};
  session_options.AppendExecutionProvider_OpenVINO_V2(ov_options);
  OpenVINOEpContextCallbackState read_state;
  auto model = MakeGraphAroundCachedNode(
      CompilePrefixedOvirModel(kOvirModelPath, out_dir, "cached_", 1.0f, session_options, read_state),
      {"cached_output", "cached_output"});
  const auto mixed_path = out_dir / "mixed_epctx.onnx";
  SaveModel(model, mixed_path);
  read_state.read_count = 0;

  // The mixed model's output would have to reference both the imported archive and a new one.
  session_options.SetEpContextDataReadFunc(LoadOpenVINOEpContextData, &read_state);
  OpenVINOEpContextCallbackState write_state;
  const auto output_path = out_dir / "recompiled.onnx";
  Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
  compile_options.SetInputModelPath(mixed_path.c_str());
  compile_options.SetOutputModelPath(output_path.c_str());
  compile_options.SetEpContextEmbedMode(false);
  compile_options.SetEpContextDataWriteFunc(StoreOpenVINOEpContextData, &write_state);
  Ort::Status status = Ort::CompileModel(*ort_env, compile_options);
  ASSERT_FALSE(status.IsOK());
  EXPECT_EQ(status.GetErrorCode(), ORT_NOT_IMPLEMENTED);
  EXPECT_THAT(status.GetErrorMessage(), testing::HasSubstr("already contains native OpenVINO EPContext nodes"));
  EXPECT_EQ(read_state.read_count, 0u);
  EXPECT_EQ(write_state.write_count, 0u);
  EXPECT_FALSE(std::filesystem::exists(output_path));
}

// Scan is not claimed by OpenVINO, so its body and the main graph are compiled in separate Compile calls of the
// same session.
TEST_F(OVEPOVIRModelsExportEPContextTests, WriteCallbackKeepsExportStateAcrossCompileCalls) {
  const std::filesystem::path out_dir = std::filesystem::path("testdata") / "ovir_epctx_multi_compile";
  std::filesystem::remove_all(out_dir);
  std::filesystem::create_directories(out_dir);
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(out_dir); });

  const std::array<int64_t, 2> shape = {3, 2};
  const std::array<int64_t, 1> row_shape = {2};
  ONNX_NAMESPACE::ModelProto model;
  model.set_ir_version(ONNX_NAMESPACE::IR_VERSION);
  auto* opset = model.add_opset_import();
  opset->set_domain("");
  opset->set_version(17);
  auto* graph = model.mutable_graph();
  graph->set_name("multi_compile");
  AddValueInfo(graph->add_input(), "X", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, shape);
  AddValueInfo(graph->add_output(), "Y", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, shape);
  auto* weights = graph->add_initializer();
  weights->set_name("W");
  weights->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  for (int64_t d : shape) weights->add_dims(d);
  for (float v : {1.f, 2.f, 3.f, 4.f, 5.f, 6.f}) weights->add_float_data(v);
  AddNode(graph, "Mul", "main_mul", {"X", "W"}, "M");

  auto* scan = AddNode(graph, "Scan", "scan", {"M"}, "Y");
  auto* num_scan_inputs = scan->add_attribute();
  num_scan_inputs->set_name("num_scan_inputs");
  num_scan_inputs->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_INT);
  num_scan_inputs->set_i(1);
  auto* body_attr = scan->add_attribute();
  body_attr->set_name("body");
  body_attr->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_GRAPH);
  auto* body = body_attr->mutable_g();
  body->set_name("scan_body");
  AddValueInfo(body->add_input(), "row", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, row_shape);
  AddValueInfo(body->add_output(), "scaled_row", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, row_shape);
  auto* scale_node = AddNode(body, "Constant", "body_scale", {}, "S");
  auto* scale_value = scale_node->add_attribute();
  scale_value->set_name("value");
  scale_value->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_TENSOR);
  auto* scale = scale_value->mutable_t();
  scale->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  scale->add_dims(2);
  scale->add_float_data(3.f);
  scale->add_float_data(3.f);
  AddNode(body, "Mul", "body_mul", {"row", "S"}, "scaled_row");
  const auto source_path = out_dir / "multi_compile.onnx";
  SaveModel(model, source_path);

  Ort::SessionOptions session_options;
  std::unordered_map<std::string, std::string> ov_options = {{"device_type", kDevice}};
  session_options.AppendExecutionProvider_OpenVINO_V2(ov_options);
  {
    Ort::Session source_session(*ort_env, source_path.c_str(), session_options);
    EXPECT_THAT(RunSingleOutput(source_session, "X", "Y"),
                ::testing::ElementsAre(6.f, 12.f, 18.f, 24.f, 30.f, 36.f));
  }
  OpenVINOEpContextCallbackState callback_state;
  const auto epctx_model = out_dir / "multi_compile_epctx.onnx";
  Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
  compile_options.SetInputModelPath(source_path.c_str());
  compile_options.SetOutputModelPath(epctx_model.c_str());
  compile_options.SetEpContextEmbedMode(false);
  compile_options.SetEpContextDataWriteFunc(StoreOpenVINOEpContextData, &callback_state);
  Ort::Status status = Ort::CompileModel(*ort_env, compile_options);
  // ORT cannot yet serialize an EPContext model whose control-flow body contains a fused node, so only the
  // provider's export state is checked here.
  EXPECT_THAT(status.GetErrorMessage(), testing::Not(testing::HasSubstr("OpenVINO")));

  // One write per Compile call. The export state is private to this session and kept across its Compile calls,
  // so the second write holds the first call's partition plus the second call's.
  ASSERT_EQ(callback_state.write_count, 2u);
  ASSERT_EQ(callback_state.written_payloads.size(), 2u);
  const auto first_blobs = GetOpenVINOContextBlobNames(callback_state.written_payloads[0]);
  const auto second_blobs = GetOpenVINOContextBlobNames(callback_state.written_payloads[1]);
  ASSERT_EQ(first_blobs.size(), 1u);
  EXPECT_EQ(second_blobs.size(), 2u);
  EXPECT_THAT(second_blobs, testing::Contains(first_blobs[0]));
}

TEST_F(OVEPOVIRModelsExportEPContextTests, CompileApiWriteCallbackErrorDoesNotFallbackToDisk) {
  const std::filesystem::path out_dir = std::filesystem::path("testdata") / "ovir_epctx_callback_error";
  std::filesystem::remove_all(out_dir);
  std::filesystem::create_directories(out_dir);
  const std::filesystem::path epctx_model = out_dir / "mul_1_ovir_epctx_error.onnx";
  auto cleanup = gsl::finally([&]() { std::filesystem::remove_all(out_dir); });

  Ort::SessionOptions session_options;
  std::unordered_map<std::string, std::string> ov_options = {{"device_type", kDevice}};
  session_options.AppendExecutionProvider_OpenVINO_V2(ov_options);

  OpenVINOEpContextCallbackState callback_state;
  callback_state.fail_write = true;
  Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
  compile_options.SetInputModelPath(kOvirModelPath);
  compile_options.SetOutputModelPath(epctx_model.c_str());
  compile_options.SetEpContextEmbedMode(false);
  compile_options.SetEpContextDataWriteFunc(StoreOpenVINOEpContextData, &callback_state);

  Ort::Status status = Ort::CompileModel(*ort_env, compile_options);
  EXPECT_FALSE(status.IsOK());
  EXPECT_EQ(status.GetErrorCode(), ORT_FAIL);
  EXPECT_THAT(status.GetErrorMessage(),
              testing::HasSubstr("synthetic OpenVINO EPContext write callback failure"));
  EXPECT_TRUE(callback_state.write_called);
  if (!callback_state.name.empty()) {
    EXPECT_FALSE(std::filesystem::exists(epctx_model.parent_path() / callback_state.name));
  }
}

TEST_F(OVEPOVIRModelsExportEPContextTests, EpContextCallbacksRejectSharedContexts) {
  OpenVINOEpContextCallbackState callback_state;

  {
    Ort::SessionOptions session_options;
    session_options.SetEpContextDataReadFunc(LoadOpenVINOEpContextData, &callback_state);
    session_options.AddConfigEntry(kOrtSessionOptionShareEpContexts, "1");
    std::unordered_map<std::string, std::string> ov_options = {{"device_type", kDevice}};
    session_options.AppendExecutionProvider_OpenVINO_V2(ov_options);

    std::string error;
    try {
      Ort::Session session(*ort_env, kOvirModelPath, session_options);
      FAIL() << "Expected OpenVINO shared-context read callback rejection";
    } catch (const Ort::Exception& ex) {
      error = ex.what();
    }
    EXPECT_THAT(error,
                testing::HasSubstr("OpenVINO shared EP contexts do not support EPContext data callbacks"));
  }

  {
    const std::filesystem::path output_model =
        std::filesystem::path("testdata") / "openvino_shared_context_callback_rejection.onnx";
    std::filesystem::remove(output_model);
    auto cleanup = gsl::finally([&]() { std::filesystem::remove(output_model); });

    Ort::SessionOptions session_options;
    session_options.AddConfigEntry(kOrtSessionOptionShareEpContexts, "1");
    std::unordered_map<std::string, std::string> ov_options = {{"device_type", kDevice}};
    session_options.AppendExecutionProvider_OpenVINO_V2(ov_options);

    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetInputModelPath(kOvirModelPath);
    compile_options.SetOutputModelPath(output_model.c_str());
    compile_options.SetEpContextDataWriteFunc(StoreOpenVINOEpContextData, &callback_state);

    Ort::Status status = Ort::CompileModel(*ort_env, compile_options);
    EXPECT_FALSE(status.IsOK());
    EXPECT_THAT(status.GetErrorMessage(),
                testing::HasSubstr("OpenVINO shared EP contexts do not support EPContext data callbacks"));
    EXPECT_FALSE(std::filesystem::exists(output_model));
  }
}

INSTANTIATE_TEST_SUITE_P(
    OVEP_Tests,
    OVEPOVIRModelsExportEPContextTests,
    ::testing::Bool(),
    [](const ::testing::TestParamInfo<OVEPOVIRModelsExportEPContextTests::ParamType>& info) {
      return std::string("embed_") + (info.param ? "on" : "off");
    });

// Regression test for the float16 branch of FillOutputsWithConstantData
// (backend_utils.cc), which used to call FillOutputHelper<float> and so wrote
// 4-byte floats into a 2-byte-per-element f16 output tensor, corrupting the
// values and overrunning the buffer by 2x.
//
// That path (OVEP filling a constant graph output) only runs when all of:
//   - device is "AUTO:CPU": a plain "CPU" device takes OVEP's unified-compile
//     fast path and never reaches CreateOVModel, where the folding lives;
//   - the graph is not wholly supported, so partitioning runs the folding pass
//     (RandomUniformLike is the unsupported op that forces this);
//   - the constant branch C = Add(A, B) shares a cluster with a runtime input,
//     so it isn't dropped as an all-initializer cluster (via Y = Add(X, C));
//   - ORT optimizations are off, so OpenVINO (not ORT) folds Add(A, B).
// C is then emitted as an f16 Constant output filled by the code under test.
// Only C is asserted on; Y and Z exist only to shape the partition.
TEST(OVEPConstantOutputTests, FillsFloat16ConstantOutput) {
  const std::vector<int64_t> shape = {3, 2};
  const std::vector<float> a_f = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  const std::vector<float> b_f = {10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f};

  std::vector<float> expected;
  for (size_t i = 0; i < a_f.size(); ++i) {
    expected.push_back(a_f[i] + b_f[i]);
  }

  ONNX_NAMESPACE::ModelProto model;
  model.set_ir_version(ONNX_NAMESPACE::IR_VERSION);
  auto* opset = model.add_opset_import();
  opset->set_domain("");
  opset->set_version(13);

  auto* graph = model.mutable_graph();
  graph->set_name("const_f16_add");

  AddFloat16Initializer(graph, "A", shape, a_f);
  AddFloat16Initializer(graph, "B", shape, b_f);

  // Runtime input; only exists so the constant branch shares a cluster with a
  // non-initializer input. Its values do not affect C.
  AddValueInfo(graph->add_input(), "X", ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, shape);

  // Constant branch: OpenVINO folds Add(A, B) into the f16 Constant output C.
  AddNode(graph, "Add", "add_const", {"A", "B"}, "C");
  // Pulls C into a cluster that has a runtime input (X), so it isn't dropped.
  AddNode(graph, "Add", "add_runtime", {"X", "C"}, "Y");
  // Unsupported by OVEP -> forces partitioning so the folding pass runs.
  AddUnsupportedSink(graph, "X");

  AddValueInfo(graph->add_output(), "C", ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, shape);
  AddValueInfo(graph->add_output(), "Y", ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, shape);
  AddValueInfo(graph->add_output(), "Z", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, shape);

  std::string model_data;
  model.SerializeToString(&model_data);

  size_t count_c = 0;
  std::vector<float> actual = RunConstantOutput(model_data, "X", shape, "C", count_c);
  EXPECT_EQ(count_c, expected.size());
  EXPECT_THAT(actual, ::testing::ElementsAreArray(expected));
}

// Two same-shape constant outputs "D" and "D/x" whose names collide under
// '/'-truncation. Before the fix, "D/x"'s constant landed in "D"'s slot, so "D"
// returned Mul(A, B) instead of Add(A, B).
TEST(OVEPConstantOutputTests, RoutesConstantToCorrectOutputOnNameCollision) {
  const std::vector<int64_t> shape = {3};
  const std::vector<float> a = {1.0f, 2.0f, 3.0f};
  const std::vector<float> b = {10.0f, 20.0f, 30.0f};
  const std::vector<float> expected_d = {11.0f, 22.0f, 33.0f};   // Add(A, B)
  const std::vector<float> expected_dx = {10.0f, 40.0f, 90.0f};  // Mul(A, B)

  ONNX_NAMESPACE::ModelProto model;
  model.set_ir_version(ONNX_NAMESPACE::IR_VERSION);
  auto* opset = model.add_opset_import();
  opset->set_domain("");
  opset->set_version(13);

  auto* graph = model.mutable_graph();
  graph->set_name("const_name_collision");

  AddFloat16Initializer(graph, "A", shape, a);
  AddFloat16Initializer(graph, "B", shape, b);
  AddValueInfo(graph->add_input(), "X", ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, shape);

  // Two constants whose output names collide once truncated at the first '/'.
  AddNode(graph, "Add", "add_const", {"A", "B"}, "D");
  AddNode(graph, "Mul", "mul_const", {"A", "B"}, "D/x");
  // Pull both constants into a cluster that has a runtime input (X) so they are
  // not dropped as an all-initializer cluster.
  AddNode(graph, "Add", "add_runtime_d", {"X", "D"}, "XD");
  AddNode(graph, "Add", "add_runtime_dx", {"XD", "D/x"}, "Y");
  AddUnsupportedSink(graph, "X");

  AddValueInfo(graph->add_output(), "D", ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, shape);
  AddValueInfo(graph->add_output(), "D/x", ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, shape);
  AddValueInfo(graph->add_output(), "Y", ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, shape);
  AddValueInfo(graph->add_output(), "Z", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, shape);

  std::string model_data;
  model.SerializeToString(&model_data);

  size_t count_d = 0;
  std::vector<float> actual_d = RunConstantOutput(model_data, "X", shape, "D", count_d);
  EXPECT_EQ(count_d, expected_d.size());
  // This is the assertion that fails before the fix: output "D" carries the
  // "D/x" (Mul) constant instead of its own (Add) constant.
  EXPECT_THAT(actual_d, ::testing::ElementsAreArray(expected_d));

  size_t count_dx = 0;
  std::vector<float> actual_dx = RunConstantOutput(model_data, "X", shape, "D/x", count_dx);
  EXPECT_EQ(count_dx, expected_dx.size());
  EXPECT_THAT(actual_dx, ::testing::ElementsAreArray(expected_dx));
}

// Same name collision but with DIFFERENT shapes ("D" is [1], "D/x" is [8]).
// Before the fix, the 8-element "D/x" constant was routed to the 1-element "D"
// slot; with a pre-bound fixed-size buffer that is a heap overrun, caught by
// ASan. With the fix, "D" keeps its own [1] value. The FillOutputHelper size
// check is the in-EP backstop for any residual mis-route, turning an overrun
// into a thrown error.
TEST(OVEPConstantOutputTests, KeepsConstantOutputShapeOnNameCollision) {
  const std::vector<int64_t> small_shape = {1};
  const std::vector<int64_t> large_shape = {8};
  const std::vector<float> a1 = {1.0f};
  const std::vector<float> b1 = {10.0f};
  const std::vector<float> expected_d = {11.0f};  // Add(A1, B1)

  const std::vector<float> a8 = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
  const std::vector<float> b8 = {10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f, 70.0f, 80.0f};
  std::vector<float> expected_dx;  // Mul(A8, B8)
  for (size_t i = 0; i < a8.size(); ++i) {
    expected_dx.push_back(a8[i] * b8[i]);
  }

  ONNX_NAMESPACE::ModelProto model;
  model.set_ir_version(ONNX_NAMESPACE::IR_VERSION);
  auto* opset = model.add_opset_import();
  opset->set_domain("");
  opset->set_version(13);

  auto* graph = model.mutable_graph();
  graph->set_name("const_name_collision_mismatched");

  AddFloat16Initializer(graph, "A1", small_shape, a1);
  AddFloat16Initializer(graph, "B1", small_shape, b1);
  AddFloat16Initializer(graph, "A8", large_shape, a8);
  AddFloat16Initializer(graph, "B8", large_shape, b8);
  AddValueInfo(graph->add_input(), "X8", ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, large_shape);

  // Small [1] constant named "D"; large [8] constant named "D/x".
  AddNode(graph, "Add", "add_const", {"A1", "B1"}, "D");
  AddNode(graph, "Mul", "mul_const", {"A8", "B8"}, "D/x");
  // Keep both constants in a cluster that has the runtime input X8. "D" is
  // broadcast-added to X8 only to anchor it to the runtime cluster; its own
  // output value is unaffected.
  AddNode(graph, "Add", "add_runtime_dx", {"X8", "D/x"}, "Y8");
  AddNode(graph, "Add", "add_runtime_d", {"Y8", "D"}, "Y");
  AddUnsupportedSink(graph, "X8");

  AddValueInfo(graph->add_output(), "D", ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, small_shape);
  AddValueInfo(graph->add_output(), "D/x", ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, large_shape);
  AddValueInfo(graph->add_output(), "Y", ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, large_shape);
  AddValueInfo(graph->add_output(), "Z", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, large_shape);

  std::string model_data;
  model.SerializeToString(&model_data);

  size_t count_d = 0;
  std::vector<float> actual_d = RunConstantOutput(model_data, "X8", large_shape, "D", count_d);
  // Before the fix, output "D" is overrun / reshaped by the [8] "D/x" constant.
  EXPECT_EQ(count_d, expected_d.size());
  EXPECT_THAT(actual_d, ::testing::ElementsAreArray(expected_d));

  size_t count_dx = 0;
  std::vector<float> actual_dx = RunConstantOutput(model_data, "X8", large_shape, "D/x", count_dx);
  EXPECT_EQ(count_dx, expected_dx.size());
  EXPECT_THAT(actual_dx, ::testing::ElementsAreArray(expected_dx));
}

namespace {

struct OvBinHeader {
  uint64_t magic;
  uint64_t version;
  uint64_t header_size;
  uint64_t bson_start_offset;
  uint64_t bson_size;
};

// Patches a generated OVEP .bin sidecar's BSON header to attach a shared weight
// metadata entry for `tensor_name` pointing to `weight_location`.
void PatchSharedWeightLocationInBin(const std::filesystem::path& bin_path,
                                    const std::string& tensor_name,
                                    const std::string& weight_location,
                                    uint64_t data_offset,
                                    uint64_t byte_size) {
  std::fstream fs(bin_path, std::ios::in | std::ios::out | std::ios::binary);
  ASSERT_TRUE(fs.is_open()) << "Failed to open bin sidecar: " << bin_path;

  OvBinHeader header{};
  fs.read(reinterpret_cast<char*>(&header), sizeof(header));
  ASSERT_TRUE(fs.good()) << "Failed to read OVEP bin header.";

  fs.seekg(static_cast<std::streamoff>(header.bson_start_offset));
  std::vector<uint8_t> bson_data(static_cast<size_t>(header.bson_size));
  fs.read(reinterpret_cast<char*>(bson_data.data()), static_cast<std::streamsize>(bson_data.size()));
  ASSERT_TRUE(fs.good()) << "Failed to read BSON metadata.";

  nlohmann::json j = nlohmann::json::from_bson(bson_data);
  j["weights_metadata_map"][tensor_name] = {
      {"location", weight_location},
      {"data_offset", static_cast<int64_t>(data_offset)},
      {"size", static_cast<int64_t>(byte_size)},
  };

  std::vector<uint8_t> updated_bson = nlohmann::json::to_bson(j);
  uint64_t min_blob_offset = UINT64_MAX;
  for (const auto& [_, blob_entry] : j["blob_metadata_map"].items()) {
    min_blob_offset = std::min(min_blob_offset, blob_entry["data_offset"].get<uint64_t>());
  }
  ASSERT_LE(header.bson_start_offset + updated_bson.size(), min_blob_offset)
      << "Updated BSON metadata exceeds pre-blob alignment padding.";

  header.bson_size = updated_bson.size();
  fs.seekp(static_cast<std::streamoff>(header.bson_start_offset));
  fs.write(reinterpret_cast<const char*>(updated_bson.data()),
           static_cast<std::streamsize>(updated_bson.size()));
  fs.seekp(0);
  fs.write(reinterpret_cast<const char*>(&header), sizeof(header));
  ASSERT_TRUE(fs.good()) << "Failed to write updated OVEP bin header/BSON.";
}

// Exports a tiny Add(X, W) -> Y model as a non-embedded OpenVINO EPContext model
// into `model_dir / "model_ctx.onnx"` with its sibling `.bin` sidecar.
void ExportAddModelAsEpContext(const std::filesystem::path& model_dir,
                               std::filesystem::path& out_ctx_model,
                               std::filesystem::path& out_bin_path) {
  std::filesystem::create_directories(model_dir);

  ONNX_NAMESPACE::ModelProto model;
  model.set_ir_version(ONNX_NAMESPACE::IR_VERSION);
  auto* opset = model.add_opset_import();
  opset->set_domain("");
  opset->set_version(13);

  auto* graph = model.mutable_graph();
  graph->set_name("shared_weights_path_test");
  const std::array<int64_t, 1> shape = {4};
  AddValueInfo(graph->add_input(), "X", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, shape);
  AddValueInfo(graph->add_input(), "W", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, shape);
  AddNode(graph, "Add", "add_xw", {"X", "W"}, "Y");
  AddValueInfo(graph->add_output(), "Y", ONNX_NAMESPACE::TensorProto_DataType_FLOAT, shape);

  const std::filesystem::path src_model = model_dir / "src.onnx";
  {
    std::ofstream ofs(src_model, std::ios::binary);
    ASSERT_TRUE(ofs.is_open());
    ASSERT_TRUE(model.SerializeToOstream(&ofs));
  }

  out_ctx_model = model_dir / "model_ctx.onnx";
  Ort::SessionOptions export_opts;
  export_opts.AddConfigEntry(kOrtSessionOptionEpContextEnable, "1");
  export_opts.AddConfigEntry(kOrtSessionOptionEpContextFilePath, out_ctx_model.string().c_str());
  export_opts.AddConfigEntry(kOrtSessionOptionEpContextEmbedMode, "0");
  export_opts.AddConfigEntry(kOrtSessionOptionShareEpContexts, "1");
  std::unordered_map<std::string, std::string> ov_options = {{"device_type", "CPU"}};
  export_opts.AppendExecutionProvider_OpenVINO_V2(ov_options);

  Ort::Session export_session(*ort_env, src_model.c_str(), export_opts);
  ASSERT_TRUE(std::filesystem::exists(out_ctx_model));

  // Locate the generated sibling .bin sidecar.
  out_bin_path.clear();
  for (const auto& entry : std::filesystem::directory_iterator(model_dir)) {
    if (entry.path().extension() == ".bin") {
      out_bin_path = entry.path();
      break;
    }
  }
  ASSERT_FALSE(out_bin_path.empty()) << "Expected a generated .bin sidecar in " << model_dir;
}

}  // namespace

class OVEPSharedWeightsPathTests : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!IsIntelCPU()) {
      GTEST_SKIP() << "OVEP embed_mode=0 CPU round-trip is only validated on Intel CPUs; skipping on non-Intel silicon.";
    }
  }

  void TearDown() override {
    if (!base_dir_.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(base_dir_, ec);
    }
  }

  std::filesystem::path InitTestDir(const std::string& name) {
    base_dir_ = std::filesystem::path("testdata") / name;
    std::error_code ec;
    std::filesystem::remove_all(base_dir_, ec);
    const std::filesystem::path model_dir = base_dir_ / "model_subdir";
    std::filesystem::create_directories(model_dir);
    return model_dir;
  }

  std::filesystem::path base_dir_;
};

TEST_F(OVEPSharedWeightsPathTests, RejectsSharedWeightsPathTraversal) {
  const std::filesystem::path model_dir = InitTestDir("ovep_shared_weights_traversal");

  // Create a file outside model_dir that a traversal path would reach if unvalidated.
  const std::filesystem::path outside_file = base_dir_ / "outside_weights.bin";
  {
    const std::array<float, 4> sentinel = {1.f, 2.f, 3.f, 4.f};
    std::ofstream ofs(outside_file, std::ios::binary);
    ASSERT_TRUE(ofs.is_open());
    ofs.write(reinterpret_cast<const char*>(sentinel.data()), sizeof(sentinel));
  }

  std::filesystem::path ctx_model;
  std::filesystem::path bin_path;
  ASSERT_NO_FATAL_FAILURE(ExportAddModelAsEpContext(model_dir, ctx_model, bin_path));
  ASSERT_NO_FATAL_FAILURE(PatchSharedWeightLocationInBin(bin_path, "W", "../outside_weights.bin", 0, 4 * sizeof(float)));

  Ort::SessionOptions load_opts;
  load_opts.AddConfigEntry(kOrtSessionOptionShareEpContexts, "1");
  std::unordered_map<std::string, std::string> ov_options = {{"device_type", "CPU"}};
  load_opts.AppendExecutionProvider_OpenVINO_V2(ov_options);

  bool threw = false;
  std::string error_message;
  try {
    Ort::Session session(*ort_env, ctx_model.c_str(), load_opts);
  } catch (const Ort::Exception& ex) {
    threw = true;
    error_message = ex.what();
  }

  ASSERT_TRUE(threw) << "Expected shared-weights path traversal to be rejected.";
  EXPECT_THAT(error_message, ::testing::HasSubstr("escapes model directory"))
      << "Unexpected error message: " << error_message;
}

TEST_F(OVEPSharedWeightsPathTests, RejectsAbsoluteSharedWeightsPath) {
  const std::filesystem::path model_dir = InitTestDir("ovep_shared_weights_abs");

  const std::filesystem::path outside_file = std::filesystem::absolute(base_dir_ / "outside_weights.bin");
  {
    const std::array<float, 4> sentinel = {1.f, 2.f, 3.f, 4.f};
    std::ofstream ofs(outside_file, std::ios::binary);
    ASSERT_TRUE(ofs.is_open());
    ofs.write(reinterpret_cast<const char*>(sentinel.data()), sizeof(sentinel));
  }

  std::filesystem::path ctx_model;
  std::filesystem::path bin_path;
  ASSERT_NO_FATAL_FAILURE(ExportAddModelAsEpContext(model_dir, ctx_model, bin_path));
  ASSERT_NO_FATAL_FAILURE(PatchSharedWeightLocationInBin(bin_path, "W", outside_file.string(), 0, 4 * sizeof(float)));

  Ort::SessionOptions load_opts;
  load_opts.AddConfigEntry(kOrtSessionOptionShareEpContexts, "1");
  std::unordered_map<std::string, std::string> ov_options = {{"device_type", "CPU"}};
  load_opts.AppendExecutionProvider_OpenVINO_V2(ov_options);

  bool threw = false;
  std::string error_message;
  try {
    Ort::Session session(*ort_env, ctx_model.c_str(), load_opts);
  } catch (const Ort::Exception& ex) {
    threw = true;
    error_message = ex.what();
  }

  ASSERT_TRUE(threw) << "Expected absolute shared-weights path to be rejected.";
  EXPECT_THAT(error_message, ::testing::AnyOf(::testing::HasSubstr("relative path"),
                                              ::testing::HasSubstr("Absolute path not allowed")))
      << "Unexpected error message: " << error_message;
}

TEST_F(OVEPSharedWeightsPathTests, LoadsValidRelativeSharedWeightsPath) {
  const std::filesystem::path model_dir = InitTestDir("ovep_shared_weights_valid");

  std::filesystem::path ctx_model;
  std::filesystem::path bin_path;
  ASSERT_NO_FATAL_FAILURE(ExportAddModelAsEpContext(model_dir, ctx_model, bin_path));

  const std::filesystem::path weights_file = model_dir / "weights.bin";
  {
    const std::array<float, 4> weights = {10.f, 20.f, 30.f, 40.f};
    std::ofstream ofs(weights_file, std::ios::binary);
    ASSERT_TRUE(ofs.is_open());
    ofs.write(reinterpret_cast<const char*>(weights.data()), sizeof(weights));
  }

  ASSERT_NO_FATAL_FAILURE(PatchSharedWeightLocationInBin(bin_path, "W", "weights.bin", 0, 4 * sizeof(float)));

  Ort::SessionOptions load_opts;
  load_opts.AddConfigEntry(kOrtSessionOptionShareEpContexts, "1");
  std::unordered_map<std::string, std::string> ov_options = {{"device_type", "CPU"}};
  load_opts.AppendExecutionProvider_OpenVINO_V2(ov_options);

  EXPECT_NO_THROW({
    Ort::Session session(*ort_env, ctx_model.c_str(), load_opts);
  });
}

}  // namespace test
}  // namespace onnxruntime
