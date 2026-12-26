// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <future>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
// #include <absl/base/config.h>
#include <gsl/gsl>
#include <gtest/gtest.h>

#include "core/graph/constants.h"
#include "core/graph/onnx_protobuf.h"
#include "core/session/onnxruntime_cxx_api.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "core/session/onnxruntime_ep_device_ep_metadata_keys.h"
#include "nlohmann/json.hpp"

#include "test/autoep/ep_context_data_callbacks.h"
#include "test/autoep/test_autoep_utils.h"
#include "test/autoep/library/ep_context_data_utils.h"
#include "test/autoep/library/example_plugin_ep/ep_test_hooks.h"
#include "test/shared_lib/utils.h"
#include "test/util/include/api_asserts.h"
#include "test/util/include/asserts.h"

extern std::unique_ptr<Ort::Env> ort_env;

namespace onnxruntime {
namespace test {

namespace {

enum class CacheReadMode { Normal,
                           Error,
                           PartialError,
                           Empty,
                           Oversized,
                           WrongSize };

struct EpCacheState {
  std::mutex mutex;
  std::unordered_map<std::string, std::vector<char>> entries;
  CacheReadMode mode = CacheReadMode::Normal;
  bool fail_write = false;
  bool oversized_rejected = false;
  size_t reads = 0;
  size_t writes = 0;
};

OrtStatus* ORT_API_CALL ReadEpCache(void* state, const char* key, OrtAllocator* allocator,
                                    void** buffer, size_t* size) {
  *buffer = nullptr;
  *size = 0;
  try {
    auto& cache = *static_cast<EpCacheState*>(state);
    std::lock_guard<std::mutex> lock(cache.mutex);
    ++cache.reads;
    if (cache.mode == CacheReadMode::Error) {
      return Ort::GetApi().CreateStatus(ORT_FAIL, "cache read failed");
    }
    if (cache.mode == CacheReadMode::PartialError) {
      OrtStatus* status = Ort::GetApi().AllocatorAlloc(allocator, 8, buffer);
      if (status) return status;
      *size = 8;
      return Ort::GetApi().CreateStatus(ORT_FAIL, "cache read failed after allocation");
    }
    if (cache.mode == CacheReadMode::Oversized) {
      OrtStatus* status = Ort::GetApi().AllocatorAlloc(allocator, 4097, buffer);
      cache.oversized_rejected = status != nullptr || *buffer == nullptr;
      *size = 4097;
      return status;
    }
    if (cache.mode == CacheReadMode::Empty || cache.mode == CacheReadMode::WrongSize) {
      OrtStatus* status = Ort::GetApi().AllocatorAlloc(allocator, 1, buffer);
      if (status) return status;
      *size = cache.mode == CacheReadMode::Empty ? 0 : 4096;
      return nullptr;
    }
    auto entry = cache.entries.find(key);
    if (entry == cache.entries.end()) return nullptr;
    *size = entry->second.size();
    OrtStatus* status = Ort::GetApi().AllocatorAlloc(allocator, *size, buffer);
    if (status) return status;
    if (!*buffer) return Ort::GetApi().CreateStatus(ORT_FAIL, "cache allocation rejected");
    std::copy(entry->second.begin(), entry->second.end(), static_cast<char*>(*buffer));
    return nullptr;
  } catch (...) {
    return Ort::GetApi().CreateStatus(ORT_FAIL, "cache read exception");
  }
}

OrtStatus* ORT_API_CALL WriteEpCache(void* state, const char* key, const void* buffer, size_t size) {
  try {
    auto& cache = *static_cast<EpCacheState*>(state);
    std::lock_guard<std::mutex> lock(cache.mutex);
    ++cache.writes;
    if (cache.fail_write) return Ort::GetApi().CreateStatus(ORT_FAIL, "cache write failed");
    const char* begin = static_cast<const char*>(buffer);
    cache.entries[key] = std::vector<char>(begin, begin + size);
    return nullptr;
  } catch (...) {
    return Ort::GetApi().CreateStatus(ORT_FAIL, "cache write exception");
  }
}

Ort::SessionOptions CacheOptions(Ort::ConstEpDevice device, EpCacheState* state,
                                 OrtReadNamedBufferFunc read = ReadEpCache,
                                 OrtWriteNamedBufferFunc write = WriteEpCache) {
  Ort::SessionOptions options;
  options.SetEpCacheDataFuncs(read, write, state);
  options.AppendExecutionProvider_V2(*ort_env, {device}, std::unordered_map<std::string, std::string>{});
  return options;
}

void SetEpContextDataReadFunc(Ort::SessionOptions& session_options, OrtReadNamedBufferFunc read_func, void* state) {
  ASSERT_NO_THROW(session_options.SetEpContextDataReadFunc(read_func, state));
}

void SetEpContextDataWriteFunc(Ort::ModelCompilationOptions& compile_options, OrtWriteNamedBufferFunc write_func,
                               void* state) {
  ASSERT_NO_THROW(compile_options.SetEpContextDataWriteFunc(write_func, state));
}

void LoadModelProtoFromFile(const ORTCHAR_T* model_file, ONNX_NAMESPACE::ModelProto& model_proto) {
  std::ifstream model_stream{std::basic_string<ORTCHAR_T>{model_file}, std::ios::binary};
  ASSERT_TRUE(model_stream.is_open());
  ASSERT_TRUE(model_proto.ParseFromIstream(&model_stream));
}

std::optional<std::string> GetModelMetadataValue(const ONNX_NAMESPACE::ModelProto& model_proto,
                                                 std::string_view key) {
  for (const auto& entry : model_proto.metadata_props()) {
    if (entry.key() == key) {
      return entry.value();
    }
  }

  return std::nullopt;
}

std::vector<const ONNX_NAMESPACE::NodeProto*> GetEpContextNodes(const ONNX_NAMESPACE::ModelProto& model_proto) {
  std::vector<const ONNX_NAMESPACE::NodeProto*> ep_context_nodes;

  for (const auto& node : model_proto.graph().node()) {
    if (node.domain() == kMSDomain && node.op_type() == "EPContext") {
      ep_context_nodes.push_back(&node);
    }
  }

  return ep_context_nodes;
}

const ONNX_NAMESPACE::AttributeProto* GetNodeAttribute(const ONNX_NAMESPACE::NodeProto& node,
                                                       std::string_view attribute_name) {
  for (const auto& attribute : node.attribute()) {
    if (attribute.name() == attribute_name) {
      return &attribute;
    }
  }

  return nullptr;
}

void RunMulModelWithPluginEp(const ORTCHAR_T* model_path, const Ort::SessionOptions& session_options) {
  Ort::Session session(*ort_env, model_path, session_options);

  // Create input
  Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
  std::vector<int64_t> shape = {3, 2};
  std::vector<float> input0_data(6, 2.0f);
  std::vector<Ort::Value> ort_inputs;
  std::vector<const char*> ort_input_names;

  ort_inputs.emplace_back(Ort::Value::CreateTensor<float>(
      memory_info, input0_data.data(), input0_data.size(), shape.data(), shape.size()));
  ort_input_names.push_back("X");

  // Run session and get outputs
  std::array<const char*, 1> output_names{"Y"};
  std::vector<Ort::Value> ort_outputs = session.Run(Ort::RunOptions{nullptr}, ort_input_names.data(), ort_inputs.data(),
                                                    ort_inputs.size(), output_names.data(), output_names.size());

  // Check expected output values
  Ort::Value& ort_output = ort_outputs[0];
  const float* output_data = ort_output.GetTensorData<float>();
  gsl::span<const float> output_span(output_data, 6);
  EXPECT_THAT(output_span, ::testing::ElementsAre(2, 4, 6, 8, 10, 12));
}

void RunMulModelWithPluginEp(const Ort::SessionOptions& session_options) {
  RunMulModelWithPluginEp(ORT_TSTR("testdata/mul_1.onnx"), session_options);
}

void RunCustomMulModelWithPluginEp(const Ort::SessionOptions& session_options) {
  Ort::Session session(*ort_env, ORT_TSTR("testdata/custom_mul.onnx"), session_options);

  // Create two inputs with same values
  Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
  std::vector<int64_t> shape = {3, 2};
  std::vector<float> input0_data{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  std::vector<Ort::Value> ort_inputs;
  std::vector<const char*> ort_input_names;

  ort_inputs.emplace_back(Ort::Value::CreateTensor<float>(
      memory_info, input0_data.data(), input0_data.size(), shape.data(), shape.size()));
  ort_inputs.emplace_back(Ort::Value::CreateTensor<float>(
      memory_info, input0_data.data(), input0_data.size(), shape.data(), shape.size()));
  ort_input_names.push_back("X");
  ort_input_names.push_back("W");

  // Run session and get outputs
  std::array<const char*, 1> output_names{"Y"};
  std::vector<Ort::Value> ort_outputs = session.Run(Ort::RunOptions{nullptr}, ort_input_names.data(), ort_inputs.data(),
                                                    ort_inputs.size(), output_names.data(), output_names.size());

  // Check expected output values
  Ort::Value& ort_output = ort_outputs[0];
  const float* output_data = ort_output.GetTensorData<float>();
  gsl::span<const float> output_span(output_data, 6);
  EXPECT_THAT(output_span, ::testing::ElementsAre(1, 4, 9, 16, 25, 36));
}

void RunSqueezeMulReluModel(const Ort::SessionOptions& session_options) {
  Ort::Session session(*ort_env, ORT_TSTR("testdata/squeeze_mul_relu.onnx"), session_options);

  // Create inputs
  Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
  std::array<int64_t, 3> a_shape = {3, 1, 2};
  std::array<int64_t, 2> b_shape = {3, 2};

  std::array<float, 6> a_data = {1.f, -2.f, 3.f, 4.f, -5.f, 6.f};
  std::array<float, 6> b_data = {2.f, 3.f, 4.f, -5.f, 6.f, 7.f};

  std::vector<Ort::Value> ort_inputs{};
  ort_inputs.emplace_back(
      Ort::Value::CreateTensor<float>(memory_info, a_data.data(), a_data.size(), a_shape.data(), a_shape.size()));
  ort_inputs.emplace_back(
      Ort::Value::CreateTensor<float>(memory_info, b_data.data(), b_data.size(), b_shape.data(), b_shape.size()));

  std::array ort_input_names{"A", "B"};

  // Run session and get outputs
  std::array output_names{"C"};
  std::vector<Ort::Value> ort_outputs = session.Run(Ort::RunOptions{nullptr}, ort_input_names.data(), ort_inputs.data(),
                                                    ort_inputs.size(), output_names.data(), output_names.size());

  // Check expected output values
  Ort::Value& ort_output = ort_outputs[0];
  const float* output_data = ort_output.GetTensorData<float>();
  gsl::span<const float> output_span(output_data, 6);
  EXPECT_THAT(output_span, ::testing::ElementsAre(4, 0, 24, 0, 0, 84));
}

void RunSubMulSubModel(const Ort::SessionOptions& session_options) {
  // This model has Sub -> Mul -> Sub: (A - B) * B - A
  // The example plugin EP supports all ops.
  Ort::Session session(*ort_env, ORT_TSTR("testdata/sub_mul_sub.onnx"), session_options);

  // Create inputs
  Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
  std::vector<int64_t> shape = {3, 2};

  std::vector<float> a_data{1, 2, 3, 4, 5, 6};
  std::vector<float> b_data{2, 3, 4, 5, 6, 7};

  std::vector<Ort::Value> ort_inputs{};
  ort_inputs.emplace_back(
      Ort::Value::CreateTensor<float>(memory_info, a_data.data(), a_data.size(), shape.data(), shape.size()));
  ort_inputs.emplace_back(
      Ort::Value::CreateTensor<float>(memory_info, b_data.data(), b_data.size(), shape.data(), shape.size()));

  std::array ort_input_names{"A", "B"};

  // Run session and get outputs
  std::array output_names{"C"};
  std::vector<Ort::Value> ort_outputs = session.Run(Ort::RunOptions{nullptr}, ort_input_names.data(), ort_inputs.data(),
                                                    ort_inputs.size(), output_names.data(), output_names.size());

  // Check expected output values
  Ort::Value& ort_output = ort_outputs[0];
  const float* output_data = ort_output.GetTensorData<float>();
  gsl::span<const float> output_span(output_data, 6);
  EXPECT_THAT(output_span, ::testing::ElementsAre(-3, -5, -7, -9, -11, -13));
}

void RunIfMulModel(const Ort::SessionOptions& session_options, bool if_condition) {
  // Model graph does the following computation:
  // if (A) { C = B * 2.0; }
  // else { C = B * 3; }
  Ort::Session session(*ort_env, ORT_TSTR("testdata/if_mul.onnx"), session_options);

  // Create inputs
  Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
  std::array<int64_t, 1> a_shape = {1};
  std::array<int64_t, 2> b_shape = {3, 2};

  std::array<bool, 1> a_data = {if_condition};
  std::array<float, 6> b_data = {2.f, 3.f, 4.f, -5.f, 6.f, 7.f};

  std::vector<Ort::Value> ort_inputs{};
  ort_inputs.emplace_back(
      Ort::Value::CreateTensor<bool>(memory_info, a_data.data(), a_data.size(), a_shape.data(), a_shape.size()));
  ort_inputs.emplace_back(
      Ort::Value::CreateTensor<float>(memory_info, b_data.data(), b_data.size(), b_shape.data(), b_shape.size()));

  std::array ort_input_names{"A", "B"};

  // Run session and get outputs
  std::array output_names{"C"};
  std::vector<Ort::Value> ort_outputs = session.Run(Ort::RunOptions{nullptr}, ort_input_names.data(), ort_inputs.data(),
                                                    ort_inputs.size(), output_names.data(), output_names.size());

  // Check expected output values
  Ort::Value& ort_output = ort_outputs[0];
  const float* output_data = ort_output.GetTensorData<float>();
  gsl::span<const float> output_span(output_data, 6);

  if (if_condition) {
    // Expect that model multiplies input B elements by 2.0.
    EXPECT_THAT(output_span, ::testing::ElementsAre(4.f, 6.f, 8.f, -10.f, 12.f, 14.f));
  } else {
    // Expect that model multiplies input B elements by 3.0.
    EXPECT_THAT(output_span, ::testing::ElementsAre(6.f, 9.f, 12.f, -15.f, 18.f, 21.f));
  }
}

void RunLoopSubOneModel(const Ort::SessionOptions& session_options) {
  // Model graph does the following computation:
  // x = A
  // for (int i = 0; i < MAX_ITERS; i++) {
  //   y = x - 1.0;
  //   user_val = x - 1.0;
  //   x = y;
  // }
  // C = x;
  // D = user_val (will be concatenated result of each iteration)
  Ort::Session session(*ort_env, ORT_TSTR("testdata/loop_sub_one.onnx"), session_options);

  // Create inputs
  Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
  std::array<int64_t, 1> max_iters_shape = {1};
  std::array<int64_t, 1> a_shape = {1};

  std::array<int64_t, 1> max_iters_data = {3};
  std::array<float, 1> a_data = {10.0f};

  std::vector<Ort::Value> ort_inputs{};
  ort_inputs.emplace_back(
      Ort::Value::CreateTensor<int64_t>(memory_info, max_iters_data.data(), max_iters_data.size(),
                                        max_iters_shape.data(), max_iters_shape.size()));
  ort_inputs.emplace_back(
      Ort::Value::CreateTensor<float>(memory_info, a_data.data(), a_data.size(), a_shape.data(), a_shape.size()));

  std::array ort_input_names{"MAX_ITERS", "A"};

  // Run session and get outputs
  std::array output_names{"C", "D"};
  std::vector<Ort::Value> ort_outputs = session.Run(Ort::RunOptions{nullptr}, ort_input_names.data(), ort_inputs.data(),
                                                    ort_inputs.size(), output_names.data(), output_names.size());

  // Check expected output values
  // Expect that input elems are all subtracted by 3 (1 each iteration).
  gsl::span<const float> output_c_span(ort_outputs[0].GetTensorData<float>(), 1);
  EXPECT_THAT(output_c_span, ::testing::ElementsAre(7.f));

  gsl::span<const float> output_d_span(ort_outputs[1].GetTensorData<float>(), 3);
  EXPECT_THAT(output_d_span, ::testing::ElementsAre(9.f, 8.f, 7.f));
}

void RunScanMulModel(const Ort::SessionOptions& session_options) {
  Ort::Session session(*ort_env, ORT_TSTR("testdata/scan_mul.onnx"), session_options);

  // Create inputs
  Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
  std::array<int64_t, 2> x_shape = {3, 3};
  std::array<float, 9> x_data = {1.f, 2.f, 3.f, 10.f, 20.f, 30.f, 100.f, 200.f, 300.f};

  std::vector<Ort::Value> ort_inputs{};
  ort_inputs.emplace_back(
      Ort::Value::CreateTensor<float>(memory_info, x_data.data(), x_data.size(), x_shape.data(), x_shape.size()));

  std::array ort_input_names{"X"};

  // Run session and get outputs
  std::array output_names{"Y"};
  std::vector<Ort::Value> ort_outputs = session.Run(Ort::RunOptions{nullptr}, ort_input_names.data(), ort_inputs.data(),
                                                    ort_inputs.size(), output_names.data(), output_names.size());

  // Check expected output values
  gsl::span<const float> output_span(ort_outputs[0].GetTensorData<float>(), 9);
  EXPECT_THAT(output_span, ::testing::ElementsAre(2.f, 4.f, 6.f, 20.f, 40.f, 60.f, 200.f, 400.f, 600.f));
}

using CheckEpNodeAssignmentFunc = std::function<void(const Ort::Session& session)>;

void RunAddMulAddModel(const Ort::SessionOptions& session_options,
                       CheckEpNodeAssignmentFunc check_ep_node_assignment_func = {}) {
  // This model has Add -> Mul -> Add. The example plugin EP supports Mul but not Add.
  Ort::Session session(*ort_env, ORT_TSTR("testdata/add_mul_add.onnx"), session_options);

  if (check_ep_node_assignment_func) {
    ASSERT_NO_FATAL_FAILURE(check_ep_node_assignment_func(session));
  }

  // Create inputs
  Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
  std::vector<int64_t> shape = {3, 2};

  std::vector<float> a_data{1, 2, 3, 4, 5, 6};
  std::vector<float> b_data{2, 3, 4, 5, 6, 7};

  std::vector<Ort::Value> ort_inputs{};
  ort_inputs.emplace_back(
      Ort::Value::CreateTensor<float>(memory_info, a_data.data(), a_data.size(), shape.data(), shape.size()));
  ort_inputs.emplace_back(
      Ort::Value::CreateTensor<float>(memory_info, b_data.data(), b_data.size(), shape.data(), shape.size()));

  std::array ort_input_names{"A", "B"};

  // Run session and get outputs
  std::array output_names{"C"};
  std::vector<Ort::Value> ort_outputs = session.Run(Ort::RunOptions{nullptr}, ort_input_names.data(), ort_inputs.data(),
                                                    ort_inputs.size(), output_names.data(), output_names.size());

  // Check expected output values
  Ort::Value& ort_output = ort_outputs[0];
  const float* output_data = ort_output.GetTensorData<float>();
  gsl::span<const float> output_span(output_data, 6);
  EXPECT_THAT(output_span, ::testing::ElementsAre(7, 17, 31, 49, 71, 97));
}

void RunMulModelWithPluginEpUsingIOBinding(const Ort::SessionOptions& session_options) {
  Ort::Session session(*ort_env, ORT_TSTR("testdata/mul_1.onnx"), session_options);

  // Create input
  Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
  std::vector<int64_t> shape = {3, 2};
  std::vector<float> input0_data(6, 2.0f);
  std::vector<Ort::Value> ort_inputs;

  ort_inputs.emplace_back(Ort::Value::CreateTensor<float>(
      memory_info, input0_data.data(), input0_data.size(), shape.data(), shape.size()));

  Ort::IoBinding io_binding(session);
  io_binding.BindInput("X", ort_inputs[0]);
  io_binding.BindOutput("Y", memory_info);

  Ort::RunOptions run_options;

  // Run session and get outputs
  session.Run(run_options, io_binding);
  io_binding.SynchronizeOutputs();
  std::vector<Ort::Value> ort_outputs = io_binding.GetOutputValues();

  // Check expected output values
  Ort::Value& ort_output = ort_outputs[0];
  const float* output_data = ort_output.GetTensorData<float>();
  gsl::span<const float> output_span(output_data, 6);
  EXPECT_THAT(output_span, ::testing::ElementsAre(2, 4, 6, 8, 10, 12));
}

enum class PreallocatedOutputBinding { kRunFetches,
                                       kIoBinding };

// Runs mul_1.onnx with a caller-allocated output buffer, supplied either directly to Run() or via
// IoBinding. Both paths must land the result in `output_data` itself, not a copy.
void RunMulModelWithPluginEpUsingPreallocatedOutput(const Ort::SessionOptions& session_options,
                                                    PreallocatedOutputBinding binding) {
  Ort::Session session(*ort_env, ORT_TSTR("testdata/mul_1.onnx"), session_options);

  Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
  const auto output_memory_info = session.GetEpDeviceForOutputs().at(0).GetMemoryInfo(OrtDeviceMemoryType_DEFAULT);
  std::vector<int64_t> shape = {3, 2};
  std::vector<float> input0_data(6, 2.0f);
  std::vector<float> output_data(6, -1.0f);
  Ort::Value input = Ort::Value::CreateTensor<float>(
      memory_info, input0_data.data(), input0_data.size(), shape.data(), shape.size());
  Ort::Value output = Ort::Value::CreateTensor<float>(
      output_memory_info, output_data.data(), output_data.size(), shape.data(), shape.size());

  if (binding == PreallocatedOutputBinding::kRunFetches) {
    const char* input_names[] = {"X"};
    const char* output_names[] = {"Y"};
    session.Run(Ort::RunOptions{nullptr}, input_names, &input, 1, output_names, &output, 1);
  } else {
    Ort::IoBinding io_binding(session);
    io_binding.BindInput("X", input);
    io_binding.BindOutput("Y", output);
    session.Run(Ort::RunOptions{nullptr}, io_binding);
  }

  // The EP wrote through the caller's buffer rather than into an ORT-allocated one.
  EXPECT_EQ(output.GetTensorMutableData<float>(), output_data.data());
  EXPECT_THAT(output_data, ::testing::ElementsAre(2, 4, 6, 8, 10, 12));
}

// Builds a minimal ONNX model bytes with a single FP16 HardSigmoid node.
// Graph: X[1,4 float16] -> HardSigmoid -> Y[1,4 float16]
// HardSigmoid is used because it has NO MLFloat16 CPU kernel on any build config,
// ensuring the node remains unassigned during partitioning and exercises the
// InsertCastTransformer callback path.
std::string BuildFp16HardSigmoidModelBytes() {
  ONNX_NAMESPACE::ModelProto model;
  model.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  auto* opset = model.add_opset_import();
  opset->set_domain("");
  opset->set_version(14);

  ONNX_NAMESPACE::GraphProto* graph = model.mutable_graph();
  graph->set_name("fp16_hardsigmoid");

  auto add_fp16_value_info = [](ONNX_NAMESPACE::GraphProto* g, bool is_input,
                                const std::string& name) {
    auto* v = is_input ? g->add_input() : g->add_output();
    v->set_name(name);
    auto* t = v->mutable_type()->mutable_tensor_type();
    t->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);
    t->mutable_shape()->add_dim()->set_dim_value(1);
    t->mutable_shape()->add_dim()->set_dim_value(4);
  };

  add_fp16_value_info(graph, /*is_input=*/true, "X");
  add_fp16_value_info(graph, /*is_input=*/false, "Y");

  auto* node = graph->add_node();
  node->set_name("hardsigmoid_0");
  node->set_op_type("HardSigmoid");
  node->set_domain("");
  node->add_input("X");
  node->add_output("Y");

  std::string bytes;
  EXPECT_TRUE(model.SerializeToString(&bytes)) << "Failed to serialize FP16 HardSigmoid ONNX model";
  return bytes;
}

// Builds a minimal ONNX model with zero graph inputs: two float initializers fed into a single Mul node.
// Graph: A[3,2 float] * B[3,2 float] -> Y[3,2 float]
// Used to test EPContext generation for models with no external inputs.
std::string BuildZeroInputMulModelBytes() {
  ONNX_NAMESPACE::ModelProto model;
  model.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  auto* opset = model.add_opset_import();
  opset->set_domain("");
  opset->set_version(18);

  ONNX_NAMESPACE::GraphProto* graph = model.mutable_graph();
  graph->set_name("zero_input_mul");

  // No graph inputs.

  // Graph output: Y [3, 2] float
  auto* output = graph->add_output();
  output->set_name("Y");
  auto* out_type = output->mutable_type()->mutable_tensor_type();
  out_type->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  out_type->mutable_shape()->add_dim()->set_dim_value(3);
  out_type->mutable_shape()->add_dim()->set_dim_value(2);

  // Initializer A: [3, 2] float, values = {1, 2, 3, 4, 5, 6}
  auto* init_a = graph->add_initializer();
  init_a->set_name("A");
  init_a->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  init_a->add_dims(3);
  init_a->add_dims(2);
  for (float v : {1.f, 2.f, 3.f, 4.f, 5.f, 6.f}) {
    init_a->add_float_data(v);
  }

  // Initializer B: [3, 2] float, values = {2, 3, 4, 5, 6, 7}
  auto* init_b = graph->add_initializer();
  init_b->set_name("B");
  init_b->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  init_b->add_dims(3);
  init_b->add_dims(2);
  for (float v : {2.f, 3.f, 4.f, 5.f, 6.f, 7.f}) {
    init_b->add_float_data(v);
  }

  // Mul node: Y = A * B
  auto* node = graph->add_node();
  node->set_name("mul_0");
  node->set_op_type("Mul");
  node->set_domain("");
  node->add_input("A");
  node->add_input("B");
  node->add_output("Y");

  std::string bytes;
  EXPECT_TRUE(model.SerializeToString(&bytes)) << "Failed to serialize zero-input Mul ONNX model";
  return bytes;
}

}  // namespace

// Creates a session with the example plugin EP and runs a model with a single Mul node.
// Uses AppendExecutionProvider_V2 to append the example plugin EP to the session.
TEST(OrtEpLibrary, PluginEp_AppendV2_MulInference) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  // Create session with example plugin EP
  Ort::SessionOptions session_options;
  std::unordered_map<std::string, std::string> ep_options;
  session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

  RunMulModelWithPluginEp(session_options);
}

TEST(OrtEpLibrary, PluginEp_NullSessionAllocatorUsesDefaultCpuAllocator) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  Ort::SessionOptions session_options;
  session_options.AddConfigEntry("ep.example.use_default_cpu_allocator", "1");
  std::unordered_map<std::string, std::string> ep_options;
  session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

  RunMulModelWithPluginEp(session_options);
}

// Registers the example EP, appends it to session options, and loads its test hooks.
static void SetUpPreallocatedOutputTest(RegisteredEpDeviceUniquePtr& example_ep,
                                        Ort::SessionOptions& session_options,
                                        Utils::LoadExampleEpHooksPtr& example_ep_hooks) {
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  std::unordered_map<std::string, std::string> ep_options;
  session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

  ASSERT_NO_FATAL_FAILURE(Utils::LoadExampleEpHooks(Utils::example_ep_info, example_ep_hooks));
  ASSERT_NE(example_ep_hooks->reset_preallocated_output_query, nullptr);
  ASSERT_NE(example_ep_hooks->get_preallocated_output_query_result, nullptr);
  ASSERT_NE(example_ep_hooks->get_preallocated_output_bad_index_rejected, nullptr);
  example_ep_hooks->reset_preallocated_output_query();
}

TEST(OrtEpLibrary, PluginEp_KernelContextPreallocatedOutput_Run) {
  RegisteredEpDeviceUniquePtr example_ep;
  Ort::SessionOptions session_options;
  Utils::LoadExampleEpHooksPtr example_ep_hooks;
  ASSERT_NO_FATAL_FAILURE(SetUpPreallocatedOutputTest(example_ep, session_options, example_ep_hooks));

  ASSERT_NO_FATAL_FAILURE(
      RunMulModelWithPluginEpUsingPreallocatedOutput(session_options, PreallocatedOutputBinding::kRunFetches));
  ASSERT_EQ(example_ep_hooks->get_preallocated_output_query_result(), 1);
  // Out-of-range output index rejected without disturbing the out parameter.
  ASSERT_EQ(example_ep_hooks->get_preallocated_output_bad_index_rejected(), 1);
}

TEST(OrtEpLibrary, PluginEp_KernelContextPreallocatedOutput_IoBinding) {
  RegisteredEpDeviceUniquePtr example_ep;
  Ort::SessionOptions session_options;
  Utils::LoadExampleEpHooksPtr example_ep_hooks;
  ASSERT_NO_FATAL_FAILURE(SetUpPreallocatedOutputTest(example_ep, session_options, example_ep_hooks));

  ASSERT_NO_FATAL_FAILURE(
      RunMulModelWithPluginEpUsingPreallocatedOutput(session_options, PreallocatedOutputBinding::kIoBinding));
  ASSERT_EQ(example_ep_hooks->get_preallocated_output_query_result(), 1);
  ASSERT_EQ(example_ep_hooks->get_preallocated_output_bad_index_rejected(), 1);
}

TEST(OrtEpLibrary, PluginEp_KernelContextPreallocatedOutput_NotPreallocated) {
  RegisteredEpDeviceUniquePtr example_ep;
  Ort::SessionOptions session_options;
  Utils::LoadExampleEpHooksPtr example_ep_hooks;
  ASSERT_NO_FATAL_FAILURE(SetUpPreallocatedOutputTest(example_ep, session_options, example_ep_hooks));

  ASSERT_NO_FATAL_FAILURE(RunMulModelWithPluginEp(session_options));
  ASSERT_EQ(example_ep_hooks->get_preallocated_output_query_result(), 0);

  example_ep_hooks->reset_preallocated_output_query();
  ASSERT_NO_FATAL_FAILURE(RunMulModelWithPluginEpUsingIOBinding(session_options));
  ASSERT_EQ(example_ep_hooks->get_preallocated_output_query_result(), 0);
}

// Creates a session with the example plugin EP and runs a model with a single Mul node.
// Uses the PREFER_CPU policy to append the example plugin EP to the session.
TEST(OrtEpLibrary, PluginEp_PreferCpu_MulInference) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));

  {
    // PREFER_CPU pick our example EP over ORT CPU EP. TODO: Actually assert this.
    Ort::SessionOptions session_options;
    session_options.SetEpSelectionPolicy(OrtExecutionProviderDevicePolicy_PREFER_CPU);
    RunMulModelWithPluginEp(session_options);
  }
}

TEST(OrtEpLibrary, PluginEp_AppendV2_PartiallySupportedModelInference) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  // Create session with example plugin EP
  Ort::SessionOptions session_options;
  std::unordered_map<std::string, std::string> ep_options;

  // Create session that enables recording of EP-graph assignment info
  session_options.AddConfigEntry(kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1");
  session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

  // Function that checks the ep graph/node assignment (Mul on plugin EP, others on CPU EP).
  // Model has 3 subgraphs (in no particular order):
  // - Subgraph 1: Add assigned to CPU EP.
  // - Subgraph 2: Mul assigned to plugin EP.
  // - Subgraph 3: Add assigned to CPU EP.
  auto check_ep_node_assignment = [](const Ort::Session& session) -> void {
    std::vector<Ort::ConstEpAssignedSubgraph> ep_subgraphs = session.GetEpGraphAssignmentInfo();
    ASSERT_EQ(ep_subgraphs.size(), 3);

    for (Ort::ConstEpAssignedSubgraph ep_subgraph : ep_subgraphs) {
      std::string ep_name = ep_subgraph.GetEpName();
      ASSERT_TRUE(ep_name == Utils::example_ep_info.ep_name || ep_name == kCpuExecutionProvider);

      const std::vector<Ort::ConstEpAssignedNode> ep_nodes = ep_subgraph.GetNodes();

      ASSERT_GE(ep_nodes.size(), 1);  // All of these subgraphs just have one node.
      std::string domain = ep_nodes[0].GetDomain();
      std::string op_type = ep_nodes[0].GetOperatorType();
      std::string node_name = ep_nodes[0].GetName();

      ASSERT_EQ(domain, kOnnxDomain);  // All node ops should have the ONNX domain

      // Check that CPU EP has the Adds and that the example EP has the Mul.
      if (ep_name == kCpuExecutionProvider) {
        ASSERT_EQ(op_type, "Add");
        ASSERT_TRUE(node_name == "add_0" || node_name == "add_1");
      } else {
        ASSERT_TRUE(ep_name == Utils::example_ep_info.ep_name);
        ASSERT_EQ(op_type, "Mul");
        ASSERT_EQ(node_name, "mul_0");
      }
    }
  };

  RunAddMulAddModel(session_options, check_ep_node_assignment);
}

// Verifies that GetEpGraphAssignmentInfo() correctly captures the FP16 HardSigmoid node being
// assigned to the CPU EP by InsertCastTransformer.
//
// During graph partitioning (step 4 in TransformGraph), the FP16 assigned node is not claimed by
// any EP (the example EP only supports FP32 Mul; the CPU EP has no FP16 HardSigmoid kernel), so
// on_partition_assignment_fn is never called at that stage.
//
// InsertCastTransformer (step 6) then converts the FP16 HardSigmoid: it inserts Cast(FP16->FP32)
// before the node, assigns the HardSigmoid to the CPU EP, and inserts Cast(FP32->FP16) after.
// InsertCastTransformer now invokes on_partition_assignment_fn when it assigns the HardSigmoid to
// CPU, so the node must appear in GetEpGraphAssignmentInfo().
TEST(OrtEpLibrary, PluginEp_AppendV2_Fp16HardSigmoid_EpGraphAssignmentInfo) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  Ort::SessionOptions session_options;
  std::unordered_map<std::string, std::string> ep_options;

  // Enable recording of EP-graph assignment info.
  session_options.AddConfigEntry(kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1");
  session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

  const std::string model_bytes = BuildFp16HardSigmoidModelBytes();
  Ort::Session session(*ort_env, model_bytes.data(), model_bytes.size(), session_options);

  // InsertCastTransformer assigns the HardSigmoid to CPU EP and fires the callback, so there must
  // be exactly one subgraph entry: the HardSigmoid node on the CPU EP.
  std::vector<Ort::ConstEpAssignedSubgraph> ep_subgraphs = session.GetEpGraphAssignmentInfo();
  ASSERT_EQ(ep_subgraphs.size(), 1u)
      << "Expected exactly one EP subgraph (HardSigmoid on CPU EP), got " << ep_subgraphs.size();

  std::string ep_name = ep_subgraphs[0].GetEpName();
  ASSERT_EQ(ep_name, kCpuExecutionProvider)
      << "Expected HardSigmoid to be assigned to CPU EP, got: " << ep_name;

  const std::vector<Ort::ConstEpAssignedNode> ep_nodes = ep_subgraphs[0].GetNodes();
  ASSERT_EQ(ep_nodes.size(), 1u) << "Expected exactly one node in the CPU EP subgraph";
  ASSERT_EQ(ep_nodes[0].GetOperatorType(), std::string("HardSigmoid"));
  ASSERT_EQ(ep_nodes[0].GetName(), std::string("hardsigmoid_0"));
}

// Generate an EPContext model with a plugin EP.
// This test uses the OrtCompileApi but could also be done by setting the appropriate session option configs.
TEST(OrtEpLibrary, PluginEp_GenEpContextModel) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  {
    const ORTCHAR_T* input_model_file = ORT_TSTR("testdata/mul_1.onnx");
    const ORTCHAR_T* output_model_file = ORT_TSTR("plugin_ep_mul_1_ctx.onnx");
    std::filesystem::remove(output_model_file);

    // Create session with example plugin EP
    Ort::SessionOptions session_options;
    std::unordered_map<std::string, std::string> ep_options;

    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    // Create model compilation options from the session options.
    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetFlags(OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED);
    compile_options.SetInputModelPath(input_model_file);
    compile_options.SetOutputModelPath(output_model_file);

    // Compile the model.
    ASSERT_CXX_ORTSTATUS_OK(Ort::CompileModel(*ort_env, compile_options));
    // Make sure the compiled model was generated.
    ASSERT_TRUE(std::filesystem::exists(output_model_file));
  }
}

TEST(OrtEpLibrary, PluginEp_ExternalInitializerBufferIsPublishedOnlyAfterCompileSucceeds) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::SessionOptions session_options;
  const std::unordered_map<std::string, std::string> ep_options;
  session_options.AppendExecutionProvider_V2(*ort_env, {Ort::ConstEpDevice(example_ep.get())}, ep_options);

  ONNX_NAMESPACE::ModelProto model;
  ASSERT_NO_FATAL_FAILURE(LoadModelProtoFromFile(ORT_TSTR("testdata/mul_1.onnx"), model));
  auto& graph = *model.mutable_graph();
  ASSERT_EQ(graph.node_size(), 1);
  const std::string output_name = graph.node(0).output(0);
  graph.mutable_node(0)->set_output(0, "mul_intermediate");
  auto& bias = *graph.add_initializer();
  bias.set_name("bias");
  bias.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  bias.add_float_data(1.0f);
  auto& add = *graph.add_node();
  add.set_name("cpu_add");
  add.set_op_type("Add");
  add.add_input("mul_intermediate");
  add.add_input("bias");
  add.add_output(output_name);
  const std::string model_bytes = model.SerializeAsString();

  Ort::AllocatorWithDefaultOptions allocator;
  char sentinel;
  void* external_buffer = &sentinel;
  size_t external_size = 123;
  auto cleanup = gsl::finally([&]() {
    if (external_buffer != &sentinel) allocator.Free(external_buffer);
  });
  struct WriteState {
    std::string model_bytes;
    bool fail = true;
  } write_state;
  Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
  compile_options.SetFlags(OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED);
  compile_options.SetInputModelFromBuffer(model_bytes.data(), model_bytes.size());
  compile_options.SetGraphOptimizationLevel(ORT_DISABLE_ALL);
  compile_options.SetEpContextEmbedMode(true);
  compile_options.SetOutputModelExternalInitializersBuffer(ORT_TSTR("weights.bin"), 0, allocator,
                                                           &external_buffer, &external_size);
  compile_options.SetOutputModelWriteFunc(
      [](void* state, const void* buffer, size_t size) -> OrtStatus* {
        auto& output = *static_cast<WriteState*>(state);
        output.model_bytes.append(static_cast<const char*>(buffer), size);
        return output.fail ? Ort::GetApi().CreateStatus(ORT_FAIL, "Intentional model write failure") : nullptr;
      },
      &write_state);
  const Ort::Status failed_status = Ort::CompileModel(*ort_env, compile_options);
  EXPECT_FALSE(failed_status.IsOK());
  EXPECT_EQ(external_buffer, &sentinel);
  EXPECT_EQ(external_size, 123u);
  ASSERT_FALSE(write_state.model_bytes.empty());
  ONNX_NAMESPACE::ModelProto compiled;
  ASSERT_TRUE(compiled.ParseFromString(write_state.model_bytes));
  ASSERT_EQ(GetEpContextNodes(compiled).size(), 1u);
  ASSERT_EQ(compiled.graph().initializer_size(), 1);
  EXPECT_EQ(compiled.graph().initializer(0).data_location(), ONNX_NAMESPACE::TensorProto_DataLocation_EXTERNAL);

  // Reusing the same options must not retain the failed call's temporary output locations.
  write_state.fail = false;
  write_state.model_bytes.clear();
  ASSERT_CXX_ORTSTATUS_OK(Ort::CompileModel(*ort_env, compile_options));
  EXPECT_NE(external_buffer, &sentinel);
  EXPECT_NE(external_buffer, nullptr);
  EXPECT_EQ(external_size, sizeof(float));
}

TEST(OrtEpLibrary, PluginEp_GenEpContextModel_EmbedModeDoesNotUseCallbacks) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  const ORTCHAR_T* input_model_file = ORT_TSTR("testdata/mul_1.onnx");
  const ORTCHAR_T* output_model_file = ORT_TSTR("plugin_ep_mul_1_embedded_ctx.onnx");
  std::filesystem::remove(output_model_file);
  auto cleanup = gsl::finally([&]() { std::filesystem::remove(output_model_file); });

  EpContextDataCallbackState write_callback_state;
  EpContextDataCallbackState compile_read_callback_state;
  {
    Ort::SessionOptions session_options;
    session_options.AddConfigEntry(kExampleEpTestEpContextDataSupport, "0");
    ASSERT_NO_FATAL_FAILURE(
        SetEpContextDataReadFunc(session_options, LoadEpContextDataCallback, &compile_read_callback_state));

    std::unordered_map<std::string, std::string> ep_options;
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetFlags(OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED);
    compile_options.SetInputModelPath(input_model_file);
    compile_options.SetOutputModelPath(output_model_file);
    compile_options.SetEpContextEmbedMode(true);
    ASSERT_NO_FATAL_FAILURE(
        SetEpContextDataWriteFunc(compile_options, StoreEpContextDataCallback, &write_callback_state));

    ASSERT_CXX_ORTSTATUS_OK(Ort::CompileModel(*ort_env, compile_options));
  }

  ASSERT_TRUE(std::filesystem::exists(output_model_file));
  EXPECT_FALSE(write_callback_state.write_called);
  EXPECT_FALSE(compile_read_callback_state.read_called);

  ONNX_NAMESPACE::ModelProto compiled_model;
  ASSERT_NO_FATAL_FAILURE(LoadModelProtoFromFile(output_model_file, compiled_model));

  auto ep_context_nodes = GetEpContextNodes(compiled_model);
  ASSERT_EQ(ep_context_nodes.size(), 1u);

  const ONNX_NAMESPACE::AttributeProto* embed_mode_attr = GetNodeAttribute(*ep_context_nodes[0], "embed_mode");
  ASSERT_NE(embed_mode_attr, nullptr);
  EXPECT_EQ(embed_mode_attr->type(), ONNX_NAMESPACE::AttributeProto_AttributeType_INT);
  EXPECT_EQ(embed_mode_attr->i(), 1);

  const ONNX_NAMESPACE::AttributeProto* ep_cache_context_attr = GetNodeAttribute(*ep_context_nodes[0],
                                                                                 "ep_cache_context");
  ASSERT_NE(ep_cache_context_attr, nullptr);
  EXPECT_EQ(ep_cache_context_attr->type(), ONNX_NAMESPACE::AttributeProto_AttributeType_STRING);
  EXPECT_EQ(ep_cache_context_attr->s(), "binary_data");

  EpContextDataCallbackState load_read_callback_state;
  {
    Ort::SessionOptions session_options;
    session_options.AddConfigEntry(kExampleEpTestEpContextDataSupport, "0");
    ASSERT_NO_FATAL_FAILURE(
        SetEpContextDataReadFunc(session_options, LoadEpContextDataCallback, &load_read_callback_state));

    std::unordered_map<std::string, std::string> ep_options;
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    Ort::Session session(*ort_env, output_model_file, session_options);
  }

  EXPECT_FALSE(load_read_callback_state.read_called);
}

TEST(OrtEpLibrary, PluginEp_GenAndLoadEpContextModel_ExternalDataUsesFileFallback) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  const ORTCHAR_T* input_model_file = ORT_TSTR("testdata/mul_1.onnx");
  const ORTCHAR_T* output_model_file = ORT_TSTR("plugin_ep_mul_1_file_ctx.onnx");
  std::vector<std::filesystem::path> files_to_cleanup{std::filesystem::path{output_model_file}};
  for (const auto& path : files_to_cleanup) {
    std::filesystem::remove(path);
  }
  auto cleanup = gsl::finally([&]() {
    for (const auto& path : files_to_cleanup) {
      std::filesystem::remove(path);
    }
  });

  {
    Ort::SessionOptions session_options;
    std::unordered_map<std::string, std::string> ep_options;
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetFlags(OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED);
    compile_options.SetInputModelPath(input_model_file);
    compile_options.SetOutputModelPath(output_model_file);
    compile_options.SetEpContextEmbedMode(false);

    ASSERT_CXX_ORTSTATUS_OK(Ort::CompileModel(*ort_env, compile_options));
  }

  ASSERT_TRUE(std::filesystem::exists(output_model_file));

  ONNX_NAMESPACE::ModelProto compiled_model;
  ASSERT_NO_FATAL_FAILURE(LoadModelProtoFromFile(output_model_file, compiled_model));

  auto ep_context_nodes = GetEpContextNodes(compiled_model);
  ASSERT_EQ(ep_context_nodes.size(), 1u);

  const ONNX_NAMESPACE::AttributeProto* embed_mode_attr = GetNodeAttribute(*ep_context_nodes[0], "embed_mode");
  ASSERT_NE(embed_mode_attr, nullptr);
  EXPECT_EQ(embed_mode_attr->type(), ONNX_NAMESPACE::AttributeProto_AttributeType_INT);
  EXPECT_EQ(embed_mode_attr->i(), 0);

  const ONNX_NAMESPACE::AttributeProto* ep_cache_context_attr = GetNodeAttribute(*ep_context_nodes[0],
                                                                                 "ep_cache_context");
  ASSERT_NE(ep_cache_context_attr, nullptr);
  EXPECT_EQ(ep_cache_context_attr->type(), ONNX_NAMESPACE::AttributeProto_AttributeType_STRING);
  ASSERT_FALSE(ep_cache_context_attr->s().empty());

  const std::filesystem::path output_model_dir = std::filesystem::path{output_model_file}.parent_path();
  std::filesystem::path ep_cache_context_rel;
  ASSERT_ORTSTATUS_OK(
      ep_context_data_utils::Utf8Path(Ort::GetApi(), ep_cache_context_attr->s().c_str(), ep_cache_context_rel));
  const std::filesystem::path context_data_path = output_model_dir / ep_cache_context_rel;
  files_to_cleanup.push_back(context_data_path);
  ASSERT_TRUE(std::filesystem::exists(context_data_path));

  std::vector<char> context_data;
  std::string context_data_file_name;
  ASSERT_ORTSTATUS_OK(ep_context_data_utils::PathToUtf8String(Ort::GetApi(), context_data_path,
                                                              context_data_file_name));
  ASSERT_ORTSTATUS_OK(ep_context_data_utils::ReadEpContextDataFromFile(Ort::GetApi(), context_data_file_name.c_str(),
                                                                       nullptr, context_data));
  EXPECT_EQ(std::string(context_data.begin(), context_data.end()), "binary_data");

  {
    Ort::SessionOptions session_options;
    std::unordered_map<std::string, std::string> ep_options;
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    Ort::Session session(*ort_env, output_model_file, session_options);
  }
}

TEST(OrtEpLibrary, EpCacheOptions) {
  const auto& api = Ort::GetApi();
  const auto& ep_api = Ort::GetEpApi();
  EpCacheState first, second;
  Ort::SessionOptions options;
  options.SetEpCacheDataFuncs(ReadEpCache, WriteEpCache, &first);
  auto clone = options.Clone();
  options.SetEpCacheDataFuncs(nullptr, WriteEpCache, &second);
  OrtReadNamedBufferFunc read = nullptr;
  OrtWriteNamedBufferFunc write = nullptr;
  void* state = nullptr;
  ASSERT_NO_THROW(clone.GetEpCacheDataFuncs(read, write, state));
  EXPECT_EQ(read, ReadEpCache);
  EXPECT_EQ(write, WriteEpCache);
  EXPECT_EQ(state, &first);
  ASSERT_ORTSTATUS_OK(ep_api.SessionOptionsGetEpCacheDataFuncs(options, &read, &write, &state));
  EXPECT_EQ(read, nullptr);
  EXPECT_EQ(write, WriteEpCache);
  EXPECT_EQ(state, &second);
  options.SetEpCacheDataFuncs(ReadEpCache, nullptr, &first);
  ASSERT_ORTSTATUS_OK(ep_api.SessionOptionsGetEpCacheDataFuncs(options, &read, &write, &state));
  EXPECT_EQ(read, ReadEpCache);
  EXPECT_EQ(write, nullptr);
  options.SetEpCacheDataFuncs(nullptr, nullptr, &second);
  ASSERT_ORTSTATUS_OK(ep_api.SessionOptionsGetEpCacheDataFuncs(options, &read, &write, &state));
  EXPECT_EQ(read, nullptr);
  EXPECT_EQ(write, nullptr);
  EXPECT_EQ(state, nullptr);
  Ort::Status invalid_set{api.SessionOptionsSetEpCacheDataFuncs(nullptr, ReadEpCache, WriteEpCache, &first)};
  EXPECT_FALSE(invalid_set.IsOK());
  for (int invalid = 0; invalid != 4; ++invalid) {
    read = ReadEpCache;
    write = WriteEpCache;
    state = &first;
    Ort::Status status{ep_api.SessionOptionsGetEpCacheDataFuncs(
        invalid == 0 ? nullptr : static_cast<const OrtSessionOptions*>(options),
        invalid == 1 ? nullptr : &read, invalid == 2 ? nullptr : &write, invalid == 3 ? nullptr : &state)};
    EXPECT_FALSE(status.IsOK());
    EXPECT_EQ(read, ReadEpCache);
    EXPECT_EQ(write, WriteEpCache);
    EXPECT_EQ(state, &first);
  }
}

TEST(OrtEpLibrary, EpCacheRoundTrip) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Utils::LoadExampleEpHooksPtr hooks;
  ASSERT_NO_FATAL_FAILURE(Utils::LoadExampleEpHooks(Utils::example_ep_info, hooks));
  hooks->reset_ep_cache_counts();
  Ort::ConstEpDevice device(example_ep.get());
  EpCacheState cache;
  auto options = CacheOptions(device, &cache);
  ASSERT_NO_FATAL_FAILURE(RunMulModelWithPluginEp(options));
  ASSERT_EQ(cache.entries.size(), 1u);
  EXPECT_EQ(cache.reads, 1u);
  EXPECT_EQ(cache.writes, 1u);
  EXPECT_EQ(hooks->get_ep_cache_plan_created_count(), 1u);
  EXPECT_EQ(hooks->get_ep_cache_plan_reused_count(), 0u);
  const auto cold_entries = cache.entries;
  for (char character : cache.entries.begin()->first) {
    EXPECT_TRUE((character >= 'a' && character <= 'z') || (character >= 'A' && character <= 'Z') ||
                (character >= '0' && character <= '9') || character == '-' || character == '_');
  }
  ASSERT_NO_FATAL_FAILURE(RunMulModelWithPluginEp(options));
  EXPECT_EQ(hooks->get_ep_cache_plan_created_count(), 1u);
  EXPECT_EQ(hooks->get_ep_cache_plan_reused_count(), 1u);
  EXPECT_EQ(cache.entries, cold_entries);
  {
    Ort::Session session(*ort_env, ORT_TSTR("testdata/mul_1.onnx"), options);
    EXPECT_EQ(session.GetEpCacheDataCallbackSupport(Utils::example_ep_info.ep_name.c_str()),
              static_cast<uint32_t>(ORT_EP_CACHE_DATA_CALLBACK_SUPPORT_READ | ORT_EP_CACHE_DATA_CALLBACK_SUPPORT_WRITE));
    uint32_t flags = 123;
    Ort::Status unknown{Ort::GetApi().SessionGetEpCacheDataCallbackSupport(session, "missing_ep", &flags)};
    EXPECT_FALSE(unknown.IsOK());
    EXPECT_EQ(flags, 123u);
    for (int invalid = 0; invalid != 3; ++invalid) {
      Ort::Status status{Ort::GetApi().SessionGetEpCacheDataCallbackSupport(
          invalid == 0 ? nullptr : static_cast<const OrtSession*>(session),
          invalid == 1 ? nullptr : Utils::example_ep_info.ep_name.c_str(), invalid == 2 ? nullptr : &flags)};
      EXPECT_FALSE(status.IsOK());
      EXPECT_EQ(flags, 123u);
    }
  }

  EpCacheState compilation_cache;
  auto compile_session_options = CacheOptions(device, &compilation_cache);
  Ort::ModelCompilationOptions compilation(*ort_env, compile_session_options);
  compile_session_options.SetEpCacheDataFuncs(nullptr, nullptr, nullptr);
  compilation.SetInputModelPath(ORT_TSTR("testdata/mul_1.onnx"));
  compilation.SetFlags(OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED);
  compilation.SetEpContextEmbedMode(true);
  Ort::AllocatorWithDefaultOptions allocator;
  void* model = nullptr;
  size_t model_size = 0;
  auto cleanup = gsl::finally([&]() { allocator.Free(model); });
  compilation.SetOutputModelBuffer(allocator, &model, &model_size);
  ASSERT_CXX_ORTSTATUS_OK(Ort::CompileModel(*ort_env, compilation));
  EXPECT_EQ(compilation_cache.reads, 1u);
  EXPECT_EQ(compilation_cache.writes, 1u);
  EXPECT_GT(model_size, 0u);
}

TEST(OrtEpLibrary, EpCacheFailures) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Utils::LoadExampleEpHooksPtr hooks;
  ASSERT_NO_FATAL_FAILURE(Utils::LoadExampleEpHooks(Utils::example_ep_info, hooks));
  Ort::ConstEpDevice device(example_ep.get());
  EpCacheState cache;
  auto options = CacheOptions(device, &cache);
  ASSERT_NO_FATAL_FAILURE(RunMulModelWithPluginEp(options));
  const auto valid = cache.entries;
  for (CacheReadMode mode : {CacheReadMode::Error, CacheReadMode::PartialError, CacheReadMode::Empty,
                             CacheReadMode::Oversized, CacheReadMode::WrongSize}) {
    SCOPED_TRACE(static_cast<int>(mode));
    hooks->reset_ep_cache_counts();
    cache.mode = mode;
    cache.entries = valid;
    ASSERT_NO_FATAL_FAILURE(RunMulModelWithPluginEp(options));
    EXPECT_EQ(hooks->get_ep_cache_plan_created_count(), 1u);
    EXPECT_EQ(hooks->get_ep_cache_plan_reused_count(), 0u);
    EXPECT_EQ(hooks->get_ep_cache_outstanding_buffer_count(), 0u);
  }
  EXPECT_TRUE(cache.oversized_rejected);
  cache.mode = CacheReadMode::Normal;
  cache.entries = valid;
  cache.entries.begin()->second[0] ^= 1;
  hooks->reset_ep_cache_counts();
  ASSERT_NO_FATAL_FAILURE(RunMulModelWithPluginEp(options));
  EXPECT_EQ(hooks->get_ep_cache_plan_created_count(), 1u);
  EXPECT_EQ(hooks->get_ep_cache_plan_reused_count(), 0u);
  cache.entries.clear();
  cache.fail_write = true;
  cache.writes = 0;
  ASSERT_NO_FATAL_FAILURE(RunMulModelWithPluginEp(options));
  EXPECT_EQ(cache.writes, 1u);
  EXPECT_TRUE(cache.entries.empty());

  EpCacheState write_only;
  auto write_options = CacheOptions(device, &write_only, nullptr, WriteEpCache);
  ASSERT_NO_FATAL_FAILURE(RunMulModelWithPluginEp(write_options));
  ASSERT_NO_FATAL_FAILURE(RunMulModelWithPluginEp(write_options));
  EXPECT_EQ(write_only.reads, 0u);
  EXPECT_EQ(write_only.writes, 2u);
  EpCacheState read_only;
  auto read_options = CacheOptions(device, &read_only, ReadEpCache, nullptr);
  hooks->reset_ep_cache_counts();
  ASSERT_NO_FATAL_FAILURE(RunMulModelWithPluginEp(read_options));
  ASSERT_NO_FATAL_FAILURE(RunMulModelWithPluginEp(read_options));
  EXPECT_EQ(read_only.reads, 2u);
  EXPECT_EQ(read_only.writes, 0u);
  EXPECT_TRUE(read_only.entries.empty());
  EXPECT_EQ(hooks->get_ep_cache_plan_created_count(), 2u);
  EXPECT_EQ(hooks->get_ep_cache_plan_reused_count(), 0u);
  read_only.entries = valid;
  ASSERT_NO_FATAL_FAILURE(RunMulModelWithPluginEp(read_options));
  EXPECT_EQ(hooks->get_ep_cache_plan_reused_count(), 1u);
}

TEST(OrtEpLibrary, EpCacheCompatibility) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Utils::LoadExampleEpHooksPtr hooks;
  ASSERT_NO_FATAL_FAILURE(Utils::LoadExampleEpHooks(Utils::example_ep_info, hooks));
  Ort::ConstEpDevice device(example_ep.get());
  for (const char* version : {"current", "30", "32"}) {
    SCOPED_TRACE(version);
    EpCacheState cache;
    auto options = CacheOptions(device, &cache);
    options.AddConfigEntry(kExampleEpTestOrtVersion, version);
    if (std::string_view{version} == "current") {
      options.AddConfigEntry("ep.example_ep.test_ep_cache_data_support", "0");
    }
    Ort::Session session(*ort_env, ORT_TSTR("testdata/mul_1.onnx"), options);
    EXPECT_EQ(session.GetEpCacheDataCallbackSupport(Utils::example_ep_info.ep_name.c_str()),
              static_cast<uint32_t>(ORT_EP_CACHE_DATA_CALLBACK_SUPPORT_NONE));
    EXPECT_EQ(cache.reads, 0u);
    EXPECT_EQ(cache.writes, 0u);
  }
  for (const auto& [response, message] : {std::pair{"error", "injected EP cache support error"},
                                          std::pair{"unknown_flags", "returned unknown EP cache support flags"}}) {
    SCOPED_TRACE(response);
    EpCacheState cache;
    auto options = CacheOptions(device, &cache);
    options.AddConfigEntry("ep.example_ep.test_ep_cache_data_support", response);
    Ort::Session session(*ort_env, ORT_TSTR("testdata/mul_1.onnx"), options);
    uint32_t flags = 123;
    Ort::Status status{Ort::GetApi().SessionGetEpCacheDataCallbackSupport(
        session, Utils::example_ep_info.ep_name.c_str(), &flags)};
    ASSERT_FALSE(status.IsOK());
    EXPECT_THAT(status.GetErrorMessage(), ::testing::HasSubstr(message));
    EXPECT_EQ(flags, 123u);
  }
  {
    auto absent = CacheOptions(device, nullptr, nullptr, nullptr);
    ASSERT_NO_FATAL_FAILURE(RunMulModelWithPluginEp(absent));
  }
  EpCacheState shared, separate;
  auto first = CacheOptions(device, &shared);
  auto second = CacheOptions(device, &separate);
  ASSERT_NO_FATAL_FAILURE(RunMulModelWithPluginEp(first));
  hooks->reset_ep_cache_counts();
  auto one = std::async(std::launch::async, [&]() { RunMulModelWithPluginEp(first); });
  auto two = std::async(std::launch::async, [&]() { RunMulModelWithPluginEp(first); });
  auto three = std::async(std::launch::async, [&]() { RunMulModelWithPluginEp(second); });
  ASSERT_NO_THROW(one.get());
  ASSERT_NO_THROW(two.get());
  ASSERT_NO_THROW(three.get());
  EXPECT_EQ(shared.reads, 3u);
  EXPECT_EQ(shared.writes, 1u);
  EXPECT_EQ(hooks->get_ep_cache_plan_reused_count(), 2u);
  EXPECT_EQ(hooks->get_ep_cache_plan_created_count(), 1u);
  EXPECT_EQ(separate.reads, 1u);
  EXPECT_EQ(separate.writes, 1u);
  EXPECT_EQ(shared.entries, separate.entries);
  EpCacheState cpu_cache;
  Ort::SessionOptions cpu_options;
  cpu_options.SetEpCacheDataFuncs(ReadEpCache, WriteEpCache, &cpu_cache);
  Ort::Session cpu_session(*ort_env, ORT_TSTR("testdata/mul_1.onnx"), cpu_options);
  EXPECT_EQ(cpu_session.GetEpCacheDataCallbackSupport("CPUExecutionProvider"),
            static_cast<uint32_t>(ORT_EP_CACHE_DATA_CALLBACK_SUPPORT_NONE));
  EXPECT_EQ(cpu_cache.reads, 0u);
  EXPECT_EQ(cpu_cache.writes, 0u);
}

TEST(OrtEpLibrary, PluginEp_GenEpContextModel_ExternalDataUsesWriteCallback) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  const ORTCHAR_T* input_model_file = ORT_TSTR("testdata/mul_1.onnx");
  const ORTCHAR_T* output_model_file = ORT_TSTR("plugin_ep_mul_1_external_ctx.onnx");
  std::filesystem::remove(output_model_file);
  auto cleanup = gsl::finally([&]() { std::filesystem::remove(output_model_file); });

  Ort::SessionOptions session_options;
  std::unordered_map<std::string, std::string> ep_options;
  session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

  EpContextDataCallbackState callback_state;
  Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
  compile_options.SetFlags(OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED);
  compile_options.SetInputModelPath(input_model_file);
  compile_options.SetOutputModelPath(output_model_file);
  compile_options.SetEpContextEmbedMode(false);
  ASSERT_NO_FATAL_FAILURE(SetEpContextDataWriteFunc(compile_options, StoreEpContextDataCallback, &callback_state));

  ASSERT_CXX_ORTSTATUS_OK(Ort::CompileModel(*ort_env, compile_options));
  ASSERT_TRUE(std::filesystem::exists(output_model_file));
  ASSERT_TRUE(callback_state.write_called);
  EXPECT_FALSE(callback_state.write_file_name.empty());
  EXPECT_EQ(std::string(callback_state.payload.begin(), callback_state.payload.end()), "binary_data");
}

TEST(OrtEpLibrary, PluginEp_LoadEpContextModel_ExternalDataUsesReadCallback) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  const ORTCHAR_T* input_model_file = ORT_TSTR("testdata/mul_1.onnx");
  const ORTCHAR_T* compiled_model_file = ORT_TSTR("plugin_ep_mul_1_external_ctx_load.onnx");
  std::filesystem::remove(compiled_model_file);
  auto cleanup = gsl::finally([&]() { std::filesystem::remove(compiled_model_file); });

  EpContextDataCallbackState write_callback_state;
  {
    Ort::SessionOptions session_options;
    std::unordered_map<std::string, std::string> ep_options;
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetFlags(OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED);
    compile_options.SetInputModelPath(input_model_file);
    compile_options.SetOutputModelPath(compiled_model_file);
    compile_options.SetEpContextEmbedMode(false);
    ASSERT_NO_FATAL_FAILURE(
        SetEpContextDataWriteFunc(compile_options, StoreEpContextDataCallback, &write_callback_state));

    ASSERT_CXX_ORTSTATUS_OK(Ort::CompileModel(*ort_env, compile_options));
    ASSERT_TRUE(std::filesystem::exists(compiled_model_file));
    ASSERT_TRUE(write_callback_state.write_called);
  }

  EpContextDataCallbackState read_callback_state;
  read_callback_state.payload = write_callback_state.payload;
  {
    Ort::SessionOptions session_options;
    ASSERT_NO_FATAL_FAILURE(SetEpContextDataReadFunc(session_options, LoadEpContextDataCallback, &read_callback_state));

    std::unordered_map<std::string, std::string> ep_options;
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    Ort::Session session(*ort_env, compiled_model_file, session_options);
  }

  ASSERT_TRUE(read_callback_state.read_called);
  EXPECT_EQ(read_callback_state.read_file_name, write_callback_state.write_file_name);
}

TEST(OrtEpLibrary, PluginEp_BooleanConfigRejectsInvalidValues) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice device(example_ep.get());
  for (const char* key : {"ep.context_enable", "ep.context_embed_mode", "ep.enable_weightless_ep_context_nodes",
                          "ep.example_ep.test_ep_context_data_support", "ep.example.use_default_cpu_allocator",
                          "ep.example.test_read_ep_context_during_compile", "ep.example.test_execute_ep_context"}) {
    SCOPED_TRACE(key);
    Ort::SessionOptions options;
    options.AddConfigEntry(key, "invalid");
    options.AppendExecutionProvider_V2(*ort_env, {device}, std::unordered_map<std::string, std::string>{});
    try {
      Ort::Session session(*ort_env, ORT_TSTR("testdata/mul_1.onnx"), options);
      FAIL() << "Invalid boolean configuration was accepted";
    } catch (const Ort::Exception& error) {
      EXPECT_THAT(error.what(), ::testing::HasSubstr(key));
      EXPECT_THAT(error.what(), ::testing::HasSubstr("must be '0' or '1'"));
    }
  }
}

TEST(OrtEpLibrary, PluginEp_ExecutableExternalContextRoundTrip) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());
  auto options = [&]() {
    Ort::SessionOptions result;
    result.AddConfigEntry("ep.example.test_execute_ep_context", "1");
    result.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, std::unordered_map<std::string, std::string>{});
    return result;
  };

  Ort::AllocatorWithDefaultOptions allocator;
  void* compiled_model = nullptr;
  size_t compiled_size = 0;
  auto cleanup = gsl::finally([&]() { allocator.Free(compiled_model); });
  EpContextDataCallbackState context;
  {
    auto session_options = options();
    Ort::ModelCompilationOptions compilation(*ort_env, session_options);
    compilation.SetInputModelPath(ORT_TSTR("testdata/encrypted_ep_context_mul.onnx"));
    compilation.SetOutputModelBuffer(allocator, &compiled_model, &compiled_size);
    compilation.SetFlags(OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED);
    compilation.SetEpContextEmbedMode(true);
    auto embedded_status = Ort::CompileModel(*ort_env, compilation);
    ASSERT_FALSE(embedded_status.IsOK());
    EXPECT_THAT(embedded_status.GetErrorMessage(), ::testing::HasSubstr("requires external EPContext data"));
    ASSERT_EQ(compiled_model, nullptr);

    compilation.SetEpContextEmbedMode(false);
    ASSERT_NO_FATAL_FAILURE(SetEpContextDataWriteFunc(compilation, StoreEpContextDataCallback, &context));
    ASSERT_CXX_ORTSTATUS_OK(Ort::CompileModel(*ort_env, compilation));
  }
  ASSERT_TRUE(context.write_called);
  ASSERT_EQ(std::string(context.payload.begin(), context.payload.end()), "ort-test-mul-float32-v1");
  ONNX_NAMESPACE::ModelProto model;
  ASSERT_TRUE(model.ParseFromArray(compiled_model, static_cast<int>(compiled_size)));
  ASSERT_EQ(model.graph().node_size(), 1);
  ASSERT_EQ(model.graph().node(0).op_type(), "EPContext");

  {
    auto session_options = options();
    ASSERT_NO_FATAL_FAILURE(SetEpContextDataReadFunc(session_options, LoadEpContextDataCallback, &context));
    Ort::Session session(*ort_env, compiled_model, compiled_size, session_options);
    ASSERT_TRUE(context.read_called);
    EXPECT_EQ(context.read_file_name, context.write_file_name);
    auto memory = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
    std::array<int64_t, 2> shape{3, 2};
    std::array<float, 6> x{1, 2, 3, 4, 5, 6};
    std::array<float, 6> y{2, -1, 0, 3, 2, 1};
    std::array<Ort::Value, 2> inputs{
        Ort::Value::CreateTensor<float>(memory, x.data(), x.size(), shape.data(), shape.size()),
        Ort::Value::CreateTensor<float>(memory, y.data(), y.size(), shape.data(), shape.size())};
    const std::array<const char*, 2> input_names{"x", "y"};
    const std::array<const char*, 1> output_names{"z"};
    for (int iteration = 0; iteration < 2; ++iteration) {
      auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names.data(), inputs.data(),
                                 inputs.size(), output_names.data(), output_names.size());
      ASSERT_EQ(outputs[0].GetTensorTypeAndShapeInfo().GetShape(), (std::vector<int64_t>{3, 2}));
      const float* actual = outputs[0].GetTensorData<float>();
      for (size_t i = 0; i < x.size(); ++i) {
        EXPECT_EQ(actual[i], x[i] * y[i]);
        x[i] = -x[i];
      }
    }
  }
  context.payload.assign({'i', 'n', 'v', 'a', 'l', 'i', 'd'});
  context.read_called = false;
  auto session_options = options();
  ASSERT_NO_FATAL_FAILURE(SetEpContextDataReadFunc(session_options, LoadEpContextDataCallback, &context));
  try {
    Ort::Session session(*ort_env, compiled_model, compiled_size, session_options);
    FAIL() << "Invalid compiled context was accepted";
  } catch (const Ort::Exception& error) {
    EXPECT_THAT(error.what(), ::testing::HasSubstr("Invalid compiled test Mul payload"));
  }
  EXPECT_TRUE(context.read_called);
}

// Sandbox scenario for a compiling EP: no filesystem is needed to compile or to load the compiled model. The model,
// external initializers and EPContext data all travel through caller-owned buffers.
TEST(OrtEpLibrary, PluginEp_CompileAndLoadWithoutFilesystem_ExternalInitializersAndEpContextData) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  // mul_1 (compiled by the plugin EP) followed by an Add with an initializer that stays on the CPU EP.
  ONNX_NAMESPACE::ModelProto model;
  ASSERT_NO_FATAL_FAILURE(LoadModelProtoFromFile(ORT_TSTR("testdata/mul_1.onnx"), model));
  auto& graph = *model.mutable_graph();
  ASSERT_EQ(graph.node_size(), 1);
  const std::string output_name = graph.node(0).output(0);
  graph.mutable_node(0)->set_output(0, "mul_intermediate");
  auto& bias = *graph.add_initializer();
  bias.set_name("bias");
  bias.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  bias.add_float_data(1.0f);
  auto& add = *graph.add_node();
  add.set_name("cpu_add");
  add.set_op_type("Add");
  add.add_input("mul_intermediate");
  add.add_input("bias");
  add.add_output(output_name);
  const std::string model_bytes = model.SerializeAsString();

  Ort::AllocatorWithDefaultOptions allocator;
  void* compiled_model = nullptr;
  size_t compiled_model_size = 0;
  void* external_buffer = nullptr;
  size_t external_size = 0;
  auto free_buffers = gsl::finally([&]() {
    allocator.Free(compiled_model);
    allocator.Free(external_buffer);
  });
  const std::basic_string<ORTCHAR_T> logical_file_name = ORT_TSTR("weights.bin");

  EpContextDataCallbackState write_callback_state;
  {
    Ort::SessionOptions session_options;
    std::unordered_map<std::string, std::string> ep_options;
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetFlags(OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED);
    compile_options.SetInputModelFromBuffer(model_bytes.data(), model_bytes.size());
    compile_options.SetGraphOptimizationLevel(ORT_DISABLE_ALL);
    compile_options.SetEpContextEmbedMode(false);
    compile_options.SetOutputModelBuffer(allocator, &compiled_model, &compiled_model_size);
    compile_options.SetOutputModelExternalInitializersBuffer(logical_file_name.c_str(), 0, allocator,
                                                             &external_buffer, &external_size);
    ASSERT_NO_FATAL_FAILURE(
        SetEpContextDataWriteFunc(compile_options, StoreEpContextDataCallback, &write_callback_state));
    ASSERT_CXX_ORTSTATUS_OK(Ort::CompileModel(*ort_env, compile_options));
  }

  ASSERT_NE(compiled_model, nullptr);
  ASSERT_NE(external_buffer, nullptr);
  EXPECT_EQ(external_size, sizeof(float));
  ASSERT_TRUE(write_callback_state.write_called);
  EXPECT_FALSE(std::filesystem::exists(logical_file_name));

#if !defined(DISABLE_EXTERNAL_INITIALIZERS)
  for (const char* use_buffers_directly : {"0", "1"}) {
    SCOPED_TRACE(use_buffers_directly);
    EpContextDataCallbackState read_callback_state;
    read_callback_state.payload = write_callback_state.payload;

    Ort::SessionOptions session_options;
    ASSERT_NO_FATAL_FAILURE(SetEpContextDataReadFunc(session_options, LoadEpContextDataCallback, &read_callback_state));
    session_options.AddConfigEntry(kOrtSessionOptionsConfigUseExternalInitializerFileBuffersDirectly,
                                   use_buffers_directly);
    session_options.AddExternalInitializersFromFilesInMemory({logical_file_name},
                                                             {static_cast<char*>(external_buffer)},
                                                             {external_size});
    std::unordered_map<std::string, std::string> ep_options;
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    ASSERT_NO_THROW((Ort::Session{*ort_env, compiled_model, compiled_model_size, session_options}));
    EXPECT_TRUE(read_callback_state.read_called);
    EXPECT_EQ(read_callback_state.read_file_name, write_callback_state.write_file_name);
  }
#endif
}

TEST(OrtEpLibrary, PluginEp_ExternalEpContextCallbacksRequireAdvertisedSupport) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  const ORTCHAR_T* input_model_file = ORT_TSTR("testdata/mul_1.onnx");
  const ORTCHAR_T* compiled_model_file = ORT_TSTR("plugin_ep_callback_support_test.onnx");
  std::filesystem::remove(compiled_model_file);
  auto cleanup = gsl::finally([&]() { std::filesystem::remove(compiled_model_file); });

  EpContextDataCallbackState rejected_write_state;
  for (bool legacy_ep : {false, true}) {
    SCOPED_TRACE(legacy_ep ? "API version 30" : "No advertised support");
    Ort::SessionOptions session_options;
    session_options.AddConfigEntry(kExampleEpTestEpContextDataSupport, legacy_ep ? "1" : "0");
    session_options.AddConfigEntry(kExampleEpTestOrtVersion, legacy_ep ? "30" : "current");
    std::unordered_map<std::string, std::string> ep_options;
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetFlags(OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED);
    compile_options.SetInputModelPath(input_model_file);
    compile_options.SetOutputModelPath(compiled_model_file);
    compile_options.SetEpContextEmbedMode(false);
    ASSERT_NO_FATAL_FAILURE(
        SetEpContextDataWriteFunc(compile_options, StoreEpContextDataCallback, &rejected_write_state));

    Ort::Status status = Ort::CompileModel(*ort_env, compile_options);
    ASSERT_FALSE(status.IsOK());
    EXPECT_THAT(status.GetErrorMessage(),
                testing::HasSubstr("does not support the registered EPContext data write callback"));
  }
  EXPECT_FALSE(rejected_write_state.write_called);
  EXPECT_FALSE(std::filesystem::exists(compiled_model_file));

  EpContextDataCallbackState stored_context;
  {
    Ort::SessionOptions session_options;
    std::unordered_map<std::string, std::string> ep_options;
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetFlags(OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED);
    compile_options.SetInputModelPath(input_model_file);
    compile_options.SetOutputModelPath(compiled_model_file);
    compile_options.SetEpContextEmbedMode(false);
    ASSERT_NO_FATAL_FAILURE(
        SetEpContextDataWriteFunc(compile_options, StoreEpContextDataCallback, &stored_context));
    ASSERT_CXX_ORTSTATUS_OK(Ort::CompileModel(*ort_env, compile_options));
  }
  ASSERT_TRUE(stored_context.write_called);
  ASSERT_TRUE(std::filesystem::exists(compiled_model_file));

  EpContextDataCallbackState rejected_read_state;
  rejected_read_state.payload = stored_context.payload;
  for (bool legacy_ep : {false, true}) {
    SCOPED_TRACE(legacy_ep ? "API version 30" : "No advertised support");
    Ort::SessionOptions session_options;
    session_options.AddConfigEntry(kExampleEpTestEpContextDataSupport, legacy_ep ? "1" : "0");
    session_options.AddConfigEntry(kExampleEpTestOrtVersion, legacy_ep ? "30" : "current");
    ASSERT_NO_FATAL_FAILURE(
        SetEpContextDataReadFunc(session_options, LoadEpContextDataCallback, &rejected_read_state));
    std::unordered_map<std::string, std::string> ep_options;
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    std::string error;
    try {
      Ort::Session session(*ort_env, compiled_model_file, session_options);
      FAIL() << "Expected unsupported EPContext data read callback rejection";
    } catch (const Ort::Exception& ex) {
      error = ex.what();
    }
    EXPECT_THAT(error, testing::HasSubstr("does not support the registered EPContext data read callback"));
  }
  EXPECT_FALSE(rejected_read_state.read_called);

  EpContextDataCallbackState unused_read_state;
  {
    Ort::SessionOptions session_options;
    session_options.AddConfigEntry(kExampleEpTestEpContextDataSupport, "0");
    ASSERT_NO_FATAL_FAILURE(
        SetEpContextDataReadFunc(session_options, LoadEpContextDataCallback, &unused_read_state));
    std::unordered_map<std::string, std::string> ep_options;
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    ASSERT_NO_FATAL_FAILURE(RunMulModelWithPluginEp(input_model_file, session_options));
  }
  EXPECT_FALSE(unused_read_state.read_called);
}

TEST(OrtEpLibrary, PluginEp_GenWeightlessEpContextModel) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  {
    const ORTCHAR_T* input_model_file = ORT_TSTR("testdata/mul_1.onnx");
    const ORTCHAR_T* output_model_file = ORT_TSTR("plugin_ep_weightless_mul_1_ctx.onnx");
    std::filesystem::remove(output_model_file);

    std::unordered_map<std::string, std::string> ep_options;
    Ort::SessionOptions session_options;

    // Set session option config entry to enable weightless EP Context nodes.
    session_options.AddConfigEntry(kOrtSessionOptionEpEnableWeightlessEpContextNodes, "1");
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    // Create model compilation options from the session options.
    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetFlags(OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED);
    compile_options.SetInputModelPath(input_model_file);
    compile_options.SetOutputModelPath(output_model_file);

    // Compile the model.
    ASSERT_CXX_ORTSTATUS_OK(Ort::CompileModel(*ort_env, compile_options));
    // Make sure the compiled model was generated.
    // The compiled model has an EPContext node with initializers as explicit node inputs.
    ASSERT_TRUE(std::filesystem::exists(output_model_file));
  }
}

// Test weightless EP context model generation using the deprecated ep.enable_weightless session option
// and ModelCompilationOptions_SetWeightlessEnabled API.
TEST(OrtEpLibrary, PluginEp_WeightlessAllInitializers_DeprecatedCompileApi) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  {
    const ORTCHAR_T* input_model_file = ORT_TSTR("testdata/mul_1.onnx");
    const ORTCHAR_T* output_model_file = ORT_TSTR("plugin_ep_weightless_all_init_ctx.onnx");
    std::filesystem::remove(output_model_file);

    std::unordered_map<std::string, std::string> ep_options;
    Ort::SessionOptions session_options;

    session_options.AddConfigEntry(kOrtSessionOptionEpEnableWeightless, "1");
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    // Create model compilation options and enable weightless cache via the CompileApi.
    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetFlags(OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED);
    compile_options.SetInputModelPath(input_model_file);
    compile_options.SetOutputModelPath(output_model_file);
    compile_options.SetWeightlessEnabled(true);

    // Compile the model.
    ASSERT_CXX_ORTSTATUS_OK(Ort::CompileModel(*ort_env, compile_options));
    ASSERT_TRUE(std::filesystem::exists(output_model_file));

    // Clean up.
    std::filesystem::remove(output_model_file);
  }
}

// Test weightless EP context model generation with each weightless mode selected via
// ModelCompilationOptions_SetWeightlessMode. The app first checks the modes supported by the EP.
// The example EP reports support for both OrtWeightlessSupport_EXTERNAL_ONLY and OrtWeightlessSupport_ALL.
TEST(OrtEpLibrary, PluginEp_WeightlessMode_CompileApi) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  // "all_or_external_only" supports both OrtWeightlessSupport_EXTERNAL_ONLY and OrtWeightlessSupport_ALL.
  ASSERT_STREQ(plugin_ep_device.EpMetadata().GetValue(kOrtEpDevice_EpMetadataKey_WeightlessSupportedModes),
               "all_or_external_only");

  for (OrtWeightlessSupport mode : {OrtWeightlessSupport_EXTERNAL_ONLY, OrtWeightlessSupport_ALL}) {
    const ORTCHAR_T* input_model_file = ORT_TSTR("testdata/mul_1.onnx");
    const ORTCHAR_T* output_model_file = ORT_TSTR("plugin_ep_weightless_mode_ctx.onnx");
    std::filesystem::remove(output_model_file);

    std::unordered_map<std::string, std::string> ep_options;
    Ort::SessionOptions session_options;
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetFlags(OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED);
    compile_options.SetInputModelPath(input_model_file);
    compile_options.SetOutputModelPath(output_model_file);
    compile_options.SetWeightlessMode(mode);

    ASSERT_CXX_ORTSTATUS_OK(Ort::CompileModel(*ort_env, compile_options));
    ASSERT_TRUE(std::filesystem::exists(output_model_file));

    // The compiled model records the weightless mode in its metadata.
    ONNX_NAMESPACE::ModelProto compiled_model;
    ASSERT_NO_FATAL_FAILURE(LoadModelProtoFromFile(output_model_file, compiled_model));
    ASSERT_EQ(GetModelMetadataValue(compiled_model, kOrtModelMetadata_WeightlessMode),
              std::to_string(static_cast<int>(mode)));

    // Clean up.
    std::filesystem::remove(output_model_file);
  }
}

// Test that the weightless mode is not recorded in the compiled model's metadata when it is not selected.
TEST(OrtEpLibrary, PluginEp_WeightlessMode_NotRecordedWhenDisabled) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  const ORTCHAR_T* input_model_file = ORT_TSTR("testdata/mul_1.onnx");
  const ORTCHAR_T* output_model_file = ORT_TSTR("plugin_ep_weightless_mode_none_ctx.onnx");

  // Not set, explicitly disabled, and requested with the deprecated option (which does not select a mode).
  for (int variant = 0; variant < 3; ++variant) {
    std::filesystem::remove(output_model_file);

    std::unordered_map<std::string, std::string> ep_options;
    Ort::SessionOptions session_options;
    if (variant == 2) {
      session_options.AddConfigEntry(kOrtSessionOptionEpEnableWeightless, "1");
    }
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetFlags(OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED);
    compile_options.SetInputModelPath(input_model_file);
    compile_options.SetOutputModelPath(output_model_file);
    if (variant == 1) {
      compile_options.SetWeightlessMode(OrtWeightlessSupport_NONE);
    }

    ASSERT_CXX_ORTSTATUS_OK(Ort::CompileModel(*ort_env, compile_options));

    ONNX_NAMESPACE::ModelProto compiled_model;
    ASSERT_NO_FATAL_FAILURE(LoadModelProtoFromFile(output_model_file, compiled_model));
    ASSERT_EQ(GetModelMetadataValue(compiled_model, kOrtModelMetadata_WeightlessMode), std::nullopt) << variant;
  }

  // Clean up.
  std::filesystem::remove(output_model_file);
}

// Test that ModelCompilationOptions_SetWeightlessMode accepts a single OrtWeightlessSupport value only.
TEST(OrtEpLibrary, PluginEp_WeightlessMode_CompileApi_ErrorOnInvalidValue) {
  Ort::SessionOptions session_options;
  Ort::ModelCompilationOptions compile_options(*ort_env, session_options);

  // OrtWeightlessSupport_NONE is valid and disables weightless mode.
  compile_options.SetWeightlessMode(OrtWeightlessSupport_NONE);

  // Combined values are valid for EPs to report but not for apps to request.
  for (OrtWeightlessSupport invalid_value :
       {OrtWeightlessSupport_ALL_OR_EXTERNAL_ONLY, static_cast<OrtWeightlessSupport>(4)}) {
    try {
      compile_options.SetWeightlessMode(invalid_value);
      FAIL() << "Expected an error for weightless mode " << invalid_value;
    } catch (const Ort::Exception& e) {
      ASSERT_EQ(e.GetOrtErrorCode(), ORT_INVALID_ARGUMENT);
    }
  }
}

// Test the values accepted by the ep.enable_weightless_mode session option.
TEST(OrtEpLibrary, PluginEp_WeightlessMode_SessionOption) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  const ORTCHAR_T* input_model_file = ORT_TSTR("testdata/mul_1.onnx");
  const ORTCHAR_T* output_model_file = ORT_TSTR("plugin_ep_weightless_mode_option_ctx.onnx");

  auto compile = [&](const char* value) {
    std::filesystem::remove(output_model_file);

    std::unordered_map<std::string, std::string> ep_options;
    Ort::SessionOptions session_options;
    session_options.AddConfigEntry(kOrtSessionOptionEpEnableWeightlessMode, value);
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetFlags(OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED);
    compile_options.SetInputModelPath(input_model_file);
    compile_options.SetOutputModelPath(output_model_file);
    return Ort::CompileModel(*ort_env, compile_options);
  };

  // Valid values, including OrtWeightlessSupport_NONE.
  for (const char* valid_value : {"0", "1", "2"}) {
    auto status = compile(valid_value);
    ASSERT_TRUE(status.IsOK()) << valid_value << ": " << status.GetErrorMessage();
  }

  // "3" (OrtWeightlessSupport_ALL_OR_EXTERNAL_ONLY) is valid for EPs to report but not for apps to request.
  // Only the exact strings are valid, so other spellings of valid values (e.g., hexadecimal) are rejected, and so is an
  // explicitly empty value.
  for (const char* invalid_value : {"3", "4", "-1", "abc", "0x2", "0x0", "02", " 1", "1 ", "+1", ""}) {
    auto status = compile(invalid_value);
    ASSERT_FALSE(status.IsOK()) << "'" << invalid_value << "'";
    ASSERT_EQ(status.GetErrorCode(), ORT_INVALID_ARGUMENT) << "'" << invalid_value << "'";
    ASSERT_THAT(status.GetErrorMessage(), testing::HasSubstr("Invalid value")) << "'" << invalid_value << "'";
  }

  // An explicitly empty value is not treated as an absent option, so it does not fall back to the deprecated option.
  {
    std::filesystem::remove(output_model_file);

    std::unordered_map<std::string, std::string> ep_options;
    Ort::SessionOptions session_options;
    session_options.AddConfigEntry(kOrtSessionOptionEpEnableWeightlessMode, "");
    session_options.AddConfigEntry(kOrtSessionOptionEpEnableWeightless, "1");
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetInputModelPath(input_model_file);
    compile_options.SetOutputModelPath(output_model_file);

    auto status = Ort::CompileModel(*ort_env, compile_options);
    ASSERT_FALSE(status.IsOK());
    ASSERT_EQ(status.GetErrorCode(), ORT_INVALID_ARGUMENT);
    ASSERT_THAT(status.GetErrorMessage(), testing::HasSubstr("Invalid value ''"));
  }

  // Clean up.
  std::filesystem::remove(output_model_file);
}

// Test that ORT detects when GetWeightlessSupport() does not match the weightless EP metadata.
// The example EP reports "weightless_supported_modes" = "all_or_external_only" in its metadata, and a test-only
// option makes GetWeightlessSupport() return OrtWeightlessSupport_EXTERNAL_ONLY instead.
TEST(OrtEpLibrary, PluginEp_WeightlessMode_EpMetadataMismatch) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());
  ASSERT_STREQ(plugin_ep_device.EpMetadata().GetValue(kOrtEpDevice_EpMetadataKey_WeightlessSupportedModes),
               "all_or_external_only");

  const ORTCHAR_T* input_model_file = ORT_TSTR("testdata/mul_1.onnx");
  const ORTCHAR_T* output_model_file = ORT_TSTR("plugin_ep_weightless_metadata_mismatch_ctx.onnx");

  auto compile = [&](OrtWeightlessSupport mode) {
    std::filesystem::remove(output_model_file);

    std::unordered_map<std::string, std::string> ep_options;
    Ort::SessionOptions session_options;
    session_options.AddConfigEntry(kExampleEpTestWeightlessSupport,
                                   std::to_string(OrtWeightlessSupport_EXTERNAL_ONLY).c_str());
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetFlags(OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED);
    compile_options.SetInputModelPath(input_model_file);
    compile_options.SetOutputModelPath(output_model_file);
    compile_options.SetWeightlessMode(mode);
    return Ort::CompileModel(*ort_env, compile_options);
  };

  // The app chose OrtWeightlessSupport_ALL based on the EP metadata, but GetWeightlessSupport() does not report it.
  // The error explains the mismatch.
  {
    auto status = compile(OrtWeightlessSupport_ALL);
    ASSERT_FALSE(status.IsOK());
    ASSERT_EQ(status.GetErrorCode(), ORT_EP_FAIL);
    ASSERT_THAT(status.GetErrorMessage(), testing::HasSubstr("does not support it on this device"));
    ASSERT_THAT(status.GetErrorMessage(),
                testing::HasSubstr("GetWeightlessSupport() returns 'external_only', but the EP metadata of the EP's "
                                   "devices supports 'all_or_external_only' in common: EP metadata "
                                   "'weightless_supported_modes' = 'all_or_external_only' for"));
  }

  // The requested mode is supported by both, so the mismatch is only a warning. The public API used here can't
  // capture the session's log; PluginExecutionProviderTest.Compile_WeightlessSupportDoesNotMatchEpMetadata in
  // onnxruntime_test_all checks that the warning is logged.
  {
    auto status = compile(OrtWeightlessSupport_EXTERNAL_ONLY);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  }

  // Clean up.
  std::filesystem::remove(output_model_file);
}

// Test that ORT sets the deprecated "ep.enable_weightless" option to match "ep.enable_weightless_mode" before
// creating the EP, so that EPs built for earlier versions, which only know the deprecated option, behave correctly.
TEST(OrtEpLibrary, PluginEp_WeightlessMode_SetsDeprecatedOptionBeforeCreateEp) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  Utils::LoadExampleEpHooksPtr hooks;
  ASSERT_NO_FATAL_FAILURE(Utils::LoadExampleEpHooks(Utils::example_ep_info, hooks));
  ASSERT_NE(hooks->reset_enable_weightless_option, nullptr);
  ASSERT_NE(hooks->get_enable_weightless_option, nullptr);

  const ORTCHAR_T* input_model_file = ORT_TSTR("testdata/mul_1.onnx");
  const ORTCHAR_T* output_model_file = ORT_TSTR("plugin_ep_weightless_deprecated_option_ctx.onnx");

  struct TestCase {
    const char* weightless_mode;     // "ep.enable_weightless_mode", or nullptr if not set.
    const char* deprecated_option;   // "ep.enable_weightless", or nullptr if not set.
    int expected_deprecated_option;  // As seen by the EP: -1 if not set, otherwise the value.
  };
  const TestCase test_cases[] = {
      {"1", nullptr, 1},       // OrtWeightlessSupport_EXTERNAL_ONLY enables the deprecated option.
      {"2", "0", 1},           // OrtWeightlessSupport_ALL overrides a disabled deprecated option.
      {"0", "1", 0},           // OrtWeightlessSupport_NONE overrides an enabled deprecated option.
      {"0", nullptr, 0},       // OrtWeightlessSupport_NONE sets the deprecated option if not set.
      {nullptr, "1", 1},       // Without "ep.enable_weightless_mode", the deprecated option is unchanged.
      {nullptr, nullptr, -1},  // Neither option is set.
  };

  for (size_t i = 0; i < std::size(test_cases); ++i) {
    const TestCase& test_case = test_cases[i];
    std::filesystem::remove(output_model_file);

    std::unordered_map<std::string, std::string> ep_options;
    Ort::SessionOptions session_options;
    if (test_case.weightless_mode != nullptr) {
      session_options.AddConfigEntry(kOrtSessionOptionEpEnableWeightlessMode, test_case.weightless_mode);
    }
    if (test_case.deprecated_option != nullptr) {
      session_options.AddConfigEntry(kOrtSessionOptionEpEnableWeightless, test_case.deprecated_option);
    }
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetFlags(OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED);
    compile_options.SetInputModelPath(input_model_file);
    compile_options.SetOutputModelPath(output_model_file);

    hooks->reset_enable_weightless_option();
    ASSERT_CXX_ORTSTATUS_OK(Ort::CompileModel(*ort_env, compile_options));
    ASSERT_EQ(hooks->get_enable_weightless_option(), test_case.expected_deprecated_option) << "test case " << i;
  }

  // An explicit OrtWeightlessSupport_NONE also disables the older "ep.enable_weightless_ep_context_nodes" option, for
  // EPs that only know that option. It is passed through unchanged otherwise.
  ASSERT_NE(hooks->get_enable_weightless_ep_context_nodes_option, nullptr);
  struct EpContextNodesTestCase {
    const char* weightless_mode;    // "ep.enable_weightless_mode", or nullptr if not set.
    const char* ep_context_nodes;   // "ep.enable_weightless_ep_context_nodes".
    int expected_ep_context_nodes;  // As seen by the EP.
  };
  const EpContextNodesTestCase ep_context_nodes_test_cases[] = {
      {"0", "1", 0},
      {"1", "1", 1},
      {"2", "1", 1},
      {nullptr, "1", 1},
  };

  for (size_t i = 0; i < std::size(ep_context_nodes_test_cases); ++i) {
    const EpContextNodesTestCase& test_case = ep_context_nodes_test_cases[i];
    std::filesystem::remove(output_model_file);

    std::unordered_map<std::string, std::string> ep_options;
    Ort::SessionOptions session_options;
    if (test_case.weightless_mode != nullptr) {
      session_options.AddConfigEntry(kOrtSessionOptionEpEnableWeightlessMode, test_case.weightless_mode);
    }
    session_options.AddConfigEntry(kOrtSessionOptionEpEnableWeightlessEpContextNodes, test_case.ep_context_nodes);
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetFlags(OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED);
    compile_options.SetInputModelPath(input_model_file);
    compile_options.SetOutputModelPath(output_model_file);

    hooks->reset_enable_weightless_option();
    ASSERT_CXX_ORTSTATUS_OK(Ort::CompileModel(*ort_env, compile_options));
    ASSERT_EQ(hooks->get_enable_weightless_ep_context_nodes_option(), test_case.expected_ep_context_nodes)
        << "ep_context_nodes test case " << i;
  }

  // The EP gets a copy: the app's session options, used directly when creating a session, are not modified.
  {
    std::unordered_map<std::string, std::string> ep_options;
    Ort::SessionOptions session_options;
    session_options.AddConfigEntry(kOrtSessionOptionEpEnableWeightlessMode, "1");
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    hooks->reset_enable_weightless_option();
    Ort::Session session(*ort_env, input_model_file, session_options);
    ASSERT_EQ(hooks->get_enable_weightless_option(), 1);
    ASSERT_FALSE(session_options.HasConfigEntry(kOrtSessionOptionEpEnableWeightless));
  }

  // Clean up.
  std::filesystem::remove(output_model_file);
}

// Test that an invalid "ep.enable_weightless_mode" value is rejected even if no plugin EP is used and no nodes are
// compiled, both when compiling and when creating a session.
TEST(OrtEpLibrary, WeightlessMode_ErrorOnInvalidValueWithoutPluginEp) {
  const ORTCHAR_T* input_model_file = ORT_TSTR("testdata/mul_1.onnx");
  const ORTCHAR_T* output_model_file = ORT_TSTR("cpu_only_weightless_invalid_mode_ctx.onnx");
  std::filesystem::remove(output_model_file);

  for (const char* invalid_value : {"3", "0x2", ""}) {
    SCOPED_TRACE(std::string("value '") + invalid_value + "'");
    Ort::SessionOptions session_options;  // CPU EP only.
    session_options.AddConfigEntry(kOrtSessionOptionEpEnableWeightlessMode, invalid_value);
    const std::string expected_message = std::string("Invalid value '") + invalid_value + "'";

    {
      Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
      compile_options.SetInputModelPath(input_model_file);
      compile_options.SetOutputModelPath(output_model_file);

      auto status = Ort::CompileModel(*ort_env, compile_options);
      ASSERT_FALSE(status.IsOK());
      ASSERT_EQ(status.GetErrorCode(), ORT_INVALID_ARGUMENT);
      ASSERT_THAT(status.GetErrorMessage(), testing::HasSubstr(expected_message));
      ASSERT_FALSE(std::filesystem::exists(output_model_file));
    }

    try {
      Ort::Session session(*ort_env, input_model_file, session_options);
      FAIL() << "Expected an error for an invalid weightless mode";
    } catch (const Ort::Exception& e) {
      ASSERT_EQ(e.GetOrtErrorCode(), ORT_INVALID_ARGUMENT);
      ASSERT_THAT(e.what(), testing::HasSubstr(expected_message));
    }
  }
}

// Moves the data of a float initializer to an external data file next to the model.
void MoveInitializerDataToFile(ONNX_NAMESPACE::TensorProto& initializer, const ORTCHAR_T* data_file) {
  ASSERT_EQ(initializer.data_type(), ONNX_NAMESPACE::TensorProto_DataType_FLOAT);

  std::string data = initializer.raw_data();
  if (data.empty()) {
    data.assign(reinterpret_cast<const char*>(initializer.float_data().data()),
                initializer.float_data_size() * sizeof(float));
  }
  initializer.clear_raw_data();
  initializer.clear_float_data();

  {
    std::ofstream data_stream{std::basic_string<ORTCHAR_T>{data_file}, std::ios::binary};
    ASSERT_TRUE(data_stream.is_open());
    data_stream.write(data.data(), static_cast<std::streamsize>(data.size()));
  }

  initializer.set_data_location(ONNX_NAMESPACE::TensorProto_DataLocation_EXTERNAL);
  auto add_entry = [&initializer](const std::string& key, const std::string& value) {
    auto* entry = initializer.add_external_data();
    entry->set_key(key);
    entry->set_value(value);
  };
  add_entry("location", std::filesystem::path(data_file).filename().string());
  add_entry("offset", "0");
  add_entry("length", std::to_string(data.size()));
}

void SaveModelProtoToFile(const ONNX_NAMESPACE::ModelProto& model, const ORTCHAR_T* model_file) {
  std::ofstream model_stream{std::basic_string<ORTCHAR_T>{model_file}, std::ios::binary};
  ASSERT_TRUE(model_stream.is_open());
  ASSERT_TRUE(model.SerializeToOstream(&model_stream));
}

// Writes a copy of mul_1.onnx whose initializer "W" is stored in an external data file.
void WriteMulModelWithExternalInitializer(const ORTCHAR_T* model_file, const ORTCHAR_T* data_file) {
  ONNX_NAMESPACE::ModelProto model;
  ASSERT_NO_FATAL_FAILURE(LoadModelProtoFromFile(ORT_TSTR("testdata/mul_1.onnx"), model));
  ASSERT_EQ(model.graph().initializer_size(), 1);
  ASSERT_NO_FATAL_FAILURE(MoveInitializerDataToFile(*model.mutable_graph()->mutable_initializer(0), data_file));
  ASSERT_NO_FATAL_FAILURE(SaveModelProtoToFile(model, model_file));
}

// Writes a model with a single Mul node whose inputs are an internal and an external initializer:
// Y = W * W_external, where both initializers hold the values of mul_1.onnx's "W" (1 to 6).
// The model has no graph inputs, so it must be run with graph optimizations disabled to prevent constant folding.
void WriteMulModelWithInternalAndExternalInitializers(const ORTCHAR_T* model_file, const ORTCHAR_T* data_file) {
  ONNX_NAMESPACE::ModelProto model;
  ASSERT_NO_FATAL_FAILURE(LoadModelProtoFromFile(ORT_TSTR("testdata/mul_1.onnx"), model));
  ONNX_NAMESPACE::GraphProto& graph = *model.mutable_graph();
  ASSERT_EQ(graph.initializer_size(), 1);
  ASSERT_EQ(graph.node_size(), 1);

  ONNX_NAMESPACE::TensorProto& external_initializer = *graph.add_initializer();
  external_initializer = graph.initializer(0);
  external_initializer.set_name("W_external");
  ASSERT_NO_FATAL_FAILURE(MoveInitializerDataToFile(external_initializer, data_file));

  graph.clear_input();
  ONNX_NAMESPACE::NodeProto& mul = *graph.mutable_node(0);
  ASSERT_EQ(mul.input_size(), 2);
  mul.set_input(0, graph.initializer(0).name());
  mul.set_input(1, "W_external");

  ASSERT_NO_FATAL_FAILURE(SaveModelProtoToFile(model, model_file));
}

// Test that the example EP handles initializers according to the selected weightless mode, both when compiling an
// EPContext model and in the JIT flow:
// - OrtWeightlessSupport_NONE: ORT drops the initializers from the fused node inputs and the EP copies them.
// - OrtWeightlessSupport_EXTERNAL_ONLY: ORT provides the initializers, and the EP copies the internal ones only.
// - OrtWeightlessSupport_ALL: ORT provides the initializers, and the EP copies none.
// It covers models with an internal initializer, an external initializer, and both in the same node.
TEST(OrtEpLibrary, PluginEp_WeightlessMode_InitializerHandling) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  Utils::LoadExampleEpHooksPtr hooks;
  ASSERT_NO_FATAL_FAILURE(Utils::LoadExampleEpHooks(Utils::example_ep_info, hooks));
  ASSERT_NE(hooks->reset_saved_initializer_count, nullptr);
  ASSERT_NE(hooks->get_saved_initializer_count, nullptr);

  const ORTCHAR_T* internal_model_file = ORT_TSTR("testdata/mul_1.onnx");
  const ORTCHAR_T* external_model_file = ORT_TSTR("plugin_ep_weightless_mul_1_external_w.onnx");
  const ORTCHAR_T* external_data_file = ORT_TSTR("plugin_ep_weightless_mul_1_external_w.bin");
  const ORTCHAR_T* output_model_file = ORT_TSTR("plugin_ep_weightless_initializer_handling_ctx.onnx");
  ASSERT_NO_FATAL_FAILURE(WriteMulModelWithExternalInitializer(external_model_file, external_data_file));

  struct TestCase {
    const ORTCHAR_T* model_file;
    const char* weightless_mode;     // "ep.enable_weightless_mode", or nullptr if not set.
    const char* deprecated_option;   // "ep.enable_weightless", or nullptr if not set.
    int expected_ep_context_inputs;  // Inputs of the EPContext node: X, plus W if ORT provides it.
    uint64_t expected_saved_initializers;
  };
  const TestCase test_cases[] = {
      {internal_model_file, nullptr, nullptr, 1, 1},
      {internal_model_file, "0", nullptr, 1, 1},
      {internal_model_file, "1", nullptr, 2, 1},  // The internal W is still copied.
      {internal_model_file, "2", nullptr, 2, 0},
      {internal_model_file, nullptr, "1", 2, 0},  // The deprecated option uses this EP's earlier behavior (all).
      {external_model_file, "0", nullptr, 1, 1},
      {external_model_file, "1", nullptr, 2, 0},  // The external W is not copied.
      {external_model_file, "2", nullptr, 2, 0},
  };

  for (size_t i = 0; i < std::size(test_cases); ++i) {
    const TestCase& test_case = test_cases[i];

    std::unordered_map<std::string, std::string> ep_options;
    Ort::SessionOptions session_options;
    if (test_case.weightless_mode != nullptr) {
      session_options.AddConfigEntry(kOrtSessionOptionEpEnableWeightlessMode, test_case.weightless_mode);
    }
    if (test_case.deprecated_option != nullptr) {
      session_options.AddConfigEntry(kOrtSessionOptionEpEnableWeightless, test_case.deprecated_option);
    }
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    // Compile an EPContext model.
    {
      std::filesystem::remove(output_model_file);
      Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
      compile_options.SetFlags(OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED);
      compile_options.SetInputModelPath(test_case.model_file);
      compile_options.SetOutputModelPath(output_model_file);

      hooks->reset_saved_initializer_count();
      ASSERT_CXX_ORTSTATUS_OK(Ort::CompileModel(*ort_env, compile_options));
      ASSERT_EQ(hooks->get_saved_initializer_count(), test_case.expected_saved_initializers) << "test case " << i;

      ONNX_NAMESPACE::ModelProto compiled_model;
      ASSERT_NO_FATAL_FAILURE(LoadModelProtoFromFile(output_model_file, compiled_model));
      std::vector<const ONNX_NAMESPACE::NodeProto*> ep_context_nodes = GetEpContextNodes(compiled_model);
      ASSERT_EQ(ep_context_nodes.size(), 1u) << "test case " << i;
      ASSERT_EQ(ep_context_nodes[0]->input_size(), test_case.expected_ep_context_inputs) << "test case " << i;
    }

    // JIT: run the model and check the result.
    {
      hooks->reset_saved_initializer_count();
      ASSERT_NO_FATAL_FAILURE(RunMulModelWithPluginEp(test_case.model_file, session_options));
      ASSERT_EQ(hooks->get_saved_initializer_count(), test_case.expected_saved_initializers) << "test case " << i;
    }
  }

  // A Mul node with both an internal and an external initializer (and no graph inputs).
  const ORTCHAR_T* mixed_model_file = ORT_TSTR("plugin_ep_weightless_mul_mixed_initializers.onnx");
  const ORTCHAR_T* mixed_data_file = ORT_TSTR("plugin_ep_weightless_mul_mixed_initializers.bin");
  ASSERT_NO_FATAL_FAILURE(WriteMulModelWithInternalAndExternalInitializers(mixed_model_file, mixed_data_file));

  struct MixedTestCase {
    const char* weightless_mode;     // "ep.enable_weightless_mode", or nullptr if not set.
    int expected_ep_context_inputs;  // W and W_external if ORT provides them.
    uint64_t expected_saved_initializers;
  };
  const MixedTestCase mixed_test_cases[] = {
      {nullptr, 0, 2},  // Both initializers are dropped and copied.
      {"0", 0, 2},
      {"1", 2, 1},  // Only the internal W is copied; ORT provides W_external.
      {"2", 2, 0},
  };

  for (size_t i = 0; i < std::size(mixed_test_cases); ++i) {
    const MixedTestCase& test_case = mixed_test_cases[i];

    std::unordered_map<std::string, std::string> ep_options;
    Ort::SessionOptions session_options;
    // Prevent ORT from constant folding the Mul node, which only has initializer inputs.
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
    if (test_case.weightless_mode != nullptr) {
      session_options.AddConfigEntry(kOrtSessionOptionEpEnableWeightlessMode, test_case.weightless_mode);
    }
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    // Compile an EPContext model.
    {
      std::filesystem::remove(output_model_file);
      Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
      compile_options.SetFlags(OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED);
      compile_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
      compile_options.SetInputModelPath(mixed_model_file);
      compile_options.SetOutputModelPath(output_model_file);

      hooks->reset_saved_initializer_count();
      ASSERT_CXX_ORTSTATUS_OK(Ort::CompileModel(*ort_env, compile_options));
      ASSERT_EQ(hooks->get_saved_initializer_count(), test_case.expected_saved_initializers)
          << "mixed test case " << i;

      ONNX_NAMESPACE::ModelProto compiled_model;
      ASSERT_NO_FATAL_FAILURE(LoadModelProtoFromFile(output_model_file, compiled_model));
      std::vector<const ONNX_NAMESPACE::NodeProto*> ep_context_nodes = GetEpContextNodes(compiled_model);
      ASSERT_EQ(ep_context_nodes.size(), 1u) << "mixed test case " << i;
      ASSERT_EQ(ep_context_nodes[0]->input_size(), test_case.expected_ep_context_inputs) << "mixed test case " << i;
    }

    // JIT: run the model and check the result.
    {
      hooks->reset_saved_initializer_count();
      Ort::Session session(*ort_env, mixed_model_file, session_options);
      ASSERT_EQ(hooks->get_saved_initializer_count(), test_case.expected_saved_initializers)
          << "mixed test case " << i;

      std::array<const char*, 1> output_names{"Y"};
      std::vector<Ort::Value> ort_outputs = session.Run(Ort::RunOptions{nullptr}, nullptr, nullptr, 0,
                                                        output_names.data(), output_names.size());
      ASSERT_EQ(ort_outputs.size(), 1u);
      gsl::span<const float> output_span(ort_outputs[0].GetTensorData<float>(), 6);
      EXPECT_THAT(output_span, ::testing::ElementsAre(1, 4, 9, 16, 25, 36)) << "mixed test case " << i;
    }
  }

  // Clean up.
  std::filesystem::remove(output_model_file);
  std::filesystem::remove(external_model_file);
  std::filesystem::remove(external_data_file);
  std::filesystem::remove(mixed_model_file);
  std::filesystem::remove(mixed_data_file);
}

// Test that the weightless source model buffer is kept in copies of the session options: when the app clones them, and
// when ORT gives a plugin EP a copy (to set the deprecated "ep.enable_weightless" option).
TEST(OrtEpLibrary, PluginEp_WeightlessSourceModelBuffer_KeptInSessionOptionsCopies) {
  const char source_model[] = "source model bytes";
  const OrtEpApi& ep_api = Ort::GetEpApi();

  // Cloned by the app.
  {
    Ort::SessionOptions session_options;
    ASSERT_ORTSTATUS_OK(Ort::GetApi().SessionOptionsSetWeightlessSourceModelBuffer(session_options, source_model,
                                                                                   sizeof(source_model)));
    Ort::SessionOptions cloned_session_options = session_options.Clone();

    const void* data = nullptr;
    size_t length = 0;
    ASSERT_ORTSTATUS_OK(ep_api.SessionOptionsGetWeightlessSourceModelBuffer(cloned_session_options, &data, &length));
    EXPECT_EQ(data, static_cast<const void*>(source_model));
    EXPECT_EQ(length, sizeof(source_model));
  }

  // Copied by ORT for the plugin EP.
  {
    RegisteredEpDeviceUniquePtr example_ep;
    ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
    Ort::ConstEpDevice plugin_ep_device(example_ep.get());

    Utils::LoadExampleEpHooksPtr hooks;
    ASSERT_NO_FATAL_FAILURE(Utils::LoadExampleEpHooks(Utils::example_ep_info, hooks));
    ASSERT_NE(hooks->reset_weightless_source_model_buffer, nullptr);
    ASSERT_NE(hooks->get_weightless_source_model_buffer, nullptr);
    ASSERT_NE(hooks->get_enable_weightless_option, nullptr);

    std::unordered_map<std::string, std::string> ep_options;
    Ort::SessionOptions session_options;
    ASSERT_ORTSTATUS_OK(Ort::GetApi().SessionOptionsSetWeightlessSourceModelBuffer(session_options, source_model,
                                                                                   sizeof(source_model)));
    session_options.AddConfigEntry(kOrtSessionOptionEpEnableWeightlessMode, "1");
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    hooks->reset_weightless_source_model_buffer();
    Ort::Session session(*ort_env, ORT_TSTR("testdata/mul_1.onnx"), session_options);

    // The EP got a copy, since the deprecated option was set for it, and the copy has the buffer.
    ASSERT_EQ(hooks->get_enable_weightless_option(), 1);
    const void* data = nullptr;
    size_t length = 0;
    hooks->get_weightless_source_model_buffer(&data, &length);
    EXPECT_EQ(data, static_cast<const void*>(source_model));
    EXPECT_EQ(length, sizeof(source_model));
  }
}

// Test the "external_dependencies" metadata of compiled models, which ORT resolves from the compile options and from
// how the EP obtains the initializer data: ORT-provided initializers are copied into the compiled model, while an EP
// that drops them keeps references to the source model (internal initializers, OrtWeightlessSupport_ALL only) and to
// its external data files (external initializers).
TEST(OrtEpLibrary, PluginEp_WeightlessMode_ExternalDependencies) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  const ORTCHAR_T* internal_model_file = ORT_TSTR("testdata/mul_1.onnx");
  const ORTCHAR_T* external_model_file = ORT_TSTR("plugin_ep_external_dependencies_external_w.onnx");
  const ORTCHAR_T* external_data_file = ORT_TSTR("plugin_ep_external_dependencies_external_w.bin");
  const ORTCHAR_T* mixed_model_file = ORT_TSTR("plugin_ep_external_dependencies_mixed.onnx");
  const ORTCHAR_T* mixed_data_file = ORT_TSTR("plugin_ep_external_dependencies_mixed.bin");
  const ORTCHAR_T* output_model_file = ORT_TSTR("plugin_ep_external_dependencies_ctx.onnx");
  const ORTCHAR_T* output_data_file = ORT_TSTR("plugin_ep_external_dependencies_ctx.bin");
  ASSERT_NO_FATAL_FAILURE(WriteMulModelWithExternalInitializer(external_model_file, external_data_file));
  ASSERT_NO_FATAL_FAILURE(WriteMulModelWithInternalAndExternalInitializers(mixed_model_file, mixed_data_file));

  struct TestCase {
    const ORTCHAR_T* model_file;
    const char* weightless_mode;  // "ep.enable_weightless_mode", or nullptr if not set.
    bool ep_drops_initializers;   // The EP obtains the initializer data itself in weightless mode.
    bool external_initializers_file;
    bool embed_ep_context_binary;
    const char* expected_external_dependencies;
  };
  const TestCase test_cases[] = {
      {internal_model_file, nullptr, false, false, true, ""},
      // ORT-provided initializers are copied into the compiled model, or into an external initializers file.
      {internal_model_file, "2", false, false, true, ""},
      {internal_model_file, "2", false, true, true, "external_weights"},
      {external_model_file, "2", false, false, true, ""},
      // The EP keeps references to the initializers.
      {internal_model_file, "2", true, false, true, "source_model"},
      {external_model_file, "2", true, false, true, "external_weights"},
      {mixed_model_file, "2", true, false, true, "source_model;external_weights"},
      // In OrtWeightlessSupport_EXTERNAL_ONLY mode the EP copies the internal initializers.
      {internal_model_file, "1", true, false, true, ""},
      {mixed_model_file, "1", true, false, true, "external_weights"},
      // The EP context binary is stored outside the model (embed_mode = 0).
      {internal_model_file, nullptr, false, false, false, "ep_context_binary"},
      {mixed_model_file, "2", true, false, false, "source_model;external_weights;ep_context_binary"},
  };

  for (size_t i = 0; i < std::size(test_cases); ++i) {
    const TestCase& test_case = test_cases[i];
    std::filesystem::remove(output_model_file);
    std::filesystem::remove(output_data_file);

    std::unordered_map<std::string, std::string> ep_options;
    Ort::SessionOptions session_options;
    if (test_case.weightless_mode != nullptr) {
      session_options.AddConfigEntry(kOrtSessionOptionEpEnableWeightlessMode, test_case.weightless_mode);
    }
    if (test_case.ep_drops_initializers) {
      session_options.AddConfigEntry(kExampleEpTestWeightlessDropInitializers, "1");
    }
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetFlags(OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED);
    // The mixed model only has initializer inputs, so prevent constant folding.
    compile_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
    compile_options.SetInputModelPath(test_case.model_file);
    compile_options.SetOutputModelPath(output_model_file);
    compile_options.SetEpContextEmbedMode(test_case.embed_ep_context_binary);
    if (test_case.external_initializers_file) {
      compile_options.SetOutputModelExternalInitializersFile(output_data_file, 0);
    }
    ASSERT_CXX_ORTSTATUS_OK(Ort::CompileModel(*ort_env, compile_options));

    ONNX_NAMESPACE::ModelProto compiled_model;
    ASSERT_NO_FATAL_FAILURE(LoadModelProtoFromFile(output_model_file, compiled_model));
    ASSERT_EQ(GetModelMetadataValue(compiled_model, kOrtModelMetadata_ExternalDependencies),
              std::optional<std::string>(test_case.expected_external_dependencies))
        << "test case " << i;
  }

  // The deprecated "ep.enable_weightless" option does not select a mode, so ORT derives it from GetWeightlessSupport().
  // Here the EP only supports external initializers: the internal ones it obtains itself are copied, not referenced.
  struct DeprecatedOptionTestCase {
    const ORTCHAR_T* model_file;
    const char* ep_weightless_support;  // Returned by GetWeightlessSupport(), see kExampleEpTestWeightlessSupport.
    const char* expected_external_dependencies;
  };
  const std::string external_only = std::to_string(OrtWeightlessSupport_EXTERNAL_ONLY);
  const std::string all_or_external_only = std::to_string(OrtWeightlessSupport_ALL_OR_EXTERNAL_ONLY);
  const DeprecatedOptionTestCase deprecated_option_test_cases[] = {
      {internal_model_file, external_only.c_str(), ""},
      {mixed_model_file, external_only.c_str(), "external_weights"},
      // An EP that supports all initializers keeps the earlier behavior: weightless mode for all initializers.
      {mixed_model_file, all_or_external_only.c_str(), "source_model;external_weights"},
  };

  for (size_t i = 0; i < std::size(deprecated_option_test_cases); ++i) {
    const DeprecatedOptionTestCase& test_case = deprecated_option_test_cases[i];
    std::filesystem::remove(output_model_file);

    std::unordered_map<std::string, std::string> ep_options;
    Ort::SessionOptions session_options;
    session_options.AddConfigEntry(kOrtSessionOptionEpEnableWeightless, "1");
    session_options.AddConfigEntry(kExampleEpTestWeightlessDropInitializers, "1");
    session_options.AddConfigEntry(kExampleEpTestWeightlessSupport, test_case.ep_weightless_support);
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetFlags(OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED);
    compile_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
    compile_options.SetInputModelPath(test_case.model_file);
    compile_options.SetOutputModelPath(output_model_file);
    compile_options.SetEpContextEmbedMode(true);
    ASSERT_CXX_ORTSTATUS_OK(Ort::CompileModel(*ort_env, compile_options));

    ONNX_NAMESPACE::ModelProto compiled_model;
    ASSERT_NO_FATAL_FAILURE(LoadModelProtoFromFile(output_model_file, compiled_model));
    ASSERT_EQ(GetModelMetadataValue(compiled_model, kOrtModelMetadata_ExternalDependencies),
              std::optional<std::string>(test_case.expected_external_dependencies))
        << "deprecated option test case " << i;
  }

  // An EP built for a version without GetWeightlessSupport() (API version 28) may still handle weightless mode via its
  // own options, so ORT determines the dependencies for it too: from the selected mode, or for the deprecated option,
  // from the older "weightless_support" EP metadata ("all" for the example EP).
  for (const char* weightless_mode : {"2", static_cast<const char*>(nullptr)}) {
    std::filesystem::remove(output_model_file);

    std::unordered_map<std::string, std::string> ep_options;
    Ort::SessionOptions session_options;
    if (weightless_mode != nullptr) {
      session_options.AddConfigEntry(kOrtSessionOptionEpEnableWeightlessMode, weightless_mode);
    } else {
      session_options.AddConfigEntry(kOrtSessionOptionEpEnableWeightless, "1");
    }
    session_options.AddConfigEntry(kExampleEpTestWeightlessDropInitializers, "1");
    session_options.AddConfigEntry(kExampleEpTestOrtVersion, "28");
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetFlags(OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED);
    compile_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
    compile_options.SetInputModelPath(mixed_model_file);
    compile_options.SetOutputModelPath(output_model_file);
    compile_options.SetEpContextEmbedMode(true);
    ASSERT_CXX_ORTSTATUS_OK(Ort::CompileModel(*ort_env, compile_options));

    ONNX_NAMESPACE::ModelProto compiled_model;
    ASSERT_NO_FATAL_FAILURE(LoadModelProtoFromFile(output_model_file, compiled_model));
    ASSERT_EQ(GetModelMetadataValue(compiled_model, kOrtModelMetadata_ExternalDependencies),
              std::optional<std::string>("source_model;external_weights"))
        << "API version 28 EP, weightless mode " << (weightless_mode != nullptr ? weightless_mode : "deprecated");
  }

  // Clean up.
  for (const ORTCHAR_T* file : {external_model_file, external_data_file, mixed_model_file, mixed_data_file,
                                output_model_file, output_data_file}) {
    std::filesystem::remove(file);
  }
}

// Test that for the deprecated "ep.enable_weightless" option, when GetWeightlessSupport() reports several modes, ORT
// uses the older "weightless_support" EP metadata, which keeps the EP's behavior from before version 1.32, to determine
// the "external_dependencies" of the compiled model.
TEST(OrtEpLibrary, PluginEp_WeightlessMode_ExternalDependencies_DeprecatedOptionUsesLegacyMetadata) {
  Utils::LoadExampleEpHooksPtr hooks;
  ASSERT_NO_FATAL_FAILURE(Utils::LoadExampleEpHooks(Utils::example_ep_info, hooks));
  ASSERT_NE(hooks->set_legacy_weightless_support_metadata, nullptr);

  const ORTCHAR_T* mixed_model_file = ORT_TSTR("plugin_ep_legacy_metadata_mixed.onnx");
  const ORTCHAR_T* mixed_data_file = ORT_TSTR("plugin_ep_legacy_metadata_mixed.bin");
  const ORTCHAR_T* output_model_file = ORT_TSTR("plugin_ep_legacy_metadata_ctx.onnx");
  ASSERT_NO_FATAL_FAILURE(WriteMulModelWithInternalAndExternalInitializers(mixed_model_file, mixed_data_file));

  struct TestCase {
    const char* legacy_weightless_support;  // Older "weightless_support" EP metadata of the EP device.
    const char* expected_external_dependencies;
  };
  const TestCase test_cases[] = {
      // The EP's legacy behavior is external initializers only: it copies the internal initializers it obtains.
      {"external_only", "external_weights"},
      // The EP's legacy behavior is all initializers: it keeps references to the internal ones too.
      {"all", "source_model;external_weights"},
  };

  for (size_t i = 0; i < std::size(test_cases); ++i) {
    const TestCase& test_case = test_cases[i];

    // The metadata is set when the EP device is created, i.e., when the library is registered.
    hooks->set_legacy_weightless_support_metadata(test_case.legacy_weightless_support);
    auto restore_metadata = gsl::finally([&hooks]() { hooks->set_legacy_weightless_support_metadata(nullptr); });

    RegisteredEpDeviceUniquePtr example_ep;
    ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
    Ort::ConstEpDevice plugin_ep_device(example_ep.get());
    ASSERT_STREQ(plugin_ep_device.EpMetadata().GetValue(kOrtEpDevice_EpMetadataKey_WeightlessSupport),
                 test_case.legacy_weightless_support);

    std::filesystem::remove(output_model_file);
    std::unordered_map<std::string, std::string> ep_options;
    Ort::SessionOptions session_options;
    session_options.AddConfigEntry(kOrtSessionOptionEpEnableWeightless, "1");
    session_options.AddConfigEntry(kExampleEpTestWeightlessDropInitializers, "1");
    // GetWeightlessSupport() reports both modes, so it doesn't establish the legacy behavior.
    session_options.AddConfigEntry(kExampleEpTestWeightlessSupport,
                                   std::to_string(OrtWeightlessSupport_ALL_OR_EXTERNAL_ONLY).c_str());
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetFlags(OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED);
    compile_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
    compile_options.SetInputModelPath(mixed_model_file);
    compile_options.SetOutputModelPath(output_model_file);
    compile_options.SetEpContextEmbedMode(true);
    ASSERT_CXX_ORTSTATUS_OK(Ort::CompileModel(*ort_env, compile_options));

    ONNX_NAMESPACE::ModelProto compiled_model;
    ASSERT_NO_FATAL_FAILURE(LoadModelProtoFromFile(output_model_file, compiled_model));
    ASSERT_EQ(GetModelMetadataValue(compiled_model, kOrtModelMetadata_ExternalDependencies),
              std::optional<std::string>(test_case.expected_external_dependencies))
        << "test case " << i;
  }

  // Clean up.
  for (const ORTCHAR_T* file : {mixed_model_file, mixed_data_file, output_model_file}) {
    std::filesystem::remove(file);
  }
}

// Test SessionOptionsSetWeightlessSourceModelBuffer with valid and invalid inputs.
TEST(OrtEpLibrary, PluginEp_WeightlessSourceModelBuffer_Validation) {
  Ort::SessionOptions session_options;
  const auto& api = Ort::GetApi();

  // Valid buffer.
  {
    const char dummy_data[] = "dummy model bytes";
    OrtStatus* status = api.SessionOptionsSetWeightlessSourceModelBuffer(
        session_options, dummy_data, sizeof(dummy_data));
    ASSERT_EQ(status, nullptr);
  }

  // Null buffer should fail.
  {
    OrtStatus* status = api.SessionOptionsSetWeightlessSourceModelBuffer(
        session_options, nullptr, 100);
    ASSERT_NE(status, nullptr);
    ASSERT_EQ(api.GetErrorCode(status), ORT_INVALID_ARGUMENT);
    api.ReleaseStatus(status);
  }

  // Zero-length buffer should fail.
  {
    const char dummy_data[] = "data";
    OrtStatus* status = api.SessionOptionsSetWeightlessSourceModelBuffer(
        session_options, dummy_data, 0);
    ASSERT_NE(status, nullptr);
    ASSERT_EQ(api.GetErrorCode(status), ORT_INVALID_ARGUMENT);
    api.ReleaseStatus(status);
  }
}

// Test that weightless mode returns an error when the EP does not support it.
// The virtual GPU EP is compiled with ORT_API_VERSION >= 29 but reports no weightless EP metadata and does not set
// GetWeightlessSupport.
TEST(OrtEpLibrary, PluginEp_WeightlessMode_ErrorWhenEpDoesNotSupport) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_virt_gpu_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  const ORTCHAR_T* input_model_file = ORT_TSTR("testdata/add_mul_add.onnx");
  const ORTCHAR_T* output_model_file = ORT_TSTR("plugin_ep_weightless_error_test.onnx");

  auto compile = [&](bool use_deprecated_option) {
    std::filesystem::remove(output_model_file);

    std::unordered_map<std::string, std::string> ep_options;
    Ort::SessionOptions session_options;
    if (use_deprecated_option) {
      session_options.AddConfigEntry(kOrtSessionOptionEpEnableWeightless, "1");
    }
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetInputModelPath(input_model_file);
    compile_options.SetOutputModelPath(output_model_file);
    if (!use_deprecated_option) {
      compile_options.SetWeightlessMode(OrtWeightlessSupport_EXTERNAL_ONLY);
    }
    return Ort::CompileModel(*ort_env, compile_options);
  };

  // A selected mode is checked against the EP metadata before the EP is created.
  {
    auto status = compile(/*use_deprecated_option*/ false);
    ASSERT_FALSE(status.IsOK());
    ASSERT_EQ(status.GetErrorCode(), ORT_EP_FAIL);
    ASSERT_THAT(status.GetErrorMessage(), testing::HasSubstr("Weightless mode 'external_only' requested"));
    ASSERT_THAT(status.GetErrorMessage(), testing::HasSubstr("(no weightless EP metadata)"));
  }

  // The deprecated option keeps its previous behavior: the check happens in Compile().
  {
    auto status = compile(/*use_deprecated_option*/ true);
    ASSERT_FALSE(status.IsOK());
    ASSERT_EQ(status.GetErrorCode(), ORT_NOT_IMPLEMENTED);
    ASSERT_THAT(status.GetErrorMessage(), testing::HasSubstr("does not implement GetWeightlessSupport"));
  }

  // Clean up.
  std::filesystem::remove(output_model_file);
}

// Test loading a compiled model without registering the required EP with the session.
// We expect to get an explicit error that says that an EPContext node generated by "example_ep"
// was not assigned to the appropriate EP.
TEST(OrtEpLibrary, PluginEp_ErrorWhenLoadEPContextModel_WithoutRequiredEp) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  // Create a compiled model for the example EP.
  const ORTCHAR_T* compiled_model_file = ORT_TSTR("plugin_ep_compiled_test_errorwhenloadwithoutep.onnx");
  {
    const ORTCHAR_T* input_model_file = ORT_TSTR("testdata/mul_1.onnx");
    std::filesystem::remove(compiled_model_file);

    Ort::SessionOptions session_options;
    std::unordered_map<std::string, std::string> ep_options;

    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetFlags(OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED);
    compile_options.SetInputModelPath(input_model_file);
    compile_options.SetOutputModelPath(compiled_model_file);

    ASSERT_CXX_ORTSTATUS_OK(Ort::CompileModel(*ort_env, compile_options));
    ASSERT_TRUE(std::filesystem::exists(compiled_model_file));
  }

  // Create a session without the plugin EP and expect an error.
  {
    Ort::SessionOptions session_options;

    try {
      Ort::Session session(*ort_env, compiled_model_file, session_options);
      FAIL() << "Expected error when loading compiled model without the necessary EP";
    } catch (const Ort::Exception& e) {
      std::string error_msg = e.what();
      std::string_view expected_msg_prefix =
          "EPContext node generated by 'example_ep' is not compatible with any execution provider "
          "added to the session.";
      std::string_view expected_session_eps = "[CPUExecutionProvider]";

      EXPECT_TRUE(error_msg.find(expected_msg_prefix) != std::string::npos &&
                  error_msg.find(expected_session_eps) != std::string::npos)
          << "Error should mention EPContext node's required EP and the available EPs:\n"
          << error_msg;
    }
  }

  std::filesystem::remove(compiled_model_file);
}

// Generate an EPContext model with a plugin EP that uses a virtual GPU.
TEST(OrtEpLibrary, PluginEp_VirtGpu_GenEpContextModel) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_virt_gpu_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  {
    const ORTCHAR_T* input_model_file = ORT_TSTR("testdata/add_mul_add.onnx");
    const ORTCHAR_T* output_model_file = ORT_TSTR("plugin_ep_virt_gpu_add_mul_add_ctx.onnx");
    std::filesystem::remove(output_model_file);

    // Create session with example plugin EP
    Ort::SessionOptions session_options;
    std::unordered_map<std::string, std::string> ep_options;

    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    // Create model compilation options from the session options.
    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetFlags(OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED);
    compile_options.SetInputModelPath(input_model_file);
    compile_options.SetOutputModelPath(output_model_file);

    // Compile the model.
    ASSERT_CXX_ORTSTATUS_OK(Ort::CompileModel(*ort_env, compile_options));
    // Make sure the compiled model was generated.
    ASSERT_TRUE(std::filesystem::exists(output_model_file));
  }
}

// Test that compatibility info is written to compiled model metadata
TEST(OrtEpLibrary, PluginEp_CompatibilityInfo_WrittenToMetadata) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  const ORTCHAR_T* input_model_file = ORT_TSTR("testdata/mul_1.onnx");
  const ORTCHAR_T* output_model_file = ORT_TSTR("plugin_ep_compat_test.onnx");
  std::filesystem::remove(output_model_file);

  // Compile the model
  {
    Ort::SessionOptions session_options;
    std::unordered_map<std::string, std::string> ep_options;
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetFlags(OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED);
    compile_options.SetInputModelPath(input_model_file);
    compile_options.SetOutputModelPath(output_model_file);

    ASSERT_CXX_ORTSTATUS_OK(Ort::CompileModel(*ort_env, compile_options));
    ASSERT_TRUE(std::filesystem::exists(output_model_file));
  }

  // Load the compiled model and check metadata for compatibility info
  {
    Ort::SessionOptions session_options;
    // Need to add the EP to handle EPContext nodes
    std::unordered_map<std::string, std::string> ep_options;
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    Ort::Session session(*ort_env, output_model_file, session_options);
    Ort::AllocatorWithDefaultOptions allocator;

    // Check that the model has EP compatibility metadata
    Ort::ModelMetadata metadata = session.GetModelMetadata();
    auto custom_metadata_keys = metadata.GetCustomMetadataMapKeysAllocated(allocator);

    // Check for the exact metadata key for this EP: "ep_compatibility_info.example_ep"
    const std::string expected_key = std::string(kOrtModelMetadata_EpCompatibilityInfoPrefix) + "example_ep";

    bool found_compatibility_key = false;
    for (const auto& key : custom_metadata_keys) {
      std::string key_str(key.get());
      if (key_str == expected_key) {
        found_compatibility_key = true;
        break;
      }
    }
    ASSERT_TRUE(found_compatibility_key) << "Expected metadata key '" << expected_key << "' in compiled model";

    // Verify the compatibility value contains expected EP information
    auto value = metadata.LookupCustomMetadataMapAllocated(expected_key.c_str(), allocator);
    ASSERT_NE(value.get(), nullptr);
    std::string compatibility_value = value.get();
    ASSERT_GT(compatibility_value.length(), 0) << "Compatibility info should not be empty";

    // Validate the compatibility string format and values
    // Format: "example_ep;version=0.1.0;ort_api_version=<ORT_API_VERSION>;..."
    std::string expected_compatibility_info = "example_ep;version=0.1.0;ort_api_version=" +
                                              std::to_string(ORT_API_VERSION);
    EXPECT_TRUE(compatibility_value.starts_with(expected_compatibility_info));
  }

  std::filesystem::remove(output_model_file);
}

// Test loading a compiled model validates compatibility successfully
TEST(OrtEpLibrary, PluginEp_CompatibilityInfo_ValidatedOnLoad) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  const ORTCHAR_T* input_model_file = ORT_TSTR("testdata/mul_1.onnx");
  const ORTCHAR_T* compiled_model_file = ORT_TSTR("plugin_ep_compat_validate.onnx");
  std::filesystem::remove(compiled_model_file);

  // Step 1: Compile the model
  {
    Ort::SessionOptions session_options;
    std::unordered_map<std::string, std::string> ep_options;
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetFlags(OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED);
    compile_options.SetInputModelPath(input_model_file);
    compile_options.SetOutputModelPath(compiled_model_file);

    ASSERT_CXX_ORTSTATUS_OK(Ort::CompileModel(*ort_env, compile_options));
    ASSERT_TRUE(std::filesystem::exists(compiled_model_file));
  }

  // Step 2: Load the compiled model with the same EP - should succeed
  // The EP should validate compatibility and return OPTIMAL status
  {
    Ort::SessionOptions session_options;
    std::unordered_map<std::string, std::string> ep_options;
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    // This should not throw - EP should validate compatibility as OPTIMAL
    ASSERT_NO_THROW(Ort::Session session(*ort_env, compiled_model_file, session_options));
  }

  std::filesystem::remove(compiled_model_file);
}

// Test that loading a compiled model with ep_context_enable=1 returns an error.
// This is an invalid configuration: the user is asking to generate EP context from a model
// that already contains EPContext nodes.
TEST(OrtEpLibrary, PluginEp_Error_LoadCompiledModelWithEpContextEnabled) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  const ORTCHAR_T* input_model_file = ORT_TSTR("testdata/mul_1.onnx");
  const ORTCHAR_T* compiled_model_file = ORT_TSTR("plugin_ep_recompile_test.onnx");
  std::filesystem::remove(compiled_model_file);

  // Step 1: Compile the original model (CompileModel API implicitly generates EPContext nodes)
  {
    Ort::SessionOptions session_options;
    std::unordered_map<std::string, std::string> ep_options;
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetFlags(OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED);
    compile_options.SetInputModelPath(input_model_file);
    compile_options.SetOutputModelPath(compiled_model_file);

    ASSERT_CXX_ORTSTATUS_OK(Ort::CompileModel(*ort_env, compile_options));
    ASSERT_TRUE(std::filesystem::exists(compiled_model_file));
  }

  // Step 2: Attempt to load the compiled model with ep.context_enable=1 - should fail
  {
    Ort::SessionOptions session_options;
    session_options.AddConfigEntry(kOrtSessionOptionEpContextEnable, "1");  // Request EP context generation
    std::unordered_map<std::string, std::string> ep_options;
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    // Loading a compiled model with ep_context_enable=1 should fail
    try {
      Ort::Session session(*ort_env, compiled_model_file, session_options);
      FAIL() << "Expected error when loading compiled model with ep_context_enable=1";
    } catch (const Ort::Exception& e) {
      std::string error_msg = e.what();
      // Verify error message mentions the issue
      EXPECT_TRUE(error_msg.find("EPContext") != std::string::npos ||
                  error_msg.find("already") != std::string::npos ||
                  error_msg.find("re-compile") != std::string::npos)
          << "Error should mention EPContext or re-compilation: " << error_msg;
    }
  }

  std::filesystem::remove(compiled_model_file);
}

// Test that EPContext inference returns expected "not implemented" error.
// This documents that the example EP does not fully support EPContext execution.
TEST(OrtEpLibrary, PluginEp_EpContextInference_NotImplemented) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  const ORTCHAR_T* input_model_file = ORT_TSTR("testdata/mul_1.onnx");
  const ORTCHAR_T* compiled_model_file = ORT_TSTR("plugin_ep_inference_test.onnx");
  std::filesystem::remove(compiled_model_file);

  // Step 1: Compile the model with EP context enabled
  {
    Ort::SessionOptions session_options;
    std::unordered_map<std::string, std::string> ep_options;
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetFlags(OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED);
    compile_options.SetInputModelPath(input_model_file);
    compile_options.SetOutputModelPath(compiled_model_file);

    ASSERT_CXX_ORTSTATUS_OK(Ort::CompileModel(*ort_env, compile_options));
    ASSERT_TRUE(std::filesystem::exists(compiled_model_file));
  }

  // Step 2: Load compiled model and attempt inference - should fail with clear error
  {
    Ort::SessionOptions session_options;
    std::unordered_map<std::string, std::string> ep_options;
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    Ort::Session session(*ort_env, compiled_model_file, session_options);

    // Prepare inputs - mul_1.onnx has input X of shape [3,2]
    std::vector<float> input_x = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    std::vector<int64_t> input_shape = {3, 2};

    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    Ort::Value input_x_tensor = Ort::Value::CreateTensor<float>(
        memory_info, input_x.data(), input_x.size(),
        input_shape.data(), input_shape.size());

    const char* input_names[] = {"X"};
    const char* output_names[] = {"Y"};
    std::vector<Ort::Value> input_tensors;
    input_tensors.push_back(std::move(input_x_tensor));

    // Inference should fail with NOT_IMPLEMENTED - verify exception content
    try {
      auto outputs = session.Run(Ort::RunOptions{nullptr},
                                 input_names, input_tensors.data(), input_tensors.size(),
                                 output_names, 1);
      FAIL() << "Expected exception for EPContext inference, but Run() succeeded";
    } catch (const Ort::Exception& e) {
      std::string msg = e.what();
      // Verify error mentions the limitation
      EXPECT_TRUE(msg.find("not implemented") != std::string::npos ||
                  msg.find("NOT_IMPLEMENTED") != std::string::npos ||
                  msg.find("EPContext") != std::string::npos)
          << "Expected NOT_IMPLEMENTED or EPContext in error, got: " << msg;
    }
  }

  std::filesystem::remove(compiled_model_file);
}

// Uses the original compiling approach with session option configs (instead of explicit compile API).
// Test that ORT does not overwrite an output model if it already exists.
// Notably, this tests the case in which ORT automatically generates the output model name.
TEST(OrtEpLibrary, PluginEp_GenEpContextModel_ErrorOutputModelExists_AutoGenOutputModelName) {
  const ORTCHAR_T* input_model_file = ORT_TSTR("testdata/mul_1.onnx");
  const ORTCHAR_T* expected_output_model_file = ORT_TSTR("testdata/mul_1_ctx.onnx");
  std::filesystem::remove(expected_output_model_file);

  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());
  std::unordered_map<std::string, std::string> ep_options;

  // Compile a model and let ORT set the output model name. This should succeed.
  {
    Ort::SessionOptions so;
    so.AddConfigEntry(kOrtSessionOptionEpContextEnable, "1");
    // Don't specify an output model path to let ORT automatically generate it!
    // so.AddConfigEntry(kOrtSessionOptionEpContextFilePath, "");

    so.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    Ort::Session session(*ort_env, input_model_file, so);
    ASSERT_TRUE(std::filesystem::exists(expected_output_model_file));  // check compiled model was generated.
  }

  auto modify_time_1 = std::filesystem::last_write_time(expected_output_model_file);

  // Try compiling the model again. ORT should return an error because the output model already exists.
  // Original compiled model should not be modified.
  {
    Ort::SessionOptions so;
    so.AddConfigEntry(kOrtSessionOptionEpContextEnable, "1");
    // Don't specify an output model path to let ORT automatically generate it!
    // so.AddConfigEntry(kOrtSessionOptionEpContextFilePath, "");

    so.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    try {
      Ort::Session session(*ort_env, input_model_file, so);
      FAIL();  // Should not get here!
    } catch (const Ort::Exception& excpt) {
      ASSERT_EQ(excpt.GetOrtErrorCode(), ORT_FAIL);
      ASSERT_THAT(excpt.what(),
                  testing::HasSubstr("exists already. "
                                     "Please remove the EP context model if you want to re-generate it."));

      ASSERT_TRUE(std::filesystem::exists(expected_output_model_file));
      auto modify_time_2 = std::filesystem::last_write_time(expected_output_model_file);
      ASSERT_TRUE(modify_time_2 == modify_time_1);  // Check that file was not modified
    }
  }

  std::filesystem::remove(expected_output_model_file);
}

// Test that EPContext generation and inference work correctly when non-ASCII Unicode characters
// appear in both the model file path and the EPContext output path.
TEST(OrtEpLibrary, PluginEp_GenEpContextModel_UnicodePath) {
  namespace fs = std::filesystem;

  // Set up a Unicode working directory and model path (U+4E2D U+6587, "中文").
  const fs::path unicode_dir{fs::path(u8"\u4e2d\u6587")};
  fs::remove_all(unicode_dir);
  fs::create_directories(unicode_dir);
  auto cleanup = gsl::finally([&unicode_dir] {
    std::error_code ec;
    fs::remove_all(unicode_dir, ec);
  });

  const fs::path input_model = unicode_dir / fs::path(u8"\u4e2d\u6587.onnx");
  const fs::path output_model = unicode_dir / fs::path(u8"\u4e2d\u6587_ctx.onnx");

  fs::copy_file(ORT_TSTR("testdata/mul_1.onnx"), input_model, fs::copy_options::overwrite_existing);
  fs::remove(output_model);

  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());
  std::unordered_map<std::string, std::string> ep_options;

  // Convert the Unicode output path to a UTF-8 string for the session config entry.
  // ep_context_options.cc must correctly convert this back to a wide path on Windows.
  const auto u8str = output_model.u8string();
  const std::string utf8_output_path(u8str.begin(), u8str.end());

  // Generate EPContext model.
  {
    Ort::SessionOptions session_options;
    session_options.AddConfigEntry(kOrtSessionOptionEpContextEnable, "1");
    session_options.AddConfigEntry(kOrtSessionOptionEpContextFilePath, utf8_output_path.c_str());
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    Ort::Session session(*ort_env, input_model.c_str(), session_options);
    ASSERT_TRUE(fs::exists(output_model)) << "EPContext not created at: " << utf8_output_path;
  }
}

// Test that a model with zero graph inputs can be compiled into an EPContext model and reloaded.
// The compiled EPContext node will have 0 inputs, exercising the EPContext schema change
// that allows min_input=0.
TEST(OrtEpLibrary, PluginEp_GenEpContextModel_ZeroInputModel) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  const ORTCHAR_T* output_model_file = ORT_TSTR("plugin_ep_zero_input_ctx.onnx");
  std::filesystem::remove(output_model_file);
  auto cleanup = gsl::finally([&]() { std::filesystem::remove(output_model_file); });

  // Build a model with 0 graph inputs.
  const std::string model_bytes = BuildZeroInputMulModelBytes();

  // Compile the model with the example EP.
  {
    Ort::SessionOptions session_options;
    std::unordered_map<std::string, std::string> ep_options;
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetInputModelFromBuffer(model_bytes.data(), model_bytes.size());
    compile_options.SetOutputModelPath(output_model_file);
    compile_options.SetEpContextEmbedMode(true);

    ASSERT_CXX_ORTSTATUS_OK(Ort::CompileModel(*ort_env, compile_options));
    ASSERT_TRUE(std::filesystem::exists(output_model_file));
  }

  // Verify the compiled model has an EPContext node with 0 inputs.
  ONNX_NAMESPACE::ModelProto compiled_model;
  ASSERT_NO_FATAL_FAILURE(LoadModelProtoFromFile(output_model_file, compiled_model));

  auto ep_context_nodes = GetEpContextNodes(compiled_model);
  ASSERT_GE(ep_context_nodes.size(), 1u);

  // The EPContext node replacing the Mul (whose inputs were both initializers) should have 0 inputs.
  EXPECT_EQ(ep_context_nodes[0]->input_size(), 0)
      << "EPContext node from a zero-input model should have 0 inputs";

  // Reload the compiled model into a session to verify graph validation passes.
  {
    Ort::SessionOptions session_options;
    std::unordered_map<std::string, std::string> ep_options;
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    ASSERT_NO_THROW(Ort::Session session(*ort_env, output_model_file, session_options))
        << "Loading a compiled model with a 0-input EPContext node should succeed";
  }
}

// Test that inference works correctly when non-ASCII Unicode characters appear in the model file path.
TEST(OrtEpLibrary, PluginEp_Inference_UnicodePath) {
  namespace fs = std::filesystem;

  const fs::path unicode_dir{fs::path(u8"\u4e2d\u6587")};
  fs::remove_all(unicode_dir);
  fs::create_directories(unicode_dir);
  auto cleanup = gsl::finally([&unicode_dir] {
    std::error_code ec;
    fs::remove_all(unicode_dir, ec);
  });

  const fs::path input_model = unicode_dir / fs::path(u8"\u4e2d\u6587.onnx");
  fs::copy_file(ORT_TSTR("testdata/mul_1.onnx"), input_model, fs::copy_options::overwrite_existing);

  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());
  std::unordered_map<std::string, std::string> ep_options;

  Ort::SessionOptions session_options;
  session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);
  RunMulModelWithPluginEp(input_model.c_str(), session_options);
}

TEST(OrtEpLibrary, KernelPluginEp_Inference) {
  RegisteredEpDeviceUniquePtr example_kernel_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_kernel_registry_info,
                                                         example_kernel_ep));
  Ort::ConstEpDevice plugin_ep_device(example_kernel_ep.get());

  // Run model with squeeze, mul, and relu nodes.
  // No sharing of pre-packed weights.
  {
    std::unordered_map<std::string, std::string> ep_options;
    Ort::SessionOptions session_options;

    session_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");  // Fail if any node assigned to CPU EP.
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);
    ASSERT_NO_FATAL_FAILURE(RunSqueezeMulReluModel(session_options));
  }

  // Run model with squeeze, mul, and relu nodes.
  // Enable sharing of pre-packed weights.
  {
    std::unordered_map<std::string, std::string> ep_options = {{"enable_prepack_weight_sharing", "1"}};
    Ort::SessionOptions session_options;

    session_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");  // Fail if any node assigned to CPU EP
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);
    ASSERT_NO_FATAL_FAILURE(RunSqueezeMulReluModel(session_options));
  }

  // Run model with sub, mul, sub.
  // No sharing of pre-packed weights.
  {
    Ort::SessionOptions session_options;
    std::unordered_map<std::string, std::string> ep_options;

    session_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");  // Fail if any node assigned to CPU EP
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);
    ASSERT_NO_FATAL_FAILURE(RunSubMulSubModel(session_options));
  }

  // Run model with sub, mul, sub.
  // Enable sharing of pre-packed weights.
  {
    std::unordered_map<std::string, std::string> ep_options = {{"enable_prepack_weight_sharing", "1"}};
    Ort::SessionOptions session_options;

    session_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");  // Fail if any node assigned to CPU EP
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);
    ASSERT_NO_FATAL_FAILURE(RunSubMulSubModel(session_options));
  }
}

TEST(OrtEpLibrary, KernelPluginEp_ControlFlow_If) {
  RegisteredEpDeviceUniquePtr example_kernel_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_kernel_registry_info,
                                                         example_kernel_ep));
  Ort::ConstEpDevice plugin_ep_device(example_kernel_ep.get());

  // Run model with If and Mul ops.
  // No sharing of pre-packed weights.
  {
    std::unordered_map<std::string, std::string> ep_options;
    Ort::SessionOptions session_options;

    session_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");  // Fail if any node assigned to CPU EP.
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);
    ASSERT_NO_FATAL_FAILURE(RunIfMulModel(session_options, /*if_condition*/ true));
    ASSERT_NO_FATAL_FAILURE(RunIfMulModel(session_options, /*if_condition*/ false));
  }

  // Run model with If and Mul ops.
  // Enable sharing of pre-packed weights.
  {
    std::unordered_map<std::string, std::string> ep_options = {{"enable_prepack_weight_sharing", "1"}};
    Ort::SessionOptions session_options;

    session_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");  // Fail if any node assigned to CPU EP
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);
    ASSERT_NO_FATAL_FAILURE(RunIfMulModel(session_options, /*if_condition*/ true));
    ASSERT_NO_FATAL_FAILURE(RunIfMulModel(session_options, /*if_condition*/ false));
  }
}

TEST(OrtEpLibrary, KernelPluginEp_ControlFlow_Loop) {
  RegisteredEpDeviceUniquePtr example_kernel_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_kernel_registry_info,
                                                         example_kernel_ep));
  Ort::ConstEpDevice plugin_ep_device(example_kernel_ep.get());

  // Run model with Loop and Sub ops.
  // No sharing of pre-packed weights.
  {
    std::unordered_map<std::string, std::string> ep_options;
    Ort::SessionOptions session_options;

    session_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");  // Fail if any node assigned to CPU EP
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);
    ASSERT_NO_FATAL_FAILURE(RunLoopSubOneModel(session_options));
  }

  // Run model with Loop and Sub ops.
  // Enable sharing of pre-packed weights.
  {
    std::unordered_map<std::string, std::string> ep_options = {{"enable_prepack_weight_sharing", "1"}};
    Ort::SessionOptions session_options;

    session_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");  // Fail if any node assigned to CPU EP
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);
    ASSERT_NO_FATAL_FAILURE(RunLoopSubOneModel(session_options));
  }
}

TEST(OrtEpLibrary, KernelPluginEp_ControlFlow_Scan) {
  RegisteredEpDeviceUniquePtr example_kernel_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_kernel_registry_info,
                                                         example_kernel_ep));
  Ort::ConstEpDevice plugin_ep_device(example_kernel_ep.get());

  // Run model with Scan and Mul ops.
  // No sharing of pre-packed weights.
  {
    std::unordered_map<std::string, std::string> ep_options;
    Ort::SessionOptions session_options;

    session_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");  // Fail if any node assigned to CPU EP
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);
    ASSERT_NO_FATAL_FAILURE(RunScanMulModel(session_options));
  }

  // Run model with Scan and Mul ops.
  // Enable sharing of pre-packed weights.
  {
    std::unordered_map<std::string, std::string> ep_options = {{"enable_prepack_weight_sharing", "1"}};
    Ort::SessionOptions session_options;

    session_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");  // Fail if any node assigned to CPU EP
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);
    ASSERT_NO_FATAL_FAILURE(RunScanMulModel(session_options));
  }
}

enum class ProfilingMode {
  Session,
  Run
};

// Runs a model with profiling enabled (at the session or run level) and verifies the example kernel
// EP's profiling events appear in the output.
void RunKernelPluginEpProfilingTest(ProfilingMode mode) {
  RegisteredEpDeviceUniquePtr example_kernel_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_kernel_registry_info,
                                                         example_kernel_ep));
  Ort::ConstEpDevice plugin_ep_device(example_kernel_ep.get());

  std::unordered_map<std::string, std::string> ep_options;
  Ort::SessionOptions session_options;
  session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

  const ORTCHAR_T* profile_prefix = mode == ProfilingMode::Session ? ORT_TSTR("plugin_ep_session_profiling_test")
                                                                   : ORT_TSTR("plugin_ep_run_profiling_test");

  if (mode == ProfilingMode::Session) {
    session_options.EnableProfiling(profile_prefix);
  }

  Ort::Session session(*ort_env, ORT_TSTR("testdata/if_mul.onnx"), session_options);

  // Create inputs.
  Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
  std::array<int64_t, 1> a_shape = {1};
  std::array<int64_t, 2> b_shape = {3, 2};

  std::array<bool, 1> a_data = {true};
  std::array<float, 6> b_data = {2.f, 3.f, 4.f, -5.f, 6.f, 7.f};

  std::vector<Ort::Value> ort_inputs{};
  ort_inputs.emplace_back(
      Ort::Value::CreateTensor<bool>(memory_info, a_data.data(), a_data.size(), a_shape.data(), a_shape.size()));
  ort_inputs.emplace_back(
      Ort::Value::CreateTensor<float>(memory_info, b_data.data(), b_data.size(), b_shape.data(), b_shape.size()));

  std::array ort_input_names{"A", "B"};
  std::array output_names{"C"};

  // Run the model.
  Ort::RunOptions run_options;

  if (mode == ProfilingMode::Run) {
    run_options.EnableProfiling(profile_prefix);
  }

  session.Run(run_options, ort_input_names.data(), ort_inputs.data(),
              ort_inputs.size(), output_names.data(), output_names.size());

  // Get the profile file path.
  std::filesystem::path profile_file_path;

  if (mode == ProfilingMode::Session) {
    Ort::AllocatorWithDefaultOptions allocator;
    Ort::AllocatedStringPtr profile_file = session.EndProfilingAllocated(allocator);
    profile_file_path = profile_file.get();
  } else {
    // The APIs for run-profiling do not support retrieving the name of the actual profile file
    // generated by ORT, so find it by prefix in the current directory.
    std::filesystem::file_time_type newest_time{};
    bool found_profile_file = false;

    for (const auto& entry : std::filesystem::directory_iterator(ORT_TSTR("."))) {
      auto filename = entry.path().filename().native();
      if (filename.starts_with(profile_prefix) && filename.ends_with(ORT_TSTR(".json"))) {
        auto current_time = std::filesystem::last_write_time(entry.path());

        if (!found_profile_file || current_time > newest_time) {
          newest_time = current_time;
          profile_file_path = entry.path();
          found_profile_file = true;
        }
      }
    }

    ASSERT_TRUE(found_profile_file) << "Could not find run profile with prefix '"
                                    << profile_prefix << "' in current directory";
  }

  auto cleanup_profile_file = gsl::finally([&profile_file_path] {
    std::error_code ec;
    std::filesystem::remove(profile_file_path, ec);
    if (ec) {
      std::cerr << ec.message() << std::endl;
    }
  });

  std::ifstream profile(profile_file_path);
  ASSERT_TRUE(profile.is_open()) << "Could not open profile file: " << profile_file_path;

  std::string content(std::istreambuf_iterator<char>{profile}, std::istreambuf_iterator<char>{});
  profile.close();

  const auto profile_json = nlohmann::json::parse(content);

  // Find EP's event entry inside the profile
  const char* ep_event_name = "ExampleKernelEp_Mul";
  nlohmann::json ep_event_entry;

  for (const auto& profile_entry : profile_json) {
    if (profile_entry.is_object() && profile_entry.contains("name")) {
      if (profile_entry["name"] == ep_event_name) {
        ep_event_entry = profile_entry;
        break;
      }
    }
  }
  ASSERT_TRUE(ep_event_entry.is_object() && ep_event_entry.size() > 0)
      << "Did not find EP expected event entry '" << ep_event_name << "'. Profile contents: " << content;
  ASSERT_EQ(ep_event_entry["cat"], "Kernel") << ep_event_entry;
  ASSERT_TRUE(ep_event_entry.contains("ts")) << ep_event_entry;
  ASSERT_TRUE(ep_event_entry.contains("dur")) << ep_event_entry;
  ASSERT_TRUE(ep_event_entry.contains("args")) << ep_event_entry;
  ASSERT_TRUE(ep_event_entry["args"].contains("parent_name")) << ep_event_entry;

  // Check the expected ORT parent event's name.
  std::string parent_event_name = ep_event_entry["args"]["parent_name"];

  if (mode == ProfilingMode::Session) {
    ASSERT_TRUE(parent_event_name.starts_with("mul_"));
    ASSERT_TRUE(parent_event_name.ends_with("_kernel_time"));
  } else /*if (mode == ProfilingMode::Run)*/ {
    // TODO: Fix run profilers because they do not profile nested subgraphs (e.g., branches of If operator).
    // Currently, this will incorrectly report that "if_kernel" is the parent, but it should be the Mul within the
    // if branch.

    // ASSERT_TRUE(parent_event_name.starts_with("mul_"));
    // ASSERT_TRUE(parent_event_name.ends_with("_kernel_time"));
  }

  // Find the EP event's parent ORT entry
  nlohmann::json parent_ort_entry;

  for (const auto& profile_entry : profile_json) {
    if (profile_entry.is_object() && profile_entry.contains("name")) {
      if (profile_entry["name"] == parent_event_name) {
        parent_ort_entry = profile_entry;
        break;
      }
    }
  }

  ASSERT_TRUE(parent_ort_entry.is_object() && parent_ort_entry.size() > 0)
      << "Did not find expected parent ORT event entry '" << parent_event_name << "'. Profile contents " << content;
  ASSERT_TRUE(parent_ort_entry.contains("ts"));
  ASSERT_TRUE(parent_ort_entry.contains("dur"));

  // Check that the parent ORT event's interval completely encompasses the EP event's interval.
  int64_t ep_start = ep_event_entry["ts"].get<int64_t>();
  int64_t ep_end = ep_start + ep_event_entry["dur"].get<int64_t>();
  int64_t parent_start = parent_ort_entry["ts"].get<int64_t>();
  int64_t parent_end = parent_start + parent_ort_entry["dur"].get<int64_t>();
  EXPECT_GE(ep_start, parent_start);
  EXPECT_LE(ep_end, parent_end);
}

TEST(OrtEpLibrary, KernelPluginEp_SessionProfiling) {
  RunKernelPluginEpProfilingTest(ProfilingMode::Session);
}

TEST(OrtEpLibrary, KernelPluginEp_RunProfiling) {
  RunKernelPluginEpProfilingTest(ProfilingMode::Run);
}

// Creates a session with the example plugin EP and runs a model with a single Costom_Mul node.
// Uses AppendExecutionProvider_V2 to append the example plugin EP to the session.
TEST(OrtEpLibrary, PluginEp_Custom_Op_Inference_With_Explicit_Ep) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  // Create session with example plugin EP
  Ort::SessionOptions session_options;
  std::unordered_map<std::string, std::string> ep_options;
  session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

  RunCustomMulModelWithPluginEp(session_options);
}

// Creates a session with the example plugin EP and runs a model with a single Costom_Mul node.
// Uses the PREFER_CPU policy to append the example plugin EP to the session.
TEST(OrtEpLibrary, PluginEp_Custom_Op_Inference_With_Prefer_Cpu) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  {
    // PREFER_CPU pick our example EP over ORT CPU EP. TODO: Actually assert this.
    Ort::SessionOptions session_options;
    session_options.SetEpSelectionPolicy(OrtExecutionProviderDevicePolicy_PREFER_CPU);
    RunCustomMulModelWithPluginEp(session_options);
  }
}

// Tests the GetHardwareDeviceEpIncompatibilityDetails C API with the example plugin EP.
// The example plugin EP supports CPU devices, so this test verifies that a CPU device
// is reported as compatible (reasons_bitmask == 0).
TEST(OrtEpLibrary, PluginEp_CpuDevice_ReturnsCompatible) {
  const OrtApi* api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
  ASSERT_NE(api, nullptr);

  OrtEnv* env = static_cast<OrtEnv*>(*ort_env);

  // Register the example plugin EP
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));

  // Get all hardware devices
  size_t num_hw_devices = 0;
  ASSERT_ORTSTATUS_OK(api->GetNumHardwareDevices(env, &num_hw_devices));
  ASSERT_GT(num_hw_devices, 0u);
  std::vector<const OrtHardwareDevice*> hw_devices(num_hw_devices);
  ASSERT_ORTSTATUS_OK(api->GetHardwareDevices(env, hw_devices.data(), num_hw_devices));

  // Find a CPU device using the public accessor
  const OrtHardwareDevice* cpu_device = nullptr;
  for (size_t i = 0; i < num_hw_devices; ++i) {
    if (api->HardwareDevice_Type(hw_devices[i]) == OrtHardwareDeviceType_CPU) {
      cpu_device = hw_devices[i];
      break;
    }
  }
  ASSERT_NE(cpu_device, nullptr) << "No CPU device found";

  // Check compatibility - ExampleEP supports CPU, so should return no incompatibility reasons
  OrtDeviceEpIncompatibilityDetails* details = nullptr;
  ASSERT_ORTSTATUS_OK(api->GetHardwareDeviceEpIncompatibilityDetails(env, Utils::example_ep_info.registration_name.c_str(),
                                                                     cpu_device, &details));
  ASSERT_NE(details, nullptr);

  // Verify compatible (no incompatibility reasons)
  uint32_t reasons_bitmask = 0xFFFFFFFF;
  ASSERT_ORTSTATUS_OK(api->DeviceEpIncompatibilityDetails_GetReasonsBitmask(details, &reasons_bitmask));
  EXPECT_EQ(reasons_bitmask, 0u) << "CPU device should be compatible with example_plugin_ep";

  int32_t error_code = -1;
  ASSERT_ORTSTATUS_OK(api->DeviceEpIncompatibilityDetails_GetErrorCode(details, &error_code));
  EXPECT_EQ(error_code, 0);

  api->ReleaseDeviceEpIncompatibilityDetails(details);
}

// Tests the GetHardwareDeviceEpIncompatibilityDetails C API with the example plugin EP.
// The example plugin EP only supports CPU devices, so this test verifies that a GPU device
// is reported as incompatible (reasons_bitmask != 0).
TEST(OrtEpLibrary, PluginEp_GpuDevice_ReturnsInCompatible) {
  const OrtApi* api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
  ASSERT_NE(api, nullptr);

  OrtEnv* env = static_cast<OrtEnv*>(*ort_env);

  // Register the regular example plugin EP (CPU-only)
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));

  // Get all hardware devices
  size_t num_hw_devices = 0;
  ASSERT_ORTSTATUS_OK(api->GetNumHardwareDevices(env, &num_hw_devices));
  ASSERT_GT(num_hw_devices, 0u);
  std::vector<const OrtHardwareDevice*> hw_devices(num_hw_devices);
  ASSERT_ORTSTATUS_OK(api->GetHardwareDevices(env, hw_devices.data(), num_hw_devices));

  // Find a GPU device using the public accessor
  const OrtHardwareDevice* gpu_device = nullptr;
  for (size_t i = 0; i < num_hw_devices; ++i) {
    if (api->HardwareDevice_Type(hw_devices[i]) == OrtHardwareDeviceType_GPU) {
      gpu_device = hw_devices[i];
      break;
    }
  }

  if (gpu_device == nullptr) {
    // GPU device not found, early exit
    GTEST_SKIP() << "No GPU device found";
  }

  // Check compatibility - ExampleEP only supports CPU, so GPU should return incompatibility reasons
  OrtDeviceEpIncompatibilityDetails* details = nullptr;
  ASSERT_ORTSTATUS_OK(api->GetHardwareDeviceEpIncompatibilityDetails(env, Utils::example_ep_info.registration_name.c_str(),
                                                                     gpu_device, &details));
  ASSERT_NE(details, nullptr);

  // Verify incompatible (should have incompatibility reasons)
  uint32_t reasons_bitmask = 0;
  ASSERT_ORTSTATUS_OK(api->DeviceEpIncompatibilityDetails_GetReasonsBitmask(details, &reasons_bitmask));
  EXPECT_NE(reasons_bitmask, 0u) << "GPU device should be incompatible with example_plugin_ep (CPU-only)";

  api->ReleaseDeviceEpIncompatibilityDetails(details);
}

TEST(OrtEpLibrary, CompilingPluginEp_MultiSubgraphs_DuplicateMetaDefIdBug) {
  // Test a fix to a bug that incorrectly assigned duplicate MetaDef IDs to fused nodes
  // that live in different GraphViews (e.g., in different branches of an If node).
  //
  // The test model graph does the following computation:
  //   if (A) { C = Mul(B, 2.0) }
  //   else { C = Mul(B, 3) }
  //   return C
  //
  // The example plugin EP should support and execute both Mul nodes (as compiled fused nodes).
  // However, the bug (in PluginExecutionProvider::GetCapability) assigned the same MetaDef ID
  // to both compiled Mul nodes, which caused session creation to fail with error:
  //
  //   > Failed to add kernel for example_ep_9433721956998717990_0 example_ep example_ep:
  //     Conflicting with a registered kernel with op versions. the since version is: 1
  //
  // The fix was to use the same instance of `ModelMetadefIdGenerator` across all calls to
  // PluginExecutionProvider::GetCapability(). This ensures that the MetaDef IDs are unique.
  RegisteredEpDeviceUniquePtr example_kernel_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info,
                                                         example_kernel_ep));
  Ort::ConstEpDevice plugin_ep_device(example_kernel_ep.get());

  std::unordered_map<std::string, std::string> ep_options;
  Ort::SessionOptions session_options;

  session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);
  ASSERT_NO_FATAL_FAILURE(RunIfMulModel(session_options, /*if_condition*/ true));
}

TEST(OrtEpLibrary, PluginEp_Sync) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  // Create session with example plugin EP
  Ort::SessionOptions session_options;
  std::unordered_map<std::string, std::string> ep_options;
  session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

  Utils::LoadExampleEpHooksPtr example_ep_hooks;
  ASSERT_NO_FATAL_FAILURE(Utils::LoadExampleEpHooks(Utils::example_ep_info, example_ep_hooks));
  ASSERT_NE(example_ep_hooks->reset_sync_count, nullptr);
  ASSERT_NE(example_ep_hooks->get_sync_count, nullptr);

  example_ep_hooks->reset_sync_count();

  RunMulModelWithPluginEpUsingIOBinding(session_options);

  ASSERT_EQ(example_ep_hooks->get_sync_count(), 1) << "Expected Sync to be called once during inference";
}

TEST(OrtApi, KernelContextGetPreallocatedOutputContract) {
  const OrtApi* api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
  ASSERT_NE(api->KernelContext_GetPreallocatedOutput, nullptr);

  auto expect_rejected = [&](OrtStatus* status) {
    ASSERT_NE(status, nullptr);
    const OrtErrorCode code = api->GetErrorCode(status);
    EXPECT_TRUE(code == ORT_INVALID_ARGUMENT) << code;
    api->ReleaseStatus(status);
  };

  // Null arguments are rejected, and a failed call leaves the out parameter untouched.
  OrtValue* const sentinel_value = reinterpret_cast<OrtValue*>(static_cast<uintptr_t>(1));
  OrtValue* sentinel = sentinel_value;
  expect_rejected(api->KernelContext_GetPreallocatedOutput(nullptr, 0, &sentinel));
  EXPECT_EQ(sentinel, sentinel_value);

  expect_rejected(api->KernelContext_GetPreallocatedOutput(nullptr, 0, nullptr));
}
}  // namespace test
}  // namespace onnxruntime
