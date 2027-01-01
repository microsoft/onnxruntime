// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Every device allocation a CUDA kernel makes during Run() has to be tagged with the run's stream, so
// that a stream aware arena does not reuse the memory while work on that stream is still queued. These
// tests run small models against a StreamRecordingCudaAllocator to check that.

// The minimal CUDA build registers none of these kernels, so the nodes would not run on the CUDA EP.
#if !defined(USE_CUDA_MINIMAL)

#include "gtest/gtest.h"

#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime_api.h>

#include "core/common/logging/logging.h"
#include "core/common/logging/sinks/clog_sink.h"
#include "core/common/span_utils.h"
#include "core/framework/allocator.h"
#include "core/framework/TensorSeq.h"
#include "core/graph/graph.h"
#include "core/graph/onnx_protobuf.h"
#include "core/session/allocator_adapters.h"
#include "core/session/environment.h"
#include "core/session/onnxruntime_session_options_config_keys.h"

#include "test/providers/cuda/stream_recording_cuda_allocator.h"
#include "test/unittest_util/framework_test_utils.h"
#include "test/util/include/asserts.h"
#include "test/util/include/default_providers.h"
#include "test/util/include/inference_session_wrapper.h"

namespace onnxruntime {
namespace test {

namespace {

void AddFloatValueInfo(ONNX_NAMESPACE::ValueInfoProto* vi, const char* name,
                       std::initializer_list<int64_t> dims) {
  vi->set_name(name);
  auto* tensor_type = vi->mutable_type()->mutable_tensor_type();
  tensor_type->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  auto* shape = tensor_type->mutable_shape();
  for (int64_t dim : dims) {
    shape->add_dim()->set_dim_value(dim);
  }
}

// The element shape is left unset: it is whatever the sequence ops infer, and declaring one here
// would only give graph resolution a chance to disagree with that.
void AddFloatSequenceValueInfo(ONNX_NAMESPACE::ValueInfoProto* vi, const char* name) {
  vi->set_name(name);
  vi->mutable_type()->mutable_sequence_type()->mutable_elem_type()->mutable_tensor_type()->set_elem_type(
      ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
}

// Single Softmax node over X[2,3,4]. With opset >= 13 the kernel transposes `axis` to the innermost
// dim first, and that transpose is what allocates the two intermediates; when `axis` is already the
// innermost dim the kernel works in place on the input and output and allocates nothing.
std::string BuildSoftmaxModelBytes(int64_t axis) {
  ONNX_NAMESPACE::ModelProto model;
  model.set_ir_version(ONNX_NAMESPACE::IR_VERSION);
  auto* opset = model.add_opset_import();
  opset->set_domain("");
  opset->set_version(13);

  auto* graph = model.mutable_graph();
  graph->set_name("softmax_stream_allocation");
  AddFloatValueInfo(graph->add_input(), "X", {2, 3, 4});
  AddFloatValueInfo(graph->add_output(), "Y", {2, 3, 4});

  auto* node = graph->add_node();
  node->set_name("softmax");
  node->set_op_type("Softmax");
  node->add_input("X");
  node->add_output("Y");
  auto* attr = node->add_attribute();
  attr->set_name("axis");
  attr->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_INT);
  attr->set_i(axis);

  return model.SerializeAsString();
}

// SequenceConstruct copies A and B, SequenceInsert copies C and the two elements it carries over, and
// SequenceErase copies the two it keeps.
//
// `with_identity` appends an Identity over the sequence and makes that the graph output. IdentityOp
// copies the elements only if its output does not alias its input, and the planner never aliases a
// graph output.
std::string BuildSequenceModelBytes(bool with_identity) {
  ONNX_NAMESPACE::ModelProto model;
  model.set_ir_version(ONNX_NAMESPACE::IR_VERSION);
  auto* opset = model.add_opset_import();
  opset->set_domain("");
  opset->set_version(17);

  auto* graph = model.mutable_graph();
  graph->set_name("sequence_stream_allocation");
  AddFloatValueInfo(graph->add_input(), "A", {2, 3});
  AddFloatValueInfo(graph->add_input(), "B", {2, 3});
  AddFloatValueInfo(graph->add_input(), "C", {2, 3});
  AddFloatValueInfo(graph->add_output(), "Y", {2, 3});
  AddFloatSequenceValueInfo(graph->add_output(), with_identity ? "S3" : "S2");

  // Scalar int64 positions. Both are CPU inputs in the CUDA kernel defs, so they never reach the
  // device allocator being recorded.
  auto add_position = [graph](const char* name, int64_t value) {
    auto* init = graph->add_initializer();
    init->set_name(name);
    init->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
    init->add_int64_data(value);
  };
  add_position("erase_pos", 0);
  add_position("at_pos", 1);

  auto add_node = [graph](const char* name, const char* op_type,
                          std::initializer_list<const char*> inputs, const char* output) {
    auto* node = graph->add_node();
    node->set_name(name);
    node->set_op_type(op_type);
    for (const char* input : inputs) {
      node->add_input(input);
    }
    node->add_output(output);
  };

  add_node("construct", "SequenceConstruct", {"A", "B"}, "S0");   // [A, B]
  add_node("insert", "SequenceInsert", {"S0", "C"}, "S1");        // [A, B, C]
  add_node("erase", "SequenceErase", {"S1", "erase_pos"}, "S2");  // [B, C]
  add_node("at", "SequenceAt", {"S2", "at_pos"}, "Y");            // C
  if (with_identity) {
    add_node("identity", "Identity", {"S2"}, "S3");  // [B, C]
  }

  return model.SerializeAsString();
}

}  // namespace

class CudaKernelStreamAllocationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
      GTEST_SKIP() << "No CUDA device available";
    }

    // A private environment: registering a shared allocator is process wide, and the recorder must
    // not be handed to any other test's session.
    auto logging_manager = std::make_unique<logging::LoggingManager>(
        std::unique_ptr<logging::ISink>(new logging::CLogSink()), logging::Severity::kWARNING, false,
        logging::LoggingManager::InstanceType::Temporal);
    ASSERT_STATUS_OK(Environment::Create(std::move(logging_manager), env_));

    const OrtDevice device = DefaultCudaExecutionProvider()->GetOrtDeviceByMemType(OrtMemTypeDefault);
    recorder_ = std::make_shared<StreamRecordingCudaAllocator>(device);
    ort_allocator_ = std::make_unique<OrtAllocatorImplWrappingIAllocator>(AllocatorPtr(recorder_));
    ASSERT_STATUS_OK(env_->RegisterAllocator(ort_allocator_.get()));
  }

  // Loads `model_bytes` onto the CUDA EP with the recorder as the device allocator, resets the
  // recorder so only Run() is counted, runs it once, and returns the fetches. Requires every device
  // allocation made by the run to be tagged with one and the same stream.
  void RunRecorded(const std::string& model_bytes, const NameMLValMap& feeds,
                   const std::vector<std::string>& output_names, std::vector<OrtValue>& fetches) {
    SessionOptions so;
    so.session_logid = "CudaKernelStreamAllocation";
    // Keep the graph as written, and keep every tensor an individual allocation: the memory pattern
    // planner would otherwise satisfy them out of one pre-planned block and hide the counts.
    so.graph_optimization_level = TransformerLevel::Default;
    so.enable_mem_pattern = false;
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsConfigUseEnvAllocators, "1"));

    InferenceSessionWrapper session(so, *env_);
    ASSERT_STATUS_OK(session.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
    ASSERT_STATUS_OK(session.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
    ASSERT_STATUS_OK(session.Initialize());

    // A node that fell back to the CPU EP would allocate nothing on the device and make the
    // assertions below vacuously true.
    for (const auto& node : session.GetGraph().Nodes()) {
      if (node.OpType() == "MemcpyFromHost" || node.OpType() == "MemcpyToHost") {
        continue;
      }
      ASSERT_EQ(node.GetExecutionProviderType(), onnxruntime::kCudaExecutionProvider)
          << "Node '" << node.Name() << "' (" << node.OpType() << ") was not assigned to the CUDA EP.";
    }

    recorder_->Reset();
    ASSERT_STATUS_OK(session.Run(feeds, output_names, &fetches));

    ASSERT_EQ(recorder_->untagged_allocs, 0) << recorder_->UntaggedSummary();
    ASSERT_EQ(recorder_->reserve_allocs, 0);
    for (Stream* stream : recorder_->streams) {
      ASSERT_NE(stream, nullptr);
      ASSERT_EQ(stream, recorder_->streams.front());
    }
  }

  static OrtValue CpuInput(std::vector<float>& data, std::initializer_list<int64_t> dims) {
    OrtValue value;
    CreateMLValue<float>(AsSpan(dims), data.data(), OrtMemoryInfo(), &value);
    return value;
  }

  static std::vector<float> ReadTensor(const Tensor& tensor) {
    auto span = tensor.DataAsSpan<float>();
    return std::vector<float>(span.begin(), span.end());
  }

  static std::vector<float> ReadFetch(const OrtValue& value) { return ReadTensor(value.Get<Tensor>()); }

  static std::vector<float> ReadSeqElement(const OrtValue& value, size_t index) {
    return ReadTensor(value.Get<TensorSeq>().Get(index));
  }

  std::shared_ptr<StreamRecordingCudaAllocator> recorder_;
  std::unique_ptr<OrtAllocatorImplWrappingIAllocator> ort_allocator_;
  // Declared last so it is destroyed first, before the allocator it holds a reference to.
  std::unique_ptr<Environment> env_;
};

// The difference to a run with the axis already innermost has to be exactly the transpose scratch and
// the intermediate output.
TEST_F(CudaKernelStreamAllocationTest, SoftmaxTransposeIntermediatesAreOnTheRunStream) {
  std::vector<float> x_data(24);
  for (size_t i = 0; i < x_data.size(); ++i) {
    x_data[i] = static_cast<float>(i);
  }

  NameMLValMap feeds;
  feeds.emplace("X", CpuInput(x_data, {2, 3, 4}));
  const std::vector<std::string> output_names{"Y"};

  // axis == rank - 1: no transpose, so the kernel allocates no intermediates at all.
  std::vector<OrtValue> baseline_fetches;
  ASSERT_NO_FATAL_FAILURE(RunRecorded(BuildSoftmaxModelBytes(/*axis*/ 2), feeds, output_names, baseline_fetches));
  const int baseline_tagged = recorder_->stream_allocs;

  std::vector<OrtValue> fetches;
  ASSERT_NO_FATAL_FAILURE(RunRecorded(BuildSoftmaxModelBytes(/*axis*/ 1), feeds, output_names, fetches));
  EXPECT_EQ(recorder_->stream_allocs, baseline_tagged + 2)
      << "The transposed Softmax path should add exactly two stream tagged allocations - the "
         "transpose scratch and the intermediate output.";

  // X[b,i,j] == b*12 + i*4 + j, so along axis 1 every one of the 8 columns holds {0,4,8} plus a
  // constant and softmaxes to the same three increasing values that sum to 1.
  const std::vector<float> y = ReadFetch(fetches[0]);
  ASSERT_EQ(y.size(), static_cast<size_t>(24));
  for (int b = 0; b < 2; ++b) {
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 4; ++j) {
        EXPECT_NEAR(y[b * 12 + i * 4 + j], y[i * 4], 1e-6f) << "at [" << b << "," << i << "," << j << "]";
      }
    }
  }
  EXPECT_NEAR(y[0] + y[4] + y[8], 1.0f, 1e-5f);
  EXPECT_LT(y[0], y[4]);
  EXPECT_LT(y[4], y[8]);
}

// The element copies in SequenceConstruct, SequenceInsert, SequenceErase and IdentityOp.
TEST_F(CudaKernelStreamAllocationTest, SequenceElementCopiesAreOnTheRunStream) {
  std::vector<float> a_data{1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
  std::vector<float> b_data{10.f, 20.f, 30.f, 40.f, 50.f, 60.f};
  std::vector<float> c_data{100.f, 200.f, 300.f, 400.f, 500.f, 600.f};

  NameMLValMap feeds;
  feeds.emplace("A", CpuInput(a_data, {2, 3}));
  feeds.emplace("B", CpuInput(b_data, {2, 3}));
  feeds.emplace("C", CpuInput(c_data, {2, 3}));

  // Without Identity: 2 (construct) + 3 (insert) + 2 (erase) element copies, plus the graph's own
  // tensors. The exact total depends on how the inputs reach the device, so the baseline is
  // measured rather than predicted, and only the floor the element copies establish is asserted.
  const std::vector<std::string> baseline_names{"Y", "S2"};
  std::vector<OrtValue> baseline_fetches;
  ASSERT_NO_FATAL_FAILURE(
      RunRecorded(BuildSequenceModelBytes(/*with_identity*/ false), feeds, baseline_names, baseline_fetches));
  ASSERT_GE(recorder_->stream_allocs, 7);
  const int baseline_tagged = recorder_->stream_allocs;

  const std::vector<std::string> output_names{"Y", "S3"};
  std::vector<OrtValue> fetches;
  ASSERT_NO_FATAL_FAILURE(
      RunRecorded(BuildSequenceModelBytes(/*with_identity*/ true), feeds, output_names, fetches));
  // A zero delta would mean Identity's output was aliased after all and its copy loop never ran.
  EXPECT_EQ(recorder_->stream_allocs, baseline_tagged + 2)
      << "The Identity node should add exactly one stream tagged allocation per sequence element.";

  // SequenceAt(1) of [B, C] is C, and the sequence output is [B, C] either way.
  EXPECT_EQ(ReadFetch(fetches[0]), c_data);
  ASSERT_EQ(fetches[1].Get<TensorSeq>().Size(), static_cast<size_t>(2));
  EXPECT_EQ(ReadSeqElement(fetches[1], 0), b_data);
  EXPECT_EQ(ReadSeqElement(fetches[1], 1), c_data);
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(USE_CUDA_MINIMAL)
