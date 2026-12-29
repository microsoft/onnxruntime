// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

#include "gtest/gtest.h"

#include "core/framework/allocator.h"
#include "core/framework/data_transfer.h"
#include "core/framework/execution_provider.h"
#include "core/framework/kernel_registry.h"
#include "core/framework/op_kernel.h"
#include "core/framework/stream_handles.h"
#include "core/graph/onnx_protobuf.h"
#include "core/providers/cpu/controlflow/if.h"
#include "core/session/inference_session.h"
#include "test/test_environment.h"
#include "test/unittest_util/framework_test_utils.h"
#include "test/util/include/asserts.h"

#if defined(ORT_ENABLE_STREAM)

namespace onnxruntime {
namespace test {
namespace {

// An EP that records device work on its stream and runs it when the stream is flushed, like a GPU EP.
// Its device memory is host memory so the test can check it, but ORT treats it as non-CPU memory.
// It uses the WebGPU EP type because ORT runs the subgraphs of a control flow node itself only for built-in EP types
// and plugin EPs. The device has its own vendor id so no other data transfer claims its copies.
constexpr const char* kDeferredWorkExecutionProvider = kWebGpuExecutionProvider;
const OrtDevice kDeferredWorkDevice{OrtDevice::GPU, OrtDevice::MemType::DEFAULT, 0x5EED, 0};

class DeferredWorkStream : public Stream {
 public:
  DeferredWorkStream(const OrtDevice& device, size_t& num_late_copies_from_host)
      : Stream(nullptr, device), num_late_copies_from_host_{num_late_copies_from_host} {}

  void Enqueue(std::function<void()> work) { pending_work_.push_back(std::move(work)); }

  void EnqueueCopyFromHost(std::function<void()> work) {
    Enqueue(std::move(work));
    has_pending_copy_from_host_ = true;
  }

  void Flush() override {
    for (auto& work : pending_work_) {
      work();
    }
    pending_work_.clear();
    has_pending_copy_from_host_ = false;
  }

  Status CleanUpOnRunEnd() override {
    if (has_pending_copy_from_host_) {
      ++num_late_copies_from_host_;
    }
    Flush();
    return Status::OK();
  }

 private:
  std::vector<std::function<void()>> pending_work_;
  bool has_pending_copy_from_host_ = false;
  size_t& num_late_copies_from_host_;
};

DeferredWorkStream& AsDeferredWorkStream(Stream& stream) {
  ORT_ENFORCE(stream.GetDevice() == kDeferredWorkDevice, "Unexpected stream device ", stream.GetDevice().ToString());
  return static_cast<DeferredWorkStream&>(stream);
}

// A new buffer holds stale data. A buffer allocated on a stream is cleared on that stream, so a write that is not
// ordered on the stream can be overwritten by the clear. Like a GPU allocator, it keeps freed buffers alive while
// work recorded on a stream may still use them. This test allocator keeps them until it is destroyed.
class DeferredWorkAllocator : public IAllocator {
 public:
  DeferredWorkAllocator()
      : IAllocator(OrtMemoryInfo("DeferredWork", OrtAllocatorType::OrtDeviceAllocator, kDeferredWorkDevice)) {}

  ~DeferredWorkAllocator() override {
    for (void* p : freed_) {
      std::free(p);
    }
  }

  void* Alloc(size_t size) override {
    void* p = std::malloc(size);
    ORT_ENFORCE(p != nullptr || size == 0, "Allocation failed.");
    if (p != nullptr) {
      std::memset(p, 0x7F, size);
    }
    return p;
  }

  void Free(void* p) override {
    std::lock_guard<std::mutex> lock{mutex_};
    freed_.push_back(p);
  }

  bool IsStreamAware() const override { return true; }

  void* AllocOnStream(size_t size, Stream* stream) override {
    void* p = Alloc(size);
    if (stream != nullptr && p != nullptr) {
      AsDeferredWorkStream(*stream).Enqueue([p, size]() { std::memset(p, 0, size); });
    }
    return p;
  }

 private:
  std::mutex mutex_;
  std::vector<void*> freed_;
};

class DeferredWorkDataTransfer : public IDataTransfer {
 public:
  explicit DeferredWorkDataTransfer(size_t& num_streamless_copies) : num_streamless_copies_{num_streamless_copies} {}

  bool CanCopy(const OrtDevice& src_device, const OrtDevice& dst_device) const override {
    return (src_device == kDeferredWorkDevice && dst_device.Type() == OrtDevice::CPU) ||
           (src_device.Type() == OrtDevice::CPU && dst_device == kDeferredWorkDevice);
  }

  // Without a stream the copy runs now, ahead of any work that is still pending on a stream.
  Status CopyTensor(const Tensor& src, Tensor& dst) const override {
    ++num_streamless_copies_;
    std::memcpy(dst.MutableDataRaw(), src.DataRaw(), src.SizeInBytes());
    return Status::OK();
  }

  // A copy on a stream runs in stream order when the stream is flushed. A write from the host captures the source
  // bytes now, so the host buffer can be released after this returns.
  Status CopyTensorAsync(const Tensor& src, Tensor& dst, Stream& stream) const override {
    auto& deferred_work_stream = AsDeferredWorkStream(stream);
    void* dst_data = dst.MutableDataRaw();
    const size_t size = src.SizeInBytes();
    if (src.Location().device == kDeferredWorkDevice) {
      const void* src_data = src.DataRaw();
      deferred_work_stream.Enqueue([src_data, dst_data, size]() { std::memcpy(dst_data, src_data, size); });
    } else {
      const auto* src_bytes = static_cast<const std::byte*>(src.DataRaw());
      std::vector<std::byte> bytes(src_bytes, src_bytes + size);
      deferred_work_stream.EnqueueCopyFromHost([bytes = std::move(bytes), dst_data]() {
        std::memcpy(dst_data, bytes.data(), bytes.size());
      });
    }
    return Status::OK();
  }

 private:
  size_t& num_streamless_copies_;
};

// Abs on the test EP. Like a GPU kernel, it records its work on the node's stream.
class DeferredAbs final : public OpKernel {
 public:
  explicit DeferredAbs(const OpKernelInfo& info) : OpKernel(info) {}

  Status Compute(OpKernelContext* context) const override {
    Stream* stream = context->GetComputeStream();
    ORT_RETURN_IF(stream == nullptr, "DeferredAbs expects a stream.");
    const auto& input = context->RequiredInput<Tensor>(0);
    auto& output = context->RequiredOutput(0, input.Shape());
    const float* input_data = input.Data<float>();
    float* output_data = output.MutableData<float>();
    const size_t size = static_cast<size_t>(input.Shape().Size());
    AsDeferredWorkStream(*stream).Enqueue([input_data, output_data, size]() {
      for (size_t i = 0; i < size; ++i) {
        output_data[i] = std::abs(input_data[i]);
      }
    });
    return Status::OK();
  }
};

// Runs Abs and If nodes. The nodes in the If branches fall back to the CPU EP.
class DeferredWorkExecutionProvider : public IExecutionProvider {
 public:
  DeferredWorkExecutionProvider() : IExecutionProvider{kDeferredWorkExecutionProvider, kDeferredWorkDevice} {}

  std::shared_ptr<KernelRegistry> GetKernelRegistry() const override {
    static std::shared_ptr<KernelRegistry> registry = []() {
      auto kernel_registry = std::make_shared<KernelRegistry>();
      ORT_THROW_IF_ERROR(kernel_registry->Register(KernelCreateInfo(
          KernelDefBuilder()
              .SetName("Abs")
              .SetDomain(kOnnxDomain)
              .SinceVersion(13)
              .Provider(kDeferredWorkExecutionProvider)
              .TypeConstraint("T", DataTypeImpl::GetTensorType<float>())
              .Build(),
          [](FuncManager&, const OpKernelInfo& info, std::unique_ptr<OpKernel>& out) -> Status {
            out = std::make_unique<DeferredAbs>(info);
            return Status::OK();
          })));
      ORT_THROW_IF_ERROR(kernel_registry->Register(KernelCreateInfo(
          KernelDefBuilder()
              .SetName("If")
              .SetDomain(kOnnxDomain)
              .SinceVersion(13)
              .Provider(kDeferredWorkExecutionProvider)
              .InputMemoryType(OrtMemTypeCPUInput, 0)
              .TypeConstraint("B", DataTypeImpl::GetTensorType<bool>())
              .TypeConstraint("V", DataTypeImpl::AllFixedSizeTensorTypes())
              .Build(),
          [](FuncManager&, const OpKernelInfo& info, std::unique_ptr<OpKernel>& out) -> Status {
            out = std::make_unique<If>(info);
            return Status::OK();
          })));
      return kernel_registry;
    }();
    return registry;
  }

  std::unique_ptr<IDataTransfer> GetDataTransfer() const override {
    return std::make_unique<DeferredWorkDataTransfer>(num_streamless_copies_);
  }

  std::vector<AllocatorPtr> CreatePreferredAllocators() override {
    return {std::make_shared<DeferredWorkAllocator>()};
  }

  void RegisterStreamHandlers(IStreamCommandHandleRegistry& registry, AllocatorMap&) const override {
    registry.RegisterCreateStreamFn(OrtDevice::GPU, [this](const OrtDevice& device) {
      return std::make_unique<DeferredWorkStream>(device, num_late_copies_from_host_);
    });
  }

  size_t NumStreamlessCopies() const { return num_streamless_copies_; }

  // The number of runs that ended with a copy from host memory still pending.
  size_t NumLateCopiesFromHost() const { return num_late_copies_from_host_; }

 private:
  mutable size_t num_streamless_copies_ = 0;
  mutable size_t num_late_copies_from_host_ = 0;
};

constexpr int64_t kNumElements = 6;

void SetFloatVectorType(ONNX_NAMESPACE::ValueInfoProto& value_info, const std::string& name, bool static_shape) {
  value_info.set_name(name);
  auto* tensor_type = value_info.mutable_type()->mutable_tensor_type();
  tensor_type->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  auto* dim = tensor_type->mutable_shape()->add_dim();
  if (static_shape) {
    dim->set_dim_value(kNumElements);
  } else {
    dim->set_dim_param("N");
  }
}

const std::vector<float> kThenConstant{1.f, -2.f, 3.f, -4.f, 5.f, -6.f};
const std::vector<float> kElseConstant{-10.f, 20.f, -30.f, 40.f, -50.f, 60.f};

enum class BranchKind {
  // Neg(constant). Only the branch output is copied at the subgraph boundary.
  kConstant,
  // Neg(x_abs), with x_abs computed on the test EP. The branch input is copied too.
  kEpValue,
  // Loop { Neg(x_abs) }. The Loop runs on CPU, and x_abs is copied at the Loop body boundary.
  kNestedLoopBody,
  // As kNestedLoopBody, but the branch also has Abs(x_abs) on the test EP.
  kEpValueAndNestedLoopBody,
};

bool HasNestedLoop(BranchKind kind) {
  return kind == BranchKind::kNestedLoopBody || kind == BranchKind::kEpValueAndNestedLoopBody;
}

void AddNode(ONNX_NAMESPACE::GraphProto& graph, const std::string& op_type, const std::vector<std::string>& inputs,
             const std::string& output) {
  auto* node = graph.add_node();
  node->set_name(output + "_node");
  node->set_op_type(op_type);
  for (const auto& input : inputs) {
    node->add_input(input);
  }
  node->add_output(output);
}

ONNX_NAMESPACE::AttributeProto& AddGraphAttribute(ONNX_NAMESPACE::NodeProto& node, const std::string& name) {
  auto* attribute = node.add_attribute();
  attribute->set_name(name);
  attribute->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_GRAPH);
  attribute->mutable_g()->set_name(name);
  return *attribute;
}

void SetScalarType(ONNX_NAMESPACE::ValueInfoProto& value_info, const std::string& name, int32_t elem_type) {
  value_info.set_name(name);
  auto* tensor_type = value_info.mutable_type()->mutable_tensor_type();
  tensor_type->set_elem_type(elem_type);
  tensor_type->mutable_shape();
}

// Adds output = Loop(1, true) { scan_output = Neg(input) }, which has shape {1, N}.
void AddLoopWithNegBody(ONNX_NAMESPACE::GraphProto& graph, const std::string& input, const std::string& output,
                        bool static_shape) {
  auto* trip_count = graph.add_initializer();
  trip_count->set_name(output + "_trip_count");
  trip_count->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
  trip_count->add_int64_data(1);
  auto* keep_going = graph.add_initializer();
  keep_going->set_name(output + "_keep_going");
  keep_going->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_BOOL);
  keep_going->add_int32_data(1);

  AddNode(graph, "Loop", {trip_count->name(), keep_going->name()}, output);
  auto& body = *AddGraphAttribute(*graph.mutable_node(graph.node_size() - 1), "body").mutable_g();
  SetScalarType(*body.add_input(), output + "_iteration", ONNX_NAMESPACE::TensorProto_DataType_INT64);
  SetScalarType(*body.add_input(), output + "_cond_in", ONNX_NAMESPACE::TensorProto_DataType_BOOL);
  AddNode(body, "Identity", {output + "_cond_in"}, output + "_cond_out");
  AddNode(body, "Neg", {input}, output + "_scan");
  SetScalarType(*body.add_output(), output + "_cond_out", ONNX_NAMESPACE::TensorProto_DataType_BOOL);
  SetFloatVectorType(*body.add_output(), output + "_scan", static_shape);
}

// y = If(cond, then_branch, else_branch), with the branches described by 'kind'.
// For kEpValueAndNestedLoopBody the If node has a second output y_abs = Abs(x_abs).
// With a static shape the If node allocates its output before it runs the branch.
std::string CreateIfWithCpuBranchesModel(BranchKind kind, bool static_shape) {
  const bool uses_ep_value = kind != BranchKind::kConstant;
  const auto set_output_type = [&](ONNX_NAMESPACE::ValueInfoProto& value_info, const std::string& name) {
    SetFloatVectorType(value_info, name, static_shape);
    if (HasNestedLoop(kind)) {
      auto* shape = value_info.mutable_type()->mutable_tensor_type()->mutable_shape();
      *shape->add_dim() = shape->dim(0);
      shape->mutable_dim(0)->set_dim_value(1);
    }
  };

  ONNX_NAMESPACE::ModelProto model;
  model.set_ir_version(8);
  auto* opset = model.add_opset_import();
  opset->set_domain("");
  opset->set_version(13);

  auto& graph = *model.mutable_graph();
  graph.set_name("if_with_cpu_branches");
  SetScalarType(*graph.add_input(), "cond", ONNX_NAMESPACE::TensorProto_DataType_BOOL);
  set_output_type(*graph.add_output(), "y");
  if (uses_ep_value) {
    SetFloatVectorType(*graph.add_input(), "x", static_shape);
    AddNode(graph, "Abs", {"x"}, "x_abs");
  }

  AddNode(graph, "If", {"cond"}, "y");
  auto& if_node = *graph.mutable_node(graph.node_size() - 1);
  if (kind == BranchKind::kEpValueAndNestedLoopBody) {
    if_node.add_output("y_abs");
    SetFloatVectorType(*graph.add_output(), "y_abs", static_shape);
  }
  for (const bool then_branch : {true, false}) {
    const std::string output = then_branch ? "then_out" : "else_out";
    auto& branch = *AddGraphAttribute(if_node, then_branch ? "then_branch" : "else_branch").mutable_g();
    if (HasNestedLoop(kind)) {
      AddLoopWithNegBody(branch, "x_abs", output, static_shape);
    } else if (kind == BranchKind::kEpValue) {
      AddNode(branch, "Neg", {"x_abs"}, output);
    } else {
      auto* constant = branch.add_initializer();
      constant->set_name(output + "_constant");
      constant->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
      constant->add_dims(kNumElements);
      for (const float value : then_branch ? kThenConstant : kElseConstant) {
        constant->add_float_data(value);
      }
      AddNode(branch, "Neg", {constant->name()}, output);
    }
    set_output_type(*branch.add_output(), output);
    if (kind == BranchKind::kEpValueAndNestedLoopBody) {
      AddNode(branch, "Abs", {"x_abs"}, output + "_abs");
      SetFloatVectorType(*branch.add_output(), output + "_abs", static_shape);
    }
  }

  std::string serialized;
  EXPECT_TRUE(model.SerializeToString(&serialized));
  return serialized;
}

}  // namespace

// The If node runs on a stream-aware EP and its branch runs on CPU. A branch input computed on the EP must be read
// after it is computed on the If node's stream, and the branch output must be written after the If output is cleared
// on that stream. A copy at the subgraph boundary that does not use that stream returns stale data or zeros.
// The parameters are (branch kind, static shape).
class SubgraphDeviceCopyTest : public ::testing::TestWithParam<std::tuple<BranchKind, bool>> {};

TEST_P(SubgraphDeviceCopyTest, IfWithCpuBranchCopiesOnParentStream) {
  const auto [kind, static_shape] = GetParam();
  const bool uses_ep_value = kind != BranchKind::kConstant;
  SessionOptions so;
  so.session_logid = "SubgraphDeviceCopyTest";
  so.enable_mem_pattern = false;
  // Keep the branch Neg node, so that its output is computed on CPU and copied to the If output at run time.
  so.graph_optimization_level = TransformerLevel::Default;
  InferenceSession session{so, GetEnvironment()};
  auto ep = std::make_unique<DeferredWorkExecutionProvider>();
  const auto* ep_ptr = ep.get();
  ASSERT_STATUS_OK(session.RegisterExecutionProvider(std::move(ep)));
  const std::string model = CreateIfWithCpuBranchesModel(kind, static_shape);
  ASSERT_STATUS_OK(session.Load(model.data(), static_cast<int>(model.size())));
  ASSERT_STATUS_OK(session.Initialize());

  auto cpu_allocator = TestCPUExecutionProvider()->CreatePreferredAllocators()[0];
  std::vector<std::string> feed_names{"cond"};
  if (uses_ep_value) {
    feed_names.push_back("x");
  }
  std::vector<std::string> output_names{"y"};
  if (kind == BranchKind::kEpValueAndNestedLoopBody) {
    output_names.push_back("y_abs");
  }
  for (int run = 0; run < 3; ++run) {
    const bool condition = run % 2 == 0;
    SCOPED_TRACE(::testing::Message() << "run " << run << (condition ? ", then branch" : ", else branch"));
    const std::vector<float> x{1.f, -2.f, 3.f + 10.f * run, -4.f, 5.f, -6.f};
    std::vector<OrtValue> feeds(feed_names.size());
    CreateMLValue<bool>(cpu_allocator, std::vector<int64_t>{}, std::vector<bool>{condition}, &feeds[0]);
    if (uses_ep_value) {
      CreateMLValue<float>(cpu_allocator, std::vector<int64_t>{kNumElements}, x, &feeds[1]);
    }

    std::vector<OrtValue> fetches;
    ASSERT_STATUS_OK(session.Run(RunOptions{}, feed_names, feeds, output_names, &fetches));
    ASSERT_EQ(fetches.size(), output_names.size());
    const auto& constant = condition ? kThenConstant : kElseConstant;
    for (size_t output = 0; output < fetches.size(); ++output) {
      SCOPED_TRACE(output_names[output]);
      const auto& tensor = fetches[output].Get<Tensor>();
      ASSERT_EQ(tensor.Location().device.Type(), OrtDevice::CPU);
      const auto data = tensor.DataAsSpan<float>();
      ASSERT_EQ(data.size(), static_cast<size_t>(kNumElements));
      for (size_t i = 0; i < data.size(); ++i) {
        const float y = uses_ep_value ? -std::abs(x[i]) : -constant[i];
        EXPECT_EQ(data[i], output == 0 ? y : std::abs(y)) << "at index " << i;
      }
    }
  }

  // The CPU Loop has no stream for the copy into its body. The stream is flushed before the branch runs instead.
  // Every other copy to or from the test EP must be ordered on its stream.
  if (!HasNestedLoop(kind)) {
    EXPECT_EQ(ep_ptr->NumStreamlessCopies(), 0u);
  }

  // The CPU buffer of a branch output can be freed when the branch returns, so its copy can't wait until the run ends.
  EXPECT_EQ(ep_ptr->NumLateCopiesFromHost(), 0u);
}

INSTANTIATE_TEST_SUITE_P(SubgraphDeviceCopyTests, SubgraphDeviceCopyTest,
                         ::testing::Combine(::testing::Values(BranchKind::kConstant, BranchKind::kEpValue,
                                                              BranchKind::kNestedLoopBody,
                                                              BranchKind::kEpValueAndNestedLoopBody),
                                            ::testing::Bool()),
                         [](const ::testing::TestParamInfo<std::tuple<BranchKind, bool>>& info) {
                           const auto kind = std::get<0>(info.param);
                           const std::string name = kind == BranchKind::kConstant         ? "Constant"
                                                    : kind == BranchKind::kEpValue        ? "EpValue"
                                                    : kind == BranchKind::kNestedLoopBody ? "NestedLoopBody"
                                                                                          : "EpValueAndNestedLoopBody";
                           return name + (std::get<1>(info.param) ? "StaticShape" : "SymbolicShape");
                         });

}  // namespace test
}  // namespace onnxruntime

#endif  // defined(ORT_ENABLE_STREAM)
