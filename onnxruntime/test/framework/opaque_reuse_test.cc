// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <atomic>
#include <fstream>
#include <functional>
#include <sstream>

#include "core/framework/allocation_planner.h"
#include "core/framework/customregistry.h"
#include "core/framework/data_types.h"
#include "core/framework/kernel_registry.h"
#include "core/framework/op_kernel.h"
#include "core/framework/session_state.h"
#include "core/graph/model.h"
#include "core/optimizer/optimizer_execution_frame.h"
#include "core/providers/cpu/controlflow/utils.h"
#include "core/session/IOBinding.h"
#include "core/session/inference_session.h"
#include "core/session/onnxruntime_cxx_api.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/unittest_util/framework_test_utils.h"
#include "test/util/include/asserts.h"
#include "test/util/include/file_util.h"
#include "test/util/include/test_environment.h"
#include "gtest/gtest.h"

namespace onnxruntime {
namespace test {

class TestPrng {
 public:
  TestPrng() { ++created; }
  ~TestPrng() { ++destroyed; }
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(TestPrng);

  void Seed(uint64_t seed) { state_ = seed; }
  uint64_t State() const { return state_; }
  void CopyFrom(const TestPrng& other) {
    state_ = other.state_;
    ++copied;
  }
  float Next() {
    uint64_t value = (state_ += 0x9e3779b97f4a7c15ULL);
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    value ^= value >> 31;
    return static_cast<float>(value >> 40) * (1.0f / 16777216.0f);
  }

  static inline std::atomic<int> created{0}, destroyed{0}, copied{0}, reused{0};

 private:
  uint64_t state_{0};
};

extern const char kPrngDomain[] = "ort.test.prng";
extern const char kPrngType[] = "State";
extern const char kOtherPrngDomain[] = "ort.test.other";
extern const char kOtherPrngType[] = "OtherState";
class OtherDomainPrng : public TestPrng {};
class OtherNamePrng : public TestPrng {};
}  // namespace test

ORT_REGISTER_OPAQUE_TYPE(test::TestPrng, test::kPrngDomain, test::kPrngType);
ORT_REGISTER_OPAQUE_TYPE(test::OtherDomainPrng, test::kOtherPrngDomain, test::kPrngType);
ORT_REGISTER_OPAQUE_TYPE(test::OtherNamePrng, test::kPrngDomain, test::kOtherPrngType);

namespace test {
namespace {
using ONNX_NAMESPACE::OpSchema;
using ONNX_NAMESPACE::TypeProto;

class SeedPrng final : public OpKernel {
 public:
  explicit SeedPrng(const OpKernelInfo& info) : OpKernel(info) {}
  Status Compute(OpKernelContext* ctx) const override {
    ctx->Output<TestPrng>(0)->Seed(static_cast<uint64_t>(*ctx->Input<Tensor>(0)->Data<int64_t>()));
    return Status::OK();
  }
};

template <typename InputState, typename OutputState>
class GeneratePrng final : public OpKernel {
 public:
  GeneratePrng(const OpKernelInfo& info, bool requires_reuse) : OpKernel(info), requires_reuse_(requires_reuse) {}
  Status Compute(OpKernelContext* ctx) const override {
    const TestPrng* input = ctx->Input<InputState>(0);
    const uint64_t input_state = input->State();
    TestPrng* output = ctx->Output<OutputState>(1);
    ORT_RETURN_IF(requires_reuse_ && input != output, "MustInplace kernel received distinct state objects.");
    if (input != output) {
      output->CopyFrom(*input);
    } else {
      ++TestPrng::reused;
    }
    *ctx->Output(0, TensorShape{})->MutableData<float>() = output->Next();
    if (ctx->InputCount() == 2) {
      ORT_RETURN_IF_NOT(ctx->Input<InputState>(1)->State() == input_state,
                        "Updating the output changed the second input before it was read.");
    }
    return Status::OK();
  }

 private:
  const bool requires_reuse_;
};

class AliasPrng final : public OpKernel {
 public:
  explicit AliasPrng(const OpKernelInfo& info) : OpKernel(info) {}
  Status Compute(OpKernelContext* ctx) const override {
    ORT_RETURN_IF_NOT(ctx->Input<TestPrng>(0) == ctx->Output<TestPrng>(0),
                      "Alias kernel received distinct state objects.");
    return Status::OK();
  }
};

class GenerateTwoPrngStates final : public OpKernel {
 public:
  explicit GenerateTwoPrngStates(const OpKernelInfo& info) : OpKernel(info) {}
  Status Compute(OpKernelContext* ctx) const override {
    const auto* input = ctx->Input<TestPrng>(0);
    TestPrng* outputs[]{ctx->Output<TestPrng>(0), ctx->Output<TestPrng>(1)};
    for (auto* output : outputs) {
      if (output != input) {
        output->CopyFrom(*input);
      } else {
        ++TestPrng::reused;
      }
    }
    outputs[0]->Next();
    *ctx->Output(2, TensorShape{})->MutableData<float>() = outputs[1]->Next();
    return Status::OK();
  }
};

class PrngDestructionCount final : public OpKernel {
 public:
  explicit PrngDestructionCount(const OpKernelInfo& info) : OpKernel(info) {}
  Status Compute(OpKernelContext* ctx) const override {
    *ctx->Output(0, TensorShape{})->MutableData<int64_t>() = TestPrng::destroyed.load();
    return Status::OK();
  }
};

class CapturePrng final : public controlflow::IControlFlowKernel {
 public:
  explicit CapturePrng(const OpKernelInfo& info) : IControlFlowKernel(info) {}

  Status SetupSubgraphExecutionInfo(const SessionState&, const std::string&, const SessionState&) override {
    return Status::OK();
  }

  Status Compute(OpKernelContext*) const override {
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Opaque capture should be rejected before execution.");
  }
};

class OpaqueReuseTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    // The datatype singleton outlives every registry, session and OrtValue in these tests.
    [[maybe_unused]] static const bool registered = [] {
      DataTypeImpl::RegisterDataType(DataTypeImpl::GetType<TestPrng>());
      DataTypeImpl::RegisterDataType(DataTypeImpl::GetType<OtherDomainPrng>());
      DataTypeImpl::RegisterDataType(DataTypeImpl::GetType<OtherNamePrng>());
      return true;
    }();
  }

  void SetUp() override {
    TestPrng::created = TestPrng::destroyed = TestPrng::copied = TestPrng::reused = 0;
    registry_ = std::make_shared<CustomRegistry>();
    std::vector<OpSchema> schemas;
    OpSchema seed("Seed", __FILE__, __LINE__);
    seed.SetDomain(kPrngDomain).SinceVersion(1);
    seed.Input(0, "seed", "Scalar seed", "tensor(int64)");
    seed.Output(0, "state", "PRNG state", "T");
    seed.TypeConstraint("T", {"opaque(ort.test.prng,State)"}, "Test-only PRNG state");
    schemas.push_back(seed);
    OpSchema two_states("GenerateTwoStates", __FILE__, __LINE__);
    two_states.SetDomain(kPrngDomain).SinceVersion(1);
    two_states.Input(0, "state", "PRNG state", "T");
    two_states.Output(0, "left_state", "First updated PRNG state", "T");
    two_states.Output(1, "right_state", "Second updated PRNG state", "T");
    two_states.Output(2, "value", "Sample from the second state", "tensor(float)");
    two_states.TypeConstraint("T", {"opaque(ort.test.prng,State)"}, "Test-only PRNG state");
    schemas.push_back(two_states);
    OpSchema alias("Alias", __FILE__, __LINE__);
    alias.SetDomain(kPrngDomain).SinceVersion(1);
    alias.Input(0, "state", "PRNG state", "T");
    alias.Output(0, "next_state", "Unmodified PRNG state", "T");
    alias.TypeConstraint("T", {"opaque(ort.test.prng,State)"}, "Test-only PRNG state");
    schemas.push_back(alias);
    OpSchema destruction_count("DestructionCount", __FILE__, __LINE__);
    destruction_count.SetDomain(kPrngDomain).SinceVersion(1);
    destruction_count.Input(0, "dependency", "Sample from the preceding state transition", "tensor(float)");
    destruction_count.Output(0, "count", "Objects already destroyed before this kernel", "tensor(int64)");
    schemas.push_back(destruction_count);
    OpSchema capture("CapturePrng", __FILE__, __LINE__);
    capture.SetDomain(kPrngDomain).SinceVersion(1);
    capture.Attr("body", "Subgraph capturing an outer PRNG state", ONNX_NAMESPACE::AttributeProto::GRAPH);
    capture.Output(0, "state", "Updated PRNG state", "T");
    capture.TypeConstraint("T", {"opaque(ort.test.prng,State)"}, "Test-only PRNG state");
    schemas.push_back(capture);
    RegisterGenerate<TestPrng, TestPrng>(schemas, "Generate");
    RegisterGenerate<TestPrng, TestPrng>(schemas, "GenerateCopy", false);
    RegisterGenerate<TestPrng, TestPrng>(schemas, "GenerateRepeatedInput", true, true);
    RegisterGenerate<TestPrng, TestPrng>(schemas, "GenerateMust", false, false, {{0, 1}});
    RegisterGenerate<TestPrng, TestPrng>(schemas, "GenerateMustBadInput", false, false, {{-1, 1}});
    RegisterGenerate<TestPrng, TestPrng>(schemas, "GenerateMustBadOutput", false, false, {{0, 2}});
    RegisterGenerate<TestPrng, TestPrng>(schemas, "GenerateMustDuplicate", false, false, {{0, 1}, {0, 1}});
    RegisterGenerate<TestPrng, TestPrng>(schemas, "GenerateMustConflict", true, false, {{0, 1}});
    RegisterGenerate<TestPrng, TestPrng>(schemas, "GenerateMustAlias", false, false, {{0, 1}}, true);
    RegisterGenerate<TestPrng, TestPrng>(schemas, "GenerateMustExternal", false, false, {{0, 1}}, false, true);
    RegisterGenerate<TestPrng, TestPrng>(schemas, "GenerateMustRepeated", false, true, {{0, 1}});
    RegisterGenerate<TestPrng, OtherNamePrng>(schemas, "GenerateMustOtherName", false, false, {{0, 1}});
    RegisterGenerate<TestPrng, OtherNamePrng>(schemas, "ToOtherName");
    RegisterGenerate<OtherNamePrng, TestPrng>(schemas, "FromOtherName");
    RegisterGenerate<TestPrng, OtherDomainPrng>(schemas, "ToOtherDomain");
    RegisterGenerate<OtherDomainPrng, TestPrng>(schemas, "FromOtherDomain");
    ASSERT_STATUS_OK(registry_->RegisterOpSet(schemas, kPrngDomain, 0, 1));
    KernelDefBuilder seed_def;
    seed_def.SetName("Seed").SetDomain(kPrngDomain).SinceVersion(1).Provider(kCpuExecutionProvider);
    seed_def.TypeConstraint("T", DataTypeImpl::GetType<TestPrng>());
    ASSERT_STATUS_OK(registry_->RegisterCustomKernel(
        seed_def, [](FuncManager&, const OpKernelInfo& info, std::unique_ptr<OpKernel>& kernel) {
          kernel = std::make_unique<SeedPrng>(info);
          return Status::OK();
        }));
    KernelDefBuilder two_states_def;
    two_states_def.SetName("GenerateTwoStates").SetDomain(kPrngDomain).SinceVersion(1).Provider(kCpuExecutionProvider);
    two_states_def.TypeConstraint("T", DataTypeImpl::GetType<TestPrng>()).MayInplace(0, 0).MayInplace(0, 1);
    ASSERT_STATUS_OK(registry_->RegisterCustomKernel(
        two_states_def, [](FuncManager&, const OpKernelInfo& info, std::unique_ptr<OpKernel>& kernel) {
          kernel = std::make_unique<GenerateTwoPrngStates>(info);
          return Status::OK();
        }));
    KernelDefBuilder alias_def;
    alias_def.SetName("Alias").SetDomain(kPrngDomain).SinceVersion(1).Provider(kCpuExecutionProvider);
    alias_def.TypeConstraint("T", DataTypeImpl::GetType<TestPrng>()).Alias(0, 0);
    ASSERT_STATUS_OK(registry_->RegisterCustomKernel(
        alias_def, [](FuncManager&, const OpKernelInfo& info, std::unique_ptr<OpKernel>& kernel) {
          kernel = std::make_unique<AliasPrng>(info);
          return Status::OK();
        }));
    KernelDefBuilder destruction_count_def;
    destruction_count_def.SetName("DestructionCount").SetDomain(kPrngDomain).SinceVersion(1).Provider(kCpuExecutionProvider);
    ASSERT_STATUS_OK(registry_->RegisterCustomKernel(
        destruction_count_def, [](FuncManager&, const OpKernelInfo& info, std::unique_ptr<OpKernel>& kernel) {
          kernel = std::make_unique<PrngDestructionCount>(info);
          return Status::OK();
        }));
    KernelDefBuilder capture_def;
    capture_def.SetName("CapturePrng").SetDomain(kPrngDomain).SinceVersion(1).Provider(kCpuExecutionProvider);
    capture_def.TypeConstraint("T", DataTypeImpl::GetType<TestPrng>());
    ASSERT_STATUS_OK(registry_->RegisterCustomKernel(
        capture_def, [](FuncManager&, const OpKernelInfo& info, std::unique_ptr<OpKernel>& kernel) {
          kernel = std::make_unique<CapturePrng>(info);
          return Status::OK();
        }));
    model_ = std::make_unique<Model>(
        "OpaqueReuse", false, ModelMetaData(), PathString(),
        IOnnxRuntimeOpSchemaRegistryList{registry_->GetOpschemaRegistry()},
        std::unordered_map<std::string, int>{{kPrngDomain, 1}, {kOnnxDomain, 13}},
        std::vector<ONNX_NAMESPACE::FunctionProto>{},
        DefaultLoggingManager().DefaultLogger());
  }

  void TearDown() override {
    EXPECT_EQ(TestPrng::created.load(), TestPrng::destroyed.load());
  }

  template <typename InputState, typename OutputState>
  void RegisterGenerate(std::vector<OpSchema>& schemas, const char* name, bool may_inplace = true,
                        bool repeated_input = false,
                        const std::vector<std::pair<int, int>>& must_inplace = {},
                        bool alias = false, bool external_outputs = false) {
    const auto* input_type = DataTypeImpl::GetType<InputState>();
    const auto* output_type = DataTypeImpl::GetType<OutputState>();
    OpSchema generate(name, __FILE__, __LINE__);
    generate.SetDomain(kPrngDomain).SinceVersion(1);
    generate.Input(0, "state", "PRNG state", "TInput");
    if (repeated_input) {
      generate.Input(1, "other_state", "Another PRNG state", "TInput");
    }
    generate.Output(0, "value", "Scalar sample", "tensor(float)");
    generate.Output(1, "next_state", "Updated PRNG state", "TOutput");
    generate.TypeConstraint("TInput", {DataTypeImpl::ToString(input_type)}, "Test-only PRNG state");
    generate.TypeConstraint("TOutput", {DataTypeImpl::ToString(output_type)}, "Test-only PRNG state");
    schemas.push_back(generate);
    KernelDefBuilder def;
    def.SetName(name).SetDomain(kPrngDomain).SinceVersion(1).Provider(kCpuExecutionProvider);
    def.TypeConstraint("TInput", input_type).TypeConstraint("TOutput", output_type);
    if (may_inplace) def.MayInplace(0, 1);
    if (must_inplace.size() == 1) {
      def.MustInplace(must_inplace.front().first, must_inplace.front().second);
    } else if (!must_inplace.empty()) {
      def.MustInplace(must_inplace);
    }
    if (alias) def.Alias(0, 1);
    if (external_outputs) def.ExternalOutputs();
    ASSERT_STATUS_OK(registry_->RegisterCustomKernel(
        def, [requires_reuse = !must_inplace.empty()](
                 FuncManager&, const OpKernelInfo& info, std::unique_ptr<OpKernel>& kernel) {
          kernel = std::make_unique<GeneratePrng<InputState, OutputState>>(info, requires_reuse);
          return Status::OK();
        }));
  }

  NodeArg& State(const std::string& name, MLDataType type = DataTypeImpl::GetType<TestPrng>()) {
    return model_->MainGraph().GetOrCreateNodeArg(name, type->GetTypeProto());
  }

  NodeArg& Scalar(const std::string& name, int element_type) {
    TypeProto type;
    type.mutable_tensor_type()->set_elem_type(element_type);
    type.mutable_tensor_type()->mutable_shape();
    return model_->MainGraph().GetOrCreateNodeArg(name, &type);
  }

  Node& AddSeed(const std::string& seed = "seed", const std::string& state = "s0",
                const std::string& name = "seed") {
    return model_->MainGraph().AddNode(
        name, "Seed", "", {&Scalar(seed, ONNX_NAMESPACE::TensorProto_DataType_INT64)},
        {&State(state)}, nullptr, kPrngDomain);
  }

  template <typename InputState = TestPrng, typename OutputState = TestPrng>
  Node& AddGenerate(const std::string& input, const std::string& value, const std::string& state,
                    const char* op = "Generate") {
    return model_->MainGraph().AddNode(
        value, op, "", {&State(input, DataTypeImpl::GetType<InputState>())},
        {&Scalar(value, ONNX_NAMESPACE::TensorProto_DataType_FLOAT),
         &State(state, DataTypeImpl::GetType<OutputState>())},
        nullptr, kPrngDomain);
  }

  std::unique_ptr<InferenceSession> Initialize(const std::vector<std::string>& outputs,
                                               ExecutionMode mode = ExecutionMode::ORT_SEQUENTIAL,
                                               const char* stream_config = nullptr,
                                               std::unique_ptr<IExecutionProvider> extra_provider = nullptr) {
    auto& graph = model_->MainGraph();
    std::vector<const NodeArg*> output_args;
    for (const auto& name : outputs) output_args.push_back(graph.GetNodeArg(name));
    graph.SetOutputs(output_args);
    ORT_THROW_IF_ERROR(graph.Resolve());
    SessionOptions options;
    options.graph_optimization_level = TransformerLevel::Default;
    options.execution_mode = mode;
    options.intra_op_param.thread_pool_size = 1;
    options.inter_op_param.thread_pool_size = 2;
    ScopedFileDeleter config_cleanup;
    if (stream_config != nullptr) {
      std::ofstream file{"opaque_reuse_streams.json"};
      ORT_ENFORCE(file.is_open());
      config_cleanup = ScopedFileDeleter{ORT_TSTR("opaque_reuse_streams.json")};
      file << stream_config;
      ORT_ENFORCE(file.good());
      ORT_THROW_IF_ERROR(options.config_options.AddConfigEntry(kNodePartitionConfigFile, "opaque_reuse_streams.json"));
    }
    auto session = std::make_unique<InferenceSession>(options, GetEnvironment());
    if (extra_provider != nullptr) {
      ORT_THROW_IF_ERROR(session->RegisterExecutionProvider(std::move(extra_provider)));
    }
    ORT_THROW_IF_ERROR(session->RegisterCustomRegistry(registry_));
    std::istringstream stream(model_->ToProto().SerializeAsString());
    ORT_THROW_IF_ERROR(session->Load(stream));
    ORT_THROW_IF_ERROR(session->Initialize());
    return session;
  }

  static NameMLValMap SeedFeed() {
    OrtValue seed;
    CreateMLValue<int64_t>(CPUAllocator::DefaultInstance(), {}, {42}, &seed);
    return {{"seed", seed}};
  }

  void ExpectInitializationFailure(const std::vector<std::string>& outputs, const char* message,
                                   ExecutionMode mode = ExecutionMode::ORT_SEQUENTIAL,
                                   const char* stream_config = nullptr) {
    EXPECT_THAT([&] { Initialize(outputs, mode, stream_config); },
                testing::ThrowsMessage<OnnxRuntimeException>(testing::HasSubstr(message)));
  }

  static const AllocPlanPerValue& Plan(const InferenceSession& session, const std::string& name) {
    const auto& state = session.GetSessionState();
    int index;
    ORT_THROW_IF_ERROR(state.GetOrtValueNameIdxMap().GetIdx(name, index));
    return state.GetPerValueAllocPlan().at(index);
  }

  static std::vector<OrtValue> Run(InferenceSession& session, const NameMLValMap& feeds,
                                   const std::vector<std::string>& outputs, bool only_fetches = false) {
    RunOptions options;
    options.only_execute_path_to_fetches = only_fetches;
    std::vector<OrtValue> values;
    ORT_THROW_IF_ERROR(session.Run(options, feeds, outputs, &values));
    return values;
  }

  static OrtValue PrngValue(uint64_t seed) {
    const auto* type = DataTypeImpl::GetType<TestPrng>();
    OrtValue value;
    value.Init(type->AsNonTensorType()->GetCreateFunc()(), type, type->GetDeleteFunc());
    value.GetMutable<TestPrng>()->Seed(seed);
    return value;
  }

  static void ExpectSamples(const std::vector<OrtValue>& values) {
    // SplitMix64 seed 42: the upper 24 bits of its first two outputs.
    EXPECT_EQ(values[0].Get<Tensor>().Shape().NumDimensions(), 0u);
    EXPECT_EQ(values[1].Get<Tensor>().Shape().NumDimensions(), 0u);
    EXPECT_EQ(*values[0].Get<Tensor>().Data<float>(), 12441394.0f / 16777216.0f);
    EXPECT_EQ(*values[1].Get<Tensor>().Data<float>(), 2682851.0f / 16777216.0f);
  }

  std::shared_ptr<CustomRegistry> registry_;
  std::unique_ptr<Model> model_;
};

TEST_F(OpaqueReuseTest, LinearReuseAndLifetime) {
  AddSeed();
  AddGenerate("s0", "v1", "s1");
  AddGenerate("s1", "v2", "s2");
  AddGenerate("s2", "v3", "s3");
  auto session = Initialize({"v1", "v2", "s3"});
  EXPECT_EQ(Plan(*session, "s1").alloc_kind, AllocKind::kReuse);
  EXPECT_EQ(Plan(*session, "s2").alloc_kind, AllocKind::kReuse);
  int initial_index;
  ASSERT_STATUS_OK(session->GetSessionState().GetOrtValueNameIdxMap().GetIdx("s0", initial_index));
  EXPECT_EQ(Plan(*session, "s1").reused_buffer, initial_index);
  EXPECT_EQ(Plan(*session, "s2").reused_buffer, initial_index);
  EXPECT_EQ(Plan(*session, "s3").alloc_kind, AllocKind::kAllocateOutput);
  for (int run = 0; run < 3; ++run) {
    SCOPED_TRACE(run);
    auto values = Run(*session, SeedFeed(), {"v1", "v2", "s3"}, run == 1);
    ExpectSamples(values);
    EXPECT_EQ(TestPrng::reused.load(), 2 * (run + 1));
    EXPECT_EQ(TestPrng::copied.load(), run + 1);
    EXPECT_EQ(TestPrng::created.load(), 2 * (run + 1));
    EXPECT_EQ(TestPrng::destroyed.load(), 2 * run + 1);
    OrtValue retained = values[2];
    const auto* object = &retained.Get<TestPrng>();
    values.clear();
    EXPECT_EQ(&retained.Get<TestPrng>(), object);
    EXPECT_EQ(TestPrng::destroyed.load(), 2 * run + 1);
    retained = OrtValue{};
    EXPECT_EQ(TestPrng::destroyed.load(), 2 * (run + 1));
  }
}

TEST_F(OpaqueReuseTest, ForkPreservesBothSequences) {
  AddSeed();
  AddGenerate("s0", "a1", "sa1");
  AddGenerate("s0", "b1", "sb1");
  AddGenerate("sa1", "a2", "sa2");
  AddGenerate("sb1", "b2", "sb2");
  auto session = Initialize({"a1", "a2", "b1", "b2", "sa2", "sb2"});
  // One fork may reuse the last reference; the other must preserve s0 for its sibling.
  const bool a_reuses = Plan(*session, "sa1").alloc_kind == AllocKind::kReuse;
  const bool b_reuses = Plan(*session, "sb1").alloc_kind == AllocKind::kReuse;
  EXPECT_NE(a_reuses, b_reuses);
  for (int run = 0; run < 3; ++run) {
    auto values = Run(*session, SeedFeed(), {"a1", "a2", "b1", "b2", "sa2", "sb2"});
    ExpectSamples(values);
    EXPECT_EQ(*values[0].Get<Tensor>().Data<float>(), *values[2].Get<Tensor>().Data<float>());
    EXPECT_EQ(*values[1].Get<Tensor>().Data<float>(), *values[3].Get<Tensor>().Data<float>());
    EXPECT_NE(&values[4].Get<TestPrng>(), &values[5].Get<TestPrng>());
    EXPECT_EQ(values[4].Get<TestPrng>().State(), values[5].Get<TestPrng>().State());
    EXPECT_EQ(TestPrng::reused.load(), run + 1);
    EXPECT_EQ(TestPrng::copied.load(), 3 * (run + 1));
  }
}

TEST_F(OpaqueReuseTest, ReusedObjectsAreDestroyedBeforeLaterKernels) {
  AddSeed();
  AddGenerate("s0", "v1", "s1");
  AddGenerate("s1", "v2", "s2");
  auto& graph = model_->MainGraph();
  graph.AddNode("destroyed_first", "DestructionCount", "",
                {&Scalar("v2", ONNX_NAMESPACE::TensorProto_DataType_FLOAT)},
                {&Scalar("destroyed_first", ONNX_NAMESPACE::TensorProto_DataType_INT64)}, nullptr, kPrngDomain);
  AddSeed("destroyed_first", "s3", "second_seed");
  AddGenerate("s3", "v3", "s4");
  AddGenerate("s4", "v4", "s5");
  graph.AddNode("destroyed_second", "DestructionCount", "",
                {&Scalar("v4", ONNX_NAMESPACE::TensorProto_DataType_FLOAT)},
                {&Scalar("destroyed_second", ONNX_NAMESPACE::TensorProto_DataType_INT64)}, nullptr, kPrngDomain);

  for (const char* stream_config : {
           static_cast<const char*>(nullptr),
#ifdef ORT_ENABLE_STREAM
           R"({"type":"DeviceBasedPartitioner","streams":[["seed","v1","v2","destroyed_first"],["second_seed","v3","v4","destroyed_second"]],"devices":["0","0"]})",
#endif
       }) {
    SCOPED_TRACE(stream_config == nullptr ? "single stream" : "multiple streams");
    const int destroyed_before = TestPrng::destroyed.load();
    auto session = Initialize({"destroyed_first", "destroyed_second", "s2", "s5"},
                              ExecutionMode::ORT_SEQUENTIAL, stream_config);
    EXPECT_EQ(Plan(*session, "s1").alloc_kind, AllocKind::kReuse);
    EXPECT_EQ(Plan(*session, "s4").alloc_kind, AllocKind::kReuse);
    auto values = Run(*session, SeedFeed(), {"destroyed_first", "destroyed_second", "s2", "s5"});
    EXPECT_EQ(*values[0].Get<Tensor>().Data<int64_t>(), destroyed_before + 1);
    EXPECT_EQ(*values[1].Get<Tensor>().Data<int64_t>(), destroyed_before + 2);
    EXPECT_EQ(TestPrng::destroyed.load(), destroyed_before + 2);
    EXPECT_EQ(TestPrng::created.load() - TestPrng::destroyed.load(), 2);
    OrtValue retained = values[2];
    values.clear();
    EXPECT_EQ(TestPrng::destroyed.load(), destroyed_before + 3);
    EXPECT_EQ(retained.Get<TestPrng>().State(), 42u + 2 * 0x9e3779b97f4a7c15ULL);
    retained = OrtValue{};
    EXPECT_EQ(TestPrng::destroyed.load(), destroyed_before + 4);
  }
}

TEST_F(OpaqueReuseTest, UnusedReusedOutputIsDestroyedBeforeLaterKernel) {
  AddSeed();
  AddGenerate("s0", "v1", "s1");
  AddGenerate("s1", "v2", "s2");
  model_->MainGraph().AddNode(
      "destroyed", "DestructionCount", "", {&Scalar("v2", ONNX_NAMESPACE::TensorProto_DataType_FLOAT)},
      {&Scalar("destroyed", ONNX_NAMESPACE::TensorProto_DataType_INT64)}, nullptr, kPrngDomain);
  auto session = Initialize({"destroyed"});
  ASSERT_EQ(Plan(*session, "s1").alloc_kind, AllocKind::kReuse);
  ASSERT_EQ(Plan(*session, "s2").alloc_kind, AllocKind::kReuse);

  auto values = Run(*session, SeedFeed(), {"destroyed"});

  EXPECT_EQ(*values[0].Get<Tensor>().Data<int64_t>(), 1);
  EXPECT_EQ(TestPrng::created.load(), 1);
  EXPECT_EQ(TestPrng::destroyed.load(), 1);
  EXPECT_EQ(TestPrng::reused.load(), 2);
}

#ifdef ORT_ENABLE_STREAM
TEST_F(OpaqueReuseTest, MultiStreamInputReusedForOnlyOneOutput) {
  AddSeed();
  model_->MainGraph().AddNode(
      "two_states", "GenerateTwoStates", "", {&State("s0")},
      {&State("unused_state"), &State("s1"), &Scalar("v1", ONNX_NAMESPACE::TensorProto_DataType_FLOAT)},
      nullptr, kPrngDomain);
  AddGenerate("s1", "v2", "s2");
  model_->MainGraph().AddNode(
      "finish", "Identity", "", {&Scalar("v2", ONNX_NAMESPACE::TensorProto_DataType_FLOAT)},
      {&Scalar("result", ONNX_NAMESPACE::TensorProto_DataType_FLOAT)});
  auto session = Initialize(
      {"v1", "result", "s2"}, ExecutionMode::ORT_SEQUENTIAL,
      R"({"type":"DeviceBasedPartitioner","streams":[["seed","two_states","v2"],["finish"]],"devices":["0","0"]})");
  ASSERT_EQ(session->GetSessionState().GetExecutionPlan()->NumberOfValidStreams(), 2u);
  EXPECT_EQ(Plan(*session, "unused_state").alloc_kind, AllocKind::kReuse);
  EXPECT_EQ(Plan(*session, "s1").alloc_kind, AllocKind::kAllocate);

  auto values = Run(*session, SeedFeed(), {"v1", "result", "s2"});

  ExpectSamples(values);
  EXPECT_EQ(values[2].Get<TestPrng>().State(), 42u + 2 * 0x9e3779b97f4a7c15ULL);
  EXPECT_EQ(TestPrng::reused.load(), 1);
  EXPECT_EQ(TestPrng::copied.load(), 2);
}

TEST_F(OpaqueReuseTest, MultiStreamRepeatedInputPreservesBothReads) {
  AddSeed();
  model_->MainGraph().AddNode(
      "repeated_input", "GenerateRepeatedInput", "", {&State("s0"), &State("s0")},
      {&Scalar("v1", ONNX_NAMESPACE::TensorProto_DataType_FLOAT), &State("s1")}, nullptr, kPrngDomain);
  AddGenerate("s1", "v2", "s2");
  model_->MainGraph().AddNode(
      "finish", "Identity", "", {&Scalar("v2", ONNX_NAMESPACE::TensorProto_DataType_FLOAT)},
      {&Scalar("result", ONNX_NAMESPACE::TensorProto_DataType_FLOAT)});
  auto session = Initialize(
      {"v1", "result", "s2"}, ExecutionMode::ORT_SEQUENTIAL,
      R"({"type":"DeviceBasedPartitioner","streams":[["seed","repeated_input","v2"],["finish"]],"devices":["0","0"]})");
  ASSERT_EQ(session->GetSessionState().GetExecutionPlan()->NumberOfValidStreams(), 2u);
  EXPECT_EQ(Plan(*session, "s1").alloc_kind, AllocKind::kAllocate);
  auto values = Run(*session, SeedFeed(), {"v1", "result", "s2"});
  ExpectSamples(values);
  EXPECT_EQ(TestPrng::reused.load(), 0);
  EXPECT_EQ(TestPrng::copied.load(), 2);
}

TEST_F(OpaqueReuseTest, MultiStreamReuseLifetimeWaitsForAllConsumers) {
  AddSeed();
  AddGenerate("s0", "v1", "s1");
  AddGenerate("s1", "left", "s2", "GenerateCopy");
  AddGenerate("s1", "right", "s3", "GenerateCopy");
  auto& graph = model_->MainGraph();
  graph.AddNode("join", "Add", "",
                {&Scalar("left", ONNX_NAMESPACE::TensorProto_DataType_FLOAT),
                 &Scalar("right", ONNX_NAMESPACE::TensorProto_DataType_FLOAT)},
                {&Scalar("sum", ONNX_NAMESPACE::TensorProto_DataType_FLOAT)});
  graph.AddNode("destroyed", "DestructionCount", "",
                {&Scalar("sum", ONNX_NAMESPACE::TensorProto_DataType_FLOAT)},
                {&Scalar("destroyed", ONNX_NAMESPACE::TensorProto_DataType_INT64)}, nullptr, kPrngDomain);
  auto session = Initialize(
      {"v1", "left", "right", "destroyed", "s2", "s3"}, ExecutionMode::ORT_SEQUENTIAL,
      R"({"type":"DeviceBasedPartitioner","streams":[["seed","v1","left","join","destroyed"],["right"]],"devices":["0","0"]})");
  ASSERT_EQ(Plan(*session, "s1").alloc_kind, AllocKind::kReuse);
  int reused_index;
  ASSERT_STATUS_OK(session->GetSessionState().GetOrtValueNameIdxMap().GetIdx("s1", reused_index));
  const auto& release_actions = session->GetSessionState().GetExecutionPlan()->release_actions;
  const auto release = std::find_if(release_actions.begin(), release_actions.end(),
                                    [reused_index](const auto& action) {
                                      return action.value_index == static_cast<size_t>(reused_index);
                                    });
  ASSERT_NE(release, release_actions.end());
  EXPECT_GT(release->ref_count, 1u);

  auto values = Run(*session, SeedFeed(), {"v1", "left", "right", "destroyed", "s2", "s3"});

  ExpectSamples(values);
  EXPECT_EQ(*values[1].Get<Tensor>().Data<float>(), *values[2].Get<Tensor>().Data<float>());
  EXPECT_EQ(*values[3].Get<Tensor>().Data<int64_t>(), 1);
  EXPECT_EQ(TestPrng::created.load(), 3);
  EXPECT_EQ(TestPrng::destroyed.load(), 1);
  EXPECT_EQ(TestPrng::reused.load(), 1);
}
#endif

TEST_F(OpaqueReuseTest, GraphOutputRemainsObservable) {
  AddSeed();
  AddGenerate("s0", "v1", "s1");
  AddGenerate("s1", "v2", "s2");
  auto session = Initialize({"v1", "v2", "s0", "s2"});
  EXPECT_EQ(Plan(*session, "s1").alloc_kind, AllocKind::kAllocate);
  auto values = Run(*session, SeedFeed(), {"v1", "v2", "s0", "s2"});
  ExpectSamples(values);
  EXPECT_EQ(values[2].Get<TestPrng>().State(), 42u);
  EXPECT_NE(&values[2].Get<TestPrng>(), &values[3].Get<TestPrng>());
  EXPECT_EQ(TestPrng::reused.load(), 0);
}

TEST_F(OpaqueReuseTest, GraphInputRemainsObservableAcrossRuns) {
  AddGenerate("s0", "v1", "s1");
  AddGenerate("s1", "v2", "s2");
  auto session = Initialize({"v1", "v2", "s2"});
  EXPECT_EQ(Plan(*session, "s0").alloc_kind, AllocKind::kPreExisting);
  EXPECT_EQ(Plan(*session, "s1").alloc_kind, AllocKind::kAllocate);
  const auto* type = DataTypeImpl::GetType<TestPrng>();
  OrtValue input;
  input.Init(type->AsNonTensorType()->GetCreateFunc()(), type, type->GetDeleteFunc());
  input.GetMutable<TestPrng>()->Seed(42);
  for (int run = 0; run < 3; ++run) {
    auto values = Run(*session, {{"s0", input}}, {"v1", "v2", "s2"});
    ExpectSamples(values);
    EXPECT_EQ(input.Get<TestPrng>().State(), 42u);
    EXPECT_NE(&input.Get<TestPrng>(), &values[2].Get<TestPrng>());
  }
  EXPECT_EQ(TestPrng::reused.load(), 0);
}

TEST_F(OpaqueReuseTest, GraphInputOutputAliasMutatesCallerObject) {
  AddGenerate("s0", "v1", "s1");
  auto session = Initialize({"v1", "s1"});
  OrtValue state = PrngValue(42);
  const auto* object = &state.Get<TestPrng>();
  std::unique_ptr<IOBinding> binding;
  ASSERT_STATUS_OK(session->NewIOBinding(&binding));
  ASSERT_STATUS_OK(binding->BindInput("s0", state));
  ASSERT_STATUS_OK(binding->BindOutput("v1"));
  ASSERT_STATUS_OK(binding->BindOutput("s1", state));

  uint64_t expected_state = 42;
  for (int run = 0; run < 3; ++run) {
    ASSERT_STATUS_OK(session->Run(RunOptions{}, *binding));
    expected_state += 0x9e3779b97f4a7c15ULL;

    ASSERT_EQ(binding->GetOutputs().size(), 2u);
    EXPECT_EQ(&binding->GetOutputs()[1].Get<TestPrng>(), object);
    EXPECT_EQ(&state.Get<TestPrng>(), object);
    EXPECT_EQ(state.Get<TestPrng>().State(), expected_state);
    EXPECT_EQ(TestPrng::reused.load(), run + 1);
  }

  EXPECT_EQ(TestPrng::copied.load(), 0);
  EXPECT_EQ(TestPrng::created.load(), 1);
}

TEST_F(OpaqueReuseTest, DistinctGraphInputOutputPreservesCallerObject) {
  AddGenerate("s0", "v1", "s1");
  auto session = Initialize({"v1", "s1"});
  OrtValue state = PrngValue(42);
  const NameMLValMap feeds{{"s0", state}};
  const std::vector<std::string> outputs{"v1", "s1"};

  for (const bool preallocate : {false, true}) {
    SCOPED_TRACE(preallocate);
    std::vector<OrtValue> fetches;
    OrtValue output;
    if (preallocate) {
      output = PrngValue(17);
      fetches = {OrtValue{}, output};
    }

    ASSERT_STATUS_OK(session->Run(RunOptions{}, feeds, outputs, &fetches));

    EXPECT_EQ(state.Get<TestPrng>().State(), 42u);
    EXPECT_NE(&state.Get<TestPrng>(), &fetches[1].Get<TestPrng>());
    EXPECT_EQ(fetches[1].Get<TestPrng>().State(), 42u + 0x9e3779b97f4a7c15ULL);
    if (preallocate) {
      EXPECT_TRUE(fetches[1].SharesDataWith(output));
    }
    EXPECT_EQ(TestPrng::reused.load(), 0);
  }
  EXPECT_EQ(TestPrng::copied.load(), 2);
}

TEST_F(OpaqueReuseTest, GraphInputOutputAliasRejectsIndependentOwnership) {
  AddGenerate("s0", "v1", "s1");
  for (const bool expose_input : {false, true}) {
    SCOPED_TRACE(expose_input);
    auto session = Initialize(expose_input ? std::vector<std::string>{"v1", "s1", "s0"}
                                           : std::vector<std::string>{"v1", "s1"});
    OrtValue state = PrngValue(42);
    OrtValue independent{state.GetMutable<TestPrng>(), state.Type(), [](void*) {}};
    ASSERT_FALSE(state.SharesDataWith(independent));
    ASSERT_EQ(&state.Get<TestPrng>(), &independent.Get<TestPrng>());
    const NameMLValMap feeds{{"s0", state}};
    const std::vector<std::string> outputs{"v1", "s1"};
    std::vector<OrtValue> fetches{OrtValue{}, independent};
    const int created_before = TestPrng::created.load();

    const auto status = session->Run(RunOptions{}, feeds, outputs, &fetches);

    EXPECT_EQ(status.Code(), common::INVALID_ARGUMENT);
    EXPECT_THAT(status.ErrorMessage(), testing::HasSubstr("share ownership"));
    EXPECT_EQ(state.Get<TestPrng>().State(), 42u);
    EXPECT_EQ(TestPrng::created.load(), created_before);
    EXPECT_EQ(TestPrng::reused.load(), 0);
    EXPECT_EQ(TestPrng::copied.load(), 0);
  }
}

TEST_F(OpaqueReuseTest, GraphInputOutputAliasRejectsIndependentlyWrappedInputs) {
  AddGenerate("a", "v1", "s1");
  AddGenerate("b", "v2", "s2", "GenerateCopy");
  auto session = Initialize({"v1", "v2", "s1", "s2"});
  OrtValue state = PrngValue(42);
  OrtValue independent{state.GetMutable<TestPrng>(), state.Type(), [](void*) {}};
  ASSERT_FALSE(state.SharesDataWith(independent));
  ASSERT_EQ(&state.Get<TestPrng>(), &independent.Get<TestPrng>());
  const NameMLValMap feeds{{"a", state}, {"b", independent}};
  const std::vector<std::string> outputs{"v1", "v2", "s1", "s2"};

  auto distinct_values = Run(*session, feeds, outputs);
  EXPECT_EQ(*distinct_values[0].Get<Tensor>().Data<float>(), 12441394.0f / 16777216.0f);
  EXPECT_EQ(*distinct_values[0].Get<Tensor>().Data<float>(), *distinct_values[1].Get<Tensor>().Data<float>());
  EXPECT_NE(&distinct_values[2].Get<TestPrng>(), &distinct_values[3].Get<TestPrng>());
  EXPECT_EQ(state.Get<TestPrng>().State(), 42u);
  const int copied_before = TestPrng::copied.load();
  const int reused_before = TestPrng::reused.load();

  for (const auto& bound_output : {state, independent}) {
    SCOPED_TRACE(bound_output.SharesDataWith(state));
    std::vector<OrtValue> fetches(4);
    fetches[2] = bound_output;
    const int created_before = TestPrng::created.load();

    const auto status = session->Run(RunOptions{}, feeds, outputs, &fetches);

    EXPECT_EQ(status.Code(), common::INVALID_ARGUMENT);
    EXPECT_THAT(status.ErrorMessage(), testing::HasSubstr("aliases multiple model inputs"));
    EXPECT_EQ(state.Get<TestPrng>().State(), 42u);
    EXPECT_EQ(TestPrng::created.load(), created_before);
    EXPECT_EQ(TestPrng::reused.load(), reused_before);
    EXPECT_EQ(TestPrng::copied.load(), copied_before);
  }
}

TEST_F(OpaqueReuseTest, GraphInputOutputAliasRequiresMayInplace) {
  AddGenerate("s0", "v1", "s1", "GenerateCopy");
  auto session = Initialize({"v1", "s1"});
  OrtValue state = PrngValue(42);
  std::vector<OrtValue> fetches(2);
  fetches[1] = state;
  const NameMLValMap feeds{{"s0", state}};
  const std::vector<std::string> outputs{"v1", "s1"};

  const auto status = session->Run(RunOptions{}, feeds, outputs, &fetches);

  EXPECT_EQ(status.Code(), common::INVALID_ARGUMENT);
  EXPECT_THAT(status.ErrorMessage(), testing::HasSubstr("does not declare MayInplace"));
  EXPECT_EQ(state.Get<TestPrng>().State(), 42u);
  EXPECT_EQ(TestPrng::reused.load(), 0);
  EXPECT_EQ(TestPrng::copied.load(), 0);
}

TEST_F(OpaqueReuseTest, PassThroughAllowsSharedInputObjects) {
  AddGenerate("a", "v1", "s1");
  auto& graph = model_->MainGraph();
  graph.SetInputs({&State("a"), &State("b")});
  auto session = Initialize({"a", "b", "s1"});
  OrtValue state = PrngValue(42);
  const NameMLValMap feeds{{"a", state}, {"b", state}};

  for (const auto& outputs : {std::vector<std::string>{"a", "b", "s1"},
                              std::vector<std::string>{"b", "a", "s1"}}) {
    for (int allocation = 0; allocation < 3; ++allocation) {
      SCOPED_TRACE(outputs.front());
      SCOPED_TRACE(allocation);
      std::vector<OrtValue> fetches;
      if (allocation != 0) {
        fetches.resize(outputs.size());
        if (allocation == 2) {
          fetches[0] = fetches[1] = state;
        }
      }

      ASSERT_STATUS_OK(session->Run(RunOptions{}, feeds, outputs, &fetches));

      EXPECT_TRUE(fetches[0].SharesDataWith(state));
      EXPECT_TRUE(fetches[1].SharesDataWith(state));
      EXPECT_FALSE(fetches[2].SharesDataWith(state));
      EXPECT_EQ(state.Get<TestPrng>().State(), 42u);
      EXPECT_EQ(fetches[2].Get<TestPrng>().State(), 42u + 0x9e3779b97f4a7c15ULL);
      EXPECT_EQ(TestPrng::reused.load(), 0);
    }
  }

  const int copied_before = TestPrng::copied.load();
  std::vector<OrtValue> fetches(3, state);
  const std::vector<std::string> outputs{"a", "b", "s1"};
  const auto status = session->Run(RunOptions{}, feeds, outputs, &fetches);
  EXPECT_EQ(status.Code(), common::INVALID_ARGUMENT);
  EXPECT_THAT(status.ErrorMessage(), testing::HasSubstr("aliases multiple model inputs"));
  EXPECT_EQ(state.Get<TestPrng>().State(), 42u);
  EXPECT_EQ(TestPrng::copied.load(), copied_before);
  EXPECT_EQ(TestPrng::reused.load(), 0);
}

TEST_F(OpaqueReuseTest, GraphInputOutputAliasRequiresLinearUse) {
  AddGenerate("s0", "v1", "s1");
  AddGenerate("s0", "v2", "s2");
  auto session = Initialize({"v1", "v2", "s1"});
  OrtValue state = PrngValue(42);
  std::vector<OrtValue> fetches(3);
  fetches[2] = state;
  const NameMLValMap feeds{{"s0", state}};
  const std::vector<std::string> outputs{"v1", "v2", "s1"};

  const auto status = session->Run(RunOptions{}, feeds, outputs, &fetches);

  EXPECT_EQ(status.Code(), common::INVALID_ARGUMENT);
  EXPECT_THAT(status.ErrorMessage(), testing::HasSubstr("direct linear input-to-output kernel path"));
  EXPECT_EQ(state.Get<TestPrng>().State(), 42u);
  EXPECT_EQ(TestPrng::reused.load(), 0);
  EXPECT_EQ(TestPrng::copied.load(), 0);
}

TEST_F(OpaqueReuseTest, GraphInputOutputAliasRejectsPassThroughAndMutableOutputs) {
  AddGenerate("s0", "v1", "s1");
  auto session = Initialize({"s0", "s1"});
  OrtValue state = PrngValue(42);
  const NameMLValMap feeds{{"s0", state}};

  for (const auto& outputs : {std::vector<std::string>{"s0", "s1"},
                              std::vector<std::string>{"s1", "s0"},
                              std::vector<std::string>{"s1"}}) {
    SCOPED_TRACE(outputs.front());
    for (const auto& pass_through : {state, OrtValue{}, PrngValue(17)}) {
      SCOPED_TRACE(pass_through.IsAllocated());
      std::vector<OrtValue> fetches;
      for (const auto& output : outputs) {
        fetches.push_back(output == "s1" ? state : pass_through);
      }

      const auto status = session->Run(RunOptions{}, feeds, outputs, &fetches);

      ASSERT_EQ(status.Code(), common::INVALID_ARGUMENT);
      EXPECT_THAT(status.ErrorMessage(), testing::HasSubstr("must remain observable"));
      EXPECT_EQ(state.Get<TestPrng>().State(), 42u);
      EXPECT_EQ(TestPrng::reused.load(), 0);
      EXPECT_EQ(TestPrng::copied.load(), 0);
    }
  }
}

TEST_F(OpaqueReuseTest, PassThroughOutputPreservesInputWithUnallocatedMutableOutput) {
  AddGenerate("s0", "v1", "s1");
  auto session = Initialize({"s0", "s1"});
  OrtValue state = PrngValue(42);
  const NameMLValMap feeds{{"s0", state}};

  for (const auto& outputs : {std::vector<std::string>{"s0", "s1"},
                              std::vector<std::string>{"s1", "s0"}}) {
    for (int allocation = 0; allocation < 3; ++allocation) {
      SCOPED_TRACE(outputs.front());
      SCOPED_TRACE(allocation);
      std::vector<OrtValue> fetches;
      if (allocation != 0) {
        fetches.resize(outputs.size());
        if (allocation == 2) {
          fetches[outputs.front() == "s0" ? 0 : 1] = state;
        }
      }

      ASSERT_STATUS_OK(session->Run(RunOptions{}, feeds, outputs, &fetches));

      const size_t pass_through_idx = outputs.front() == "s0" ? 0 : 1;
      EXPECT_TRUE(fetches[pass_through_idx].SharesDataWith(state));
      EXPECT_FALSE(fetches[1 - pass_through_idx].SharesDataWith(state));
      EXPECT_EQ(state.Get<TestPrng>().State(), 42u);
      EXPECT_EQ(fetches[1 - pass_through_idx].Get<TestPrng>().State(), 42u + 0x9e3779b97f4a7c15ULL);
      EXPECT_EQ(TestPrng::reused.load(), 0);
    }
  }
}

TEST_F(OpaqueReuseTest, GraphInputOutputAliasRejectsImplicitCapture) {
  AddGenerate("s0", "v1", "s1");
  auto& if_node = model_->MainGraph().AddNode(
      "capture_state", "If", "", {&Scalar("condition", ONNX_NAMESPACE::TensorProto_DataType_BOOL)},
      {&Scalar("branch_value", ONNX_NAMESPACE::TensorProto_DataType_FLOAT)});
  for (const char* name : {"then_branch", "else_branch"}) {
    ONNX_NAMESPACE::GraphProto branch;
    branch.set_name(name);
    auto& generate = *branch.add_node();
    generate.set_op_type("Generate");
    generate.set_domain(kPrngDomain);
    generate.add_input("s0");
    generate.add_output("branch_sample");
    generate.add_output("branch_state");
    auto& output = *branch.add_output();
    output.set_name("branch_sample");
    output.mutable_type()->mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
    output.mutable_type()->mutable_tensor_type()->mutable_shape();
    if_node.AddAttribute(name, branch);
  }

  for (const auto mode : {ExecutionMode::ORT_SEQUENTIAL, ExecutionMode::ORT_PARALLEL}) {
    SCOPED_TRACE(mode);
    auto session = Initialize({"v1", "s1", "branch_value"}, mode);
    for (const bool condition : {true, false}) {
      SCOPED_TRACE(condition);
      OrtValue state = PrngValue(42);
      OrtValue condition_value;
      CreateMLValue<bool>(CPUAllocator::DefaultInstance(), {}, {condition}, &condition_value);
      const NameMLValMap feeds{{"s0", state}, {"condition", condition_value}};
      const std::vector<std::string> outputs{"v1", "s1", "branch_value"};

      // The control-flow capture is executable and preserves the functional fork without aliasing.
      auto values = Run(*session, feeds, outputs);
      EXPECT_EQ(*values[0].Get<Tensor>().Data<float>(), *values[2].Get<Tensor>().Data<float>());
      EXPECT_EQ(state.Get<TestPrng>().State(), 42u);
      EXPECT_FALSE(values[1].SharesDataWith(state));
      const int copied_before = TestPrng::copied.load();
      const int reused_before = TestPrng::reused.load();
      const int created_before = TestPrng::created.load();
      std::vector<OrtValue> fetches(3);
      fetches[1] = state;

      const auto status = session->Run(RunOptions{}, feeds, outputs, &fetches);

      ASSERT_EQ(status.Code(), common::INVALID_ARGUMENT);
      EXPECT_THAT(status.ErrorMessage(), testing::HasSubstr("direct linear input-to-output kernel path"));
      EXPECT_EQ(state.Get<TestPrng>().State(), 42u);
      EXPECT_EQ(TestPrng::copied.load(), copied_before);
      EXPECT_EQ(TestPrng::reused.load(), reused_before);
      EXPECT_EQ(TestPrng::created.load(), created_before);
    }
  }
}

TEST_F(OpaqueReuseTest, GraphInputOutputAliasRejectsSoleImplicitCapture) {
  auto& graph = model_->MainGraph();
  graph.SetInputs({&State("s0")});
  auto& capture = graph.AddNode("capture_state", "CapturePrng", "", {}, {&State("s1")}, nullptr, kPrngDomain);
  ONNX_NAMESPACE::GraphProto body;
  body.set_name("capture_body");
  auto& generate = *body.add_node();
  generate.set_op_type("Generate");
  generate.set_domain(kPrngDomain);
  generate.add_input("s0");
  generate.add_output("sample");
  generate.add_output("next_state");
  auto& output = *body.add_output();
  output.set_name("next_state");
  output.mutable_type()->CopyFrom(*DataTypeImpl::GetType<TestPrng>()->GetTypeProto());
  capture.AddAttribute("body", body);

  const std::vector<std::string> outputs{"s1"};
  auto session = Initialize(outputs);
  OrtValue state = PrngValue(42);
  const NameMLValMap feeds{{"s0", state}};
  std::vector<OrtValue> fetches{state};

  const auto status = session->Run(RunOptions{}, feeds, outputs, &fetches);

  EXPECT_EQ(status.Code(), common::INVALID_ARGUMENT);
  EXPECT_THAT(status.ErrorMessage(), testing::HasSubstr("is an implicit input"));
  EXPECT_EQ(state.Get<TestPrng>().State(), 42u);
}

TEST_F(OpaqueReuseTest, GraphInputOutputAliasRejectsRepeatedInput) {
  auto& graph = model_->MainGraph();
  graph.AddNode("repeated_input", "GenerateRepeatedInput", "", {&State("s0"), &State("s0")},
                {&Scalar("v1", ONNX_NAMESPACE::TensorProto_DataType_FLOAT), &State("s1")},
                nullptr, kPrngDomain);
  auto session = Initialize({"v1", "s1"});
  OrtValue state = PrngValue(42);
  std::vector<OrtValue> fetches(2);
  fetches[1] = state;
  const NameMLValMap feeds{{"s0", state}};
  const std::vector<std::string> outputs{"v1", "s1"};

  const auto status = session->Run(RunOptions{}, feeds, outputs, &fetches);

  EXPECT_EQ(status.Code(), common::INVALID_ARGUMENT);
  EXPECT_THAT(status.ErrorMessage(), testing::HasSubstr("direct linear input-to-output kernel path"));
  EXPECT_EQ(state.Get<TestPrng>().State(), 42u);
  EXPECT_EQ(TestPrng::reused.load(), 0);
  EXPECT_EQ(TestPrng::copied.load(), 0);
}

TEST_F(OpaqueReuseTest, MustInplaceInternalStateReusesForGraphOutput) {
  AddSeed();
  AddGenerate("s0", "v1", "s1", "GenerateMust");
  auto session = Initialize({"v1", "s1"});
  EXPECT_EQ(Plan(*session, "s1").alloc_kind, AllocKind::kReuse);

  auto values = Run(*session, SeedFeed(), {"v1", "s1"});

  EXPECT_EQ(values[1].Get<TestPrng>().State(), 42u + 0x9e3779b97f4a7c15ULL);
  EXPECT_EQ(TestPrng::reused.load(), 1);
  EXPECT_EQ(TestPrng::copied.load(), 0);
  EXPECT_EQ(TestPrng::created.load(), 1);
}

TEST_F(OpaqueReuseTest, MustInplaceGraphInputMutatesWithoutPreallocatedOutput) {
  AddGenerate("s0", "v1", "s1", "GenerateMust");
  auto session = Initialize({"v1", "s1"});
  OrtValue state = PrngValue(42);
  const auto* object = &state.Get<TestPrng>();

  auto values = Run(*session, {{"s0", state}}, {"v1", "s1"});

  EXPECT_EQ(&values[1].Get<TestPrng>(), object);
  EXPECT_EQ(&state.Get<TestPrng>(), object);
  EXPECT_EQ(state.Get<TestPrng>().State(), 42u + 0x9e3779b97f4a7c15ULL);
  EXPECT_EQ(TestPrng::reused.load(), 1);
  EXPECT_EQ(TestPrng::copied.load(), 0);
}

TEST_F(OpaqueReuseTest, MustInplaceRejectsSharedFeedsWithoutPreallocatedOutput) {
  AddGenerate("s0", "v1", "s1", "GenerateMust");
  auto& graph = model_->MainGraph();
  graph.SetInputs({&State("s0"), &State("observed")});
  auto session = Initialize({"v1", "s1", "observed"});
  OrtValue state = PrngValue(42);
  const NameMLValMap feeds{{"s0", state}, {"observed", state}};
  const std::vector<std::string> outputs{"v1", "s1", "observed"};
  std::vector<OrtValue> fetches;

  const auto status = session->Run(RunOptions{}, feeds, outputs, &fetches);

  EXPECT_EQ(status.Code(), common::INVALID_ARGUMENT);
  EXPECT_THAT(status.ErrorMessage(), testing::HasSubstr("shares its object with another model input"));
  EXPECT_EQ(state.Get<TestPrng>().State(), 42u);
  EXPECT_EQ(TestPrng::reused.load(), 0);
}

TEST_F(OpaqueReuseTest, MustInplaceRejectsDistinctPreallocatedOutputBeforeExecution) {
  AddGenerate("s0", "v1", "s1", "GenerateMust");
  auto session = Initialize({"v1", "s1"});
  OrtValue input = PrngValue(42);
  OrtValue output = PrngValue(0);
  std::vector<OrtValue> fetches(2);
  fetches[1] = output;
  const NameMLValMap feeds{{"s0", input}};
  const std::vector<std::string> outputs{"v1", "s1"};

  const auto status = session->Run(RunOptions{}, feeds, outputs, &fetches);

  EXPECT_EQ(status.Code(), common::INVALID_ARGUMENT);
  EXPECT_THAT(status.ErrorMessage(), testing::HasSubstr("kernel declares MustInplace"));
  EXPECT_EQ(input.Get<TestPrng>().State(), 42u);
  EXPECT_EQ(output.Get<TestPrng>().State(), 0u);
  EXPECT_EQ(TestPrng::reused.load(), 0);
  EXPECT_EQ(TestPrng::copied.load(), 0);
}

TEST_F(OpaqueReuseTest, MustInplaceRejectsRepeatedFeedNameBeforeExecution) {
  AddGenerate("s0", "v1", "s1", "GenerateMust");
  auto session = Initialize({"v1", "s1"});
  OrtValue first = PrngValue(42);
  OrtValue last = PrngValue(7);
  const std::vector<std::string> feed_names{"s0", "s0"};
  const std::vector<OrtValue> feeds{first, last};
  const std::vector<std::string> outputs{"v1", "s1"};
  std::vector<OrtValue> fetches(2);
  fetches[1] = first;

  // Frame setup would bind the last feed, so the output must not be validated against the first.
  const auto status = session->Run(RunOptions{}, feed_names, feeds, outputs, &fetches);

  EXPECT_EQ(status.Code(), common::INVALID_ARGUMENT);
  EXPECT_THAT(status.ErrorMessage(), testing::HasSubstr("MustInplace input 's0' is fed more than once"));
  EXPECT_EQ(first.Get<TestPrng>().State(), 42u);
  EXPECT_EQ(last.Get<TestPrng>().State(), 7u);
  EXPECT_EQ(TestPrng::reused.load(), 0);
}

TEST_F(OpaqueReuseTest, MustInplaceAcceptsSameObjectIOBinding) {
  AddGenerate("s0", "v1", "s1", "GenerateMust");
  auto session = Initialize({"v1", "s1"});
  OrtValue state = PrngValue(42);
  std::unique_ptr<IOBinding> binding;
  ASSERT_STATUS_OK(session->NewIOBinding(&binding));
  ASSERT_STATUS_OK(binding->BindInput("s0", state));
  ASSERT_STATUS_OK(binding->BindOutput("v1"));
  ASSERT_STATUS_OK(binding->BindOutput("s1", state));

  ASSERT_STATUS_OK(session->Run(RunOptions{}, *binding));

  EXPECT_TRUE(binding->GetOutputs()[1].SharesDataWith(state));
  EXPECT_EQ(state.Get<TestPrng>().State(), 42u + 0x9e3779b97f4a7c15ULL);
  EXPECT_EQ(TestPrng::reused.load(), 1);
  EXPECT_EQ(TestPrng::copied.load(), 0);
}

TEST_F(OpaqueReuseTest, MustInplaceChainPreservesOwnershipAcrossRuns) {
  AddGenerate("s0", "v1", "s1", "GenerateMust");
  AddGenerate("s1", "v2", "s2", "GenerateMust");
  auto session = Initialize({"v1", "v2", "s2"});
  OrtValue state = PrngValue(42);
  const auto* object = &state.Get<TestPrng>();
  uint64_t expected_state = 42;
  for (int run = 0; run < 3; ++run) {
    auto values = Run(*session, {{"s0", state}}, {"v1", "v2", "s2"});
    expected_state += 0x9e3779b97f4a7c15ULL;
    expected_state += 0x9e3779b97f4a7c15ULL;
    EXPECT_EQ(&values[2].Get<TestPrng>(), object);
    EXPECT_TRUE(values[2].SharesDataWith(state));
    EXPECT_EQ(state.Get<TestPrng>().State(), expected_state);
    EXPECT_EQ(TestPrng::reused.load(), 2 * (run + 1));
    EXPECT_EQ(TestPrng::copied.load(), 0);
    EXPECT_EQ(TestPrng::created.load(), 1);
  }
}

TEST_F(OpaqueReuseTest, MustInplaceChainAcceptsRootPreallocatedOutput) {
  AddGenerate("s0", "v1", "s1", "GenerateMust");
  AddGenerate("s1", "v2", "s2", "GenerateMust");
  auto session = Initialize({"v1", "v2", "s2"});
  OrtValue state = PrngValue(42);
  std::vector<OrtValue> fetches(3);
  fetches[2] = state;
  const NameMLValMap feeds{{"s0", state}};
  const std::vector<std::string> outputs{"v1", "v2", "s2"};

  ASSERT_STATUS_OK(session->Run(RunOptions{}, feeds, outputs, &fetches));

  EXPECT_TRUE(fetches[2].SharesDataWith(state));
  EXPECT_EQ(state.Get<TestPrng>().State(), 0x3c6ef372fe94f854ULL);
  EXPECT_EQ(TestPrng::reused.load(), 2);
  EXPECT_EQ(TestPrng::copied.load(), 0);
}

TEST_F(OpaqueReuseTest, MustInplaceRejectsForkAtSessionInitialization) {
  AddSeed();
  AddGenerate("s0", "v1", "s1", "GenerateMust");
  AddGenerate("s0", "v2", "s2");

  ExpectInitializationFailure({"v1", "v2", "s1", "s2"}, "requires exclusive linear use");
}

TEST_F(OpaqueReuseTest, MustInplaceRejectsRepeatedInputAtSessionInitialization) {
  auto& graph = model_->MainGraph();
  graph.AddNode("repeated_input", "GenerateMustRepeated", "", {&State("s0"), &State("s0")},
                {&Scalar("v1", ONNX_NAMESPACE::TensorProto_DataType_FLOAT), &State("s1")},
                nullptr, kPrngDomain);

  ExpectInitializationFailure({"v1", "s1"}, "more than once");
}

TEST_F(OpaqueReuseTest, MustInplaceRejectsImplicitUseAtSessionInitialization) {
  AddSeed();
  AddGenerate("s0", "v1", "s1", "GenerateMust");
  auto& if_node = model_->MainGraph().AddNode(
      "capture_state", "If", "", {&Scalar("condition", ONNX_NAMESPACE::TensorProto_DataType_BOOL)},
      {&Scalar("branch_value", ONNX_NAMESPACE::TensorProto_DataType_FLOAT)});
  for (const char* name : {"then_branch", "else_branch"}) {
    ONNX_NAMESPACE::GraphProto branch;
    branch.set_name(name);
    auto& generate = *branch.add_node();
    generate.set_op_type("Generate");
    generate.set_domain(kPrngDomain);
    generate.add_input("s0");
    generate.add_output("branch_sample");
    generate.add_output("branch_state");
    auto& output = *branch.add_output();
    output.set_name("branch_sample");
    output.mutable_type()->mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
    output.mutable_type()->mutable_tensor_type()->mutable_shape();
    if_node.AddAttribute(name, branch);
  }

  ExpectInitializationFailure({"v1", "s1", "branch_value"}, "requires exclusive linear use");
}

TEST_F(OpaqueReuseTest, MustInplaceRejectsObservableInputAtSessionInitialization) {
  AddSeed();
  AddGenerate("s0", "v1", "s1", "GenerateMust");

  ExpectInitializationFailure({"s0", "v1", "s1"}, "because it is also a graph output");
}

TEST_F(OpaqueReuseTest, MustInplaceRejectsObservableAliasedAllocationAtSessionInitialization) {
  AddSeed();
  model_->MainGraph().AddNode("alias", "Alias", "", {&State("s0")}, {&State("alias")}, nullptr, kPrngDomain);
  AddGenerate("alias", "v1", "s1", "GenerateMust");

  ExpectInitializationFailure({"s0", "v1", "s1"}, "requires exclusive ownership of the MustInplace allocation");
}

TEST_F(OpaqueReuseTest, MustInplaceRejectsInvalidAndConflictingMappingsAtSessionInitialization) {
  AddSeed();
  AddGenerate("s0", "v1", "s1", "GenerateMustDuplicate");
  ExpectInitializationFailure({"v1", "s1"}, "multiple MustInplace mappings for output");
}

TEST_F(OpaqueReuseTest, MustInplaceRejectsOutOfRangeInputAtSessionInitialization) {
  AddSeed();
  AddGenerate("s0", "v1", "s1", "GenerateMustBadInput");
  ExpectInitializationFailure({"v1", "s1"}, "invalid MustInplace mapping (-1, 1)");
}

TEST_F(OpaqueReuseTest, MustInplaceRejectsOutOfRangeOutputAtSessionInitialization) {
  AddSeed();
  AddGenerate("s0", "v1", "s1", "GenerateMustBadOutput");
  ExpectInitializationFailure({"v1", "s1"}, "invalid MustInplace mapping (0, 2)");
}

TEST_F(OpaqueReuseTest, MustInplaceRejectsConflictingMayInplaceAtSessionInitialization) {
  AddSeed();
  AddGenerate("s0", "v1", "s1", "GenerateMustConflict");
  ExpectInitializationFailure({"v1", "s1"}, "alias declarations conflicting with MustInplace");
}

TEST_F(OpaqueReuseTest, MustInplaceRejectsConflictingAliasAtSessionInitialization) {
  AddSeed();
  AddGenerate("s0", "v1", "s1", "GenerateMustAlias");

  ExpectInitializationFailure({"v1", "s1"}, "alias declarations conflicting with MustInplace");
}

TEST_F(OpaqueReuseTest, MustInplaceRejectsIncompatibleOpaqueTypeAtSessionInitialization) {
  AddSeed();
  AddGenerate<TestPrng, OtherNamePrng>("s0", "v1", "s1", "GenerateMustOtherName");

  ExpectInitializationFailure({"v1", "s1"}, "incompatible MustInplace input");
}

TEST_F(OpaqueReuseTest, MustInplaceRejectsExternalOutputsAtSessionInitialization) {
  AddSeed();
  AddGenerate("s0", "v1", "s1", "GenerateMustExternal");

  ExpectInitializationFailure({"v1", "s1"}, "cannot combine MustInplace with external outputs");
}

TEST_F(OpaqueReuseTest, MustInplaceRejectsSubgraphAtSessionInitialization) {
  AddSeed();
  auto& if_node = model_->MainGraph().AddNode(
      "must_subgraph", "If", "", {&Scalar("condition", ONNX_NAMESPACE::TensorProto_DataType_BOOL)},
      {&Scalar("sample", ONNX_NAMESPACE::TensorProto_DataType_FLOAT)});
  for (const char* name : {"then_branch", "else_branch"}) {
    ONNX_NAMESPACE::GraphProto branch;
    branch.set_name(name);
    auto& generate = *branch.add_node();
    generate.set_op_type("GenerateMust");
    generate.set_domain(kPrngDomain);
    generate.add_input("s0");
    generate.add_output("branch_sample");
    generate.add_output("branch_state");
    auto& output = *branch.add_output();
    output.set_name("branch_sample");
    output.mutable_type()->mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
    output.mutable_type()->mutable_tensor_type()->mutable_shape();
    if_node.AddAttribute(name, branch);
  }

  ExpectInitializationFailure({"sample"}, "not supported in subgraphs");
}

TEST_F(OpaqueReuseTest, MustInplaceRejectsParallelExecutionAtSessionInitialization) {
  AddSeed();
  AddGenerate("s0", "v1", "s1", "GenerateMust");

  ExpectInitializationFailure({"v1", "s1"}, "not supported with parallel or multi-stream execution",
                              ExecutionMode::ORT_PARALLEL);
}

#ifdef ORT_ENABLE_STREAM
TEST_F(OpaqueReuseTest, MustInplaceRejectsMultiStreamExecutionAtSessionInitialization) {
  AddSeed();
  AddGenerate("s0", "v1", "s1", "GenerateMust");
  AddSeed("seed2", "t0", "seed2_node");
  AddGenerate("t0", "v2", "t1");

  ExpectInitializationFailure(
      {"v1", "s1", "v2", "t1"}, "not supported with parallel or multi-stream execution",
      ExecutionMode::ORT_SEQUENTIAL,
      R"({"type":"DeviceBasedPartitioner","streams":[["seed","v1"],["seed2_node","v2"]],"devices":["0","0"]})");
}

namespace {
class CopyFloatKernel final : public OpKernel {
 public:
  explicit CopyFloatKernel(const OpKernelInfo& info) : OpKernel(info) {}

  Status Compute(OpKernelContext* context) const override {
    const auto* input = context->Input<Tensor>(0);
    auto* output = context->Output(0, input->Shape());
    std::copy_n(input->Data<float>(), input->Shape().Size(), output->MutableData<float>());
    return Status::OK();
  }
};

// Places nodes on a non-CPU logical stream with host-memory I/O, so no GPU hardware is needed.
class HostIoDeviceExecutionProvider : public IExecutionProvider {
 public:
  HostIoDeviceExecutionProvider()
      : IExecutionProvider("OpaqueReuseHostIoDeviceEP", OrtDevice(OrtDevice::GPU, OrtDevice::MemType::DEFAULT, 0, 0)),
        registry_(std::make_shared<KernelRegistry>()) {
    ORT_THROW_IF_ERROR(registry_->Register(KernelCreateInfo(
        KernelDefBuilder()
            .SetName("Identity")
            .SetDomain(kOnnxDomain)
            .Provider(Type())
            .SinceVersion(13, 13)
            .TypeConstraint("T", DataTypeImpl::GetTensorType<float>())
            .InputMemoryType(OrtMemTypeCPUInput, 0)
            .OutputMemoryType(OrtMemTypeCPUOutput, 0)
            .Build(),
        [](FuncManager&, const OpKernelInfo& info, std::unique_ptr<OpKernel>& out) -> Status {
          out = std::make_unique<CopyFloatKernel>(info);
          return Status::OK();
        })));
  }

  std::shared_ptr<KernelRegistry> GetKernelRegistry() const override { return registry_; }

 private:
  std::shared_ptr<KernelRegistry> registry_;
};
}  // namespace

TEST_F(OpaqueReuseTest, MustInplaceRejectsMixedDeviceStreamsAtSessionInitialization) {
  AddSeed();
  AddGenerate("s0", "v1", "s1", "GenerateMust");
  model_->MainGraph().AddNode("device_identity", "Identity", "",
                              {&Scalar("v1", ONNX_NAMESPACE::TensorProto_DataType_FLOAT)},
                              {&Scalar("w1", ONNX_NAMESPACE::TensorProto_DataType_FLOAT)});

  // One stream per device type still counts as multi-stream execution.
  EXPECT_THAT([&] { Initialize({"w1", "s1"}, ExecutionMode::ORT_SEQUENTIAL, nullptr,
                               std::make_unique<HostIoDeviceExecutionProvider>()); },
              testing::ThrowsMessage<OnnxRuntimeException>(
                  testing::HasSubstr("not supported with parallel or multi-stream execution")));
}

TEST_F(OpaqueReuseTest, MixedDeviceStreamsWithoutMustInplaceInitialize) {
  AddSeed();
  AddGenerate("s0", "v1", "s1");
  model_->MainGraph().AddNode("device_identity", "Identity", "",
                              {&Scalar("v1", ONNX_NAMESPACE::TensorProto_DataType_FLOAT)},
                              {&Scalar("w1", ONNX_NAMESPACE::TensorProto_DataType_FLOAT)});

  auto session = Initialize({"w1", "s1"}, ExecutionMode::ORT_SEQUENTIAL, nullptr,
                            std::make_unique<HostIoDeviceExecutionProvider>());

  const auto& execution_plan = session->GetSessionState().GetExecutionPlan()->execution_plan;
  ASSERT_EQ(execution_plan.size(), 2u);
  EXPECT_EQ(execution_plan[0]->device_.Type(), OrtDevice::CPU);
  EXPECT_EQ(execution_plan[1]->device_.Type(), OrtDevice::GPU);
}
#endif

TEST_F(OpaqueReuseTest, MatchingTypeWithoutMayInplaceDoesNotReuse) {
  AddSeed();
  AddGenerate("s0", "v1", "s1", "GenerateCopy");
  AddGenerate("s1", "v2", "s2", "GenerateCopy");
  auto session = Initialize({"v1", "v2", "s2"});
  EXPECT_EQ(Plan(*session, "s1").alloc_kind, AllocKind::kAllocate);
  auto values = Run(*session, SeedFeed(), {"v1", "v2", "s2"});
  ExpectSamples(values);
  EXPECT_EQ(TestPrng::reused.load(), 0);
  EXPECT_EQ(TestPrng::copied.load(), 2);
}

TEST_F(OpaqueReuseTest, ParallelExecutionDoesNotReuse) {
  AddSeed();
  AddGenerate("s0", "v1", "s1");
  AddGenerate("s1", "v2", "s2");
  auto session = Initialize({"v1", "v2", "s2"}, ExecutionMode::ORT_PARALLEL);
  EXPECT_EQ(Plan(*session, "s1").alloc_kind, AllocKind::kAllocate);
  auto values = Run(*session, SeedFeed(), {"v1", "v2", "s2"});
  ExpectSamples(values);
  EXPECT_EQ(TestPrng::reused.load(), 0);
}

TEST_F(OpaqueReuseTest, DifferentOpaqueNamesDoNotReuse) {
  AddSeed();
  AddGenerate<TestPrng, OtherNamePrng>("s0", "v1", "s1", "ToOtherName");
  AddGenerate<OtherNamePrng, TestPrng>("s1", "v2", "s2", "FromOtherName");
  auto session = Initialize({"v1", "v2", "s2"});
  EXPECT_EQ(Plan(*session, "s1").alloc_kind, AllocKind::kAllocate);
  auto values = Run(*session, SeedFeed(), {"v1", "v2", "s2"});
  ExpectSamples(values);
  EXPECT_EQ(TestPrng::reused.load(), 0);
  EXPECT_EQ(TestPrng::copied.load(), 2);
}

TEST_F(OpaqueReuseTest, DifferentOpaqueDomainsDoNotReuse) {
  AddSeed();
  AddGenerate<TestPrng, OtherDomainPrng>("s0", "v1", "s1", "ToOtherDomain");
  AddGenerate<OtherDomainPrng, TestPrng>("s1", "v2", "s2", "FromOtherDomain");
  auto session = Initialize({"v1", "v2", "s2"});
  EXPECT_EQ(Plan(*session, "s1").alloc_kind, AllocKind::kAllocate);
  auto values = Run(*session, SeedFeed(), {"v1", "v2", "s2"});
  ExpectSamples(values);
  EXPECT_EQ(TestPrng::reused.load(), 0);
  EXPECT_EQ(TestPrng::copied.load(), 2);
}

TEST_F(OpaqueReuseTest, OptimizerAllocatesDistinctOwnedObjects) {
  const auto& seed = AddSeed();
  const auto& generate = AddGenerate("s0", "v1", "s1");
  ASSERT_STATUS_OK(model_->MainGraph().Resolve());
  CPUExecutionProvider provider{CPUExecutionProviderInfo{}};
  const std::function<bool(const std::string&)> is_sparse = [](const std::string&) { return false; };
  OptimizerExecutionFrame::Info info(
      {&seed, &generate}, InitializedTensorSet{}, model_->MainGraph().ModelPath(), provider, is_sparse,
      DefaultLoggingManager().DefaultLogger());
  OrtValue retained;
  {
    OptimizerExecutionFrame frame(info, {info.GetMLValueIndex("s1")});
    OrtValue* initial = nullptr;
    OrtValue* next = nullptr;
    ASSERT_STATUS_OK(frame.GetOrCreateNodeOutputMLValue(
        0, frame.GetNodeOffset(seed.Index()) + 1, nullptr, initial, seed));
    ASSERT_STATUS_OK(frame.GetOrCreateNodeOutputMLValue(
        1, frame.GetNodeOffset(generate.Index()) + 2, nullptr, next, generate));
    ASSERT_NE(initial, nullptr);
    ASSERT_NE(next, nullptr);
    EXPECT_NE(&initial->Get<TestPrng>(), &next->Get<TestPrng>());
    EXPECT_EQ(TestPrng::created.load(), 2);
    retained = *next;
  }
  EXPECT_EQ(TestPrng::destroyed.load(), 1);
  retained = OrtValue{};
  EXPECT_EQ(TestPrng::destroyed.load(), 2);
}

struct PluginCounterState {
  int created = 0;
  int released = 0;
};

void* ORT_API_CALL CreatePluginCounter(void* user_data) {
  ++static_cast<PluginCounterState*>(user_data)->created;
  return new int64_t(0);
}

void* ORT_API_CALL CreateNullPluginCounter(void* /*user_data*/) { return nullptr; }

void ORT_API_CALL ReleasePluginCounter(void* user_data, void* value) {
  ++static_cast<PluginCounterState*>(user_data)->released;
  delete static_cast<int64_t*>(value);
}

Status ToStatus(OrtStatus* status) {
  Ort::Status ort_status{status};
  ORT_RETURN_IF_NOT(ort_status.IsOK(), ort_status.GetErrorMessage());
  return Status::OK();
}

class MakePluginCounter final : public OpKernel {
 public:
  MakePluginCounter(const OpKernelInfo& info, const OrtDataType* type) : OpKernel(info), type_(type) {}
  Status Compute(OpKernelContext* ctx) const override {
    void* counter = nullptr;
    ORT_RETURN_IF_ERROR(ToStatus(Ort::GetEpApi().KernelContext_GetOpaqueOutput(
        reinterpret_cast<OrtKernelContext*>(ctx), 0, type_, &counter)));
    *static_cast<int64_t*>(counter) = *ctx->Input<Tensor>(0)->Data<int64_t>();
    return Status::OK();
  }

 private:
  const OrtDataType* type_;
};

class ReadPluginCounter final : public OpKernel {
 public:
  ReadPluginCounter(const OpKernelInfo& info, const OrtDataType* type) : OpKernel(info), type_(type) {}
  Status Compute(OpKernelContext* ctx) const override {
    const void* counter = nullptr;
    ORT_RETURN_IF_ERROR(ToStatus(Ort::GetEpApi().KernelContext_GetOpaqueInput(
        reinterpret_cast<const OrtKernelContext*>(ctx), 0, type_, &counter)));
    *ctx->Output(0, TensorShape{})->MutableData<int64_t>() = *static_cast<const int64_t*>(counter);
    return Status::OK();
  }

 private:
  const OrtDataType* type_;
};

using PluginCounterCheck =
    std::function<void(const Status& run_status, const std::vector<OrtValue>& fetches, MLDataType type)>;

// Runs MakeCounter -> ReadCounter in a real session, where kernel outputs are not allocated until requested.
void RunPluginCounterModel(OrtEpOpaqueTypeCreateFunc create, PluginCounterState& callback_state,
                           const PluginCounterCheck& check) {
  constexpr char kDomain[] = "ort.test.plugin";
  const OrtDataType* type = nullptr;
  ASSERT_STATUS_OK(ToStatus(Ort::GetEpApi().RegisterOpaqueDataType(
      kDomain, "Counter", sizeof(int64_t), create, ReleasePluginCounter, &callback_state, &type)));
  const auto* ml_type = reinterpret_cast<MLDataType>(type);
  const std::string type_string = DataTypeImpl::ToString(ml_type);

  {
    auto registry = std::make_shared<CustomRegistry>();
    OpSchema make("MakeCounter", __FILE__, __LINE__);
    make.SetDomain(kDomain).SinceVersion(1);
    make.Input(0, "seed", "Scalar seed", "tensor(int64)");
    make.Output(0, "counter", "Plugin counter", "T");
    make.TypeConstraint("T", {type_string}, "Plugin counter");
    OpSchema read("ReadCounter", __FILE__, __LINE__);
    read.SetDomain(kDomain).SinceVersion(1);
    read.Input(0, "counter", "Plugin counter", "T");
    read.Output(0, "value", "Counter value", "tensor(int64)");
    read.TypeConstraint("T", {type_string}, "Plugin counter");
    std::vector<OpSchema> schemas{make, read};
    ASSERT_STATUS_OK(registry->RegisterOpSet(schemas, kDomain, 0, 1));

    KernelDefBuilder make_def;
    make_def.SetName("MakeCounter").SetDomain(kDomain).SinceVersion(1).Provider(kCpuExecutionProvider);
    make_def.TypeConstraint("T", ml_type);
    ASSERT_STATUS_OK(registry->RegisterCustomKernel(
        make_def, [type](FuncManager&, const OpKernelInfo& info, std::unique_ptr<OpKernel>& kernel) {
          kernel = std::make_unique<MakePluginCounter>(info, type);
          return Status::OK();
        }));
    KernelDefBuilder read_def;
    read_def.SetName("ReadCounter").SetDomain(kDomain).SinceVersion(1).Provider(kCpuExecutionProvider);
    read_def.TypeConstraint("T", ml_type);
    ASSERT_STATUS_OK(registry->RegisterCustomKernel(
        read_def, [type](FuncManager&, const OpKernelInfo& info, std::unique_ptr<OpKernel>& kernel) {
          kernel = std::make_unique<ReadPluginCounter>(info, type);
          return Status::OK();
        }));

    Model model("PluginOpaque", false, ModelMetaData(), PathString(),
                IOnnxRuntimeOpSchemaRegistryList{registry->GetOpschemaRegistry()},
                std::unordered_map<std::string, int>{{kDomain, 1}, {kOnnxDomain, 13}},
                std::vector<ONNX_NAMESPACE::FunctionProto>{}, DefaultLoggingManager().DefaultLogger());
    auto& graph = model.MainGraph();
    TypeProto scalar;
    scalar.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
    scalar.mutable_tensor_type()->mutable_shape();
    auto& seed = graph.GetOrCreateNodeArg("seed", &scalar);
    auto& counter = graph.GetOrCreateNodeArg("counter", ml_type->GetTypeProto());
    auto& value = graph.GetOrCreateNodeArg("value", &scalar);
    graph.AddNode("make", "MakeCounter", "", {&seed}, {&counter}, nullptr, kDomain);
    graph.AddNode("read", "ReadCounter", "", {&counter}, {&value}, nullptr, kDomain);
    graph.SetOutputs({&value, &counter});
    ASSERT_STATUS_OK(graph.Resolve());

    SessionOptions options;
    InferenceSession session(options, GetEnvironment());
    ASSERT_STATUS_OK(session.RegisterCustomRegistry(registry));
    std::istringstream stream(model.ToProto().SerializeAsString());
    ASSERT_STATUS_OK(session.Load(stream));
    ASSERT_STATUS_OK(session.Initialize());

    OrtValue seed_value;
    CreateMLValue<int64_t>(CPUAllocator::DefaultInstance(), {}, {42}, &seed_value);
    std::vector<OrtValue> fetches;
    NameMLValMap feeds{{"seed", seed_value}};
    const std::vector<std::string> output_names{"value", "counter"};
    check(session.Run(RunOptions{}, feeds, output_names, &fetches), fetches, ml_type);
  }

  EXPECT_EQ(callback_state.released, callback_state.created);
  ASSERT_STATUS_OK(ToStatus(Ort::GetEpApi().UnregisterOpaqueDataType(type)));
}

TEST(PluginOpaqueTypeTest, KernelCreatesUnallocatedOutputInSession) {
  PluginCounterState callback_state;
  RunPluginCounterModel(CreatePluginCounter, callback_state,
                        [](const Status& run_status, const std::vector<OrtValue>& fetches, MLDataType type) {
                          ASSERT_STATUS_OK(run_status);
                          ASSERT_EQ(fetches.size(), 2u);
                          EXPECT_EQ(*fetches[0].Get<Tensor>().Data<int64_t>(), 42);
                          EXPECT_EQ(*static_cast<const int64_t*>(fetches[1].GetOpaqueData(type)), 42);
                        });
  EXPECT_EQ(callback_state.created, 1);
}

TEST(PluginOpaqueTypeTest, CreateCallbackFailureIsReportedByKernel) {
  PluginCounterState callback_state;
  RunPluginCounterModel(CreateNullPluginCounter, callback_state,
                        [](const Status& run_status, const std::vector<OrtValue>&, MLDataType) {
                          EXPECT_FALSE(run_status.IsOK());
                          EXPECT_THAT(run_status.ErrorMessage(),
                                      testing::HasSubstr("create callback returned null"));
                        });
  EXPECT_EQ(callback_state.released, 0);
}
}  // namespace
}  // namespace test
}  // namespace onnxruntime
