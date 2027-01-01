// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <atomic>
#include <bit>
#include <clocale>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <locale>
#include <random>
#include <sstream>

#include "gtest/gtest-spi.h"
#include "gtest/gtest.h"
#include "nlohmann/json.hpp"
#include "core/providers/get_execution_providers.h"
#include "test/unittest_util/op_tester.h"
#include "test/unittest_util/test_dynamic_plugin_ep.h"
#include "test/util/include/default_providers.h"

namespace onnxruntime::test {
namespace {

using Json = nlohmann::json;

constexpr const char* kMulId = "ai.onnx.Mul.opset14.float32_vector";

struct MulCase {
  const std::vector<int64_t> shape{2};
  const std::vector<float> left{2.0f, 3.0f};
  const std::vector<float> right{4.0f, 5.0f};
  const std::vector<float> expected{8.0f, 15.0f};
  const float absolute = 1e-6f;
  const float relative = 2e-6f;

  void AddTo(OpTester& tester, bool right_is_initializer = false, bool sorted = false) const {
    const BaseTester::DimsVariant dimensions = shape;
    tester.AddInput<float>("A", dimensions, left);
    tester.AddInput<float>("B", dimensions, right, right_is_initializer);
    tester.AddOutput<float>("Y", dimensions, expected, sorted, relative, absolute);
  }
};

void RunOnCpu(OpTester& tester, const std::unordered_set<std::string>& excluded = {}) {
  std::vector<std::unique_ptr<IExecutionProvider>> providers;
  providers.push_back(DefaultCpuExecutionProvider());
  tester.Run(BaseTester::ExpectResult::kExpectSuccess, "", excluded, nullptr, &providers);
}

uint32_t Bits(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

// Mirrors the generator, which parses JSON numbers as doubles and converts them to float32.
std::vector<uint32_t> Float32Bits(const Json& values) {
  std::vector<uint32_t> bits;
  for (const auto& value : values) {
    bits.push_back(Bits(static_cast<float>(value.get<double>())));
  }
  return bits;
}

std::vector<uint32_t> Float32Bits(const std::vector<float>& values) {
  std::vector<uint32_t> bits;
  for (const auto value : values) {
    bits.push_back(Bits(value));
  }
  return bits;
}

std::string ReadText(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary);
  std::ostringstream text;
  text << stream.rdbuf();
  return text.str();
}

class MissingTargetTester : public OpTester {
 public:
  MissingTargetTester() : OpTester("Mul", 14) {}

  void AddNodes(Graph& graph, std::vector<NodeArg*>& inputs, std::vector<NodeArg*>& outputs,
                std::vector<std::function<void(Node&)>>& attributes) override {
    OpTester::AddNodes(graph, inputs, outputs, attributes);
    auto& missing = graph.GetOrCreateNodeArg("missing_target", outputs.front()->TypeAsProto());
    graph.AddNode("extra_node", "Identity", "", {outputs.front()}, {&missing});
    graph.SetOutputs({outputs.front(), &missing});
  }
};

class CastRoundTripTester : public OpTester {
 public:
  CastRoundTripTester() : OpTester("Cast", 13) {}

  void AddNodes(Graph& graph, std::vector<NodeArg*>& inputs, std::vector<NodeArg*>& outputs,
                std::vector<std::function<void(Node&)>>&) override {
    auto intermediate_type = *inputs.front()->TypeAsProto();
    intermediate_type.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto::INT64);
    auto& intermediate = graph.GetOrCreateNodeArg("integer_intermediate", &intermediate_type);
    auto& to_integer = graph.AddNode("to_integer", "Cast", "", {inputs.front()}, {&intermediate});
    to_integer.AddAttribute("to", static_cast<int64_t>(ONNX_NAMESPACE::TensorProto::INT64));
    auto& to_float = graph.AddNode("to_float", "Cast", "", {&intermediate}, {outputs.front()});
    to_float.AddAttribute("to", static_cast<int64_t>(ONNX_NAMESPACE::TensorProto::FLOAT));
  }
};

// Sets an attribute directly on the node rather than through AddAttribute, so the test does not author it.
class UnauthoredAttributeTester : public OpTester {
 public:
  UnauthoredAttributeTester() : OpTester("Elu", 6) {}

  void AddNodes(Graph& graph, std::vector<NodeArg*>& inputs, std::vector<NodeArg*>& outputs,
                std::vector<std::function<void(Node&)>>& attributes) override {
    OpTester::AddNodes(graph, inputs, outputs, attributes);
    graph.Nodes().begin()->AddAttribute("alpha", 2.0f);
  }
};

class EpOpConformanceExportTest : public ::testing::Test {
 protected:
  void SetUp() override {
    static std::atomic<unsigned> sequence{0};
    root_ = std::filesystem::temp_directory_path() /
            ("ort_ep_export_" + std::to_string(std::random_device{}()) + "_" + std::to_string(sequence++));
    ASSERT_TRUE(std::filesystem::create_directory(root_));
  }

  void TearDown() override {
    std::error_code error;
    std::filesystem::remove_all(root_, error);
    EXPECT_FALSE(error) << error.message();
  }

  std::filesystem::path Output() const { return root_ / "definitions" / "exported.json"; }

  void Configure(OpTester& tester, const char* id = kMulId) const {
    tester.ConfigEpOpConformanceExport(Output().string(), id);
  }

  Json ReadCase() const {
    const auto document = Json::parse(ReadText(Output()));
    EXPECT_EQ(document.size(), 1U);
    EXPECT_EQ(document.at("cases").size(), 1U);
    return document.at("cases").at(0);
  }

  void ExpectNoExport() const { EXPECT_FALSE(std::filesystem::exists(Output())); }

  template <typename Run>
  void ExpectRejected(Run run, const std::string& reason) const {
    try {
      run();
      ADD_FAILURE() << "Export was not rejected; expected: " << reason;
    } catch (const std::exception& error) {
      EXPECT_NE(std::string(error.what()).find(reason), std::string::npos) << error.what();
    }
    ExpectNoExport();
  }

  std::filesystem::path root_;
  const MulCase authored_;
};

TEST_F(EpOpConformanceExportTest, OrdinaryRunWithoutExport) {
  OpTester tester("Mul", 14);
  authored_.AddTo(tester);
  ASSERT_NO_THROW(RunOnCpu(tester));
  ASSERT_EQ(tester.GetFetches().size(), 1U);
  ExpectNoExport();
}

TEST_F(EpOpConformanceExportTest, ExplicitOptionsWithoutExport) {
  OpTester tester("Mul", 14);
  authored_.AddTo(tester);
  SessionOptions options;
  std::vector<std::unique_ptr<IExecutionProvider>> providers;
  providers.push_back(DefaultCpuExecutionProvider());
  ASSERT_NO_THROW(tester.Run(options, BaseTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &providers));
  ASSERT_EQ(tester.GetFetches().size(), 1U);
  ExpectNoExport();
}

TEST_F(EpOpConformanceExportTest, MulFloat32Vector) {
  OpTester tester("Mul", 14);
  authored_.AddTo(tester);
  Configure(tester);
  ASSERT_NO_THROW(RunOnCpu(tester));
  const auto fetches = tester.GetFetches();
  ASSERT_EQ(fetches.size(), 1U);
  const auto& fetched = fetches.front().Get<Tensor>();
  ASSERT_EQ(fetched.Shape().Size(), static_cast<int64_t>(authored_.expected.size()));
  EXPECT_TRUE(std::equal(authored_.expected.begin(), authored_.expected.end(), fetched.Data<float>()));

  const auto exported = ReadCase();
  EXPECT_EQ(exported.at("id"), kMulId);
  EXPECT_FALSE(exported.contains("domain"));
  EXPECT_EQ(exported.at("operator"), "Mul");
  EXPECT_EQ(exported.at("opset"), 14);
  const auto& inputs = exported.at("inputs");
  ASSERT_EQ(inputs.size(), 2U);
  EXPECT_EQ(inputs[0].at("name"), "A");
  EXPECT_EQ(inputs[0].at("shape"), Json(authored_.shape));
  EXPECT_EQ(Float32Bits(inputs[0].at("values")), Float32Bits(authored_.left));
  EXPECT_FALSE(inputs[0].contains("initializer"));
  EXPECT_EQ(inputs[1].at("name"), "B");
  EXPECT_EQ(Float32Bits(inputs[1].at("values")), Float32Bits(authored_.right));
  const auto& outputs = exported.at("outputs");
  ASSERT_EQ(outputs.size(), 1U);
  EXPECT_EQ(outputs[0].at("name"), "Y");
  EXPECT_EQ(outputs[0].at("shape"), Json(authored_.shape));
  EXPECT_EQ(Float32Bits(outputs[0].at("values")), Float32Bits(authored_.expected));
  const auto& comparison = exported.at("comparison");
  EXPECT_EQ(Bits(static_cast<float>(comparison.at("atol").get<double>())), Bits(authored_.absolute));
  EXPECT_EQ(Bits(static_cast<float>(comparison.at("rtol").get<double>())), Bits(authored_.relative));
  EXPECT_FALSE(comparison.contains("nan_equal"));
  EXPECT_FALSE(exported.contains("attributes"));
  const auto* test_info = ::testing::UnitTest::GetInstance()->current_test_info();
  EXPECT_EQ(exported.at("migrated_from"),
            Json({{"suite", test_info->test_suite_name()}, {"test", test_info->name()}}));
}

// The golden file is also generated by the Python generator tests, pinning the exporter/generator contract.
TEST_F(EpOpConformanceExportTest, MatchesGoldenDefinition) {
  const float tiny = std::bit_cast<float>(uint32_t{0x15ae43fd});
  const std::vector<float> feed{-0.0f, tiny};
  const std::vector<float> expected{-0.0f, tiny, 1.5f, -2.0f};
  OpTester tester("Concat", 13);
  tester.AddAttribute<int64_t>("axis", 0);
  tester.AddInput<float>("A", {2}, feed);
  tester.AddInput<float>("B", {2}, {1.5f, -2.0f}, true);
  tester.AddOutput<float>("Y", {4}, expected);
  tester.SetOutputAbsErr("Y", 0.0f);
  Configure(tester, "ai.onnx.Concat.opset13.exporter_golden");
  ASSERT_NO_THROW(RunOnCpu(tester));

  const auto exported = Json::parse(ReadText(Output()));
  const auto golden = Json::parse(ReadText("testdata/ep_op_conformance/exporter_golden.json"));
  EXPECT_EQ(exported, golden) << exported.dump(2);
  // JSON number equality ignores the sign of zero, so compare float32 bits explicitly.
  const auto& exported_case = exported.at("cases").at(0);
  EXPECT_EQ(Float32Bits(exported_case.at("inputs").at(0).at("values")), Float32Bits(feed));
  EXPECT_EQ(Float32Bits(exported_case.at("outputs").at(0).at("values")), Float32Bits(expected));
}

#ifndef DISABLE_CONTRIB_OPS
TEST_F(EpOpConformanceExportTest, PreservesContribDomainAndOpset) {
  OpTester tester("Gelu", 1, kMSDomain);
  tester.AddInput<float>("X", {3}, {-1.0f, 0.0f, 1.0f});
  tester.AddOutput<float>("Y", {3}, {-0.15865525f, 0.0f, 0.84134475f}, false, 0.0f, 1e-6f);
  Configure(tester, "com.microsoft.Gelu.opset1.float32_vector");
  ASSERT_NO_THROW(RunOnCpu(tester));
  const auto exported = ReadCase();
  EXPECT_EQ(exported.at("domain"), kMSDomain);
  EXPECT_EQ(exported.at("operator"), "Gelu");
  EXPECT_EQ(exported.at("opset"), 1);
  // AddOutput treats a 0.0f tolerance argument as unset, so only the absolute tolerance is exported.
  EXPECT_EQ(exported.at("comparison"), Json::parse(R"({"atol": 1e-06})"));
}
#endif

TEST_F(EpOpConformanceExportTest, UnsetTolerancesAreOmitted) {
  OpTester tester("Mul", 14);
  tester.AddInput<float>("A", {2}, authored_.left);
  tester.AddInput<float>("B", {2}, authored_.right);
  tester.AddOutput<float>("Y", {2}, authored_.expected);
  Configure(tester);
  ASSERT_NO_THROW(RunOnCpu(tester));
  EXPECT_FALSE(ReadCase().contains("comparison"));
}

TEST_F(EpOpConformanceExportTest, ExportsIntsAttribute) {
  OpTester tester("Transpose", 7);
  tester.AddAttribute("perm", std::vector<int64_t>{1, 0});
  tester.AddInput<float>("X", {2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
  tester.AddOutput<float>("Y", {3, 2}, {1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f});
  Configure(tester, "ai.onnx.Transpose.opset7.perm_1_0");
  ASSERT_NO_THROW(RunOnCpu(tester));
  EXPECT_EQ(ReadCase().at("attributes"), Json::parse(R"({"perm": {"type": "ints", "value": [1, 0]}})"));
}

TEST_F(EpOpConformanceExportTest, ExportsAuthoredAttributeEqualToDefault) {
  OpTester tester("Softmax", 13);
  tester.AddAttribute<int64_t>("axis", -1);
  tester.AddInput<float>("X", {2}, {0.0f, 0.0f});
  tester.AddOutput<float>("Y", {2}, {0.5f, 0.5f});
  Configure(tester, "ai.onnx.Softmax.opset13.default_axis");
  ASSERT_NO_THROW(RunOnCpu(tester));
  EXPECT_EQ(ReadCase().at("attributes"), Json::parse(R"({"axis": {"type": "int", "value": -1}})"));
}

TEST_F(EpOpConformanceExportTest, AcceptsSchemaDefaultAttributesAndMultipleOutputs) {
  OpTester tester("Split", 13);
  tester.AddInput<float>("X", {2}, {1.0f, 2.0f});
  tester.AddOutput<float>("Y0", {1}, {1.0f});
  tester.AddOutput<float>("Y1", {1}, {2.0f});
  Configure(tester, "ai.onnx.Split.opset13.float32_two_outputs");
  ASSERT_NO_THROW(RunOnCpu(tester));
  const auto exported = ReadCase();
  EXPECT_FALSE(exported.contains("attributes"));
  ASSERT_EQ(exported.at("outputs").size(), 2U);
  EXPECT_EQ(exported.at("outputs").at(0).at("name"), "Y0");
  EXPECT_EQ(exported.at("outputs").at(1).at("name"), "Y1");
}

TEST_F(EpOpConformanceExportTest, PreservesFloat32ToleranceBits) {
  const float actual = std::nextafter(1.0f, 2.0f);
  const float absolute = std::ldexp(1.0f, -24);
  const float relative = std::nextafter(absolute, 0.0f);
  OpTester tester("Identity", 14);
  tester.AddInput<float>("X", {1}, {actual});
  tester.AddOutput<float>("Y", {1}, {actual}, false, relative, absolute);
  Configure(tester, "ai.onnx.Identity.opset14.tolerance_bits");
  ASSERT_NO_THROW(RunOnCpu(tester));
  const auto exported = ReadCase();
  const auto& comparison = exported.at("comparison");
  EXPECT_EQ(Bits(static_cast<float>(comparison.at("atol").get<double>())), Bits(absolute));
  EXPECT_EQ(Bits(static_cast<float>(comparison.at("rtol").get<double>())), Bits(relative));
  EXPECT_EQ(Float32Bits(exported.at("inputs").at(0).at("values")), Float32Bits(std::vector<float>{actual}));
}

// The shortest text for FLT_MAX exceeds it as a double, which the generator would reject.
TEST_F(EpOpConformanceExportTest, MaxFloatToleranceStaysInFloat32Range) {
  const float max = std::numeric_limits<float>::max();
  OpTester tester("Identity", 14);
  tester.AddInput<float>("X", {1}, {1.0f});
  tester.AddOutput<float>("Y", {1}, {1.0f}, false, max, max);
  Configure(tester, "ai.onnx.Identity.opset14.max_tolerance");
  ASSERT_NO_THROW(RunOnCpu(tester));
  for (const char* key : {"atol", "rtol"}) {
    const double tolerance = ReadCase().at("comparison").at(key).get<double>();
    EXPECT_LE(tolerance, static_cast<double>(max)) << key;
    EXPECT_EQ(Bits(static_cast<float>(tolerance)), Bits(max)) << key;
  }
}

// Sets a global locale with a comma decimal separator, if one is installed, and restores the previous one.
class CommaDecimalLocale {
 public:
  CommaDecimalLocale() : previous_c_(std::setlocale(LC_ALL, nullptr)), previous_cpp_(std::locale()) {
    for (const char* name : {"de_DE.UTF-8", "de_DE.utf8", "de_DE", "German_Germany.1252", "de-DE"}) {
      if (std::setlocale(LC_ALL, name) != nullptr && std::localeconv()->decimal_point[0] == ',') {
        try {
          std::locale::global(std::locale(name));
          active_ = true;
          return;
        } catch (const std::runtime_error&) {
        }
      }
    }
    std::setlocale(LC_ALL, previous_c_.c_str());
  }

  ~CommaDecimalLocale() {
    std::locale::global(previous_cpp_);
    std::setlocale(LC_ALL, previous_c_.c_str());
  }

  bool active() const { return active_; }

 private:
  const std::string previous_c_;
  const std::locale previous_cpp_;
  bool active_ = false;
};

TEST_F(EpOpConformanceExportTest, NumbersIgnoreTheGlobalLocale) {
  CommaDecimalLocale locale;
  if (!locale.active()) {
    GTEST_SKIP() << "No locale with a comma decimal separator is installed";
  }
  OpTester tester("Identity", 14);
  tester.AddInput<float>("X", {2}, {1.5f, -2.25f});
  tester.AddOutput<float>("Y", {2}, {1.5f, -2.25f}, false, 0.5f, 0.25f);
  Configure(tester, "ai.onnx.Identity.opset14.comma_locale");
  ASSERT_NO_THROW(RunOnCpu(tester));
  const auto exported = ReadCase();
  EXPECT_EQ(Float32Bits(exported.at("inputs").at(0).at("values")), Float32Bits(std::vector<float>{1.5f, -2.25f}));
  EXPECT_EQ(exported.at("comparison").at("atol").get<double>(), 0.25);
  EXPECT_EQ(exported.at("comparison").at("rtol").get<double>(), 0.5);
}

TEST_F(EpOpConformanceExportTest, CapturesOnlyOneInvocation) {
  OpTester tester("Mul", 14);
  authored_.AddTo(tester);
  Configure(tester);
  ASSERT_NO_THROW(RunOnCpu(tester));
  const auto first = ReadText(Output());
  ASSERT_NO_THROW(RunOnCpu(tester));
  EXPECT_EQ(ReadText(Output()), first);
}

TEST_F(EpOpConformanceExportTest, ExistingFileIsNotOverwritten) {
  std::filesystem::create_directories(Output().parent_path());
  const std::string sentinel = "existing authored definition";
  std::ofstream(Output(), std::ios::binary) << sentinel;
  OpTester tester("Mul", 14);
  authored_.AddTo(tester);
  Configure(tester);
  EXPECT_THROW(RunOnCpu(tester), OnnxRuntimeException);
  EXPECT_EQ(ReadText(Output()), sentinel);
}

TEST_F(EpOpConformanceExportTest, ReportsExcludedProviders) {
  OpTester tester("Mul", 14);
  authored_.AddTo(tester);
  Configure(tester);
  ::testing::internal::CaptureStderr();
  ASSERT_NO_THROW(RunOnCpu(tester, {kCudaExecutionProvider}));
  const auto messages = ::testing::internal::GetCapturedStderr();
  EXPECT_NE(messages.find(std::string("excludes providers: ") + kCudaExecutionProvider), std::string::npos)
      << messages;
  EXPECT_TRUE(std::filesystem::exists(Output()));
}

TEST_F(EpOpConformanceExportTest, RejectsInvalidCaseId) {
  for (const char* id : {"Mul", "ai.onnx.Mul.opset14.", "ai.onnx.Mul.opset14.bad-variant", "ai.onnx.opset14.opset14.x"}) {
    SCOPED_TRACE(id);
    OpTester tester("Mul", 14);
    authored_.AddTo(tester);
    Configure(tester, id);
    ExpectRejected([&] { RunOnCpu(tester); }, "a case ID of the form");
  }
}

TEST_F(EpOpConformanceExportTest, RejectsCaseIdNotMatchingOperatorAndOpset) {
  OpTester tester("Mul", 14);
  authored_.AddTo(tester);
  Configure(tester, "ai.onnx.Mul.opset13.float32_vector");
  ExpectRejected([&] { RunOnCpu(tester); }, "to start with 'ai.onnx.Mul.opset14.'");
}

TEST_F(EpOpConformanceExportTest, RejectsMultipleRuns) {
  OpTester tester("Mul", 14);
  authored_.AddTo(tester);
  tester.SetNumRunCalls(2);
  Configure(tester);
  ExpectRejected([&] { RunOnCpu(tester); }, "exactly one run");
}

TEST_F(EpOpConformanceExportTest, RejectsCustomVerifier) {
  OpTester tester("Mul", 14);
  authored_.AddTo(tester);
  tester.SetCustomOutputVerifier([](const std::vector<OrtValue>&, const std::string&) {});
  Configure(tester);
  ExpectRejected([&] { RunOnCpu(tester); }, "standard output verifier");
}

TEST_F(EpOpConformanceExportTest, RejectsDisabledVerification) {
  OpTester tester("Mul", 14, kOnnxDomain, false);
  authored_.AddTo(tester);
  Configure(tester);
  ExpectRejected([&] { RunOnCpu(tester); }, "standard output verifier");
}

TEST_F(EpOpConformanceExportTest, RejectsNonFloat32FeedAndOutput) {
  OpTester tester("Mul", 14);
  tester.AddInput<int32_t>("A", {1}, {1});
  tester.AddInput<int32_t>("B", {1}, {1});
  tester.AddOutput<int32_t>("Y", {1}, {1});
  Configure(tester);
  ExpectRejected([&] { RunOnCpu(tester); }, "float32");
}

TEST_F(EpOpConformanceExportTest, RejectsNonFloat32Initializer) {
  OpTester tester("Reshape", 14);
  tester.AddInput<float>("data", BaseTester::DimsVariant(authored_.shape), authored_.left);
  tester.AddInput<int64_t>("shape", {1}, authored_.shape, true);
  tester.AddOutput<float>("reshaped", BaseTester::DimsVariant(authored_.shape), authored_.left);
  Configure(tester, "ai.onnx.Reshape.opset14.int64_shape");
  ExpectRejected([&] { RunOnCpu(tester); }, "float32 initializers");
}

TEST_F(EpOpConformanceExportTest, RejectsUnsupportedAttributeType) {
  OpTester tester("Elu", 6);
  tester.AddAttribute<float>("alpha", 2.0f);
  tester.AddInput<float>("X", {1}, {1.0f});
  tester.AddOutput<float>("Y", {1}, {1.0f});
  Configure(tester, "ai.onnx.Elu.opset6.alpha");
  ExpectRejected([&] { RunOnCpu(tester); }, "supports only int and ints attributes; 'alpha' has type FLOAT");
}

TEST_F(EpOpConformanceExportTest, RejectsMultiNodeGraph) {
  CastRoundTripTester tester;
  tester.AddInput<float>("X", {2}, {2.0f, 3.0f});
  tester.AddOutput<float>("Y", {2}, {2.0f, 3.0f});
  Configure(tester);
  ExpectRejected([&] { RunOnCpu(tester); }, "single-node");
}

TEST_F(EpOpConformanceExportTest, RejectsMissingOutputTarget) {
  MissingTargetTester tester;
  authored_.AddTo(tester);
  Configure(tester);
  ExpectRejected([&] { RunOnCpu(tester); }, "single-node");
}

TEST_F(EpOpConformanceExportTest, RejectsUnauthoredNonDefaultAttribute) {
  UnauthoredAttributeTester tester;
  tester.AddInput<float>("X", {1}, {1.0f});
  tester.AddOutput<float>("Y", {1}, {1.0f});
  Configure(tester, "ai.onnx.Elu.opset6.unauthored_alpha");
  ExpectRejected([&] { RunOnCpu(tester); }, "'alpha' that the test did not author");
}

TEST_F(EpOpConformanceExportTest, RejectsMissingOptionalInput) {
  OpTester tester("Clip", 13);
  tester.AddInput<float>("input", BaseTester::DimsVariant(authored_.shape), authored_.left);
  tester.AddOptionalInputEdge<float>();
  tester.AddInput<float>("max", {}, {10.0f});
  tester.AddOutput<float>("output", BaseTester::DimsVariant(authored_.shape), authored_.left);
  Configure(tester, "ai.onnx.Clip.opset13.missing_min");
  ExpectRejected([&] { RunOnCpu(tester); }, "missing optional inputs");
}

TEST_F(EpOpConformanceExportTest, RejectsSymbolicDimensions) {
  OpTester tester("Mul", 14);
  const std::vector<std::string> dim_params{"batch"};
  tester.AddInput<float>("A", {2}, authored_.left, false, &dim_params);
  tester.AddInput<float>("B", {2}, authored_.right);
  tester.AddOutput<float>("Y", {2}, authored_.expected);
  Configure(tester);
  ExpectRejected([&] { RunOnCpu(tester); }, "concrete declared dimensions");
}

TEST_F(EpOpConformanceExportTest, RejectsMissingDeclaredShapes) {
  OpTester tester("Mul", 14);
  tester.AddShapeToTensorData(false);
  authored_.AddTo(tester);
  Configure(tester);
  ExpectRejected([&] { RunOnCpu(tester); }, "declared float32 tensor shapes");
}

TEST_F(EpOpConformanceExportTest, RejectsDifferentOutputTolerances) {
  OpTester tester("Split", 13);
  tester.AddInput<float>("X", {2}, {1.0f, 2.0f});
  tester.AddOutput<float>("Y0", {1}, {1.0f}, false, 0.0f, 1e-5f);
  tester.AddOutput<float>("Y1", {1}, {2.0f}, false, 0.0f, 1e-3f);
  Configure(tester, "ai.onnx.Split.opset13.mixed_tolerances");
  ExpectRejected([&] { RunOnCpu(tester); }, "different tolerances per output");
}

TEST_F(EpOpConformanceExportTest, RejectsNonFiniteValues) {
  const float infinity = std::numeric_limits<float>::infinity();
  OpTester tester("Identity", 14);
  tester.AddInput<float>("X", {1}, {infinity});
  tester.AddOutput<float>("Y", {1}, {infinity});
  Configure(tester, "ai.onnx.Identity.opset14.infinity");
  ExpectRejected([&] { RunOnCpu(tester); }, "NaN or infinity");
}

TEST_F(EpOpConformanceExportTest, RejectsTensorsAboveInlineLimit) {
  const std::vector<float> values(1025, 1.0f);
  OpTester tester("Identity", 14);
  tester.AddInput<float>("X", {1025}, values);
  tester.AddOutput<float>("Y", {1025}, values);
  Configure(tester, "ai.onnx.Identity.opset14.large");
  ExpectRejected([&] { RunOnCpu(tester); }, "at most 1024 elements");
}

TEST_F(EpOpConformanceExportTest, RejectsCustomRegistry) {
  OpTester tester("Mul", 14);
  authored_.AddTo(tester);
  tester.AddCustomOpRegistry(std::make_shared<CustomRegistry>());
  Configure(tester);
  ExpectRejected([&] { RunOnCpu(tester); }, "custom registries");
}

TEST_F(EpOpConformanceExportTest, RejectsSortedOutputs) {
  OpTester tester("Mul", 14);
  authored_.AddTo(tester, false, true);
  Configure(tester);
  ExpectRejected([&] { RunOnCpu(tester); }, "sorted outputs");
}

TEST_F(EpOpConformanceExportTest, RejectsCustomConfigurationBeforeLegacyRun) {
  for (int configuration = 0; configuration != 3; ++configuration) {
    OpTester tester("Mul", 14);
    authored_.AddTo(tester);
    Configure(tester);
    if (configuration == 0) tester.Config(SessionOptions{});
    if (configuration == 1) tester.Config(static_cast<const RunOptions*>(nullptr));
    if (configuration == 2) tester.Config(Graph::ResolveOptions{});
    ExpectRejected([&] { RunOnCpu(tester); }, "customized");
  }
}

TEST_F(EpOpConformanceExportTest, RejectsDefaultOptimizedRunWithConfig) {
  OpTester tester("Mul", 14);
  authored_.AddTo(tester);
  Configure(tester);
  tester.ConfigEp(DefaultCpuExecutionProvider());
  ExpectRejected([&] { tester.RunWithConfig(); }, "unoptimized");
}

TEST_F(EpOpConformanceExportTest, RejectsExplicitSessionOptionsOverload) {
  OpTester tester("Mul", 14);
  authored_.AddTo(tester);
  Configure(tester);
  SessionOptions options;
  options.graph_optimization_level = TransformerLevel::Default;
  ExpectRejected([&] { tester.Run(options); }, "customized");
}

TEST_F(EpOpConformanceExportTest, RejectsExpectedFailure) {
  OpTester tester("Mul", 14);
  authored_.AddTo(tester);
  Configure(tester);
  ExpectRejected([&] { tester.Run(BaseTester::ExpectResult::kExpectFailure); }, "expected failures");
}

TEST_F(EpOpConformanceExportTest, RequiresAnEpToVerifyOutputs) {
  // The CPU EP has no Add kernel before opset 7. OpTester's default run skips an EP that can't take every node with
  // only a warning, so with the other EPs excluded, the run passes without any EP running the test.
  // TODO: OpTester could instead skip a test that no EP ran, including in TensorRT builds, which also allow a run in
  // which no EP ran. Then the exporter would no longer need this check, and this test could be removed.
  OpTester tester("Add", 6);
  tester.AddInput<float>("A", {2}, {1, 2});
  tester.AddInput<float>("B", {2}, {3, 4});
  tester.AddOutput<float>("C", {2}, {4, 6});
  Configure(tester, "ai.onnx.Add.opset6.unverified");
  std::unordered_set<std::string> excluded(GetAllExecutionProviderNames().begin(), GetAllExecutionProviderNames().end());
  excluded.erase(kCpuExecutionProvider);
  if (const auto plugin_ep = dynamic_plugin_ep_infra::GetEpName()) {
    excluded.insert(*plugin_ep);
  }
  EXPECT_NONFATAL_FAILURE(tester.Run(BaseTester::ExpectResult::kExpectSuccess, "", excluded),
                          "no EP ran the test and verified its outputs");
  ExpectNoExport();
}

TEST_F(EpOpConformanceExportTest, RejectsLegacyRunOptions) {
  OpTester tester("Mul", 14);
  authored_.AddTo(tester);
  RunOptions options;
  Configure(tester);
  ExpectRejected([&] { tester.Run(BaseTester::ExpectResult::kExpectSuccess, "", {}, &options); }, "customized");
}

TEST_F(EpOpConformanceExportTest, RejectsLegacyParallelExecution) {
  OpTester tester("Mul", 14);
  authored_.AddTo(tester);
  Configure(tester);
  ExpectRejected(
      [&] {
        tester.Run(BaseTester::ExpectResult::kExpectSuccess, "", {}, nullptr, nullptr, ExecutionMode::ORT_PARALLEL);
      },
      "baseline session semantics");
}

TEST_F(EpOpConformanceExportTest, RejectsLegacyResolveOptions) {
  OpTester tester("Mul", 14);
  authored_.AddTo(tester);
  Graph::ResolveOptions options;
  options.override_types = true;
  Configure(tester);
  ExpectRejected(
      [&] {
        tester.Run(BaseTester::ExpectResult::kExpectSuccess, "", {}, nullptr, nullptr, ExecutionMode::ORT_SEQUENTIAL,
                   options);
      },
      "customized resolve options");
}

}  // namespace
}  // namespace onnxruntime::test
