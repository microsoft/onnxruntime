// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Runs the generated EP op conformance cases on each built-in EP in the build. EPs are created with the same factories
// that OpTester uses, so their configuration matches the C++ operator tests that the cases replace.

#include <cctype>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "core/framework/tensor.h"
#include "core/session/ep_graph_assignment_info.h"
#include "core/session/inference_session.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/ep_op_conformance/library/case.h"
#include "test/ep_op_conformance/library/protocol.h"
#include "test/unittest_util/framework_test_utils.h"
#include "test/util/include/default_providers.h"
#include "test/util/include/test_environment.h"

namespace onnxruntime::test {
namespace {

namespace conformance = ep_op_conformance;
namespace fs = std::filesystem;

#ifdef ORT_EP_OP_CONFORMANCE_TEST_CASES_GENERATED
constexpr bool kCasesGenerated = true;
#else
constexpr bool kCasesGenerated = false;
#endif

// Relative to the working directory, like other test data. Cases are generated at build time; skip profiles are
// checked in under onnxruntime/test/testdata/ep_op_conformance/profiles.
fs::path CasesDirectory() { return fs::path("testdata") / "ep_op_conformance" / "cases"; }
fs::path ProfilesDirectory() { return fs::path("testdata") / "ep_op_conformance" / "profiles"; }

struct BuiltinEp {
  std::string label;    // Test name component and profile file name.
  std::string ep_name;  // The EP that every node must be assigned to.
  std::function<std::unique_ptr<IExecutionProvider>()> create;
};

// Mirrors the EPs that OpTester runs, limited to EPs with a CI lane that executes tests.
const std::vector<BuiltinEp>& BuiltinEps() {
  static const std::vector<BuiltinEp> eps = [] {
    std::vector<BuiltinEp> result;
#ifdef USE_TENSORRT
    // OpTester runs only the TensorRT EP in TensorRT builds.
    result.push_back({kTensorrtExecutionProvider, kTensorrtExecutionProvider,
                      [] { return DefaultTensorrtExecutionProvider(); }});
#else
    result.push_back({kCpuExecutionProvider, kCpuExecutionProvider, [] { return DefaultCpuExecutionProvider(); }});
#ifdef USE_CUDA
    result.push_back({kCudaExecutionProvider, kCudaExecutionProvider, [] { return DefaultCudaExecutionProvider(); }});
#ifdef ENABLE_CUDA_NHWC_OPS
    result.push_back({kCudaNHWCExecutionProvider, kCudaExecutionProvider,
                      [] { return DefaultCudaNHWCExecutionProvider(); }});
#endif
#endif
#ifdef USE_OPENVINO
    result.push_back({kOpenVINOExecutionProvider, kOpenVINOExecutionProvider,
                      [] { return DefaultOpenVINOExecutionProvider(); }});
#endif
#ifdef USE_DML
    result.push_back({kDmlExecutionProvider, kDmlExecutionProvider, [] { return DefaultDmlExecutionProvider(); }});
#endif
#ifdef USE_NNAPI
    result.push_back({kNnapiExecutionProvider, kNnapiExecutionProvider,
                      [] { return DefaultNnapiExecutionProvider(); }});
#endif
#ifdef USE_COREML
    result.push_back({kCoreMLExecutionProvider, kCoreMLExecutionProvider,
                      [] { return DefaultCoreMLExecutionProvider(); }});
    result.push_back({std::string(kCoreMLExecutionProvider) + "_MLProgram", kCoreMLExecutionProvider,
                      [] { return DefaultCoreMLExecutionProvider(/*use_mlprogram*/ true); }});
#endif
#ifdef USE_XNNPACK
    result.push_back({kXnnpackExecutionProvider, kXnnpackExecutionProvider,
                      [] { return DefaultXnnpackExecutionProvider(); }});
#endif
#if defined(USE_WEBGPU) && !defined(ORT_USE_EP_API_ADAPTERS)
    result.push_back({kWebGpuExecutionProvider, kWebGpuExecutionProvider,
                      [] { return DefaultWebGpuExecutionProvider(); }});
#endif
#endif  // USE_TENSORRT
    return result;
  }();
  return eps;
}

// Converts both error statuses and exceptions from ORT internals into a conformance status.
template <typename Function>
conformance::Status Guard(Function&& function) {
  conformance::Status result;
  ORT_TRY {
    const common::Status status = function();
    if (!status.IsOK()) {
      result = conformance::Status::Error(status.ErrorMessage());
    }
  }
  ORT_CATCH(const std::exception& error) {
    ORT_HANDLE_EXCEPTION([&]() { result = conformance::Status::Error(error.what()); });
  }
  return result;
}

class BuiltinPreparedCase : public conformance::PreparedCase {
 public:
  explicit BuiltinPreparedCase(std::unique_ptr<InferenceSession> session) : session_(std::move(session)) {}

  conformance::Result<std::vector<conformance::Assignment>> Assignments() const override {
    std::vector<conformance::Assignment> assignments;
    for (const auto* subgraph : session_->GetEpGraphAssignmentInfo()) {
      for (const auto* node : subgraph->nodes) {
        assignments.push_back({node->name, subgraph->ep_name, node->op_type});
      }
    }
    return assignments;
  }

  conformance::Result<std::vector<conformance::Tensor>> Run(const std::vector<conformance::Tensor>& inputs,
                                                            const std::vector<std::string>& output_names) override {
    std::vector<OrtValue> fetches;
    auto status = Guard([&]() {
      auto allocator = TestCPUExecutionProvider()->CreatePreferredAllocators()[0];
      NameMLValMap feeds;
      for (const auto& input : inputs) {
        OrtValue value;
        CreateMLValue<float>(allocator, input.shape, input.values, &value);
        feeds.emplace(input.name, std::move(value));
      }
      return session_->Run(RunOptions{}, feeds, output_names, &fetches);
    });
    if (!status.ok()) {
      return status;
    }

    std::vector<conformance::Tensor> outputs;
    for (size_t index = 0; index < fetches.size(); ++index) {
      if (!fetches[index].IsTensor()) {
        return conformance::Status::Error("Expected dense tensor output: " + output_names[index]);
      }
      const auto& tensor = fetches[index].Get<Tensor>();
      if (!tensor.IsDataType<float>() || tensor.Location().device.Type() != OrtDevice::CPU) {
        return conformance::Status::Error("Expected a float32 CPU tensor for output: " + output_names[index]);
      }
      const auto dims = tensor.Shape().GetDims();
      const auto values = tensor.DataAsSpan<float>();
      outputs.push_back({output_names[index], {dims.begin(), dims.end()}, {values.begin(), values.end()}});
    }
    return outputs;
  }

 private:
  std::unique_ptr<InferenceSession> session_;
};

class BuiltinTarget : public conformance::Target {
 public:
  explicit BuiltinTarget(const BuiltinEp& ep) : ep_(ep) {}

  const std::string& EpName() const override { return ep_.ep_name; }

  // Whether the EP factory returned no EP, as it does when the EP cannot run in this environment.
  bool unavailable() const { return unavailable_; }

  conformance::Result<std::unique_ptr<conformance::PreparedCase>> Prepare(
      const conformance::Case& test_case) override {
    auto ep = ep_.create();
    if (!ep) {
      unavailable_ = true;
      return conformance::Status::Error(ep_.label + " is not available");
    }
    if (ep->Type() != ep_.ep_name) {
      return conformance::Status::Error(ep_.label + " created " + ep->Type() + " instead of " + ep_.ep_name);
    }

    SessionOptions options;
    options.session_logid = test_case.id;
    if constexpr (conformance::SessionPolicy::kDisableGraphOptimizations) {
      options.graph_optimization_level = TransformerLevel::Default;
    }
    if (ep_.ep_name == kDmlExecutionProvider) {
      // Matches OpTester's DML session settings.
      options.enable_mem_pattern = false;
      options.execution_mode = ExecutionMode::ORT_SEQUENTIAL;
    }

    std::unique_ptr<InferenceSession> session;
    auto status = Guard([&]() -> common::Status {
      ORT_RETURN_IF_ERROR(options.config_options.AddConfigEntry(kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1"));
      if (conformance::SessionPolicy::DisableCpuFallback(ep_.ep_name)) {
        ORT_RETURN_IF_ERROR(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
      }
      session = std::make_unique<InferenceSession>(options, GetEnvironment());
      ORT_RETURN_IF_ERROR(session->RegisterExecutionProvider(std::move(ep)));
      ORT_RETURN_IF_ERROR(session->Load(test_case.model.data(), static_cast<int>(test_case.model.size())));
      return session->Initialize();
    });
    if (!status.ok()) {
      return status;
    }
    return std::unique_ptr<conformance::PreparedCase>(std::make_unique<BuiltinPreparedCase>(std::move(session)));
  }

 private:
  const BuiltinEp& ep_;
  bool unavailable_{};
};

// Reads the EP's skip profile, if it has one. Every skip must name a case and give a reason.
conformance::Result<conformance::Skips> LoadSkips(const BuiltinEp& ep, const std::vector<conformance::Case>& cases) {
  const auto path = ProfilesDirectory() / (ep.label + ".json");
  std::error_code error;
  if (!fs::exists(path, error)) {
    return conformance::Skips{};
  }
  auto text = conformance::ReadFile(path);
  if (!text.ok()) {
    return text.status();
  }
  auto parsed = conformance::ParseJson(text.value(), path.string());
  if (!parsed.ok()) {
    return parsed.status();
  }
  const auto& profile = parsed.value();
  EP_OP_CONFORMANCE_RETURN_IF_ERROR(conformance::CheckFields(profile, {"schema_version", "kind", "ep_name", "skips"}));
  if (profile.value("schema_version", conformance::Json()) != 1 ||
      profile.value("kind", conformance::Json()) != "builtin" ||
      profile.value("ep_name", conformance::Json()) != ep.ep_name) {
    return conformance::Status::Error("Invalid built-in profile " + path.string() +
                                      ": requires schema_version 1, kind \"builtin\", and ep_name " + ep.ep_name);
  }
  conformance::Skips skips;
  if (const auto entries = profile.find("skips"); entries != profile.end()) {
    if (!entries->is_object()) {
      return conformance::Status::Error("Profile skips must map case IDs to reasons: " + path.string());
    }
    for (const auto& [id, reason] : entries->items()) {
      if (!reason.is_string()) {
        return conformance::Status::Error("Profile skips must map case IDs to reasons: " + path.string());
      }
      skips.emplace(id, reason.get<std::string>());
    }
  }
  if (auto valid = conformance::ValidateSkips(cases, skips); !valid.ok()) {
    return conformance::Status::Error(path.string() + ": " + valid.message());
  }
  if (skips.size() == cases.size()) {
    // Matches the runner, for which a run with every case skipped is unsuccessful.
    return conformance::Status::Error(path.string() + ": a profile cannot skip every case");
  }
  return skips;
}

struct Corpus {
  conformance::Status status;  // An error if the cases or a profile cannot be loaded.
  std::vector<conformance::Case> cases;
  std::vector<conformance::Skips> skips;  // Indexed like BuiltinEps().
};

const Corpus& GetCorpus() {
  static const Corpus corpus = [] {
    Corpus result;
    std::error_code error;
    if (!kCasesGenerated || !fs::exists(CasesDirectory(), error)) {
      return result;
    }
    auto cases = conformance::LoadCases(CasesDirectory());
    if (!cases.ok()) {
      result.status = cases.status();
      return result;
    }
    result.cases = std::move(cases.value());
    for (const auto& ep : BuiltinEps()) {
      auto skips = LoadSkips(ep, result.cases);
      if (!skips.ok()) {
        result.status = skips.status();
        return result;
      }
      result.skips.push_back(std::move(skips.value()));
    }
    return result;
  }();
  return corpus;
}

// One EP and case. When there are no valid cases, a single empty parameter reports why.
struct CaseParam {
  std::optional<size_t> ep;
  std::optional<size_t> test_case;
};

void PrintTo(const CaseParam& param, std::ostream* stream) {
  if (!param.ep) {
    *stream << "no runnable cases";
    return;
  }
  *stream << BuiltinEps()[*param.ep].label << " " << GetCorpus().cases[*param.test_case].id;
}

std::vector<CaseParam> CaseParams() {
  const auto& corpus = GetCorpus();
  if (!corpus.status.ok() || corpus.cases.empty()) {
    return {CaseParam{}};
  }
  std::vector<CaseParam> params;
  for (size_t ep = 0; ep < BuiltinEps().size(); ++ep) {
    for (size_t test_case = 0; test_case < corpus.cases.size(); ++test_case) {
      params.push_back({ep, test_case});
    }
  }
  return params;
}

std::string CaseParamName(const testing::TestParamInfo<CaseParam>& info) {
  if (!info.param.ep) {
    return "Cases";
  }
  std::string name = BuiltinEps()[*info.param.ep].label + "_" + GetCorpus().cases[*info.param.test_case].id;
  for (auto& character : name) {
    if (!std::isalnum(static_cast<unsigned char>(character))) {
      character = '_';
    }
  }
  return name;
}

class EpOpConformanceTest : public testing::TestWithParam<CaseParam> {};

TEST_P(EpOpConformanceTest, Run) {
  const auto& corpus = GetCorpus();
  ASSERT_TRUE(corpus.status.ok()) << corpus.status.message();
  const auto& param = GetParam();
  if (!param.ep) {
    if (!kCasesGenerated) {
      GTEST_SKIP() << "EP op conformance cases were not generated. Configure with "
                      "-Donnxruntime_GENERATE_EP_OP_CONFORMANCE_TEST_CASES=ON to run them.";
    }
    FAIL() << "Generated EP op conformance cases are missing from " << CasesDirectory().string();
  }

  BuiltinTarget target(BuiltinEps()[*param.ep]);
  const auto result = conformance::RunCase(target, corpus.cases[*param.test_case], corpus.skips[*param.ep]);
  if (target.unavailable() || result.outcome == conformance::Outcome::kSkip) {
    GTEST_SKIP() << result.reason;
  }
  if (result.outcome == conformance::Outcome::kFail) {
    FAIL() << conformance::ToJson(result).dump(2);
  }
}

INSTANTIATE_TEST_SUITE_P(Generated, EpOpConformanceTest, testing::ValuesIn(CaseParams()), CaseParamName);

}  // namespace
}  // namespace onnxruntime::test
