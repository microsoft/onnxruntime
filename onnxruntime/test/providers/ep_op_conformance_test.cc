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
#include <set>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "core/framework/tensor.h"
#include "core/session/ep_graph_assignment_info.h"
#include "core/session/inference_session.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "ort_ep_op_conformance/case.h"
#include "ort_ep_op_conformance/ep_case_runner.h"
#include "ort_ep_op_conformance/profile.h"
#include "ort_ep_op_conformance/report.h"
#include "test/unittest_util/framework_test_utils.h"
#include "test/util/include/default_providers.h"
#include "test/util/include/test_environment.h"

namespace onnxruntime::test {
namespace {

namespace conformance = ::ort_ep_op_conformance;
namespace fs = std::filesystem;

#ifdef ORT_EP_OP_CONFORMANCE_TEST_CASES_GENERATED
constexpr bool kCasesGenerated = true;
#else
constexpr bool kCasesGenerated = false;
#endif

// Relative to the working directory, like other test data. The build generates the cases there and copies the
// built-in EP profiles from onnxruntime/test/ep_op_conformance/profiles.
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
    // Plugin builds of the WebGPU EP, including the static plugin build, are tested through the runner in the WebGPU
    // plugin lane, which runs the cases on the plugin library. The static plugin shares that library's kernels.
#if defined(USE_WEBGPU) && !defined(ORT_USE_EP_API_ADAPTERS)
    result.push_back({kWebGpuExecutionProvider, kWebGpuExecutionProvider,
                      [] { return DefaultWebGpuExecutionProvider(); }});
#endif
#endif  // USE_TENSORRT
    return result;
  }();
  return eps;
}

// Converts both error statuses and exceptions from ORT internals into an EP op conformance library status.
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

class BuiltinCaseSession : public conformance::CaseSession {
 public:
  explicit BuiltinCaseSession(std::unique_ptr<InferenceSession> session) : session_(std::move(session)) {}

  conformance::Result<std::vector<conformance::Assignment>> Assignments() const override {
    std::vector<conformance::Assignment> assignments;
    for (const auto* subgraph : session_->GetEpGraphAssignmentInfo()) {
      for (const auto* node : subgraph->nodes) {
        assignments.push_back({node->name, subgraph->ep_name, node->op_type});
      }
    }
    return assignments;
  }

  conformance::Result<std::vector<conformance::Tensor>> Run(std::span<const conformance::Tensor> inputs,
                                                            std::span<const std::string> output_names) override {
    std::vector<OrtValue> fetches;
    auto status = Guard([&]() {
      auto allocator = TestCPUExecutionProvider()->CreatePreferredAllocators()[0];
      NameMLValMap feeds;
      for (const auto& input : inputs) {
        OrtValue value;
        CreateMLValue<float>(allocator, input.shape, input.values, &value);
        feeds.emplace(input.name, std::move(value));
      }
      return session_->Run(RunOptions{}, feeds, gsl::span<const std::string>(output_names.data(), output_names.size()),
                           &fetches);
    });
    if (!status.IsOK()) {
      return status;
    }

    if (fetches.size() != output_names.size()) {
      return conformance::Status::Error("Session returned an unexpected number of outputs");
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

class BuiltinEpCaseRunner : public conformance::EpCaseRunner {
 public:
  BuiltinEpCaseRunner(const BuiltinEp& ep, conformance::Skips skips)
      : conformance::EpCaseRunner(ep.ep_name, std::move(skips)), ep_(ep) {}

 private:
  conformance::Result<conformance::SessionOrSkip> CreateSession(const conformance::Case& test_case,
                                                                const conformance::SessionSettings& settings) override {
    auto ep = ep_.create();
    if (!ep) {
      // As with OpTester, an EP whose factory returns no EP cannot run in this environment, and is skipped.
      return conformance::SkipCase{ep_.label + " is not available in this environment"};
    }
    if (ep->Type() != settings.ep_name) {
      return conformance::Status::Error(ep_.label + " created " + ep->Type() + " instead of " +
                                        std::string(settings.ep_name));
    }

    SessionOptions options;
    options.session_logid = test_case.Id();
    // As OpTester does, use the test environment's thread pools.
    options.use_per_session_threads = false;
    if (settings.disable_graph_optimizations) {
      options.graph_optimization_level = TransformerLevel::Default;
    }
    if (settings.ep_name == kDmlExecutionProvider) {
      // Matches OpTester's DML session settings.
      options.enable_mem_pattern = false;
      options.execution_mode = ExecutionMode::ORT_SEQUENTIAL;
    }

    std::unique_ptr<InferenceSession> session;
    auto status = Guard([&]() -> common::Status {
      ORT_RETURN_IF_ERROR(options.config_options.AddConfigEntry(kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1"));
      if (settings.disable_cpu_fallback) {
        ORT_RETURN_IF_ERROR(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
      }
      if (settings.strict_shape_type_inference) {
        ORT_RETURN_IF_ERROR(
            options.config_options.AddConfigEntry(kOrtSessionOptionsConfigStrictShapeTypeInference, "1"));
      }
      session = std::make_unique<InferenceSession>(options, GetEnvironment());
      ORT_RETURN_IF_ERROR(session->RegisterExecutionProvider(std::move(ep)));
      ORT_RETURN_IF_ERROR(session->Load(test_case.Model().data(), static_cast<int>(test_case.Model().size())));
      return session->Initialize();
    });
    if (!status.IsOK()) {
      return status;
    }
    return std::make_unique<BuiltinCaseSession>(std::move(session));
  }

  const BuiltinEp& ep_;
};

fs::path ProfilePath(const BuiltinEp& ep) { return ProfilesDirectory() / (ep.label + ".json"); }

// Reads the EP's skips from its built-in EP profile, if it has one.
conformance::Result<conformance::Skips> LoadSkips(const BuiltinEp& ep) {
  const auto path = ProfilePath(ep);
  std::error_code error;
  const bool exists = fs::exists(path, error);
  if (error) {
    return conformance::Status::Error("Cannot read " + path.string() + ": " + error.message());
  }
  if (!exists) {
    return conformance::Skips{};
  }
  auto profile = conformance::LoadProfile(path);
  if (!profile.IsOK()) {
    return profile.GetStatus();
  }
  if (profile.Value().plugin || profile.Value().ep_name != ep.ep_name) {
    return conformance::Status::Error(path.string() + ": requires kind \"builtin\" and ep_name " + ep.ep_name);
  }
  if (!profile.Value().options.empty()) {
    return conformance::Status::Error(path.string() +
                                      ": built-in EPs are created with OpTester's factories and take no options");
  }
  return std::move(profile.Value().skips);
}

struct Corpus {
  conformance::Status status;  // An error if the cases or a profile cannot be loaded.
  std::vector<conformance::Case> cases;
  std::vector<std::unique_ptr<BuiltinEpCaseRunner>> runners;  // Indexed like BuiltinEps().
};

Corpus LoadCorpus() {
  Corpus result;
  if (!kCasesGenerated) {
    return result;
  }
  std::error_code error;
  const bool exists = fs::exists(CasesDirectory(), error);
  if (error) {
    result.status = conformance::Status::Error("Cannot read " + CasesDirectory().string() + ": " + error.message());
    return result;
  }
  if (!exists) {
    return result;
  }
  auto cases = conformance::LoadCases(CasesDirectory());
  if (!cases.IsOK()) {
    result.status = cases.GetStatus();
    return result;
  }
  result.cases = std::move(cases.Value());
  for (const auto& ep : BuiltinEps()) {
    auto skips = LoadSkips(ep);
    if (!skips.IsOK()) {
      result.status = skips.GetStatus();
      return result;
    }
    auto runner = std::make_unique<BuiltinEpCaseRunner>(ep, std::move(skips.Value()));
    // Built-in EP profiles change with the cases they skip, so a case skip that names no case is a stale or
    // mistyped entry.
    if (const auto unmatched = runner->UnmatchedSkips(result.cases); !unmatched.empty()) {
      std::string ids;
      for (const auto& id : unmatched) {
        ids += (ids.empty() ? "" : ", ") + id;
      }
      result.status = conformance::Status::Error(ProfilePath(ep).string() + ": unmatched skips: " + ids);
      return result;
    }
    result.runners.push_back(std::move(runner));
  }
  return result;
}

Corpus& GetCorpus() {
  static Corpus corpus = LoadCorpus();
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
  *stream << BuiltinEps()[*param.ep].label << " " << GetCorpus().cases[*param.test_case].Id();
}

// TODO: Test registration loads every case, including its model and datasets, even when a filter selects none of them.
// As the corpus grows, consider reading only case IDs here and loading the rest when a test runs.
std::vector<CaseParam> CaseParams() {
  const auto& corpus = GetCorpus();
  if (!corpus.status.IsOK() || corpus.cases.empty()) {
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
  // GoogleTest names allow only alphanumerics and '_', so distinct case IDs can sanitize to the same name; a duplicate
  // name would abort test registration. Suffix duplicates in parameter order to keep names unique and stable.
  static const std::vector<std::string> names = [] {
    std::vector<std::string> result;
    std::set<std::string> used;
    for (const auto& param : CaseParams()) {
      if (!param.ep) {
        result.push_back("Cases");
        continue;
      }
      std::string name = BuiltinEps()[*param.ep].label + "_" + GetCorpus().cases[*param.test_case].Id();
      for (auto& character : name) {
        if (!std::isalnum(static_cast<unsigned char>(character))) {
          character = '_';
        }
      }
      auto unique = name;
      for (int suffix = 2; !used.insert(unique).second; ++suffix) {
        unique = name + "_" + std::to_string(suffix);
      }
      result.push_back(std::move(unique));
    }
    return result;
  }();
  return names[info.index];
}

class EpOpConformanceTest : public testing::TestWithParam<CaseParam> {};

TEST_P(EpOpConformanceTest, Run) {
  auto& corpus = GetCorpus();
  ASSERT_TRUE(corpus.status.IsOK()) << corpus.status.Message();
  const auto& param = GetParam();
  if (!param.ep) {
    if (!kCasesGenerated) {
      GTEST_SKIP() << "EP op conformance cases were not generated. Configure with "
                      "-Donnxruntime_GENERATE_EP_OP_CONFORMANCE_TEST_CASES=ON to run them.";
    }
    FAIL() << "Generated EP op conformance cases are missing from " << CasesDirectory().string();
  }

  const auto result = corpus.runners[*param.ep]->Run(corpus.cases[*param.test_case]);
  if (result.outcome == conformance::Outcome::kSkip) {
    GTEST_SKIP() << result.reason;
  }
  if (result.outcome == conformance::Outcome::kFail) {
    // Replace invalid UTF-8, which EP error messages may contain, rather than throwing.
    FAIL() << conformance::ToJson(result).dump(2, ' ', false, conformance::Json::error_handler_t::replace);
  }
}

INSTANTIATE_TEST_SUITE_P(, EpOpConformanceTest, testing::ValuesIn(CaseParams()), CaseParamName);

}  // namespace
}  // namespace onnxruntime::test
