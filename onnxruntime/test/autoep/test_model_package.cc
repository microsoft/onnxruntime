// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#include <array>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"

#include "core/common/inlined_containers.h"
#include "core/common/path_string.h"
#include "core/framework/compute_capability.h"
#include "core/providers/providers.h"
#include "core/graph/constants.h"
#include "core/session/model_package/model_package_context.h"
#include "core/session/onnxruntime_cxx_api.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "core/session/abi_devices.h"
#include "test/autoep/test_autoep_utils.h"
#include "test/util/include/asserts.h"
#include "test/util/include/api_asserts.h"

extern std::unique_ptr<Ort::Env> ort_env;

namespace onnxruntime {
namespace test {
namespace {

inline const OrtModelPackageApi& GetModelPackageFns() {
  return Ort::GetModelPackageApi();
}

// ────────────────────────────────────────────────────────────────────────────
// Fixture helpers for building model packages on disk.
// Every package is a single manifest.json at the package root that declares
// components/variants/executor_info inline. Variant directories live at
// `<package_root>/<component>/<variant>/` and contain the model file.
// ────────────────────────────────────────────────────────────────────────────

struct VariantSpec {
  std::string variant_name;
  std::string ep;                      // empty => omit
  std::string device;                  // empty => omit
  std::string compatibility_string;    // empty => omit
  std::filesystem::path source_model;  // empty => no executor_info
  std::optional<std::unordered_map<std::string, std::string>> session_options;
  std::optional<std::unordered_map<std::string, std::string>> provider_options;
};

// Build a single-component new-schema package on disk and return its root.
// `package_root` is wiped before writing.
std::filesystem::path BuildPackage(const std::filesystem::path& package_root,
                                   const std::string& component_name,
                                   const std::vector<VariantSpec>& variants,
                                   std::string_view schema_version = "1.0") {
  std::error_code ec;
  std::filesystem::remove_all(package_root, ec);
  std::filesystem::create_directories(package_root);

  using ojson = nlohmann::ordered_json;
  ojson variants_obj = ojson::object();
  for (const auto& v : variants) {
    const std::string variant_dir_rel = component_name + "/" + v.variant_name;
    const auto variant_dir_abs = package_root / ToPathString(component_name) / ToPathString(v.variant_name);
    std::filesystem::create_directories(variant_dir_abs);

    ojson variant_obj = ojson::object();
    variant_obj["variant_directory"] = variant_dir_rel;
    if (!v.ep.empty()) variant_obj["ep"] = v.ep;
    if (!v.device.empty()) variant_obj["device"] = v.device;
    if (!v.compatibility_string.empty()) variant_obj["compatibility_string"] = v.compatibility_string;

    if (!v.source_model.empty()) {
      const std::string model_filename = ToUTF8String(v.source_model.filename().native());
      std::filesystem::copy_file(v.source_model, variant_dir_abs / ToPathString(model_filename),
                                 std::filesystem::copy_options::overwrite_existing, ec);

      ojson ort_info = ojson::object();
      ort_info["model_file"] = model_filename;
      if (v.session_options.has_value()) {
        ojson so = ojson::object();
        for (const auto& kv : *v.session_options) so[kv.first] = kv.second;
        ort_info["session_options"] = std::move(so);
      }
      if (v.provider_options.has_value()) {
        ojson po = ojson::object();
        for (const auto& kv : *v.provider_options) po[kv.first] = kv.second;
        ort_info["provider_options"] = std::move(po);
      }
      ojson executor_info = ojson::object();
      executor_info["ort"] = std::move(ort_info);
      variant_obj["executor_info"] = std::move(executor_info);
    }

    variants_obj[v.variant_name] = std::move(variant_obj);
  }

  ojson component_obj = ojson::object();
  component_obj["variants"] = std::move(variants_obj);

  ojson components_obj = ojson::object();
  components_obj[component_name] = std::move(component_obj);

  ojson manifest = ojson::object();
  manifest["schema_version"] = schema_version;
  manifest["components"] = std::move(components_obj);

  std::ofstream os(package_root / "manifest.json", std::ios::binary);
  os << manifest.dump(2);
  return package_root;
}

// Convenience: most tests use the same two-variant shape backed by mul_1.onnx /
// mul_16.onnx. `compat_1` and `compat_2` default to empty (no compatibility string).
std::filesystem::path BuildTwoVariantPackage(const std::filesystem::path& package_root,
                                             std::string_view variant_name_1,
                                             std::string_view device_1,
                                             std::string_view compat_1,
                                             const std::filesystem::path& model_1,
                                             std::string_view variant_name_2,
                                             std::string_view device_2,
                                             std::string_view compat_2,
                                             const std::filesystem::path& model_2,
                                             std::string_view ep_name = "example_ep") {
  std::vector<VariantSpec> variants;
  variants.push_back(VariantSpec{std::string(variant_name_1), std::string(ep_name), std::string(device_1), std::string(compat_1), model_1, {}, {}});
  variants.push_back(VariantSpec{std::string(variant_name_2), std::string(ep_name), std::string(device_2), std::string(compat_2), model_2, {}, {}});
  return BuildPackage(package_root, "model_1", variants);
}

struct PackageHandles {
  explicit PackageHandles(const std::filesystem::path& package_root,
                          const std::string& component_name,
                          const Ort::SessionOptions& session_options)
      : options(nullptr, GetModelPackageFns().ReleaseModelPackageOptions),
        context(nullptr, GetModelPackageFns().ReleaseModelPackageContext),
        component(nullptr, GetModelPackageFns().ReleaseModelPackageComponentContext) {
    const auto& api = GetModelPackageFns();
    OrtModelPackageOptions* raw_options = nullptr;
    Ort::ThrowOnError(api.CreateModelPackageOptionsFromSessionOptions(*ort_env, session_options, &raw_options));
    options.reset(raw_options);

    OrtModelPackageContext* raw_context = nullptr;
    Ort::ThrowOnError(api.CreateModelPackageContext(package_root.c_str(), &raw_context));
    context.reset(raw_context);

    OrtModelPackageComponentContext* raw_component = nullptr;
    Ort::ThrowOnError(api.SelectComponent(context.get(), component_name.c_str(), options.get(), &raw_component));
    component.reset(raw_component);
  }

  std::unique_ptr<OrtModelPackageOptions, decltype(GetModelPackageFns().ReleaseModelPackageOptions)> options;
  std::unique_ptr<OrtModelPackageContext, decltype(GetModelPackageFns().ReleaseModelPackageContext)> context;
  std::unique_ptr<OrtModelPackageComponentContext,
                  decltype(GetModelPackageFns().ReleaseModelPackageComponentContext)>
      component;
};

// Runs the full OrtModelPackageApi flow for a single-component package and returns the
// created session: CreateModelPackageOptionsFromSessionOptions -> CreateModelPackageContext ->
// SelectComponent -> CreateSession. `session_options` drives both variant/EP selection and session
// creation (advanced path), mirroring how a caller loads a package. Throws on any error.
Ort::Session CreateSessionFromModelPackage(const std::filesystem::path& package_root,
                                           const std::string& component_name,
                                           Ort::SessionOptions& session_options,
                                           bool use_default_options = false) {
  PackageHandles handles(package_root, component_name, session_options);
  OrtSession* raw_session = nullptr;
  Ort::ThrowOnError(GetModelPackageFns().CreateSession(
      *ort_env, handles.component.get(),
      use_default_options ? nullptr : static_cast<OrtSessionOptions*>(session_options), &raw_session));
  return Ort::Session{raw_session};
}

void CheckSquareModel(Ort::Session& session) {
  auto memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
  std::array<int64_t, 2> shape{3, 2};
  std::array<float, 6> data{1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
  auto input = Ort::Value::CreateTensor<float>(memory_info, data.data(), data.size(), shape.data(), shape.size());
  const char* input_names[] = {"X"};
  const char* output_names[] = {"Y"};
  auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names, &input, 1, output_names, 1);
  ASSERT_EQ(outputs.size(), 1u);
  EXPECT_THAT(gsl::span<const float>(outputs[0].GetTensorData<float>(), data.size()),
              ::testing::ElementsAre(1.f, 4.f, 9.f, 16.f, 25.f, 36.f));
}

struct ProviderObservations {
  size_t created = 0;
  size_t initialized = 0;
  bool return_null = false;
  std::unordered_map<std::string, std::string> config;
};

class RecordingExecutionProvider : public IExecutionProvider {
 public:
  RecordingExecutionProvider(const std::string& name, std::shared_ptr<ProviderObservations> observations)
      : IExecutionProvider(name), observations_(std::move(observations)) {}

  std::vector<std::unique_ptr<ComputeCapability>> GetCapability(
      const GraphViewer&, const IKernelLookup&, const GraphOptimizerRegistry&, IResourceAccountant*) const override {
    return {};
  }

  Status OnSessionInitializationEnd() override {
    ++observations_->initialized;
    return Status::OK();
  }

 private:
  std::shared_ptr<ProviderObservations> observations_;
};

class RecordingProviderFactory : public IExecutionProviderFactory {
 public:
  RecordingProviderFactory(std::string name, std::shared_ptr<ProviderObservations> observations,
                           std::shared_ptr<IExecutionProviderFactory> wrapped = nullptr)
      : name_(std::move(name)), observations_(std::move(observations)), wrapped_(std::move(wrapped)) {}

  std::unique_ptr<IExecutionProvider> CreateProvider() override {
    return wrapped_ ? wrapped_->CreateProvider() : std::make_unique<RecordingExecutionProvider>(name_, observations_);
  }

  std::unique_ptr<IExecutionProvider> CreateProvider(const OrtSessionOptions& options,
                                                     const OrtLogger& logger) override {
    ++observations_->created;
    const auto& config = options.value.config_options.GetConfigOptionsMap();
    observations_->config.clear();
    observations_->config.insert(config.begin(), config.end());
    if (observations_->return_null) {
      return nullptr;
    }
    return wrapped_ ? wrapped_->CreateProvider(options, logger) : CreateProvider();
  }

 private:
  std::string name_;
  std::shared_ptr<ProviderObservations> observations_;
  std::shared_ptr<IExecutionProviderFactory> wrapped_;
};

constexpr const char* kTestPluginEpName = "ModelPackageTestPluginEP";

// A test plugin EP used without loading a separate library. It claims no nodes, so the ORT CPU EP executes the model.
struct NoNodesOrtEp : OrtEp {
  NoNodesOrtEp() : OrtEp{} {
    ort_version_supported = ORT_API_VERSION;
    GetName = GetNameImpl;
    GetCapability = GetCapabilityImpl;
  }
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(NoNodesOrtEp);

  static const char* ORT_API_CALL GetNameImpl(const OrtEp* /*this_ptr*/) noexcept { return kTestPluginEpName; }

  static OrtStatus* ORT_API_CALL GetCapabilityImpl(OrtEp* /*this_ptr*/, const OrtGraph* /*graph*/,
                                                   OrtEpGraphSupportInfo* /*graph_support_info*/) noexcept {
    return nullptr;
  }
};

// Records the hardware device pointers and the "device" EP option value for each CreateEp call.
// Also records the hardware device pointers passed to each compatibility check.
// The compatibility callback returns an error for "fail" and reports EP_SUPPORTED_OPTIMAL for any other string.
struct RecordingOrtEpFactory : OrtEpFactory {
  RecordingOrtEpFactory() : OrtEpFactory{} {
    ort_version_supported = ORT_API_VERSION;
    GetName = GetNameImpl;
    GetVendor = GetVendorImpl;
    CreateEp = CreateEpImpl;
    ReleaseEp = ReleaseEpImpl;
    ValidateCompiledModelCompatibilityInfo = ValidateCompiledModelCompatibilityInfoImpl;
  }
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(RecordingOrtEpFactory);

  static const char* ORT_API_CALL GetNameImpl(const OrtEpFactory* /*this_ptr*/) noexcept { return kTestPluginEpName; }

  static const char* ORT_API_CALL GetVendorImpl(const OrtEpFactory* /*this_ptr*/) noexcept { return "Test"; }

  static OrtStatus* ORT_API_CALL CreateEpImpl(OrtEpFactory* this_ptr, const OrtHardwareDevice* const* devices,
                                              const OrtKeyValuePairs* const* /*ep_metadata_pairs*/, size_t num_devices,
                                              const OrtSessionOptions* session_options,
                                              const OrtLogger* /*logger*/, OrtEp** ep) noexcept {
    auto& factory = *static_cast<RecordingOrtEpFactory*>(this_ptr);
    auto& ep_devices = factory.created_for.emplace_back();
    for (size_t i = 0; i < num_devices; ++i) {
      ep_devices.push_back(devices[i]);
    }
    factory.device_options.push_back(session_options->value.config_options.GetConfigOrDefault(
        OrtSessionOptions::GetProviderOptionPrefix(kTestPluginEpName) + "device", ""));
    *ep = std::make_unique<NoNodesOrtEp>().release();
    return nullptr;
  }

  static void ORT_API_CALL ReleaseEpImpl(OrtEpFactory* /*this_ptr*/, OrtEp* ep) noexcept {
    delete static_cast<NoNodesOrtEp*>(ep);
  }

  static OrtStatus* ORT_API_CALL ValidateCompiledModelCompatibilityInfoImpl(
      OrtEpFactory* this_ptr, const OrtHardwareDevice* const* devices, size_t num_devices,
      const char* compatibility_info, OrtCompiledModelCompatibility* model_compatibility) noexcept {
    auto& validated_devices = static_cast<RecordingOrtEpFactory*>(this_ptr)->validated_for.emplace_back();
    for (size_t i = 0; i < num_devices; ++i) {
      validated_devices.push_back(devices[i]);
    }
    if (std::string_view{compatibility_info} == "fail") {
      return Ort::GetApi().CreateStatus(ORT_FAIL, "Validation failure requested by the test.");
    }
    *model_compatibility = OrtCompiledModelCompatibility_EP_SUPPORTED_OPTIMAL;
    return nullptr;
  }

  InlinedVector<InlinedVector<const OrtHardwareDevice*>> created_for;
  InlinedVector<std::string> device_options;
  InlinedVector<InlinedVector<const OrtHardwareDevice*>> validated_for;
};

// A variant built from mul_1.onnx, without variant session or provider options.
VariantSpec MakeVariant(std::string_view variant_name, std::string_view ep, std::string_view device = {},
                        std::string_view compatibility_string = {}) {
  VariantSpec variant{};
  variant.variant_name = variant_name;
  variant.ep = ep;
  variant.device = device;
  variant.compatibility_string = compatibility_string;
  variant.source_model = "testdata/mul_1.onnx";
  return variant;
}

// Selects a variant for a package with a single component using the EPs captured from selection_options.
// The package options and package context are released before returning, so the returned component context must
// remain usable without them. Throws on any error, including when no variant matches.
Ort::ModelPackageComponentContext SelectPackageComponent(const std::filesystem::path& package_root,
                                                         const std::string& component_name,
                                                         const Ort::SessionOptions& selection_options) {
  const Ort::ModelPackageOptions package_options(*ort_env, selection_options);
  return Ort::ModelPackageContext(package_root.c_str()).SelectComponent(component_name.c_str(), package_options);
}

// Selects a variant for the "model_1" component. Adds each supplied OrtEpDevice to the session options in input order.
// The session options are released before returning.
Ort::ModelPackageComponentContext SelectPackageComponentForEps(const std::filesystem::path& package_root,
                                                               std::initializer_list<const OrtEpDevice*> ep_devices) {
  Ort::SessionOptions selection_options;
  const std::unordered_map<std::string, std::string> ep_options;
  for (const OrtEpDevice* ep_device : ep_devices) {
    selection_options.AppendExecutionProvider_V2(*ort_env, {Ort::ConstEpDevice{ep_device}}, ep_options);
  }
  return SelectPackageComponent(package_root, "model_1", selection_options);
}

// Creates a session for the variant selected for `component`. Uses the default CreateSession path when
// `session_options` is nullptr. Throws on any error.
Ort::Session CreatePackageSession(Ort::ModelPackageComponentContext& component,
                                  const Ort::SessionOptions* session_options) {
  return session_options != nullptr ? component.CreateSession(*ort_env, *session_options)
                                    : component.CreateSession(*ort_env);
}

// Returns the name of the EP assigned to the session's first input.
std::string GetInputEpName(const Ort::Session& session) {
  const std::vector<Ort::ConstEpDevice> ep_devices = session.GetEpDeviceForInputs();
  return ep_devices.empty() || ep_devices[0] == nullptr ? std::string{} : std::string{ep_devices[0].EpName()};
}

// Callback that chooses devices by EP name.
// The state parameter must point to a std::string containing the EP name.
OrtStatus* ORT_API_CALL SelectEpByName(const OrtEpDevice** ep_devices, size_t num_devices,
                                       const OrtKeyValuePairs* /*model_metadata*/,
                                       const OrtKeyValuePairs* /*runtime_metadata*/, const OrtEpDevice** selected,
                                       size_t max_selected, size_t* num_selected, void* state) {
  const std::string& ep_name = *static_cast<const std::string*>(state);
  *num_selected = 0;
  for (size_t i = 0; i < num_devices && *num_selected < max_selected; ++i) {
    if (ep_name == Ort::GetApi().EpDevice_EpName(ep_devices[i])) {
      selected[(*num_selected)++] = ep_devices[i];
    }
  }
  return nullptr;
}

}  // namespace

// ────────────────────────────────────────────────────────────────────────────
// Model Package API tests
// ────────────────────────────────────────────────────────────────────────────
TEST(ModelPackageApiTest, SchemaVersionReturnsMajor) {
  const auto root = std::filesystem::temp_directory_path() / "ort_mp_schema_version";
  BuildPackage(root, "model", {{"cpu", "CPUExecutionProvider", "cpu", "", "testdata/mul_1.onnx", {}, {}}}, "1.7");
  Ort::SessionOptions options;
  PackageHandles handles(root, "model", options);
  const auto& api = GetModelPackageFns();
  int64_t version = -1;
  ASSERT_ORTSTATUS_OK(api.ModelPackage_GetSchemaVersion(handles.context.get(), &version));
  EXPECT_EQ(version, 1);

  version = 123;
  Ort::Status status(api.ModelPackage_GetSchemaVersion(nullptr, &version));
  EXPECT_EQ(status.GetErrorCode(), ORT_INVALID_ARGUMENT);
  EXPECT_EQ(version, 123);
  Ort::Status missing_output(api.ModelPackage_GetSchemaVersion(handles.context.get(), nullptr));
  EXPECT_EQ(missing_output.GetErrorCode(), ORT_INVALID_ARGUMENT);
  std::filesystem::remove_all(root);
}

TEST(ModelPackageApiTest, CpuSelectionAndRepeatedSessionCreation) {
  const auto root = std::filesystem::temp_directory_path() / "ort_mp_cpu_selection";
  BuildPackage(root, "model", {{"cpu", "CPUExecutionProvider", "cpu", "", "testdata/mul_1.onnx", {}, {}}});
  Ort::SessionOptions options;
  PackageHandles handles(root, "model", options);
  const auto& api = GetModelPackageFns();
  const ORTCHAR_T* folder = nullptr;
  ASSERT_ORTSTATUS_OK(api.ModelPackageComponent_GetSelectedVariantFolderPath(handles.component.get(), &folder));
  const std::filesystem::path expected(folder);
  handles.options.reset();
  handles.context.reset();

  for (int i = 0; i < 2; ++i) {
    OrtSession* raw_session = nullptr;
    ASSERT_ORTSTATUS_OK(api.CreateSession(*ort_env, handles.component.get(), nullptr, &raw_session));
    Ort::Session session(raw_session);
    CheckSquareModel(session);
    const ORTCHAR_T* folder_again = nullptr;
    ASSERT_ORTSTATUS_OK(api.ModelPackageComponent_GetSelectedVariantFolderPath(handles.component.get(), &folder_again));
    EXPECT_EQ(folder_again, folder);
    EXPECT_EQ(std::filesystem::path(folder), expected);
  }
  std::filesystem::remove_all(root);
}

// A missing selected EP must be reported before session initialization.
// With CPU EP fallback disabled, initialization would otherwise fail first and hide the error about the missing EP.
TEST(ModelPackageApiTest, SelectedProviderCannotSilentlyFallBackToCpu) {
  const auto root = std::filesystem::temp_directory_path() / "ort_mp_failed_factory";
  const char* ep_name = "ModelPackageLegacyEP";
  for (const bool disable_cpu_ep_fallback : {false, true}) {
    SCOPED_TRACE(testing::Message() << "CPU EP fallback disabled: " << disable_cpu_ep_fallback);
    VariantSpec variant{"legacy", ep_name, "", "", "testdata/mul_1.onnx", {}, {}};
    if (disable_cpu_ep_fallback) {
      variant.session_options =
          std::unordered_map<std::string, std::string>{{kOrtSessionOptionsDisableCPUEPFallback, "1"}};
    }
    BuildPackage(root, "model", {variant});
    auto observations = std::make_shared<ProviderObservations>();
    Ort::SessionOptions options;
    static_cast<OrtSessionOptions*>(options)->provider_factories.push_back(
        std::make_shared<RecordingProviderFactory>(ep_name, observations));
    PackageHandles handles(root, "model", options);
    observations->return_null = true;
    OrtSession* raw_session = nullptr;
    Ort::Status status(GetModelPackageFns().CreateSession(*ort_env, handles.component.get(), nullptr, &raw_session));
    Ort::Session session{raw_session};
    ASSERT_FALSE(status.IsOK());
    EXPECT_EQ(status.GetErrorCode(), ORT_EP_FAIL);
    EXPECT_THAT(status.GetErrorMessage(), ::testing::HasSubstr("was not registered"));
    EXPECT_EQ(static_cast<OrtSession*>(session), nullptr);
    EXPECT_EQ(observations->created, 2u);
    EXPECT_EQ(observations->initialized, 0u);
  }
  std::filesystem::remove_all(root);
}

// Verifies that each captured EP is associated with its own factory even when another factory returns no provider.
// After the original session options, package options, and package context are released, the component context keeps
// only the selected EP's factory. The default CreateSession path uses it to create a new EP instance.
TEST(ModelPackageApiTest, ComponentKeepsOnlySelectedEpFactory) {
  const auto root = std::filesystem::temp_directory_path() / "ort_mp_selected_factory";
  const char* ep_name = "ModelPackageLegacyEP";
  BuildPackage(root, "model", {{"legacy", ep_name, "", "", "testdata/mul_1.onnx", {}, {}}});
  auto null_observations = std::make_shared<ProviderObservations>();
  null_observations->return_null = true;
  auto other_observations = std::make_shared<ProviderObservations>();
  auto observations = std::make_shared<ProviderObservations>();
  std::weak_ptr<IExecutionProviderFactory> null_factory;
  std::weak_ptr<IExecutionProviderFactory> other_factory;
  std::weak_ptr<IExecutionProviderFactory> selected_factory;
  auto component = [&]() {
    Ort::SessionOptions options;
    auto& factories = static_cast<OrtSessionOptions*>(options)->provider_factories;
    factories.push_back(std::make_shared<RecordingProviderFactory>("ModelPackageNullEP", null_observations));
    factories.push_back(std::make_shared<RecordingProviderFactory>("ModelPackageOtherEP", other_observations));
    factories.push_back(std::make_shared<RecordingProviderFactory>(ep_name, observations));
    null_factory = factories[0];
    other_factory = factories[1];
    selected_factory = factories[2];
    return SelectPackageComponent(root, "model", options);
  }();
  ASSERT_EQ(component.GetSelectedVariantName(), "legacy");
  EXPECT_TRUE(null_factory.expired());
  EXPECT_TRUE(other_factory.expired());
  EXPECT_FALSE(selected_factory.expired());

  Ort::Session session = component.CreateSession(*ort_env);
  EXPECT_EQ(null_observations->created, 1u);
  EXPECT_EQ(other_observations->created, 1u);
  EXPECT_EQ(observations->created, 2u);
  EXPECT_EQ(observations->initialized, 1u);
  CheckSquareModel(session);
  std::filesystem::remove_all(root);
}

TEST(ModelPackageApiTest, LegacyProviderOptionsAreNotSilentlyIgnored) {
  const auto root = std::filesystem::temp_directory_path() / "ort_mp_legacy_options";
  const char* ep_name = "ModelPackageLegacyEP";
  VariantSpec variant{"legacy", ep_name, "", "", "testdata/mul_1.onnx", {}, {}};
  variant.provider_options = std::unordered_map<std::string, std::string>{{"device_id", "1"}};
  BuildPackage(root, "model", {variant});
  auto observations = std::make_shared<ProviderObservations>();
  Ort::SessionOptions options;
  static_cast<OrtSessionOptions*>(options)->provider_factories.push_back(
      std::make_shared<RecordingProviderFactory>(ep_name, observations));
  PackageHandles handles(root, "model", options);
  OrtSession* session = nullptr;
  Ort::Status status(GetModelPackageFns().CreateSession(*ort_env, handles.component.get(), nullptr, &session));
  EXPECT_EQ(status.GetErrorCode(), ORT_NOT_IMPLEMENTED);
  EXPECT_EQ(session, nullptr);
  EXPECT_EQ(observations->created, 1u);
  std::filesystem::remove_all(root);
}

TEST(ModelPackageApiTest, AdvancedOptionsKeepFallbackFactories) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  const auto root = std::filesystem::temp_directory_path() / "ort_mp_advanced_factories";
  BuildPackage(root, "model", {{"plugin", "example_ep", "cpu", "", "testdata/mul_1.onnx", {}, {}}});
  Ort::SessionOptions options;
  const std::unordered_map<std::string, std::string> ep_options;
  options.AppendExecutionProvider_V2(*ort_env, {Ort::ConstEpDevice(example_ep.get())}, ep_options);
  options.AddConfigEntry("model_package.test_option", "caller");
  auto observations = std::make_shared<ProviderObservations>();
  static_cast<OrtSessionOptions*>(options)->provider_factories.push_back(
      std::make_shared<RecordingProviderFactory>("ModelPackageFallbackEP", observations));
  auto session = CreateSessionFromModelPackage(root, "model", options);
  EXPECT_EQ(observations->created, 2u);
  EXPECT_EQ(observations->initialized, 1u);
  EXPECT_EQ(observations->config.at("model_package.test_option"), "caller");
  CheckSquareModel(session);
  std::filesystem::remove_all(root);
}

TEST(ModelPackageApiTest, DefaultOptionsIncludeDeviceDefaultsAndPackageOverrides) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  const auto root = std::filesystem::temp_directory_path() / "ort_mp_device_defaults";
  const std::string key = OrtSessionOptions::GetProviderOptionPrefix("example_ep") + "run_really_fast";
  for (const std::string_view source : {"device default", "package provider option", "variant session option"}) {
    SCOPED_TRACE(source);
    VariantSpec variant{"plugin", "example_ep", "cpu", "", "testdata/mul_1.onnx", {}, {}};
    std::string expected = "true";
    if (source == "package provider option") {
      variant.provider_options = std::unordered_map<std::string, std::string>{{"run_really_fast", "package"}};
      expected = "package";
    } else if (source == "variant session option") {
      // The package provider options do not set this key, so the device default must not replace the variant's value.
      variant.session_options = std::unordered_map<std::string, std::string>{{key, "session"}};
      variant.provider_options = std::unordered_map<std::string, std::string>{{"unused_option", "package"}};
      expected = "session";
    }
    BuildPackage(root, "model", {variant});
    Ort::SessionOptions options;
    const std::unordered_map<std::string, std::string> ep_options{{"run_really_fast", "caller"}};
    options.AppendExecutionProvider_V2(*ort_env, {Ort::ConstEpDevice(example_ep.get())}, ep_options);
    options.AddConfigEntry("model_package.test_option", "caller");
    auto observations = std::make_shared<ProviderObservations>();
    auto& factory = static_cast<OrtSessionOptions*>(options)->provider_factories.front();
    factory = std::make_shared<RecordingProviderFactory>("example_ep", observations, factory);
    auto session = CreateSessionFromModelPackage(root, "model", options, true);
    EXPECT_EQ(observations->created, 2u);
    ASSERT_EQ(observations->config.count(key), 1u);
    EXPECT_EQ(observations->config.at(key), expected);
    EXPECT_EQ(observations->config.count("model_package.test_option"), 0u);
    EXPECT_EQ(options.GetConfigEntry(key.c_str()), "caller");
    CheckSquareModel(session);
  }
  std::filesystem::remove_all(root);
}

TEST(ModelPackageApiTest, DefaultOptionsRegisterPluginCustomDomainsBeforeLoad) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  const auto root = std::filesystem::temp_directory_path() / "ort_mp_custom_domains";
  BuildPackage(root, "model", {{"plugin", "example_ep", "cpu", "", "testdata/mul_1.onnx", {}, {}}});
  const auto model_path = root / "model" / "plugin" / "mul_1.onnx";
  ONNX_NAMESPACE::ModelProto model;
  {
    std::ifstream input(model_path, std::ios::binary);
    ASSERT_TRUE(model.ParseFromIstream(&input));
  }
  ASSERT_EQ(model.graph().node_size(), 1);
  model.mutable_graph()->mutable_node(0)->set_domain("test");
  model.mutable_graph()->mutable_node(0)->set_op_type("Custom_Mul");
  auto* opset = model.add_opset_import();
  opset->set_domain("test");
  opset->set_version(1);
  {
    std::ofstream output(model_path, std::ios::binary);
    ASSERT_TRUE(model.SerializeToOstream(&output));
  }
  Ort::SessionOptions options;
  const std::unordered_map<std::string, std::string> ep_options;
  options.AppendExecutionProvider_V2(*ort_env, {Ort::ConstEpDevice(example_ep.get())}, ep_options);
  auto session = CreateSessionFromModelPackage(root, "model", options, true);
  CheckSquareModel(session);
  std::filesystem::remove_all(root);
}

TEST(ModelPackageApiTest, QueryPointersRemainValidAndErrorsPreserveOutputs) {
  const auto root = std::filesystem::temp_directory_path() / "ort_mp_query_contract";
  const std::string first_name(96, 'a');
  const std::string second_name(96, 'b');
  BuildPackage(root, "model", {
                                  {first_name, "CPUExecutionProvider", "cpu", "", "testdata/mul_1.onnx", {}, {}},
                                  {second_name, "CPUExecutionProvider", "cpu", "", "testdata/mul_1.onnx", {}, {}},
                              });
  Ort::SessionOptions options;
  PackageHandles handles(root, "model", options);
  const auto& api = GetModelPackageFns();
  const char* const* names = nullptr;
  size_t count = 0;
  ASSERT_ORTSTATUS_OK(api.ModelPackage_GetVariantNames(handles.context.get(), "model", &names, &count));
  ASSERT_EQ(count, 2u);
  const char* saved_first = names[0];
  const char* saved_second = names[1];
  for (int i = 0; i < 10; ++i) {
    const char* const* again = nullptr;
    ASSERT_ORTSTATUS_OK(api.ModelPackage_GetVariantNames(handles.context.get(), "model", &again, &count));
    EXPECT_EQ(again, names);
    EXPECT_EQ(again[0], saved_first);
    EXPECT_EQ(again[1], saved_second);
    EXPECT_STREQ(saved_first, first_name.c_str());
    EXPECT_STREQ(saved_second, second_name.c_str());
  }

  count = 123;
  Ort::Status count_status(api.ModelPackage_GetVariantCount(handles.context.get(), "missing", &count));
  EXPECT_EQ(count_status.GetErrorCode(), ORT_INVALID_ARGUMENT);
  EXPECT_EQ(count, 123u);
  const char* sentinel = "unchanged";
  const char* result = sentinel;
  Ort::Status ep_status(api.ModelPackage_GetVariantEpName(handles.context.get(), "model", "missing", &result));
  EXPECT_EQ(ep_status.GetErrorCode(), ORT_INVALID_ARGUMENT);
  EXPECT_EQ(result, sentinel);
  Ort::Status path_status(api.ModelPackage_ResolveStringRef(
      handles.context.get(), nullptr, "missing.onnx", 1, &result));
  EXPECT_FALSE(path_status.IsOK());
  EXPECT_EQ(result, sentinel);
  std::filesystem::remove_all(root);
}

TEST(ModelPackageApiTest, UnicodePathsRoundTripThroughLibraryAndSession) {
  const auto root = std::filesystem::temp_directory_path() / ORT_TSTR("ort_mp_\u6a21\u578b_\U0001F9EA");
  const std::string component = "\u7ec4\u4ef6";
  const std::string variant = "\u53d8\u4f53";
  const std::string model_name = "\u6a21\u578b.onnx";
  BuildPackage(root, component, {{variant, "CPUExecutionProvider", "cpu", "", "testdata/mul_1.onnx", {}, {}}});
  const auto folder = root / ToPathString(component) / ToPathString(variant);
  std::filesystem::rename(folder / "mul_1.onnx", folder / ToPathString(model_name));
  nlohmann::ordered_json manifest;
  {
    std::ifstream input(root / "manifest.json");
    input >> manifest;
  }
  manifest["components"][component]["variants"][variant]["executor_info"]["ort"]["model_file"] = model_name;
  {
    std::ofstream output(root / "manifest.json");
    output << manifest.dump();
  }

  Ort::SessionOptions options;
  PackageHandles handles(root, component, options);
  const char* resolved = nullptr;
  const auto reference = component + "/" + variant + "/" + model_name;
  ASSERT_ORTSTATUS_OK(GetModelPackageFns().ModelPackage_ResolveStringRef(
      handles.context.get(), nullptr, reference.c_str(), 1, &resolved));
  EXPECT_EQ(std::filesystem::canonical(ToPathString(resolved)),
            std::filesystem::canonical(folder / ToPathString(model_name)));
  const ORTCHAR_T* selected_folder = nullptr;
  ASSERT_ORTSTATUS_OK(GetModelPackageFns().ModelPackageComponent_GetSelectedVariantFolderPath(
      handles.component.get(), &selected_folder));
  EXPECT_EQ(std::filesystem::canonical(selected_folder), std::filesystem::canonical(folder));
  OrtSession* raw_session = nullptr;
  ASSERT_ORTSTATUS_OK(GetModelPackageFns().CreateSession(*ort_env, handles.component.get(), nullptr, &raw_session));
  Ort::Session session(raw_session);
  CheckSquareModel(session);
  std::filesystem::remove_all(root);
}

TEST(ModelPackageApiTest, PackageContextQueries) {
  const auto package_root = std::filesystem::temp_directory_path() / "ort_model_package_api_test";
  BuildTwoVariantPackage(package_root,
                         "variant_1", "cpu",
                         "example_ep;version=0.1.0;ort_api_version=25;hardware_architecture=arch1",
                         "testdata/mul_1.onnx",
                         "variant_2", "npu",
                         "example_ep;version=0.1.0;ort_api_version=25;hardware_architecture=arch2",
                         "testdata/mul_16.onnx");

  const auto& pkg_api = GetModelPackageFns();
  ASSERT_NE(pkg_api.CreateModelPackageContext, nullptr) << "Model package API is not available";

  auto context_deleter = [&pkg_api](OrtModelPackageContext* p) {
    if (p) pkg_api.ReleaseModelPackageContext(p);
  };
  std::unique_ptr<OrtModelPackageContext, decltype(context_deleter)> model_pkg_context(nullptr, context_deleter);

  OrtModelPackageContext* raw_context = nullptr;
  ASSERT_ORTSTATUS_OK(pkg_api.CreateModelPackageContext(package_root.c_str(), &raw_context));
  model_pkg_context.reset(raw_context);

  size_t component_count = 0;
  ASSERT_ORTSTATUS_OK(pkg_api.ModelPackage_GetComponentCount(model_pkg_context.get(), &component_count));
  ASSERT_EQ(component_count, 1u);

  const char* const* component_names = nullptr;
  size_t component_name_count = 0;
  ASSERT_ORTSTATUS_OK(pkg_api.ModelPackage_GetComponentNames(
      model_pkg_context.get(), &component_names, &component_name_count));
  ASSERT_EQ(component_name_count, 1u);
  ASSERT_NE(component_names, nullptr);
  ASSERT_NE(component_names[0], nullptr);
  EXPECT_STREQ(component_names[0], "model_1");

  size_t variant_count = 0;
  ASSERT_ORTSTATUS_OK(pkg_api.ModelPackage_GetVariantCount(
      model_pkg_context.get(), "model_1", &variant_count));
  ASSERT_EQ(variant_count, 2u);

  size_t missing_variant_count = 123;
  OrtStatus* status = pkg_api.ModelPackage_GetVariantCount(
      model_pkg_context.get(), "missing_component", &missing_variant_count);
  ASSERT_NE(status, nullptr);
  EXPECT_EQ(missing_variant_count, 123u);
  Ort::GetApi().ReleaseStatus(status);

  const char* const* variant_names = nullptr;
  size_t variant_name_count = 0;
  ASSERT_ORTSTATUS_OK(pkg_api.ModelPackage_GetVariantNames(
      model_pkg_context.get(), "model_1", &variant_names, &variant_name_count));
  ASSERT_EQ(variant_name_count, 2u);

  std::unordered_set<std::string> variant_name_set;
  for (size_t i = 0; i < variant_name_count; ++i) {
    ASSERT_NE(variant_names[i], nullptr);
    variant_name_set.insert(variant_names[i]);
  }
  EXPECT_EQ(variant_name_set.count("variant_1"), 1u);
  EXPECT_EQ(variant_name_set.count("variant_2"), 1u);

  std::error_code ec;
  std::filesystem::remove_all(package_root, ec);
}

TEST(ModelPackageApiTest, CxxWrappers_MetadataSelectionAndSessionLifetime) {
  const auto package_root = std::filesystem::temp_directory_path() / "ort_model_package_cxx_api_test";
  BuildTwoVariantPackage(package_root,
                         "variant_1", "cpu", "",
                         "testdata/mul_1.onnx",
                         "variant_2", "npu", "",
                         "testdata/mul_16.onnx");

  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  Ort::SessionOptions session_options;
  std::unordered_map<std::string, std::string> ep_options;
  session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

  Ort::ModelPackageComponentContext component_context{nullptr};
  {
    Ort::ModelPackageOptions options_source(*ort_env, session_options.GetConst());
    Ort::ModelPackageOptions package_options = std::move(options_source);
    Ort::ModelPackageContext context_source(package_root.c_str());
    Ort::ModelPackageContext package_context = std::move(context_source);

    EXPECT_EQ(package_context.GetSchemaVersion(), 1);
    EXPECT_EQ(package_context.GetComponentCount(), 1u);
    EXPECT_THAT(package_context.GetComponentNames(), ::testing::ElementsAre("model_1"));
    EXPECT_EQ(package_context.GetVariantCount("model_1"), 2u);
    EXPECT_THAT(package_context.GetVariantNames("model_1"),
                ::testing::UnorderedElementsAre("variant_1", "variant_2"));

    try {
      (void)package_context.GetVariantCount("missing_component");
      FAIL() << "Expected missing component lookup to throw";
    } catch (const Ort::Exception& ex) {
      EXPECT_EQ(ex.GetOrtErrorCode(), ORT_INVALID_ARGUMENT);
    }

    auto selected = package_context.SelectComponent("model_1", package_options);
    EXPECT_EQ(selected.GetSelectedVariantName(), "variant_1");
    component_context = std::move(selected);
  }

  Ort::Session session = component_context.CreateSession(*ort_env, session_options.GetConst());

  Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
  std::vector<int64_t> shape = {3, 2};
  std::vector<float> input_data = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
  Ort::Value input = Ort::Value::CreateTensor<float>(memory_info, input_data.data(), input_data.size(),
                                                     shape.data(), shape.size());
  const char* input_names[] = {"X"};
  const char* output_names[] = {"Y"};
  std::vector<Ort::Value> inputs;
  inputs.push_back(std::move(input));

  auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names, inputs.data(), inputs.size(),
                             output_names, 1);
  ASSERT_EQ(outputs.size(), 1u);
  const float* out = outputs[0].GetTensorData<float>();
  gsl::span<const float> out_span(out, input_data.size());
  EXPECT_THAT(out_span, ::testing::ElementsAre(1.f, 4.f, 9.f, 16.f, 25.f, 36.f));

  std::error_code ec;
  std::filesystem::remove_all(package_root, ec);
}

TEST(ModelPackageApiTest, ResolveStringRef) {
  const auto package_root = std::filesystem::temp_directory_path() / "ort_model_package_resolve_test";
  std::vector<VariantSpec> variants;
  variants.push_back(VariantSpec{"variant_1", "example_ep", "cpu", "", "testdata/mul_1.onnx", {}, {}});
  BuildPackage(package_root, "model_1", variants);

  // A content-addressed shared asset, discovered by convention at shared_assets/sha256-<hex>/.
  const std::string digest(64, 'a');
  const auto asset_dir = package_root / "shared_assets" / ("sha256-" + digest);
  std::filesystem::create_directories(asset_dir);
  {
    std::ofstream os(asset_dir / "asset.txt", std::ios::binary);
    os << "hello";
  }

  const auto& pkg_api = GetModelPackageFns();
  ASSERT_NE(pkg_api.ModelPackage_ResolveStringRef, nullptr) << "Model package API is not available";

  auto context_deleter = [&pkg_api](OrtModelPackageContext* p) {
    if (p) pkg_api.ReleaseModelPackageContext(p);
  };
  std::unique_ptr<OrtModelPackageContext, decltype(context_deleter)> ctx(nullptr, context_deleter);
  OrtModelPackageContext* raw_context = nullptr;
  ASSERT_ORTSTATUS_OK(pkg_api.CreateModelPackageContext(package_root.c_str(), &raw_context));
  ctx.reset(raw_context);

  const char* resolved = nullptr;

  // "sha256:<hex>" resolves to the shared asset directory (override/discovery aware).
  ASSERT_ORTSTATUS_OK(pkg_api.ModelPackage_ResolveStringRef(
      ctx.get(), nullptr, ("sha256:" + digest).c_str(), /*must_exist=*/1, &resolved));
  ASSERT_NE(resolved, nullptr);
  EXPECT_EQ(std::filesystem::canonical(resolved), std::filesystem::canonical(asset_dir));

  // "sha256:<hex>/<tail>" resolves the confined tail under the asset directory.
  ASSERT_ORTSTATUS_OK(pkg_api.ModelPackage_ResolveStringRef(
      ctx.get(), nullptr, ("sha256:" + digest + "/asset.txt").c_str(), /*must_exist=*/1, &resolved));
  ASSERT_NE(resolved, nullptr);
  EXPECT_EQ(std::filesystem::canonical(resolved), std::filesystem::canonical(asset_dir / "asset.txt"));

  // A plain relative path resolves against base_dir.
  const auto variant_dir = package_root / "model_1" / "variant_1";
  ASSERT_ORTSTATUS_OK(pkg_api.ModelPackage_ResolveStringRef(
      ctx.get(), variant_dir.string().c_str(), "mul_1.onnx", /*must_exist=*/1, &resolved));
  ASSERT_NE(resolved, nullptr);
  EXPECT_EQ(std::filesystem::canonical(resolved), std::filesystem::canonical(variant_dir / "mul_1.onnx"));

  // An undeclared sha256 asset is rejected even when must_exist is false.
  const std::string missing_digest(64, 'b');
  const char* const sentinel = "unchanged";
  resolved = sentinel;
  OrtStatus* status = pkg_api.ModelPackage_ResolveStringRef(
      ctx.get(), nullptr, ("sha256:" + missing_digest).c_str(), /*must_exist=*/0, &resolved);
  EXPECT_NE(status, nullptr);
  EXPECT_EQ(resolved, sentinel);
  if (status != nullptr) Ort::GetApi().ReleaseStatus(status);

  std::filesystem::remove_all(asset_dir);
  resolved = sentinel;
  Ort::Status missing_asset(pkg_api.ModelPackage_ResolveStringRef(
      ctx.get(), nullptr, ("sha256:" + digest).c_str(), /*must_exist=*/1, &resolved));
  EXPECT_FALSE(missing_asset.IsOK());
  EXPECT_EQ(resolved, sentinel);
  ASSERT_ORTSTATUS_OK(pkg_api.ModelPackage_ResolveStringRef(
      ctx.get(), nullptr, ("sha256:" + digest).c_str(), /*must_exist=*/0, &resolved));
  ASSERT_NE(resolved, nullptr);
  EXPECT_FALSE(std::filesystem::exists(ToPathString(resolved)));

  std::error_code ec;
  std::filesystem::remove_all(package_root, ec);
}

TEST(ModelPackageApiTest, SingleFileVariantInComponent_SelectComponentAndCreateSession) {
  const auto package_root = std::filesystem::temp_directory_path() / "ort_model_package_api_test";
  std::vector<VariantSpec> variants;
  variants.push_back(VariantSpec{
      "variant_1", "example_ep", "cpu",
      "example_ep;version=0.1.0;ort_api_version=25;hardware_architecture=arch1",
      "testdata/mul_1.onnx",
      std::unordered_map<std::string, std::string>{
          {"session.disable_prepacking", "1"},
          {"session.intra_op.allow_spinning", "0"},
      },
      std::unordered_map<std::string, std::string>{
          {"backend_path", "example_backend"},
          {"enable_htp", "1"},
      }});
  variants.push_back(VariantSpec{
      "variant_2", "example_ep", "npu", "example_ep;version=0.1.0;ort_api_version=25;hardware_architecture=arch2", "testdata/mul_16.onnx", {}, {}});
  BuildPackage(package_root, "model_1", variants);

  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  Ort::SessionOptions session_options;
  std::unordered_map<std::string, std::string> ep_options;
  session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

  const auto& pkg_api = GetModelPackageFns();
  ASSERT_NE(pkg_api.CreateModelPackageContext, nullptr) << "Model package API is not available";

  auto options_deleter = [&pkg_api](OrtModelPackageOptions* p) {
    if (p) pkg_api.ReleaseModelPackageOptions(p);
  };
  auto context_deleter = [&pkg_api](OrtModelPackageContext* p) {
    if (p) pkg_api.ReleaseModelPackageContext(p);
  };
  auto component_context_deleter = [&pkg_api](OrtModelPackageComponentContext* p) {
    if (p) pkg_api.ReleaseModelPackageComponentContext(p);
  };

  std::unique_ptr<OrtModelPackageOptions, decltype(options_deleter)> model_pkg_options(nullptr, options_deleter);
  std::unique_ptr<OrtModelPackageContext, decltype(context_deleter)> model_pkg_context(nullptr, context_deleter);
  std::unique_ptr<OrtModelPackageComponentContext, decltype(component_context_deleter)> component_context(nullptr, component_context_deleter);

  OrtModelPackageOptions* raw_options = nullptr;
  ASSERT_ORTSTATUS_OK(pkg_api.CreateModelPackageOptionsFromSessionOptions(*ort_env, session_options, &raw_options));
  model_pkg_options.reset(raw_options);

  OrtModelPackageContext* raw_context = nullptr;
  ASSERT_ORTSTATUS_OK(pkg_api.CreateModelPackageContext(package_root.c_str(), &raw_context));
  model_pkg_context.reset(raw_context);

  OrtModelPackageComponentContext* raw_component_context = nullptr;
  ASSERT_ORTSTATUS_OK(pkg_api.SelectComponent(model_pkg_context.get(),
                                              "model_1",
                                              model_pkg_options.get(),
                                              &raw_component_context));
  component_context.reset(raw_component_context);

  OrtSession* raw_session = nullptr;
  ASSERT_ORTSTATUS_OK(pkg_api.CreateSession(*ort_env,
                                            component_context.get(),
                                            session_options,
                                            &raw_session));
  Ort::Session session(raw_session);

  Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
  std::vector<int64_t> shape = {3, 2};
  std::vector<float> input_data = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
  Ort::Value input = Ort::Value::CreateTensor<float>(memory_info, input_data.data(), input_data.size(),
                                                     shape.data(), shape.size());
  const char* input_names[] = {"X"};
  const char* output_names[] = {"Y"};
  std::vector<Ort::Value> inputs;
  inputs.push_back(std::move(input));

  auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names, inputs.data(), inputs.size(), output_names, 1);
  ASSERT_EQ(outputs.size(), 1u);
  const float* out = outputs[0].GetTensorData<float>();
  gsl::span<const float> out_span(out, input_data.size());
  EXPECT_THAT(out_span, ::testing::ElementsAre(1.f, 4.f, 9.f, 16.f, 25.f, 36.f));

  std::error_code ec;
  std::filesystem::remove_all(package_root, ec);
}

TEST(ModelPackageTest, LoadModelPackageAndRunInference_PluginEp_AppendV2) {
  // package_root is a new-schema model package directory with one component and two variants.
  // ORT parses the manifest, selects the variant whose device matches the registered EP (cpu),
  // and loads/runs it successfully.
  const auto package_root = std::filesystem::temp_directory_path() / "ort_model_package_test";
  BuildTwoVariantPackage(package_root,
                         "variant_1", "cpu", "",
                         "testdata/mul_1.onnx",
                         "variant_2", "npu", "",
                         "testdata/mul_16.onnx");

  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  Ort::SessionOptions session_options;
  std::unordered_map<std::string, std::string> ep_options;
  session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

  Ort::Session session = CreateSessionFromModelPackage(package_root, "model_1", session_options);

  Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
  std::vector<int64_t> shape = {3, 2};
  std::vector<float> input_data = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
  Ort::Value input = Ort::Value::CreateTensor<float>(memory_info, input_data.data(), input_data.size(),
                                                     shape.data(), shape.size());
  const char* input_names[] = {"X"};
  const char* output_names[] = {"Y"};
  std::vector<Ort::Value> inputs;
  inputs.push_back(std::move(input));

  auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names, inputs.data(), inputs.size(),
                             output_names, 1);
  ASSERT_EQ(outputs.size(), 1u);
  const float* out = outputs[0].GetTensorData<float>();
  gsl::span<const float> out_span(out, input_data.size());
  EXPECT_THAT(out_span, ::testing::ElementsAre(1.f, 4.f, 9.f, 16.f, 25.f, 36.f));

  std::error_code ec;
  std::filesystem::remove_all(package_root, ec);
}

TEST(ModelPackageTest, LoadModelPackageAndRunInference_PreferCpu) {
  const auto package_root = std::filesystem::temp_directory_path() / "ort_model_package_test";
  BuildTwoVariantPackage(package_root,
                         "variant_1", "cpu", "",
                         "testdata/mul_1.onnx",
                         "variant_2", "npu", "",
                         "testdata/mul_16.onnx");

  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  Ort::SessionOptions session_options;
  session_options.SetEpSelectionPolicy(OrtExecutionProviderDevicePolicy_PREFER_CPU);

  Ort::Session session = CreateSessionFromModelPackage(package_root, "model_1", session_options);

  Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
  std::vector<int64_t> shape = {3, 2};
  std::vector<float> input_data = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
  Ort::Value input = Ort::Value::CreateTensor<float>(memory_info, input_data.data(), input_data.size(),
                                                     shape.data(), shape.size());
  const char* input_names[] = {"X"};
  const char* output_names[] = {"Y"};
  std::vector<Ort::Value> inputs;
  inputs.push_back(std::move(input));

  auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names, inputs.data(), inputs.size(),
                             output_names, 1);
  ASSERT_EQ(outputs.size(), 1u);
  const float* out = outputs[0].GetTensorData<float>();
  gsl::span<const float> out_span(out, input_data.size());
  EXPECT_THAT(out_span, ::testing::ElementsAre(1.f, 4.f, 9.f, 16.f, 25.f, 36.f));

  std::error_code ec;
  std::filesystem::remove_all(package_root, ec);
}

// A package with only an ORT CPU EP variant must load under PREFER_CPU. The policy can capture the example plugin EP
// before the ORT CPU EP. The package has no variant for the plugin EP, so variant selection continues to the
// ORT CPU EP.
// The variant includes provider options, so the default CreateSession path requires the ORT CPU EP's OrtEpDevice.
// The built-in CPU EP reports the selected OrtEpDevice through GetEpDevices().
TEST(ModelPackageTest, VariantSelection_FallsBackToOrtCpuEpVariant) {
  const auto package_root = std::filesystem::temp_directory_path() / "ort_mp_ort_cpu_fallback";
  auto variant = MakeVariant("cpu_variant", kCpuExecutionProvider, "cpu");
  variant.provider_options = std::unordered_map<std::string, std::string>{{"device_id", "1"}};
  BuildPackage(package_root, "model_1", {variant});

  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));

  Ort::SessionOptions session_options;
  session_options.SetEpSelectionPolicy(OrtExecutionProviderDevicePolicy_PREFER_CPU);
  auto component = SelectPackageComponent(package_root, "model_1", session_options);
  ASSERT_EQ(component.GetSelectedVariantName(), "cpu_variant");

  Ort::Session session = component.CreateSession(*ort_env);
  EXPECT_EQ(GetInputEpName(session), kCpuExecutionProvider);
  ASSERT_NO_FATAL_FAILURE(CheckSquareModel(session));

  std::error_code ec;
  std::filesystem::remove_all(package_root, ec);
}

// EP priority takes precedence over variant compatibility scores: the first captured EP with a matching variant
// is selected. These cases also verify that selection moves to the next EP when the first EP reports
// EP_UNSUPPORTED or its captured CPU device does not match its variant's NPU requirement. If no EP has a matching
// variant, selection fails with "No suitable model variant found".
// The two CPU plugin EPs are added explicitly and are considered in that order.
TEST(ModelPackageTest, VariantSelection_SelectsFirstEpWithMatchingVariant) {
  const auto package_root = std::filesystem::temp_directory_path() / "ort_mp_ep_priority";
  const std::string& example_ep_name = Utils::example_ep_info.ep_name;
  const std::string& kernel_ep_name = Utils::example_ep_kernel_registry_info.ep_name;

  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  RegisteredEpDeviceUniquePtr kernel_ep;
  ASSERT_NO_FATAL_FAILURE(
      Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_kernel_registry_info, kernel_ep));

  {
    // The variant of the first EP has no compatibility string (EP_NOT_APPLICABLE).
    SCOPED_TRACE("the variant of the second EP is listed first and validates as EP_SUPPORTED_OPTIMAL");
    const std::string optimal = example_ep_name + ";version=0.1.0;ort_api_version=" + std::to_string(ORT_API_VERSION);
    BuildPackage(package_root, "model_1",
                 {MakeVariant("example_ep_variant", example_ep_name, "", optimal),
                  MakeVariant("kernel_ep_variant", kernel_ep_name)});
    const auto component = SelectPackageComponentForEps(package_root, {kernel_ep.get(), example_ep.get()});
    EXPECT_EQ(component.GetSelectedVariantName(), "kernel_ep_variant");
  }

  {
    // The example EP rejects its compatibility strings when the version field is missing.
    SCOPED_TRACE("the first EP rejects its variant with EP_UNSUPPORTED");
    const std::string unsupported = example_ep_name + ";ort_api_version=" + std::to_string(ORT_API_VERSION);
    BuildPackage(package_root, "model_1",
                 {MakeVariant("example_ep_variant", example_ep_name, "", unsupported),
                  MakeVariant("kernel_ep_variant", kernel_ep_name)});
    const auto component = SelectPackageComponentForEps(package_root, {example_ep.get(), kernel_ep.get()});
    EXPECT_EQ(component.GetSelectedVariantName(), "kernel_ep_variant");
  }

  {
    // The example EP is captured for a CPU device.
    SCOPED_TRACE("the first EP was added with a CPU device, but its variant requires an NPU");
    BuildPackage(package_root, "model_1",
                 {MakeVariant("example_ep_variant", example_ep_name, "npu"),
                  MakeVariant("kernel_ep_variant", kernel_ep_name)});
    const auto component = SelectPackageComponentForEps(package_root, {example_ep.get(), kernel_ep.get()});
    EXPECT_EQ(component.GetSelectedVariantName(), "kernel_ep_variant");
  }

  {
    SCOPED_TRACE("no EP has a matching variant");
    BuildPackage(package_root, "model_1",
                 {MakeVariant("example_ep_variant", example_ep_name, "npu"),
                  MakeVariant("kernel_ep_variant", kernel_ep_name, "npu")});
    try {
      SelectPackageComponentForEps(package_root, {example_ep.get(), kernel_ep.get()});
      FAIL() << "Expected variant selection to fail.";
    } catch (const Ort::Exception& e) {
      EXPECT_THAT(e.what(), ::testing::HasSubstr("No suitable model variant found"));
      EXPECT_THAT(e.what(), ::testing::Not(::testing::HasSubstr("could not be checked")));
    }
  }

  std::error_code ec;
  std::filesystem::remove_all(package_root, ec);
}

// The package has a variant only for the example EP, which is added after the kernel EP.
// Without EP factories in the session options, CreateSession uses the example EP for its captured devices.
// The kernel EP supports Mul only from opset 14, so using it instead would leave the opset 7 Mul in mul_1.onnx
// to the ORT CPU EP.
// The default path must pass the variant's provider options to the example EP's factory, not the first EP's.
// EP factories provided by the caller are used as given. At least one must create the selected EP.
TEST(ModelPackageTest, VariantSelection_RegistersSelectedEpOrCallerEps) {
  const auto package_root = std::filesystem::temp_directory_path() / "ort_mp_selected_ep";
  const std::string& example_ep_name = Utils::example_ep_info.ep_name;
  auto variant = MakeVariant("example_ep_variant", example_ep_name);
  variant.provider_options = std::unordered_map<std::string, std::string>{{"run_really_fast", "package"}};
  BuildPackage(package_root, "model_1", {variant});

  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  RegisteredEpDeviceUniquePtr kernel_ep;
  ASSERT_NO_FATAL_FAILURE(
      Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_kernel_registry_info, kernel_ep));

  // The wrapper records the session options passed to the example EP's factory.
  Ort::SessionOptions selection_options;
  const std::unordered_map<std::string, std::string> ep_options;
  selection_options.AppendExecutionProvider_V2(*ort_env, {Ort::ConstEpDevice{kernel_ep.get()}}, ep_options);
  selection_options.AppendExecutionProvider_V2(*ort_env, {Ort::ConstEpDevice{example_ep.get()}}, ep_options);
  auto observations = std::make_shared<ProviderObservations>();
  auto& example_factory = static_cast<OrtSessionOptions*>(selection_options)->provider_factories.back();
  example_factory = std::make_shared<RecordingProviderFactory>(example_ep_name, observations, example_factory);
  auto component = SelectPackageComponent(package_root, "model_1", selection_options);
  ASSERT_EQ(component.GetSelectedVariantName(), "example_ep_variant");

  const auto create_and_check = [&component](const Ort::SessionOptions* create_session_options,
                                             const std::string& input_ep) {
    Ort::Session session = CreatePackageSession(component, create_session_options);
    EXPECT_EQ(GetInputEpName(session), input_ep);
    ASSERT_NO_FATAL_FAILURE(CheckSquareModel(session));
  };

  {
    SCOPED_TRACE("default path");
    ASSERT_NO_FATAL_FAILURE(create_and_check(nullptr, example_ep_name));
    const std::string key = OrtSessionOptions::GetProviderOptionPrefix(example_ep_name.c_str()) + "run_really_fast";
    ASSERT_EQ(observations->config.count(key), 1u);
    EXPECT_EQ(observations->config.at(key), "package");
  }

  {
    // Adding the built-in ORT CPU EP as "CPU" through AppendExecutionProvider does not add a provider factory.
    SCOPED_TRACE("session options append the CPU EP by name");
    Ort::SessionOptions create_session_options;
    create_session_options.AppendExecutionProvider("CPU", {});
    ASSERT_NO_FATAL_FAILURE(create_and_check(&create_session_options, example_ep_name));
  }

  {
    SCOPED_TRACE("session options append the kernel EP before the selected EP");
    ASSERT_NO_FATAL_FAILURE(create_and_check(&selection_options, example_ep_name));
  }

  {
    SCOPED_TRACE("session options append only the kernel EP");
    Ort::SessionOptions create_session_options;
    create_session_options.AppendExecutionProvider_V2(*ort_env, {Ort::ConstEpDevice{kernel_ep.get()}}, ep_options);
    OrtSession* raw_session = nullptr;
    Ort::Status status(GetModelPackageFns().CreateSession(*ort_env, component, create_session_options, &raw_session));
    Ort::Session session{raw_session};
    ASSERT_FALSE(status.IsOK());
    EXPECT_EQ(status.GetErrorCode(), ORT_EP_FAIL);
    EXPECT_THAT(status.GetErrorMessage(), ::testing::HasSubstr("was not registered"));
    EXPECT_EQ(static_cast<OrtSession*>(session), nullptr);
  }

  std::error_code ec;
  std::filesystem::remove_all(package_root, ec);
}

// Selection continues to the next EP if the current EP has no variants or all its variants are incompatible.
// If ORT cannot check a variant's compatibility and no other variant matches that EP, selection returns an error.
// This test covers missing device information and errors returned by the EP's compatibility callback, ensuring
// that a successful selection for another EP does not hide these problems.
TEST(ModelPackageTest, VariantSelection_StopsAtEpWithUncheckedVariant) {
  const auto package_root = std::filesystem::temp_directory_path() / "ort_mp_unchecked_variant";
  const std::string& example_ep_name = Utils::example_ep_info.ep_name;

  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  RegisteredEpDeviceUniquePtr kernel_ep;
  ASSERT_NO_FATAL_FAILURE(
      Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_kernel_registry_info, kernel_ep));
  const OrtEpDevice* cpu_ep = nullptr;
  ASSERT_NO_FATAL_FAILURE(Utils::GetEp(*ort_env, kCpuExecutionProvider, cpu_ep));
  ASSERT_NE(cpu_ep, nullptr) << "The ORT CPU EP did not publish an OrtEpDevice.";

  // Expects variant selection to fail when a variant's compatibility cannot be checked and no other variant matches
  // that EP. The error message must include ep_name.
  const auto expect_stop_at = [&package_root](const Ort::SessionOptions& selection_options,
                                              const std::string& ep_name) {
    try {
      SelectPackageComponent(package_root, "model_1", selection_options);
      FAIL() << "Expected variant selection to fail: ORT could not determine whether the variant "
                "is compatible with the EP.";
    } catch (const Ort::Exception& e) {
      EXPECT_THAT(e.what(), ::testing::HasSubstr("No suitable model variant found"));
      EXPECT_THAT(e.what(), ::testing::HasSubstr("could not be checked"));
      EXPECT_THAT(e.what(), ::testing::HasSubstr(ep_name));
    }
  };
  const std::unordered_map<std::string, std::string> ep_options;

  {
    SCOPED_TRACE("the second EP is captured without devices");
    auto observations = std::make_shared<ProviderObservations>();
    const char* ep_name = "ModelPackageLegacyEP";
    BuildPackage(package_root, "model_1",
                 {MakeVariant("legacy_variant", ep_name, "cpu"),
                  MakeVariant("example_ep_variant", example_ep_name)});
    Ort::SessionOptions selection_options;
    selection_options.AppendExecutionProvider_V2(*ort_env, {Ort::ConstEpDevice{kernel_ep.get()}}, ep_options);
    auto& factories = static_cast<OrtSessionOptions*>(selection_options)->provider_factories;
    factories.push_back(std::make_shared<RecordingProviderFactory>(ep_name, observations));
    selection_options.AppendExecutionProvider_V2(*ort_env, {Ort::ConstEpDevice{example_ep.get()}}, ep_options);
    expect_stop_at(selection_options, ep_name);
  }

  {
    SCOPED_TRACE("the EP's compatibility callback returns an error");
    RecordingOrtEpFactory ep_factory;
    const OrtHardwareDevice cpu{OrtHardwareDeviceType_CPU, 0, 0, "Test", {}};
    const OrtEpDevice test_ep{kTestPluginEpName, "Test", &cpu, {}, {}, &ep_factory};
    BuildPackage(package_root, "model_1",
                 {MakeVariant("test_ep_variant", kTestPluginEpName, "", "fail"),
                  MakeVariant("cpu_variant", kCpuExecutionProvider)});
    Ort::SessionOptions selection_options;
    selection_options.AppendExecutionProvider_V2(*ort_env, {Ort::ConstEpDevice{&test_ep}}, ep_options);
    selection_options.AppendExecutionProvider_V2(*ort_env, {Ort::ConstEpDevice{cpu_ep}}, ep_options);
    expect_stop_at(selection_options, kTestPluginEpName);
  }

  {
    SCOPED_TRACE("another variant of the same EP matches");
    auto observations = std::make_shared<ProviderObservations>();
    const char* ep_name = "ModelPackageLegacyEP";
    BuildPackage(package_root, "model_1",
                 {MakeVariant("legacy_device_variant", ep_name, "cpu"),
                  MakeVariant("legacy_any_device_variant", ep_name),
                  MakeVariant("example_ep_variant", example_ep_name)});
    Ort::SessionOptions selection_options;
    auto& factories = static_cast<OrtSessionOptions*>(selection_options)->provider_factories;
    factories.push_back(std::make_shared<RecordingProviderFactory>(ep_name, observations));
    selection_options.AppendExecutionProvider_V2(*ort_env, {Ort::ConstEpDevice{example_ep.get()}}, ep_options);
    const auto component = SelectPackageComponent(package_root, "model_1", selection_options);
    ASSERT_EQ(component.GetSelectedVariantName(), "legacy_any_device_variant");
  }

  std::error_code ec;
  std::filesystem::remove_all(package_root, ec);
}

// CreateSession must ignore the selection policy passed in its session options even when no EP factory is added.
// Variant selection uses session options with no EP factories or policy, so only the built-in CPU EP is captured,
// without devices or a saved factory.
// If CreateSession ran this policy, ORT would select the example plugin EP, which would take the Mul node
// in mul_1.onnx.
TEST(ModelPackageTest, CreateSession_IgnoresSelectionPolicyInSessionOptions) {
  const auto package_root = std::filesystem::temp_directory_path() / "ort_mp_ignores_policy";
  BuildPackage(package_root, "model_1", {MakeVariant("cpu_variant", kCpuExecutionProvider, "cpu")});

  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));

  auto component = SelectPackageComponent(package_root, "model_1", Ort::SessionOptions{});
  ASSERT_EQ(component.GetSelectedVariantName(), "cpu_variant");

  std::string example_ep_name = Utils::example_ep_info.ep_name;
  Ort::SessionOptions create_session_options;
  create_session_options.SetEpSelectionPolicy(SelectEpByName, &example_ep_name);
  Ort::Session session = CreatePackageSession(component, &create_session_options);
  EXPECT_EQ(GetInputEpName(session), kCpuExecutionProvider);
  ASSERT_NO_FATAL_FAILURE(CheckSquareModel(session));

  std::error_code ec;
  std::filesystem::remove_all(package_root, ec);
}

// Variant selection and CreateSession must pass the same hardware devices to the compatibility callback and CreateEp.
// The plugin EP is added with SessionOptionsAppendExecutionProvider_V2 for one CPU and two GPU devices.
// All three OrtEpDevice instances refer to an OrtEpFactory that is not registered in the environment.
// Each device sets a different default for the "device" EP option. The first device remaining after filtering
// supplies the value used for session creation.
// A GPU variant creates the EP for both GPUs in capture order through a new provider factory.
// A variant without a device type creates the EP for all three devices using the saved provider factory.
// Both cases cover the default CreateSession path and session options provided by the caller without EP factories.
TEST(ModelPackageTest, CreateSession_CreatesEpForVariantDeviceType) {
  const auto package_root = std::filesystem::temp_directory_path() / "ort_mp_variant_device_type";
  RecordingOrtEpFactory ep_factory;
  const OrtHardwareDevice cpu{OrtHardwareDeviceType_CPU, 0, 0, "Test", {}};
  const OrtHardwareDevice gpu{OrtHardwareDeviceType_GPU, 0, 1, "Test", {}};
  const OrtHardwareDevice gpu2{OrtHardwareDeviceType_GPU, 0, 2, "Test", {}};
  OrtEpDevice cpu_device{kTestPluginEpName, "Test", &cpu, {}, {}, &ep_factory};
  OrtEpDevice gpu_device{kTestPluginEpName, "Test", &gpu, {}, {}, &ep_factory};
  OrtEpDevice gpu2_device{kTestPluginEpName, "Test", &gpu2, {}, {}, &ep_factory};
  cpu_device.ep_options.Add("device", "cpu");
  gpu_device.ep_options.Add("device", "gpu");
  gpu2_device.ep_options.Add("device", "gpu2");
  Ort::SessionOptions selection_options;
  const std::unordered_map<std::string, std::string> ep_options;
  selection_options.AppendExecutionProvider_V2(
      *ort_env, {Ort::ConstEpDevice{&cpu_device}, Ort::ConstEpDevice{&gpu_device}, Ort::ConstEpDevice{&gpu2_device}},
      ep_options);
  // The wrapper counts the uses of the saved factory.
  auto observations = std::make_shared<ProviderObservations>();
  auto& factory = static_cast<OrtSessionOptions*>(selection_options)->provider_factories.back();
  factory = std::make_shared<RecordingProviderFactory>(kTestPluginEpName, observations, factory);

  using Devices = InlinedVector<const OrtHardwareDevice*>;
  for (const std::string_view device : {"gpu", ""}) {
    SCOPED_TRACE(testing::Message() << "variant device type: \"" << device << "\"");
    BuildPackage(package_root, "model_1", {MakeVariant("variant", kTestPluginEpName, device, "compatible")});
    ep_factory.validated_for.clear();
    auto component = SelectPackageComponent(package_root, "model_1", selection_options);
    observations->created = 0;
    ep_factory.created_for.clear();
    ep_factory.device_options.clear();

    Ort::SessionOptions create_session_options;
    for (const bool pass_session_options : {false, true}) {
      SCOPED_TRACE(testing::Message() << "session options passed to CreateSession: " << pass_session_options);
      Ort::Session session = CreatePackageSession(component, pass_session_options ? &create_session_options : nullptr);
      ASSERT_NO_FATAL_FAILURE(CheckSquareModel(session));
    }

    if (device == "gpu") {
      EXPECT_THAT(ep_factory.validated_for, ::testing::ElementsAre(Devices{&gpu, &gpu2}));
      EXPECT_THAT(ep_factory.created_for, ::testing::ElementsAre(Devices{&gpu, &gpu2}, Devices{&gpu, &gpu2}));
      EXPECT_THAT(ep_factory.device_options, ::testing::ElementsAre("gpu", "gpu"));
      EXPECT_EQ(observations->created, 0u);
    } else {
      EXPECT_THAT(ep_factory.validated_for, ::testing::ElementsAre(Devices{&cpu, &gpu, &gpu2}));
      EXPECT_THAT(ep_factory.created_for,
                  ::testing::ElementsAre(Devices{&cpu, &gpu, &gpu2}, Devices{&cpu, &gpu, &gpu2}));
      EXPECT_THAT(ep_factory.device_options, ::testing::ElementsAre("cpu", "cpu"));
      EXPECT_EQ(observations->created, 2u);
    }
  }

  std::error_code ec;
  std::filesystem::remove_all(package_root, ec);
}

// Verify that calling CreateSession without session options passes the variant's
// device_id option to the built-in CPU EP factory. The EP is added with
// SessionOptionsAppendExecutionProvider_V2 so ORT can capture its OrtEpDevice.
TEST(ModelPackageTest, CreateSession_AppliesProviderOptionsToV2InternalEp) {
  const auto package_root = std::filesystem::temp_directory_path() / "ort_mp_v2_internal_ep";
  auto variant = MakeVariant("cpu_variant", kCpuExecutionProvider, "cpu");
  variant.provider_options = std::unordered_map<std::string, std::string>{{"device_id", "1"}};
  BuildPackage(package_root, "model_1", {variant});

  const OrtEpDevice* cpu_ep = nullptr;
  ASSERT_NO_FATAL_FAILURE(Utils::GetEp(*ort_env, kCpuExecutionProvider, cpu_ep));
  ASSERT_NE(cpu_ep, nullptr) << "The ORT CPU EP did not publish an OrtEpDevice.";
  Ort::SessionOptions selection_options;
  const std::unordered_map<std::string, std::string> ep_options;
  selection_options.AppendExecutionProvider_V2(*ort_env, {Ort::ConstEpDevice{cpu_ep}}, ep_options);
  auto observations = std::make_shared<ProviderObservations>();
  auto& cpu_factory = static_cast<OrtSessionOptions*>(selection_options)->provider_factories.back();
  cpu_factory = std::make_shared<RecordingProviderFactory>(kCpuExecutionProvider, observations, cpu_factory);
  auto component = SelectPackageComponent(package_root, "model_1", selection_options);
  ASSERT_EQ(component.GetSelectedVariantName(), "cpu_variant");

  Ort::Session session = component.CreateSession(*ort_env);
  EXPECT_EQ(GetInputEpName(session), kCpuExecutionProvider);
  const std::string key = OrtSessionOptions::GetProviderOptionPrefix(kCpuExecutionProvider) + "device_id";
  ASSERT_EQ(observations->config.count(key), 1u);
  EXPECT_EQ(observations->config.at(key), "1");
  ASSERT_NO_FATAL_FAILURE(CheckSquareModel(session));

  std::error_code ec;
  std::filesystem::remove_all(package_root, ec);
}

#if defined(USE_COREML) && defined(__APPLE__)
// Verifies that the GPU device selected by the policy satisfies the variant's GPU requirement
// and that CreateSession uses the CoreML EP.
TEST(ModelPackageTest, CreateSession_AddsInternalEpSelectedByPolicy) {
  bool has_coreml_gpu = false;
  for (const Ort::ConstEpDevice& ep_device : ort_env->GetEpDevices()) {
    has_coreml_gpu = has_coreml_gpu || (std::string_view{ep_device.EpName()} == kCoreMLExecutionProvider &&
                                        ep_device.Device().Type() == OrtHardwareDeviceType_GPU);
  }
  if (!has_coreml_gpu) {
    GTEST_SKIP() << "The CoreML EP factory does not advertise a GPU device on this machine.";
  }

  const auto package_root = std::filesystem::temp_directory_path() / "ort_mp_policy_internal_ep";
  BuildPackage(package_root, "model_1", {MakeVariant("coreml_variant", kCoreMLExecutionProvider, "gpu")});

  Ort::SessionOptions selection_options;
  selection_options.SetEpSelectionPolicy(OrtExecutionProviderDevicePolicy_PREFER_GPU);
  auto component = SelectPackageComponent(package_root, "model_1", selection_options);
  ASSERT_EQ(component.GetSelectedVariantName(), "coreml_variant");

  Ort::Session session = component.CreateSession(*ort_env);
  EXPECT_EQ(GetInputEpName(session), kCoreMLExecutionProvider);
  ASSERT_NO_FATAL_FAILURE(CheckSquareModel(session));

  std::error_code ec;
  std::filesystem::remove_all(package_root, ec);
}
#endif  // defined(USE_COREML) && defined(__APPLE__)

// Passing a directory path to OrtCreateSession is no longer treated as a model package. It must
// fail with a clear message pointing at the model package API rather than a generic load error.
TEST(ModelPackageTest, DirectoryPath_FailsWithModelPackageApiHint) {
  const auto package_root = std::filesystem::temp_directory_path() / "ort_mp_directory_path_rejected";
  BuildTwoVariantPackage(package_root,
                         "variant_1", "cpu", "",
                         "testdata/mul_1.onnx",
                         "variant_2", "npu", "",
                         "testdata/mul_16.onnx");

  Ort::SessionOptions session_options;
  bool threw = false;
  try {
    Ort::Session session(*ort_env, package_root.c_str(), session_options);
  } catch (const Ort::Exception& e) {
    threw = true;
    const std::string msg = e.what();
    EXPECT_NE(msg.find("directory"), std::string::npos) << "unexpected error: " << msg;
    EXPECT_NE(msg.find("model package API"), std::string::npos) << "unexpected error: " << msg;
  }
  EXPECT_TRUE(threw) << "Loading a session from a directory path should fail";

  std::error_code ec;
  std::filesystem::remove_all(package_root, ec);
}

TEST(ModelPackageTest, CheckCompiledModelCompatibilityInfo) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  const ORTCHAR_T* input_model_file = ORT_TSTR("testdata/mul_1.onnx");
  const ORTCHAR_T* output_model_file = ORT_TSTR("plugin_ep_compat_test.onnx");
  std::filesystem::remove(output_model_file);

  {
    Ort::SessionOptions session_options;
    std::unordered_map<std::string, std::string> ep_options;
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    Ort::ModelCompilationOptions compile_options(*ort_env, session_options);
    compile_options.SetFlags(OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED);
    compile_options.SetInputModelPath(input_model_file);
    compile_options.SetOutputModelPath(output_model_file);

    // Embed the EPContext binary data inside the compiled model so the model is self-contained.
    // This test copies only the compiled .onnx into the model package, so it must not rely on a
    // separate sidecar EPContext data file (which non-embedded mode would produce).
    compile_options.SetEpContextEmbedMode(true);

    ASSERT_CXX_ORTSTATUS_OK(Ort::CompileModel(*ort_env, compile_options));
    ASSERT_TRUE(std::filesystem::exists(output_model_file));
  }

  // Build compat strings dynamically against current ORT_API_VERSION so the EP's ORT-version check
  // doesn't short-circuit to PREFER_RECOMPILATION for both variants. With matching ORT versions the
  // hardware_architecture field differentiates: arch1 -> OPTIMAL, arch2 -> PREFER_RECOMPILATION, so
  // variant_1 (mul_1) must win over variant_2 (mul_16). If variant_2 was picked, session init would
  // fail with "No Op registered for Mul16".
  const std::string ort_api_version_str = std::to_string(ORT_API_VERSION);
  const std::string compat_arch2 =
      "example_ep;version=0.1.0;ort_api_version=" + ort_api_version_str + ";hardware_architecture=arch2";
  const std::string compat_arch1 =
      "example_ep;version=0.1.0;ort_api_version=" + ort_api_version_str + ";hardware_architecture=arch1";

  const auto package_root = std::filesystem::temp_directory_path() / "ort_model_package_test";
  BuildTwoVariantPackage(package_root,
                         "variant_2", "cpu", compat_arch2,
                         std::filesystem::path{"testdata/mul_16.onnx"},
                         "variant_1", "cpu", compat_arch1,
                         std::filesystem::path{"plugin_ep_compat_test.onnx"});

  Ort::SessionOptions session_options;
  std::unordered_map<std::string, std::string> ep_options;
  session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

  Ort::Session session = CreateSessionFromModelPackage(package_root, "model_1", session_options);

  std::error_code ec;
  std::filesystem::remove_all(package_root, ec);
}

TEST(ModelPackageTest, ValidateCompiledModelCompatibilityInfo_UsesIntendedDeviceConfiguration) {
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  const std::string ort_api_version = std::to_string(ORT_API_VERSION);
  const std::string compatible_info =
      "example_ep;version=0.1.0;ort_api_version=" + ort_api_version + ";hardware_architecture=arch1";
  const std::string suboptimal_info =
      "example_ep;version=0.1.0;ort_api_version=" + ort_api_version + ";hardware_architecture=arch2";
  const std::string malformed_info = "example_ep;ort_api_version=" + ort_api_version;
  const std::string foreign_info = "other_ep;version=0.1.0;ort_api_version=" + ort_api_version;

  const std::vector<Ort::ConstEpDevice> intended_configuration{plugin_ep_device};
  EXPECT_EQ(Ort::GetModelCompatibilityForEpDevices(intended_configuration, compatible_info.c_str()),
            OrtCompiledModelCompatibility_EP_SUPPORTED_OPTIMAL);
  EXPECT_EQ(Ort::GetModelCompatibilityForEpDevices(intended_configuration, suboptimal_info.c_str()),
            OrtCompiledModelCompatibility_EP_SUPPORTED_PREFER_RECOMPILATION);
  EXPECT_EQ(Ort::GetModelCompatibilityForEpDevices(intended_configuration, malformed_info.c_str()),
            OrtCompiledModelCompatibility_EP_UNSUPPORTED);
  EXPECT_EQ(Ort::GetModelCompatibilityForEpDevices(intended_configuration, ""),
            OrtCompiledModelCompatibility_EP_NOT_APPLICABLE);
  EXPECT_EQ(Ort::GetModelCompatibilityForEpDevices(intended_configuration, foreign_info.c_str()),
            OrtCompiledModelCompatibility_EP_NOT_APPLICABLE);

  // The example EP's CreateEp implementation accepts exactly one device. Validation rejects the same invalid
  // configuration instead of independently validating both entries and folding their compatibility results.
  const OrtEpDevice* repeated_devices[] = {example_ep.get(), example_ep.get()};
  OrtCompiledModelCompatibility compatibility = OrtCompiledModelCompatibility_EP_NOT_APPLICABLE;
  Ort::Status status{Ort::GetApi().GetModelCompatibilityForEpDevices(
      repeated_devices, 2, compatible_info.c_str(), &compatibility)};
  ASSERT_FALSE(status.IsOK());
  EXPECT_EQ(status.GetErrorCode(), ORT_INVALID_ARGUMENT);
  EXPECT_THAT(status.GetErrorMessage(), ::testing::HasSubstr("only supports selection for one device"));
}

TEST(ModelPackageTest, ParseVariantsFromPackageRoot) {
  const auto package_root = std::filesystem::temp_directory_path() / "ort_model_package_parse_from_package_root";
  BuildTwoVariantPackage(package_root,
                         "variant_1", "cpu", "",
                         std::filesystem::path{"testdata/mul_1.onnx"},
                         "variant_2", "npu", "",
                         std::filesystem::path{"testdata/mul_16.onnx"});

  ModelPackageContext ctx(package_root);
  const auto& variants = ctx.GetVariantInfos();

  ASSERT_EQ(variants.size(), 2u);

  std::unordered_map<std::string, const VariantInfo*> by_file;
  for (const auto& v : variants) {
    ASSERT_TRUE(v.file.has_value());
    by_file.emplace(v.file->model_file_path.filename().string(), &v);
  }

  ASSERT_EQ(by_file.count("mul_1.onnx"), 1u);
  ASSERT_EQ(by_file.count("mul_16.onnx"), 1u);

  const auto* v1 = by_file.at("mul_1.onnx");
  EXPECT_EQ(v1->ep_compatibility.ep.value_or(""), "example_ep");
  EXPECT_EQ(v1->ep_compatibility.device.value_or(""), "cpu");

  const auto* v2 = by_file.at("mul_16.onnx");
  EXPECT_EQ(v2->ep_compatibility.ep.value_or(""), "example_ep");
  EXPECT_EQ(v2->ep_compatibility.device.value_or(""), "npu");

  std::error_code ec;
  std::filesystem::remove_all(package_root, ec);
}

TEST(ModelPackageApiTest, GetVariantEpName_ReturnsSingleEp) {
  const auto package_root = std::filesystem::temp_directory_path() / "ort_mp_pre_selection_ep_name";
  std::vector<VariantSpec> variants;
  variants.push_back(VariantSpec{"variant_1", "example_ep", "cpu", "", "testdata/mul_1.onnx", {}, {}});
  variants.push_back(VariantSpec{"variant_2", "other_ep", "npu", "", "testdata/mul_1.onnx", {}, {}});
  BuildPackage(package_root, "model_1", variants);

  const auto& pkg_api = GetModelPackageFns();
  ASSERT_NE(pkg_api.CreateModelPackageContext, nullptr) << "Model package API is not available";

  auto context_deleter = [&pkg_api](OrtModelPackageContext* p) {
    if (p) pkg_api.ReleaseModelPackageContext(p);
  };
  std::unique_ptr<OrtModelPackageContext, decltype(context_deleter)> ctx(nullptr, context_deleter);
  OrtModelPackageContext* raw_ctx = nullptr;
  ASSERT_ORTSTATUS_OK(pkg_api.CreateModelPackageContext(package_root.c_str(), &raw_ctx));
  ctx.reset(raw_ctx);

  const char* ep1 = nullptr;
  ASSERT_ORTSTATUS_OK(pkg_api.ModelPackage_GetVariantEpName(
      ctx.get(), "model_1", "variant_1", &ep1));
  ASSERT_NE(ep1, nullptr);
  EXPECT_STREQ(ep1, "example_ep");

  const char* ep2 = nullptr;
  ASSERT_ORTSTATUS_OK(pkg_api.ModelPackage_GetVariantEpName(
      ctx.get(), "model_1", "variant_2", &ep2));
  ASSERT_NE(ep2, nullptr);
  EXPECT_STREQ(ep2, "other_ep");

  OrtStatus* status = pkg_api.ModelPackage_GetVariantEpName(
      ctx.get(), "model_1", "variant_1", nullptr);
  ASSERT_NE(status, nullptr);
  EXPECT_EQ(Ort::GetApi().GetErrorCode(status), ORT_INVALID_ARGUMENT);
  Ort::GetApi().ReleaseStatus(status);

  const char* missing_ep = "unchanged";
  status = pkg_api.ModelPackage_GetVariantEpName(
      ctx.get(), "model_1", "missing_variant", &missing_ep);
  ASSERT_NE(status, nullptr);
  EXPECT_STREQ(missing_ep, "unchanged");
  Ort::GetApi().ReleaseStatus(status);

  std::error_code ec;
  std::filesystem::remove_all(package_root, ec);
}

TEST(ModelPackageTest, VariantSelector_TieBreakIsDeterministic) {
  // Both variants point at the *same* model file (mul_1.onnx) so whichever wins works at runtime.
  // They advertise identical EP/device pairs and empty compatibility_string so the EP returns the
  // same score (NOT_APPLICABLE) for both: ties must resolve deterministically across runs.
  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  std::string first_selected_variant;

  for (int iter = 0; iter < 5; ++iter) {
    const auto package_root = std::filesystem::temp_directory_path() / "ort_mp_tie_break";
    BuildTwoVariantPackage(package_root,
                           "variant_a", "cpu", "",
                           std::filesystem::path{"testdata/mul_1.onnx"},
                           "variant_b", "cpu", "",
                           std::filesystem::path{"testdata/mul_1.onnx"});

    Ort::SessionOptions session_options;
    std::unordered_map<std::string, std::string> ep_options;
    session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

    const auto& pkg_api = GetModelPackageFns();
    ASSERT_NE(pkg_api.CreateModelPackageContext, nullptr) << "Model package API is not available";

    auto options_deleter = [&pkg_api](OrtModelPackageOptions* p) { if (p) pkg_api.ReleaseModelPackageOptions(p); };
    auto context_deleter = [&pkg_api](OrtModelPackageContext* p) { if (p) pkg_api.ReleaseModelPackageContext(p); };
    auto component_context_deleter = [&pkg_api](OrtModelPackageComponentContext* p) {
      if (p) pkg_api.ReleaseModelPackageComponentContext(p);
    };
    std::unique_ptr<OrtModelPackageOptions, decltype(options_deleter)> mp_opts(nullptr, options_deleter);
    std::unique_ptr<OrtModelPackageContext, decltype(context_deleter)> ctx(nullptr, context_deleter);
    std::unique_ptr<OrtModelPackageComponentContext, decltype(component_context_deleter)> comp_ctx(nullptr, component_context_deleter);

    OrtModelPackageOptions* raw_mp_opts = nullptr;
    ASSERT_ORTSTATUS_OK(pkg_api.CreateModelPackageOptionsFromSessionOptions(*ort_env, session_options, &raw_mp_opts));
    mp_opts.reset(raw_mp_opts);

    OrtModelPackageContext* raw_ctx = nullptr;
    ASSERT_ORTSTATUS_OK(pkg_api.CreateModelPackageContext(package_root.c_str(), &raw_ctx));
    ctx.reset(raw_ctx);

    OrtModelPackageComponentContext* raw_comp_ctx = nullptr;
    ASSERT_ORTSTATUS_OK(pkg_api.SelectComponent(ctx.get(), "model_1", mp_opts.get(), &raw_comp_ctx));
    comp_ctx.reset(raw_comp_ctx);

    const ORTCHAR_T* selected_folder = nullptr;
    ASSERT_ORTSTATUS_OK(pkg_api.ModelPackageComponent_GetSelectedVariantFolderPath(comp_ctx.get(), &selected_folder));
    ASSERT_NE(selected_folder, nullptr);

    // Variant directories live at <root>/model_1/<variant_x>; the leaf name is the variant.
    const auto selected_variant_dir = std::filesystem::path(selected_folder).filename().string();
    ASSERT_TRUE(selected_variant_dir == "variant_a" || selected_variant_dir == "variant_b")
        << "unexpected variant dir: " << selected_variant_dir;

    if (iter == 0) {
      first_selected_variant = selected_variant_dir;
    } else {
      EXPECT_EQ(selected_variant_dir, first_selected_variant)
          << "tie-break selection drifted across runs (iter " << iter << ")";
    }

    std::error_code ec;
    std::filesystem::remove_all(package_root, ec);
  }
}

TEST(ModelPackageTest, VariantSessionOptions_DispatchedThroughAddSessionConfigEntry) {
  // Per-variant session_options assigns a typed key (session.intra_op_num_threads) a value that
  // is not a valid integer. Routing this through OrtApis::AddSessionConfigEntry must reject it.
  const auto package_root = std::filesystem::temp_directory_path() / "ort_mp_session_options_dispatch";
  std::vector<VariantSpec> variants;
  variants.push_back(VariantSpec{
      "variant_1", "example_ep", "cpu", "", "testdata/mul_1.onnx", std::unordered_map<std::string, std::string>{
                                                                       {"session.intra_op_num_threads", "not_an_int"},
                                                                   },
      {}});
  BuildPackage(package_root, "model_1", variants);

  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  Ort::SessionOptions session_options;
  std::unordered_map<std::string, std::string> ep_options;
  session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

  const auto& pkg_api = GetModelPackageFns();
  ASSERT_NE(pkg_api.CreateModelPackageContext, nullptr) << "Model package API is not available";

  auto options_deleter = [&pkg_api](OrtModelPackageOptions* p) { if (p) pkg_api.ReleaseModelPackageOptions(p); };
  auto context_deleter = [&pkg_api](OrtModelPackageContext* p) { if (p) pkg_api.ReleaseModelPackageContext(p); };
  auto component_context_deleter = [&pkg_api](OrtModelPackageComponentContext* p) {
    if (p) pkg_api.ReleaseModelPackageComponentContext(p);
  };
  std::unique_ptr<OrtModelPackageOptions, decltype(options_deleter)> mp_opts(nullptr, options_deleter);
  std::unique_ptr<OrtModelPackageContext, decltype(context_deleter)> ctx(nullptr, context_deleter);
  std::unique_ptr<OrtModelPackageComponentContext, decltype(component_context_deleter)> comp_ctx(nullptr, component_context_deleter);

  OrtModelPackageOptions* raw_mp_opts = nullptr;
  ASSERT_ORTSTATUS_OK(pkg_api.CreateModelPackageOptionsFromSessionOptions(*ort_env, session_options, &raw_mp_opts));
  mp_opts.reset(raw_mp_opts);

  OrtModelPackageContext* raw_ctx = nullptr;
  ASSERT_ORTSTATUS_OK(pkg_api.CreateModelPackageContext(package_root.c_str(), &raw_ctx));
  ctx.reset(raw_ctx);

  OrtModelPackageComponentContext* raw_comp_ctx = nullptr;
  ASSERT_ORTSTATUS_OK(pkg_api.SelectComponent(ctx.get(), "model_1", mp_opts.get(), &raw_comp_ctx));
  comp_ctx.reset(raw_comp_ctx);

  // Pass nullptr for session_options so the metadata-merge path runs.
  OrtSession* raw_session = nullptr;
  OrtStatus* st = pkg_api.CreateSession(*ort_env, comp_ctx.get(), /*session_options=*/nullptr, &raw_session);
  if (raw_session != nullptr) {
    Ort::GetApi().ReleaseSession(raw_session);
    raw_session = nullptr;
  }
  ASSERT_NE(st, nullptr) << "CreateSession unexpectedly succeeded with malformed session.intra_op_num_threads";
  const std::string err_msg = Ort::GetApi().GetErrorMessage(st);
  Ort::GetApi().ReleaseStatus(st);

  const bool mentions_dispatch =
      err_msg.find("AddSessionConfigEntry") != std::string::npos ||
      err_msg.find("base-10 int32") != std::string::npos ||
      err_msg.find("intra_op_num_threads") != std::string::npos;
  EXPECT_TRUE(mentions_dispatch) << "error did not mention typed dispatch: " << err_msg;

  std::error_code ec;
  std::filesystem::remove_all(package_root, ec);
}

// A variant's path-valued session option (the external initializers folder) is resolved against
// the package (relative -> absolute) at parse time and applied, so the model's external data can
// live outside the model's own directory.
TEST(ModelPackageTest, VariantSessionOption_ResolvesExternalInitializersFolder) {
  const auto package_root = std::filesystem::temp_directory_path() / "ort_mp_ext_ini_resolve";
  std::vector<VariantSpec> variants;
  variants.push_back(VariantSpec{
      "variant_1", "example_ep", "cpu", "", "testdata/conv_qdq_external_ini.onnx", std::unordered_map<std::string, std::string>{
                                                                                       {kOrtSessionOptionsModelExternalInitializersFileFolderPath, "weights"},
                                                                                   },
      {}});
  BuildPackage(package_root, "model_1", variants);

  // Put the external data file in a subfolder of the variant dir. It can only be found if
  // "weights" is resolved to <variant_dir>/weights and used to override the model directory.
  const auto weights_dir = package_root / "model_1" / "variant_1" / "weights";
  std::error_code ec;
  std::filesystem::create_directories(weights_dir, ec);
  ASSERT_FALSE(ec);
  std::filesystem::copy_file("testdata/conv_qdq_external_ini.bin",
                             weights_dir / "conv_qdq_external_ini.bin",
                             std::filesystem::copy_options::overwrite_existing, ec);
  ASSERT_FALSE(ec);

  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  Ort::SessionOptions session_options;
  std::unordered_map<std::string, std::string> ep_options;
  session_options.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

  const auto& pkg_api = GetModelPackageFns();
  ASSERT_NE(pkg_api.CreateModelPackageContext, nullptr) << "Model package API is not available";

  auto options_deleter = [&pkg_api](OrtModelPackageOptions* p) { if (p) pkg_api.ReleaseModelPackageOptions(p); };
  auto context_deleter = [&pkg_api](OrtModelPackageContext* p) { if (p) pkg_api.ReleaseModelPackageContext(p); };
  auto component_context_deleter = [&pkg_api](OrtModelPackageComponentContext* p) {
    if (p) pkg_api.ReleaseModelPackageComponentContext(p);
  };
  std::unique_ptr<OrtModelPackageOptions, decltype(options_deleter)> mp_opts(nullptr, options_deleter);
  std::unique_ptr<OrtModelPackageContext, decltype(context_deleter)> ctx(nullptr, context_deleter);
  std::unique_ptr<OrtModelPackageComponentContext, decltype(component_context_deleter)> comp_ctx(nullptr, component_context_deleter);

  OrtModelPackageOptions* raw_mp_opts = nullptr;
  ASSERT_ORTSTATUS_OK(pkg_api.CreateModelPackageOptionsFromSessionOptions(*ort_env, session_options, &raw_mp_opts));
  mp_opts.reset(raw_mp_opts);

  OrtModelPackageContext* raw_ctx = nullptr;
  ASSERT_ORTSTATUS_OK(pkg_api.CreateModelPackageContext(package_root.c_str(), &raw_ctx));
  ctx.reset(raw_ctx);

  OrtModelPackageComponentContext* raw_comp_ctx = nullptr;
  ASSERT_ORTSTATUS_OK(pkg_api.SelectComponent(ctx.get(), "model_1", mp_opts.get(), &raw_comp_ctx));
  comp_ctx.reset(raw_comp_ctx);

  // nullptr session_options -> metadata-merge (default) path applies the resolved folder option.
  // Session creation loads the external initializers during Initialize; it succeeds only if the
  // relative "weights" was resolved and used to override the model directory.
  OrtSession* raw_session = nullptr;
  ASSERT_ORTSTATUS_OK(pkg_api.CreateSession(*ort_env, comp_ctx.get(), /*session_options=*/nullptr, &raw_session));
  ASSERT_NE(raw_session, nullptr);
  Ort::Session session(raw_session);

  // Advanced path: pass the caller's own session options. The variant's resolved folder option is
  // still carried over (the caller did not set it), so external initializers still load.
  OrtSession* raw_session_adv = nullptr;
  ASSERT_ORTSTATUS_OK(pkg_api.CreateSession(*ort_env, comp_ctx.get(), session_options, &raw_session_adv));
  ASSERT_NE(raw_session_adv, nullptr);
  Ort::Session session_adv(raw_session_adv);

  std::filesystem::remove_all(package_root, ec);
}

TEST(ModelPackageTest, VariantSessionOption_RejectsOutputFileOptions) {
  const auto package_root = std::filesystem::temp_directory_path() / "ort_mp_output_file_options";
  const auto& pkg_api = GetModelPackageFns();
  ASSERT_NE(pkg_api.CreateModelPackageContext, nullptr) << "Model package API is not available";

  for (const auto* option_key : {kDebugLayoutTransformation,
                                 kOrtSessionOptionsCollectNodeMemoryStatsToFile,
                                 kOrtSessionOptionsConfigEnableProfiling,
                                 kOrtSessionOptionsConfigOptimizedModelFilePath}) {
    SCOPED_TRACE(option_key);
    std::vector<VariantSpec> variants;
    variants.push_back(VariantSpec{
        "variant_1", "example_ep", "cpu", "", "testdata/mul_1.onnx", std::unordered_map<std::string, std::string>{{option_key, "output_file"}}, {}});
    BuildPackage(package_root, "model_1", variants);

    OrtModelPackageContext* raw_context = nullptr;
    OrtStatus* status = pkg_api.CreateModelPackageContext(package_root.c_str(), &raw_context);
    EXPECT_NE(status, nullptr);
    EXPECT_EQ(raw_context, nullptr);
    if (status != nullptr) {
      EXPECT_THAT(Ort::GetApi().GetErrorMessage(status), ::testing::HasSubstr(option_key));
      Ort::GetApi().ReleaseStatus(status);
    }
  }

  std::error_code ec;
  std::filesystem::remove_all(package_root, ec);
}

TEST(ModelPackageTest, VariantSessionOption_RejectsEmbeddedNulInKey) {
  const auto package_root = std::filesystem::temp_directory_path() / "ort_mp_embedded_nul_session_option";
  std::string embedded_nul_key = kOrtSessionOptionsConfigOptimizedModelFilePath;
  embedded_nul_key.push_back('\0');
  embedded_nul_key.append("suffix");

  std::vector<VariantSpec> variants;
  variants.push_back(VariantSpec{
      "variant_1", "example_ep", "cpu", "", "testdata/mul_1.onnx", std::unordered_map<std::string, std::string>{{std::move(embedded_nul_key), "optimized.onnx"}}, {}});
  BuildPackage(package_root, "model_1", variants);

  const auto& pkg_api = GetModelPackageFns();
  ASSERT_NE(pkg_api.CreateModelPackageContext, nullptr) << "Model package API is not available";

  OrtModelPackageContext* raw_context = nullptr;
  OrtStatus* status = pkg_api.CreateModelPackageContext(package_root.c_str(), &raw_context);
  EXPECT_NE(status, nullptr);
  EXPECT_EQ(raw_context, nullptr);
  if (status != nullptr) {
    EXPECT_THAT(Ort::GetApi().GetErrorMessage(status), ::testing::HasSubstr("embedded NUL"));
    Ort::GetApi().ReleaseStatus(status);
  }

  std::error_code ec;
  std::filesystem::remove_all(package_root, ec);
}

// GetSelectedVariantFolderPath returns the correct path even when the variant
// declares no executor_info (i.e., no `file` descriptor for the variant).
TEST(ModelPackageApiTest, FolderPath_ReturnsCorrectPath_WhenExecutorInfoAbsent) {
  const auto package_root = std::filesystem::temp_directory_path() / "ort_mp_folder_path_no_executor_info";
  std::vector<VariantSpec> variants;
  // No source_model => no executor_info is emitted for this variant.
  VariantSpec only{"variant_1", "example_ep", "cpu", "", {}, {}, {}};
  variants.push_back(only);
  BuildPackage(package_root, "model_1", variants);

  // Drop a model file in the variant directory so the package looks plausible on disk.
  std::error_code ec;
  std::filesystem::copy_file("testdata/mul_1.onnx",
                             package_root / "model_1" / "variant_1" / "mul_1.onnx",
                             std::filesystem::copy_options::overwrite_existing, ec);

  RegisteredEpDeviceUniquePtr example_ep;
  ASSERT_NO_FATAL_FAILURE(Utils::RegisterAndGetExampleEp(*ort_env, Utils::example_ep_info, example_ep));
  Ort::ConstEpDevice plugin_ep_device(example_ep.get());

  Ort::SessionOptions so;
  std::unordered_map<std::string, std::string> ep_options;
  so.AppendExecutionProvider_V2(*ort_env, {plugin_ep_device}, ep_options);

  const auto& pkg_api = GetModelPackageFns();
  ASSERT_NE(pkg_api.CreateModelPackageContext, nullptr) << "Model package API is not available";

  OrtModelPackageOptions* raw_mp_opts = nullptr;
  ASSERT_ORTSTATUS_OK(pkg_api.CreateModelPackageOptionsFromSessionOptions(*ort_env, so, &raw_mp_opts));
  auto options_deleter = [&pkg_api](OrtModelPackageOptions* p) { if (p) pkg_api.ReleaseModelPackageOptions(p); };
  std::unique_ptr<OrtModelPackageOptions, decltype(options_deleter)> mp_opts(raw_mp_opts, options_deleter);

  OrtModelPackageContext* raw_ctx = nullptr;
  ASSERT_ORTSTATUS_OK(pkg_api.CreateModelPackageContext(package_root.c_str(), &raw_ctx));
  auto context_deleter = [&pkg_api](OrtModelPackageContext* p) { if (p) pkg_api.ReleaseModelPackageContext(p); };
  std::unique_ptr<OrtModelPackageContext, decltype(context_deleter)> ctx(raw_ctx, context_deleter);

  OrtModelPackageComponentContext* raw_comp_ctx = nullptr;
  ASSERT_ORTSTATUS_OK(pkg_api.SelectComponent(ctx.get(), "model_1", mp_opts.get(), &raw_comp_ctx));
  auto component_context_deleter = [&pkg_api](OrtModelPackageComponentContext* p) {
    if (p) pkg_api.ReleaseModelPackageComponentContext(p);
  };
  std::unique_ptr<OrtModelPackageComponentContext, decltype(component_context_deleter)> comp_ctx(raw_comp_ctx, component_context_deleter);

  const ORTCHAR_T* selected_folder = nullptr;
  ASSERT_ORTSTATUS_OK(pkg_api.ModelPackageComponent_GetSelectedVariantFolderPath(comp_ctx.get(), &selected_folder));
  ASSERT_NE(selected_folder, nullptr);

  const auto result_path = std::filesystem::path(selected_folder);
  EXPECT_FALSE(result_path.empty());
  EXPECT_EQ(result_path.filename().string(), "variant_1");

  std::filesystem::remove_all(package_root, ec);
}

}  // namespace test
}  // namespace onnxruntime
