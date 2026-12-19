// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if !defined(ORT_MINIMAL_BUILD)

#include "test/unittest_util/base_tester.h"

#if defined(ORT_NO_EXCEPTIONS)

namespace onnxruntime::test {

std::string BaseTester::CreateEpOpConformanceDefinition(const Model&, const std::unordered_map<std::string, OrtValue>&) {
  ORT_THROW("EP op conformance export requires C++ exceptions");
}

void BaseTester::WriteEpOpConformanceDefinition(const std::string&) const {
  ORT_THROW("EP op conformance export requires C++ exceptions");
}

}  // namespace onnxruntime::test

#else

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <ios>
#include <iostream>
#include <limits>
#include <locale>
#include <map>
#include <optional>
#include <regex>
#include <set>
#include <sstream>

#include "gtest/gtest.h"
#include "nlohmann/json.hpp"

namespace onnxruntime::test {
namespace {

// Authoring JSON keeps values inline for review; larger tensors need a reference format first.
constexpr int64_t kMaxInlineElements = 1024;

std::string Quote(const std::string& text) { return nlohmann::json(text).dump(); }

uint32_t Bits(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

// Numbers are formatted and parsed in the classic locale, so that a locale with a comma decimal separator cannot
// corrupt the JSON.
std::string FormatDouble(double value, std::ios_base::fmtflags notation, int precision) {
  std::ostringstream stream;
  stream.imbue(std::locale::classic());
  stream.setf(notation, std::ios_base::floatfield);
  stream.precision(precision);
  stream << value;
  return stream.str();
}

double ParseDouble(const std::string& text) {
  std::istringstream stream(text);
  stream.imbue(std::locale::classic());
  double value = 0;
  stream >> value;
  return value;
}

// Formats like std::to_chars's shortest form (not available for floating point on older Apple platforms): the fewest
// significant digits that recover the value, in fixed notation unless scientific is shorter. The generator parses
// numbers as doubles, rejects values beyond the float32 range, and converts them to float32, so digits are checked
// through that path. The shortest text for FLT_MAX, for example, exceeds it as a double, so one more digit is used.
std::string FormatFloat(float value) {
  ORT_ENFORCE(std::isfinite(value), "EP op conformance export does not support NaN or infinity values");
  if (value == 0.0f) {
    return std::signbit(value) ? "-0.0" : "0.0";
  }
  const double number = value;
  std::string scientific;
  bool recovered = false;
  for (int digits = 1; digits <= 17 && !recovered; ++digits) {
    scientific = FormatDouble(number, std::ios_base::scientific, digits - 1);
    const double parsed = ParseDouble(scientific);
    recovered = std::abs(parsed) <= std::numeric_limits<float>::max() && Bits(static_cast<float>(parsed)) == Bits(value);
  }
  ORT_ENFORCE(recovered, "EP op conformance export failed to format a float32 value");
  const auto exponent_position = scientific.find('e');
  const int digits = static_cast<int>(std::count_if(scientific.begin(), scientific.begin() + exponent_position,
                                                    [](char c) { return c >= '0' && c <= '9'; }));
  const int exponent = std::atoi(scientific.c_str() + exponent_position + 1);
  const std::string fixed = FormatDouble(number, std::ios_base::fixed, std::max(0, digits - 1 - exponent));
  return fixed.size() <= scientific.size() ? fixed : scientific;
}

template <typename Container, typename Format>
std::string JoinArray(const Container& values, Format format) {
  std::string text = "[";
  for (const auto& value : values) {
    text += (text.size() == 1 ? "" : ", ") + format(value);
  }
  return text + "]";
}

std::string FormatTensor(const std::string& name, const OrtValue& value, bool initializer) {
  ORT_ENFORCE(!name.empty() && value.IsAllocated() && value.IsTensor(),
              "EP op conformance export requires named, allocated tensors");
  const auto& tensor = value.Get<Tensor>();
  ORT_ENFORCE(tensor.IsDataType<float>() && tensor.Location().device.Type() == OrtDevice::CPU,
              "EP op conformance export requires CPU-authored float32 tensors");
  const auto count = tensor.Shape().Size();
  ORT_ENFORCE(count <= kMaxInlineElements, "EP op conformance export supports at most ", kMaxInlineElements,
              " elements per tensor; tensor '", name, "' has ", count);
  const auto dims = tensor.Shape().GetDims();
  const gsl::span<const float> values(tensor.Data<float>(), static_cast<size_t>(count));
  std::string text = "{\"name\": " + Quote(name) +
                     ", \"shape\": " + JoinArray(dims, [](int64_t dim) { return std::to_string(dim); }) +
                     ", \"values\": " + JoinArray(values, FormatFloat);
  if (initializer) {
    text += ", \"initializer\": true";
  }
  return text + "}";
}

void CheckDeclaredTensor(const ONNX_NAMESPACE::ValueInfoProto& declared, const OrtValue& value) {
  const auto& type = declared.type();
  ORT_ENFORCE(type.has_tensor_type() && type.tensor_type().elem_type() == ONNX_NAMESPACE::TensorProto::FLOAT &&
                  type.tensor_type().has_shape(),
              "EP op conformance export requires declared float32 tensor shapes for '", declared.name(), "'");
  const auto dims = value.Get<Tensor>().Shape().GetDims();
  const auto& shape = type.tensor_type().shape();
  ORT_ENFORCE(static_cast<size_t>(shape.dim_size()) == dims.size(),
              "EP op conformance export found a declared rank mismatch for '", declared.name(), "'");
  for (int index = 0; index < shape.dim_size(); ++index) {
    ORT_ENFORCE(shape.dim(index).has_dim_value() && shape.dim(index).dim_value() == dims[index],
                "EP op conformance export requires concrete declared dimensions matching the data for '",
                declared.name(), "'; symbolic or unknown dimensions are not supported");
  }
}

void WriteNewFile(const std::filesystem::path& path, const std::string& contents) {
  if (!path.parent_path().empty()) {
    std::filesystem::create_directories(path.parent_path());
  }
  // "x" fails if the file exists, so an existing definition is never overwritten.
#ifdef _WIN32
  FILE* file = nullptr;
  if (_wfopen_s(&file, path.c_str(), L"wbx") != 0) {
    file = nullptr;
  }
#else
  FILE* file = std::fopen(path.c_str(), "wbx");
#endif
  ORT_ENFORCE(file != nullptr, "EP op conformance export could not create '", path.string(),
              "'; it may already exist");
  const bool written = std::fwrite(contents.data(), 1, contents.size(), file) == contents.size();
  const bool closed = std::fclose(file) == 0;
  if (!written || !closed) {
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    ORT_THROW("EP op conformance export failed to write '", path.string(), "'");
  }
}

bool IsTrainingBuild() {
#if defined(ENABLE_TRAINING)
  return true;
#else
  return false;
#endif
}

}  // namespace

std::string BaseTester::CreateEpOpConformanceDefinition(const Model& model,
                                                        const std::unordered_map<std::string, OrtValue>& feeds) {
  ORT_ENFORCE(!IsTrainingBuild(),
              "EP op conformance export requires a non-training build; training builds use looser default tolerances");
  // Matches the generator's case ID rule, including that the operator is not of the form opset<version>.
  static const std::regex kCaseId(
      R"((?:[A-Za-z0-9_-]+\.)+(?!opset[0-9]+\.)[A-Za-z0-9_]+\.opset[1-9][0-9]*\.[A-Za-z0-9_]+)");
  ORT_ENFORCE(std::regex_match(ep_op_conformance_export_id_, kCaseId),
              "EP op conformance export requires a case ID of the form <domain>.<operator>.opset<version>.<variant>");
  ORT_ENFORCE(num_run_calls_ == 1, "EP op conformance export requires exactly one run per dataset");
  ORT_ENFORCE(verify_output_ && !custom_output_verifier_,
              "EP op conformance export requires the standard output verifier");
  ORT_ENFORCE(ctx_.expect_result == ExpectResult::kExpectSuccess && ctx_.expected_failure_string.empty(),
              "EP op conformance export does not support expected failures");
  ORT_ENFORCE(custom_schema_registries_.empty() && custom_session_registries_.empty(),
              "EP op conformance export does not support custom registries");
  ORT_ENFORCE(!custom_session_options_configured_ && !custom_run_options_configured_ &&
                  !custom_resolve_options_configured_ && ctx_.run_options == nullptr,
              "EP op conformance export does not support customized session, run, or resolve options");
  ORT_ENFORCE(!ctx_.resolve_options.override_types && !ctx_.resolve_options.no_proto_sync_required &&
                  ctx_.resolve_options.initializer_names_to_preserve == nullptr,
              "EP op conformance export does not support customized resolve options");
  const auto& options = ctx_.session_options;
  ORT_ENFORCE(options.graph_optimization_level == TransformerLevel::Default,
              "EP op conformance export requires unoptimized simple cases; use Run() without custom session options");
  ORT_ENFORCE(options.execution_mode == ExecutionMode::ORT_SEQUENTIAL &&
                  options.execution_order == ExecutionOrder::DEFAULT && !options.use_deterministic_compute &&
                  !use_determinism_ && !add_prepacked_shared_container_to_sessions_ &&
                  options.config_options.GetConfigOptionsMap().empty() && options.free_dimension_overrides.empty() &&
                  options.initializers_to_share_map.empty() && !options.custom_create_thread_fn &&
                  !options.custom_join_thread_fn && !options.custom_thread_creation_options &&
                  !options.user_logging_function && !options.user_logging_param && !options.custom_op_libs &&
                  !options.enable_profiling && options.optimized_model_filepath.empty() &&
                  !options.ep_selection_policy.enable && !options.has_explicit_ep_context_gen_options &&
                  !options.ep_context_data_read_func && test_allow_released_onnx_opset_only_,
              "EP op conformance export requires baseline session semantics");

  // Allowlist: the model must be exactly what the generator rebuilds from the emitted JSON. Names, doc strings,
  // the IR version, and opset imports for other domains are normalized by the generator and are not compared.
  const auto proto = model.ToProto();
  ORT_ENFORCE(proto.has_graph() && proto.functions_size() == 0 && proto.training_info_size() == 0,
              "EP op conformance export does not support functions or training graphs");
  const auto& graph = proto.graph();
  ORT_ENFORCE(graph.node_size() == 1 && graph.value_info_size() == 0 && graph.sparse_initializer_size() == 0,
              "EP op conformance export supports only a single-node graph");
  const auto& node = graph.node(0);
  const std::string& domain = node.domain();
  int64_t opset = -1;
  int matching_imports = 0;
  for (const auto& import : proto.opset_import()) {
    if (import.domain() == domain) {
      opset = import.version();
      ++matching_imports;
    }
  }
  ORT_ENFORCE(matching_imports == 1 && opset > 0,
              "EP op conformance export requires exactly one opset import for the node domain");
  const std::string id_prefix = (domain.empty() ? std::string("ai.onnx") : domain) + "." + node.op_type() + ".opset" +
                                std::to_string(opset) + ".";
  ORT_ENFORCE(ep_op_conformance_export_id_.rfind(id_prefix, 0) == 0, "EP op conformance export requires the case ID '",
              ep_op_conformance_export_id_, "' to start with '", id_prefix, "'");
  // Exported attributes are exactly those the test authored. Graph resolution also fills in schema defaults, which
  // the generated model receives as well; any other attribute is unrepresentable.
  std::map<std::string, ONNX_NAMESPACE::AttributeProto> authored;
  for (const auto& attribute : AuthoredAttributes()) {
    ORT_ENFORCE(authored.emplace(attribute.name(), attribute).second,
                "EP op conformance export found attribute '", attribute.name(), "' set more than once");
  }
  const auto* schema = ONNX_NAMESPACE::OpSchemaRegistry::Schema(node.op_type(), static_cast<int>(opset), domain);
  size_t authored_in_node = 0;
  for (const auto& attribute : node.attribute()) {
    const auto authored_entry = authored.find(attribute.name());
    if (authored_entry != authored.end()) {
      ORT_ENFORCE(authored_entry->second.SerializeAsString() == attribute.SerializeAsString(),
                  "EP op conformance export found attribute '", attribute.name(),
                  "' changed from its authored value");
      ++authored_in_node;
      continue;
    }
    bool is_default = false;
    if (schema != nullptr) {
      const auto entry = schema->attributes().find(attribute.name());
      is_default = entry != schema->attributes().end() && entry->second.default_value.has_type() &&
                   entry->second.default_value.SerializeAsString() == attribute.SerializeAsString();
    }
    ORT_ENFORCE(is_default, "EP op conformance export found attribute '", attribute.name(),
                "' that the test did not author and that differs from the schema default");
  }
  ORT_ENFORCE(authored_in_node == authored.size(),
              "EP op conformance export requires every authored attribute on the exported node");
  std::string attributes;
  for (const auto& [name, attribute] : authored) {
    std::string typed;
    if (attribute.type() == ONNX_NAMESPACE::AttributeProto::INT) {
      typed = "{\"type\": \"int\", \"value\": " + std::to_string(attribute.i()) + "}";
    } else if (attribute.type() == ONNX_NAMESPACE::AttributeProto::INTS) {
      typed = "{\"type\": \"ints\", \"value\": " +
              JoinArray(attribute.ints(), [](int64_t value) { return std::to_string(value); }) + "}";
    } else {
      ORT_THROW("EP op conformance export supports only int and ints attributes; '", name, "' has type ",
                ONNX_NAMESPACE::AttributeProto::AttributeType_Name(attribute.type()));
    }
    attributes += std::string(attributes.empty() ? "" : ", ") + Quote(name) + ": " + typed;
  }

  std::set<size_t> initializer_indexes(initializer_indexes_.begin(), initializer_indexes_.end());
  ORT_ENFORCE(static_cast<size_t>(node.input_size()) == input_data_.size(),
              "EP op conformance export requires node inputs to match the authored inputs");
  std::vector<std::string> feed_names;
  std::set<std::string> initializer_names;
  for (size_t index = 0; index < input_data_.size(); ++index) {
    const auto& name = input_data_[index].def.Name();
    ORT_ENFORCE(input_data_[index].def.Exists() && !name.empty() && node.input(static_cast<int>(index)) == name,
                "EP op conformance export requires node inputs to match the authored inputs in order; "
                "missing optional inputs are not supported");
    if (initializer_indexes.contains(index)) {
      initializer_names.insert(name);
    } else {
      feed_names.push_back(name);
    }
  }
  std::set<std::string> graph_initializers;
  for (const auto& initializer : graph.initializer()) {
    ORT_ENFORCE(initializer.data_type() == ONNX_NAMESPACE::TensorProto::FLOAT,
                "EP op conformance export requires float32 initializers");
    graph_initializers.insert(initializer.name());
  }
  ORT_ENFORCE(graph_initializers == initializer_names && graph.initializer_size() == static_cast<int>(
                                                                                         initializer_names.size()),
              "EP op conformance export requires initializers to be exactly the authored initializer inputs");
  ORT_ENFORCE(static_cast<size_t>(graph.input_size()) == feed_names.size() && feeds.size() == feed_names.size(),
              "EP op conformance export requires graph inputs to be exactly the authored non-initializer inputs");
  for (size_t index = 0; index < feed_names.size(); ++index) {
    const auto& declared = graph.input(static_cast<int>(index));
    ORT_ENFORCE(declared.name() == feed_names[index] && feeds.contains(feed_names[index]),
                "EP op conformance export requires graph inputs in authored order; initializers must not be inputs");
  }
  for (const auto& input : input_data_) {
    if (!initializer_names.contains(input.def.Name())) {
      for (const auto& declared : graph.input()) {
        if (declared.name() == input.def.Name()) {
          CheckDeclaredTensor(declared, input.data);
        }
      }
    }
  }

  ORT_ENFORCE(!output_data_.empty() && static_cast<size_t>(node.output_size()) == output_data_.size() &&
                  static_cast<size_t>(graph.output_size()) == output_data_.size(),
              "EP op conformance export requires authored expected data for every node and graph output");
  // Only tolerances the test set explicitly are written; the generator applies the same float32 inference defaults
  // that OpTester uses for unset ones.
  std::optional<std::pair<std::optional<float>, std::optional<float> > > tolerance;
  for (size_t index = 0; index < output_data_.size(); ++index) {
    const auto& output = output_data_[index];
    const auto& name = output.def.Name();
    ORT_ENFORCE(output.def.Exists() && !name.empty() && node.output(static_cast<int>(index)) == name &&
                    graph.output(static_cast<int>(index)).name() == name,
                "EP op conformance export requires node and graph outputs to match the authored outputs in order");
    ORT_ENFORCE(!output.validation_params.sort_output, "EP op conformance export does not support sorted outputs");
    CheckDeclaredTensor(graph.output(static_cast<int>(index)), output.data);
    const std::pair<std::optional<float>, std::optional<float> > policy{output.validation_params.absolute_error,
                                                                        output.validation_params.relative_error};
    for (const auto& value : {policy.first, policy.second}) {
      ORT_ENFORCE(!value || (std::isfinite(*value) && *value >= 0),
                  "EP op conformance export requires finite nonnegative tolerances");
    }
    ORT_ENFORCE(!tolerance || *tolerance == policy,
                "EP op conformance export does not support different tolerances per output yet");
    tolerance = policy;
  }
  std::string comparison;
  if (tolerance->first) {
    comparison = "\"atol\": " + FormatFloat(*tolerance->first);
  }
  if (tolerance->second) {
    comparison += std::string(comparison.empty() ? "" : ", ") + "\"rtol\": " + FormatFloat(*tolerance->second);
  }

  const auto* test_info = ::testing::UnitTest::GetInstance()->current_test_info();
  ORT_ENFORCE(test_info != nullptr, "EP op conformance export requires Google Test provenance");

  std::string inputs;
  for (size_t index = 0; index < input_data_.size(); ++index) {
    inputs += std::string(index == 0 ? "" : ",\n") + "        " +
              FormatTensor(input_data_[index].def.Name(), input_data_[index].data, initializer_indexes.contains(index));
  }
  std::string outputs;
  for (size_t index = 0; index < output_data_.size(); ++index) {
    outputs += std::string(index == 0 ? "" : ",\n") + "        " +
               FormatTensor(output_data_[index].def.Name(), output_data_[index].data, false);
  }
  std::string document = "{\n  \"cases\": [\n    {\n      \"id\": " + Quote(ep_op_conformance_export_id_) + ",\n";
  if (!domain.empty()) {
    document += "      \"domain\": " + Quote(domain) + ",\n";
  }
  document += "      \"operator\": " + Quote(node.op_type()) + ",\n" +
              "      \"opset\": " + std::to_string(opset) + ",\n";
  if (!attributes.empty()) {
    document += "      \"attributes\": {" + attributes + "},\n";
  }
  document += "      \"inputs\": [\n" + inputs + "\n      ],\n" +
              "      \"outputs\": [\n" + outputs + "\n      ],\n";
  if (!comparison.empty()) {
    document += "      \"comparison\": {" + comparison + "},\n";
  }
  document += "      \"migrated_from\": {\"suite\": " + Quote(test_info->test_suite_name()) +
              ", \"test\": " + Quote(test_info->name()) + "}\n    }\n  ]\n}\n";

  // Applicability belongs in EP profiles, so provider restrictions are reported for the migration audit.
  std::vector<std::string> excluded(ctx_.excluded_provider_types.begin(), ctx_.excluded_provider_types.end());
  std::sort(excluded.begin(), excluded.end());
  if (!excluded.empty()) {
    std::cerr << "EP op conformance export: " << ep_op_conformance_export_id_ << " excludes providers:";
    for (const auto& provider : excluded) std::cerr << ' ' << provider;
    std::cerr << '\n';
  }
  if (ctx_.run_with_specified_eps) {
    std::cerr << "EP op conformance export: " << ep_op_conformance_export_id_ << " runs only on providers:";
    // An entry can be null when a provider is unavailable in this build; the run reports that.
    for (const auto& provider : ctx_.execution_providers) std::cerr << ' ' << (provider ? provider->Type() : "(unavailable)");
    std::cerr << '\n';
  }

  return document;
}

void BaseTester::WriteEpOpConformanceDefinition(const std::string& definition) const {
  WriteNewFile(ep_op_conformance_export_path_, definition);
}

}  // namespace onnxruntime::test

#endif

#endif
