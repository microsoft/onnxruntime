// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "ort_ep_op_conformance/case.h"

#include <algorithm>
#include <iterator>
#include <map>
#include <set>
#include <string_view>
#include <system_error>
#include <utility>

#include "common/utf8_path.h"
#include "library/case_id.h"
#include "library/comparison.h"
#include "library/json_util.h"
#include "library/onnx_proto.h"
#include "library/tensor_proto.h"

namespace ort_ep_op_conformance {
namespace fs = std::filesystem;

namespace {

constexpr const char* kCaseManifestName = "case.json";
constexpr const char* kCasesManifestName = "cases.json";

Result<fs::path> CasePath(const fs::path& root, const Json& value) {
  if (!value.is_string()) {
    return Status::Error("Case paths must be strings");
  }
  const auto& relative = value.get_ref<const std::string&>();
  const auto path = PathFromUtf8(relative);
  if (relative.empty() || path.is_absolute() || path.has_root_name()) {
    return Status::Error("Case paths must be relative");
  }
  for (const auto& component : path) {
    if (component == "..") {
      return Status::Error("Case paths cannot escape case directory");
    }
  }

  std::error_code error;
  const auto base = fs::canonical(root, error);
  if (error) {
    return Status::Error("Cannot resolve the case directory");
  }
  const auto resolved = fs::canonical(root / path, error);
  if (error) {
    return Status::Error("Cannot open " + relative);
  }
  auto base_part = base.begin();
  auto resolved_part = resolved.begin();
  for (; base_part != base.end(); ++base_part, ++resolved_part) {
    if (resolved_part == resolved.end() || *base_part != *resolved_part) {
      return Status::Error("Case path resolves outside case directory");
    }
  }
  return resolved;
}

Result<std::vector<std::string>> StringArray(const Json& value, const std::string& description) {
  if (!value.is_array()) {
    return Status::Error(description + " must be an array of strings");
  }
  std::vector<std::string> strings;
  for (const auto& item : value) {
    if (!item.is_string()) {
      return Status::Error(description + " must be an array of strings");
    }
    strings.push_back(item.get_ref<const std::string&>());
  }
  return strings;
}

// Reads a file of the case directory, naming it by its case-relative path in errors.
Result<std::string> ReadCaseFile(const fs::path& path, const std::string& name) {
  auto bytes = ReadFile(path);
  if (!bytes.IsOK()) {
    return Status::Error("Cannot read " + name);
  }
  return std::move(bytes.Value());
}

Result<Tensor> ReadTensorFile(const fs::path& path, const std::string& name) {
  auto bytes = ReadCaseFile(path, name);
  if (!bytes.IsOK()) {
    return bytes.GetStatus();
  }
  onnx::TensorProto proto;
  if (!proto.ParseFromString(bytes.Value())) {
    return Status::Error("Invalid TensorProto: " + name);
  }
  return ReadTensor(proto);
}

// Validates the model forms the library supports and returns its node names.
Result<std::set<std::string>> ValidateModel(const onnx::ModelProto& model) {
  if (!model.has_graph() || model.functions_size() || model.training_info_size()) {
    return Status::Error("EP op conformance does not support functions or training graphs");
  }
  const auto& graph = model.graph();
  if (graph.node_size() == 0 || graph.sparse_initializer_size()) {
    return Status::Error("EP op conformance requires a nonempty dense graph");
  }
  for (const auto* values : {&graph.input(), &graph.output(), &graph.value_info()}) {
    for (const auto& value : *values) {
      if (!value.type().has_tensor_type() || value.type().tensor_type().elem_type() != onnx::TensorProto::FLOAT) {
        return Status::Error("EP op conformance requires float32 tensor model values");
      }
    }
  }
  for (const auto& initializer : graph.initializer()) {
    auto tensor = ReadTensor(initializer);
    if (!tensor.IsOK()) {
      return tensor.GetStatus();
    }
  }

  std::set<std::string> names;
  for (const auto& node : graph.node()) {
    if (node.name().empty() || !names.insert(node.name()).second) {
      return Status::Error("EP op conformance requires uniquely named nodes");
    }
    for (const auto& attribute : node.attribute()) {
      if (attribute.has_g() || attribute.graphs_size() || attribute.has_sparse_tensor() ||
          attribute.sparse_tensors_size() || attribute.type() == onnx::AttributeProto::GRAPH ||
          attribute.type() == onnx::AttributeProto::GRAPHS) {
        return Status::Error("EP op conformance does not support nested graphs or sparse attributes");
      }
      if (attribute.has_t()) {
        auto tensor = ReadTensor(attribute.t(), false);
        if (!tensor.IsOK()) {
          return tensor.GetStatus();
        }
      }
      for (const auto& value : attribute.tensors()) {
        auto tensor = ReadTensor(value, false);
        if (!tensor.IsOK()) {
          return tensor.GetStatus();
        }
      }
    }
  }
  return names;
}

// Checks that each tensor's values match its shape, and that tensor names are unique and have no NUL characters.
Status ValidateTensors(const std::vector<Tensor>& tensors) {
  std::set<std::string> names;
  for (const auto& tensor : tensors) {
    // Hosts may pass names to ORT as C strings, which would truncate a name at a NUL.
    if (tensor.name.find('\0') != std::string::npos) {
      return Status::Error("Tensor names cannot contain NUL characters");
    }
    auto count = ElementCount(tensor.shape);
    if (!count.IsOK()) {
      return count.GetStatus();
    }
    if (count.Value() != tensor.values.size()) {
      return Status::Error("Tensor values don't match its shape: " + tensor.name);
    }
    if (!names.insert(tensor.name).second) {
      return Status::Error("Duplicate tensor name: " + tensor.name);
    }
  }
  return Status();
}

// Checks that a dataset feeds the model's inputs and has expected data for its outputs.
Status ValidateDataset(const Dataset& dataset, const onnx::ModelProto& model) {
  EP_OP_CONFORMANCE_RETURN_IF_ERROR(ValidateTensors(dataset.inputs));
  EP_OP_CONFORMANCE_RETURN_IF_ERROR(ValidateTensors(dataset.outputs));

  // Feeds must name graph inputs, and every graph input that is not also an initializer must be fed.
  std::set<std::string> initializers;
  for (const auto& initializer : model.graph().initializer()) {
    initializers.insert(initializer.name());
  }
  std::set<std::string> fed;
  for (const auto& input : dataset.inputs) {
    fed.insert(input.name);
  }
  std::set<std::string> graph_inputs;
  for (const auto& input : model.graph().input()) {
    graph_inputs.insert(input.name());
    if (!fed.contains(input.name()) && !initializers.contains(input.name())) {
      return Status::Error("Missing model input: " + input.name());
    }
  }
  for (const auto& name : fed) {
    if (!graph_inputs.contains(name)) {
      return Status::Error("Input is not a model input: " + name);
    }
  }

  if (dataset.outputs.empty() || dataset.outputs.size() != static_cast<size_t>(model.graph().output_size())) {
    return Status::Error("Every model output must have expected data");
  }
  std::set<std::string> output_names;
  for (const auto& output : dataset.outputs) {
    output_names.insert(output.name);
  }
  for (const auto& output : model.graph().output()) {
    if (!output_names.contains(output.name())) {
      return Status::Error("Missing expected output: " + output.name());
    }
  }
  return Status();
}

Result<Dataset> ReadDataset(const fs::path& directory, const Json& dataset) {
  EP_OP_CONFORMANCE_RETURN_IF_ERROR(CheckFields(dataset, {"inputs", "outputs"}));
  EP_OP_CONFORMANCE_RETURN_IF_ERROR(RequireFields(dataset, {"inputs", "outputs"}));
  Dataset result;
  for (const char* kind : {"inputs", "outputs"}) {
    auto files = StringArray(*Field(dataset, kind), std::string("Dataset ") + kind);
    if (!files.IsOK()) {
      return files.GetStatus();
    }
    auto& tensors = std::string(kind) == "inputs" ? result.inputs : result.outputs;
    for (const auto& file : files.Value()) {
      auto path = CasePath(directory, file);
      if (!path.IsOK()) {
        return path.GetStatus();
      }
      auto tensor = ReadTensorFile(path.Value(), file);
      if (!tensor.IsOK()) {
        return tensor.GetStatus();
      }
      tensors.push_back(std::move(tensor.Value()));
    }
  }
  return result;
}

// Reads the cases manifest, cases.json, of a cases directory, and returns the case IDs it lists.
Result<std::set<std::string>> ReadCasesManifest(const fs::path& cases_directory) {
  auto text = ReadFile(cases_directory / kCasesManifestName);
  if (!text.IsOK()) {
    return Status::Error(std::string("Cannot read ") + kCasesManifestName);
  }
  auto parsed = ParseJson(text.Value(), kCasesManifestName);
  if (!parsed.IsOK()) {
    return parsed.GetStatus();
  }
  const auto& manifest = parsed.Value();
  const std::set<std::string> fields{"schema_version", "case_ids"};
  EP_OP_CONFORMANCE_RETURN_IF_ERROR(CheckFields(manifest, fields));
  EP_OP_CONFORMANCE_RETURN_IF_ERROR(RequireFields(manifest, fields));
  const auto& version = *Field(manifest, "schema_version");
  if (!version.is_number_integer() || version.get<int64_t>() != 1) {
    return Status::Error("Unsupported cases manifest version");
  }
  auto case_ids = StringArray(*Field(manifest, "case_ids"), "Case IDs");
  if (!case_ids.IsOK()) {
    return case_ids.GetStatus();
  }
  if (case_ids.Value().empty()) {
    return Status::Error("Cases manifest lists no cases");
  }
  std::set<std::string> ids;
  for (const auto& id : case_ids.Value()) {
    if (!ParseCaseId(id)) {
      return Status::Error("Invalid case ID: " + id);
    }
    if (!ids.insert(id).second) {
      return Status::Error("Duplicate case ID: " + id);
    }
  }
  return ids;
}

// Joins strings with ", ".
std::string Join(const std::vector<std::string>& strings) {
  std::string joined;
  for (const auto& string : strings) {
    joined += (joined.empty() ? "" : ", ") + string;
  }
  return joined;
}

}  // namespace

Result<Case> Case::Create(std::string id, std::string model, std::vector<std::string> required_nodes,
                          std::vector<Dataset> datasets, std::map<std::string, Comparison> comparison, Json source) {
  if (!ParseCaseId(id)) {
    return Status::Error("Invalid case ID: " + id);
  }
  if (!source.is_object() || source.empty()) {
    return Status::Error("Case must retain source provenance");
  }

  if (required_nodes.empty()) {
    return Status::Error("Required nodes cannot be empty");
  }
  std::set<std::string> required;
  for (const auto& node : required_nodes) {
    if (node.empty() || !required.insert(node).second) {
      return Status::Error("Invalid required node identity");
    }
  }

  onnx::ModelProto proto;
  if (!proto.ParseFromString(model) || !proto.has_graph()) {
    return Status::Error("Invalid ONNX model");
  }
  auto model_nodes = ValidateModel(proto);
  if (!model_nodes.IsOK()) {
    return model_nodes.GetStatus();
  }
  for (const auto& node : required) {
    if (!model_nodes.Value().contains(node)) {
      return Status::Error("Required node absent from model: " + node);
    }
  }

  for (const auto& [name, policy] : comparison) {
    static_cast<void>(name);
    EP_OP_CONFORMANCE_RETURN_IF_ERROR(ValidateComparison(policy));
  }

  if (datasets.empty()) {
    return Status::Error("Case has no datasets");
  }
  for (const auto& dataset : datasets) {
    EP_OP_CONFORMANCE_RETURN_IF_ERROR(ValidateDataset(dataset, proto));
    if (comparison.size() != dataset.outputs.size()) {
      return Status::Error("Unexpected comparison entry");
    }
    for (const auto& output : dataset.outputs) {
      if (!comparison.contains(output.name)) {
        return Status::Error("Missing comparison policy for output: " + output.name);
      }
    }
  }

  Case result;
  result.id_ = std::move(id);
  result.model_ = std::move(model);
  result.required_nodes_ = std::move(required_nodes);
  result.datasets_ = std::move(datasets);
  result.comparison_ = std::move(comparison);
  result.source_ = std::move(source);
  return result;
}

Result<Case> LoadCase(const fs::path& directory) {
  auto text = ReadCaseFile(directory / kCaseManifestName, kCaseManifestName);
  if (!text.IsOK()) {
    return text.GetStatus();
  }
  auto parsed = ParseJson(text.Value(), kCaseManifestName);
  if (!parsed.IsOK()) {
    return parsed.GetStatus();
  }
  const auto& manifest = parsed.Value();
  const std::set<std::string> fields{"schema_version", "id", "model", "required_nodes", "datasets", "comparison",
                                     "source"};
  EP_OP_CONFORMANCE_RETURN_IF_ERROR(CheckFields(manifest, fields));
  EP_OP_CONFORMANCE_RETURN_IF_ERROR(RequireFields(manifest, fields));

  const auto& version = *Field(manifest, "schema_version");
  if (!version.is_number_integer() || version.get<int64_t>() != 1) {
    return Status::Error("Unsupported case version");
  }
  const auto& id = *Field(manifest, "id");
  if (!id.is_string()) {
    return Status::Error("Case ID must be a string");
  }

  auto nodes = StringArray(*Field(manifest, "required_nodes"), "Required nodes");
  if (!nodes.IsOK()) {
    return nodes.GetStatus();
  }

  const auto& model_name = *Field(manifest, "model");
  auto model_path = CasePath(directory, model_name);
  if (!model_path.IsOK()) {
    return model_path.GetStatus();
  }
  auto model = ReadCaseFile(model_path.Value(), model_name.get<std::string>());
  if (!model.IsOK()) {
    return model.GetStatus();
  }

  const auto& comparison_json = *Field(manifest, "comparison");
  if (!comparison_json.is_object()) {
    return Status::Error("Comparison must map output names to policies");
  }
  std::map<std::string, Comparison> comparison;
  for (const auto& [name, policy] : comparison_json.items()) {
    auto parsed_policy = ReadComparison(policy);
    if (!parsed_policy.IsOK()) {
      return parsed_policy.GetStatus();
    }
    comparison.emplace(name, parsed_policy.Value());
  }

  const auto& datasets_json = *Field(manifest, "datasets");
  if (!datasets_json.is_array()) {
    return Status::Error("Datasets must be an array");
  }
  std::vector<Dataset> datasets;
  for (const auto& dataset : datasets_json) {
    auto data = ReadDataset(directory, dataset);
    if (!data.IsOK()) {
      return data.GetStatus();
    }
    datasets.push_back(std::move(data.Value()));
  }

  return Case::Create(id.get<std::string>(), std::move(model.Value()), std::move(nodes.Value()), std::move(datasets),
                      std::move(comparison), *Field(manifest, "source"));
}

Result<std::vector<Case>> LoadCases(const fs::path& root) {
  // Any filesystem error fails discovery, so that an unreadable case is never silently left out of a run.
  std::error_code error;
  const auto unreadable = [](std::string_view kind, const fs::path& path) {
    return Status::Error("Cannot read " + std::string(kind) + " " + PathToUtf8(path));
  };
  const bool is_case_directory = fs::exists(root / kCaseManifestName, error);
  if (error) {
    return unreadable("directory", root);
  }
  const auto manifest_path = root / kCasesManifestName;
  const bool is_cases_directory = fs::exists(manifest_path, error);
  if (error) {
    return unreadable("directory", root);
  }
  if (is_case_directory && is_cases_directory) {
    return Status::Error(std::string("Directory has both ") + kCaseManifestName + " and " + kCasesManifestName + ": " +
                         PathToUtf8(root));
  }
  if (!is_case_directory && !is_cases_directory) {
    return Status::Error(std::string("Neither ") + kCaseManifestName + " nor " + kCasesManifestName + " found in " +
                         PathToUtf8(root));
  }

  std::vector<fs::path> directories;
  std::set<std::string> expected_ids;
  if (is_case_directory) {
    directories.push_back(root);
  } else {
    auto manifest_ids = ReadCasesManifest(root);
    if (!manifest_ids.IsOK()) {
      return Status::Error(PathToUtf8(manifest_path) + ": " + manifest_ids.GetStatus().Message());
    }
    expected_ids = std::move(manifest_ids.Value());
    fs::directory_iterator entries(root, error);
    if (error) {
      return unreadable("cases directory", root);
    }
    while (entries != fs::directory_iterator()) {
      const auto path = entries->path();
      const bool is_directory = entries->is_directory(error);
      if (error) {
        return unreadable("directory entry", path);
      }
      if (is_directory) {
        const bool has_manifest = fs::exists(path / kCaseManifestName, error);
        if (error) {
          return unreadable("case directory", path);
        }
        // A case directory without its manifest is an incomplete copy, not something to skip.
        if (!has_manifest) {
          return Status::Error(std::string("Case directory has no ") + kCaseManifestName + ": " + PathToUtf8(path));
        }
        directories.push_back(path);
      }
      entries.increment(error);
      if (error) {
        return unreadable("cases directory", root);
      }
    }
  }
  std::sort(directories.begin(), directories.end());

  std::vector<Case> cases;
  std::set<std::string> ids;
  for (const auto& directory : directories) {
    auto loaded = LoadCase(directory);
    if (!loaded.IsOK()) {
      return Status::Error(PathToUtf8(directory) + ": " + loaded.GetStatus().Message());
    }
    if (!ids.insert(loaded.Value().Id()).second) {
      return Status::Error(PathToUtf8(directory) + ": Duplicate case ID: " + loaded.Value().Id());
    }
    cases.push_back(std::move(loaded.Value()));
  }

  if (is_cases_directory) {
    std::vector<std::string> missing;
    std::vector<std::string> unexpected;
    std::set_difference(expected_ids.begin(), expected_ids.end(), ids.begin(), ids.end(), std::back_inserter(missing));
    std::set_difference(ids.begin(), ids.end(), expected_ids.begin(), expected_ids.end(),
                        std::back_inserter(unexpected));
    if (!missing.empty() || !unexpected.empty()) {
      std::string message = PathToUtf8(manifest_path) + ": Cases don't match the cases manifest";
      if (!missing.empty()) {
        message += "; missing: " + Join(missing);
      }
      if (!unexpected.empty()) {
        message += "; unexpected: " + Join(unexpected);
      }
      return Status::Error(message);
    }
  }
  return cases;
}

}  // namespace ort_ep_op_conformance
