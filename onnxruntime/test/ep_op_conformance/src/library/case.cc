// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "ort_ep_op_conformance/case.h"

#include <algorithm>
#include <set>
#include <system_error>
#include <utility>

#include "common/utf8_path.h"
#include "library/comparison.h"
#include "library/json_util.h"
#include "library/onnx_proto.h"
#include "library/tensor_proto.h"

namespace ort_ep_op_conformance {
namespace fs = std::filesystem;

namespace {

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
    return Status::Error("Cannot resolve case directory " + PathToUtf8(root));
  }
  const auto resolved = fs::canonical(root / path, error);
  if (error) {
    return Status::Error("Cannot open " + PathToUtf8(root / path));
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

Result<Tensor> ReadTensorFile(const fs::path& path) {
  auto bytes = ReadFile(path);
  if (!bytes.IsOK()) {
    return bytes.GetStatus();
  }
  onnx::TensorProto proto;
  if (!proto.ParseFromString(bytes.Value())) {
    return Status::Error("Invalid TensorProto: " + PathToUtf8(path));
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

Status ReadDataset(const fs::path& directory, const Json& dataset, const onnx::ModelProto& model, Dataset& data) {
  EP_OP_CONFORMANCE_RETURN_IF_ERROR(CheckFields(dataset, {"inputs", "outputs"}));
  EP_OP_CONFORMANCE_RETURN_IF_ERROR(RequireFields(dataset, {"inputs", "outputs"}));
  for (const char* kind : {"inputs", "outputs"}) {
    auto files = StringArray(*Field(dataset, kind), std::string("Dataset ") + kind);
    if (!files.IsOK()) {
      return files.GetStatus();
    }
    auto& tensors = std::string(kind) == "inputs" ? data.inputs : data.outputs;
    std::set<std::string> names;
    for (const auto& file : files.Value()) {
      auto path = CasePath(directory, file);
      if (!path.IsOK()) {
        return path.GetStatus();
      }
      auto tensor = ReadTensorFile(path.Value());
      if (!tensor.IsOK()) {
        return tensor.GetStatus();
      }
      if (!names.insert(tensor.Value().name).second) {
        return Status::Error("Duplicate tensor name");
      }
      tensors.push_back(std::move(tensor.Value()));
    }
  }

  // Feeds must name graph inputs, and every graph input that is not also an initializer must be fed.
  std::set<std::string> initializers;
  for (const auto& initializer : model.graph().initializer()) {
    initializers.insert(initializer.name());
  }
  std::set<std::string> fed;
  for (const auto& input : data.inputs) {
    fed.insert(input.name);
  }
  std::set<std::string> graph_inputs;
  for (const auto& input : model.graph().input()) {
    graph_inputs.insert(input.name());
    if (!fed.count(input.name()) && !initializers.count(input.name())) {
      return Status::Error("Missing model input: " + input.name());
    }
  }
  for (const auto& name : fed) {
    if (!graph_inputs.count(name)) {
      return Status::Error("Input is not a model input: " + name);
    }
  }

  if (data.outputs.empty() || data.outputs.size() != static_cast<size_t>(model.graph().output_size())) {
    return Status::Error("Every model output must have expected data");
  }
  std::set<std::string> output_names;
  for (const auto& output : data.outputs) {
    output_names.insert(output.name);
  }
  for (const auto& output : model.graph().output()) {
    if (!output_names.count(output.name())) {
      return Status::Error("Missing expected output: " + output.name());
    }
  }
  return Status();
}

}  // namespace

Result<Case> LoadCase(const fs::path& directory) {
  auto text = ReadFile(directory / "case.json");
  if (!text.IsOK()) {
    return text.GetStatus();
  }
  auto parsed = ParseJson(text.Value(), PathToUtf8(directory / "case.json"));
  if (!parsed.IsOK()) {
    return parsed.GetStatus();
  }
  const auto& manifest = parsed.Value();
  const std::set<std::string> fields{"schema_version", "id", "model", "required_nodes", "datasets", "comparison",
                                     "source"};
  EP_OP_CONFORMANCE_RETURN_IF_ERROR(CheckFields(manifest, fields));
  EP_OP_CONFORMANCE_RETURN_IF_ERROR(RequireFields(manifest, fields));

  const auto& version = *Field(manifest, "schema_version");
  const auto& id = *Field(manifest, "id");
  if (!version.is_number_integer() || version.get<int64_t>() != 1 || !id.is_string() ||
      id.get_ref<const std::string&>().empty()) {
    return Status::Error("Unsupported case version or empty ID");
  }

  Case result;
  result.id = id.get<std::string>();
  result.source = *Field(manifest, "source");
  if (!result.source.is_object() || result.source.empty()) {
    return Status::Error("Case must retain source provenance");
  }

  auto nodes = StringArray(*Field(manifest, "required_nodes"), "Required nodes");
  if (!nodes.IsOK()) {
    return nodes.GetStatus();
  }
  if (nodes.Value().empty()) {
    return Status::Error("Required nodes cannot be empty");
  }
  std::set<std::string> required;
  for (const auto& node : nodes.Value()) {
    if (node.empty() || !required.insert(node).second) {
      return Status::Error("Invalid required node identity");
    }
  }
  result.required_nodes = std::move(nodes.Value());

  auto model_path = CasePath(directory, *Field(manifest, "model"));
  if (!model_path.IsOK()) {
    return model_path.GetStatus();
  }
  auto model_bytes = ReadFile(model_path.Value());
  if (!model_bytes.IsOK()) {
    return model_bytes.GetStatus();
  }
  result.model = std::move(model_bytes.Value());
  onnx::ModelProto model;
  if (!model.ParseFromString(result.model) || !model.has_graph()) {
    return Status::Error("Invalid ONNX model");
  }
  auto model_nodes = ValidateModel(model);
  if (!model_nodes.IsOK()) {
    return model_nodes.GetStatus();
  }
  for (const auto& node : required) {
    if (!model_nodes.Value().count(node)) {
      return Status::Error("Required node absent from model: " + node);
    }
  }

  const auto& comparison = *Field(manifest, "comparison");
  if (!comparison.is_object()) {
    return Status::Error("Comparison must map output names to policies");
  }
  for (const auto& [name, policy] : comparison.items()) {
    auto parsed_policy = ReadComparison(policy);
    if (!parsed_policy.IsOK()) {
      return parsed_policy.GetStatus();
    }
    result.comparison.emplace(name, parsed_policy.Value());
  }

  const auto& datasets = *Field(manifest, "datasets");
  if (!datasets.is_array() || datasets.empty()) {
    return Status::Error("Case has no datasets");
  }
  for (const auto& dataset : datasets) {
    Dataset data;
    EP_OP_CONFORMANCE_RETURN_IF_ERROR(ReadDataset(directory, dataset, model, data));
    if (result.comparison.size() != data.outputs.size()) {
      return Status::Error("Unexpected comparison entry");
    }
    for (const auto& output : data.outputs) {
      if (!result.comparison.count(output.name)) {
        return Status::Error("Missing comparison policy for output: " + output.name);
      }
    }
    result.datasets.push_back(std::move(data));
  }
  return result;
}

Result<std::vector<Case>> LoadCases(const fs::path& root) {
  // Any filesystem error fails discovery, so that an unreadable case is never silently left out of a run.
  std::error_code error;
  const auto unreadable = [](const fs::path& path) { return Status::Error("Cannot read case directory " + PathToUtf8(path)); };
  std::vector<fs::path> directories;
  const bool single_case = fs::exists(root / "case.json", error);
  if (error) {
    return unreadable(root);
  }
  if (single_case) {
    directories.push_back(root);
  } else {
    fs::directory_iterator entries(root, error);
    if (error) {
      return unreadable(root);
    }
    while (entries != fs::directory_iterator()) {
      const auto path = entries->path();
      const bool is_directory = entries->is_directory(error);
      if (error) {
        return unreadable(path);
      }
      if (is_directory) {
        const bool has_manifest = fs::exists(path / "case.json", error);
        if (error) {
          return unreadable(path);
        }
        // A case directory without its manifest is an incomplete copy, not something to skip.
        if (!has_manifest) {
          return Status::Error("Case directory has no case.json: " + PathToUtf8(path));
        }
        directories.push_back(path);
      }
      entries.increment(error);
      if (error) {
        return unreadable(root);
      }
    }
  }
  std::sort(directories.begin(), directories.end());
  if (directories.empty()) {
    return Status::Error("No cases selected");
  }

  std::vector<Case> cases;
  std::set<std::string> ids;
  for (const auto& directory : directories) {
    auto loaded = LoadCase(directory);
    if (!loaded.IsOK()) {
      return loaded.GetStatus();
    }
    if (!ids.insert(loaded.Value().id).second) {
      return Status::Error("Duplicate case ID");
    }
    cases.push_back(std::move(loaded.Value()));
  }
  return cases;
}

}  // namespace ort_ep_op_conformance
