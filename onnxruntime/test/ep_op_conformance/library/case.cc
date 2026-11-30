// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "case.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <system_error>
#include <utility>

#include "comparison.h"
#include "onnx_proto.h"

namespace onnxruntime::test::ep_op_conformance {
namespace fs = std::filesystem;

namespace {

Result<fs::path> CasePath(const fs::path& root, const Json& value) {
  if (!value.is_string()) {
    return Status::Error("Case paths must be strings");
  }
  const auto& relative = value.get_ref<const std::string&>();
  const fs::path path(relative);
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
    return Status::Error("Cannot resolve case directory " + root.string());
  }
  const auto resolved = fs::canonical(root / path, error);
  if (error) {
    return Status::Error("Cannot open " + (root / path).string());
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

const Json* Field(const Json& object, const char* name) {
  const auto field = object.find(name);
  return field == object.end() ? nullptr : &*field;
}

Status RequireFields(const Json& object, const std::set<std::string>& required) {
  for (const auto& name : required) {
    if (!object.contains(name)) {
      return Status::Error("Missing field: " + name);
    }
  }
  return Status();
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
  if (!bytes.ok()) {
    return bytes.status();
  }
  onnx::TensorProto proto;
  if (!proto.ParseFromString(bytes.value())) {
    return Status::Error("Invalid TensorProto: " + path.string());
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
    if (!tensor.ok()) {
      return tensor.status();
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
        if (!tensor.ok()) {
          return tensor.status();
        }
      }
      for (const auto& value : attribute.tensors()) {
        auto tensor = ReadTensor(value, false);
        if (!tensor.ok()) {
          return tensor.status();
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
    if (!files.ok()) {
      return files.status();
    }
    auto& tensors = std::string(kind) == "inputs" ? data.inputs : data.outputs;
    std::set<std::string> names;
    for (const auto& file : files.value()) {
      auto path = CasePath(directory, file);
      if (!path.ok()) {
        return path.status();
      }
      auto tensor = ReadTensorFile(path.value());
      if (!tensor.ok()) {
        return tensor.status();
      }
      if (!names.insert(tensor.value().name).second) {
        return Status::Error("Duplicate tensor name");
      }
      tensors.push_back(std::move(tensor.value()));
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

Result<std::string> ReadFile(const fs::path& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    return Status::Error("Cannot open " + path.string());
  }
  std::ostringstream contents;
  contents << stream.rdbuf();
  if (stream.bad()) {
    return Status::Error("Cannot read " + path.string());
  }
  return contents.str();
}

Status WriteFile(const fs::path& path, const std::string& bytes) {
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  stream.close();
  if (!stream) {
    return Status::Error("Cannot write " + path.string());
  }
  return Status();
}

Status CheckFields(const Json& object, const std::set<std::string>& allowed) {
  if (!object.is_object()) {
    return Status::Error("Expected JSON object");
  }
  for (const auto& [key, value] : object.items()) {
    static_cast<void>(value);
    if (!allowed.count(key)) {
      return Status::Error("Unsupported field: " + key);
    }
  }
  return Status();
}

Result<Json> ParseJson(const std::string& text, const std::string& description) {
  auto json = Json::parse(text, nullptr, /*allow_exceptions*/ false);
  if (json.is_discarded()) {
    return Status::Error("Invalid JSON: " + description);
  }
  return json;
}

Result<Tensor> ReadTensor(const onnx::TensorProto& proto, bool require_name) {
  if (proto.data_type() != onnx::TensorProto::FLOAT || (require_name && proto.name().empty()) ||
      proto.has_segment() || proto.data_location() == onnx::TensorProto::EXTERNAL || proto.external_data_size() ||
      proto.int32_data_size() || proto.int64_data_size() || proto.uint64_data_size() || proto.double_data_size() ||
      proto.string_data_size()) {
    return Status::Error("EP op conformance requires named, inline, dense float32 TensorProto");
  }

  Tensor tensor{proto.name(), {proto.dims().begin(), proto.dims().end()}, {}};
  size_t count = 1;
  for (const auto dimension : tensor.shape) {
    if (dimension < 0 || (dimension && count > std::numeric_limits<size_t>::max() / static_cast<size_t>(dimension))) {
      return Status::Error("Invalid tensor shape");
    }
    count *= static_cast<size_t>(dimension);
  }
  if (count > std::numeric_limits<size_t>::max() / sizeof(float)) {
    return Status::Error("Tensor too large");
  }

  if (proto.has_raw_data()) {
    if (proto.float_data_size() || proto.raw_data().size() != count * sizeof(float)) {
      return Status::Error("Invalid raw tensor data size");
    }
    const uint16_t endian_check = 1;
    if (*reinterpret_cast<const unsigned char*>(&endian_check) != 1) {
      return Status::Error("EP op conformance raw float data requires a little-endian host");
    }
    tensor.values.resize(count);
    if (count) {
      std::memcpy(tensor.values.data(), proto.raw_data().data(), count * sizeof(float));
    }
  } else {
    if (static_cast<size_t>(proto.float_data_size()) != count) {
      return Status::Error("Invalid tensor element count");
    }
    tensor.values.assign(proto.float_data().begin(), proto.float_data().end());
  }
  return tensor;
}

Result<Comparison> ReadComparison(const Json& policy) {
  EP_OP_CONFORMANCE_RETURN_IF_ERROR(CheckFields(policy, {"atol", "rtol", "nan_equal"}));
  EP_OP_CONFORMANCE_RETURN_IF_ERROR(RequireFields(policy, {"atol", "rtol", "nan_equal"}));
  const auto& atol = *Field(policy, "atol");
  const auto& rtol = *Field(policy, "rtol");
  const auto& nan_equal = *Field(policy, "nan_equal");
  if (!atol.is_number() || !rtol.is_number() || !nan_equal.is_boolean()) {
    return Status::Error("Invalid comparison policy");
  }
  Comparison result{atol.get<double>(), rtol.get<double>(), nan_equal.get<bool>()};
  EP_OP_CONFORMANCE_RETURN_IF_ERROR(ValidateComparison(result));
  return result;
}

Result<Case> LoadCase(const fs::path& directory) {
  auto text = ReadFile(directory / "case.json");
  if (!text.ok()) {
    return text.status();
  }
  auto parsed = ParseJson(text.value(), (directory / "case.json").string());
  if (!parsed.ok()) {
    return parsed.status();
  }
  const auto& manifest = parsed.value();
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
  if (!nodes.ok()) {
    return nodes.status();
  }
  if (nodes.value().empty()) {
    return Status::Error("Required nodes cannot be empty");
  }
  std::set<std::string> required;
  for (const auto& node : nodes.value()) {
    if (node.empty() || !required.insert(node).second) {
      return Status::Error("Invalid required node identity");
    }
  }
  result.required_nodes = std::move(nodes.value());

  auto model_path = CasePath(directory, *Field(manifest, "model"));
  if (!model_path.ok()) {
    return model_path.status();
  }
  auto model_bytes = ReadFile(model_path.value());
  if (!model_bytes.ok()) {
    return model_bytes.status();
  }
  result.model = std::move(model_bytes.value());
  onnx::ModelProto model;
  if (!model.ParseFromString(result.model) || !model.has_graph()) {
    return Status::Error("Invalid ONNX model");
  }
  auto model_nodes = ValidateModel(model);
  if (!model_nodes.ok()) {
    return model_nodes.status();
  }
  for (const auto& node : required) {
    if (!model_nodes.value().count(node)) {
      return Status::Error("Required node absent from model: " + node);
    }
  }

  const auto& comparison = *Field(manifest, "comparison");
  if (!comparison.is_object()) {
    return Status::Error("Comparison must map output names to policies");
  }
  for (const auto& [name, policy] : comparison.items()) {
    auto parsed_policy = ReadComparison(policy);
    if (!parsed_policy.ok()) {
      return parsed_policy.status();
    }
    result.comparison.emplace(name, parsed_policy.value());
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
  std::error_code error;
  std::vector<fs::path> directories;
  if (fs::exists(root / "case.json", error)) {
    directories.push_back(root);
  } else {
    fs::directory_iterator entries(root, error);
    if (error) {
      return Status::Error("Cannot read case directory " + root.string());
    }
    for (; entries != fs::directory_iterator(); entries.increment(error)) {
      if (error) {
        return Status::Error("Cannot read case directory " + root.string());
      }
      if (entries->is_directory(error) && fs::exists(entries->path() / "case.json", error)) {
        directories.push_back(entries->path());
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
    if (!loaded.ok()) {
      return loaded.status();
    }
    if (!ids.insert(loaded.value().id).second) {
      return Status::Error("Duplicate case ID");
    }
    cases.push_back(std::move(loaded.value()));
  }
  return cases;
}

}  // namespace onnxruntime::test::ep_op_conformance
