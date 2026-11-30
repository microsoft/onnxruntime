// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <set>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "status.h"

namespace onnx {
class ModelProto;
class TensorProto;
}  // namespace onnx

namespace onnxruntime::test::ep_op_conformance {

using Json = nlohmann::json;

struct Tensor {
  std::string name;
  std::vector<int64_t> shape;
  // Only float32 is supported so far. To support more element types, change this to a std::variant of typed vectors
  // (for example std::vector<float>, std::vector<int64_t>, std::vector<std::string>) and handle the active
  // alternative where values are loaded, compared, and converted by targets.
  std::vector<float> values;
};

struct Comparison {
  double absolute{1e-5};
  double relative{1e-4};
  bool nan_equal{true};
};

struct Dataset {
  std::vector<Tensor> inputs;
  std::vector<Tensor> outputs;
};

struct Case {
  std::string id;
  std::string model;  // Serialized, validated ONNX ModelProto.
  std::vector<std::string> required_nodes;
  std::vector<Dataset> datasets;
  std::map<std::string, Comparison> comparison;  // Keyed by output name.
  Json source;                                   // Provenance, copied into results.
};

Result<std::string> ReadFile(const std::filesystem::path& path);
Status WriteFile(const std::filesystem::path& path, const std::string& bytes);

// Rejects any field of object that is not in allowed.
Status CheckFields(const Json& object, const std::set<std::string>& allowed);

// Parses JSON text without throwing.
Result<Json> ParseJson(const std::string& text, const std::string& description);

Result<Tensor> ReadTensor(const onnx::TensorProto& proto, bool require_name = true);
Result<Comparison> ReadComparison(const Json& policy);

// Loads one case directory containing case.json.
Result<Case> LoadCase(const std::filesystem::path& directory);

// Loads root as a single case directory, or every case directory directly inside it, sorted by path.
Result<std::vector<Case>> LoadCases(const std::filesystem::path& root);

}  // namespace onnxruntime::test::ep_op_conformance
