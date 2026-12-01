// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Public header of the EP op conformance library: the case model and case loading.
//
// A case is a generated directory containing case.json, an ONNX model, and one or more datasets of input and expected
// output tensors. See onnxruntime/test/ep_op_conformance/docs/TEST_CONTRACTS.md in the ONNX Runtime repository for the
// on-disk format.

#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "ort_ep_op_conformance/status.h"

namespace ort_ep_op_conformance {

using Json = nlohmann::json;

struct Tensor {
  std::string name;
  std::vector<int64_t> shape;
  // Only float32 is supported so far. To support more element types, change this to a std::variant of typed vectors
  // (for example std::vector<float>, std::vector<int64_t>, std::vector<std::string>) and handle the active
  // alternative where values are loaded, compared, and converted by hosts.
  std::vector<float> values;
};

// Output tolerances. An element matches if |expected - actual| <= absolute + relative * |expected|.
struct Comparison {
  double absolute{1e-5};
  double relative{1e-4};
  bool nan_equal{true};  // Whether NaN matches NaN.
};

// One model execution: the inputs to feed and the outputs expected for them.
struct Dataset {
  std::vector<Tensor> inputs;
  std::vector<Tensor> outputs;
};

struct Case {
  std::string id;
  std::string model;                        // Serialized, validated ONNX ModelProto.
  std::vector<std::string> required_nodes;  // Nodes that must be assigned to the EP under test.
  std::vector<Dataset> datasets;
  std::map<std::string, Comparison> comparison;  // Keyed by output name.
  Json source;                                   // Provenance, copied into results.
};

// Case ID to the reason the case is skipped on an EP.
using Skips = std::map<std::string, std::string>;

// Loads and validates one case directory.
Result<Case> LoadCase(const std::filesystem::path& directory);

// Loads root as a single case directory, or every case directory directly inside it, sorted by path. Fails if no case
// is found or two cases share an ID.
Result<std::vector<Case>> LoadCases(const std::filesystem::path& root);

}  // namespace ort_ep_op_conformance
