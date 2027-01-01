// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Public header of the EP op conformance library: test cases, and loading them from case directories.
//
// See docs/TEST_CONTRACTS.md in the EP op conformance directory for the case directory format.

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

// A named tensor: its name, shape, and element values.
struct Tensor {
  std::string name;
  std::vector<int64_t> shape;
  // To support more element types, this could become a std::variant of typed vectors (for example std::vector<float>,
  // std::vector<int64_t>, and std::vector<std::string>), handled where values are loaded, compared, and converted by
  // hosts.
  std::vector<float> values;
};

// How to compare an output with its expected values: an element matches if
// |expected - actual| <= absolute + relative * |expected|.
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

class EpCaseRunner;

// A test case: an ONNX model, the nodes that the EP under test must run, and datasets of inputs with the outputs
// expected for them. Get one from LoadCase or Case::Create; a Case is always valid.
class Case {
 public:
  // Creates a case from its parts, or returns an error if they don't form a valid case.
  //   id: the case's stable identifier, a case ID as defined in docs/TEST_CONTRACTS.md.
  //   model: a serialized ONNX ModelProto.
  //   required_nodes: the names of the model's nodes that must be assigned to the EP under test.
  //   datasets: the inputs to run the model with, and the outputs expected for them.
  //   comparison: how to compare each model output, keyed by output name.
  //   source: the case's provenance, which results include.
  static Result<Case> Create(std::string id, std::string model, std::vector<std::string> required_nodes,
                             std::vector<Dataset> datasets, std::map<std::string, Comparison> comparison, Json source);

  // The case's stable identifier.
  const std::string& Id() const { return id_; }

  // The case's model, a serialized ONNX ModelProto.
  const std::string& Model() const { return model_; }

 private:
  friend class EpCaseRunner;

  Case() = default;

  std::string id_;
  std::string model_;
  std::vector<std::string> required_nodes_;
  std::vector<Dataset> datasets_;
  std::map<std::string, Comparison> comparison_;
  Json source_;
};

// Loads the case in a case directory.
Result<Case> LoadCase(const std::filesystem::path& directory);

// Loads the cases in root: root itself if it's a case directory, containing case.json, or each case directory directly
// inside it, in path order, if it's a cases directory, containing cases.json. Fails if root is neither or both, a case
// is invalid, two cases share an ID, or the cases of a cases directory don't match the IDs its cases.json lists.
Result<std::vector<Case>> LoadCases(const std::filesystem::path& root);

}  // namespace ort_ep_op_conformance
