// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Public header of the EP op conformance library: cases.
//
// A case is a directory containing test case data. See docs/TEST_CONTRACTS.md in the EP op conformance directory for
// the format.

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

class EpCaseRunner;

// A valid case. Case::Create and LoadCase return a case only after checking that its parts are consistent, so code
// that runs it doesn't check it again.
class Case {
 public:
  // Checks that the parts form a valid case, and combines them:
  // - model is a serialized ONNX ModelProto in a form the library supports.
  // - required_nodes names the nodes of model that must be assigned to the EP under test.
  // - Each dataset feeds every model input that isn't an initializer, and has an expected tensor for every model
  //   output.
  // - comparison has a policy for every model output, keyed by output name.
  // - source is the case's provenance, which results include.
  static Result<Case> Create(std::string id, std::string model, std::vector<std::string> required_nodes,
                             std::vector<Dataset> datasets, std::map<std::string, Comparison> comparison, Json source);

  const std::string& Id() const { return id_; }

  // The serialized ONNX ModelProto.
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

// Loads one case directory.
Result<Case> LoadCase(const std::filesystem::path& directory);

// Loads root as a single case directory, or every case directory directly inside it, sorted by path. Fails if no case
// is found, a case is invalid, or two cases share an ID; an error names the case directory.
Result<std::vector<Case>> LoadCases(const std::filesystem::path& root);

}  // namespace ort_ep_op_conformance
