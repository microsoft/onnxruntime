// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Helpers for the EP op conformance library's unit tests: a valid case built in memory, and a fake host.

#pragma once

#include <gtest/gtest.h>

#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "library/onnx_proto.h"
#include "ort_ep_op_conformance/case.h"
#include "ort_ep_op_conformance/ep_case_runner.h"

namespace ort_ep_op_conformance::test {

// A model with one node, node1: Y = Identity(X), where X and Y are float32 vectors of two elements.
inline std::string IdentityModel() {
  onnx::ModelProto model;
  model.set_ir_version(10);
  auto* opset = model.add_opset_import();
  opset->set_domain("");
  opset->set_version(14);
  auto& graph = *model.mutable_graph();
  graph.set_name("identity");
  auto& node = *graph.add_node();
  node.set_name("node1");
  node.set_op_type("Identity");
  node.add_input("X");
  node.add_output("Y");
  const auto set_vector = [](onnx::ValueInfoProto& value, const char* name) {
    value.set_name(name);
    auto& tensor = *value.mutable_type()->mutable_tensor_type();
    tensor.set_elem_type(onnx::TensorProto::FLOAT);
    tensor.mutable_shape()->add_dim()->set_dim_value(2);
  };
  set_vector(*graph.add_input(), "X");
  set_vector(*graph.add_output(), "Y");
  return model.SerializeAsString();
}

inline Dataset IdentityDataset(std::vector<float> values = {1, 2}) {
  return {{{"X", {2}, values}}, {{"Y", {2}, values}}};
}

// A valid case ID for a case of IdentityModel with the given variant.
inline std::string TestCaseId(std::string_view variant) { return "ai.onnx.Identity.opset14." + std::string(variant); }

// A valid case of IdentityModel. Fails the test if the case is invalid.
inline Case MakeCase(std::string id, std::vector<Dataset> datasets = {IdentityDataset()},
                     Comparison comparison = {0, 0, true}) {
  auto test_case = Case::Create(std::move(id), IdentityModel(), {"node1"}, std::move(datasets),
                                {{"Y", comparison}}, {{"definition", "test.json"}});
  EXPECT_TRUE(test_case.IsOK()) << test_case.GetStatus().Message();
  return std::move(test_case.Value());
}

// What a FakeEpCaseRunner's sessions do, and what they were given.
struct Behavior {
  Status create{};
  std::vector<Assignment> assignments{{"node1", "TestEP", "Identity"}};
  std::vector<float> output{1, 2};
  Status run{};
  std::optional<SkipCase> skip{};  // Returned by CreateSession instead of a session.
  bool null_session{};
  std::vector<std::vector<Tensor>> inputs{};  // The inputs of each Run call.
};

class FakeCaseSession : public CaseSession {
 public:
  explicit FakeCaseSession(Behavior& behavior) : behavior_(behavior) {}

  Result<std::vector<Assignment>> Assignments() const override { return behavior_.assignments; }

  Result<std::vector<Tensor>> Run(std::span<const Tensor> inputs, std::span<const std::string> output_names) override {
    behavior_.inputs.emplace_back(inputs.begin(), inputs.end());
    if (!behavior_.run.IsOK()) {
      return behavior_.run;
    }
    return std::vector<Tensor>{{output_names[0], {2}, behavior_.output}};
  }

 private:
  Behavior& behavior_;
};

class FakeEpCaseRunner : public EpCaseRunner {
 public:
  explicit FakeEpCaseRunner(Skips skips = {}, std::string ep_name = "TestEP")
      : EpCaseRunner(std::move(ep_name), std::move(skips)) {}

  Behavior behavior;
  std::vector<SessionSettings> settings;

 private:
  Result<SessionOrSkip> CreateSession(const Case&, const SessionSettings& session_settings) override {
    settings.push_back(session_settings);
    if (!behavior.create.IsOK()) {
      return behavior.create;
    }
    if (behavior.skip) {
      return *behavior.skip;
    }
    if (behavior.null_session) {
      return std::unique_ptr<CaseSession>();
    }
    return std::make_unique<FakeCaseSession>(behavior);
  }
};

}  // namespace ort_ep_op_conformance::test
