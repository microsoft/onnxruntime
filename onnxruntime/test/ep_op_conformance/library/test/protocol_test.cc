// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "protocol.h"

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace onnxruntime::test::ep_op_conformance {
namespace {

struct Behavior {
  Status prepare;
  std::vector<Assignment> assignments{{"node1", "TestEP", "Identity"}};
  std::vector<float> output{1, 2};
  Status run;
};

class FakePreparedCase : public PreparedCase {
 public:
  explicit FakePreparedCase(const Behavior& behavior) : behavior_(behavior) {}

  Result<std::vector<Assignment>> Assignments() const override { return behavior_.assignments; }

  Result<std::vector<Tensor>> Run(const std::vector<Tensor>& inputs,
                                  const std::vector<std::string>& output_names) override {
    if (!behavior_.run.ok()) {
      return behavior_.run;
    }
    EXPECT_EQ(inputs.size(), 1U);
    return std::vector<Tensor>{{output_names.at(0), {2}, behavior_.output}};
  }

 private:
  const Behavior& behavior_;
};

class FakeTarget : public Target {
 public:
  const std::string& EpName() const override { return ep_name_; }

  Result<std::unique_ptr<PreparedCase>> Prepare(const Case&) override {
    if (!behavior.prepare.ok()) {
      return behavior.prepare;
    }
    return std::unique_ptr<PreparedCase>(std::make_unique<FakePreparedCase>(behavior));
  }

  Behavior behavior;

 private:
  std::string ep_name_{"TestEP"};
};

Case MakeCase(std::string id) {
  Case test_case;
  test_case.id = std::move(id);
  test_case.required_nodes = {"node1"};
  test_case.datasets = {{{{"X", {2}, {1, 2}}}, {{"Y", {2}, {1, 2}}}}};
  test_case.comparison = {{"Y", Comparison{0, 0, true}}};
  test_case.source = {{"definition", "test.json"}};
  return test_case;
}

TEST(ProtocolTest, PassRecordsAssignment) {
  FakeTarget target;
  const auto result = RunCase(target, MakeCase("a"), {});
  EXPECT_EQ(result.outcome, Outcome::kPass) << result.reason;
  ASSERT_EQ(result.assignment.size(), 1U);
  EXPECT_EQ(result.assignment[0].ep_name, "TestEP");
}

TEST(ProtocolTest, FailuresReportTheirPhase) {
  const auto run = [](Behavior behavior) {
    FakeTarget target;
    target.behavior = std::move(behavior);
    return RunCase(target, MakeCase("a"), {});
  };

  auto result = run({Status::Error("cannot create session")});
  EXPECT_EQ(result.phase, "session");
  EXPECT_EQ(result.reason, "cannot create session");

  result = run({Status(), {{"node1", "CPUExecutionProvider", "Identity"}}});
  EXPECT_EQ(result.phase, "assignment");
  EXPECT_EQ(result.reason, "Unexpected provider assignment: node1 -> CPUExecutionProvider");

  result = run({Status(), {{"other", "TestEP", "Identity"}}});
  EXPECT_EQ(result.reason, "Missing target assignment for required node: node1");

  result = run({Status(), {{"node1", "TestEP", "Identity"}}, {1, 3}});
  EXPECT_EQ(result.phase, "execution_or_comparison");
  EXPECT_EQ(result.reason, "Output mismatch at element 1");

  result = run({Status(), {{"node1", "TestEP", "Identity"}}, {1, 2}, Status::Error("run failed")});
  EXPECT_EQ(result.phase, "execution_or_comparison");
  EXPECT_EQ(result.reason, "run failed");
  EXPECT_EQ(result.outcome, Outcome::kFail);
}

TEST(ProtocolTest, SkipsAndReportStatus) {
  FakeTarget target;
  const std::vector<Case> cases{MakeCase("a"), MakeCase("b")};
  EXPECT_TRUE(ValidateSkips(cases, {{"a", "reason"}}).ok());
  EXPECT_EQ(ValidateSkips(cases, {{"missing", "reason"}}).message(), "Skip must name a selected case and reason");
  EXPECT_FALSE(ValidateSkips(cases, {{"a", ""}}).ok());

  const auto report = RunCases(target, cases, {{"a", "not implemented"}});
  EXPECT_EQ(report.passed, 1U);
  EXPECT_EQ(report.skipped, 1U);
  EXPECT_TRUE(report.ok());
  EXPECT_FALSE(RunCases(target, cases, {{"a", "x"}, {"b", "y"}}).ok()) << "all skipped is not a pass";

  const auto json = ToJson(report);
  EXPECT_EQ(json.at("schema_version"), 1);
  EXPECT_EQ(json.at("status"), "PASS");
  EXPECT_EQ(json.at("results").at(0).at("status"), "SKIP");
  EXPECT_EQ(json.at("results").at(0).at("reason"), "not implemented");
  EXPECT_EQ(json.at("results").at(1).at("assignment").at(0).at("operator"), "Identity");
  EXPECT_EQ(json.at("results").at(1).at("source").at("definition"), "test.json");
}

}  // namespace
}  // namespace onnxruntime::test::ep_op_conformance
