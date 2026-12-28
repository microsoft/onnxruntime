// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "ort_ep_op_conformance/ep_case_runner.h"

#include <gtest/gtest.h>

#include <string>
#include <utility>
#include <vector>

#include "library/test/test_util.h"

namespace ort_ep_op_conformance {
namespace {

using test::Behavior;
using test::FakeEpCaseRunner;
using test::IdentityDataset;
using test::MakeCase;
using test::TestCaseId;

Skip CaseSkip(std::string id, std::string reason) {
  Skip skip;
  skip.case_id = std::move(id);
  skip.reason = std::move(reason);
  return skip;
}

Skip OperatorSkip(std::string domain, std::string op_type, std::string reason) {
  Skip skip;
  skip.domain = std::move(domain);
  skip.op_type = std::move(op_type);
  skip.reason = std::move(reason);
  return skip;
}

TEST(EpCaseRunnerTest, Pass) {
  FakeEpCaseRunner runner;
  const auto result = runner.Run(MakeCase(TestCaseId("a")));
  EXPECT_EQ(result.outcome, Outcome::kPass) << result.reason;
  EXPECT_TRUE(result.reason.empty());
}

TEST(EpCaseRunnerTest, SessionSettings) {
  FakeEpCaseRunner runner;
  runner.Run(MakeCase(TestCaseId("a")));
  FakeEpCaseRunner cpu_runner({}, "CPUExecutionProvider");
  cpu_runner.Run(MakeCase(TestCaseId("a")));

  ASSERT_EQ(runner.settings.size(), 1U);
  EXPECT_EQ(runner.settings[0].ep_name, "TestEP");
  EXPECT_TRUE(runner.settings[0].disable_graph_optimizations);
  EXPECT_TRUE(runner.settings[0].disable_cpu_fallback);
  EXPECT_TRUE(runner.settings[0].strict_shape_type_inference);
  ASSERT_EQ(cpu_runner.settings.size(), 1U);
  EXPECT_TRUE(cpu_runner.settings[0].disable_graph_optimizations);
  EXPECT_FALSE(cpu_runner.settings[0].disable_cpu_fallback);
}

TEST(EpCaseRunnerTest, FailuresReportTheirPhase) {
  const auto run = [](Behavior behavior) {
    FakeEpCaseRunner runner;
    runner.behavior = std::move(behavior);
    return runner.Run(MakeCase(TestCaseId("a")));
  };

  auto result = run({Status::Error("cannot create session")});
  EXPECT_EQ(result.phase, "session");
  EXPECT_EQ(result.reason, "cannot create session");

  result = run({Status(), {{"node1", "CPUExecutionProvider", "Identity"}}});
  EXPECT_EQ(result.phase, "assignment");
  EXPECT_EQ(result.reason, "Unexpected provider assignment: node1 -> CPUExecutionProvider");

  result = run({Status(),
                {{"node1", "CPUExecutionProvider", "Identity"},
                 {"node2", "TestEP", "Identity"},
                 {"node3", "OtherEP", "Identity"}}});
  EXPECT_EQ(result.reason, "Unexpected provider assignment: node1 -> CPUExecutionProvider, node3 -> OtherEP");

  result = run({Status(), {{"other", "TestEP", "Identity"}}});
  EXPECT_EQ(result.reason, "Missing target assignment for required node: node1");

  result = run({Status(), {{"node1", "TestEP", "Identity"}}, {1, 3}});
  EXPECT_EQ(result.phase, "execution_or_comparison");
  EXPECT_EQ(result.reason, "Output mismatch at element 1");

  result = run({Status(), {{"node1", "TestEP", "Identity"}}, {1, 2}, Status::Error("run failed")});
  EXPECT_EQ(result.phase, "execution_or_comparison");
  EXPECT_EQ(result.reason, "run failed");
  EXPECT_EQ(result.outcome, Outcome::kFail);

  Behavior skip_without_reason;
  skip_without_reason.skip = SkipCase{};
  result = run(std::move(skip_without_reason));
  EXPECT_EQ(result.outcome, Outcome::kFail);
  EXPECT_EQ(result.phase, "session");

  Behavior null_session;
  null_session.null_session = true;
  result = run(std::move(null_session));
  EXPECT_EQ(result.outcome, Outcome::kFail);
  EXPECT_EQ(result.reason, "No session was created");
}

TEST(EpCaseRunnerTest, HostSkipsCase) {
  FakeEpCaseRunner runner;
  runner.behavior.skip = SkipCase{"EP is not available"};
  const std::vector<Case> cases{MakeCase(TestCaseId("a"))};
  const auto report = runner.RunAll(cases);
  ASSERT_EQ(report.results.size(), 1U);
  EXPECT_EQ(report.results[0].outcome, Outcome::kSkip);
  EXPECT_EQ(report.results[0].reason, "EP is not available");
  EXPECT_TRUE(report.results[0].phase.empty());
  EXPECT_EQ(report.skipped, 1U);
  EXPECT_EQ(report.failed, 0U);
}

TEST(EpCaseRunnerTest, EveryDatasetRuns) {
  FakeEpCaseRunner runner;
  EXPECT_EQ(runner.Run(MakeCase(TestCaseId("a"), {IdentityDataset(), IdentityDataset()})).outcome, Outcome::kPass);
  EXPECT_EQ(runner.behavior.inputs.size(), 2U);

  auto mismatched = IdentityDataset();
  mismatched.outputs[0].values = {1, 3};
  const auto result = runner.Run(MakeCase(TestCaseId("a"), {IdentityDataset(), mismatched}));
  EXPECT_EQ(result.outcome, Outcome::kFail);
  EXPECT_EQ(result.reason, "Output mismatch at element 1");
}

TEST(EpCaseRunnerTest, OperatorSkips) {
  const std::vector<Case> cases{MakeCase("ai.onnx.Mul.opset14.scalar"), MakeCase("ai.onnx.Mul.opset13.scalar"),
                                MakeCase("ai.onnx.ml.Mul.opset1.scalar"), MakeCase("ai.onnx.Add.opset14.scalar")};
  FakeEpCaseRunner runner({OperatorSkip("ai.onnx", "Mul", "operator"),
                           CaseSkip("ai.onnx.Mul.opset13.scalar", "case"),
                           OperatorSkip("ai.onnx", "Max", "no cases yet"),
                           CaseSkip("missing", "stale")});
  const auto report = runner.RunAll(cases);
  ASSERT_EQ(report.results.size(), cases.size());
  EXPECT_EQ(report.results[0].reason, "operator");
  EXPECT_EQ(report.results[1].reason, "case") << "a case skip's reason is reported over an operator skip's";
  EXPECT_EQ(report.results[2].outcome, Outcome::kPass) << "the domain is matched exactly";
  EXPECT_EQ(report.results[3].outcome, Outcome::kPass);
  EXPECT_EQ(report.skipped, 2U);
  // Only case skips can be unmatched.
  EXPECT_EQ(report.unmatched_skips, std::vector<std::string>{"missing"});
}

TEST(EpCaseRunnerTest, SkipsAndReportStatus) {
  const std::vector<Case> cases{MakeCase(TestCaseId("a")), MakeCase(TestCaseId("b"))};
  EXPECT_TRUE(FakeEpCaseRunner({CaseSkip(TestCaseId("a"), "reason")}).UnmatchedSkips(cases).empty());
  const FakeEpCaseRunner unmatched_runner(
      {CaseSkip(TestCaseId("z"), "reason"), CaseSkip(TestCaseId("a"), "reason"), CaseSkip(TestCaseId("m"), "reason")});
  EXPECT_EQ(unmatched_runner.UnmatchedSkips(cases), (std::vector<std::string>{TestCaseId("m"), TestCaseId("z")}));

  FakeEpCaseRunner runner({CaseSkip(TestCaseId("a"), "not implemented"), CaseSkip("missing", "stale")});
  const auto report = runner.RunAll(cases);
  EXPECT_EQ(report.passed, 1U);
  EXPECT_EQ(report.skipped, 1U);
  EXPECT_TRUE(report.IsOK()) << "an unmatched skip does not fail the run";
  EXPECT_EQ(report.unmatched_skips, std::vector<std::string>{"missing"});
  EXPECT_EQ(runner.settings.size(), 1U) << "a skipped case creates no session";

  // Skipping every case and selecting no cases are valid; hosts decide what such a run means.
  const auto all_skipped =
      FakeEpCaseRunner({CaseSkip(TestCaseId("a"), "x"), CaseSkip(TestCaseId("b"), "y")}).RunAll(cases);
  EXPECT_EQ(all_skipped.skipped, 2U);
  EXPECT_EQ(all_skipped.passed, 0U);
  EXPECT_TRUE(FakeEpCaseRunner().RunAll({}).results.empty());

  const auto json = ToJson(report);
  EXPECT_EQ(json.at("schema_version"), 1);
  EXPECT_FALSE(json.contains("status"));
  EXPECT_EQ(json.at("unmatched_skips"), Json::array({"missing"}));
  EXPECT_EQ(ToJson(all_skipped).at("unmatched_skips"), Json::array());
  EXPECT_EQ(json.at("results").at(0).at("status"), "SKIP");
  EXPECT_EQ(json.at("results").at(0).at("reason"), "not implemented");
  EXPECT_EQ(json.at("results").at(1).at("status"), "PASS");
  EXPECT_FALSE(json.at("results").at(1).contains("assignment"));
  EXPECT_EQ(json.at("results").at(1).at("source").at("definition"), "test.json");
}

}  // namespace
}  // namespace ort_ep_op_conformance
