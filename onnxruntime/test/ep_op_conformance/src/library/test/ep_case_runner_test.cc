// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "ort_ep_op_conformance/ep_case_runner.h"

#include <gtest/gtest.h>

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ort_ep_op_conformance {
namespace {

struct Behavior {
  Status create{};
  std::vector<Assignment> assignments{{"node1", "TestEP", "Identity"}};
  std::vector<float> output{1, 2};
  Status run{};
  std::optional<SkipCase> skip{};  // Returned by CreateSession instead of a session.
  bool null_session{};
};

class FakeCaseSession : public CaseSession {
 public:
  explicit FakeCaseSession(const Behavior& behavior) : behavior_(behavior) {}

  Result<std::vector<Assignment>> Assignments() const override { return behavior_.assignments; }

  Result<std::vector<Tensor>> Run(std::span<const Tensor> inputs, std::span<const std::string> output_names) override {
    if (!behavior_.run.IsOK()) {
      return behavior_.run;
    }
    EXPECT_EQ(inputs.size(), 1U);
    return std::vector<Tensor>{{output_names[0], {2}, behavior_.output}};
  }

 private:
  const Behavior& behavior_;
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

Case MakeCase(std::string id) {
  Case test_case;
  test_case.id = std::move(id);
  test_case.required_nodes = {"node1"};
  test_case.datasets = {{{{"X", {2}, {1, 2}}}, {{"Y", {2}, {1, 2}}}}};
  test_case.comparison = {{"Y", Comparison{0, 0, true}}};
  test_case.source = {{"definition", "test.json"}};
  return test_case;
}

TEST(EpCaseRunnerTest, Pass) {
  FakeEpCaseRunner runner;
  const auto result = runner.Run(MakeCase("a"));
  EXPECT_EQ(result.outcome, Outcome::kPass) << result.reason;
  EXPECT_TRUE(result.reason.empty());
}

TEST(EpCaseRunnerTest, SessionSettings) {
  FakeEpCaseRunner runner;
  runner.Run(MakeCase("a"));
  FakeEpCaseRunner cpu_runner({}, "CPUExecutionProvider");
  cpu_runner.Run(MakeCase("a"));

  ASSERT_EQ(runner.settings.size(), 1U);
  EXPECT_EQ(runner.settings[0].ep_name, "TestEP");
  EXPECT_TRUE(runner.settings[0].disable_graph_optimizations);
  EXPECT_TRUE(runner.settings[0].disable_cpu_fallback);
  ASSERT_EQ(cpu_runner.settings.size(), 1U);
  EXPECT_TRUE(cpu_runner.settings[0].disable_graph_optimizations);
  EXPECT_FALSE(cpu_runner.settings[0].disable_cpu_fallback);
}

TEST(EpCaseRunnerTest, FailuresReportTheirPhase) {
  const auto run = [](Behavior behavior) {
    FakeEpCaseRunner runner;
    runner.behavior = std::move(behavior);
    return runner.Run(MakeCase("a"));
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
  const std::vector<Case> cases{MakeCase("a")};
  const auto report = runner.RunAll(cases);
  ASSERT_EQ(report.results.size(), 1U);
  EXPECT_EQ(report.results[0].outcome, Outcome::kSkip);
  EXPECT_EQ(report.results[0].reason, "EP is not available");
  EXPECT_TRUE(report.results[0].phase.empty());
  EXPECT_EQ(report.skipped, 1U);
  EXPECT_EQ(report.failed, 0U);
}

TEST(EpCaseRunnerTest, EveryDatasetRuns) {
  auto test_case = MakeCase("a");
  test_case.datasets.push_back(test_case.datasets[0]);
  FakeEpCaseRunner runner;
  EXPECT_EQ(runner.Run(test_case).outcome, Outcome::kPass);

  test_case.datasets[1].outputs[0].values = {1, 3};
  const auto result = runner.Run(test_case);
  EXPECT_EQ(result.outcome, Outcome::kFail);
  EXPECT_EQ(result.reason, "Output mismatch at element 1");
}

TEST(EpCaseRunnerTest, OperatorSkips) {
  const std::vector<Case> cases{MakeCase("ai.onnx.Mul.opset14.scalar"), MakeCase("ai.onnx.Mul.opset13.scalar"),
                                MakeCase("ai.onnx.ml.Mul.opset1.scalar"), MakeCase("ai.onnx.Add.opset14.scalar"),
                                MakeCase("ai.onnx.Mul")};
  FakeEpCaseRunner runner({OperatorSkip("ai.onnx", "Mul", "operator"),
                           CaseSkip("ai.onnx.Mul.opset13.scalar", "case"),
                           OperatorSkip("ai.onnx", "Max", "no cases yet"),
                           CaseSkip("missing", "stale")});
  const auto report = runner.RunAll(cases);
  ASSERT_EQ(report.results.size(), 5U);
  EXPECT_EQ(report.results[0].reason, "operator");
  EXPECT_EQ(report.results[1].reason, "case") << "a case skip takes precedence over an operator skip";
  EXPECT_EQ(report.results[2].outcome, Outcome::kPass) << "the domain is matched exactly";
  EXPECT_EQ(report.results[3].outcome, Outcome::kPass);
  EXPECT_EQ(report.results[4].outcome, Outcome::kPass) << "an ID of another form has no operator";
  EXPECT_EQ(report.skipped, 2U);
  // Only case skips can be unmatched.
  EXPECT_EQ(report.unmatched_skips, std::vector<std::string>{"missing"});
}

TEST(EpCaseRunnerTest, SkipsAndReportStatus) {
  const std::vector<Case> cases{MakeCase("a"), MakeCase("b")};
  EXPECT_TRUE(FakeEpCaseRunner({CaseSkip("a", "reason")}).UnmatchedSkips(cases).empty());
  EXPECT_EQ(FakeEpCaseRunner({CaseSkip("z", "reason"), CaseSkip("a", "reason"), CaseSkip("m", "reason")})
                .UnmatchedSkips(cases),
            (std::vector<std::string>{"m", "z"}));

  FakeEpCaseRunner runner({CaseSkip("a", "not implemented"), CaseSkip("missing", "stale")});
  const auto report = runner.RunAll(cases);
  EXPECT_EQ(report.passed, 1U);
  EXPECT_EQ(report.skipped, 1U);
  EXPECT_TRUE(report.IsOK()) << "an unmatched skip does not fail the run";
  EXPECT_EQ(report.unmatched_skips, std::vector<std::string>{"missing"});
  EXPECT_EQ(runner.settings.size(), 1U) << "a skipped case creates no session";

  // Skipping every case and selecting no cases are valid; hosts decide what such a run means.
  const auto all_skipped = FakeEpCaseRunner({CaseSkip("a", "x"), CaseSkip("b", "y")}).RunAll(cases);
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
