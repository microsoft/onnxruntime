// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "ort_ep_op_conformance/ep_case_runner.h"

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ort_ep_op_conformance {
namespace {

struct Behavior {
  Status create;
  std::vector<Assignment> assignments{{"node1", "TestEP", "Identity"}};
  std::vector<float> output{1, 2};
  Status run;
};

class FakeCaseSession : public CaseSession {
 public:
  explicit FakeCaseSession(const Behavior& behavior) : behavior_(behavior) {}

  Result<std::vector<Assignment>> Assignments() const override { return behavior_.assignments; }

  Result<std::vector<Tensor>> Run(std::span<const Tensor> inputs, std::span<const std::string> output_names) override {
    if (!behavior_.run.ok()) {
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
  Result<std::unique_ptr<CaseSession>> CreateSession(const Case&, const SessionSettings& session_settings) override {
    settings.push_back(session_settings);
    if (!behavior.create.ok()) {
      return behavior.create;
    }
    return std::unique_ptr<CaseSession>(std::make_unique<FakeCaseSession>(behavior));
  }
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

TEST(EpCaseRunnerTest, PassRecordsAssignment) {
  FakeEpCaseRunner runner;
  const auto result = runner.Run(MakeCase("a"));
  EXPECT_EQ(result.outcome, Outcome::kPass) << result.reason;
  ASSERT_EQ(result.assignment.size(), 1U);
  EXPECT_EQ(result.assignment[0].ep_name, "TestEP");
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

TEST(EpCaseRunnerTest, SkipsAndReportStatus) {
  const std::vector<Case> cases{MakeCase("a"), MakeCase("b")};
  EXPECT_TRUE(FakeEpCaseRunner({{"a", "reason"}}).ValidateSkips(cases).ok());
  EXPECT_EQ(FakeEpCaseRunner({{"missing", "reason"}}).ValidateSkips(cases).message(),
            "Skip must name a selected case and reason");
  EXPECT_FALSE(FakeEpCaseRunner({{"a", ""}}).ValidateSkips(cases).ok());
  EXPECT_FALSE(FakeEpCaseRunner({{"missing", "reason"}}).RunAll(cases).ok());

  FakeEpCaseRunner runner({{"a", "not implemented"}});
  const auto report = runner.RunAll(cases);
  ASSERT_TRUE(report.ok()) << report.status().message();
  EXPECT_EQ(report.value().passed, 1U);
  EXPECT_EQ(report.value().skipped, 1U);
  EXPECT_TRUE(report.value().ok());
  EXPECT_EQ(runner.settings.size(), 1U) << "a skipped case creates no session";

  // Skipping every case and selecting no cases are valid; hosts decide what such a run means.
  const auto all_skipped = FakeEpCaseRunner({{"a", "x"}, {"b", "y"}}).RunAll(cases);
  ASSERT_TRUE(all_skipped.ok()) << all_skipped.status().message();
  EXPECT_EQ(all_skipped.value().skipped, 2U);
  EXPECT_EQ(all_skipped.value().passed, 0U);
  const auto none = FakeEpCaseRunner().RunAll({});
  ASSERT_TRUE(none.ok()) << none.status().message();
  EXPECT_TRUE(none.value().results.empty());

  const auto json = ToJson(report.value());
  EXPECT_EQ(json.at("schema_version"), 1);
  EXPECT_FALSE(json.contains("status"));
  EXPECT_EQ(json.at("results").at(0).at("status"), "SKIP");
  EXPECT_EQ(json.at("results").at(0).at("reason"), "not implemented");
  EXPECT_EQ(json.at("results").at(1).at("assignment").at(0).at("operator"), "Identity");
  EXPECT_EQ(json.at("results").at(1).at("source").at("definition"), "test.json");
}

}  // namespace
}  // namespace ort_ep_op_conformance
