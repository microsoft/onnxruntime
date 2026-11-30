// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "protocol.h"

#include <chrono>
#include <set>

#include "comparison.h"

namespace onnxruntime::test::ep_op_conformance {

namespace {

Status CheckAssignment(const std::vector<Assignment>& assignments, const Case& test_case, const std::string& target) {
  std::set<std::string> required(test_case.required_nodes.begin(), test_case.required_nodes.end());
  for (const auto& assignment : assignments) {
    if (assignment.ep_name != target) {
      return Status::Error("Unexpected provider assignment: " + assignment.node + " -> " + assignment.ep_name);
    }
    required.erase(assignment.node);
  }
  if (!required.empty()) {
    return Status::Error("Missing target assignment for required node: " + *required.begin());
  }
  return Status();
}

Status RunDataset(PreparedCase& prepared, const Case& test_case, const Dataset& dataset) {
  std::vector<std::string> output_names;
  for (const auto& output : dataset.outputs) {
    output_names.push_back(output.name);
  }
  auto outputs = prepared.Run(dataset.inputs, output_names);
  if (!outputs.ok()) {
    return outputs.status();
  }
  if (outputs.value().size() != dataset.outputs.size()) {
    return Status::Error("Target returned an unexpected number of outputs");
  }
  for (size_t index = 0; index < dataset.outputs.size(); ++index) {
    const auto& expected = dataset.outputs[index];
    const auto& actual = outputs.value()[index];
    if (actual.name != expected.name) {
      return Status::Error("Target returned output " + actual.name + " instead of " + expected.name);
    }
    const auto policy = test_case.comparison.find(expected.name);
    if (policy == test_case.comparison.end()) {
      return Status::Error("Missing comparison policy for output: " + expected.name);
    }
    EP_OP_CONFORMANCE_RETURN_IF_ERROR(Compare(expected, actual, policy->second));
  }
  return Status();
}

}  // namespace

Status ValidateSkips(const std::vector<Case>& cases, const Skips& skips) {
  std::set<std::string> ids;
  for (const auto& test_case : cases) {
    ids.insert(test_case.id);
  }
  for (const auto& [id, reason] : skips) {
    if (!ids.count(id) || reason.empty()) {
      return Status::Error("Skip must name a selected case and reason");
    }
  }
  return Status();
}

CaseResult RunCase(Target& target, const Case& test_case, const Skips& skips) {
  CaseResult result;
  result.id = test_case.id;
  result.source = test_case.source;
  const auto start = std::chrono::steady_clock::now();
  const auto fail = [&result](const char* phase, const Status& status) {
    result.outcome = Outcome::kFail;
    result.phase = phase;
    result.reason = status.message();
  };

  if (const auto skip = skips.find(test_case.id); skip != skips.end()) {
    result.outcome = Outcome::kSkip;
    result.reason = skip->second;
  } else if (auto prepared = target.Prepare(test_case); !prepared.ok()) {
    fail("session", prepared.status());
  } else if (auto assignments = prepared.value()->Assignments(); !assignments.ok()) {
    fail("assignment", assignments.status());
  } else if (auto assigned = CheckAssignment(assignments.value(), test_case, target.EpName()); !assigned.ok()) {
    fail("assignment", assigned);
  } else {
    result.assignment = std::move(assignments.value());
    result.outcome = Outcome::kPass;
    for (const auto& dataset : test_case.datasets) {
      if (auto executed = RunDataset(*prepared.value(), test_case, dataset); !executed.ok()) {
        fail("execution_or_comparison", executed);
        break;
      }
    }
  }

  result.duration_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  return result;
}

Report RunCases(Target& target, const std::vector<Case>& cases, const Skips& skips) {
  Report report;
  for (const auto& test_case : cases) {
    report.results.push_back(RunCase(target, test_case, skips));
    switch (report.results.back().outcome) {
      case Outcome::kPass:
        ++report.passed;
        break;
      case Outcome::kFail:
        ++report.failed;
        break;
      case Outcome::kSkip:
        ++report.skipped;
        break;
    }
  }
  return report;
}

Json ToJson(const CaseResult& result) {
  Json json{{"id", result.id}, {"source", result.source}, {"duration_ms", result.duration_ms}};
  switch (result.outcome) {
    case Outcome::kPass:
      json["status"] = "PASS";
      break;
    case Outcome::kFail:
      json["status"] = "FAIL";
      json["phase"] = result.phase;
      json["reason"] = result.reason;
      break;
    case Outcome::kSkip:
      json["status"] = "SKIP";
      json["reason"] = result.reason;
      break;
  }
  if (!result.assignment.empty()) {
    json["assignment"] = Json::array();
    for (const auto& assignment : result.assignment) {
      json["assignment"].push_back(
          {{"node", assignment.node}, {"ep_name", assignment.ep_name}, {"operator", assignment.op_type}});
    }
  }
  return json;
}

Json ToJson(const Report& report) {
  Json json{{"schema_version", 1},
            {"results", Json::array()},
            {"status", report.ok() ? "PASS" : "FAIL"},
            {"passed", report.passed},
            {"failed", report.failed},
            {"skipped", report.skipped}};
  for (const auto& result : report.results) {
    json["results"].push_back(ToJson(result));
  }
  return json;
}

}  // namespace onnxruntime::test::ep_op_conformance
