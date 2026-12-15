// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "ort_ep_op_conformance/ep_case_runner.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <optional>
#include <set>
#include <string_view>
#include <utility>
#include <variant>

#include "library/comparison.h"

namespace ort_ep_op_conformance {

namespace {

// Lists every node assigned to another EP, and every required node not assigned at all, so that a failure is fully
// described by its message.
Status CheckAssignment(std::span<const Assignment> assignments, const Case& test_case, const std::string& ep_name) {
  std::set<std::string> required(test_case.required_nodes.begin(), test_case.required_nodes.end());
  std::string unexpected;
  for (const auto& assignment : assignments) {
    if (assignment.ep_name != ep_name) {
      unexpected += (unexpected.empty() ? "" : ", ") + assignment.node + " -> " + assignment.ep_name;
    }
    required.erase(assignment.node);
  }
  if (!unexpected.empty()) {
    return Status::Error("Unexpected provider assignment: " + unexpected);
  }
  if (!required.empty()) {
    std::string missing;
    for (const auto& node : required) {
      missing += (missing.empty() ? "" : ", ") + node;
    }
    return Status::Error("Missing target assignment for required node: " + missing);
  }
  return Status();
}

Status RunDataset(CaseSession& session, const Case& test_case, const Dataset& dataset) {
  std::vector<std::string> output_names;
  for (const auto& output : dataset.outputs) {
    output_names.push_back(output.name);
  }
  auto outputs = session.Run(dataset.inputs, output_names);
  if (!outputs.IsOK()) {
    return outputs.GetStatus();
  }
  if (outputs.Value().size() != dataset.outputs.size()) {
    return Status::Error("Session returned an unexpected number of outputs");
  }
  for (size_t index = 0; index < dataset.outputs.size(); ++index) {
    const auto& expected = dataset.outputs[index];
    const auto& actual = outputs.Value()[index];
    if (actual.name != expected.name) {
      return Status::Error("Session returned output " + actual.name + " instead of " + expected.name);
    }
    const auto policy = test_case.comparison.find(expected.name);
    if (policy == test_case.comparison.end()) {
      return Status::Error("Missing comparison policy for output: " + expected.name);
    }
    EP_OP_CONFORMANCE_RETURN_IF_ERROR(Compare(expected, actual, policy->second));
  }
  return Status();
}

// The domain and operator of a generated case ID, <domain>.<operator>.opset<version>.<variant>, which splits at '.' from
// the right. Returns nothing for an ID of another form.
std::optional<std::pair<std::string_view, std::string_view>> DomainAndOperator(std::string_view id) {
  const auto variant_dot = id.rfind('.');
  if (variant_dot == std::string_view::npos || variant_dot == 0 || variant_dot == id.size() - 1) {
    return std::nullopt;
  }
  const auto opset_dot = id.rfind('.', variant_dot - 1);
  if (opset_dot == std::string_view::npos || opset_dot == 0) {
    return std::nullopt;
  }
  const auto opset = id.substr(opset_dot + 1, variant_dot - opset_dot - 1);
  constexpr std::string_view kOpset = "opset";
  if (opset.size() <= kOpset.size() || !opset.starts_with(kOpset) ||
      !std::all_of(opset.begin() + kOpset.size(), opset.end(),
                   [](char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; })) {
    return std::nullopt;
  }
  const auto operator_dot = id.rfind('.', opset_dot - 1);
  if (operator_dot == std::string_view::npos || operator_dot == 0 || operator_dot == opset_dot - 1) {
    return std::nullopt;
  }
  return std::pair{id.substr(0, operator_dot), id.substr(operator_dot + 1, opset_dot - operator_dot - 1)};
}

// The skip that applies to a case: its case skip, or else its operator's skip.
const Skip* FindSkip(const Skips& skips, const std::string& id) {
  const auto case_skip = std::find_if(skips.begin(), skips.end(), [&id](const Skip& skip) { return skip.case_id == id; });
  if (case_skip != skips.end()) {
    return &*case_skip;
  }
  const auto parts = DomainAndOperator(id);
  if (!parts) {
    return nullptr;
  }
  const auto operator_skip = std::find_if(skips.begin(), skips.end(), [&parts](const Skip& skip) {
    return skip.case_id.empty() && skip.domain == parts->first && skip.op_type == parts->second;
  });
  return operator_skip == skips.end() ? nullptr : &*operator_skip;
}

}  // namespace

EpCaseRunner::EpCaseRunner(std::string ep_name, Skips skips) : ep_name_(std::move(ep_name)), skips_(std::move(skips)) {}

std::vector<std::string> EpCaseRunner::UnmatchedSkips(std::span<const Case> test_cases) const {
  std::set<std::string> ids;
  for (const auto& test_case : test_cases) {
    ids.insert(test_case.id);
  }
  std::vector<std::string> unmatched;
  for (const auto& skip : skips_) {
    if (!skip.case_id.empty() && !ids.count(skip.case_id)) {
      unmatched.push_back(skip.case_id);
    }
  }
  std::sort(unmatched.begin(), unmatched.end());
  return unmatched;
}

CaseResult EpCaseRunner::Run(const Case& test_case) {
  CaseResult result;
  result.id = test_case.id;
  result.source = test_case.source;
  const auto start = std::chrono::steady_clock::now();
  const auto fail = [&result](const char* phase, const Status& status) {
    result.outcome = Outcome::kFail;
    result.phase = phase;
    result.reason = status.Message();
  };

  SessionSettings settings;
  settings.ep_name = ep_name_;
  settings.disable_graph_optimizations = true;
  // The CPU EP is the fallback, so only other EPs disable it.
  settings.disable_cpu_fallback = ep_name_ != "CPUExecutionProvider";

  if (const auto* profile_skip = FindSkip(skips_, test_case.id)) {
    result.outcome = Outcome::kSkip;
    result.reason = profile_skip->reason;
  } else if (auto created = CreateSession(test_case, settings); !created.IsOK()) {
    fail("session", created.GetStatus());
  } else if (const auto* host_skip = std::get_if<SkipCase>(&created.Value())) {
    if (host_skip->reason.empty()) {
      fail("session", Status::Error("The case was skipped without a reason"));
    } else {
      result.outcome = Outcome::kSkip;
      result.reason = host_skip->reason;
    }
  } else if (auto& session = *std::get_if<std::unique_ptr<CaseSession>>(&created.Value()); !session) {
    fail("session", Status::Error("No session was created"));
  } else if (auto assignments = session->Assignments(); !assignments.IsOK()) {
    fail("assignment", assignments.GetStatus());
  } else if (auto assigned = CheckAssignment(assignments.Value(), test_case, ep_name_); !assigned.IsOK()) {
    fail("assignment", assigned);
  } else {
    result.outcome = Outcome::kPass;
    for (const auto& dataset : test_case.datasets) {
      if (auto executed = RunDataset(*session, test_case, dataset); !executed.IsOK()) {
        fail("execution_or_comparison", executed);
        break;
      }
    }
  }

  result.duration_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  return result;
}

Report EpCaseRunner::RunAll(std::span<const Case> test_cases) {
  Report report;
  report.unmatched_skips = UnmatchedSkips(test_cases);
  for (const auto& test_case : test_cases) {
    report.results.push_back(Run(test_case));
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

}  // namespace ort_ep_op_conformance
