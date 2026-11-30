// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "case.h"

namespace onnxruntime::test::ep_op_conformance {

// Session settings every target must apply when preparing a case.
struct SessionPolicy {
  // Graph optimizations are disabled so that the authored graph is what executes.
  static constexpr bool kDisableGraphOptimizations = true;

  // Every node must run on the target EP; CPU fallback is disabled for targets other than the CPU EP.
  static bool DisableCpuFallback(std::string_view ep_name) { return ep_name != "CPUExecutionProvider"; }
};

struct Assignment {
  std::string node;
  std::string ep_name;
  std::string op_type;
};

// A session created for one case on one target.
class PreparedCase {
 public:
  virtual ~PreparedCase() = default;

  // Returns the EP assigned to every node of the session's graph.
  virtual Result<std::vector<Assignment>> Assignments() const = 0;

  // Runs one dataset: feeds the named inputs and returns the requested outputs, in the requested order.
  virtual Result<std::vector<Tensor>> Run(const std::vector<Tensor>& inputs,
                                          const std::vector<std::string>& output_names) = 0;
};

// Creates sessions for cases on one EP. Hosts implement this; the library owns everything else about a case.
class Target {
 public:
  virtual ~Target() = default;

  // The EP that every node must be assigned to.
  virtual const std::string& EpName() const = 0;

  // Creates a session for test_case.model, applying SessionPolicy.
  virtual Result<std::unique_ptr<PreparedCase>> Prepare(const Case& test_case) = 0;
};

// Case ID to the reason the case is skipped for this target.
using Skips = std::map<std::string, std::string>;

enum class Outcome { kPass,
                     kFail,
                     kSkip };

struct CaseResult {
  std::string id;
  Outcome outcome{Outcome::kFail};
  std::string phase;   // For failures: "session", "assignment", or "execution_or_comparison".
  std::string reason;  // Failure message or skip reason.
  std::vector<Assignment> assignment;
  Json source;
  double duration_ms{};
};

struct Report {
  std::vector<CaseResult> results;
  size_t passed{};
  size_t failed{};
  size_t skipped{};

  // A run with no passing case is not successful, even if nothing failed.
  bool ok() const { return failed == 0 && passed > 0; }
};

// Every skip must name one of the cases and give a reason.
Status ValidateSkips(const std::vector<Case>& cases, const Skips& skips);

CaseResult RunCase(Target& target, const Case& test_case, const Skips& skips);
Report RunCases(Target& target, const std::vector<Case>& cases, const Skips& skips);

Json ToJson(const CaseResult& result);
// Includes schema_version, results, status, and counts; hosts may add fields such as the runtime version.
Json ToJson(const Report& report);

}  // namespace onnxruntime::test::ep_op_conformance
