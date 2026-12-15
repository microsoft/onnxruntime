// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Public header of the EP op conformance library: running cases on one EP.
//
// Hosts derive from EpCaseRunner and implement CreateSession, which creates an ORT session for a case on their EP, or
// skips the case. The library owns everything else about running a case: profile skips, the session settings, the
// check that every node is assigned to the EP, execution of each dataset, and output comparison.

#pragma once

#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "ort_ep_op_conformance/case.h"
#include "ort_ep_op_conformance/profile.h"
#include "ort_ep_op_conformance/report.h"
#include "ort_ep_op_conformance/status.h"

namespace ort_ep_op_conformance {

// Settings that a host must apply to the session it creates for a case.
struct SessionSettings {
  std::string_view ep_name;                // The EP to use. Every node must be assigned to it.
  bool disable_graph_optimizations{true};  // So that the authored graph is what executes.
  bool disable_cpu_fallback{true};         // So that no node silently runs on the CPU EP instead.
  // So that a conflict between inferred and declared shapes or types fails, as in OpTester.
  bool strict_shape_type_inference{true};
};

// The EP that a node of a session's graph was assigned to.
struct Assignment {
  std::string node;
  std::string ep_name;
  std::string op_type;
};

// A session created for one case.
class CaseSession {
 public:
  virtual ~CaseSession() = default;

  // Returns the EP assigned to each node of the session's graph.
  virtual Result<std::vector<Assignment>> Assignments() const = 0;

  // Runs one dataset: feeds the inputs and returns the named outputs, in the requested order.
  virtual Result<std::vector<Tensor>> Run(std::span<const Tensor> inputs,
                                          std::span<const std::string> output_names) = 0;
};

// A host's reason for not running a case, when it does not consider that a failure.
struct SkipCase {
  std::string reason;
};

// What a host creates for a case: a session, or a reason to skip the case.
using SessionOrSkip = std::variant<std::unique_ptr<CaseSession>, SkipCase>;

// Runs cases on one EP.
class EpCaseRunner {
 public:
  // skips selects cases not to run on this EP, each with a nonempty reason. A case skip takes precedence over an operator
  // skip. Skips that match no case are ignored.
  EpCaseRunner(std::string ep_name, Skips skips);
  virtual ~EpCaseRunner() = default;

  EpCaseRunner(const EpCaseRunner&) = delete;
  EpCaseRunner& operator=(const EpCaseRunner&) = delete;

  const std::string& EpName() const { return ep_name_; }

  // Returns the IDs of case skips that match none of test_cases, in sorted order. A host may treat them as an error.
  // Operator skips describe the EP rather than particular cases, so they may match no case.
  std::vector<std::string> UnmatchedSkips(std::span<const Case> test_cases) const;

  // Runs one case, or skips it. A failure is recorded in the result rather than returned as an error.
  CaseResult Run(const Case& test_case);

  // Runs each case in order, and records the skips that match none of them.
  Report RunAll(std::span<const Case> test_cases);

 private:
  // Creates a session for test_case.model, applying settings, or returns SkipCase with a nonempty reason to skip the
  // case. Returns an error if creating the session fails.
  virtual Result<SessionOrSkip> CreateSession(const Case& test_case, const SessionSettings& settings) = 0;

  std::string ep_name_;
  Skips skips_;
};

}  // namespace ort_ep_op_conformance
