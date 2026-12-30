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
  std::string_view ep_name;                // The EP to create the session for.
  bool disable_graph_optimizations{true};  // Whether to disable graph optimizations.
  bool disable_cpu_fallback{true};         // Whether to disable CPU fallback (session.disable_cpu_ep_fallback).
  // Whether to enable strict shape and type inference (session.strict_shape_type_inference).
  bool strict_shape_type_inference{true};
};

// A node of a session's graph, and the EP it was assigned to.
struct Assignment {
  std::string node;
  std::string ep_name;
  std::string op_type;
};

// A session that a host created for a case.
class CaseSession {
 public:
  virtual ~CaseSession() = default;

  // Returns each node of the session's graph with the EP it was assigned to.
  virtual Result<std::vector<Assignment>> Assignments() const = 0;

  // Runs the session with inputs, and returns the outputs named by output_names, in that order.
  virtual Result<std::vector<Tensor>> Run(std::span<const Tensor> inputs,
                                          std::span<const std::string> output_names) = 0;
};

// A host's reason for not running a case, when it does not consider that a failure.
struct SkipCase {
  std::string reason;
};

// What a host creates for a case: a session, or a reason to skip the case.
using SessionOrSkip = std::variant<std::unique_ptr<CaseSession>, SkipCase>;

// Runs cases on one EP, and reports their results.
class EpCaseRunner {
 public:
  // Creates a runner for the EP named ep_name that skips the cases skips selects, each with a nonempty reason. If a
  // case skip and an operator skip both select a case, the case skip's reason is reported. Skips that match no case are
  // ignored.
  EpCaseRunner(std::string ep_name, Skips skips);
  virtual ~EpCaseRunner() = default;

  EpCaseRunner(const EpCaseRunner&) = delete;
  EpCaseRunner& operator=(const EpCaseRunner&) = delete;

  // The EP the cases run on.
  const std::string& EpName() const { return ep_name_; }

  // Returns the IDs of the case skips that select none of test_cases, sorted. Operator skips are never unmatched.
  std::vector<std::string> UnmatchedSkips(std::span<const Case> test_cases) const;

  // Runs a case, or skips it, and returns its result. A failure is reported in the result, not as an error.
  CaseResult Run(const Case& test_case);

  // Runs each case in order, and returns the report.
  Report RunAll(std::span<const Case> test_cases);

 private:
  // Creates a session for test_case on the host's EP, applying settings, or returns SkipCase with a nonempty reason to
  // skip the case. Returns an error if the session can't be created.
  virtual Result<SessionOrSkip> CreateSession(const Case& test_case, const SessionSettings& settings) = 0;

  std::string ep_name_;
  Skips skips_;
};

}  // namespace ort_ep_op_conformance
