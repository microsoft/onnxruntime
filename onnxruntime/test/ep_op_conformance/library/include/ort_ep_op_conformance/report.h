// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Public header of the EP op conformance library: results of running cases on an EP, and their JSON report form.

#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "ort_ep_op_conformance/case.h"

namespace ort_ep_op_conformance {

// The EP that a node of a session's graph was assigned to.
struct Assignment {
  std::string node;
  std::string ep_name;
  std::string op_type;
};

enum class Outcome { kPass,
                     kFail,
                     kSkip };

struct CaseResult {
  std::string id;
  Outcome outcome{Outcome::kFail};
  std::string phase;   // For failures: "session", "assignment", or "execution_or_comparison".
  std::string reason;  // Failure message or skip reason.
  std::vector<Assignment> assignment;
  Json source;  // The case's provenance.
  double duration_ms{};
};

struct Report {
  std::vector<CaseResult> results;
  size_t passed{};
  size_t failed{};
  size_t skipped{};

  // Whether no case failed. Hosts decide whether a run also needs a passing case, for example when every case was
  // skipped.
  bool ok() const { return failed == 0; }
};

Json ToJson(const CaseResult& result);

// Includes schema_version, results, and counts. Hosts add their own fields, such as the overall status and the runtime
// version.
Json ToJson(const Report& report);

}  // namespace ort_ep_op_conformance
