// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Public header of the EP op conformance library: results of running cases on an EP, and their JSON report form.

#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "ort_ep_op_conformance/case.h"

namespace ort_ep_op_conformance {

enum class Outcome { kPass,
                     kFail,
                     kSkip };

struct CaseResult {
  std::string id;
  Outcome outcome{Outcome::kFail};
  std::string phase;   // For failures: "session", "assignment", or "execution_or_comparison".
  std::string reason;  // Failure message or skip reason.
  Json source;         // The case's provenance.
  double duration_ms{};
};

struct Report {
  std::vector<CaseResult> results;
  size_t passed{};
  size_t failed{};
  size_t skipped{};
  // IDs of case skips that matched none of the cases, in sorted order. Such a skip had no effect: the case it may have
  // been meant for, if any, ran.
  std::vector<std::string> unmatched_skips;

  // Whether no case failed. Hosts decide whether a run also needs a passing case, for example when every case was
  // skipped.
  bool IsOK() const { return failed == 0; }
};

Json ToJson(const CaseResult& result);

// Includes schema_version, results, counts, and unmatched_skips. Hosts add their own fields, such as the overall status
// and the runtime version.
Json ToJson(const Report& report);

}  // namespace ort_ep_op_conformance
