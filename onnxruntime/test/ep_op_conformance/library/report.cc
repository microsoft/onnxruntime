// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "ort_ep_op_conformance/report.h"

namespace ort_ep_op_conformance {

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
            {"passed", report.passed},
            {"failed", report.failed},
            {"skipped", report.skipped},
            {"unmatched_skips", report.unmatched_skips}};
  for (const auto& result : report.results) {
    json["results"].push_back(ToJson(result));
  }
  return json;
}

}  // namespace ort_ep_op_conformance
