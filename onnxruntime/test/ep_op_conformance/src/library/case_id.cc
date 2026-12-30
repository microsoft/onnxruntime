// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "library/case_id.h"

#include <algorithm>
#include <vector>

namespace ort_ep_op_conformance {
namespace {

// Whether text is nonempty and contains only ASCII letters, digits, '_', and, if allow_hyphen, '-'.
bool IsIdComponent(std::string_view text, bool allow_hyphen) {
  return !text.empty() && std::all_of(text.begin(), text.end(), [allow_hyphen](char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' ||
           (allow_hyphen && c == '-');
  });
}

constexpr std::string_view kOpsetPrefix = "opset";

// Whether text has the form opset<digits>.
bool IsOpsetLike(std::string_view text) {
  return text.size() > kOpsetPrefix.size() && text.starts_with(kOpsetPrefix) &&
         std::all_of(text.begin() + kOpsetPrefix.size(), text.end(), [](char c) { return c >= '0' && c <= '9'; });
}

}  // namespace

std::optional<CaseIdParts> ParseCaseId(std::string_view id) {
  std::vector<std::string_view> parts;
  for (size_t start = 0;;) {
    const auto dot = id.find('.', start);
    parts.push_back(id.substr(start, dot == std::string_view::npos ? dot : dot - start));
    if (dot == std::string_view::npos) {
      break;
    }
    start = dot + 1;
  }
  if (parts.size() < 4) {
    return std::nullopt;
  }
  const auto variant = parts[parts.size() - 1];
  const auto opset = parts[parts.size() - 2];
  const auto op_type = parts[parts.size() - 3];
  const bool valid_domain =
      std::all_of(parts.begin(), parts.end() - 3, [](std::string_view part) { return IsIdComponent(part, true); });
  // The operator can't look like an opset, so that the ID splits unambiguously from the right.
  const bool valid_operator = IsIdComponent(op_type, false) && !IsOpsetLike(op_type);
  const bool valid_opset = IsOpsetLike(opset) && opset[kOpsetPrefix.size()] != '0';
  const bool valid_variant = IsIdComponent(variant, false);
  if (!valid_domain || !valid_operator || !valid_opset || !valid_variant) {
    return std::nullopt;
  }
  // The domain precedes the operator, opset, and variant, and the dot before each of them.
  const auto domain_size = id.size() - variant.size() - opset.size() - op_type.size() - 3;
  return CaseIdParts{id.substr(0, domain_size), op_type, opset.substr(kOpsetPrefix.size()), variant};
}

}  // namespace ort_ep_op_conformance
