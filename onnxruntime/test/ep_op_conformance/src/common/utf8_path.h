// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// UTF-8 conversions for filesystem paths. JSON strings and EP op conformance messages are UTF-8, but on Windows,
// std::filesystem::path's std::string conversions use the active code page instead.

#pragma once

#include <filesystem>
#include <string>
#include <string_view>

namespace ort_ep_op_conformance {

inline std::filesystem::path PathFromUtf8(std::string_view utf8) {
  return std::filesystem::path(std::u8string(utf8.begin(), utf8.end()));
}

inline std::string PathToUtf8(const std::filesystem::path& path) {
  const auto utf8 = path.u8string();
  return std::string(utf8.begin(), utf8.end());
}

}  // namespace ort_ep_op_conformance
