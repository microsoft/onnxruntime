// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>

namespace onnxruntime {

// FEAT_FHM (FMLAL/FMLSL) from ID_AA64ISAR0_EL1 bits [51:48]. A thread can run on any processor, so this is true
// only when every one of `processor_count` processors reports it; an unreadable value counts as no FHM.
inline bool AllProcessorsHaveFhm(size_t processor_count,
                                 const std::function<bool(size_t processor, uint64_t& isar0)>& read_isar0) {
  if (processor_count == 0) {
    return false;
  }
  for (size_t i = 0; i < processor_count; ++i) {
    uint64_t isar0 = 0;
    if (!read_isar0(i, isar0) || ((isar0 >> 48) & 0xF) == 0) {
      return false;
    }
  }
  return true;
}

}  // namespace onnxruntime
