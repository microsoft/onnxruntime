// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace onnxruntime {
namespace contrib {
namespace cuda {

inline void SortMoEPackedPeerColdTail(std::vector<int>& cold_experts, size_t keep_front,
                                      const int* expert_route_counts) {
  if (keep_front >= cold_experts.size()) return;
  std::sort(cold_experts.begin() + static_cast<std::ptrdiff_t>(keep_front), cold_experts.end(),
            [expert_route_counts](int a, int b) {
              const int count_a = expert_route_counts[a];
              const int count_b = expert_route_counts[b];
              return count_a != count_b ? count_a > count_b : a < b;
            });
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
