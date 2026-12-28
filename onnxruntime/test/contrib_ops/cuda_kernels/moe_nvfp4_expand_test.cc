// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if defined(ENABLE_FP4) && defined(USE_FP4_QMOE)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "contrib_ops/cuda/llm/common/cuda_runtime_utils.h"
#include "contrib_ops/cuda/llm/moe_gemm/moe_kernels.h"
#include "contrib_ops/cuda/llm/moe_gemm/moe_util_kernels.h"
#include "core/providers/cuda/cuda_common.h"

namespace onnxruntime::test {
namespace {

using llm::kernels::cutlass_kernels::QuantParams;
using llm::kernels::cutlass_kernels::TmaWarpSpecializedGroupedGemmInput;
using ElementSF = TmaWarpSpecializedGroupedGemmInput::ElementSF;

struct DeviceBuffer {
  explicit DeviceBuffer(size_t size_in_bytes) : bytes(size_in_bytes) { CUDA_CALL_THROW(cudaMalloc(&data, bytes)); }
  ~DeviceBuffer() { cudaFree(data); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  template <typename T>
  T* As() const { return static_cast<T*>(data); }
  void Fill(int value) const { CUDA_CALL_THROW(cudaMemset(data, value, bytes)); }
  void Upload(const void* source) const { CUDA_CALL_THROW(cudaMemcpy(data, source, bytes, cudaMemcpyHostToDevice)); }
  std::vector<uint8_t> Download() const {
    std::vector<uint8_t> host(bytes);
    CUDA_CALL_THROW(cudaMemcpy(host.data(), data, bytes, cudaMemcpyDeviceToHost));
    return host;
  }

  void* data = nullptr;
  size_t bytes;
};

// The byte of the scaling factor of column block `block` of `row` in the 128x4 swizzled layout.
int64_t SfByte(int64_t row, int64_t block, int64_t hidden_size) {
  const int64_t sf_words = hidden_size / 64;
  return (((row / 128) * sf_words + block / 4) * 32 + row % 32) * 16 + (row % 128) / 32 * 4 + block % 4;
}

int64_t FirstMismatch(const std::vector<uint8_t>& expected, const std::vector<uint8_t>& actual) {
  for (size_t i = 0; i < expected.size(); ++i) {
    if (expected[i] != actual[i]) return static_cast<int64_t>(i);
  }
  return -1;
}

// 129 tokens routed to experts 1 and 3 of 4: the experts get 129 rows each, so the expansion covers the second 128-row
// tile of scaling factors, 127 padding rows per expert, empty experts 0 and 2, and a partial tail of the 4-row copy
// (258 rows). The hidden size of 33 * 64 leaves a partial pass in the lane loops over values and scaling factors.
template <typename T>
void CompareQuantizeOnceWithPerCopyExpansion(T (*from_float)(float)) {
  if (llm::common::getSMVersion() < 100) {
    GTEST_SKIP() << "NVFP4 activation quantization requires SM100 or later";
  }
  constexpr int64_t kTokens = 129;
  constexpr int kExperts = 4;
  constexpr int kTopK = 2;
  constexpr int64_t kHidden = 33 * 64;
  constexpr int64_t kExpanded = kTokens * kTopK;
  constexpr int64_t kSfPerRow = kHidden / 16;

  std::mt19937 rng(20261223);
  std::normal_distribution<float> normal;
  std::vector<T> input(kTokens * kHidden);
  for (int64_t t = 0; t < kTokens; ++t) {
    const float row_scale = std::exp(2.0f * normal(rng));
    for (int64_t h = 0; h < kHidden; ++h) input[t * kHidden + h] = from_float(row_scale * normal(rng));
  }

  // Token t picks experts {1, 3} with the slot order alternating by parity. Rows of an expert follow their unpermuted
  // index (k_rank * kTokens + token), as the routing sort orders them.
  std::vector<int> permuted_row_to_unpermuted_row;
  std::vector<int> permuted_row_experts;
  std::vector<int64_t> expert_first_token_offset{0};
  for (int expert = 0; expert < kExperts; ++expert) {
    if (expert % 2 == 1) {
      for (int k_rank = 0; k_rank < kTopK; ++k_rank) {
        for (int64_t t = 0; t < kTokens; ++t) {
          const int slot_expert = (k_rank == 0) == (t % 2 == 0) ? 1 : 3;
          if (slot_expert != expert) continue;
          permuted_row_to_unpermuted_row.push_back(static_cast<int>(k_rank * kTokens + t));
          permuted_row_experts.push_back(expert);
        }
      }
    }
    expert_first_token_offset.push_back(static_cast<int64_t>(permuted_row_to_unpermuted_row.size()));
  }
  ASSERT_EQ(permuted_row_to_unpermuted_row.size(), static_cast<size_t>(kExpanded));

  DeviceBuffer d_input(input.size() * sizeof(T));
  d_input.Upload(input.data());
  DeviceBuffer d_permutation(kExpanded * sizeof(int));
  d_permutation.Upload(permuted_row_to_unpermuted_row.data());
  DeviceBuffer d_experts(kExpanded * sizeof(int));
  d_experts.Upload(permuted_row_experts.data());
  DeviceBuffer d_offsets((kExperts + 1) * sizeof(int64_t));
  d_offsets.Upload(expert_first_token_offset.data());

  // Guard rows past the expanded rows and past the padded scaling factors of the last expert.
  const size_t value_bytes = (kExpanded + 4) * kHidden / 2;
  const size_t sf_bytes = (kExpanded + (kExperts + 1) * 128) * kSfPerRow;
  DeviceBuffer reference_values(value_bytes);
  DeviceBuffer reference_sf(sf_bytes);
  DeviceBuffer values(value_bytes);
  DeviceBuffer sf(sf_bytes);
  DeviceBuffer scratch(kTokens * kHidden / 2 +
                       TmaWarpSpecializedGroupedGemmInput::alignToSfDim(kTokens, 128) * kSfPerRow);
  DeviceBuffer weight_block_scale(16);
  for (const DeviceBuffer* buffer : {&reference_values, &reference_sf, &values, &sf, &scratch}) buffer->Fill(0xFF);

  QuantParams quant_params{};
  quant_params.fp4.fc1.weight_block_scale = weight_block_scale.As<TmaWarpSpecializedGroupedGemmInput::NVFP4ElementSF>();
  llm::kernels::cutlass_kernels::expandInputRowsKernelLauncher(
      d_input.As<const T>(), reference_values.As<__nv_fp4_e2m1>(), /*unpermuted_scales=*/nullptr,
      /*permuted_scales=*/nullptr, d_permutation.As<const int>(), kTokens, kHidden, kTopK, kExperts, quant_params,
      /*use_per_expert_act_scale=*/false, d_offsets.As<int64_t>(), reference_sf.As<ElementSF>(), /*input_sf=*/nullptr,
      /*prequant_scales=*/nullptr, /*stream=*/nullptr);
  const ElementSF* scratch_sf = llm::kernels::cutlass_kernels::quantizeRowsNvfp4(
      d_input.As<const T>(), scratch.data, kTokens, kHidden, /*stream=*/nullptr);
  llm::kernels::cutlass_kernels::expandPackedNvfp4Rows(
      scratch.data, scratch_sf, values.data, sf.As<ElementSF>(), d_permutation.As<const int>(),
      d_experts.As<const int>(), d_offsets.As<const int64_t>(), kTokens, kHidden, kExperts, /*stream=*/nullptr);
  CUDA_CALL_THROW(cudaGetLastError());
  CUDA_CALL_THROW(cudaDeviceSynchronize());

  const std::vector<uint8_t> expected_values = reference_values.Download();
  const std::vector<uint8_t> expected_sf = reference_sf.Download();
  bool quantized = false;
  for (int64_t i = 0; i < kExpanded * kHidden / 2; ++i) quantized |= expected_values[i] != 0;
  if (!quantized) {
    GTEST_SKIP() << "The kernels of this build do not convert to FP4 on this device";
  }

  EXPECT_EQ(FirstMismatch(expected_values, values.Download()), -1) << "packed values differ";
  EXPECT_EQ(FirstMismatch(expected_sf, sf.Download()), -1) << "scaling factors differ";

  // The rows that pad an expert to a 128-row tile hold zero scaling factors; the empty experts have none.
  int64_t padding_rows = 0;
  for (int expert = 0; expert < kExperts; ++expert) {
    const int64_t first = expert_first_token_offset[expert];
    const int64_t rows = expert_first_token_offset[expert + 1] - first;
    const int64_t base = TmaWarpSpecializedGroupedGemmInput::alignToSfDim(first + expert * 127, 128) * kSfPerRow;
    for (int64_t row = rows; row < TmaWarpSpecializedGroupedGemmInput::alignToSfDim(rows, 128); ++row, ++padding_rows) {
      for (int64_t block = 0; block < kSfPerRow; ++block) {
        ASSERT_EQ(expected_sf[base + SfByte(row, block, kHidden)], 0) << "expert " << expert << " row " << row;
      }
    }
  }
  EXPECT_EQ(padding_rows, 2 * 127);
}

}  // namespace

TEST(QMoENvfp4ExpandTest, QuantizeOnceMatchesPerCopyExpansionFp16) {
  CompareQuantizeOnceWithPerCopyExpansion<half>([](float x) { return __float2half_rn(x); });
}

TEST(QMoENvfp4ExpandTest, QuantizeOnceMatchesPerCopyExpansionBf16) {
  CompareQuantizeOnceWithPerCopyExpansion<__nv_bfloat16>([](float x) { return __float2bfloat16_rn(x); });
}

}  // namespace onnxruntime::test

#endif  // defined(ENABLE_FP4) && defined(USE_FP4_QMOE)
