// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if defined(ENABLE_FP4) && defined(USE_FP4_QMOE)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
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

// Below SM100 the conversion is compiled out. Where the device and the build have it, the kernels must run.
bool CanConvertToFp4() {
#if defined(HAS_SM100_OR_LATER)
  return llm::common::getSMVersion() >= 100;
#else
  return false;
#endif
}

int64_t FirstMismatch(const std::vector<uint8_t>& expected, const std::vector<uint8_t>& actual) {
  for (size_t i = 0; i < expected.size(); ++i) {
    if (expected[i] != actual[i]) return static_cast<int64_t>(i);
  }
  return -1;
}

// 129 tokens routed to experts 1 and 3 of 4: the experts get 129 rows each, so the expansion covers the second 128-row
// tile of scaling factors, 127 padding rows per expert, empty experts 0 and 2, and a partial tail of the 4-row copy
// (258 rows).
template <typename T>
void CompareExpansions(T (*from_float)(float), int64_t hidden_size) {
  constexpr int64_t kTokens = 129;
  constexpr int kExperts = 4;
  constexpr int kTopK = 2;
  constexpr int64_t kExpanded = kTokens * kTopK;
  const int64_t sf_per_row = hidden_size / 16;

  std::mt19937 rng(20261223);
  std::normal_distribution<float> normal;
  std::vector<T> input(kTokens * hidden_size);
  for (int64_t t = 0; t < kTokens; ++t) {
    const float row_scale = std::exp(2.0f * normal(rng));
    for (int64_t h = 0; h < hidden_size; ++h) input[t * hidden_size + h] = from_float(row_scale * normal(rng));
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
  const size_t value_bytes = (kExpanded + 4) * hidden_size / 2;
  const size_t sf_bytes = (kExpanded + (kExperts + 1) * 128) * sf_per_row;
  DeviceBuffer reference_values(value_bytes);
  DeviceBuffer reference_sf(sf_bytes);
  DeviceBuffer values(value_bytes);
  DeviceBuffer sf(sf_bytes);
  DeviceBuffer scratch(kTokens * hidden_size / 2 +
                       TmaWarpSpecializedGroupedGemmInput::alignToSfDim(kTokens, 128) * sf_per_row);
  DeviceBuffer weight_block_scale(16);
  for (const DeviceBuffer* buffer : {&reference_values, &reference_sf, &values, &sf, &scratch}) buffer->Fill(0xFF);

  QuantParams quant_params{};
  quant_params.fp4.fc1.weight_block_scale = weight_block_scale.As<TmaWarpSpecializedGroupedGemmInput::NVFP4ElementSF>();
  llm::kernels::cutlass_kernels::expandInputRowsKernelLauncher(
      d_input.As<const T>(), reference_values.As<__nv_fp4_e2m1>(), /*unpermuted_scales=*/nullptr,
      /*permuted_scales=*/nullptr, d_permutation.As<const int>(), kTokens, hidden_size, kTopK, kExperts, quant_params,
      /*use_per_expert_act_scale=*/false, d_offsets.As<int64_t>(), reference_sf.As<ElementSF>(), /*input_sf=*/nullptr,
      /*prequant_scales=*/nullptr, /*stream=*/nullptr);
  const ElementSF* scratch_sf = llm::kernels::cutlass_kernels::quantizeRowsNvfp4(
      d_input.As<const T>(), scratch.data, kTokens, hidden_size, /*stream=*/nullptr);
  llm::kernels::cutlass_kernels::expandPackedNvfp4Rows(
      scratch.data, scratch_sf, values.data, sf.As<ElementSF>(), d_permutation.As<const int>(),
      d_experts.As<const int>(), d_offsets.As<const int64_t>(), kTokens, hidden_size, kExperts, /*stream=*/nullptr);
  CUDA_CALL_THROW(cudaGetLastError());
  CUDA_CALL_THROW(cudaDeviceSynchronize());

  const std::vector<uint8_t> expected_values = reference_values.Download();
  const std::vector<uint8_t> expected_sf = reference_sf.Download();
  bool quantized = false;
  for (int64_t i = 0; i < kExpanded * hidden_size / 2; ++i) quantized |= expected_values[i] != 0;
  ASSERT_TRUE(quantized) << "the kernels did not convert to FP4";

  EXPECT_EQ(FirstMismatch(expected_values, values.Download()), -1) << "packed values differ";
  EXPECT_EQ(FirstMismatch(expected_sf, sf.Download()), -1) << "scaling factors differ";

  // Both expansions share the conversion, so compare the scaling factors with the largest values of the blocks as well.
  // They may be on the other side of a tie, because the kernel multiplies by an approximation of 1/6. The rows that pad
  // an expert to a 128-row tile hold zeros; the empty experts have none.
  int64_t padding_rows = 0;
  for (int expert = 0; expert < kExperts; ++expert) {
    const int64_t first = expert_first_token_offset[expert];
    const int64_t rows = expert_first_token_offset[expert + 1] - first;
    const int64_t base = TmaWarpSpecializedGroupedGemmInput::alignToSfDim(first + expert * 127, 128) * sf_per_row;
    for (int64_t row = 0; row < TmaWarpSpecializedGroupedGemmInput::alignToSfDim(rows, 128); ++row) {
      const bool is_padding = row >= rows;
      const int64_t token = is_padding ? 0 : permuted_row_to_unpermuted_row[first + row] % kTokens;
      padding_rows += is_padding ? 1 : 0;
      for (int64_t block = 0; block < sf_per_row; ++block) {
        __nv_fp8_e4m3 factor;
        factor.__x = expected_sf[base + SfByte(row, block, hidden_size)];
        if (is_padding) {
          ASSERT_EQ(factor.__x, 0) << "expert " << expert << " row " << row << " block " << block;
          continue;
        }
        float largest = 0.0f;
        for (int64_t h = block * 16; h < (block + 1) * 16; ++h) {
          largest = std::max(largest, std::fabs(static_cast<float>(input[token * hidden_size + h])));
        }
        // E4M3 saturates at 448. Half of its step is at most a 16th of the value, and 2^-10 for the smallest values.
        const float exact = std::min(largest / 6.0f, 448.0f);
        const float half_step = std::max(exact / 16.0f, 1.0f / 1024.0f);
        ASSERT_NEAR(static_cast<float>(factor), exact, 1.001f * half_step)
            << "expert " << expert << " row " << row << " block " << block;
      }
    }
  }
  EXPECT_EQ(padding_rows, 2 * 127);
}

template <typename T>
void CompareQuantizeOnceWithPerCopyExpansion(T (*from_float)(float)) {
  if (!CanConvertToFp4()) {
    GTEST_SKIP() << "The conversion to FP4 requires SM100 or later, for the device and in the build";
  }
  // Both expansions quantize 256 values per warp and step. All rows but those of 512 values end with a step for a part
  // of a warp: its first 8, 24, 8 and 8 lanes. The last width takes a second pass over the 256 threads of a block.
  for (const int64_t hidden_size : {64, 192, 320, 512, 33 * 64}) {
    SCOPED_TRACE("hidden size " + std::to_string(hidden_size));
    ASSERT_NO_FATAL_FAILURE(CompareExpansions(from_float, hidden_size));
  }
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
