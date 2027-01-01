// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if defined(USE_CUDA)
// Needed for the CUDA_VERSION check below. MatMulBlockQuantizedFp4Weight relies on the NVFP4
// conversion intrinsics that are only available in CUDA 12.8 and newer.
#include <cuda.h>
#include <cuda_runtime_api.h>

#include "contrib_ops/cuda/math/matmul_block_scaled_fp4_tiling.h"
#endif

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "core/graph/model.h"
#include "core/graph/node_attr_utils.h"
#include "core/session/inference_session.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/common/cuda_op_test_utils.h"
#include "test/common/tensor_op_test_utils.h"
#include "test/providers/provider_test_utils.h"
#include "test/unittest_util/conversion.h"
#include "test/unittest_util/framework_test_utils.h"
#include "test/unittest_util/graph_transform_test_builder.h"
#include "test/util/include/default_providers.h"
#include "test/util/include/test_environment.h"
#include "test/util/include/scoped_env_vars.h"

namespace onnxruntime::test {

#if defined(USE_CUDA) && defined(CUDA_VERSION) && CUDA_VERSION >= 12080

// NVFP4 (E2M1) 4-bit magnitude nibble encodings (sign bit is 0x8):
//   +0.0 -> 0x0, +0.5 -> 0x1, +1.0 -> 0x2, +1.5 -> 0x3,
//   +2.0 -> 0x4, +3.0 -> 0x5, +4.0 -> 0x6, +6.0 -> 0x7
// A packed byte holds two values: low nibble is element 2j, high nibble is element 2j+1.
//
// E4M3 (float8e4m3fn) scale byte encodings:
//   1.0 -> 0x38, 2.0 -> 0x40, 0.5 -> 0x30

// A -> [M, K] all ones per row scaled by (m + 1); weights are constant per row, so the
// operator must reproduce Y[m, n] = W_val[n] * sum_k A[m, k].
TEST(MatMulBlockQuantizedFp4WeightOpTest, WeightOnlyBasicFp16) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "CUDA device is required for MatMulBlockQuantizedFp4Weight.";
  }

  constexpr int64_t m = 2;
  constexpr int64_t n = 2;
  constexpr int64_t k = 16;  // one block with block_size == 16

  // Weight row 0 = +1.0 (nibble 0x2 -> byte 0x22), row 1 = +2.0 (nibble 0x4 -> byte 0x44).
  std::vector<uint8_t> b(n * (k / 2));
  for (int64_t j = 0; j < k / 2; ++j) {
    b[0 * (k / 2) + j] = 0x22;
    b[1 * (k / 2) + j] = 0x44;
  }
  // One E4M3 scale per row (single K block), both 1.0.
  std::vector<uint8_t> weight_scale = {0x38, 0x38};
  std::vector<float> weight_scale_2 = {1.0f};

  std::vector<float> a(m * k);
  for (int64_t row = 0; row < m; ++row) {
    for (int64_t col = 0; col < k; ++col) {
      a[row * k + col] = static_cast<float>(row + 1);
    }
  }
  // W[0, :] = 1.0, W[1, :] = 2.0; sum_k A[0, :] = 16, sum_k A[1, :] = 32.
  std::vector<float> expected = {16.0f, 32.0f, 32.0f, 64.0f};

  OpTester test("MatMulBlockQuantizedFp4Weight", 1, onnxruntime::kMSDomain);
  test.AddAttribute<int64_t>("block_size", 16);
  test.AddInput<MLFloat16>("A", {m, k}, FloatsToMLFloat16s(a));
  test.AddInput<uint8_t>("B", {n, k / 2}, b);
  test.AddInput<uint8_t>("weight_scale", {n, 1}, weight_scale);
  test.AddInput<float>("weight_scale_2", {1}, weight_scale_2);
  test.AddOutput<MLFloat16>("Y", {m, n}, FloatsToMLFloat16s(expected));

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCudaExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

// Exercises non-unit per-block E4M3 scales, a global weight_scale_2, negative weights, bias and
// a skipped optional input_scale, with BF16 activations/output.
TEST(MatMulBlockQuantizedFp4WeightOpTest, WeightOnlyScalesBiasBf16) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "CUDA device is required for MatMulBlockQuantizedFp4Weight.";
  }

  constexpr int64_t m = 1;
  constexpr int64_t n = 2;
  constexpr int64_t k = 16;

  // Weight row 0 = +1.0 (0x22), row 1 = -1.0 (nibble 0xA -> byte 0xAA).
  std::vector<uint8_t> b(n * (k / 2));
  for (int64_t j = 0; j < k / 2; ++j) {
    b[0 * (k / 2) + j] = 0x22;
    b[1 * (k / 2) + j] = 0xAA;
  }
  // Row 0 scale = 2.0 (0x40), row 1 scale = 1.0 (0x38).
  std::vector<uint8_t> weight_scale = {0x40, 0x38};
  std::vector<float> weight_scale_2 = {3.0f};

  std::vector<float> a(m * k, 1.0f);
  // W[0, :] = 1.0 * 3.0 * 2.0 = 6.0; W[1, :] = -1.0 * 3.0 * 1.0 = -3.0; sum_k A = 16.
  // Y = {6*16, -3*16} + bias{1, 2} = {97, -46}.
  std::vector<float> bias = {1.0f, 2.0f};
  std::vector<float> expected = {97.0f, -46.0f};

  OpTester test("MatMulBlockQuantizedFp4Weight", 1, onnxruntime::kMSDomain);
  test.AddAttribute<int64_t>("block_size", 16);
  test.AddInput<BFloat16>("A", {m, k}, FloatsToBFloat16s(a));
  test.AddInput<uint8_t>("B", {n, k / 2}, b);
  test.AddInput<uint8_t>("weight_scale", {n, 1}, weight_scale);
  test.AddInput<float>("weight_scale_2", {1}, weight_scale_2);
  test.AddOptionalInputEdge<float>();  // input_scale (skipped)
  test.AddInput<BFloat16>("bias", {n}, FloatsToBFloat16s(bias));
  test.AddOutput<BFloat16>("Y", {m, n}, FloatsToBFloat16s(expected));
  test.SetOutputTolerance(0.5f);

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCudaExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

// Exercises the fused decode GEMV fast path (small M) with a multi-block K (K = 64 == 4 blocks,
// K % 32 == 0), FP16 activations. Weights are constant per row so Y[m, n] = W_val[n] * sum_k A[m, k].
TEST(MatMulBlockQuantizedFp4WeightOpTest, GemvDecodeMultiBlockFp16) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "CUDA device is required for MatMulBlockQuantizedFp4Weight.";
  }

  constexpr int64_t m = 2;
  constexpr int64_t n = 2;
  constexpr int64_t k = 64;  // 4 blocks with block_size == 16, K % 32 == 0 -> GEMV path
  constexpr int64_t k_blocks = k / 16;

  // Weight row 0 = +1.0 (byte 0x22), row 1 = +2.0 (byte 0x44).
  std::vector<uint8_t> b(n * (k / 2));
  for (int64_t j = 0; j < k / 2; ++j) {
    b[0 * (k / 2) + j] = 0x22;
    b[1 * (k / 2) + j] = 0x44;
  }
  // Unit E4M3 scale (0x38 == 1.0) for every block of every row.
  std::vector<uint8_t> weight_scale(n * k_blocks, 0x38);
  std::vector<float> weight_scale_2 = {1.0f};

  std::vector<float> a(m * k);
  for (int64_t row = 0; row < m; ++row) {
    for (int64_t col = 0; col < k; ++col) {
      a[row * k + col] = static_cast<float>(row + 1);
    }
  }
  // W[0, :] = 1.0, W[1, :] = 2.0; sum_k A[0, :] = 64, sum_k A[1, :] = 128.
  std::vector<float> expected = {64.0f, 128.0f, 128.0f, 256.0f};

  OpTester test("MatMulBlockQuantizedFp4Weight", 1, onnxruntime::kMSDomain);
  test.AddAttribute<int64_t>("block_size", 16);
  test.AddInput<MLFloat16>("A", {m, k}, FloatsToMLFloat16s(a));
  test.AddInput<uint8_t>("B", {n, k / 2}, b);
  test.AddInput<uint8_t>("weight_scale", {n, k_blocks}, weight_scale);
  test.AddInput<float>("weight_scale_2", {1}, weight_scale_2);
  test.AddOutput<MLFloat16>("Y", {m, n}, FloatsToMLFloat16s(expected));
  test.SetOutputTolerance(0.5f);

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCudaExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

// Exercises the fused decode GEMV fast path with M == 1, per-block scales, a global weight_scale_2,
// negative weights and bias (BF16). K = 32 == 2 blocks, K % 32 == 0 -> GEMV path.
TEST(MatMulBlockQuantizedFp4WeightOpTest, GemvDecodeScalesBiasBf16) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "CUDA device is required for MatMulBlockQuantizedFp4Weight.";
  }

  constexpr int64_t m = 1;
  constexpr int64_t n = 2;
  constexpr int64_t k = 32;  // 2 blocks with block_size == 16
  constexpr int64_t k_blocks = k / 16;

  // Weight row 0 = +1.0 (0x22), row 1 = -1.0 (nibble 0xA -> byte 0xAA).
  std::vector<uint8_t> b(n * (k / 2));
  for (int64_t j = 0; j < k / 2; ++j) {
    b[0 * (k / 2) + j] = 0x22;
    b[1 * (k / 2) + j] = 0xAA;
  }
  // Row 0 scale = 2.0 (0x40) for both blocks, row 1 scale = 1.0 (0x38) for both blocks.
  std::vector<uint8_t> weight_scale = {0x40, 0x40, 0x38, 0x38};
  std::vector<float> weight_scale_2 = {3.0f};

  std::vector<float> a(m * k, 1.0f);
  // W[0, :] = 1.0 * 3.0 * 2.0 = 6.0; W[1, :] = -1.0 * 3.0 * 1.0 = -3.0; sum_k A = 32.
  // Y = {6*32, -3*32} + bias{1, 2} = {193, -94}.
  std::vector<float> bias = {1.0f, 2.0f};
  std::vector<float> expected = {193.0f, -94.0f};

  OpTester test("MatMulBlockQuantizedFp4Weight", 1, onnxruntime::kMSDomain);
  test.AddAttribute<int64_t>("block_size", 16);
  test.AddInput<BFloat16>("A", {m, k}, FloatsToBFloat16s(a));
  test.AddInput<uint8_t>("B", {n, k / 2}, b);
  test.AddInput<uint8_t>("weight_scale", {n, k_blocks}, weight_scale);
  test.AddInput<float>("weight_scale_2", {1}, weight_scale_2);
  test.AddOptionalInputEdge<float>();  // input_scale (skipped)
  test.AddInput<BFloat16>("bias", {n}, FloatsToBFloat16s(bias));
  test.AddOutput<BFloat16>("Y", {m, n}, FloatsToBFloat16s(expected));
  test.SetOutputTolerance(0.5f);

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCudaExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

// Exercises K that is not a multiple of block_size: K = 24 with block_size == 16 gives
// ceil(K / 16) == 2 scale blocks where the second block only covers 8 of the 16 K elements.
// K % 32 != 0 also forces the reference dequantize + GEMM path instead of the decode GEMV.
TEST(MatMulBlockQuantizedFp4WeightOpTest, PartialTrailingScaleBlockFp16) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "CUDA device is required for MatMulBlockQuantizedFp4Weight.";
  }

  constexpr int64_t m = 1;
  constexpr int64_t n = 2;
  constexpr int64_t k = 24;  // ceil(24 / 16) == 2 blocks; the trailing block holds only 8 elements
  constexpr int64_t k_blocks = 2;

  // Weight row 0 = +1.0 (byte 0x22), row 1 = +2.0 (byte 0x44).
  std::vector<uint8_t> b(n * (k / 2));
  for (int64_t j = 0; j < k / 2; ++j) {
    b[0 * (k / 2) + j] = 0x22;
    b[1 * (k / 2) + j] = 0x44;
  }
  // Row 0: block 0 scale 1.0 (0x38), block 1 scale 2.0 (0x40). Row 1: both blocks 1.0.
  std::vector<uint8_t> weight_scale = {0x38, 0x40, 0x38, 0x38};
  std::vector<float> weight_scale_2 = {1.0f};

  std::vector<float> a(m * k, 1.0f);
  // Y[0, 0] = 16 * (1.0 * 1.0) + 8 * (1.0 * 2.0) = 32.
  // Y[0, 1] = 16 * (2.0 * 1.0) + 8 * (2.0 * 1.0) = 48.
  std::vector<float> expected = {32.0f, 48.0f};

  OpTester test("MatMulBlockQuantizedFp4Weight", 1, onnxruntime::kMSDomain);
  test.AddAttribute<int64_t>("block_size", 16);
  test.AddInput<MLFloat16>("A", {m, k}, FloatsToMLFloat16s(a));
  test.AddInput<uint8_t>("B", {n, k / 2}, b);
  test.AddInput<uint8_t>("weight_scale", {n, k_blocks}, weight_scale);
  test.AddInput<float>("weight_scale_2", {1}, weight_scale_2);
  test.AddOutput<MLFloat16>("Y", {m, n}, FloatsToMLFloat16s(expected));
  test.SetOutputTolerance(0.5f);

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCudaExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

// K = 48 is a multiple of block_size (3 full scale blocks) but not of 32, so the decode GEMV
// (which requires K % 32 == 0) must be skipped even though M is small. Uses per-block scales that
// differ across all three blocks so a wrong ceil(K / block_size) index would change the result.
TEST(MatMulBlockQuantizedFp4WeightOpTest, KMultipleOf16NotOf32Bf16) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "CUDA device is required for MatMulBlockQuantizedFp4Weight.";
  }

  constexpr int64_t m = 1;
  constexpr int64_t n = 1;
  constexpr int64_t k = 48;  // 3 blocks with block_size == 16; 48 % 32 != 0
  constexpr int64_t k_blocks = k / 16;

  // Single weight row, all +1.0 (byte 0x22).
  std::vector<uint8_t> b(n * (k / 2), 0x22);
  // Block scales 1.0 (0x38), 2.0 (0x40), 0.5 (0x30).
  std::vector<uint8_t> weight_scale = {0x38, 0x40, 0x30};
  std::vector<float> weight_scale_2 = {1.0f};

  std::vector<float> a(m * k, 1.0f);
  // Y = 16 * 1.0 + 16 * 2.0 + 16 * 0.5 = 56.
  std::vector<float> expected = {56.0f};

  OpTester test("MatMulBlockQuantizedFp4Weight", 1, onnxruntime::kMSDomain);
  test.AddAttribute<int64_t>("block_size", 16);
  test.AddInput<BFloat16>("A", {m, k}, FloatsToBFloat16s(a));
  test.AddInput<uint8_t>("B", {n, k / 2}, b);
  test.AddInput<uint8_t>("weight_scale", {n, k_blocks}, weight_scale);
  test.AddInput<float>("weight_scale_2", {1}, weight_scale_2);
  test.AddOutput<BFloat16>("Y", {m, n}, FloatsToBFloat16s(expected));
  test.SetOutputTolerance(0.5f);

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCudaExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

// K == 0 reduces to an empty sum: Y must be exactly zero (no uninitialized output) even though
// K % 32 == 0 would otherwise select a fast path. FP16, no bias.
TEST(MatMulBlockQuantizedFp4WeightOpTest, ZeroKNoBiasFp16) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "CUDA device is required for MatMulBlockQuantizedFp4Weight.";
  }

  constexpr int64_t m = 3;
  constexpr int64_t n = 2;

  OpTester test("MatMulBlockQuantizedFp4Weight", 1, onnxruntime::kMSDomain);
  test.AddAttribute<int64_t>("block_size", 16);
  test.AddInput<MLFloat16>("A", {m, 0}, std::vector<MLFloat16>{});
  test.AddInput<uint8_t>("B", {n, 0}, std::vector<uint8_t>{});
  test.AddInput<uint8_t>("weight_scale", {n, 0}, std::vector<uint8_t>{});
  test.AddInput<float>("weight_scale_2", {1}, std::vector<float>{1.0f});
  test.AddOutput<MLFloat16>("Y", {m, n}, FloatsToMLFloat16s(std::vector<float>(m * n, 0.0f)));

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCudaExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

// K == 0 with a bias: Y must be the broadcast bias row. BF16.
TEST(MatMulBlockQuantizedFp4WeightOpTest, ZeroKWithBiasBf16) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "CUDA device is required for MatMulBlockQuantizedFp4Weight.";
  }

  constexpr int64_t m = 2;
  constexpr int64_t n = 3;

  std::vector<float> bias = {1.0f, -2.0f, 0.5f};
  std::vector<float> expected = {1.0f, -2.0f, 0.5f, 1.0f, -2.0f, 0.5f};

  OpTester test("MatMulBlockQuantizedFp4Weight", 1, onnxruntime::kMSDomain);
  test.AddAttribute<int64_t>("block_size", 16);
  test.AddInput<BFloat16>("A", {m, 0}, std::vector<BFloat16>{});
  test.AddInput<uint8_t>("B", {n, 0}, std::vector<uint8_t>{});
  test.AddInput<uint8_t>("weight_scale", {n, 0}, std::vector<uint8_t>{});
  test.AddInput<float>("weight_scale_2", {1}, std::vector<float>{1.0f});
  test.AddOptionalInputEdge<float>();  // input_scale (skipped)
  test.AddInput<BFloat16>("bias", {n}, FloatsToBFloat16s(bias));
  test.AddOutput<BFloat16>("Y", {m, n}, FloatsToBFloat16s(expected));

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCudaExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

// Exercises the row-tiled GEMV (RowsPerBlock > 1). The tiling is only selected when the column
// grid (ceil(N / 8) blocks) already covers a full wave of SMs, so N must be large: N = 2048 gives
// 256 column blocks, which is above the SM count of every current device. Weights and per-block
// scales vary by column and A varies by row so that a mis-indexed row or column is caught.
//
// The M values sweep every tile the launcher can pick: 2 and 4 are exact tiles, 3 and 5 are ragged
// (gridDim.y == 2 with a partly out-of-range last block, whose extra rows are clamped and dropped).
// All expected values are multiples of K below 1024, hence exact in both FP16 and BF16.
namespace {

constexpr int64_t kRowTiledN = 2048;

// Weight row `col` is +1.0 (byte 0x22) or +2.0 (byte 0x44); its E4M3 block scale is 2.0 (0x40)
// on every third row and 1.0 (0x38) elsewhere.
float RowTiledWeightValue(int64_t col) { return (col % 2 == 0) ? 1.0f : 2.0f; }
float RowTiledScaleValue(int64_t col) { return (col % 3 == 0) ? 2.0f : 1.0f; }

void MakeRowTiledWeights(int64_t n, int64_t k, int64_t k_blocks,
                         std::vector<uint8_t>& b, std::vector<uint8_t>& weight_scale) {
  b.assign(n * (k / 2), 0);
  weight_scale.assign(n * k_blocks, 0);
  for (int64_t col = 0; col < n; ++col) {
    const uint8_t byte = (RowTiledWeightValue(col) == 1.0f) ? 0x22 : 0x44;
    for (int64_t j = 0; j < k / 2; ++j) {
      b[col * (k / 2) + j] = byte;
    }
    const uint8_t s = (RowTiledScaleValue(col) == 2.0f) ? 0x40 : 0x38;
    for (int64_t blk = 0; blk < k_blocks; ++blk) {
      weight_scale[col * k_blocks + blk] = s;
    }
  }
}

// A[row, :] = row + 1, so Y[row, col] = W[col] * S[col] * K * (row + 1).
void MakeRowTiledActivationsAndExpected(int64_t m, int64_t n, int64_t k,
                                        std::vector<float>& a, std::vector<float>& expected) {
  a.assign(m * k, 0.0f);
  expected.assign(m * n, 0.0f);
  for (int64_t row = 0; row < m; ++row) {
    for (int64_t col = 0; col < k; ++col) {
      a[row * k + col] = static_cast<float>(row + 1);
    }
    for (int64_t col = 0; col < n; ++col) {
      expected[row * n + col] = RowTiledWeightValue(col) * RowTiledScaleValue(col) *
                                static_cast<float>(k) * static_cast<float>(row + 1);
    }
  }
}

}  // namespace

TEST(MatMulBlockQuantizedFp4WeightOpTest, GemvDecodeRowTiledFp16) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "CUDA device is required for MatMulBlockQuantizedFp4Weight.";
  }

  constexpr int64_t n = kRowTiledN;
  constexpr int64_t k = 64;
  constexpr int64_t k_blocks = k / 16;

  std::vector<uint8_t> b, weight_scale;
  MakeRowTiledWeights(n, k, k_blocks, b, weight_scale);
  const std::vector<float> weight_scale_2 = {1.0f};

  for (int m_val : {2, 3, 4, 5}) {
    const int64_t m = m_val;
    SCOPED_TRACE("M = " + std::to_string(m));
    std::vector<float> a, expected;
    MakeRowTiledActivationsAndExpected(m, n, k, a, expected);

    OpTester test("MatMulBlockQuantizedFp4Weight", 1, onnxruntime::kMSDomain);
    test.AddAttribute<int64_t>("block_size", 16);
    test.AddInput<MLFloat16>("A", {m, k}, FloatsToMLFloat16s(a));
    test.AddInput<uint8_t>("B", {n, k / 2}, b);
    test.AddInput<uint8_t>("weight_scale", {n, k_blocks}, weight_scale);
    test.AddInput<float>("weight_scale_2", {1}, weight_scale_2);
    test.AddOutput<MLFloat16>("Y", {m, n}, FloatsToMLFloat16s(expected));
    test.SetOutputTolerance(0.5f);

    std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
    execution_providers.push_back(DefaultCudaExecutionProvider());
    test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
  }
}

TEST(MatMulBlockQuantizedFp4WeightOpTest, GemvDecodeRowTiledBf16) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "CUDA device is required for MatMulBlockQuantizedFp4Weight.";
  }

  constexpr int64_t n = kRowTiledN;
  constexpr int64_t k = 32;
  constexpr int64_t k_blocks = k / 16;

  std::vector<uint8_t> b, weight_scale;
  MakeRowTiledWeights(n, k, k_blocks, b, weight_scale);
  const std::vector<float> weight_scale_2 = {1.0f};

  for (int m_val : {2, 3, 4, 5}) {
    const int64_t m = m_val;
    SCOPED_TRACE("M = " + std::to_string(m));
    std::vector<float> a, expected;
    MakeRowTiledActivationsAndExpected(m, n, k, a, expected);

    OpTester test("MatMulBlockQuantizedFp4Weight", 1, onnxruntime::kMSDomain);
    test.AddAttribute<int64_t>("block_size", 16);
    test.AddInput<BFloat16>("A", {m, k}, FloatsToBFloat16s(a));
    test.AddInput<uint8_t>("B", {n, k / 2}, b);
    test.AddInput<uint8_t>("weight_scale", {n, k_blocks}, weight_scale);
    test.AddInput<float>("weight_scale_2", {1}, weight_scale_2);
    test.AddOutput<BFloat16>("Y", {m, n}, FloatsToBFloat16s(expected));
    test.SetOutputTolerance(0.5f);

    std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
    execution_providers.push_back(DefaultCudaExecutionProvider());
    test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
  }
}

// Exercises the tensor-core GEMV sub-path (mma.m16n8k16), which the launcher selects on SM80+
// when K is a multiple of 128. None of the tests above reach it (they use K = 32/64).
//
// That path permutes the K axis so every lane's loads are contiguous, and folds the per-block
// E4M3 scale into the decoded weight instead of flushing the accumulator per block. A K
// permutation applied consistently to both operands is a no-op, so to catch an *inconsistent*
// one the weight, the block scales and the activation must all vary along K -- a uniform
// weight (as in the row-tiled tests above) would pass even with a broken k mapping.
//
// The shapes cover: a ragged N that is not a multiple of the 16-column warp tile, single and
// multi window K (128 -> 1 window, 256 -> 2, 512 -> 4, 2048 -> 16, 2304 -> 18), including exact
// and ragged KSplit = 16 reductions, and an N large enough that the launcher picks the wide
// ColTiles = 4 / KSplit = 2 shape rather than the column-starved KSplit ladder.
namespace {

// FP4 codes cycling along K: +1.0, -2.0, +0.5, +1.5 (E2M1 codes 0x2, 0xC, 0x1, 0x3). Negative
// values exercise the sign path of the prmt-based decode.
constexpr uint8_t kMmaCodes[4] = {0x2, 0xC, 0x1, 0x3};
constexpr float kMmaValues[4] = {1.0f, -2.0f, 0.5f, 1.5f};

// The column rotates the cycle so neighbouring output columns are not interchangeable.
int MmaCodeIndex(int64_t col, int64_t kk) { return static_cast<int>((kk + col) & 3); }

// Block scale alternates 1.0 (E4M3 0x38) and 2.0 (0x40) along both K and N.
float MmaScaleValue(int64_t col, int64_t blk) { return ((col + blk) % 2 == 0) ? 1.0f : 2.0f; }
uint8_t MmaScaleByte(int64_t col, int64_t blk) { return ((col + blk) % 2 == 0) ? 0x38u : 0x40u; }

float MmaActValue(int64_t row, int64_t kk) { return static_cast<float>((kk % 4) + 1 + row); }

// Every product is a multiple of 0.5 and every partial sum stays far below 2^23, so the fp32
// reference below is exact and independent of summation order -- the kernel's permuted, split-K
// accumulation must match it bit for bit before the final cast to the output type.
void MakeMmaCase(int64_t m, int64_t n, int64_t k,
                 std::vector<uint8_t>& b, std::vector<uint8_t>& weight_scale,
                 std::vector<float>& a, std::vector<float>& expected) {
  const int64_t k_blocks = k / 16;
  b.assign(n * (k / 2), 0);
  weight_scale.assign(n * k_blocks, 0);
  for (int64_t col = 0; col < n; ++col) {
    for (int64_t kk = 0; kk < k; kk += 2) {
      const uint8_t lo = kMmaCodes[MmaCodeIndex(col, kk)];
      const uint8_t hi = kMmaCodes[MmaCodeIndex(col, kk + 1)];
      b[col * (k / 2) + kk / 2] = static_cast<uint8_t>(lo | (hi << 4));
    }
    for (int64_t blk = 0; blk < k_blocks; ++blk) {
      weight_scale[col * k_blocks + blk] = MmaScaleByte(col, blk);
    }
  }

  a.assign(m * k, 0.0f);
  for (int64_t row = 0; row < m; ++row) {
    for (int64_t kk = 0; kk < k; ++kk) {
      a[row * k + kk] = MmaActValue(row, kk);
    }
  }

  expected.assign(m * n, 0.0f);
  for (int64_t row = 0; row < m; ++row) {
    for (int64_t col = 0; col < n; ++col) {
      float sum = 0.0f;
      for (int64_t kk = 0; kk < k; ++kk) {
        sum += kMmaValues[MmaCodeIndex(col, kk)] * MmaScaleValue(col, kk / 16) *
               MmaActValue(row, kk);
      }
      expected[row * n + col] = sum;
    }
  }
}

struct MmaShape {
  int64_t n;
  int64_t k;
};

// N = 8704 gives 544 column tiles and exercises a large, ragged grid. N = 36 leaves 4 columns in
// the last 16-column tile, which is the only way to make a lane's *low* column fall out of range
// (N = 40 only exercises the high column), so it covers the lo_ok == false predication.
constexpr MmaShape kMmaShapes[] = {
    {36, 128}, {40, 128}, {512, 256}, {2048, 512}, {512, 2048}, {512, 2304}, {8704, 256}};

}  // namespace

TEST(MatMulBlockQuantizedFp4WeightOpTest, GemvTensorCoreTilesFp16) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "CUDA device is required for MatMulBlockQuantizedFp4Weight.";
  }

  for (const auto& shape : kMmaShapes) {
    // 1-8 use one row tile, 9-16 two and 17-32 four. M=33 and 64 exercise a partial and full
    // second launch, respectively; odd values leave masked rows that must not be written.
    for (int m_val : {1, 3, 4, 8, 9, 16, 17, 32, 33, 64}) {
      const int64_t m = m_val;
      const int64_t n = shape.n;
      const int64_t k = shape.k;
      SCOPED_TRACE("N = " + std::to_string(n) + ", K = " + std::to_string(k) +
                   ", M = " + std::to_string(m));

      std::vector<uint8_t> b, weight_scale;
      std::vector<float> a, expected;
      MakeMmaCase(m, n, k, b, weight_scale, a, expected);

      OpTester test("MatMulBlockQuantizedFp4Weight", 1, onnxruntime::kMSDomain);
      test.AddAttribute<int64_t>("block_size", 16);
      test.AddInput<MLFloat16>("A", {m, k}, FloatsToMLFloat16s(a));
      test.AddInput<uint8_t>("B", {n, k / 2}, b);
      test.AddInput<uint8_t>("weight_scale", {n, k / 16}, weight_scale);
      test.AddInput<float>("weight_scale_2", {1}, {1.0f});
      test.AddOutput<MLFloat16>("Y", {m, n}, FloatsToMLFloat16s(expected));
      test.SetOutputTolerance(0.5f);

      std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
      execution_providers.push_back(DefaultCudaExecutionProvider());
      test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
    }
  }
}

TEST(MatMulBlockQuantizedFp4WeightOpTest, GemvTensorCoreTilesBf16) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "CUDA device is required for MatMulBlockQuantizedFp4Weight.";
  }

  constexpr int64_t n = 512;
  constexpr int64_t k = 256;

  for (int m_val : {1, 4, 8, 16, 32, 33, 64}) {
    const int64_t m = m_val;
    SCOPED_TRACE("M = " + std::to_string(m));

    std::vector<uint8_t> b, weight_scale;
    std::vector<float> a, expected;
    MakeMmaCase(m, n, k, b, weight_scale, a, expected);

    // Per-column bias, folded in by the kernel's store.
    std::vector<float> bias(n);
    for (int64_t col = 0; col < n; ++col) {
      bias[col] = static_cast<float>((col % 5) - 2);
      for (int64_t row = 0; row < m; ++row) {
        expected[row * n + col] += bias[col];
      }
    }

    OpTester test("MatMulBlockQuantizedFp4Weight", 1, onnxruntime::kMSDomain);
    test.AddAttribute<int64_t>("block_size", 16);
    test.AddInput<BFloat16>("A", {m, k}, FloatsToBFloat16s(a));
    test.AddInput<uint8_t>("B", {n, k / 2}, b);
    test.AddInput<uint8_t>("weight_scale", {n, k / 16}, weight_scale);
    test.AddInput<float>("weight_scale_2", {1}, {1.0f});
    test.AddOptionalInputEdge<float>();  // input_scale (skipped)
    test.AddInput<BFloat16>("bias", {n}, FloatsToBFloat16s(bias));
    test.AddOutput<BFloat16>("Y", {m, n}, FloatsToBFloat16s(expected));
    test.SetOutputTolerance(0.5f);

    std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
    execution_providers.push_back(DefaultCudaExecutionProvider());
    test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
  }
}

namespace {

// Every code, and scales of every size including subnormal ones, below scale_limit: the default 0x48 is 4 and 0x7F takes
// every finite scale up to 448. The products are summed in double precision.
void MakeRandomCase(int64_t m, int64_t n, int64_t k, std::vector<uint8_t>& b, std::vector<uint8_t>& weight_scale,
                    std::vector<float>& a, std::vector<double>& product, float global_scale, bool negative_scales = false,
                    uint32_t scale_limit = 0x48) {
  constexpr float kMagnitudes[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  std::mt19937 rng(static_cast<uint32_t>(m * 131 + n * 7 + k));
  b.resize(n * k / 2);
  for (uint8_t& codes : b) codes = static_cast<uint8_t>(rng());
  weight_scale.resize(n * k / 16);
  for (uint8_t& scale : weight_scale) scale = static_cast<uint8_t>(rng() % scale_limit);
  if (negative_scales) {
    for (size_t i = 0; i < weight_scale.size(); i += 3) weight_scale[i] |= 0x80;
  }
  a.resize(m * k);
  std::normal_distribution<float> normal;
  for (float& x : a) x = BFloat16(normal(rng)).ToFloat();
  // One column of weights at a time: the large cases have hundreds of MB of weights in double precision.
  std::vector<double> weights(k);
  product.assign(m * n, 0.0);
  for (int64_t col = 0; col < n; ++col) {
    for (int64_t kk = 0; kk < k; ++kk) {
      const int code = (b[(col * k + kk) / 2] >> (4 * (kk & 1))) & 15;
      const int scale = weight_scale[(col * k + kk) / 16];
      const int exponent = (scale >> 3) & 15;
      const double s = exponent != 0 ? std::ldexp(1.0 + (scale & 7) / 8.0, exponent - 7) : std::ldexp((scale & 7) / 8.0, -6);
      weights[kk] = ((code & 8) != 0) != ((scale & 0x80) != 0) ? -s : s;
      weights[kk] *= kMagnitudes[code & 7] * global_scale;
    }
    for (int64_t row = 0; row < m; ++row) {
      double sum = 0.0;
      for (int64_t kk = 0; kk < k; ++kk) sum += weights[kk] * a[row * k + kk];
      product[row * n + col] = sum;
    }
  }
}

std::vector<float> ToFloats(const std::vector<double>& values) {
  std::vector<float> floats(values.size());
  std::transform(values.begin(), values.end(), floats.begin(), [](double x) { return static_cast<float>(x); });
  return floats;
}

// The codes of B in the order of weight_prepacked = 1, field by field as the operator schema describes it.
std::vector<uint8_t> PrepackCodes(const std::vector<uint8_t>& b, int64_t n, int64_t k) {
  std::vector<uint8_t> packed(b.size(), 0);
  for (int64_t row = 0; row < n; ++row) {
    for (int64_t word = 0; word < k / 8; ++word) {
      const int64_t source = row * k / 2 + word * 4;
      const int64_t target = row / 4 * (2 * k) + word / 16 * 256 + row % 4 * 64 + word % 16 * 4;
      for (int field = 0; field < 16; ++field) {
        const int from = field % 2 == 0 ? field / 2 : field / 2 + 8;
        packed[target + field / 4] |= static_cast<uint8_t>(((b[source + from / 4] >> (2 * (from % 4))) & 3) << (2 * (field % 4)));
      }
    }
  }
  return packed;
}

}  // namespace

// The kernel for up to 16 rows, for each of its tile configurations: narrow columns, wide tiles, K split over a thread block
// cluster for a deep K and for a mid-sized N. Scales of both signs.
TEST(MatMulBlockQuantizedFp4WeightOpTest, DecodeRows) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "CUDA device is required for MatMulBlockQuantizedFp4Weight.";
  }
  constexpr float kGlobalScale = 0.0123f;
  for (const auto& [n, k] : std::vector<std::pair<int64_t, int64_t>>{{48, 384}, {96, 1280}, {128, 16384}, {8192, 4224}, {32768, 128}, {65536, 128}}) {
    for (const auto& [m, fp16] : std::vector<std::pair<int64_t, bool>>{{1, false}, {7, false}, {8, false}, {9, false}, {16, false}, {9, true}}) {
      if (n * k > 10'000'000 && m != 9) continue;
      SCOPED_TRACE("N = " + std::to_string(n) + ", K = " + std::to_string(k) + ", M = " + std::to_string(m) + (fp16 ? ", FP16" : ""));
      std::vector<uint8_t> b, weight_scale;
      std::vector<float> a;
      std::vector<double> product;
      MakeRandomCase(m, n, k, b, weight_scale, a, product, kGlobalScale, /*negative_scales=*/true);
      const std::vector<float> expected = ToFloats(product);

      OpTester test("MatMulBlockQuantizedFp4Weight", 1, onnxruntime::kMSDomain);
      if (fp16) {
        test.AddInput<MLFloat16>("A", {m, k}, FloatsToMLFloat16s(a));
      } else {
        test.AddInput<BFloat16>("A", {m, k}, FloatsToBFloat16s(a));
      }
      test.AddInput<uint8_t>("B", {n, k / 2}, b, /*is_initializer=*/true);
      test.AddInput<uint8_t>("weight_scale", {n, k / 16}, weight_scale, /*is_initializer=*/true);
      test.AddInput<float>("weight_scale_2", {1}, {kGlobalScale}, /*is_initializer=*/true);
      if (fp16) {
        test.AddOutput<MLFloat16>("Y", {m, n}, FloatsToMLFloat16s(expected));
      } else {
        test.AddOutput<BFloat16>("Y", {m, n}, FloatsToBFloat16s(expected));
      }
      test.SetOutputTolerance(1e-5f, 1.0f / 128);

      std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
      execution_providers.push_back(DefaultCudaExecutionProvider());
      test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
    }
  }
}

// Prepacked codes in the decode kernel for up to 32 rows, with the tile configurations of narrow columns, wide tiles, a deep K and
// a mid-sized N, and in the dequantized GEMM: more rows, a bias or FP16 activations.
TEST(MatMulBlockQuantizedFp4WeightOpTest, PrepackedWeights) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "CUDA device is required for MatMulBlockQuantizedFp4Weight.";
  }
  constexpr float kGlobalScale = 0.0123f;
  enum Variant { kBf16,
                 kBf16Bias,
                 kFp16 };
  for (const auto& [n, k] : std::vector<std::pair<int64_t, int64_t>>{{48, 384}, {96, 1280}, {128, 16384}, {8192, 4224}, {32768, 128}}) {
    for (const auto& [m, variant] : std::vector<std::pair<int64_t, Variant>>{
             {1, kBf16}, {8, kBf16}, {9, kBf16}, {16, kBf16}, {19, kBf16}, {24, kBf16}, {25, kBf16}, {32, kBf16}, {40, kBf16}, {130, kBf16}, {3, kBf16Bias}, {3, kFp16}}) {
      if (n * k > 10'000'000 && m != 9 && m != 19 && m != 25) continue;
      // A BF16 GEMM rounds sums over so many products by more than the tolerance, on SM 8.6 more than on SM 9.0.
      if (k == 16384 && (m > 128 || variant == kBf16Bias)) continue;
      SCOPED_TRACE("N = " + std::to_string(n) + ", K = " + std::to_string(k) + ", M = " + std::to_string(m) +
                   ", variant " + std::to_string(variant));
      std::vector<uint8_t> b, weight_scale;
      std::vector<float> a;
      std::vector<double> product;
      MakeRandomCase(m, n, k, b, weight_scale, a, product, kGlobalScale);
      std::vector<float> expected = ToFloats(product);
      const std::vector<float> bias(n, 1.5f);
      if (variant == kBf16Bias) {
        for (float& y : expected) y += 1.5f;
      }

      OpTester test("MatMulBlockQuantizedFp4Weight", 1, onnxruntime::kMSDomain);
      test.AddAttribute<int64_t>("weight_prepacked", 1);
      if (variant == kFp16) {
        test.AddInput<MLFloat16>("A", {m, k}, FloatsToMLFloat16s(a));
      } else {
        test.AddInput<BFloat16>("A", {m, k}, FloatsToBFloat16s(a));
      }
      test.AddInput<uint8_t>("B", {n, k / 2}, PrepackCodes(b, n, k), /*is_initializer=*/true);
      test.AddInput<uint8_t>("weight_scale", {n, k / 16}, weight_scale, /*is_initializer=*/true);
      test.AddInput<float>("weight_scale_2", {1}, {kGlobalScale}, /*is_initializer=*/true);
      if (variant == kBf16Bias) {
        test.AddOptionalInputEdge<float>();  // input_scale
        test.AddInput<BFloat16>("bias", {n}, FloatsToBFloat16s(bias));
      }
      if (variant == kFp16) {
        test.AddOutput<MLFloat16>("Y", {m, n}, FloatsToMLFloat16s(expected));
      } else {
        test.AddOutput<BFloat16>("Y", {m, n}, FloatsToBFloat16s(expected));
      }
      // The dequantized weights are rounded to the activation type.
      test.SetOutputTolerance(m > 4 * 32 || variant != kBf16 ? 0.02f : 1e-5f, 1.0f / 128);

      std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
      execution_providers.push_back(DefaultCudaExecutionProvider());
      test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
    }
  }
}

// Rows for the decode kernel (16), the older GEMV (20) and the dequantized GEMM (70), and all of them with prepacked weights, in
// BF16 and FP16, and a shape for which the decode kernel splits K over a thread block cluster on SM 9.0 and newer.
TEST(MatMulBlockQuantizedFp4WeightOpTest, SwiGluActivation) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "CUDA device is required for MatMulBlockQuantizedFp4Weight.";
  }
  struct Case {
    int64_t n, k, m;
    bool prepacked, fp16;
  };
  constexpr float kGlobalScale = 0.0625f;
  for (const Case& c : std::vector<Case>{{192, 256, 5, false, false},
                                         {192, 256, 16, false, false},
                                         {192, 256, 20, false, false},
                                         {192, 256, 70, false, false},
                                         {192, 256, 5, true, false},
                                         {192, 256, 16, true, false},
                                         {192, 256, 20, true, false},
                                         {192, 256, 30, true, false},
                                         {192, 256, 70, true, false},
                                         {192, 256, 130, true, false},
                                         {192, 256, 5, false, true},
                                         {192, 256, 16, false, true},
                                         {192, 256, 70, false, true},
                                         {192, 256, 5, true, true},
                                         {192, 256, 130, true, true},
                                         {8192, 4224, 9, false, false},
                                         {8192, 4224, 16, false, false},
                                         {8192, 4224, 9, true, false},
                                         {8192, 4224, 16, true, false}}) {
    const int64_t n = c.n, k = c.k, m = c.m;
    SCOPED_TRACE("N = " + std::to_string(n) + ", K = " + std::to_string(k) + ", M = " + std::to_string(m) +
                 (c.prepacked ? ", prepacked" : "") + (c.fp16 ? ", FP16" : ""));
    std::vector<uint8_t> b, weight_scale;
    std::vector<float> a;
    std::vector<double> product;
    MakeRandomCase(m, n, k, b, weight_scale, a, product, kGlobalScale);
    if (c.prepacked) b = PrepackCodes(b, n, k);
    std::vector<float> expected(m * n / 2);
    for (int64_t row = 0; row < m; ++row) {
      for (int64_t col = 0; col < n / 2; ++col) {
        const double* block = product.data() + row * n + col / 4 * 8 + col % 4;
        expected[row * n / 2 + col] = static_cast<float>(block[0] / (1.0 + std::exp(-block[0])) * block[4]);
      }
    }

    OpTester test("MatMulBlockQuantizedFp4Weight", 1, onnxruntime::kMSDomain);
    test.AddAttribute<std::string>("activation", "swiglu");
    test.AddAttribute<int64_t>("weight_prepacked", c.prepacked ? 1 : 0);
    if (c.fp16) {
      test.AddInput<MLFloat16>("A", {m, k}, FloatsToMLFloat16s(a));
    } else {
      test.AddInput<BFloat16>("A", {m, k}, FloatsToBFloat16s(a));
    }
    test.AddInput<uint8_t>("B", {n, k / 2}, b, /*is_initializer=*/true);
    test.AddInput<uint8_t>("weight_scale", {n, k / 16}, weight_scale, /*is_initializer=*/true);
    test.AddInput<float>("weight_scale_2", {1}, {kGlobalScale}, /*is_initializer=*/true);
    if (c.fp16) {
      test.AddOutput<MLFloat16>("Y", {m, n / 2}, FloatsToMLFloat16s(expected));
    } else {
      test.AddOutput<BFloat16>("Y", {m, n / 2}, FloatsToBFloat16s(expected));
    }
    test.SetOutputTolerance(1e-3f, 0.03f);  // three BF16 roundings

    std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
    execution_providers.push_back(DefaultCudaExecutionProvider());
    test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
  }
}

// Block scales up to the largest E4M3 value, 448, in the decode kernel with plain BF16, plain FP16 and prepacked codes.
TEST(MatMulBlockQuantizedFp4WeightOpTest, DecodeLargeScales) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "CUDA device is required for MatMulBlockQuantizedFp4Weight.";
  }
  constexpr float kGlobalScale = 0.0123f;
  for (const auto& [n, k] : std::vector<std::pair<int64_t, int64_t>>{{96, 1280}, {8192, 4224}}) {
    for (const auto& [m, prepacked, fp16] : std::vector<std::tuple<int64_t, bool, bool>>{
             {1, false, false}, {9, false, false}, {9, false, true}, {9, true, false}, {40, true, false}}) {
      SCOPED_TRACE("N = " + std::to_string(n) + ", K = " + std::to_string(k) + ", M = " + std::to_string(m) +
                   (prepacked ? ", prepacked" : "") + (fp16 ? ", FP16" : ""));
      std::vector<uint8_t> b, weight_scale;
      std::vector<float> a;
      std::vector<double> product;
      // Prepacked scales are positive. 7680 or more random scales below 0x7F include 0x7E, 448.
      MakeRandomCase(m, n, k, b, weight_scale, a, product, kGlobalScale, /*negative_scales=*/!prepacked, /*scale_limit=*/0x7F);
      ASSERT_NE(std::find(weight_scale.begin(), weight_scale.end(), 0x7E), weight_scale.end());
      const std::vector<float> expected = ToFloats(product);

      OpTester test("MatMulBlockQuantizedFp4Weight", 1, onnxruntime::kMSDomain);
      test.AddAttribute<int64_t>("weight_prepacked", prepacked ? 1 : 0);
      if (fp16) {
        test.AddInput<MLFloat16>("A", {m, k}, FloatsToMLFloat16s(a));
      } else {
        test.AddInput<BFloat16>("A", {m, k}, FloatsToBFloat16s(a));
      }
      // Weights that are not constant keep other kernels for constant weights from taking the product.
      test.AddInput<uint8_t>("B", {n, k / 2}, prepacked ? PrepackCodes(b, n, k) : b, /*is_initializer=*/false);
      test.AddInput<uint8_t>("weight_scale", {n, k / 16}, weight_scale, /*is_initializer=*/true);
      test.AddInput<float>("weight_scale_2", {1}, {kGlobalScale}, /*is_initializer=*/true);
      if (fp16) {
        test.AddOutput<MLFloat16>("Y", {m, n}, FloatsToMLFloat16s(expected));
      } else {
        test.AddOutput<BFloat16>("Y", {m, n}, FloatsToBFloat16s(expected));
      }
      // The outputs reach hundreds, and the order in which the float sums run depends on the tiles of the device: an output that
      // cancels to near zero can differ by far more than 1e-5. Bound the absolute error relative to the size of the outputs.
      double square_sum = 0.0;
      for (const double y : product) square_sum += y * y;
      test.SetOutputTolerance(static_cast<float>(std::sqrt(square_sum / product.size()) / 65536), 1.0f / 128);

      std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
      execution_providers.push_back(DefaultCudaExecutionProvider());
      test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
    }
  }
}

namespace {

// Y = A B for M = 1, N = 48, K = 128, unit codes, the block scales `scales` and the global scale `global_scale`.
void RunDecodeCase(const std::vector<float>& a, const std::vector<uint8_t>& scales, float global_scale, bool prepacked,
                   bool fp16, const std::vector<float>& expected) {
  constexpr int64_t m = 1, n = 48, k = 128;
  const std::vector<uint8_t> b(n * k / 2, 0x22);  // 1.0
  OpTester test("MatMulBlockQuantizedFp4Weight", 1, onnxruntime::kMSDomain);
  test.AddAttribute<int64_t>("weight_prepacked", prepacked ? 1 : 0);
  if (fp16) {
    test.AddInput<MLFloat16>("A", {m, k}, FloatsToMLFloat16s(a));
  } else {
    test.AddInput<BFloat16>("A", {m, k}, FloatsToBFloat16s(a));
  }
  test.AddInput<uint8_t>("B", {n, k / 2}, prepacked ? PrepackCodes(b, n, k) : b, /*is_initializer=*/false);
  test.AddInput<uint8_t>("weight_scale", {n, k / 16}, scales, /*is_initializer=*/true);
  test.AddInput<float>("weight_scale_2", {1}, {global_scale}, /*is_initializer=*/true);
  if (fp16) {
    test.AddOutput<MLFloat16>("Y", {m, n}, FloatsToMLFloat16s(expected));
  } else {
    test.AddOutput<BFloat16>("Y", {m, n}, FloatsToBFloat16s(expected));
  }
  // The checker of BF16 outputs does not look at the outputs where it expects NaN.
  test.SetCustomOutputVerifier([expected, fp16](const std::vector<OrtValue>& fetches, const std::string&) {
    ASSERT_EQ(fetches.size(), 1u);
    const Tensor& y = fetches[0].Get<Tensor>();
    ASSERT_EQ(static_cast<size_t>(y.Shape().Size()), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
      const float actual = fp16 ? y.Data<MLFloat16>()[i].ToFloat() : y.Data<BFloat16>()[i].ToFloat();
      if (std::isnan(expected[i])) {
        EXPECT_TRUE(std::isnan(actual)) << "column " << i << ": " << actual;
      } else {
        EXPECT_EQ(expected[i], actual) << "column " << i;
      }
    }
  });

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCudaExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

}  // namespace

// The E4M3 NaNs 0x7F and 0xFF make the outputs of their columns NaN, as they do in the dequantized GEMM.
TEST(MatMulBlockQuantizedFp4WeightOpTest, DecodeNanScales) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "CUDA device is required for MatMulBlockQuantizedFp4Weight.";
  }
  constexpr int64_t n = 48, k = 128;
  for (const auto& [prepacked, fp16] : std::vector<std::pair<bool, bool>>{{false, false}, {false, true}, {true, false}, {true, true}}) {
    SCOPED_TRACE(std::string(prepacked ? "prepacked" : "plain") + (fp16 ? ", FP16" : ", BF16"));
    std::vector<uint8_t> scales(n * k / 16, 0x38);  // 1.0
    std::vector<float> expected(n, static_cast<float>(k));
    scales[5 * k / 16 + 2] = 0x7F;
    expected[5] = std::numeric_limits<float>::quiet_NaN();
    if (!prepacked) {  // Prepacked scales are positive.
      scales[7 * k / 16] = 0xFF;
      expected[7] = std::numeric_limits<float>::quiet_NaN();
    }
    RunDecodeCase(std::vector<float>(k, 1.0f), scales, 1.0f, prepacked, fp16, expected);
  }
}

// A product in range with a global scale of 2^121: the prepacked codes carry a factor of 256 that must not be applied to it first.
TEST(MatMulBlockQuantizedFp4WeightOpTest, DecodeExtremeGlobalScale) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "CUDA device is required for MatMulBlockQuantizedFp4Weight.";
  }
  constexpr int64_t n = 48, k = 128;
  for (const bool prepacked : {false, true}) {
    SCOPED_TRACE(prepacked ? "prepacked" : "plain");
    std::vector<float> a(k, 0.0f);
    a[0] = std::ldexp(1.0f, -110);
    RunDecodeCase(a, std::vector<uint8_t>(n * k / 16, 0x38), std::ldexp(1.0f, 121), prepacked, /*fp16=*/false,
                  std::vector<float>(n, 2048.0f));
  }
}

// The dequantized GEMM in several slices of columns, the last one narrower, with and without `swiglu`.
TEST(MatMulBlockQuantizedFp4WeightOpTest, DequantizedGemmSlices) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "CUDA device is required for MatMulBlockQuantizedFp4Weight.";
  }
  constexpr int64_t n = 320, k = 256;
  // Slices of 128, 128 and 64 columns.
  ScopedEnvironmentVariables slices({{"ORT_FP4_DEQUANT_SLICE_ELEMENTS", std::to_string(128 * k)}});
  constexpr float kGlobalScale = 0.0625f;
  // 70 rows are past the GEMV kernels of plain codes and 130 past the decode kernel of prepacked codes.
  for (const auto& [m, prepacked, swiglu] : std::vector<std::tuple<int64_t, bool, bool>>{
           {70, false, false}, {70, false, true}, {130, true, false}, {130, true, true}}) {
    SCOPED_TRACE("M = " + std::to_string(m) + (prepacked ? ", prepacked" : "") + (swiglu ? ", swiglu" : ""));
    std::vector<uint8_t> b, weight_scale;
    std::vector<float> a;
    std::vector<double> product;
    MakeRandomCase(m, n, k, b, weight_scale, a, product, kGlobalScale);
    const int64_t out_n = swiglu ? n / 2 : n;
    std::vector<float> expected(m * out_n);
    for (int64_t row = 0; row < m; ++row) {
      for (int64_t col = 0; col < out_n; ++col) {
        if (swiglu) {
          const double* block = product.data() + row * n + col / 4 * 8 + col % 4;
          expected[row * out_n + col] = static_cast<float>(block[0] / (1.0 + std::exp(-block[0])) * block[4]);
        } else {
          expected[row * out_n + col] = static_cast<float>(product[row * n + col]);
        }
      }
    }

    OpTester test("MatMulBlockQuantizedFp4Weight", 1, onnxruntime::kMSDomain);
    if (swiglu) test.AddAttribute<std::string>("activation", "swiglu");
    test.AddAttribute<int64_t>("weight_prepacked", prepacked ? 1 : 0);
    test.AddInput<BFloat16>("A", {m, k}, FloatsToBFloat16s(a));
    test.AddInput<uint8_t>("B", {n, k / 2}, prepacked ? PrepackCodes(b, n, k) : b, /*is_initializer=*/false);
    test.AddInput<uint8_t>("weight_scale", {n, k / 16}, weight_scale, /*is_initializer=*/true);
    test.AddInput<float>("weight_scale_2", {1}, {kGlobalScale}, /*is_initializer=*/true);
    test.AddOutput<BFloat16>("Y", {m, out_n}, FloatsToBFloat16s(expected));
    test.SetOutputTolerance(0.02f, 0.03f);  // the dequantized weights and the products are rounded to BF16

    std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
    execution_providers.push_back(DefaultCudaExecutionProvider());
    test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
  }
}

TEST(MatMulBlockQuantizedFp4WeightOpTest, GemvTensorCoreQwenTilingBoundaries) {
  struct Case {
    int64_t n;
    int64_t k;
    int k_split;
    int col_tiles;
  };
  constexpr int sm_count = 132;
  const Case cases[] = {
      {64 * sm_count, 5120, 2, 1},        // 4 waves of single-column blocks, ordinary reduction
      {64 * sm_count, 8192, 8, 1},        // same grid, long reduction retains KSplit 8
      {512 * sm_count, 512, 2, 4},        // 8 waves of four-column blocks
      {64 * sm_count - 16, 2048, 16, 1},  // just below 4 single-column waves
  };

  for (const Case& shape : cases) {
    SCOPED_TRACE("N = " + std::to_string(shape.n) + ", K = " + std::to_string(shape.k));
    const auto config = onnxruntime::contrib::cuda::PickFp4MmaConfig(
        1, static_cast<int>(shape.n), static_cast<int>(shape.k), sm_count, 9, 0);
    EXPECT_EQ(config.k_split, shape.k_split);
    EXPECT_EQ(config.col_tiles, shape.col_tiles);
  }
}

TEST(MatMulBlockQuantizedFp4WeightOpTest, GemvTensorCoreSm121Tiling) {
  struct Case {
    int m;
    int n;
    int k;
    int sm_count;
    int compute_capability_major;
    int compute_capability_minor;
    int k_split;
    int col_tiles;
  };
  const Case cases[] = {
      {1, 17408, 5120, 48, 12, 1, 16, 1},
      {16, 5120, 17408, 48, 12, 1, 16, 1},
      {17, 17408, 5120, 48, 12, 1, 2, 4},  // M=17 retains the generic selector.
      {32, 17408, 5120, 48, 12, 1, 2, 4},  // M=32 retains the generic selector.
      {32, 5120, 17408, 48, 12, 1, 8, 1},  // M=32 retains the generic selector.
      {1, 17408, 1024, 48, 12, 1, 2, 4},   // Short reductions retain the generic selector.
      {1, 17408, 2048, 48, 12, 1, 2, 4},   // The SM121 override starts at 40 K windows.
      {1, 7168, 5120, 48, 12, 1, 2, 1},    // Narrow attention grids retain the generic selector.
      {1, 5120, 7168, 48, 12, 1, 2, 1},    // Narrow attention grids retain the generic selector.
      {1, 5120, 8192, 48, 12, 1, 8, 1},    // 64-window narrow grids retain the generic selector.
      {1, 5120, 9216, 48, 12, 1, 8, 1},    // 72-window narrow grids retain the generic selector.
      {1, 5120, 16256, 48, 12, 1, 8, 1},   // 127-window narrow grids retain the generic selector.
      {1, 5120, 16384, 48, 12, 1, 16, 1},  // The narrow-grid override starts at 128 windows.
      {1, 24512, 5120, 48, 12, 1, 16, 1},  // Just below eight wide-grid waves uses the override.
      {1, 24576, 5120, 48, 12, 1, 2, 4},   // Eight wide-grid waves retain the generic selector.
      {1, 248320, 5120, 48, 12, 1, 2, 4},  // Wide output grids retain the generic selector.
      {1, 17408, 5120, 47, 12, 1, 2, 4},   // Other SM counts retain the generic selector.
      {1, 17408, 5120, 49, 12, 1, 2, 4},   // Other SM counts retain the generic selector.
      {1, 17408, 5120, 64, 12, 1, 2, 4},   // Other SM counts retain the generic selector.
      {1, 17408, 5120, 65, 12, 1, 2, 4},   // Other SM counts retain the generic selector.
      {1, 17408, 5120, 132, 12, 1, 2, 1},  // Large SM121 devices retain the generic selector.
      {1, 17408, 5120, 36, 12, 0, 2, 4},   // SM120 retains the generic selector.
      {1, 5120, 17408, 36, 12, 0, 8, 1},   // SM120 retains the generic selector.
      {1, 17408, 5120, 48, 9, 0, 2, 4},    // The override is limited to SM121.
  };

  for (const Case& shape : cases) {
    SCOPED_TRACE("M = " + std::to_string(shape.m) +
                 ", N = " + std::to_string(shape.n) +
                 ", K = " + std::to_string(shape.k) +
                 ", SMs = " + std::to_string(shape.sm_count) +
                 ", CC = " + std::to_string(shape.compute_capability_major) + "." +
                 std::to_string(shape.compute_capability_minor));
    const auto config = onnxruntime::contrib::cuda::PickFp4MmaConfig(
        shape.m, shape.n, shape.k, shape.sm_count,
        shape.compute_capability_major, shape.compute_capability_minor);
    EXPECT_EQ(config.k_split, shape.k_split);
    EXPECT_EQ(config.col_tiles, shape.col_tiles);
  }
}

// Lane-ownership probe for the tensor-core path.
//
// The tests above sum over the whole K axis, so a wrong lane -> (row, column) mapping could in
// principle still land on a plausible value. Here the activation is one-hot, which collapses
// Y[row, col] to a single decoded weight times its block scale, and the probe offset differs per
// row. Both the weight code and the block scale cycle modulo 3 along N, so the two columns a lane
// owns (g and g + 8, which differ by 8 == 2 mod 3) never carry the same value, and every one of
// the 8 rows produces a different value in a given column. Any swap of the mma ownership -- rows
// 2t / 2t + 1 against columns g / g + 8, or the activation row against the output column -- shows
// up as a mismatch instead of cancelling out.
namespace {

// E2M1 codes +1.0, -2.0, +0.5 and their values.
constexpr uint8_t kProbeCodes[3] = {0x2, 0xC, 0x1};
constexpr float kProbeValues[3] = {1.0f, -2.0f, 0.5f};
// E4M3 scale bytes 1.0, 4.0, 16.0 and their values. The 3 x 3 weight-times-scale products are all
// distinct, so no two (row, column) mappings can produce the same output value.
constexpr uint8_t kProbeScaleBytes[3] = {0x38, 0x48, 0x58};
constexpr float kProbeScaleValues[3] = {1.0f, 4.0f, 16.0f};

int ProbeIndex(int64_t col, int64_t x) { return static_cast<int>((col + x) % 3); }

}  // namespace

TEST(MatMulBlockQuantizedFp4WeightOpTest, GemvTensorCoreLaneOwnershipFp16) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "CUDA device is required for MatMulBlockQuantizedFp4Weight.";
  }

  constexpr int64_t m = 8;    // full mma N extent: output rows 2t and 2t + 1 for every t
  constexpr int64_t n = 40;   // ragged: the last 16-column tile has only its low half in range
  constexpr int64_t k = 128;  // one K window
  constexpr int64_t k_blocks = k / 16;

  std::vector<uint8_t> b(n * (k / 2), 0);
  std::vector<uint8_t> weight_scale(n * k_blocks, 0);
  for (int64_t col = 0; col < n; ++col) {
    for (int64_t kk = 0; kk < k; kk += 2) {
      const uint8_t lo = kProbeCodes[ProbeIndex(col, kk)];
      const uint8_t hi = kProbeCodes[ProbeIndex(col, kk + 1)];
      b[col * (k / 2) + kk / 2] = static_cast<uint8_t>(lo | (hi << 4));
    }
    for (int64_t blk = 0; blk < k_blocks; ++blk) {
      weight_scale[col * k_blocks + blk] = kProbeScaleBytes[ProbeIndex(col, blk)];
    }
  }

  // Row `row` probes K offset 11 * row. The eight (code index, scale-block index) pairs that
  // produces are all different, and each row lands in a different 32-element lane slice of the
  // window, so no two rows can be confused for one another.
  std::vector<float> a(m * k, 0.0f);
  std::vector<float> expected(m * n, 0.0f);
  for (int64_t row = 0; row < m; ++row) {
    const int64_t kk = 11 * row;
    a[row * k + kk] = 1.0f;
    for (int64_t col = 0; col < n; ++col) {
      expected[row * n + col] =
          kProbeValues[ProbeIndex(col, kk)] * kProbeScaleValues[ProbeIndex(col, kk / 16)];
    }
  }

  OpTester test("MatMulBlockQuantizedFp4Weight", 1, onnxruntime::kMSDomain);
  test.AddAttribute<int64_t>("block_size", 16);
  test.AddInput<MLFloat16>("A", {m, k}, FloatsToMLFloat16s(a));
  test.AddInput<uint8_t>("B", {n, k / 2}, b);
  test.AddInput<uint8_t>("weight_scale", {n, k_blocks}, weight_scale);
  test.AddInput<float>("weight_scale_2", {1}, {1.0f});
  test.AddOutput<MLFloat16>("Y", {m, n}, FloatsToMLFloat16s(expected));
  test.SetOutputTolerance(0.01f);

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCudaExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

// ---------------------------------------------------------------------------
// Prefill dequantize + cuBLAS path.
//
// LaunchDequantizeNvFp4 picks DequantizeNvFp4Vec8Kernel when K % 8 == 0 and block_size is even,
// and the scalar DequantizeNvFp4Kernel otherwise. The cases below cover both sides of that guard;
// every one uses a block_size other than 16, which the decode GEMV does not handle, so the dequant
// actually runs regardless of M.
// ---------------------------------------------------------------------------

// Vectorized path: K % 8 == 0, even block_size, scale boundaries inside every 8-element chunk,
// and a negative weight row so the sign bit of the packed nibble is exercised.
TEST(MatMulBlockQuantizedFp4WeightOpTest, PrefillDequantVectorizedFp16) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "CUDA device is required for MatMulBlockQuantizedFp4Weight.";
  }

  constexpr int64_t m = 16;  // > kGemvMaxM (8), so the dequant + cuBLAS path runs
  constexpr int64_t n = 3;
  constexpr int64_t k = 24;
  constexpr int64_t block_size = 6;
  constexpr int64_t k_blocks = k / block_size;

  // Row 0 = +1.0 (0x22), row 1 = +2.0 (0x44), row 2 = -1.5 (sign 0x8 | 0x3 -> 0xBB).
  std::vector<uint8_t> b(n * (k / 2));
  for (int64_t j = 0; j < k / 2; ++j) {
    b[0 * (k / 2) + j] = 0x22;
    b[1 * (k / 2) + j] = 0x44;
    b[2 * (k / 2) + j] = 0xBB;
  }
  // E4M3 scale bytes 0.5, 1.0, 2.0, and 4.0 arranged differently in each weight row.
  std::vector<uint8_t> weight_scale = {
      0x38, 0x40, 0x30, 0x48,
      0x40, 0x30, 0x48, 0x38,
      0x30, 0x48, 0x38, 0x40};
  std::vector<float> weight_scale_2 = {1.0f};

  std::vector<float> a(m * k);
  for (int64_t row = 0; row < m; ++row) {
    for (int64_t col = 0; col < k; ++col) {
      a[row * k + col] = static_cast<float>((row + 1) * (col + 1));
    }
  }
  constexpr float weight_values[] = {1.0f, 2.0f, -1.5f};
  constexpr float scale_values[][k_blocks] = {
      {1.0f, 2.0f, 0.5f, 4.0f},
      {2.0f, 0.5f, 4.0f, 1.0f},
      {0.5f, 4.0f, 1.0f, 2.0f}};
  std::vector<float> expected(m * n, 0.0f);
  for (int64_t row = 0; row < m; ++row) {
    for (int64_t col = 0; col < n; ++col) {
      for (int64_t kk = 0; kk < k; ++kk) {
        expected[row * n + col] +=
            a[row * k + kk] * weight_values[col] * scale_values[col][kk / block_size];
      }
    }
  }

  OpTester test("MatMulBlockQuantizedFp4Weight", 1, onnxruntime::kMSDomain);
  test.AddAttribute<int64_t>("block_size", block_size);
  test.AddInput<MLFloat16>("A", {m, k}, FloatsToMLFloat16s(a));
  test.AddInput<uint8_t>("B", {n, k / 2}, b);
  test.AddInput<uint8_t>("weight_scale", {n, k_blocks}, weight_scale);
  test.AddInput<float>("weight_scale_2", {1}, weight_scale_2);
  test.AddOutput<MLFloat16>("Y", {m, n}, FloatsToMLFloat16s(expected));
  test.SetOutputTolerance(0.5f);

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCudaExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

// Vectorized path with BF16, a bias, a non-unit weight_scale_2, and M = 9 to pin the boundary
// just above the decode GEMV cutoff.
TEST(MatMulBlockQuantizedFp4WeightOpTest, PrefillDequantVectorizedBiasBf16) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "CUDA device is required for MatMulBlockQuantizedFp4Weight.";
  }

  constexpr int64_t m = 9;  // kGemvMaxM + 1
  constexpr int64_t n = 2;
  constexpr int64_t k = 64;
  constexpr int64_t k_blocks = k / 16;

  // Row 0 = +1.0 (0x22), row 1 = -2.0 (sign 0x8 | 0x4 -> 0xCC).
  std::vector<uint8_t> b(n * (k / 2));
  for (int64_t j = 0; j < k / 2; ++j) {
    b[0 * (k / 2) + j] = 0x22;
    b[1 * (k / 2) + j] = 0xCC;
  }
  // Row 0 blocks {1.0, 2.0, 1.0, 2.0}, row 1 all 1.0.
  std::vector<uint8_t> weight_scale = {0x38, 0x40, 0x38, 0x40, 0x38, 0x38, 0x38, 0x38};
  std::vector<float> weight_scale_2 = {0.5f};
  std::vector<float> bias = {1.0f, 2.0f};

  std::vector<float> a(m * k, 1.0f);
  // Y[r, 0] = 16 * 0.5 * (1 + 2 + 1 + 2) + 1 = 48 + 1 = 49.
  // Y[r, 1] = 16 * 0.5 * 4 * (-2) + 2 = -64 + 2 = -62.
  std::vector<float> expected(m * n);
  for (int64_t row = 0; row < m; ++row) {
    expected[row * n + 0] = 49.0f;
    expected[row * n + 1] = -62.0f;
  }

  OpTester test("MatMulBlockQuantizedFp4Weight", 1, onnxruntime::kMSDomain);
  test.AddAttribute<int64_t>("block_size", 16);
  test.AddInput<BFloat16>("A", {m, k}, FloatsToBFloat16s(a));
  test.AddInput<uint8_t>("B", {n, k / 2}, b);
  test.AddInput<uint8_t>("weight_scale", {n, k_blocks}, weight_scale);
  test.AddInput<float>("weight_scale_2", {1}, weight_scale_2);
  test.AddOptionalInputEdge<float>();  // input_scale
  test.AddInput<BFloat16>("bias", {n}, FloatsToBFloat16s(bias));
  test.AddOutput<BFloat16>("Y", {m, n}, FloatsToBFloat16s(expected));
  test.SetOutputTolerance(0.5f);

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCudaExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

// Scalar fallback: K % 8 == 0 but block_size is odd, so the two nibbles of a packed byte can land
// in different scale blocks. The vectorized kernel assumes they never do, so it must be skipped.
// Blocks are [0,5) [5,10) [10,15) [15,16) with scales 1.0, 2.0, 0.5, 1.0.
TEST(MatMulBlockQuantizedFp4WeightOpTest, PrefillDequantOddBlockSizeFp16) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "CUDA device is required for MatMulBlockQuantizedFp4Weight.";
  }

  constexpr int64_t m = 10;  // > kGemvMaxM
  constexpr int64_t n = 1;
  constexpr int64_t k = 16;
  constexpr int64_t block_size = 5;
  constexpr int64_t k_blocks = 4;  // ceil(16 / 5)

  std::vector<uint8_t> b(n * (k / 2), 0x22);  // all +1.0
  std::vector<uint8_t> weight_scale = {0x38, 0x40, 0x30, 0x38};
  std::vector<float> weight_scale_2 = {1.0f};

  std::vector<float> a(m * k, 1.0f);
  // Y = 5 * 1.0 + 5 * 2.0 + 5 * 0.5 + 1 * 1.0 = 18.5.
  std::vector<float> expected(m * n, 18.5f);

  OpTester test("MatMulBlockQuantizedFp4Weight", 1, onnxruntime::kMSDomain);
  test.AddAttribute<int64_t>("block_size", block_size);
  test.AddInput<MLFloat16>("A", {m, k}, FloatsToMLFloat16s(a));
  test.AddInput<uint8_t>("B", {n, k / 2}, b);
  test.AddInput<uint8_t>("weight_scale", {n, k_blocks}, weight_scale);
  test.AddInput<float>("weight_scale_2", {1}, weight_scale_2);
  test.AddOutput<MLFloat16>("Y", {m, n}, FloatsToMLFloat16s(expected));
  test.SetOutputTolerance(0.5f);

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCudaExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

// Scalar fallback: K % 8 != 0, so a thread cannot own an aligned 8-element chunk.
TEST(MatMulBlockQuantizedFp4WeightOpTest, PrefillDequantKNotMultipleOf8Bf16) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "CUDA device is required for MatMulBlockQuantizedFp4Weight.";
  }

  constexpr int64_t m = 12;  // > kGemvMaxM
  constexpr int64_t n = 2;
  constexpr int64_t k = 12;  // 12 % 8 == 4
  constexpr int64_t block_size = 4;
  constexpr int64_t k_blocks = k / block_size;

  // Row 0 = +1.0 (0x22), row 1 = +0.5 (0x11).
  std::vector<uint8_t> b(n * (k / 2));
  for (int64_t j = 0; j < k / 2; ++j) {
    b[0 * (k / 2) + j] = 0x22;
    b[1 * (k / 2) + j] = 0x11;
  }
  // Row 0 blocks {1.0, 2.0, 1.0}, row 1 all 1.0.
  std::vector<uint8_t> weight_scale = {0x38, 0x40, 0x38, 0x38, 0x38, 0x38};
  std::vector<float> weight_scale_2 = {1.0f};

  std::vector<float> a(m * k, 1.0f);
  // Y[r, 0] = 4 * (1*1 + 1*2 + 1*1) = 16. Y[r, 1] = 4 * 3 * 0.5 = 6.
  std::vector<float> expected(m * n);
  for (int64_t row = 0; row < m; ++row) {
    expected[row * n + 0] = 16.0f;
    expected[row * n + 1] = 6.0f;
  }

  OpTester test("MatMulBlockQuantizedFp4Weight", 1, onnxruntime::kMSDomain);
  test.AddAttribute<int64_t>("block_size", block_size);
  test.AddInput<BFloat16>("A", {m, k}, FloatsToBFloat16s(a));
  test.AddInput<uint8_t>("B", {n, k / 2}, b);
  test.AddInput<uint8_t>("weight_scale", {n, k_blocks}, weight_scale);
  test.AddInput<float>("weight_scale_2", {1}, weight_scale_2);
  test.AddOutput<BFloat16>("Y", {m, n}, FloatsToBFloat16s(expected));
  test.SetOutputTolerance(0.5f);

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCudaExecutionProvider());
  test.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
}

// Constant weights large enough to stream from memory take the TMA kernels of SM 12.x: up to 16 rows in the type of the
// activations, 17 to 64 rows with two or three NVFP4 values per activation (`terms`), and prompts with one or two
// (`input_terms`). Other devices compute the same product on their own routes. A third of the block scales are negative,
// which the default layout allows, and the terms keep activations far outside the range `input_scale` was calibrated for.
TEST(MatMulBlockQuantizedFp4WeightOpTest, LargeConstantWeights) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "CUDA device is required for MatMulBlockQuantizedFp4Weight.";
  }

  constexpr int64_t n = 4096;
  constexpr int64_t k = 6144;
  constexpr float kMagnitudes[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  constexpr float kTensorScale = 0.001f;
  std::mt19937 rng(20261227u);
  std::vector<uint8_t> b(n * k / 2);
  for (auto& byte : b) byte = static_cast<uint8_t>(rng() & 0xFFu);
  std::vector<uint8_t> weight_scale(n * k / 16);
  for (auto& s : weight_scale) s = static_cast<uint8_t>(0x30 + rng() % 0x10 + (rng() % 3 == 0 ? 0x80 : 0));  // +-0.5 to 1.875
  const auto weight = [&](int64_t row, int64_t col) {
    const uint8_t byte = b[row * (k / 2) + col / 2];
    const int code = (col & 1) != 0 ? byte >> 4 : byte & 15;
    const uint8_t s = weight_scale[row * (k / 16) + col / 16];
    const float scale = std::ldexp((s & 0x80) != 0 ? -1.0f : 1.0f, ((s >> 3) & 15) - 7) * (1.0f + static_cast<float>(s & 7) / 8.0f);
    return ((code & 8) != 0 ? -kMagnitudes[code & 7] : kMagnitudes[code & 7]) * scale * kTensorScale;
  };
  std::vector<float> dequantized(n * k);
  for (int64_t row = 0; row < n; ++row) {
    for (int64_t col = 0; col < k; ++col) dequantized[row * k + col] = weight(row, col);
  }

  std::normal_distribution<float> normal;
  const auto run = [&](int64_t m, bool swiglu, int64_t input_terms, int64_t terms, double max_error, float magnitude = 1.0f,
                      float input_scale = 6.0f / 2688.0f) {
    SCOPED_TRACE(MakeString("M=", m, " swiglu=", swiglu, " input_terms=", input_terms, " terms=", terms,
                            " magnitude=", magnitude, " input_scale=", input_scale));
    std::vector<float> values(m * k);
    for (auto& v : values) v = normal(rng) * magnitude;
    const std::vector<BFloat16> a = FloatsToBFloat16s(values);
    const int64_t n_out = swiglu ? n / 2 : n;
    OpTester test("MatMulBlockQuantizedFp4Weight", 1, onnxruntime::kMSDomain);
    test.AddAttribute<int64_t>("block_size", 16);
    test.AddAttribute<int64_t>("input_terms", input_terms);
    test.AddAttribute<int64_t>("terms", terms);
    if (swiglu) test.AddAttribute<std::string>("activation", "swiglu");
    test.AddInput<BFloat16>("A", {m, k}, a);
    test.AddInput<uint8_t>("B", {n, k / 2}, b, /*is_initializer=*/true);
    test.AddInput<uint8_t>("weight_scale", {n, k / 16}, weight_scale, /*is_initializer=*/true);
    test.AddInput<float>("weight_scale_2", {1}, {kTensorScale}, /*is_initializer=*/true);
    test.AddInput<float>("input_scale", {1}, {input_scale}, /*is_initializer=*/true);
    test.AddOutput<BFloat16>("Y", {m, n_out}, std::vector<BFloat16>(m * n_out));
    test.SetCustomOutputVerifier([&](const std::vector<OrtValue>& fetches, const std::string&) {
      const auto& out = fetches[0].Get<Tensor>();
      ASSERT_EQ(out.Shape(), TensorShape({m, n_out}));
      const auto product = [&](int64_t row, int64_t col) {
        float sum = 0.0f;
        for (int64_t i = 0; i < k; ++i) sum += a[row * k + i].ToFloat() * dequantized[col * k + i];
        return sum;
      };
      // Every row and a stride of the columns that visits each position of a tile.
      double error = 0.0;
      double reference = 0.0;
      for (int64_t row = 0; row < m; ++row) {
        for (int64_t col = (row * 7) % 33; col < n_out; col += 33) {
          float want;
          if (swiglu) {
            const float gate = BFloat16(product(row, col / 4 * 8 + col % 4)).ToFloat();
            want = gate / (1.0f + std::exp(-gate)) * BFloat16(product(row, col / 4 * 8 + 4 + col % 4)).ToFloat();
          } else {
            want = product(row, col);
          }
          const double difference = out.Data<BFloat16>()[row * n_out + col].ToFloat() - want;
          error += difference * difference;
          reference += static_cast<double>(want) * want;
        }
      }
      EXPECT_LT(std::sqrt(error / reference), max_error);
    });
    SessionOptions options;
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsCudaMatMulFp4W4A4Prefill, "1"));
    std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
    execution_providers.push_back(DefaultCudaExecutionProvider());
    test.Run(options, OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
  };

  for (const bool swiglu : {false, true}) {
    for (const int64_t m : {1, 7, 16, 17, 32, 45, 64}) run(m, swiglu, 1, 3, 0.008);
    for (const int64_t m : {17, 32, 64}) run(m, swiglu, 1, 2, 0.02);
    run(300, swiglu, 1, 3, 0.2);
    run(300, swiglu, 2, 3, 0.02);
  }
  // Rows that the product encodes set the unit of their block scales themselves: neither large values clip nor small ones
  // vanish.
  for (const float magnitude : {1e3f, 1e-6f}) {
    run(32, false, 1, 3, 0.008, magnitude);
    run(64, true, 1, 3, 0.008, magnitude);
  }
  // An input_scale that is not a positive normal number gives its place to 1.
  run(300, false, 1, 3, 0.2, 1.0f, 0.0f);
  run(300, false, 1, 3, 0.2, 1.0f, -1.0f);
}

// GatedMlpBlockQuantizedFp4Weight is a gate/up and a down MatMulBlockQuantizedFp4Weight, and products give the same result
// when the norm before them hands over its output in NVFP4 values. 1 and 65 rows have no such values, 2 to 64 rows take
// tiles of 16, 32, 48 and 64 rows on SM 12.x.
TEST(MatMulBlockQuantizedFp4WeightOpTest, GatedMlpAndEncodedActivations) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "CUDA device is required for MatMulBlockQuantizedFp4Weight.";
  }
  constexpr int64_t kHidden = 2048;
  constexpr int64_t kIntermediate = 6144;
  std::mt19937 rng(20261228u);
  const auto random_bytes = [&](int64_t count, int low, int range) {
    std::vector<uint8_t> bytes(count);
    for (auto& b : bytes) b = static_cast<uint8_t>(low + rng() % range);
    return bytes;
  };
  const auto gate_up_b = random_bytes(kIntermediate * kHidden, 0, 256);
  const auto gate_up_scale = random_bytes(2 * kIntermediate * kHidden / 16, 0x30, 0x10);
  const auto down_b = random_bytes(kHidden * kIntermediate / 2, 0, 256);
  const auto down_scale = random_bytes(kHidden * kIntermediate / 16, 0x30, 0x10);

  for (const int64_t terms : {2, 3}) {
    Model model("gated_mlp", false, ModelMetaData(), PathString(), IOnnxRuntimeOpSchemaRegistryList(),
                {{kOnnxDomain, 21}, {kMSDomain, 1}}, {}, DefaultLoggingManager().DefaultLogger());
    auto& graph = model.MainGraph();
    ModelTestBuilder builder(graph);
    const auto attribute = [](const char* name, int64_t value) {
      return std::pair<const std::string, ONNX_NAMESPACE::AttributeProto>(name, utils::MakeAttribute(name, value));
    };
    ONNX_NAMESPACE::TypeProto activation_type;
    activation_type.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16);
    activation_type.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_param("rows");
    activation_type.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(kHidden);
    auto* x = &graph.GetOrCreateNodeArg("x", &activation_type);
    auto* none = builder.MakeEmptyInput();
    auto* norm_scale = builder.MakeInitializer<float>({kHidden}, std::vector<float>(kHidden, 1.0f));
    std::vector<NodeArg*> gate_up{builder.MakeInitializer<uint8_t>({2 * kIntermediate, kHidden / 2}, gate_up_b),
                                  builder.MakeInitializer<uint8_t>({2 * kIntermediate, kHidden / 16}, gate_up_scale),
                                  builder.MakeInitializer<float>({}, {0.002f}),
                                  builder.MakeInitializer<float>({}, {6.0f / 2688.0f})};
    std::vector<NodeArg*> down{builder.MakeInitializer<uint8_t>({kHidden, kIntermediate / 2}, down_b),
                               builder.MakeInitializer<uint8_t>({kHidden, kIntermediate / 16}, down_scale),
                               builder.MakeInitializer<float>({}, {0.002f}),
                               builder.MakeInitializer<float>({}, {24.0f / 2688.0f})};
    const auto inputs = [](NodeArg* a, const std::vector<NodeArg*>& first, const std::vector<NodeArg*>& second = {},
                           const std::vector<NodeArg*>& third = {}) {
      std::vector<NodeArg*> all{a};
      for (const auto* part : {&first, &second, &third}) all.insert(all.end(), part->begin(), part->end());
      return all;
    };
    auto* y = builder.MakeIntermediate();
    auto* encoded = builder.MakeIntermediate();
    const NodeAttributes norm_attributes{attribute("terms", terms)};
    builder.AddNode("SandwichNorm", {x, none, norm_scale, none, gate_up[3]}, {y, none, encoded}, kMSDomain, &norm_attributes);

    const NodeAttributes product_attributes{attribute("block_size", 16), attribute("terms", terms)};
    NodeAttributes swiglu_attributes = product_attributes;
    swiglu_attributes["activation"] = utils::MakeAttribute("activation", std::string("swiglu"));
    std::vector<NodeArg*> outputs;
    const auto add = [&](const char* op, const std::vector<NodeArg*>& in, const NodeAttributes& attributes) {
      outputs.push_back(builder.MakeOutput());
      builder.AddNode(op, in, {outputs.back()}, kMSDomain, &attributes);
      return outputs.back();
    };
    constexpr const char* kProduct = "MatMulBlockQuantizedFp4Weight";
    constexpr const char* kMlp = "GatedMlpBlockQuantizedFp4Weight";
    auto* product = add(kProduct, inputs(y, gate_up), swiglu_attributes);
    add(kProduct, inputs(y, gate_up, {none, encoded}), swiglu_attributes);
    add(kProduct, inputs(product, down), product_attributes);
    add(kMlp, inputs(y, gate_up, down), product_attributes);
    add(kMlp, inputs(y, gate_up, down, {encoded}), product_attributes);
    builder.SetGraphOutputs();
    ASSERT_STATUS_OK(graph.Resolve());
    std::stringstream stream;
    ASSERT_TRUE(model.ToProto().SerializeToOstream(&stream));
    InferenceSession session(SessionOptions{}, GetEnvironment());
    ASSERT_STATUS_OK(session.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
    ASSERT_STATUS_OK(session.Load(stream));
    ASSERT_STATUS_OK(session.Initialize());

    std::vector<std::string> names;
    for (const auto* output : outputs) names.push_back(output->Name());
    std::normal_distribution<float> normal;
    for (const int64_t rows : {1, 2, 16, 17, 32, 45, 64, 65}) {
      std::vector<float> values(rows * kHidden);
      for (auto& v : values) v = normal(rng);
      OrtValue feed;
      CreateMLValue<BFloat16>(TestCPUExecutionProvider()->CreatePreferredAllocators()[0], {rows, kHidden},
                              FloatsToBFloat16s(values), &feed);
      std::vector<OrtValue> fetches;
      ASSERT_STATUS_OK(session.Run(RunOptions{}, NameMLValMap{{"x", feed}}, names, &fetches));
      const auto difference = [&](size_t actual, size_t expected) {
        const auto a = fetches[actual].Get<Tensor>().DataAsSpan<BFloat16>();
        const auto e = fetches[expected].Get<Tensor>().DataAsSpan<BFloat16>();
        EXPECT_EQ(a.size(), e.size());
        double error = 0.0, reference = 0.0;
        for (size_t i = 0; i < std::min(a.size(), e.size()); ++i) {
          error += std::pow(static_cast<double>(a[i].ToFloat()) - e[i].ToFloat(), 2);
          reference += std::pow(static_cast<double>(e[i].ToFloat()), 2);
        }
        EXPECT_GT(reference, 0.0);
        return std::sqrt(error / reference);
      };
      SCOPED_TRACE(MakeString("terms=", terms, " rows=", rows));
      const double max_error = terms == 2 ? 0.03 : 0.012;
      EXPECT_LT(difference(1, 0), max_error);
      EXPECT_LT(difference(3, 2), max_error);
      EXPECT_LT(difference(4, 2), max_error);
    }
  }
}

#endif  // USE_CUDA && defined(CUDA_VERSION) && CUDA_VERSION >= 12080

}  // namespace onnxruntime::test
