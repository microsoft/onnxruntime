// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if !defined(ORT_MINIMAL_BUILD) && defined(USE_CUDA)

#include <cstdint>
#include <vector>

#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/common/cuda_op_test_utils.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/default_providers.h"

namespace onnxruntime {
namespace test {
namespace {

enum class ZeroPointKind {
  Typed,
  Packed,
  Absent
};

template <typename T>
void TestGroupIndex(int64_t bits, ZeroPointKind zp_kind, bool reorder) {
  SCOPED_TRACE(MakeString("bits=", bits, " zp_kind=", static_cast<int>(zp_kind), " reorder=", reorder));
  constexpr int64_t k = 45, padded_k = 48, n = 2, block_size = 16, groups = 3;
  const int64_t values_per_byte = 8 / bits;
  const int64_t zp_bytes_per_column = (groups + values_per_byte - 1) / values_per_byte;
  const float group_scales[groups] = {0.5f, 1.0f, 2.0f};
  std::vector<uint8_t> weights(n * padded_k / values_per_byte, 0);
  std::vector<uint8_t> packed_zp(n * zp_bytes_per_column, 0);
  std::vector<T> scales, typed_zp;
  for (int64_t col = 0; col < n; ++col) {
    for (int64_t group = 0; group < groups; ++group) {
      scales.push_back(static_cast<T>(group_scales[group]));
      const auto zp = static_cast<uint8_t>(1 + col * groups + group);
      typed_zp.push_back(static_cast<T>(static_cast<float>(zp) + 0.5f));
      packed_zp[col * zp_bytes_per_column + group / values_per_byte] |=
          static_cast<uint8_t>(zp << (bits * (group % values_per_byte)));
    }
    for (int64_t row = 0; row < padded_k; ++row) {
      const auto q = static_cast<uint8_t>(11 + (row + col) % 4);
      const int64_t offset = col * padded_k + row;
      weights[offset / values_per_byte] |= static_cast<uint8_t>(q << (bits * (offset % values_per_byte)));
    }
  }

  std::vector<int32_t> group_index(padded_k);
  for (int64_t row = 0; row < padded_k; ++row) {
    group_index[row] = static_cast<int32_t>((row * 2 + 1) % groups);
  }
  std::vector<T> a(k * k, static_cast<T>(0.0f)), expected(k * n);
  for (int64_t row = 0; row < k; ++row) {
    a[row * k + row] = static_cast<T>(1.0f);
    for (int64_t col = 0; col < n; ++col) {
      const int64_t group = reorder ? group_index[row] : row / block_size;
      float zp = static_cast<float>(1 + col * groups + group);
      if (zp_kind == ZeroPointKind::Absent) {
        zp = static_cast<float>(1 << (bits - 1));
      } else if (zp_kind == ZeroPointKind::Typed) {
        zp += 0.5f;
      }
      expected[row * n + col] = static_cast<T>((static_cast<float>(11 + (row + col) % 4) - zp) * group_scales[group]);
    }
  }

  OpTester test("MatMulNBits", 1, kMSDomain);
  test.AddAttribute<int64_t>("K", k);
  test.AddAttribute<int64_t>("N", n);
  test.AddAttribute<int64_t>("bits", bits);
  test.AddAttribute<int64_t>("block_size", block_size);
  test.AddInput<T>("A", {k, k}, a);
  test.AddInput<uint8_t>("B", {n, groups, block_size / values_per_byte}, weights);
  test.AddInput<T>("scales", {n, groups}, scales);
  if (zp_kind == ZeroPointKind::Typed) {
    test.AddInput<T>("zero_points", {n, groups}, typed_zp);
  } else if (zp_kind == ZeroPointKind::Packed) {
    test.AddInput<uint8_t>("zero_points", {n, zp_bytes_per_column}, packed_zp);
  } else {
    test.AddOptionalInputEdge<uint8_t>();
  }
  if (reorder) {
    test.AddInput<int32_t>("g_idx", {padded_k}, group_index);
  } else {
    test.AddOptionalInputEdge<int32_t>();
  }
  test.AddOutput<T>("Y", {k, n}, expected);
  test.SetOutputTolerance(0.0f, 0.0f);
  SessionOptions options;
  options.use_per_session_threads = false;
  ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  test.Config(options);
  test.ConfigEp(DefaultCudaExecutionProvider());
  test.RunWithConfig();
}

template <typename T>
void TestGroupIndexCases() {
  for (int64_t bits : {4, 8}) {
    for (auto zp_kind : {ZeroPointKind::Typed, ZeroPointKind::Packed, ZeroPointKind::Absent}) {
      TestGroupIndex<T>(bits, zp_kind, true);
    }
    TestGroupIndex<T>(bits, ZeroPointKind::Typed, false);
  }
}

TEST(MatMulNBitsCudaGroupIndex, Float) {
  if (!HasCudaEnvironment(0)) GTEST_SKIP() << "CUDA is unavailable";
  TestGroupIndexCases<float>();
}

TEST(MatMulNBitsCudaGroupIndex, Float16) {
  if (!HasCudaEnvironment(0)) GTEST_SKIP() << "CUDA is unavailable";
  TestGroupIndexCases<MLFloat16>();
}

TEST(MatMulNBitsCudaGroupIndex, BFloat16) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "BF16 requires CUDA SM80+";
  TestGroupIndexCases<BFloat16>();
}

}  // namespace
}  // namespace test
}  // namespace onnxruntime

#endif
