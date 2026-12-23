// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <memory>

#include "gtest/gtest.h"

#include "core/providers/webgpu/math/subgroup_matrix_config.h"
#include "core/providers/webgpu/math/subgroup_matrix_tiling.h"
#include "core/providers/webgpu/vendor/intel/math/gemm_subgroup_utils.h"
#include "core/providers/webgpu/vendor/intel/math/subgroup_matrix_tiling_selector.h"
#include "core/providers/webgpu/webgpu_provider_options.h"
#include "test/providers/provider_test_utils.h"
#include "test/common/tensor_op_test_utils.h"
#include "default_providers.h"

namespace onnxruntime {
namespace test {

static float GetBiasValue(const std::vector<float>& c_vals, const TensorShape& c_shape,
                          int64_t M, int64_t N, int64_t m, int64_t n) {
  if (c_vals.empty())
    return 0.0f;
  if (c_shape.Size() == 1)
    return c_vals[0];
  if (c_shape.NumDimensions() == 1 && c_shape[0] == N)
    return c_vals[n];
  if (c_shape.NumDimensions() == 2) {
    if (c_shape[0] == M && c_shape[1] == 1)
      return c_vals[m];
    if (c_shape[0] == M && c_shape[1] == N)
      return c_vals[m * N + n];
    if (c_shape[0] == 1 && c_shape[1] == N)
      return c_vals[n];
  }
  ADD_FAILURE() << "Unsupported bias shape in test reference";
  return 0.0f;
}

static void ComputeExpectedResult(int64_t M, int64_t K, int64_t N,
                                  const std::vector<float>& a_vals, const std::vector<float>& b_vals,
                                  const std::vector<float>& c_vals, std::vector<float>& expected_vals,
                                  int64_t a_trans, int64_t b_trans, const TensorShape& c_shape,
                                  float alpha, float beta) {
  for (int64_t m = 0; m < M; ++m) {
    for (int64_t n = 0; n < N; ++n) {
      float sum = 0.0f;
      for (int64_t k = 0; k < K; ++k) {
        float a_val = a_trans ? a_vals[k * M + m] : a_vals[m * K + k];
        float b_val = b_trans ? b_vals[n * K + k] : b_vals[k * N + n];
        sum += a_val * b_val;
      }
      expected_vals[m * N + n] = sum * alpha + GetBiasValue(c_vals, c_shape, M, N, m, n) * beta;
    }
  }
}

template <typename T, int version = 13>
void RunTestTyped(std::initializer_list<int64_t> a_dims, int64_t a_trans, std::initializer_list<int64_t> b_dims,
                  int64_t b_trans, std::initializer_list<int64_t> c_dims, float alpha = 1.0f, float beta = 1.0f,
                  std::unique_ptr<IExecutionProvider> webgpu_ep = DefaultWebGpuExecutionProvider()) {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, MLFloat16>, "unexpected type for T");

  if (!webgpu_ep) {
    GTEST_SKIP() << "WebGPU execution provider is not available.";
  }

  TensorShape a_shape(a_dims);
  TensorShape b_shape(b_dims);
  TensorShape c_shape(c_dims);
  ASSERT_EQ(a_shape.NumDimensions(), 2u);
  ASSERT_EQ(b_shape.NumDimensions(), 2u);
  const int64_t M = a_shape[a_trans ? 1 : 0];
  const int64_t K = a_shape[a_trans ? 0 : 1];
  const int64_t N = b_shape[b_trans ? 0 : 1];
  ASSERT_EQ(K, b_shape[b_trans ? 1 : 0]);

  RandomValueGenerator random{1234};
  std::vector<float> a_vals(random.Gaussian<float>(AsSpan(a_dims), 0.0f, 0.25f));
  std::vector<float> b_vals(random.Gaussian<float>(AsSpan(b_dims), 0.0f, 0.25f));
  std::vector<float> c_vals;
  if (c_dims.size() != 0) {
    c_vals = random.Gaussian<float>(AsSpan(c_dims), 0.0f, 0.25f);
  }

  std::vector<float> expected_vals(M * N);
  ComputeExpectedResult(M, K, N, a_vals, b_vals, c_vals, expected_vals, a_trans, b_trans, c_shape, alpha, beta);

  OpTester test("Gemm", version);
  test.AddAttribute("transA", a_trans);
  test.AddAttribute("transB", b_trans);
  test.AddAttribute("alpha", alpha);
  test.AddAttribute("beta", beta);
  if constexpr (std::is_same_v<T, float>) {
    test.AddInput<T>("A", a_dims, a_vals);
    test.AddInput<T>("B", b_dims, b_vals);
    if (c_dims.size() != 0)
      test.AddInput<T>("C", c_dims, c_vals);
    test.AddOutput<T>("Y", {M, N}, expected_vals);
  } else {
    test.AddInput<T>("A", a_dims, FloatsToMLFloat16s(a_vals));
    test.AddInput<T>("B", b_dims, FloatsToMLFloat16s(b_vals));
    if (c_dims.size() != 0)
      test.AddInput<T>("C", c_dims, FloatsToMLFloat16s(c_vals));
    test.AddOutput<T>("Y", {M, N}, FloatsToMLFloat16s(expected_vals));
    test.SetOutputAbsErr("Y", 0.055f);
    test.SetOutputRelErr("Y", 0.02f);
  }

  test.ConfigEp(std::move(webgpu_ep)).RunWithConfig();
}

template <int version = 13>
void RunBothTypes(std::initializer_list<int64_t> a_dims, int64_t a_trans,
                  std::initializer_list<int64_t> b_dims, int64_t b_trans,
                  std::initializer_list<int64_t> c_dims, float alpha = 1.0f, float beta = 1.0f) {
  RunTestTyped<float, version>(a_dims, a_trans, b_dims, b_trans, c_dims, alpha, beta);
  RunTestTyped<MLFloat16, version>(a_dims, a_trans, b_dims, b_trans, c_dims, alpha, beta);
}

// Aligned dimensions and baseline large shapes.
TEST(Gemm_Large, DISABLED_Aligned) {
  RunBothTypes({512, 1024}, 0, {1024, 1024}, 0, {512, 1024});
  RunBothTypes({127, 1024}, 0, {1024, 1024}, 0, {1024});
}

// Unaligned dimensions and edge shapes.
TEST(Gemm_Large, DISABLED_Unaligned) {
  RunBothTypes({127, 1023}, 0, {1023, 1023}, 0, {1023});
  RunBothTypes({511, 1024}, 0, {1024, 1023}, 0, {511, 1});
  RunBothTypes({6, 1024}, 0, {1024, 192}, 0, {6, 1});
  RunBothTypes({49, 1024}, 0, {1024, 600}, 0, {49, 600});
}

// Transpose combinations and transposed bias cases.
TEST(Gemm_Large, DISABLED_TransAB) {
  RunBothTypes({1024, 512}, 1, {1024, 1024}, 0, {512, 1});
  RunBothTypes({512, 1024}, 0, {1024, 1024}, 1, {512, 1});
  RunBothTypes({1024, 512}, 1, {1024, 1024}, 1, {512, 1});
  RunBothTypes({1024, 512}, 1, {1024, 1024}, 1, {512, 1}, 1.5f, 1.3f);
  RunBothTypes({1024, 16}, 1, {1024, 192}, 0, {192});
  RunBothTypes({16, 1024}, 0, {192, 1024}, 1, {192});
  RunBothTypes({1024, 16}, 1, {192, 1024}, 1, {192});
}

// Bias broadcast coverage, including no-bias and alpha/beta scaling.
TEST(Gemm_Large, DISABLED_BiasBroadcast) {
  RunBothTypes({16, 1024}, 0, {1024, 191}, 0, {1, 191});
  RunBothTypes({15, 1024}, 0, {1024, 191}, 0, {15, 191});
  RunBothTypes({15, 1024}, 0, {1024, 192}, 0, {15, 1});
  RunTestTyped<float>({16, 1024}, 0, {1024, 192}, 0, {});  // no bias
  RunBothTypes({16, 1024}, 0, {1024, 192}, 0, {16, 1});
  RunBothTypes({16, 1024}, 0, {1024, 192}, 0, {1, 192});
  RunBothTypes({16, 1024}, 0, {1024, 192}, 0, {192});
  RunBothTypes({16, 1024}, 0, {1024, 192}, 0, {16, 192});
  RunBothTypes({16, 1024}, 0, {1024, 600}, 0, {1, 600});

  RunBothTypes({16, 1024}, 0, {1024, 192}, 0, {16, 1}, 1.5f, 1.3f);
  RunBothTypes({16, 1024}, 0, {1024, 192}, 0, {1, 192}, 1.5f, 1.3f);
  RunBothTypes({16, 1024}, 0, {1024, 192}, 0, {192}, 1.5f, 1.3f);
  RunBothTypes({16, 1024}, 0, {1024, 192}, 0, {16, 192}, 1.5f, 1.3f);
}

// Intel subgroup-matrix (cooperative-matrix) path edge cases. K is a multiple of
// 16 so the f16 kernel is engaged. transA loads A column-major with stride M (so
// M must be even, else it falls back); transB loads B column-major with stride K
// (always a multiple of 16, so safe). Even-but-not-tile-multiple M/N exercise the
// column-major partial-tile stores; odd strides must fall back to the generic
// path and still be correct.
TEST(Gemm_Large, DISABLED_SubgroupMatrixEdges) {
  // transA, even non-tile-multiple M: column-major A load + partial-M stores.
  RunBothTypes({1024, 66}, 1, {1024, 192}, 0, {66, 192});
  // transB, even non-tile-multiple N: column-major B load + partial-N stores.
  RunBothTypes({48, 1024}, 0, {208, 1024}, 1, {208});
  // transA + transB with partial M and N, plus alpha/beta scaling.
  RunBothTypes({1024, 66}, 1, {208, 1024}, 1, {66, 208}, 1.5f, 1.3f);
  // Odd M with transA: A load stride M is odd -> generic fallback (must be correct).
  RunBothTypes({1024, 65}, 1, {1024, 192}, 0, {65, 192});
  // Odd N without transB: B load stride N is odd -> generic fallback (must be correct).
  RunBothTypes({64, 1024}, 0, {1024, 193}, 0, {193});
  // Small K (still a multiple of 16) keeps split-K minimal over a large M x N grid.
  RunBothTypes({256, 32}, 0, {32, 256}, 0, {256});
}

// Intel subgroup-matrix staged (shared-memory) path. Partial M/N tiles and a K that
// is a multiple of 16 but not of the staged tile_k exercise the zero-filled staging
// loads; the transposes stage the operand in its stored layout and load it
// column-major from shared memory.
TEST(Gemm_Large, DISABLED_SubgroupMatrixStaged) {
  // Many output tiles: wide 64x128 tile, K = 1040 is not a multiple of tile_k.
  RunBothTypes({1100, 1040}, 0, {1040, 2600}, 0, {2600});
  // Wide tile with trans_a and trans_b: both column-major shared-memory loads of the
  // second A and B subgroup matrices (2x2 per subgroup).
  RunBothTypes({1040, 1100}, 1, {2600, 1040}, 1, {2600});
  // Fewer tiles: 64x64 tile.
  RunBothTypes({128, 1024}, 0, {1024, 1024}, 0, {1024});
  // trans_a (M % 4 == 0) and trans_b with partial tiles, full C and alpha/beta.
  RunBothTypes({1040, 388}, 1, {404, 1040}, 1, {388, 404}, 1.5f, 1.3f);
  RunBothTypes({1040, 388}, 1, {1040, 404}, 0, {388, 1});
  RunBothTypes({388, 1040}, 0, {404, 1040}, 1, {1, 404});
  // Staging needs vec4 rows: trans_a with M % 4 != 0 and !trans_b with N % 4 != 0
  // take the direct-load path instead. K = 80 with 8 tiles passes the Xe3-LPG occupancy
  // check, so only the alignment check sends these shapes to the direct path (with
  // K = 1024, 6 or 8 tiles would be rejected by the occupancy check first).
  RunBothTypes({80, 70}, 1, {80, 256}, 0, {256});
  RunBothTypes({96, 80}, 0, {80, 194}, 0, {194});
  // A 64x64 grid too small to fill the GPU (8 tiles, K > 256) keeps the direct
  // tiling and its split-K.
  RunBothTypes({256, 1024}, 0, {1024, 128}, 0, {128});
}

namespace {

// The subgroup-matrix config the Gemm kernel requests, and the workgroup limits Dawn reports for
// Xe3-LPG on D3D12. The 64x64 staged tiling needs 512 invocations and 18 KB of workgroup storage,
// more than WebGPU's 16 KB default.
constexpr webgpu::SubgroupMatrixConfig kGemmSubgroupMatrixConfig{
    wgpu::SubgroupMatrixComponentType::F16, wgpu::SubgroupMatrixComponentType::F16, 8, 16, 16, 32, false};

wgpu::Limits Xe3LpgWorkgroupLimits() {
  wgpu::Limits limits{};
  limits.maxComputeInvocationsPerWorkgroup = 1024;
  limits.maxComputeWorkgroupSizeX = 1024;
  limits.maxComputeWorkgroupStorageSize = 32768;
  return limits;
}

// Runs an f16 Gemm that Xe3-LPG must give to the staged subgroup-matrix kernel. The tiling check
// needs no device, so a selector or IsStagedTilingSupported change that moves the shape to another
// path fails on every machine instead of the Gemm still passing on that other path.
void RunStagedFp16(std::initializer_list<int64_t> a_dims, int64_t a_trans, std::initializer_list<int64_t> b_dims,
                   int64_t b_trans, std::initializer_list<int64_t> c_dims, float alpha = 1.0f, float beta = 1.0f) {
  ASSERT_TRUE(a_dims.size() == 2 && b_dims.size() == 2);
  const int64_t* a = a_dims.begin();
  const int64_t* b = b_dims.begin();
  const auto M = static_cast<uint32_t>(a[a_trans ? 1 : 0]);
  const auto K = static_cast<uint32_t>(a[a_trans ? 0 : 1]);
  const auto N = static_cast<uint32_t>(b[b_trans ? 0 : 1]);
  const auto tiling = webgpu::intel::SelectStagedTiling(webgpu::intel::gpu_arch::kXe3Lpg, M, N, K, /*batch=*/1);
  ASSERT_TRUE(tiling.has_value()) << "the Xe3-LPG selector no longer picks the staged tiling";
  ASSERT_TRUE(webgpu::IsStagedTilingSupported(Xe3LpgWorkgroupLimits(), kGemmSubgroupMatrixConfig, *tiling, M, N, K,
                                              a_trans != 0, b_trans != 0));

  // FP32 accumulation sends f16 Gemm past the subgroup-matrix kernel, so pin it off.
  ConfigOptions options;
  ASSERT_STATUS_OK(options.AddConfigEntry(webgpu::options::kEnableMatmulFp32Accumulation,
                                          webgpu::options::kEnableMatmulFp32Accumulation_OFF));
  RunTestTyped<MLFloat16>(a_dims, a_trans, b_dims, b_trans, c_dims, alpha, beta,
                          WebGpuExecutionProviderWithOptions(options));
}

}  // namespace

// Enabled counterpart of DISABLED_SubgroupMatrixStaged, small enough for every run. On Intel
// Xe3-LPG these shapes take the staged 64x64 tiling (8 tiles with K <= 256 pass the occupancy
// check), and K = 80 leaves a partial final slice of the 64-deep tile_k. Devices without the staged
// kernel run another Gemm path, which must match the same reference.
TEST(GemmSubgroupMatrixTest, StagedFp16) {
  RunStagedFp16({128, 80}, 0, {80, 256}, 0, {256});
  // Partial M and N tiles, and no C.
  RunStagedFp16({100, 80}, 0, {80, 196}, 0, {});
  RunStagedFp16({80, 100}, 1, {80, 196}, 0, {100, 1});
  RunStagedFp16({100, 80}, 0, {196, 80}, 1, {1, 196});
  RunStagedFp16({80, 100}, 1, {196, 80}, 1, {100, 196}, 1.5f, 1.3f);
}

}  // namespace test
}  // namespace onnxruntime
