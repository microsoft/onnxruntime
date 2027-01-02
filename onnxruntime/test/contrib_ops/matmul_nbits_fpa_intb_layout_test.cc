// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Verifies that the CUTLASS weight-only (fpA_intB) path reproduces the dequantized weight matrix
// exactly, element for element, rather than only approximately.
//
// The trick is to run MatMulNBits with A = I and M = K, so Y[k][n] == dequant(B)[n][k]. Every
// quantity is chosen to be exact in fp16 (unit scales, no zero points), so any difference is a
// layout error, not rounding. This is the only check that pins down the offline weight transform
// -- the LDSM row permutation, the sub-byte transpose, the column interleave and the pair
// interleave -- because a GEMM that silently reuses one K tile still produces plausible numbers
// and passes a tolerance-based comparison on some shapes.
#if !defined(ORT_MINIMAL_BUILD) && defined(USE_CUDA)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <cuda_runtime_api.h>

#include "gtest/gtest.h"
#include "core/graph/model.h"
#include "core/session/onnxruntime_cxx_api.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#include "test/common/cuda_op_test_utils.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/default_providers.h"
#include "test/util/include/scoped_env_vars.h"
#include "test/util/include/temp_dir.h"
#if USE_FPA_INTB_GEMM
#include "contrib_ops/cuda/quantization/matmul_nbits_fp8_prefill.h"
#include "contrib_ops/cuda/quantization/matmul_nbits_sm90_validation.h"
#endif

extern std::unique_ptr<Ort::Env> ort_env;

namespace onnxruntime {
namespace test {
namespace {

// K spans four 64-element threadblock K tiles, which is what caught the B pipeline stalling on
// the first tile. N is a multiple of 128 so 2-bit weights are fpA_intB-eligible.
constexpr int64_t kN = 128, kK = 256;
// A = I makes M = K, so 512 reaches the large-M INT8 path (dequantize + one cuBLAS GEMM, see
// ep.cuda.fpa_intb_dequant_gemm_min_m).
constexpr int64_t kLargeMK = 512;

// dequant_gemm_min_m is the ep.cuda.fpa_intb_dequant_gemm_min_m session option; nullptr leaves it unset. A non-null
// expected_error expects session creation to fail with that message.
void ExpectExactDequantizedWeights(int64_t bits, bool deterministic = false, int64_t k_dim = kK,
                                   const char* dequant_gemm_min_m = "512", const char* expected_error = nullptr) {
  SCOPED_TRACE("bits=" + std::to_string(bits) + " K=" + std::to_string(k_dim) + " dequant_gemm_min_m=" +
               (dequant_gemm_min_m != nullptr ? dequant_gemm_min_m : "<unset>"));
  ScopedEnvironmentVariables scoped_env_vars{EnvVarMap{{"ORT_FPA_INTB_GEMM", "1"}}};

  const int64_t block_size = bits == 2 ? 64 : 32;
  const int64_t k_blocks = k_dim / block_size;
  const int64_t blob_size = block_size * bits / 8;
  const int per_byte = static_cast<int>(8 / bits);
  const int mask = (1 << bits) - 1;
  const int zero_point = 1 << (bits - 1);

  std::vector<int> code(static_cast<size_t>(kN * k_dim));
  std::vector<uint8_t> b(static_cast<size_t>(kN * k_dim * bits / 8), 0);
  unsigned seed = 7;
  for (int64_t i = 0; i < kN * k_dim; ++i) {
    seed = seed * 1103515245u + 12345u;
    int c = static_cast<int>((seed >> 16) & mask);
    code[static_cast<size_t>(i)] = c;
    b[static_cast<size_t>(i / per_byte)] |= static_cast<uint8_t>(c << (bits * (i % per_byte)));
  }

  std::vector<MLFloat16> scales(static_cast<size_t>(kN * k_blocks), MLFloat16(1.0f));
  std::vector<MLFloat16> a(static_cast<size_t>(k_dim * k_dim), MLFloat16(0.0f));
  for (int64_t i = 0; i < k_dim; ++i) a[static_cast<size_t>(i * k_dim + i)] = MLFloat16(1.0f);

  std::vector<MLFloat16> expected(static_cast<size_t>(k_dim * kN));
  for (int64_t k = 0; k < k_dim; ++k) {
    for (int64_t n = 0; n < kN; ++n) {
      expected[static_cast<size_t>(k * kN + n)] =
          MLFloat16(static_cast<float>(code[static_cast<size_t>(n * k_dim + k)] - zero_point));
    }
  }

  OpTester test("MatMulNBits", 1, kMSDomain);
  test.AddAttribute<int64_t>("K", k_dim);
  test.AddAttribute<int64_t>("N", kN);
  test.AddAttribute<int64_t>("block_size", block_size);
  test.AddAttribute<int64_t>("bits", bits);
  test.AddAttribute<int64_t>("accuracy_level", static_cast<int64_t>(0));
  test.AddInput<MLFloat16>("A", {k_dim, k_dim}, a, false);
  test.AddInput<uint8_t>("B", {kN, k_blocks, blob_size}, b, true);
  test.AddInput<MLFloat16>("scales", {kN, k_blocks}, scales, true);
  test.AddOptionalInputEdge<uint8_t>();
  test.AddOptionalInputEdge<int32_t>();
  test.AddOptionalInputEdge<MLFloat16>();
  test.AddOutput<MLFloat16>("Y", {k_dim, kN}, expected);
  test.SetOutputAbsErr("Y", 0.0f);
  test.SetOutputRelErr("Y", 0.0f);

  std::vector<std::unique_ptr<IExecutionProvider>> eps;
  eps.emplace_back(DefaultCudaExecutionProvider());
  SessionOptions session_options;
  session_options.use_per_session_threads = false;
  session_options.use_deterministic_compute = deterministic;
  ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  if (dequant_gemm_min_m != nullptr) {
    ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBDequantGemmMinM,
                                                                   dequant_gemm_min_m));
  }
  test.Config(session_options);
  test.ConfigEps(std::move(eps));
  if (expected_error != nullptr) {
    test.Config(OpTester::ExpectResult::kExpectFailure, expected_error);
  }
  test.RunWithConfig();
}

#if USE_FPA_INTB_GEMM
TEST(MatMulNBitsFpAIntB, ArchitectureScopedGemvGroupPolicy) {
  using onnxruntime::contrib::cuda::FpAIntBGemvGroupSupported;
  EXPECT_TRUE(FpAIntBGemvGroupSupported(90, true, 4, 32));
  EXPECT_TRUE(FpAIntBGemvGroupSupported(90, true, 4, 64));
  EXPECT_TRUE(FpAIntBGemvGroupSupported(90, true, 4, 128));
  EXPECT_FALSE(FpAIntBGemvGroupSupported(121, true, 4, 32));
  EXPECT_TRUE(FpAIntBGemvGroupSupported(121, true, 4, 64));
  EXPECT_FALSE(FpAIntBGemvGroupSupported(121, true, 4, 128));
  EXPECT_TRUE(FpAIntBGemvGroupSupported(121, false, 4, 32));
  EXPECT_TRUE(FpAIntBGemvGroupSupported(121, true, 8, 32));
  for (int device_sm : {75, 80, 86, 89, 100, 120}) {
    for (int block_size : {32, 64, 128}) {
      EXPECT_TRUE(FpAIntBGemvGroupSupported(device_sm, true, 4, block_size));
    }
  }
}

// Only the CUDA graph test below uses these helpers. Builds without the fpA_intB kernels skip that test, and an
// unused helper would fail them under -Werror=unused-function.
class ScopedCudaStream {
 public:
  ScopedCudaStream() { ORT_ENFORCE(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) == cudaSuccess); }
  ~ScopedCudaStream() { (void)cudaStreamDestroy(stream_); }
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(ScopedCudaStream);
  cudaStream_t get() const { return stream_; }

 private:
  cudaStream_t stream_ = nullptr;
};

// MatMulNBits(A[M, K] fp16, B, scales) -> Y[M, N] with 8-bit constant weights and block size 32.
std::string BuildInt8MatMulNBitsModel(int64_t n, int64_t k, const std::vector<uint8_t>& codes,
                                      const std::vector<MLFloat16>& scales) {
  constexpr int64_t kBlockSize = 32;
  ONNX_NAMESPACE::ModelProto model;
  model.set_ir_version(ONNX_NAMESPACE::IR_VERSION);
  model.add_opset_import()->set_version(13);
  auto* contrib_opset = model.add_opset_import();
  contrib_opset->set_domain(kMSDomain);
  contrib_opset->set_version(1);
  auto& graph = *model.mutable_graph();
  graph.set_name("int8_large_m_cuda_graph");

  auto set_value = [](ONNX_NAMESPACE::ValueInfoProto* value, const char* name, int64_t columns) {
    value->set_name(name);
    auto* type = value->mutable_type()->mutable_tensor_type();
    type->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);
    type->mutable_shape()->add_dim()->set_dim_param("M");
    type->mutable_shape()->add_dim()->set_dim_value(columns);
  };
  set_value(graph.add_input(), "A", k);
  set_value(graph.add_output(), "Y", n);

  auto* weights = graph.add_initializer();
  weights->set_name("B");
  weights->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_UINT8);
  for (int64_t dim : {n, k / kBlockSize, kBlockSize}) weights->add_dims(dim);
  weights->set_raw_data(codes.data(), codes.size());
  auto* scale_tensor = graph.add_initializer();
  scale_tensor->set_name("scales");
  scale_tensor->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);
  for (int64_t dim : {n, k / kBlockSize}) scale_tensor->add_dims(dim);
  scale_tensor->set_raw_data(scales.data(), scales.size() * sizeof(MLFloat16));

  auto* node = graph.add_node();
  node->set_op_type("MatMulNBits");
  node->set_domain(kMSDomain);
  for (const char* input : {"A", "B", "scales"}) node->add_input(input);
  node->add_output("Y");
  for (const auto& [name, value] :
       {std::pair<const char*, int64_t>{"K", k}, {"N", n}, {"bits", 8}, {"block_size", kBlockSize}}) {
    auto* attribute = node->add_attribute();
    attribute->set_name(name);
    attribute->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_INT);
    attribute->set_i(value);
  }
  return model.SerializeAsString();
}
#endif  // USE_FPA_INTB_GEMM

}  // namespace

#if USE_FPA_INTB_GEMM
namespace {

constexpr int64_t kW8A8Rows = 512;

// Runs A[512, kK] through an 8-bit node with block size 32 on the W8A8 route, with cuBLAS and, on SM 12.x, with the
// fused kernel. ORT_FPA_INTB_W8A8_MIN_M turns the route on for every device. Finite outputs may differ from `expected`
// by rel_error; NaN and infinities have to match.
template <typename T>
void ExpectW8A8Output(const std::vector<T>& a, const std::vector<uint8_t>& b, const std::vector<T>& scales,
                      const std::vector<T>& expected, float rel_error) {
  constexpr int64_t kBlockSize = 32;
  for (const bool fused : {false, true}) {
    if (fused && GetCudaArchitecture() / 100 != 12) {
      continue;
    }
    SCOPED_TRACE(fused ? "fused" : "cuBLAS");
    OpTester test("MatMulNBits", 1, kMSDomain);
    test.AddAttribute<int64_t>("K", kK);
    test.AddAttribute<int64_t>("N", kN);
    test.AddAttribute<int64_t>("block_size", kBlockSize);
    test.AddAttribute<int64_t>("bits", 8);
    test.AddInput<T>("A", {kW8A8Rows, kK}, a);
    test.AddInput<uint8_t>("B", {kN, kK / kBlockSize, kBlockSize}, b, true);
    test.AddInput<T>("scales", {kN, kK / kBlockSize}, scales, true);
    test.AddOutput<T>("Y", {kW8A8Rows, kN}, expected);
    test.SetCustomOutputVerifier([](const std::vector<OrtValue>&, const std::string&) {});  // compared below

    SessionOptions options;
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBGemm, "1"));
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsCudaMatMulNBitsW8A8Prefill, "1"));
    ScopedEnvironmentVariables env{EnvVarMap{{"ORT_FPA_INTB_W8A8_MIN_M", std::to_string(kW8A8Rows)},
                                             {"ORT_FPA_INTB_W8A8_FUSED", fused ? "1" : "0"},
                                             {"ORT_FPA_INTB_DEBUG", "1"}}};
    std::vector<std::unique_ptr<IExecutionProvider>> eps;
    eps.emplace_back(DefaultCudaExecutionProvider());
    test.Config(options);
    test.ConfigEps(std::move(eps));
    testing::internal::CaptureStdout();
    test.RunWithConfig();
    const std::string receipts = testing::internal::GetCapturedStdout();
    const auto printed = [&](const char* text) { return receipts.find(text) != std::string::npos; };
    EXPECT_TRUE(printed("kernel=w8a8_int8_tc")) << receipts;
    // A build without code for the device runs cuBLAS in both cases.
    const bool no_fused_kernel = printed("no fused kernel in this build");
#if defined(ORT_TEST_HAS_SM120_FUSED_W8A8)
    EXPECT_FALSE(no_fused_kernel && GetCudaArchitecture() == 1200) << receipts;
#endif
    EXPECT_EQ(printed("kernel=w8a8_int8_tc fused"), fused && !no_fused_kernel) << receipts;

    const std::vector<OrtValue> fetches = test.GetFetches();
    ASSERT_EQ(fetches.size(), 1u);
    const T* actual = fetches[0].Get<Tensor>().Data<T>();
    size_t mismatches = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
      const float want = expected[i].ToFloat();
      const float got = actual[i].ToFloat();
      const bool same = std::isnan(want)   ? std::isnan(got)
                        : std::isinf(want) ? got == want
                                           : std::abs(got - want) <= rel_error * std::abs(want);
      if (!same && ++mismatches <= 8) {
        ADD_FAILURE() << "row " << i / kN << " column " << i % kN << ": expected " << want << ", got " << got;
      }
    }
    EXPECT_EQ(mismatches, 0u);
  }
}

// A weight of 8 * overflowing_scale is infinite in T although the scale is finite.
template <typename T>
void TestW8A8NonFiniteProjection(float overflowing_scale) {
  constexpr int64_t kRows = kW8A8Rows;
  constexpr int64_t kBlockSize = 32;
  constexpr int64_t kGroups = kK / kBlockSize;
  const T zero(0.0f);
  const T nan(std::numeric_limits<float>::quiet_NaN());
  const T inf(std::numeric_limits<float>::infinity());
  std::vector<T> a(kRows * kK, zero);
  std::fill_n(a.begin(), kK, nan);
  a[kK] = nan;
  // The large activation has zero weight in ordinary columns; the unit activations are rounded away by W8A8.
  std::fill_n(a.begin() + 2 * kK, kBlockSize, T(1.0f));
  a[2 * kK] = T(1024.0f);
  a[3 * kK] = a[3 * kK + 1] = inf;
  a[4 * kK + 1] = inf;
  std::vector<uint8_t> b(kN * kK, 136);
  for (int64_t i = 0; i < kN; ++i) {
    b[i * kK] = 128;
  }
  // Column 1 gives the two infinite activations opposite signs; columns 4 and 5 have infinite weights.
  b[kK] = b[4 * kK] = b[5 * kK] = 136;
  b[kK + 1] = 120;
  std::vector<T> scales(kN * kGroups, T(1.0f));
  std::fill_n(scales.begin() + 2 * kGroups, kGroups, nan);
  scales[3 * kGroups + 2] = nan;
  scales[4 * kGroups] = inf;
  scales[5 * kGroups] = T(overflowing_scale);
  std::vector<T> expected(kRows * kN, zero);
  std::fill_n(expected.begin(), 2 * kN, nan);
  for (int64_t row = 2; row < kRows; ++row) {
    std::fill_n(expected.begin() + row * kN + 2, 4, nan);
  }
  expected[2 * kN + 1] = T(8192.0f);
  expected[2 * kN + 4] = expected[2 * kN + 5] = inf;
  std::fill_n(expected.begin() + 3 * kN, kN, nan);
  std::fill_n(expected.begin() + 4 * kN, kN, inf);
  expected[4 * kN + 1] = T(-std::numeric_limits<float>::infinity());
  std::fill_n(expected.begin() + 4 * kN + 2, 4, nan);
  ExpectW8A8Output<T>(a, b, scales, expected, 0.0f);
}

}  // namespace

TEST(MatMulNBitsFpAIntBLayout, W8A8PreservesNonFiniteProjection) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "fpA_intB W8A8 test requires SM80+";
  TestW8A8NonFiniteProjection<MLFloat16>(16384.0f);
  TestW8A8NonFiniteProjection<BFloat16>(0x1p126f);
}

// BF16 rows and columns whose maxima are near both ends of the FP32 range. Their scales are finite, but 127 / maximum
// overflows for the smallest maxima, and the INT32 sum times a large row scale does even where the column scale brings
// the result back into range. NaN and infinite rows and columns stay what they are next to them.
TEST(MatMulNBitsFpAIntBLayout, W8A8KeepsFiniteBf16ResultsOfExtremeScales) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "fpA_intB W8A8 test requires SM80+";
  constexpr int64_t kBlockSize = 32;
  constexpr int64_t kGroups = kK / kBlockSize;
  constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
  constexpr float kInf = std::numeric_limits<float>::infinity();
  const std::array<int, 7> row_exponents{0, 120, 110, 100, -100, -124, -131};
  const std::array<int, 7> column_exponents{0, -120, -110, -130, 100, 110, 120};

  std::vector<BFloat16> a(kW8A8Rows * kK);
  for (int64_t row = 0; row < kW8A8Rows; ++row) {
    const int exponent = row_exponents[static_cast<size_t>(row) % row_exponents.size()];
    for (int64_t k = 0; k < kK; ++k) {
      a[row * kK + k] = BFloat16(std::ldexp(k % 2 == 0 ? 1.0f : 0.25f, exponent));
    }
  }
  a[(kW8A8Rows - 2) * kK + 5] = BFloat16(kNan);
  a[(kW8A8Rows - 1) * kK + 5] = BFloat16(kInf);

  // Weights of 8 or -8 times a power of two. In every eighth column they alternate, so that finite rows give 0.
  std::vector<uint8_t> b(kN * kK);
  std::vector<BFloat16> scales(kN * kGroups);
  for (int64_t column = 0; column < kN; ++column) {
    const int exponent = column_exponents[static_cast<size_t>(column) % column_exponents.size()];
    std::fill_n(scales.begin() + column * kGroups, kGroups, BFloat16(std::ldexp(1.0f, exponent - 3)));
    for (int64_t k = 0; k < kK; ++k) {
      const bool negative = column % 8 == 7 ? k % 4 >= 2 : column % 3 == 1;
      b[column * kK + k] = negative ? 120 : 136;
    }
  }
  scales[(kN - 3) * kGroups + 1] = BFloat16(kNan);
  scales[(kN - 2) * kGroups + 1] = BFloat16(kInf);

  std::vector<BFloat16> expected(kW8A8Rows * kN);
  for (int64_t row = 0; row < kW8A8Rows; ++row) {
    for (int64_t column = 0; column < kN; ++column) {
      double sum = 0.0;
      for (int64_t k = 0; k < kK; ++k) {
        sum += static_cast<double>(a[row * kK + k].ToFloat()) *
               ((b[column * kK + k] - 128) * static_cast<double>(scales[column * kGroups + k / kBlockSize].ToFloat()));
      }
      const bool overflow = std::abs(sum) > std::numeric_limits<float>::max();
      expected[row * kN + column] = BFloat16(overflow ? std::copysign(kInf, static_cast<float>(sum > 0 ? 1 : -1))
                                                      : static_cast<float>(sum));
    }
  }
  // INT8 rounds the values of a quarter of the maximum by 0.8%, and BF16 the result by up to 0.4%.
  ExpectW8A8Output<BFloat16>(a, b, scales, expected, 0.01f);
}
#endif

TEST(MatMulNBitsFpAIntBLayout, TensorCoreSessionOptions) {
  if (!HasCudaEnvironment(900)) GTEST_SKIP() << "Tensor-core INT8 GEMV requires SM90";
  for (const char* disable : {"0", "1"}) {
    ScopedEnvironmentVariables env{EnvVarMap{{"ORT_DISABLE_FPA_INTB_GEMV_TC", "invalid"}}};
    OpTester test("MatMulNBits", 1, kMSDomain);
    test.AddAttribute<int64_t>("K", kK);
    test.AddAttribute<int64_t>("N", kN);
    test.AddAttribute<int64_t>("block_size", 32);
    test.AddAttribute<int64_t>("bits", 8);
    std::vector<BFloat16> a(8 * kK, BFloat16(0.0f));
    for (int i = 0; i < 8; ++i) a[i * kK + i] = BFloat16(1.0f);
    test.AddInput<BFloat16>("A", {8, kK}, a);
    test.AddInput<uint8_t>("B", {kN, kK / 32, 32}, std::vector<uint8_t>(kN * kK, 129), true);
    test.AddInput<BFloat16>("scales", {kN, kK / 32}, std::vector<BFloat16>(kN * kK / 32, BFloat16(1.0f)), true);
    test.AddOutput<BFloat16>("Y", {8, kN}, std::vector<BFloat16>(8 * kN, BFloat16(1.0f)));
    test.SetOutputTolerance(0.0f, 0.0f);
    SessionOptions options;
    options.use_deterministic_compute = true;
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry("ep.cuda.fpa_intb_gemm", "1"));
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry("ep.cuda.disable_fpa_intb_gemv_tc", disable));
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    std::vector<std::unique_ptr<IExecutionProvider>> eps;
    eps.emplace_back(DefaultCudaExecutionProvider());
    test.Run(options, OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
  }
}

TEST(MatMulNBitsFpAIntBLayout, Int4WeightsRoundTripExactly) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "fpA_intB layout test requires SM80+";
  ExpectExactDequantizedWeights(4);
}

TEST(MatMulNBitsFpAIntBLayout, Int2WeightsRoundTripExactly) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "fpA_intB layout test requires SM80+";
  ExpectExactDequantizedWeights(2);
}

TEST(MatMulNBitsFpAIntBLayout, Int2GemvBiasPreservesProjectionPrecision) {
#if !USE_FPA_INTB_GEMM || USE_COMPACT_FPA_INTB_GEMM
  GTEST_SKIP() << "Requires non-compact fpA_intB kernels with fused bias support";
#else
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "fpA_intB GEMV requires SM80+";
  ScopedEnvironmentVariables env{EnvVarMap{{"ORT_FPA_INTB_GEMM", "1"}}};
  constexpr int64_t n = 512, k = 512, block = 64;
  for (bool overflow : {false, true}) {
    SCOPED_TRACE(overflow ? "finite result after bias cancels FP16 overflow" : "midpoint before bias cancellation");
    std::vector<MLFloat16> input(k, MLFloat16(overflow ? 128.0f : 4.0f));
    if (!overflow) input.back() = MLFloat16(5.0f);
    OpTester test("MatMulNBits", 1, kMSDomain);
    test.AddAttribute<int64_t>("K", k);
    test.AddAttribute<int64_t>("N", n);
    test.AddAttribute<int64_t>("block_size", block);
    test.AddAttribute<int64_t>("bits", 2);
    test.AddInput<MLFloat16>("A", {1, k}, input);
    test.AddInput<uint8_t>("B", {n, k / block, block / 4},
                           std::vector<uint8_t>(n * k / 4, 0xFF), true);
    test.AddInput<MLFloat16>("scales", {n, k / block},
                             std::vector<MLFloat16>(n * k / block, MLFloat16(1.0f)), true);
    test.AddOptionalInputEdge<uint8_t>();
    test.AddOptionalInputEdge<int32_t>();
    test.AddInput<MLFloat16>("bias", {n},
                             std::vector<MLFloat16>(n, MLFloat16(overflow ? -1024.0f : -2048.0f)), true);
    test.AddOutput<MLFloat16>("Y", {1, n},
                              std::vector<MLFloat16>(n, MLFloat16(overflow ? 64512.0f : 1.0f)));
    test.SetOutputAbsErr("Y", 0.0f);
    test.SetOutputRelErr("Y", 0.0f);
    SessionOptions options;
    // Deterministic M < 16 selects GEMV rather than autotuning to a correct GEMM fallback.
    options.use_deterministic_compute = true;
    ASSERT_STATUS_OK(options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
    std::vector<std::unique_ptr<IExecutionProvider>> providers;
    providers.push_back(DefaultCudaExecutionProvider());
    test.Run(options, OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &providers);
  }
#endif
}

TEST(MatMulNBitsFpAIntBLayout, DeterministicWeightsRoundTripExactly) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "fpA_intB layout test requires SM80+";
  for (int64_t bits : {2, 4, 8}) {
    ExpectExactDequantizedWeights(bits, true);
  }
}

// K = M = 512: eight 64-wide K tiles through the dequantize + cuBLAS path, and through the row-chunked CUTLASS path
// (threshold 0 turns the large-M path off). The threshold is set explicitly so that the path is also covered on
// architectures where it is off by default.
TEST(MatMulNBitsFpAIntBLayout, Int8LargeMDequantGemmRoundTripsExactly) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "fpA_intB layout test requires SM80+";
  ExpectExactDequantizedWeights(8, false, kLargeMK, "512");
  ExpectExactDequantizedWeights(8, false, kLargeMK, "0");
}

// The INT4 large-M route (dequantize_int4_interleaved column slices + cuBLAS) with A = I and M = K = 512: Y is the
// transposed dequantized B. Power-of-two scales that differ per column and per block keep every product exact in FP16
// and BF16, so a wrong scale row, block or column of the slice shows as an exact mismatch. Threshold 0 runs the
// CUTLASS path on the same weights.
template <typename T>
void ExpectInt4LargeMDequantGemmExact(int64_t block_size, const char* dequant_gemm_min_m) {
  SCOPED_TRACE(testing::Message() << (std::is_same_v<T, BFloat16> ? "bf16" : "fp16") << " block_size=" << block_size
                                  << " dequant_gemm_min_m=" << dequant_gemm_min_m);
  ScopedEnvironmentVariables scoped_env_vars{EnvVarMap{{"ORT_FPA_INTB_GEMM", "1"}}};
  constexpr int64_t n = 128, k = kLargeMK;
  const int64_t k_blocks = k / block_size;
  std::vector<int> code(static_cast<size_t>(n * k));
  std::vector<uint8_t> b(static_cast<size_t>(n * k / 2), 0);
  unsigned seed = 11;
  for (int64_t i = 0; i < n * k; ++i) {
    seed = seed * 1103515245u + 12345u;
    const int c = static_cast<int>((seed >> 16) & 0xF);
    code[static_cast<size_t>(i)] = c;
    b[static_cast<size_t>(i / 2)] |= static_cast<uint8_t>(c << (4 * (i % 2)));
  }
  std::vector<float> scale_values(static_cast<size_t>(n * k_blocks));
  for (int64_t col = 0; col < n; ++col) {
    for (int64_t blk = 0; blk < k_blocks; ++blk) {
      const int exponent = static_cast<int>((col * 3 + blk * 5) % 5) - 2;  // 0.25 .. 4
      scale_values[static_cast<size_t>(col * k_blocks + blk)] = std::ldexp((col + blk) % 2 ? -1.0f : 1.0f, exponent);
    }
  }
  std::vector<T> scales(scale_values.size());
  std::transform(scale_values.begin(), scale_values.end(), scales.begin(), [](float v) { return T(v); });
  std::vector<T> a(static_cast<size_t>(k * k), T(0.0f));
  for (int64_t i = 0; i < k; ++i) a[static_cast<size_t>(i * k + i)] = T(1.0f);
  std::vector<T> expected(static_cast<size_t>(k * n));
  for (int64_t row = 0; row < k; ++row) {
    for (int64_t col = 0; col < n; ++col) {
      expected[static_cast<size_t>(row * n + col)] =
          T(static_cast<float>(code[static_cast<size_t>(col * k + row)] - 8) *
            scale_values[static_cast<size_t>(col * k_blocks + row / block_size)]);
    }
  }

  OpTester test("MatMulNBits", 1, kMSDomain);
  test.AddAttribute<int64_t>("K", k);
  test.AddAttribute<int64_t>("N", n);
  test.AddAttribute<int64_t>("block_size", block_size);
  test.AddAttribute<int64_t>("bits", 4);
  test.AddAttribute<int64_t>("accuracy_level", static_cast<int64_t>(0));
  test.AddInput<T>("A", {k, k}, a, false);
  test.AddInput<uint8_t>("B", {n, k_blocks, block_size / 2}, b, true);
  test.AddInput<T>("scales", {n, k_blocks}, scales, true);
  test.AddOptionalInputEdge<uint8_t>();
  test.AddOptionalInputEdge<int32_t>();
  test.AddOptionalInputEdge<T>();
  test.AddOutput<T>("Y", {k, n}, expected);
  test.SetOutputAbsErr("Y", 0.0f);
  test.SetOutputRelErr("Y", 0.0f);

  std::vector<std::unique_ptr<IExecutionProvider>> eps;
  eps.emplace_back(DefaultCudaExecutionProvider());
  SessionOptions session_options;
  session_options.use_per_session_threads = false;
  ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  ASSERT_STATUS_OK(session_options.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBDequantGemmMinM,
                                                                 dequant_gemm_min_m));
  test.Config(session_options);
  test.ConfigEps(std::move(eps));
  test.RunWithConfig();
}

TEST(MatMulNBitsFpAIntBLayout, Int4LargeMDequantGemmRoundTripsExactly) {
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "fpA_intB layout test requires SM80+";
  for (int64_t block_size : {32, 64, 128}) {
    for (const char* min_m : {"512", "0"}) {
      ExpectInt4LargeMDequantGemmExact<MLFloat16>(block_size, min_m);
      ExpectInt4LargeMDequantGemmExact<BFloat16>(block_size, min_m);
    }
  }
}

// The session option takes precedence over the environment, which is consulted only when no entry is set; an invalid
// value from either source fails kernel construction. Only the fpA_intB implementation parses the option, so a build
// without it has nothing to fail on.
TEST(MatMulNBitsFpAIntBLayout, Int8LargeMDequantGemmSessionOption) {
#if !USE_FPA_INTB_GEMM
  GTEST_SKIP() << "Requires fpA_intB kernels";
#else
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "fpA_intB layout test requires SM80+";
  constexpr const char* kEnv = "ORT_FPA_INTB_DEQUANT_GEMM_MIN_M";
  {
    ScopedEnvironmentVariables env{EnvVarMap{{kEnv, "invalid"}}};
    ExpectExactDequantizedWeights(8, false, kLargeMK, "512");
    ExpectExactDequantizedWeights(8, false, kLargeMK, "0");
    ExpectExactDequantizedWeights(8, false, kLargeMK, nullptr, kEnv);
  }
  for (const char* env_value : {"0", "512"}) {
    ScopedEnvironmentVariables env{EnvVarMap{{kEnv, env_value}}};
    ExpectExactDequantizedWeights(8, false, kLargeMK, nullptr);
  }
  for (const char* invalid : {"-1", "", "1x", "many", "2147483648"}) {
    SCOPED_TRACE(std::string("value='") + invalid + "'");
    ExpectExactDequantizedWeights(8, false, kLargeMK, invalid, kOrtSessionOptionsCudaFpAIntBDequantGemmMinM);
  }
#endif
}

// A CUDA-graph-enabled session captures M above the profiled range on the CUTLASS path, which cannot profile while
// capturing. The warmup runs take the dequantize route for this M, so the route has to tune the CUTLASS bucket itself.
// The default profiled range ends at M = 2048, so M = 4096 is outside it. One-hot rows of A keep every result exact
// on both paths, and each run scales A so that a replay that read stale input would be caught.
TEST(MatMulNBitsFpAIntBLayout, Int8LargeMDequantGemmCudaGraphCapture) {
#if !USE_FPA_INTB_GEMM
  GTEST_SKIP() << "Requires fpA_intB kernels";
#else
  if (!HasCudaEnvironment(800)) GTEST_SKIP() << "fpA_intB layout test requires SM80+";

  constexpr int64_t kM = 4096, kGraphN = 256, kGraphK = 512, kBlockSize = 32, kZeroPoint = 128;
  std::vector<uint8_t> codes(static_cast<size_t>(kGraphN * kGraphK));
  unsigned seed = 11;
  for (uint8_t& code : codes) {
    seed = seed * 1103515245u + 12345u;
    code = static_cast<uint8_t>(seed >> 16);
  }
  const std::vector<MLFloat16> scales(static_cast<size_t>(kGraphN * kGraphK / kBlockSize), MLFloat16(1.0f));
  const std::string model = BuildInt8MatMulNBitsModel(kGraphN, kGraphK, codes, scales);

  ScopedCudaStream stream;
  Ort::SessionOptions options;
  options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
  options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBGemm, "1");
  options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBDequantGemmMinM, "512");
  options.SetIntraOpNumThreads(1);
#if defined(ORT_UNIT_TEST_HAS_CUDA_PLUGIN_EP)
  // The plugin library does not export the in-tree provider bridge that AppendExecutionProvider_CUDA_V2 loads, so
  // select the device that unit test main registered.
  Ort::ConstEpDevice cuda_device;
  for (const auto& ep_device : ort_env->GetEpDevices()) {
    if (std::string_view{ep_device.EpName()} == kCudaExecutionProvider) {
      cuda_device = ep_device;
      break;
    }
  }
  if (cuda_device == nullptr) GTEST_SKIP() << "CUDA plugin EP is not registered";
  const std::unordered_map<std::string, std::string> provider_options{
      {"enable_cuda_graph", "1"},
      {"user_compute_stream", std::to_string(reinterpret_cast<uintptr_t>(stream.get()))}};
  options.AppendExecutionProvider_V2(*ort_env, {cuda_device}, provider_options);
#else
  Ort::CUDAProviderOptions cuda_options;
  cuda_options.Update({{"enable_cuda_graph", "1"}});
  cuda_options.UpdateWithValue("user_compute_stream", stream.get());
  options.AppendExecutionProvider_CUDA_V2(*cuda_options);
#endif
  Ort::Session session(*ort_env, model.data(), model.size(), options);

#if defined(ORT_UNIT_TEST_HAS_CUDA_PLUGIN_EP)
  auto allocator = ort_env->GetSharedAllocator(cuda_device.GetMemoryInfo(OrtDeviceMemoryType_DEFAULT));
#else
  Ort::MemoryInfo memory_info("Cuda", OrtArenaAllocator, 0, OrtMemTypeDefault);
  Ort::Allocator allocator(session, memory_info);
#endif
  ASSERT_NE(allocator, nullptr);
  const std::array<int64_t, 2> a_shape{kM, kGraphK}, y_shape{kM, kGraphN};
  auto a_tensor = Ort::Value::CreateTensor(allocator, a_shape.data(), a_shape.size(),
                                           ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
  auto y_tensor = Ort::Value::CreateTensor(allocator, y_shape.data(), y_shape.size(),
                                           ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
  Ort::IoBinding binding(session);
  binding.BindInput("A", a_tensor);
  binding.BindOutput("Y", y_tensor);

  auto run_and_verify = [&](const char* graph_id, float alpha) {
    SCOPED_TRACE(std::string("gpu_graph_id=") + graph_id + " alpha=" + std::to_string(alpha));
    std::vector<MLFloat16> a(static_cast<size_t>(kM * kGraphK), MLFloat16(0.0f));
    for (int64_t row = 0; row < kM; ++row) a[static_cast<size_t>(row * kGraphK + row % kGraphK)] = MLFloat16(alpha);
    ASSERT_EQ(cudaSuccess, cudaMemcpyAsync(a_tensor.GetTensorMutableRawData(), a.data(), a.size() * sizeof(MLFloat16),
                                           cudaMemcpyHostToDevice, stream.get()));
    ASSERT_EQ(cudaSuccess, cudaMemsetAsync(y_tensor.GetTensorMutableRawData(), 0xff,
                                           static_cast<size_t>(kM * kGraphN) * sizeof(MLFloat16), stream.get()));
    // Capture must start with no pending host-issued copies on the user stream.
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.get()));
    Ort::RunOptions run_options;
    run_options.AddConfigEntry("gpu_graph_id", graph_id);
    ASSERT_NO_THROW(session.Run(run_options, binding));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream.get()));
    std::vector<MLFloat16> y(static_cast<size_t>(kM * kGraphN));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(y.data(), y_tensor.GetTensorMutableRawData(), y.size() * sizeof(MLFloat16),
                                      cudaMemcpyDeviceToHost));
    for (int64_t row = 0; row < kM; ++row) {
      for (int64_t col = 0; col < kGraphN; ++col) {
        const int code = codes[static_cast<size_t>(col * kGraphK + row % kGraphK)];
        ASSERT_EQ(y[static_cast<size_t>(row * kGraphN + col)].ToFloat(), alpha * static_cast<float>(code - kZeroPoint))
            << "row=" << row << " column=" << col;
      }
    }
  };

  // Two regular warmup runs, then a capture run, then replays.
  for (float alpha : {1.0f, 2.0f, 4.0f, -1.0f, 0.5f}) {
    ASSERT_NO_FATAL_FAILURE(run_and_verify("1", alpha));
  }
#endif
}

// Covers BF16/INT8 LaunchBf16Int8ShortGemm (9 <= M <= 32): M = 9/16/17/32, group sizes 32/64/128,
// both K-warp counts (N <= 4096 -> 8 K-warps, N > 4096 -> 4 K-warps), partial K-warp iterations
// (K = 384, 640), plus M = 8 / M = 33 and deterministic-compute fallbacks against float64 reference.
TEST(MatMulNBitsFpAIntBLayoutTest, Bf16Int8ShortGemmParityAndFallbacks) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "BF16 INT8 short GEMM requires CUDA SM80+.";
  }

  struct Case {
    const char* name;
    int64_t n;
    int64_t k;
    int64_t block_size;
    std::vector<int64_t> ms;
    bool deterministic;
  };
  const std::vector<Case> cases = {
      {"gs32_kw8_partial_k", 256, 384, 32, {8, 9, 16, 17, 32, 33}, false},
      {"gs64_kw8_partial_k", 256, 640, 64, {9, 16, 32}, false},
      {"gs128_kw8", 256, 512, 128, {9, 17, 32}, false},
      {"gs32_kw4_wide_n", 4224, 512, 32, {9, 16, 32}, false},
      {"gs32_deterministic", 256, 512, 32, {16, 32}, true},
  };

  std::mt19937 rng(20261128u);
  for (const auto& c : cases) {
    const int64_t n_blocks = c.k / c.block_size;
    std::vector<uint8_t> b_codes(static_cast<size_t>(c.n * n_blocks * c.block_size));
    for (auto& code : b_codes) code = static_cast<uint8_t>(rng() & 0xFFu);
    std::vector<BFloat16> scales(static_cast<size_t>(c.n * n_blocks));
    for (auto& sc : scales) {
      const float sign = (rng() & 1u) ? 1.0f : -1.0f;
      sc = BFloat16(sign * (0.002f + 0.001f * static_cast<float>(rng() % 15)));
    }
    std::vector<double> dequant(static_cast<size_t>(c.n * c.k));
    for (int64_t col = 0; col < c.n; ++col) {
      for (int64_t kk = 0; kk < c.k; ++kk) {
        const int code = static_cast<int>(b_codes[static_cast<size_t>(col * c.k + kk)]) - 128;
        const float sc = scales[static_cast<size_t>(col * n_blocks + kk / c.block_size)].ToFloat();
        dequant[static_cast<size_t>(col * c.k + kk)] =
            static_cast<double>(BFloat16(static_cast<float>(code) * sc).ToFloat());
      }
    }

    for (int64_t m : c.ms) {
      SCOPED_TRACE(MakeString(c.name, " M=", m, " N=", c.n, " K=", c.k, " bs=", c.block_size));
      std::vector<BFloat16> a(static_cast<size_t>(m * c.k));
      for (auto& v : a) {
        v = BFloat16(static_cast<float>(static_cast<int>(rng() % 33) - 16) * 0.125f);
      }
      std::vector<BFloat16> expected(static_cast<size_t>(m * c.n));
      for (int64_t row = 0; row < m; ++row) {
        for (int64_t col = 0; col < c.n; ++col) {
          double acc = 0.0;
          for (int64_t kk = 0; kk < c.k; ++kk) {
            acc += static_cast<double>(a[static_cast<size_t>(row * c.k + kk)].ToFloat()) *
                   dequant[static_cast<size_t>(col * c.k + kk)];
          }
          expected[static_cast<size_t>(row * c.n + col)] = BFloat16(static_cast<float>(acc));
        }
      }

      OpTester tester("MatMulNBits", 1, kMSDomain);
      tester.AddAttribute<int64_t>("K", c.k);
      tester.AddAttribute<int64_t>("N", c.n);
      tester.AddAttribute<int64_t>("bits", 8);
      tester.AddAttribute<int64_t>("block_size", c.block_size);
      tester.AddInput<BFloat16>("A", {m, c.k}, a);
      tester.AddInput<uint8_t>("B", {c.n, n_blocks, c.block_size}, b_codes, /*is_initializer=*/true);
      tester.AddInput<BFloat16>("scales", {c.n, n_blocks}, scales, /*is_initializer=*/true);
      tester.AddOutput<BFloat16>("Y", {m, c.n}, expected);
      // Tensor-core INT8 paths (FP32 accumulation) run on SM89+ for non-deterministic M <= 32;
      // SM80/SM86 and fallback paths accumulate in BF16 and need wider tolerance across K=384..640.
      const bool runs_tc = (GetCudaArchitecture() >= 890) && !c.deterministic && (m <= 32);
      tester.SetOutputTolerance(runs_tc ? 2e-2f : 5e-1f, runs_tc ? 2e-2f : 5e-2f);

      std::vector<std::unique_ptr<IExecutionProvider>> eps;
      eps.push_back(DefaultCudaExecutionProvider());
      SessionOptions so;
      so.use_deterministic_compute = c.deterministic;
      ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
      ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBGemm, "1"));
      ASSERT_STATUS_OK(so.config_options.AddConfigEntry("ep.cuda.fpa_intb_profile_m", "16,32"));
      tester.Run(so, OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
    }
  }
}

#if USE_FPA_INTB_GEMM
namespace {

// The kernel that an ORT_FPA_INTB_DEBUG dump names, with the indented lines of its tactic if it has one.
std::string SelectedFpAIntBKernel(const std::string& debug_output) {
  const size_t begin = debug_output.find(" kernel=");
  if (begin == std::string::npos) {
    return "";
  }
  size_t end = debug_output.find('\n', begin);
  while (end != std::string::npos && debug_output.compare(end + 1, 1, "\t") == 0) {
    end = debug_output.find('\n', end + 1);
  }
  return debug_output.substr(begin, end - begin);
}

// Whether the SM 12.0 TMA GEMV takes up to 32 rows of an INT4 [n, k] node with short scales (tma_gemv::IsSupported).
bool ExpectTmaGemv([[maybe_unused]] int64_t n, [[maybe_unused]] int64_t k, [[maybe_unused]] bool short_scales) {
#if defined(ORT_TEST_HAS_SM120_TMA_GEMV)
  return short_scales && GetCudaArchitecture() == 1200 && k % 256 == 0 && n % 64 == 0 && n * k / 16 * 9 >= 14'000'000;
#else
  return false;
#endif
}

// Copies a tactic cache file with its swiglu column set to `swiglu`: "1" hands the tactics of a node without an
// activation to one with activation="swiglu", "0" the other way round.
void CopyTacticsForSwiGlu(const std::filesystem::path& from, const std::filesystem::path& to,
                          const char* swiglu = "1") {
  std::ifstream input(from);
  ORT_ENFORCE(input.is_open(), "No tactic cache file ", from.string());
  std::ofstream output(to);
  std::vector<std::string> columns;
  for (std::string line; std::getline(input, line);) {
    if (line.empty() || line.front() == '#') {
      output << line << "\n";
      continue;
    }
    std::vector<std::string> fields;
    std::istringstream stream(line);
    for (std::string field; std::getline(stream, field, '\t');) fields.push_back(field);
    if (columns.empty()) {
      columns = fields;
    } else {
      fields.at(std::find(columns.begin(), columns.end(), "swiglu") - columns.begin()) = swiglu;
    }
    for (size_t i = 0; i < fields.size(); ++i) output << (i == 0 ? "" : "\t") << fields[i];
    output << "\n";
  }
}

// MatMulNBits activation="swiglu": the N weight rows alternate blocks of 4 gate and 4 up rows, and Y = SiLU(gate) * up
// has N / 2 columns. Every route must equal the default SwiGLU of the unfused projection's output: the fused
// epilogues of the scalar (M = 1) and tensor-core (M = 2..16) INT4 GEMVs, and the staging buffer of the CUTLASS GEMM
// (M = 17, 64) and of the dequantize + cuBLAS route (M = 600). The staged SwiGLU kernel takes a row of 528 blocks in two
// thread blocks, the second one partly filled. `paired_k` is ep.cuda.fpa_intb_gemv_paired_k of the SwiGLU node, which
// must never select the paired-K GEMV.
//
// The profiler times the two nodes separately and may pick kernels that round a projection differently: the scalar
// GEMV accumulates in T, so its sums drift from the FP32 ones with K. So the SwiGLU node first runs the unfused node's
// tactic, handed over in a tactic cache file, for a strict comparison. Then it runs its own tactic, which is handed
// back to an unfused node whose output is the strict reference of that run. The unfused projections are checked against
// a host sum of the same inputs.
//
// On SM 12.0, builds with the TMA GEMV must run up to 32 rows of weights large enough for it in that kernel, whatever
// the tactic.
template <typename T>
void ExpectInt4SwiGluMatchesUnfusedProjection(const char* paired_k, std::initializer_list<int64_t> row_counts,
                                              int64_t kSwiGluK = 1024, bool short_scales = false,
                                              int64_t kSwiGluN = 4224) {
  constexpr int64_t kBlock = 32;
  const int64_t kBlocks = kSwiGluK / kBlock;
  std::mt19937 rng(20261219u);
  std::vector<uint8_t> b(static_cast<size_t>(kSwiGluN * kBlocks * kBlock / 2));
  for (auto& byte : b) byte = static_cast<uint8_t>(rng() & 0xFFu);
  std::vector<T> scales(static_cast<size_t>(kSwiGluN * kBlocks));
  for (auto& sc : scales) {
    const float magnitude = short_scales ? static_cast<float>(1 + rng() % 15) / 1024.0f
                                         : 0.002f + 0.001f * static_cast<float>(rng() % 15);
    sc = T(((rng() & 1u) ? 1.0f : -1.0f) * magnitude);
  }

  struct Result {
    std::vector<T> y;
    std::string kernel;
  };
  const auto run = [&](int64_t m, const std::vector<T>& a, bool swiglu, const std::filesystem::path& tactics) {
    const int64_t n_out = swiglu ? kSwiGluN / 2 : kSwiGluN;
    OpTester tester("MatMulNBits", 1, kMSDomain);
    tester.AddAttribute<int64_t>("K", kSwiGluK);
    tester.AddAttribute<int64_t>("N", kSwiGluN);
    tester.AddAttribute<int64_t>("bits", 4);
    tester.AddAttribute<int64_t>("block_size", kBlock);
    if (swiglu) {
      tester.AddAttribute<std::string>("activation", "swiglu");
    }
    tester.AddInput<T>("A", {m, kSwiGluK}, a);
    tester.AddInput<uint8_t>("B", {kSwiGluN, kBlocks, kBlock / 2}, b, /*is_initializer=*/true);
    tester.AddInput<T>("scales", {kSwiGluN, kBlocks}, scales, /*is_initializer=*/true);
    tester.AddOutput<T>("Y", {m, n_out}, std::vector<T>(static_cast<size_t>(m * n_out)));
    Result result;
    tester.SetCustomOutputVerifier([&](const std::vector<OrtValue>& fetches, const std::string&) {
      const auto& out = fetches[0].Get<Tensor>();
      ASSERT_EQ(out.Shape(), TensorShape({m, n_out}));
      result.y.assign(out.Data<T>(), out.Data<T>() + m * n_out);
    });
    std::vector<std::unique_ptr<IExecutionProvider>> eps;
    eps.push_back(DefaultCudaExecutionProvider());
    SessionOptions so;
    const auto set_option = [&](const char* key, const std::string& value) {
      ORT_THROW_IF_ERROR(so.config_options.AddConfigEntry(key, value.c_str()));
    };
    set_option(kOrtSessionOptionsDisableCPUEPFallback, "1");
    set_option(kOrtSessionOptionsCudaFpAIntBGemm, "1");
    set_option(kOrtSessionOptionsCudaFpAIntBDequantGemmMinM, "512");
    set_option(kOrtSessionOptionsCudaFpAIntBProfileM, std::to_string(m));
    set_option(kOrtSessionOptionsCudaFpAIntBGemvPairedK, swiglu ? paired_k : "0");
    set_option(kOrtSessionOptionsCudaFpAIntBShortGemm, "0");  // an SM 12.x kernel without a fused epilogue
    set_option(kOrtSessionOptionsCudaDisableFpAIntBGemvTc, "0");
    if (!tactics.empty()) {
      set_option("ep.cuda.gemm_tactic_cache_prefix", PathToUTF8String(tactics.native()));
    }
    // The TMA GEMV needs programmatic launches.
    ScopedEnvironmentVariables scoped_env_vars{
        EnvVarMap{{"ORT_FPA_INTB_DEBUG", "1"}, {"ORT_MATMUL_NBITS_PDL", "1"}}};
    testing::internal::CaptureStdout();
    tester.Run(so, OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
    result.kernel = SelectedFpAIntBKernel(testing::internal::GetCapturedStdout());
    return result;
  };

  // A tactic cache outlives its session, so no two pairs of runs may share a file name.
  TemporaryDirectory directory{std::is_same_v<T, BFloat16> ? ORT_TSTR("matmul_nbits_swiglu_tactics_bf16")
                                                           : ORT_TSTR("matmul_nbits_swiglu_tactics_fp16")};
  static int next_pair = 0;
  for (int64_t m : row_counts) {
    SCOPED_TRACE(MakeString("K=", kSwiGluK, " M=", m));
    std::vector<T> a(static_cast<size_t>(m * kSwiGluK));
    for (auto& v : a) v = T(static_cast<float>(static_cast<int>(rng() % 33) - 16) * 0.125f);
    const std::filesystem::path pair = std::filesystem::path(directory.Path()) / std::to_string(next_pair++);
    const auto with_suffix = [&](const char* suffix) { return std::filesystem::path(pair) += suffix; };
    const Result projected = run(m, a, /*swiglu=*/false, with_suffix("_projection"));
    CopyTacticsForSwiGlu(with_suffix("_projection.matmulnbits_fpa_intb.tsv"),
                         with_suffix("_swiglu.matmulnbits_fpa_intb.tsv"));
    const Result fused = run(m, a, /*swiglu=*/true, with_suffix("_swiglu"));
    const Result own_tactic = run(m, a, /*swiglu=*/true, with_suffix("_own_swiglu"));
    CopyTacticsForSwiGlu(with_suffix("_own_swiglu.matmulnbits_fpa_intb.tsv"),
                         with_suffix("_own_projection.matmulnbits_fpa_intb.tsv"), "0");
    const Result own_projected = run(m, a, /*swiglu=*/false, with_suffix("_own_projection"));
    ASSERT_NE(projected.kernel, "");
    ASSERT_EQ(fused.kernel, projected.kernel);
    ASSERT_EQ(own_projected.kernel, own_tactic.kernel);
    EXPECT_EQ(own_tactic.kernel.find("cuda kernel variant: 1"), std::string::npos) << own_tactic.kernel;
    if (m <= 32 && ExpectTmaGemv(kSwiGluN, kSwiGluK, short_scales)) {
      for (const Result* result : {&projected, &fused, &own_tactic, &own_projected}) {
        EXPECT_EQ(result->kernel, " kernel=tma GEMV");
      }
    }
    ASSERT_EQ(projected.y.size(), static_cast<size_t>(m * kSwiGluN));
    ASSERT_EQ(own_projected.y.size(), projected.y.size());
    ASSERT_EQ(fused.y.size(), static_cast<size_t>(m * kSwiGluN / 2));
    ASSERT_EQ(own_tactic.y.size(), fused.y.size());
    for (int64_t row = 0; row < m; ++row) {
      for (int64_t col = row % 129; col < kSwiGluN; col += 129) {
        float want = 0.0f;
        float magnitude = 0.0f;
        for (int64_t i = 0; i < kSwiGluK; ++i) {
          const uint8_t byte = b[static_cast<size_t>((col * kSwiGluK + i) / 2)];
          const int code = ((i & 1) != 0 ? byte >> 4 : byte & 15) - 8;
          const float term = a[static_cast<size_t>(row * kSwiGluK + i)].ToFloat() * static_cast<float>(code) *
                             scales[static_cast<size_t>(col * kBlocks + i / kBlock)].ToFloat();
          want += term;
          magnitude += std::abs(term);
        }
        const size_t index = static_cast<size_t>(row * kSwiGluN + col);
        ASSERT_NEAR(projected.y[index].ToFloat(), want, 2e-3f * magnitude)
            << "row " << row << " column " << col << projected.kernel;
        ASSERT_NEAR(own_projected.y[index].ToFloat(), want, 2e-3f * magnitude)
            << "row " << row << " column " << col << own_projected.kernel;
      }
    }
    // The kernels evaluate the same expression; allow one T rounding step for host / device expf.
    const auto expect_swiglu_of = [&](const Result& projection, const Result& swiglu) {
      for (int64_t row = 0; row < m; ++row) {
        for (int64_t j = 0; j < kSwiGluN / 8; ++j) {
          for (int64_t i = 0; i < 4; ++i) {
            const float gate = projection.y[static_cast<size_t>(row * kSwiGluN + 8 * j + i)].ToFloat();
            const float up = projection.y[static_cast<size_t>(row * kSwiGluN + 8 * j + 4 + i)].ToFloat();
            const float expected = T(gate / (1.0f + std::exp(-gate)) * up).ToFloat();
            const size_t index = static_cast<size_t>(row * kSwiGluN / 2 + 4 * j + i);
            ASSERT_NEAR(swiglu.y[index].ToFloat(), expected, 1e-6f + 8e-3f * std::abs(expected))
                << "row " << row << " output column " << 4 * j + i << swiglu.kernel;
          }
        }
      }
    };
    expect_swiglu_of(projected, fused);
    expect_swiglu_of(own_projected, own_tactic);
  }
}

}  // namespace

TEST(MatMulNBitsFpAIntBLayoutTest, Bf16Int4SwiGluActivationMatchesUnfusedProjection) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "BF16 MatMulNBits requires CUDA SM80+.";
  }
  ExpectInt4SwiGluMatchesUnfusedProjection<BFloat16>("0", {1, 2, 8, 16, 17, 64, 600});
  // Weights large enough for the TMA kernel of SM 12.0, which needs scales of few bits: 8, 16 and 32 rows of tiles.
  ExpectInt4SwiGluMatchesUnfusedProjection<BFloat16>("0", {1, 7, 16, 17, 32}, /*kSwiGluK=*/6144, /*short_scales=*/true);
}

// Forcing the paired-K GEMV for M = 5..8 has no effect on a node with an activation, which that kernel cannot compute.
TEST(MatMulNBitsFpAIntBLayoutTest, Fp16Int4SwiGluActivationIgnoresForcedPairedK) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "MatMulNBits activation requires CUDA SM80+.";
  }
  ExpectInt4SwiGluMatchesUnfusedProjection<MLFloat16>("force", {5, 8, 64});
}

// The TMA GEMV of SM 12.0 with and without SwiGLU, for 8, 16 and 32 rows of tiles: N = 12224 has 96 column tiles, the
// last one half full, with one block per tile on parts with fewer than 192 SMs; N = 1216 has 10, the last one half
// full, with the K range split between two blocks on parts with 20 SMs or more.
TEST(MatMulNBitsFpAIntBLayoutTest, Int4TmaGemvPartialTilesMatchUnfusedProjection) {
  if (!ExpectTmaGemv(12224, 2048, /*short_scales=*/true)) {
    GTEST_SKIP() << "Requires an SM 12.0 device and a build with its TMA GEMV.";
  }
  for (const auto& [n, k] : {std::pair<int64_t, int64_t>{12224, 2048}, std::pair<int64_t, int64_t>{1216, 20480}}) {
    SCOPED_TRACE(MakeString("N=", n));
    ExpectInt4SwiGluMatchesUnfusedProjection<BFloat16>("0", {1, 9, 32}, k, /*short_scales=*/true, n);
    ExpectInt4SwiGluMatchesUnfusedProjection<MLFloat16>("0", {1, 9, 32}, k, /*short_scales=*/true, n);
  }
}

namespace {

// Runs A[m, kK] through an INT4 node on the W8A8 route (option "2") and returns its output and kernel receipt.
template <typename T>
std::pair<std::vector<T>, std::string> RunW8A8Int4(int64_t m, const std::vector<T>& a, const std::vector<uint8_t>& b,
                                                   const std::vector<T>& scales, bool swiglu) {
  constexpr int64_t kBlock = 32;
  const int64_t n_out = swiglu ? kN / 2 : kN;
  OpTester test("MatMulNBits", 1, kMSDomain);
  test.AddAttribute<int64_t>("K", kK);
  test.AddAttribute<int64_t>("N", kN);
  test.AddAttribute<int64_t>("bits", 4);
  test.AddAttribute<int64_t>("block_size", kBlock);
  if (swiglu) {
    test.AddAttribute<std::string>("activation", "swiglu");
  }
  test.AddInput<T>("A", {m, kK}, a);
  test.AddInput<uint8_t>("B", {kN, kK / kBlock, kBlock / 2}, b, /*is_initializer=*/true);
  test.AddInput<T>("scales", {kN, kK / kBlock}, scales, /*is_initializer=*/true);
  test.AddOutput<T>("Y", {m, n_out}, std::vector<T>(static_cast<size_t>(m * n_out)));
  std::vector<T> y;
  test.SetCustomOutputVerifier([&](const std::vector<OrtValue>& fetches, const std::string&) {
    const auto& out = fetches[0].Get<Tensor>();
    ASSERT_EQ(out.Shape(), TensorShape({m, n_out}));
    y.assign(out.Data<T>(), out.Data<T>() + m * n_out);
  });
  SessionOptions so;
  ORT_THROW_IF_ERROR(so.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  ORT_THROW_IF_ERROR(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBGemm, "1"));
  ORT_THROW_IF_ERROR(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaMatMulNBitsW8A8Prefill, "2"));
  // Ordinary GEMM launches are capped at 256 rows, fewer than one staged SwiGLU chunk.
  ScopedEnvironmentVariables env{EnvVarMap{{"ORT_FPA_INTB_W8A8_MIN_M", "512"},
                                           {"ORT_FPA_INTB_W8A8_FUSED", "1"},
                                           {"ORT_FPA_INTB_DEBUG", "1"},
                                           {"ORT_MATMULNBITS_M_CHUNK_SIZE", "256"},
                                           {"ORT_MATMULNBITS_FORCE_CHUNKED", "1"}}};
  std::vector<std::unique_ptr<IExecutionProvider>> eps;
  eps.push_back(DefaultCudaExecutionProvider());
  testing::internal::CaptureStdout();
  test.Run(so, OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
  return {std::move(y), SelectedFpAIntBKernel(testing::internal::GetCapturedStdout())};
}

// The fused W8A8 kernel of SM 12.x stages at most 1024 rows of an activation="swiglu" product at a time: 1025 and 2049
// rows end with a one-row launch. The SwiGLU output must equal the SwiGLU of an unfused node's W8A8 projection.
template <typename T>
void ExpectW8A8Int4SwiGluMatchesUnfusedProjection() {
  constexpr int64_t kBlock = 32;
  std::mt19937 rng(20261231u);
  std::vector<uint8_t> b(static_cast<size_t>(kN * kK / 2));
  for (auto& byte : b) byte = static_cast<uint8_t>(rng() & 0xFFu);
  std::vector<T> scales(static_cast<size_t>(kN * kK / kBlock));
  for (auto& sc : scales) sc = T(((rng() & 1u) ? 1.0f : -1.0f) * static_cast<float>(1 + rng() % 15) / 256.0f);
  for (const int64_t m : {1024, 1025, 2049}) {
    SCOPED_TRACE(MakeString("M=", m));
    std::vector<T> a(static_cast<size_t>(m * kK));
    for (auto& v : a) v = T(static_cast<float>(static_cast<int>(rng() % 33) - 16) * 0.125f);
    const auto [projection, projection_kernel] = RunW8A8Int4(m, a, b, scales, /*swiglu=*/false);
    // 4-bit weights have no W8A8 route without the fused kernel, which needs native SM 12.0 code.
    if (projection_kernel != " kernel=w8a8_int8_tc fused") {
#if defined(ORT_TEST_HAS_SM120_FUSED_W8A8)
      ASSERT_NE(GetCudaArchitecture(), 1200) << projection_kernel;
#endif
      GTEST_SKIP() << "No fused W8A8 kernel for this device: " << projection_kernel;
    }
    const auto [swiglu, swiglu_kernel] = RunW8A8Int4(m, a, b, scales, /*swiglu=*/true);
    ASSERT_EQ(swiglu_kernel, " kernel=w8a8_int8_tc fused");
    ASSERT_EQ(projection.size(), static_cast<size_t>(m * kN));
    ASSERT_EQ(swiglu.size(), static_cast<size_t>(m * kN / 2));
    for (int64_t row = 0; row < m; ++row) {
      for (int64_t j = 0; j < kN / 8; ++j) {
        for (int64_t i = 0; i < 4; ++i) {
          const float gate = projection[static_cast<size_t>(row * kN + 8 * j + i)].ToFloat();
          const float up = projection[static_cast<size_t>(row * kN + 8 * j + 4 + i)].ToFloat();
          const float expected = T(gate / (1.0f + std::exp(-gate)) * up).ToFloat();
          const size_t index = static_cast<size_t>(row * kN / 2 + 4 * j + i);
          ASSERT_NEAR(swiglu[index].ToFloat(), expected, 1e-6f + 8e-3f * std::abs(expected))
              << "row " << row << " output column " << 4 * j + i;
        }
      }
    }
  }
}

}  // namespace

TEST(MatMulNBitsFpAIntBLayoutTest, W8A8Int4SwiGluMatchesUnfusedProjection) {
  if (GetCudaArchitecture() / 100 != 12) {
    GTEST_SKIP() << "The fused W8A8 kernel with the SwiGLU consumer requires SM 12.x.";
  }
  {
    SCOPED_TRACE("fp16");
    ExpectW8A8Int4SwiGluMatchesUnfusedProjection<MLFloat16>();
  }
  {
    SCOPED_TRACE("bf16");
    ExpectW8A8Int4SwiGluMatchesUnfusedProjection<BFloat16>();
  }
}

namespace {

// The output of a [rows, depth] x INT4 [cols, depth] MatMulNBits (block size 32) with ep.cuda.matmul_nbits_fp8_prefill.
// Expects its large-M route to be the FP8 one if `fp8`, else the dequantize + cuBLAS one from 512 rows on.
template <typename T>
std::vector<float> RunWithFp8Prefill(int64_t rows, int64_t cols, int64_t depth, const std::vector<T>& a,
                                     const std::vector<uint8_t>& b, const std::vector<T>& scales, bool swiglu, bool fp8,
                                     int declined_launch = -1) {
  constexpr int64_t kBlock = 32;
  const int64_t n_out = swiglu ? cols / 2 : cols;
  OpTester test("MatMulNBits", 1, kMSDomain);
  test.AddAttribute<int64_t>("K", depth);
  test.AddAttribute<int64_t>("N", cols);
  test.AddAttribute<int64_t>("bits", 4);
  test.AddAttribute<int64_t>("block_size", kBlock);
  if (swiglu) {
    test.AddAttribute<std::string>("activation", "swiglu");
  }
  test.AddInput<T>("A", {rows, depth}, a);
  test.AddInput<uint8_t>("B", {cols, depth / kBlock, kBlock / 2}, b, /*is_initializer=*/true);
  test.AddInput<T>("scales", {cols, depth / kBlock}, scales, /*is_initializer=*/true);
  test.AddOutput<T>("Y", {rows, n_out}, std::vector<T>(static_cast<size_t>(rows * n_out)));
  std::vector<float> y;
  test.SetCustomOutputVerifier([&](const std::vector<OrtValue>& fetches, const std::string&) {
    const auto& out = fetches[0].Get<Tensor>();
    ASSERT_EQ(out.Shape(), TensorShape({rows, n_out}));
    for (const T value : out.DataAsSpan<T>()) y.push_back(value.ToFloat());
  });
  std::vector<std::unique_ptr<IExecutionProvider>> eps;
  eps.push_back(DefaultCudaExecutionProvider());
  SessionOptions so;
  ORT_THROW_IF_ERROR(so.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  ORT_THROW_IF_ERROR(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBGemm, "1"));
  ORT_THROW_IF_ERROR(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBDequantGemmMinM, "512"));
  ORT_THROW_IF_ERROR(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaMatMulNBitsFp8Prefill, "1"));
  ScopedEnvironmentVariables scoped_env_vars{EnvVarMap{
      {"ORT_FPA_INTB_DEBUG", "1"},
      {"ORT_TEST_ONLY_MATMUL_NBITS_FP8_PREFILL_DECLINED_LAUNCH", std::to_string(declined_launch)}}};
  testing::internal::CaptureStdout();
  test.Run(so, OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &eps);
  const std::string debug_output = testing::internal::GetCapturedStdout();
  EXPECT_EQ(debug_output.find("kernel=fp8 cuBLASLt") != std::string::npos, fp8) << debug_output;
  EXPECT_EQ(debug_output.find("kernel=dequant+cuBLAS") != std::string::npos, !fp8 && rows >= 512) << debug_output;
  return y;
}

// MatMulNBits with ep.cuda.matmul_nbits_fp8_prefill on `rows` rows with one nonzero activation each. The activations
// need more mantissa bits than E4M3 has (relative to their power-of-two row scale), while every weight (q - 8) * s with
// power-of-two group scales s fits E4M3 exactly. From 512 rows (the large-M route, here two 8192-row activation chunks)
// each output must equal E4M3(a / scale) * scale * w exactly, which differs from the exact a * w of the other routes,
// so it pins down the FP8 route, its rounding, the weight layout and both scales; fewer rows, and builds without the route
// (cuBLAS before 12.9), must keep a * w. With
// activation="swiglu" the products go through the SwiGLU staging (one rounding step for host / device expf).
// declined_launch >= 0 makes that FP8 GEMM launch act as one without a cuBLASLt algorithm: every row must then be
// a * w, also those that earlier launches had already written.
template <typename T>
void ExpectFp8PrefillOneHotRows(int64_t rows, bool swiglu, int declined_launch = -1) {
  constexpr int64_t kCols = 128, kDepth = 256, kBlock = 32, kGroups = kDepth / kBlock;
  const bool fp8 = ORT_MATMUL_NBITS_FP8_PREFILL && rows >= 512 && declined_launch < 0;
  std::mt19937 rng(20261221u);
  std::vector<int> code(static_cast<size_t>(kCols * kDepth));
  std::vector<uint8_t> b(static_cast<size_t>(kCols * kDepth / 2), 0);
  for (size_t i = 0; i < code.size(); ++i) {
    code[i] = static_cast<int>(rng() % 16);
    b[i / 2] |= static_cast<uint8_t>(code[i] << (4 * (i % 2)));
  }
  std::vector<float> group_scale(static_cast<size_t>(kCols * kGroups));
  std::vector<T> scales(group_scale.size());
  for (size_t i = 0; i < scales.size(); ++i) {
    group_scale[i] = std::ldexp(1.0f, static_cast<int>(rng() % 3) - 1);  // 0.5, 1 or 2
    scales[i] = T(group_scale[i]);
  }
  // The activation as the FP8 route rounds it: a / s to the nearest E4M3 value (ties to even), with s the smallest
  // power of two that keeps |a| / s <= 448.
  const auto e4m3 = [](float v) {
    int e = 0;
    const float f = std::frexp(std::abs(v), &e);  // 448 = 0.875 * 2^9
    const float s = std::ldexp(1.0f, e - 9 + (f > 0.875f ? 1 : 0));
    return Float8E4M3FN(v / s).ToFloat() * s;
  };
  std::vector<T> a(static_cast<size_t>(rows * kDepth), T(0.0f));
  std::vector<float> a_used(static_cast<size_t>(rows));
  std::vector<int64_t> a_col(static_cast<size_t>(rows));
  int inexact = 0;
  for (int64_t r = 0; r < rows; ++r) {
    // +-(1 + j / 64) * 2^e: seven significant bits, exact in BF16 and FP16.
    const float sign = (rng() & 1u) ? -1.0f : 1.0f;
    const float v = sign * (1.0f + static_cast<float>(1 + rng() % 63) / 64.0f) *
                    std::ldexp(1.0f, static_cast<int>(rng() % 5) - 2);
    a_col[r] = static_cast<int64_t>(rng() % kDepth);
    a[static_cast<size_t>(r * kDepth + a_col[r])] = T(v);
    a_used[r] = fp8 ? e4m3(v) : v;
    inexact += e4m3(v) != v;
  }
  ASSERT_GT(inexact, rows / 2);  // most rows tell E4M3 activations from exact ones
  const auto weight = [&](int64_t n, int64_t k) {
    return static_cast<float>(code[static_cast<size_t>(n * kDepth + k)] - 8) *
           group_scale[static_cast<size_t>(n * kGroups + k / kBlock)];
  };
  const int64_t n_out = swiglu ? kCols / 2 : kCols;
  std::vector<float> expected(static_cast<size_t>(rows * n_out));
  for (int64_t r = 0; r < rows; ++r) {
    // One product per output, rounded once to T.
    const auto y = [&](int64_t n) { return T(a_used[r] * weight(n, a_col[r])).ToFloat(); };
    for (int64_t c = 0; c < n_out; ++c) {
      if (swiglu) {
        const float gate = y(8 * (c / 4) + c % 4);
        const float up = y(8 * (c / 4) + 4 + c % 4);
        expected[static_cast<size_t>(r * n_out + c)] = T(gate / (1.0f + std::exp(-gate)) * up).ToFloat();
      } else {
        expected[static_cast<size_t>(r * n_out + c)] = y(c);
      }
    }
  }

  const std::vector<float> y = RunWithFp8Prefill(rows, kCols, kDepth, a, b, scales, swiglu, fp8, declined_launch);
  ASSERT_EQ(y.size(), expected.size());
  int bad = 0;
  for (int64_t i = 0; i < rows * n_out; ++i) {
    const float got = y[static_cast<size_t>(i)];
    const float want = expected[static_cast<size_t>(i)];
    const float tolerance = swiglu ? 1e-6f + 8e-3f * std::abs(want) : 0.0f;
    if (!(std::abs(got - want) <= tolerance) && bad++ < 5) {
      ADD_FAILURE() << "row " << i / n_out << ", column " << i % n_out << ": got " << got << ", expected " << want;
    }
  }
  ASSERT_EQ(bad, 0);
}

}  // namespace

TEST(MatMulNBitsFpAIntBLayoutTest, Fp8PrefillRoundsLargeMProductsToE4M3) {
  if (GetCudaArchitecture() != 900) {
    GTEST_SKIP() << "MatMulNBits FP8 prefill runs on SM 9.0";
  }
  for (int64_t rows : {64, 8704}) {
    for (bool swiglu : {false, true}) {
      SCOPED_TRACE(MakeString("rows=", rows, " swiglu=", swiglu));
      ExpectFp8PrefillOneHotRows<MLFloat16>(rows, swiglu);
      ExpectFp8PrefillOneHotRows<BFloat16>(rows, swiglu);
    }
  }
}

#if ORT_MATMUL_NBITS_FP8_PREFILL
// The limits of the power-of-two operand scales; every product below is exact in E4M3 and BF16.
// - A row with a maximum of exactly 448 has scale 1, and a column with a bound of exactly 448 * 2^-5 has 2^-5. A scale
//   twice as large would flush the smallest E4M3 value, 2^-9 times the scale, which the row and the column also hold.
// - A group scale of 2^100 or 2^126 with code 9 is a finite weight, although its column's bound, 8 times the scale, is
//   beyond FP32 for 2^126. There the FP8 GEMM would overflow before it applies the row scale, so the node declines it.
TEST(MatMulNBitsFpAIntBLayoutTest, Fp8PrefillScaleLimits) {
  if (GetCudaArchitecture() != 900) {
    GTEST_SKIP() << "MatMulNBits FP8 prefill runs on SM 9.0";
  }
  constexpr int64_t kRows = 512, kCols = 128, kDepth = 256, kBlock = 32, kGroups = kDepth / kBlock;
  for (int large_exponent : {100, 126}) {
    SCOPED_TRACE(MakeString("large_exponent=", large_exponent));
    std::vector<int> code(static_cast<size_t>(kCols * kDepth), 8);
    std::vector<float> group_scale(static_cast<size_t>(kCols * kGroups), 1.0f);
    for (int64_t n = 0; n < kCols; ++n) {
      int* column = code.data() + n * kDepth;
      float* column_scale = group_scale.data() + n * kGroups;
      if (n % 2 == 0) {
        column_scale[0] = std::ldexp(1.0f, large_exponent);
        std::fill_n(column, kBlock, 9);
      } else {
        column_scale[0] = 1.75f;  // code 0 is -14 = -448 * 2^-5
        column[0] = 0;
        column_scale[1] = std::ldexp(1.0f, -14);
        std::fill_n(column + kBlock, kBlock, 9);
      }
    }
    std::vector<float> activation(static_cast<size_t>(kRows * kDepth), 0.0f);
    for (int64_t r = 0; r < kRows; ++r) {
      float* row = activation.data() + r * kDepth;
      switch (r % 4) {
        case 0:
          row[0] = 1.0f;
          break;
        case 1:
          row[0] = std::ldexp(1.0f, -10);
          break;
        case 2:
          row[kBlock] = 1.0f;
          break;
        default:
          row[kBlock] = std::ldexp(1.0f, -9);
          row[2 * kBlock] = 448.0f;  // every weight is zero there
          break;
      }
    }
    std::vector<uint8_t> b(static_cast<size_t>(kCols * kDepth / 2), 0);
    for (size_t i = 0; i < code.size(); ++i) b[i / 2] |= static_cast<uint8_t>(code[i] << (4 * (i % 2)));
    std::vector<BFloat16> a, scales;
    for (float v : activation) a.push_back(BFloat16(v));
    for (float v : group_scale) scales.push_back(BFloat16(v));

    const std::vector<float> y = RunWithFp8Prefill(kRows, kCols, kDepth, a, b, scales, /*swiglu=*/false,
                                                   /*fp8=*/large_exponent == 100);
    ASSERT_EQ(y.size(), static_cast<size_t>(kRows * kCols));
    for (int64_t r = 0; r < kRows; ++r) {
      for (int64_t n = 0; n < kCols; ++n) {
        float expected = 0.0f;
        for (int64_t k = 0; k < 2 * kBlock; k += kBlock) {
          expected += activation[static_cast<size_t>(r * kDepth + k)] *
                      static_cast<float>(code[static_cast<size_t>(n * kDepth + k)] - 8) *
                      group_scale[static_cast<size_t>(n * kGroups + k / kBlock)];
        }
        ASSERT_EQ(y[static_cast<size_t>(r * kCols + n)], expected) << "row " << r << ", column " << n;
      }
    }
  }
}

TEST(MatMulNBitsFpAIntBLayoutTest, Fp8PrefillRecomputesAfterALaterDeclinedLaunch) {
  if (GetCudaArchitecture() != 900) {
    GTEST_SKIP() << "MatMulNBits FP8 prefill runs on SM 9.0";
  }
  for (int declined_launch : {0, 1}) {
    for (bool swiglu : {false, true}) {
      SCOPED_TRACE(MakeString("declined_launch=", declined_launch, " swiglu=", swiglu));
      ExpectFp8PrefillOneHotRows<MLFloat16>(8704, swiglu, declined_launch);
      ExpectFp8PrefillOneHotRows<BFloat16>(8704, swiglu, declined_launch);
    }
  }
}
#endif

TEST(MatMulNBitsFpAIntBLayoutTest, Fp8PrefillOptionAcceptsOnlyZeroOrOne) {
  if (!HasCudaEnvironment(800)) {
    GTEST_SKIP() << "fpA_intB MatMulNBits requires CUDA SM80+.";
  }
  OpTester test("MatMulNBits", 1, kMSDomain);
  test.AddAttribute<int64_t>("K", kK);
  test.AddAttribute<int64_t>("N", kN);
  test.AddAttribute<int64_t>("bits", 4);
  test.AddAttribute<int64_t>("block_size", 32);
  test.AddInput<MLFloat16>("A", {1, kK}, std::vector<MLFloat16>(kK, MLFloat16(0.0f)));
  test.AddInput<uint8_t>("B", {kN, kK / 32, 16}, std::vector<uint8_t>(kN * kK / 2, 0x88), true);
  test.AddInput<MLFloat16>("scales", {kN, kK / 32}, std::vector<MLFloat16>(kN * kK / 32, MLFloat16(1.0f)), true);
  test.AddOutput<MLFloat16>("Y", {1, kN}, std::vector<MLFloat16>(kN, MLFloat16(0.0f)));
  std::vector<std::unique_ptr<IExecutionProvider>> eps;
  eps.push_back(DefaultCudaExecutionProvider());
  SessionOptions so;
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1"));
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaFpAIntBGemm, "1"));
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry(kOrtSessionOptionsCudaMatMulNBitsFp8Prefill, "2"));
  test.Run(so, OpTester::ExpectResult::kExpectFailure, "Invalid MatMulNBits FP8 prefill option", {}, nullptr, &eps);
}
#endif  // USE_FPA_INTB_GEMM

}  // namespace test
}  // namespace onnxruntime

#endif
