// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Tests of the tensor-core INT8 GEMV (fpA_intB_gemv/int8_tc_gemv.cuh) through fpA_intB_gemv::kernel_launcher:
//  ./onnxruntime_provider_test --gtest_filter=CUDA_EP_Unittest.All
#if USE_FPA_INTB_GEMM
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include "contrib_ops/cuda/llm/fpA_intB_gemv/fpA_intB_gemv.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace wo = onnxruntime::llm::kernels::fpA_intB_gemv;

namespace {

using bf16 = __nv_bfloat16;

// The weight layout of the SM80 packing, which MatMulNBits uses for SM 9.0 devices as well (the kernel arch passed to
// kernel_launcher).
constexpr int kPackingArch = 80;

void CheckCuda(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
}

class DeviceBuffer {
 public:
  explicit DeviceBuffer(size_t bytes) : bytes_(bytes) {
    CheckCuda(cudaMalloc(&data_, bytes));
  }
  ~DeviceBuffer() {
    cudaFree(data_);
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  void* data() const { return data_; }
  size_t bytes() const { return bytes_; }
  void Upload(const void* src) { CheckCuda(cudaMemcpy(data_, src, bytes_, cudaMemcpyHostToDevice)); }

 private:
  void* data_ = nullptr;
  size_t bytes_;
};

// A BF16 x symmetric INT8 group-wise problem. The weight bytes are random: the scalar kernel defines what a byte of the
// interleaved layout means, and the tensor-core kernel has to read the same weights.
struct Problem {
  Problem(int m_, int n_, int k_, int group_size_, uint32_t seed)
      : m(m_),
        n(n_),
        k(k_),
        group_size(group_size_),
        act(static_cast<size_t>(m_) * k_),
        weight(static_cast<size_t>(n_) * k_),
        scales(static_cast<size_t>(k_ / group_size_) * n_),
        d_act(act.size() * sizeof(bf16)),
        d_weight(weight.size()),
        d_scales(scales.size() * sizeof(bf16)),
        d_out(static_cast<size_t>(m_) * n_ * sizeof(bf16)) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> act_dist(-1.f, 1.f);
    std::uniform_real_distribution<float> scale_dist(0.05f, 1.5f);
    for (bf16& v : act) {
      v = __float2bfloat16(act_dist(gen));
    }
    for (uint8_t& v : weight) {
      v = static_cast<uint8_t>(gen() & 0xFF);
    }
    for (bf16& s : scales) {
      s = __float2bfloat16(((gen() & 1) != 0 ? 1.f : -1.f) * scale_dist(gen));
    }
    d_weight.Upload(weight.data());
    d_scales.Upload(scales.data());
    UploadActivations();
  }

  void UploadActivations() { d_act.Upload(act.data()); }

  // Row t becomes `value` at K position first + t (zero elsewhere), for all rows.
  void SetOneHotActivations(int first, float value = 1.f) {
    std::fill(act.begin(), act.end(), __float2bfloat16(0.f));
    for (int t = 0; t < m; ++t) {
      act[static_cast<size_t>(t) * k + first + t] = __float2bfloat16(value);
    }
    UploadActivations();
  }

  int m, n, k, group_size;
  std::vector<bf16> act;        // [m][k]
  std::vector<uint8_t> weight;  // interleaved, n * k bytes
  std::vector<bf16> scales;     // [k / group_size][n]
  DeviceBuffer d_act, d_weight, d_scales, d_out;
};

// Scales of random sign and 7-bit mantissa with exponents spread over 2^-133 .. 2^100 (including bf16 subnormals), so
// that (q - 128) * scale rounds to bf16 in many different ways. Columns 0..7 hold +-2^64, +-2^-80, +-2^-127 and
// +-2^-130 in every group.
void SetWideRangeScales(Problem& p, uint32_t seed) {
  std::mt19937 gen(seed);
  for (bf16& s : p.scales) {
    const float magnitude =
        std::ldexp(1.f + static_cast<float>(gen() % 128) / 128.f, static_cast<int>(gen() % 234) - 133);
    s = __float2bfloat16(((gen() & 1) != 0 ? 1.f : -1.f) * magnitude);
  }
  constexpr float kExtremes[] = {0x1p64f, -0x1p64f, 0x1p-80f, -0x1p-80f, 0x1p-127f, -0x1p-127f, 0x1p-130f, -0x1p-130f};
  for (int g = 0; g < p.k / p.group_size; ++g) {
    for (int c = 0; c < 8; ++c) {
      p.scales[static_cast<size_t>(g) * p.n + c] = __float2bfloat16(kExtremes[c]);
    }
  }
  p.d_scales.Upload(p.scales.data());
}

class Int8TensorCoreGemvTest : public ::testing::Test {
 protected:
  int DeviceSm() const { return prop_.major * 10 + prop_.minor; }

  void SetUp() override {
    int device = 0;
    CheckCuda(cudaGetDevice(&device));
    CheckCuda(cudaGetDeviceProperties(&prop_, device));
    if (DeviceSm() < 89) {
      GTEST_SKIP() << "The tensor-core INT8 GEMV is enabled on SM 8.9 and newer only";
    }
    CheckCuda(cudaStreamCreate(&stream_));
  }

  void TearDown() override {
    if (stream_ != nullptr) {
      cudaStreamDestroy(stream_);
    }
  }

  static std::vector<int> GroupSizes() {
#if USE_COMPACT_FPA_INTB_GEMM
    return {32};
#else
    return {32, 64, 128};
#endif
  }

  // Launches rows [first_row, first_row + rows) of the problem and returns their [rows][n] output. `reported_sm` and
  // `sm_count` are what MatMulNBits reports to the dispatcher (defaults to this device's SM). A non-null `log`
  // receives the debug line of the launch.
  std::vector<bf16> Run(Problem& p, int rows, int first_row, bool tensor_core, int sm_count,
                        std::string* log = nullptr, int reported_sm = -1, float alpha = 1.f) {
    if (reported_sm < 0) {
      reported_sm = DeviceSm();
    }
    wo::Params params(static_cast<const bf16*>(p.d_act.data()) + static_cast<size_t>(first_row) * p.k, nullptr,
                      p.d_weight.data(), p.d_scales.data(), nullptr, nullptr, p.d_out.data(), alpha, rows, p.n, p.k,
                      p.group_size, wo::KernelType::BF16Int8Groupwise);
    params.device_sm = reported_sm;
    params.device_sm_count = sm_count;
    params.tensor_core = tensor_core;
    params.debug = log != nullptr;
    // Start from a NaN pattern so that an output that is never written cannot match by accident.
    CheckCuda(cudaMemsetAsync(p.d_out.data(), 0xFF, p.d_out.bytes(), stream_));
    if (log != nullptr) {
      testing::internal::CaptureStdout();
    }
    try {
      wo::kernel_launcher(kPackingArch, params, stream_);
      CheckCuda(cudaGetLastError());
      CheckCuda(cudaStreamSynchronize(stream_));
    } catch (...) {
      if (log != nullptr) {
        testing::internal::GetCapturedStdout();
      }
      throw;
    }
    if (log != nullptr) {
      *log = testing::internal::GetCapturedStdout();
    }
    return ReadOutput(p, rows);
  }

  // Whether the launches that ask for it must overlap the previous kernel here.
  bool MustOverlap() const {
#ifdef HAS_SM90_OR_LATER
    return prop_.major >= 9;
#else
    return false;
#endif
  }

  struct OverlapRequest {
    bool programmatic_launch = true;
    bool constant_weights = true;
    int prefetch_steps = 0;
    // Launch as MatMulNBits does without a tuned tactic, which requires the overlap.
    bool overlap_only = false;
  };

  // Launches the tensor-core kernel for all rows. Returns their output and whether the launch overlapped the previous
  // kernel, or nothing if there was no launch.
  std::optional<std::pair<std::vector<bf16>, bool>> Launch(Problem& p, const OverlapRequest& request) {
    wo::Params params(p.d_act.data(), nullptr, p.d_weight.data(), p.d_scales.data(), nullptr, nullptr, p.d_out.data(),
                      1.f, p.m, p.n, p.k, p.group_size, wo::KernelType::BF16Int8Groupwise);
    params.device_sm = DeviceSm();
    params.device_sm_count = prop_.multiProcessorCount;
    params.tensor_core = true;
    params.programmatic_launch = request.programmatic_launch;
    params.constant_weights = request.constant_weights;
    params.prefetch_steps = request.prefetch_steps;
    CheckCuda(cudaMemsetAsync(p.d_out.data(), 0xFF, p.d_out.bytes(), stream_));
    if (!request.overlap_only) {
      wo::kernel_launcher(kPackingArch, params, stream_);
    } else if (!wo::LaunchBf16Int8TcGemvOverlapping(params, stream_)) {
      return std::nullopt;
    }
    CheckCuda(cudaStreamSynchronize(stream_));
    return std::pair{ReadOutput(p, p.m), params.overlapped};
  }

  std::vector<bf16> RunShortGemm(Problem& p, int rows) {
    wo::Params params(p.d_act.data(), nullptr, p.d_weight.data(), p.d_scales.data(), nullptr, nullptr,
                      p.d_out.data(), 1.f, rows, p.n, p.k, p.group_size, wo::KernelType::BF16Int8Groupwise);
    params.device_sm = DeviceSm();
    params.device_sm_count = prop_.multiProcessorCount;
    CheckCuda(cudaMemsetAsync(p.d_out.data(), 0xFF, p.d_out.bytes(), stream_));
    EXPECT_TRUE(wo::LaunchBf16Int8ShortGemm(params, stream_));
    CheckCuda(cudaGetLastError());
    CheckCuda(cudaStreamSynchronize(stream_));
    return ReadOutput(p, rows);
  }

  static std::vector<bf16> ReadOutput(const Problem& p, int rows) {
    std::vector<bf16> out(static_cast<size_t>(rows) * p.n);
    CheckCuda(cudaMemcpy(out.data(), p.d_out.data(), out.size() * sizeof(bf16), cudaMemcpyDeviceToHost));
    return out;
  }

  // The dequantized weights [n][k] as the scalar kernel reads the weight bytes. A one-hot activation row makes an output
  // the single product bf16((q - 128) * scale), so probing every K position recovers the whole matrix.
  std::vector<float> ProbeWeights(Problem& p) {
    EXPECT_EQ(p.m, 8);
    const std::vector<bf16> saved = p.act;
    std::vector<float> w(static_cast<size_t>(p.n) * p.k);
    for (int first = 0; first < p.k; first += 8) {
      p.SetOneHotActivations(first);
      const std::vector<bf16> out = Run(p, 8, 0, false, prop_.multiProcessorCount);
      for (int t = 0; t < 8; ++t) {
        for (int c = 0; c < p.n; ++c) {
          w[static_cast<size_t>(c) * p.k + first + t] = __bfloat162float(out[static_cast<size_t>(t) * p.n + c]);
        }
      }
    }
    p.act = saved;
    p.UploadActivations();
    return w;
  }

  // Every output within the bf16 rounding of the double-precision result, plus the fp32 accumulation error.
  static void ExpectMatchesReference(const Problem& p, const std::vector<float>& w, const std::vector<bf16>& out,
                                     int rows) {
    int bad = 0;
    for (int t = 0; t < rows; ++t) {
      const bf16* a = &p.act[static_cast<size_t>(t) * p.k];
      for (int c = 0; c < p.n; ++c) {
        const float* wc = &w[static_cast<size_t>(c) * p.k];
        double ref = 0.0;
        double abs_sum = 0.0;
        for (int i = 0; i < p.k; ++i) {
          const double term = static_cast<double>(wc[i]) * static_cast<double>(__bfloat162float(a[i]));
          ref += term;
          abs_sum += std::abs(term);
        }
        const double got = static_cast<double>(__bfloat162float(out[static_cast<size_t>(t) * p.n + c]));
        if (!(std::abs(got - ref) <= 0.0042 * std::abs(ref) + 1e-6 * abs_sum) && bad++ < 5) {
          ADD_FAILURE() << "row " << t << " column " << c << ": got " << got << ", reference " << ref
                        << " (n=" << p.n << " k=" << p.k << " group=" << p.group_size << " rows=" << rows << ")";
        }
      }
    }
    EXPECT_EQ(bad, 0);
  }

  static bool BitwiseEqual(const std::vector<bf16>& a, const bf16* b) {
    return std::memcmp(a.data(), b, a.size() * sizeof(bf16)) == 0;
  }

  // One-hot activation rows at every K position (8 per launch): compare each launch configuration to the scalar
  // kernel. N = 480 covers the single-column-tile variants (including SM 8.9's depth-1 launch); N = 512 with one
  // reported SM selects two column tiles.
  void ExpectOneHotMatchesScalarKernel(Problem& p) {
    struct Expected {
      int n;
      int sm_count;
      int reported_sm;
      const char* config;
    };
    const Expected expected[] = {{480, 16, 89, "KWarps=8 Depth=1 BlocksPerSm=2"},
                                 {480, 16, 90, "KWarps=8 Depth=4 BlocksPerSm=2"},
                                 {480, 11, 90, "KWarps=8 Depth=2 BlocksPerSm=3"},
                                 {480, 8, 90, "KWarps=8 Depth=2 BlocksPerSm=4"},
                                 {480, 5, 90, "KWarps=4 Depth=2 BlocksPerSm=7"},
                                 {480, 2, 90, "KWarps=4 Depth=2 BlocksPerSm=8"},
                                 {512, 1, 90, "KWarps=4 Depth=2 BlocksPerSm=5"}};
    ASSERT_TRUE(p.n == 480 || p.n == 512);
    for (int first = 0; first < p.k; first += 8) {
      p.SetOneHotActivations(first);
      const std::vector<bf16> scalar = Run(p, 8, 0, false, prop_.multiProcessorCount);
      for (const Expected& e : expected) {
        if (p.n != e.n) continue;
        // Capturing stdout is slow, so only the first launch of a configuration reports it.
        std::string log;
        const std::vector<bf16> tc = Run(p, 8, 0, true, e.sm_count, first == 0 ? &log : nullptr, e.reported_sm);
        if (first == 0) {
          ASSERT_NE(log.find("tensor_core=1"), std::string::npos) << log;
          ASSERT_NE(log.find(e.config), std::string::npos) << log;
        }
        int mismatches = 0;
        for (size_t i = 0; i < tc.size(); ++i) {
          if (__bfloat162float(tc[i]) != __bfloat162float(scalar[i]) && mismatches++ < 3) {
            ADD_FAILURE() << "K positions " << first << ".." << first + 7 << ", row " << i / p.n << ", column "
                          << i % p.n << ": tensor core " << __bfloat162float(tc[i]) << ", scalar "
                          << __bfloat162float(scalar[i]) << ", " << e.config;
          }
        }
        ASSERT_EQ(mismatches, 0);
      }
    }
  }

  cudaDeviceProp prop_{};
  cudaStream_t stream_ = nullptr;
};

}  // namespace

// A one-hot activation row makes the output the dequantized weight at one K position. The scalar kernel and the
// tensor-core kernel round (q - 128) * scale to bf16 once, so their outputs have to be equal as values (a zero result
// may have either sign); probing every K position checks the weight layout (the K order inside a 64-wide tile, the
// column pairs and the scale rows) of every launch configuration. N = 480 is 30 blocks, which the reported SM counts
// 16 / 11 / 8 / 5 / 2 spread over five single-column-tile configurations. N = 512 covers the two-column-tile kernel.
TEST_F(Int8TensorCoreGemvTest, OneHotActivationsMatchScalarKernel) {
  for (int group_size : GroupSizes()) {
    std::vector<int> ks = {128, 384, 640};
    if (group_size == 32) {
      ks.push_back(2560);
    }
    for (int k : ks) {
      SCOPED_TRACE("group=" + std::to_string(group_size) + " k=" + std::to_string(k));
      Problem p(8, 480, k, group_size, 1);
      ASSERT_NO_FATAL_FAILURE(ExpectOneHotMatchesScalarKernel(p));
    }
  }
  Problem two_col_tiles(8, 512, 640, 32, 1);
  ASSERT_NO_FATAL_FAILURE(ExpectOneHotMatchesScalarKernel(two_col_tiles));
}

// The same probe with group scales over most of the bf16 range, so the products round in many different ways.
TEST_F(Int8TensorCoreGemvTest, WideScaleRangeMatchesScalarKernel) {
  for (int group_size : GroupSizes()) {
    SCOPED_TRACE("group=" + std::to_string(group_size));
    Problem p(8, 480, 384, group_size, 6);
    SetWideRangeScales(p, 7);
    ASSERT_NO_FATAL_FAILURE(ExpectOneHotMatchesScalarKernel(p));
  }
}

// The kernel handles every finite bf16 scale (including subnormal scales below 2^-119 down to 2^-133) whose products
// stay finite. A fixed power-of-two pre-scaling of the weight codes would overflow for code 129 with scale 2^64 and
// flush the weight to zero for scale 2^-80, while dividing the weight by 128 before rounding to bf16 would lose or
// distort tiny weights below 2^-119 (such as code 129 with scale 2^-130 or code 131 with scale 2^-127). Uniform codes
// at the exponent extremes are compared against the bf16 rounding of the exact product and the scalar kernel.
TEST_F(Int8TensorCoreGemvTest, ExtremeScalesMatchReferenceWeights) {
  constexpr float kMagnitudes[] = {0x1p100f, 0x1p64f, 0x1p-80f, 0x1p-110f, 0x1p-119f, 0x1p-120f, 0x1p-126f,
                                   0x1p-127f, 0x1p-130f, 0x1p-133f};
  for (int group_size : GroupSizes()) {
    Problem p(8, 480, 128, group_size, 1);
    for (float act_val : {1.f, 0x1p120f}) {
      p.SetOneHotActivations(0, act_val);
      for (int code : {0, 1, 125, 127, 128, 129, 131, 254, 255}) {
        std::fill(p.weight.begin(), p.weight.end(), static_cast<uint8_t>(code));
        p.d_weight.Upload(p.weight.data());
        for (float magnitude : kMagnitudes) {
          if (act_val > 1.f && magnitude > 0x1p-119f) {
            continue;
          }
          for (float scale : {magnitude, -magnitude}) {
            SCOPED_TRACE(testing::Message()
                         << "group=" << group_size << " act=" << act_val << " code=" << code << " scale=" << scale);
            std::fill(p.scales.begin(), p.scales.end(), __float2bfloat16(scale));
            p.d_scales.Upload(p.scales.data());
            const float weight_bf16 =
                __bfloat162float(__float2bfloat16(static_cast<float>(code - 128) * __bfloat162float(__float2bfloat16(scale))));
            const float expected = __bfloat162float(__float2bfloat16(weight_bf16 * act_val));
            const std::vector<bf16> scalar = Run(p, 8, 0, false, prop_.multiProcessorCount);
            for (size_t i = 0; i < scalar.size(); ++i) {
              ASSERT_EQ(__bfloat162float(scalar[i]), expected) << "scalar kernel, output " << i;
            }
            for (int rows : {1, 8}) {
              if (rows == 1 && (code != 129 || magnitude != 0x1p-130f) && (code != 131 || magnitude != 0x1p-127f)) {
                continue;
              }
              for (int sm_count : {16, 11, 5, 4}) {
                std::string log;
                const std::vector<bf16> tc = Run(p, rows, 0, true, sm_count, &log);
                ASSERT_NE(log.find("tensor_core=1"), std::string::npos) << log;
                for (size_t i = 0; i < tc.size(); ++i) {
                  ASSERT_EQ(__bfloat162float(tc[i]), expected)
                      << "rows=" << rows << " sm_count=" << sm_count << ", output " << i;
                }
              }
            }
          }
        }
      }
    }
  }
}

TEST_F(Int8TensorCoreGemvTest, PrescalingOverflowMatchesReferenceWeights) {
  constexpr float kScales[] = {0x1.fep120f, 0x1p121f, 0x1.fep127f, -0x1.fep120f, -0x1p121f, -0x1.fep127f};
  Problem p(32, 512, 128, 32, 1);
  p.SetOneHotActivations(16);
  // Mix scales above and below the pre-scaling limit in the same warp.
  for (size_t i = 0; i < p.scales.size(); ++i) {
    p.scales[i] = __float2bfloat16(kScales[(i % p.n) % std::size(kScales)]);
  }
  p.d_scales.Upload(p.scales.data());

  for (int code : {128, 129}) {
    SCOPED_TRACE(testing::Message() << "code=" << code);
    std::fill(p.weight.begin(), p.weight.end(), static_cast<uint8_t>(code));
    p.d_weight.Upload(p.weight.data());
    auto check = [&](const std::vector<bf16>& out) {
      for (size_t i = 0; i < out.size(); ++i) {
        const float expected = static_cast<float>(code - 128) * kScales[(i % p.n) % std::size(kScales)];
        ASSERT_EQ(__bfloat162float(out[i]), expected) << "row=" << i / p.n << " column=" << i % p.n;
      }
    };
    for (int rows : {1, 8, 9, 32}) {
      SCOPED_TRACE(testing::Message() << "rows=" << rows);
      if (rows <= 8) {
        std::string log;
        const auto out = Run(p, rows, 0, true, /*sm_count=*/1, &log);
        ASSERT_NE(log.find("tensor_core=1"), std::string::npos) << log;
        check(out);
      } else {
        const auto out = RunShortGemm(p, rows);
        check(out);
      }
    }
  }
}

// Random activations against a double-precision reference of the probed weights, for the Qwen3.8 dense projection
// shapes (in_proj N = 16480 / K = 2560, out_proj N = 2560 / K = 6144), other launch configurations, every row count
// and all group sizes, with this device's SM count.
TEST_F(Int8TensorCoreGemvTest, RandomActivationsMatchReference) {
  struct Shape {
    int n, k;
    bool all_groups;
    std::vector<int> rows;
  };
  const Shape shapes[] = {{480, 640, true, {1, 2, 3, 4, 5, 6, 7, 8}},
                          {1536, 2560, true, {1, 3, 8}},
                          {5120, 2560, true, {1, 5, 8}},
                          {8192, 1280, true, {8}},
                          {16480, 2560, false, {8}},
                          {2560, 6144, false, {1, 8}}};
  for (const Shape& shape : shapes) {
    for (int group_size : GroupSizes()) {
      if (group_size != 32 && !shape.all_groups) {
        continue;
      }
      SCOPED_TRACE("n=" + std::to_string(shape.n) + " k=" + std::to_string(shape.k) +
                   " group=" + std::to_string(group_size));
      Problem p(8, shape.n, shape.k, group_size, 2);
      const std::vector<float> w = ProbeWeights(p);
      for (int rows : shape.rows) {
        std::string log;
        const std::vector<bf16> out = Run(p, rows, 0, true, prop_.multiProcessorCount, &log);
        ASSERT_NE(log.find("tensor_core=1"), std::string::npos) << log;
        ExpectMatchesReference(p, w, out, rows);
      }
    }
  }
}

// A row's result does not depend on how many other rows are in the launch (every MMA output is contracted on its own
// and the launch configuration depends on N only), so one M = 8 launch equals launches of fewer rows and single rows.
TEST_F(Int8TensorCoreGemvTest, RowResultsDoNotDependOnRowCount) {
  for (int group_size : GroupSizes()) {
    SCOPED_TRACE("group=" + std::to_string(group_size));
    Problem p(8, 5120, 2560, group_size, 3);
    std::string log;
    const std::vector<bf16> all = Run(p, 8, 0, true, prop_.multiProcessorCount, &log);
    ASSERT_NE(log.find("tensor_core=1"), std::string::npos) << log;
    for (int rows : {1, 2, 3, 5, 7}) {
      EXPECT_TRUE(BitwiseEqual(Run(p, rows, 0, true, prop_.multiProcessorCount), all.data())) << "rows=" << rows;
    }
    for (int row = 1; row < 8; ++row) {
      EXPECT_TRUE(BitwiseEqual(Run(p, 1, row, true, prop_.multiProcessorCount),
                               all.data() + static_cast<size_t>(row) * p.n))
          << "row=" << row;
    }
    EXPECT_TRUE(BitwiseEqual(Run(p, 4, 4, true, prop_.multiProcessorCount), all.data() + 4 * static_cast<size_t>(p.n)));
  }
}

// The launch configuration follows the grid size (N / 16 blocks) against the SM count, and SM 8.9 keeps one K step in
// flight up to 2 blocks/SM.
TEST_F(Int8TensorCoreGemvTest, LaunchConfigurationFollowsGridSize) {
  constexpr int kSms = 132;
  constexpr const char* kD89 = "KWarps=8 Depth=1 BlocksPerSm=2";
  constexpr const char* kD = "KWarps=8 Depth=4 BlocksPerSm=2";
  constexpr const char* kC = "KWarps=8 Depth=2 BlocksPerSm=3";
  constexpr const char* kC4 = "KWarps=8 Depth=2 BlocksPerSm=4";
  constexpr const char* kE = "KWarps=4 Depth=2 BlocksPerSm=5";
  constexpr const char* kB = "KWarps=4 Depth=2 BlocksPerSm=7";
  constexpr const char* kA = "KWarps=4 Depth=2 BlocksPerSm=8";
  struct Case {
    int n;
    const char* config;
    int reported_sm = 90;
  };
  // Single-column-tile cutoffs are 2, 3, 4 and 7 blocks/SM. Beyond that the two-column-tile kernel needs both
  // N % 32 == 0 and at least 32 * 132 = 4224 blocks; all other launches use the 8-block/SM configuration.
  const Case cases[] = {
      {2560, kD89, 89},
      {4224, kD89, 89},
      {4240, kC, 89},
      {2560, kD},
      {4224, kD},  // Up to 2 blocks/SM
      {4240, kC},
      {6336, kC},  // Up to 3
      {6352, kC4},
      {8448, kC4},  // Up to 4
      {8464, kB},
      {8480, kB},
      {13952, kB},
      {14768, kB},
      {14784, kB},  // Up to 7
      {14800, kA},
      {14816, kA},
      {16480, kA},
      {16896, kA},
      {16912, kA},  // Beyond 7
      {20480, kA},
      {21120, kA},
      {21136, kA},
      {25344, kA},
      {33792, kA},
      {67552, kA},
      {67568, kA},
      {67584, kE},
      {67600, kA},
      {67616, kE},  // Around 32
  };
  for (const Case& c : cases) {
    Problem p(8, c.n, 64, 32, 4);
    std::string log;
    Run(p, 8, 0, true, kSms, &log, c.reported_sm);
    EXPECT_NE(log.find("tensor_core=1"), std::string::npos) << "sm=" << c.reported_sm << " n=" << c.n << " got " << log;
    EXPECT_NE(log.find(c.config), std::string::npos)
        << "sm=" << c.reported_sm << " n=" << c.n << " expected " << c.config << ", got " << log;
  }
}

// Launches the kernel cannot take stay on the scalar kernel: the flag off, another device, an unreported SM count,
// more than 8 rows and an alpha other than 1.
TEST_F(Int8TensorCoreGemvTest, UnsupportedLaunchesUseScalarKernel) {
  constexpr int kSms = 132;
  Problem p(9, 5120, 64, 32, 5);
  std::string log;
  Run(p, 8, 0, true, kSms, &log);
  EXPECT_NE(log.find("tensor_core=1"), std::string::npos) << log;
  Run(p, 8, 0, true, kSms, &log, 89);
  EXPECT_NE(log.find("tensor_core=1"), std::string::npos) << "device SM 8.9: " << log;
  Run(p, 8, 0, true, kSms, &log, 90);
  EXPECT_NE(log.find("tensor_core=1"), std::string::npos) << "device SM 9.0: " << log;
  Run(p, 9, 0, true, kSms, &log);
  EXPECT_EQ(log.find("tensor_core=1"), std::string::npos) << "M = 9: " << log;
  Run(p, 8, 0, false, kSms, &log);
  EXPECT_EQ(log.find("tensor_core=1"), std::string::npos) << "tensor_core = false: " << log;
  Run(p, 8, 0, true, kSms, &log, 80);
  EXPECT_EQ(log.find("tensor_core=1"), std::string::npos) << "device SM 8.0: " << log;
  Run(p, 8, 0, true, kSms, &log, 86);
  EXPECT_EQ(log.find("tensor_core=1"), std::string::npos) << "device SM 8.6: " << log;
  Run(p, 8, 0, true, 0, &log);
  EXPECT_EQ(log.find("tensor_core=1"), std::string::npos) << "unreported SM count: " << log;
  Run(p, 8, 0, true, kSms, &log, DeviceSm(), 2.f);
  EXPECT_EQ(log.find("tensor_core=1"), std::string::npos) << "alpha = 2: " << log;
}

// The kernel overlaps the previous one if the caller asks for it and the weights are constant. MatMulNBits skips the
// tactic profiler for launches that do, so the launcher it uses for them must not launch the kernel in any other way.
TEST_F(Int8TensorCoreGemvTest, OverlapsOnlyWhenRequestedWithConstantWeights) {
  ASSERT_EQ(wo::OverlapAvailable(), MustOverlap()) << "ORT_DENSE_PDL=0 or an old driver?";
  for (int group_size : GroupSizes()) {
    SCOPED_TRACE("group=" + std::to_string(group_size));
    Problem p(8, 2048, 2048, group_size, 7);
    const auto plain = Launch(p, {.programmatic_launch = false});
    EXPECT_FALSE(plain->second);
    EXPECT_FALSE(Launch(p, {.constant_weights = false})->second);
    const auto overlapping = Launch(p, {});
    EXPECT_EQ(overlapping->second, MustOverlap());
    EXPECT_TRUE(BitwiseEqual(overlapping->first, plain->first.data()));

    const auto required = Launch(p, {.overlap_only = true});
    ASSERT_EQ(required.has_value(), MustOverlap());
    if (required.has_value()) {
      EXPECT_TRUE(required->second);
      EXPECT_TRUE(BitwiseEqual(required->first, plain->first.data()));
    }
    EXPECT_FALSE(Launch(p, {.programmatic_launch = false, .overlap_only = true}).has_value());
    EXPECT_FALSE(Launch(p, {.constant_weights = false, .overlap_only = true}).has_value());
  }
}

// A prefetch distance beyond the K steps requests each remaining step once.
TEST_F(Int8TensorCoreGemvTest, PrefetchDistanceIsBoundedByTheKSteps) {
  if (!MustOverlap()) {
    GTEST_SKIP() << "Only launches that overlap the previous kernel prefetch";
  }
  Problem p(8, 2048, 2048, 32, 8);
  const auto expected = Launch(p, {});
  for (int steps : {-1, 1, 4, 32, 1 << 30, std::numeric_limits<int>::max()}) {
    SCOPED_TRACE("prefetch_steps=" + std::to_string(steps));
    const auto start = std::chrono::steady_clock::now();
    const auto prefetched = Launch(p, {.prefetch_steps = steps});
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    EXPECT_TRUE(prefetched->second);
    EXPECT_TRUE(BitwiseEqual(prefetched->first, expected->first.data()));
    // The launch takes microseconds, a loop over 2^30 steps more than a second.
    EXPECT_LT(elapsed.count(), 0.5);
  }
}

// The tensor-core epilogue has no alpha multiplier, so a launch with alpha != 1 has to run the scalar kernel, which
// scales the accumulated sum. Scaling by a power of two is exact, so the output is the scalar kernel's alpha = 1 output
// times alpha.
TEST_F(Int8TensorCoreGemvTest, NonUnitAlphaScalesTheOutput) {
  Problem p(8, 480, 640, 32, 6);
  const std::vector<bf16> unscaled = Run(p, 8, 0, false, prop_.multiProcessorCount);
  for (float alpha : {2.f, 0.5f}) {
    SCOPED_TRACE("alpha=" + std::to_string(alpha));
    std::string log;
    const std::vector<bf16> scaled = Run(p, 8, 0, true, prop_.multiProcessorCount, &log, DeviceSm(), alpha);
    EXPECT_EQ(log.find("tensor_core=1"), std::string::npos) << log;
    int mismatches = 0;
    for (size_t i = 0; i < scaled.size(); ++i) {
      if (__bfloat162float(scaled[i]) != alpha * __bfloat162float(unscaled[i]) && mismatches++ < 3) {
        ADD_FAILURE() << "element " << i << ": got " << __bfloat162float(scaled[i]) << ", expected "
                      << alpha * __bfloat162float(unscaled[i]);
      }
    }
    EXPECT_EQ(mismatches, 0);
  }
}

#endif  // USE_FPA_INTB_GEMM
