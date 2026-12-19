// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Tests of the tensor-core INT4 GEMV (LaunchBf16Int4TcGemv in fpA_intB_gemv/dispatcher_bf16_int4.cu) through
// fpA_intB_gemv::kernel_launcher:
//  ./onnxruntime_provider_test --gtest_filter=Int4TensorCoreGemvTest.*
#if USE_FPA_INTB_GEMM
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include "contrib_ops/cuda/llm/fpA_intB_gemv/fpA_intB_gemv.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace wo = onnxruntime::llm::kernels::fpA_intB_gemv;

namespace {

using bf16 = __nv_bfloat16;

// MatMulNBits packs SM80-layout weights for SM 9.0 devices as well (the kernel arch passed to kernel_launcher).
constexpr int kPackingArch = 80;
constexpr int kGroupSize = 32;
// The dispatcher takes the tensor-core INT4 kernel on SM 9.x. Reporting 9.0 exercises it on any SM 8.0+ device.
constexpr int kTensorCoreSm = 90;

void CheckCuda(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
}

class DeviceBuffer {
 public:
  explicit DeviceBuffer(size_t bytes) : bytes_(bytes) { CheckCuda(cudaMalloc(&data_, bytes)); }
  ~DeviceBuffer() { cudaFree(data_); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  void* data() const { return data_; }
  size_t bytes() const { return bytes_; }
  void Upload(const void* src) { CheckCuda(cudaMemcpy(data_, src, bytes_, cudaMemcpyHostToDevice)); }

 private:
  void* data_ = nullptr;
  size_t bytes_;
};

// A BF16 x symmetric INT4 group-32 problem with up to 16 activation rows. The weight bytes are random: the scalar
// kernel defines what a byte of the interleaved layout means, and the tensor-core kernel has to read the same weights.
struct Problem {
  Problem(int m_, int n_, int k_, uint32_t seed)
      : m(m_),
        n(n_),
        k(k_),
        act(static_cast<size_t>(m_) * k_),
        weight(static_cast<size_t>(n_) * k_ / 2),
        scales(static_cast<size_t>(k_ / kGroupSize) * n_),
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
    d_act.Upload(act.data());
  }

  // Row t becomes 1 at K position first + t (zero elsewhere), for all rows.
  void SetOneHotActivations(int first) {
    std::fill(act.begin(), act.end(), __float2bfloat16(0.f));
    for (int t = 0; t < m; ++t) {
      act[static_cast<size_t>(t) * k + first + t] = __float2bfloat16(1.f);
    }
    d_act.Upload(act.data());
  }

  int m, n, k;
  std::vector<bf16> act;        // [m][k]
  std::vector<uint8_t> weight;  // interleaved, n * k / 2 bytes
  std::vector<bf16> scales;     // [k / 32][n]
  DeviceBuffer d_act, d_weight, d_scales, d_out;
};

class Int4TensorCoreGemvTest : public ::testing::Test {
 protected:
  void SetUp() override {
    int device = 0;
    CheckCuda(cudaGetDevice(&device));
    CheckCuda(cudaGetDeviceProperties(&prop_, device));
    if (prop_.major < 8) {
      GTEST_SKIP() << "The tensor-core INT4 GEMV needs SM 8.0 or newer";
    }
    CheckCuda(cudaStreamCreate(&stream_));
  }

  void TearDown() override {
    if (stream_ != nullptr) {
      cudaStreamDestroy(stream_);
    }
  }

  // Launches rows [first_row, first_row + rows) and returns their [rows][n] output ([rows][n / 2] with the fused
  // SwiGLU). `reported_sm` is what MatMulNBits reports to the dispatcher. A non-null `log` receives the debug line of
  // the launch.
  std::vector<bf16> Run(Problem& p, int rows, int first_row, bool tensor_core, int reported_sm = kTensorCoreSm,
                        std::string* log = nullptr, bool swiglu = false) {
    wo::Params params(static_cast<const bf16*>(p.d_act.data()) + static_cast<size_t>(first_row) * p.k, nullptr,
                      p.d_weight.data(), p.d_scales.data(), nullptr, nullptr, p.d_out.data(), 1.f, rows, p.n, p.k,
                      kGroupSize, wo::KernelType::BF16Int4Groupwise);
    params.device_sm = reported_sm;
    params.device_sm_count = prop_.multiProcessorCount;
    params.tensor_core = tensor_core;
    params.swiglu = swiglu;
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
    std::vector<bf16> out(static_cast<size_t>(rows) * (swiglu ? p.n / 2 : p.n));
    CheckCuda(cudaMemcpy(out.data(), p.d_out.data(), out.size() * sizeof(bf16), cudaMemcpyDeviceToHost));
    return out;
  }

  static bool UsedTensorCore(const std::string& log) { return log.find("int4 tensor_core=1") != std::string::npos; }

  // The scalar kernel's output for rows [0, rows), launched eight rows at a time (it serves at most 15 rows).
  std::vector<bf16> RunScalar(Problem& p, int rows) {
    std::vector<bf16> out;
    for (int first = 0; first < rows; first += 8) {
      const std::vector<bf16> part = Run(p, std::min(8, rows - first), first, false);
      out.insert(out.end(), part.begin(), part.end());
    }
    return out;
  }

  // The dequantized weights [n][k] as the scalar kernel reads the weight bytes: a one-hot activation row makes an
  // output the single product bf16((q - 8) * scale), so probing every K position recovers the whole matrix.
  std::vector<float> ProbeWeights(Problem& p) {
    const std::vector<bf16> saved = p.act;
    std::vector<float> w(static_cast<size_t>(p.n) * p.k);
    for (int first = 0; first < p.k; first += p.m) {
      p.SetOneHotActivations(first);
      const std::vector<bf16> out = RunScalar(p, p.m);
      for (int t = 0; t < p.m; ++t) {
        for (int c = 0; c < p.n; ++c) {
          w[static_cast<size_t>(c) * p.k + first + t] = __bfloat162float(out[static_cast<size_t>(t) * p.n + c]);
        }
      }
    }
    p.act = saved;
    p.d_act.Upload(p.act.data());
    return w;
  }

  // One-hot activation rows at every K position (m per launch): the tensor-core output has to equal the scalar
  // kernel's, since both round (q - 8) * scale to bf16 once and multiply it by one.
  void ExpectOneHotMatchesScalarKernel(Problem& p) {
    for (int first = 0; first < p.k; first += p.m) {
      p.SetOneHotActivations(first);
      const std::vector<bf16> scalar = RunScalar(p, p.m);
      std::string log;
      const std::vector<bf16> tc = Run(p, p.m, 0, true, kTensorCoreSm, first == 0 ? &log : nullptr);
      if (first == 0) {
        ASSERT_TRUE(UsedTensorCore(log)) << log;
      }
      int mismatches = 0;
      for (size_t i = 0; i < tc.size(); ++i) {
        if (__bfloat162float(tc[i]) != __bfloat162float(scalar[i]) && mismatches++ < 3) {
          ADD_FAILURE() << "K positions " << first << ".." << first + p.m - 1 << ", row " << i / p.n << ", column "
                        << i % p.n << ": tensor core " << __bfloat162float(tc[i]) << ", scalar "
                        << __bfloat162float(scalar[i]);
        }
      }
      ASSERT_EQ(mismatches, 0);
    }
  }

  cudaDeviceProp prop_{};
  cudaStream_t stream_ = nullptr;
};

}  // namespace

// Probing every K position checks the weight layout (the K order inside a 128-wide step, the interleaved column
// quads, the column pairs g / g + 8 and the scale rows) for one row tile (8 rows) and two (16 rows), for the
// two-column-tile kernel (N % 32 == 0) and the single-column-tile kernel (N = 480), and for K shorter than the
// eight warps' K split (K = 128, 384).
TEST_F(Int4TensorCoreGemvTest, OneHotActivationsMatchScalarKernel) {
  for (int rows : {8, 16}) {
    for (int n : {480, 512}) {
      for (int k : {128, 384, 1152}) {
        SCOPED_TRACE(testing::Message() << "rows=" << rows << " n=" << n << " k=" << k);
        Problem p(rows, n, k, 1);
        ASSERT_NO_FATAL_FAILURE(ExpectOneHotMatchesScalarKernel(p));
      }
    }
  }
}

// Random activations against a double-precision reference of the probed weights, for every row count from 2 to 16.
TEST_F(Int4TensorCoreGemvTest, RandomActivationsMatchReference) {
  struct Shape {
    int n, k;
  };
  for (const Shape& shape : {Shape{480, 640}, Shape{2048, 1024}, Shape{1024, 4096}}) {
    SCOPED_TRACE(testing::Message() << "n=" << shape.n << " k=" << shape.k);
    Problem p(16, shape.n, shape.k, 2);
    const std::vector<float> w = ProbeWeights(p);
    for (int rows = 2; rows <= 16; ++rows) {
      std::string log;
      const std::vector<bf16> out = Run(p, rows, 0, true, kTensorCoreSm, &log);
      ASSERT_TRUE(UsedTensorCore(log)) << log;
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
          // The bf16 rounding of the output plus the fp32 accumulation error.
          if (!(std::abs(got - ref) <= 0.0042 * std::abs(ref) + 1e-6 * abs_sum) && bad++ < 5) {
            ADD_FAILURE() << "rows " << rows << ", row " << t << ", column " << c << ": got " << got
                          << ", reference " << ref;
          }
        }
      }
      ASSERT_EQ(bad, 0) << "rows=" << rows;
    }
  }
}

// 9..16 rows pick the tile configuration by shape (wide N, deep K, mid K with a narrow N); each against the reference.
TEST_F(Int4TensorCoreGemvTest, TwoRowTileShapeConfigurationsMatchReference) {
  struct Shape {
    int n, k;
  };
  for (const Shape& shape : {Shape{32832, 256}, Shape{512, 16384}, Shape{1024, 4224}}) {
    SCOPED_TRACE(testing::Message() << "n=" << shape.n << " k=" << shape.k);
    Problem p(16, shape.n, shape.k, 5);
    const std::vector<float> w = ProbeWeights(p);
    for (int rows : {9, 16}) {
      std::string log;
      const std::vector<bf16> out = Run(p, rows, 0, true, kTensorCoreSm, &log);
      ASSERT_TRUE(UsedTensorCore(log)) << log;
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
            ADD_FAILURE() << "rows " << rows << ", row " << t << ", column " << c << ": got " << got
                          << ", reference " << ref;
          }
        }
      }
      ASSERT_EQ(bad, 0) << "rows=" << rows;
    }
  }
}

// A row's result does not depend on the other rows of the launch: every MMA output is contracted on its own, and for
// this shape the one- and two-row-tile kernels split K the same way and add the warps' partial sums in the same order.
// (Shapes whose two-row-tile configuration splits K differently round the sum differently above eight rows.)
TEST_F(Int4TensorCoreGemvTest, RowResultsDoNotDependOnRowCount) {
  Problem p(16, 2048, 2048, 3);
  const std::vector<bf16> all = Run(p, 16, 0, true);
  for (int rows : {2, 3, 7, 8, 9, 15}) {
    const std::vector<bf16> part = Run(p, rows, 0, true);
    EXPECT_EQ(std::memcmp(part.data(), all.data(), part.size() * sizeof(bf16)), 0) << "rows=" << rows;
  }
  for (int first_row : {1, 6, 8, 14}) {
    const std::vector<bf16> part = Run(p, 2, first_row, true);
    EXPECT_EQ(std::memcmp(part.data(), all.data() + static_cast<size_t>(first_row) * p.n, part.size() * sizeof(bf16)),
              0)
        << "first_row=" << first_row;
  }
}

// MatMulNBits activation="swiglu": columns alternate blocks of 4 gate and 4 up columns, and output column 4 j + i of a
// row is SiLU(gate column 8 j + i) * (up column 8 j + 4 + i), from the same BF16-rounded sums as the unfused output.
// Covers the scalar kernel's tiles (1, 5, 8 and 9 rows) and the tensor-core kernel (2..16 rows) with one (N = 480)
// and two (N = 512) column tiles.
TEST_F(Int4TensorCoreGemvTest, FusedSwiGluMatchesUnfusedOutputs) {
  for (int n : {480, 512}) {
    Problem p(16, n, 1024, 6);
    for (bool tensor_core : {false, true}) {
      for (int rows : {1, 2, 5, 8, 9, 15, 16}) {
        if (!tensor_core && rows > 15) {
          continue;  // the scalar kernel serves at most 15 rows
        }
        SCOPED_TRACE(testing::Message() << "n=" << n << " tensor_core=" << tensor_core << " rows=" << rows);
        const std::vector<bf16> plain = Run(p, rows, 0, tensor_core);
        std::string log;
        const std::vector<bf16> fused = Run(p, rows, 0, tensor_core, kTensorCoreSm, &log, /*swiglu=*/true);
        EXPECT_EQ(UsedTensorCore(log), tensor_core && rows >= 2) << log;
        int bad = 0;
        for (int t = 0; t < rows; ++t) {
          for (int j = 0; j < n / 8; ++j) {
            for (int i = 0; i < 4; ++i) {
              const float gate = __bfloat162float(plain[static_cast<size_t>(t) * n + 8 * j + i]);
              const float up = __bfloat162float(plain[static_cast<size_t>(t) * n + 8 * j + 4 + i]);
              const float expected = __bfloat162float(__float2bfloat16(gate / (1.0f + std::exp(-gate)) * up));
              const float got = __bfloat162float(fused[static_cast<size_t>(t) * (n / 2) + 4 * j + i]);
              // One BF16 step for host / device expf.
              if (!(std::abs(got - expected) <= 0.008f * std::abs(expected) + 1e-6f) && bad++ < 5) {
                ADD_FAILURE() << "row " << t << ", output column " << 4 * j + i << ": got " << got << ", expected "
                              << expected;
              }
            }
          }
        }
        ASSERT_EQ(bad, 0);
      }
    }
  }
}

// The tensor-core kernel serves 2..16 rows on SM 9.x only when allowed; single-row decode, other architectures and
// tensor_core = false keep the scalar kernel.
TEST_F(Int4TensorCoreGemvTest, DispatchFollowsRowsArchitectureAndOption) {
  Problem p(16, 512, 512, 4);
  struct Case {
    int rows;
    bool tensor_core;
    int reported_sm;
    bool expect_tc;
  };
  for (const Case& c : {Case{2, true, 90, true}, Case{16, true, 90, true}, Case{1, true, 90, false},
                        Case{8, false, 90, false}, Case{8, true, 89, false}, Case{8, true, 100, false},
                        Case{8, true, 120, false}}) {
    SCOPED_TRACE(testing::Message() << "rows=" << c.rows << " tensor_core=" << c.tensor_core
                                    << " sm=" << c.reported_sm);
    std::string log;
    Run(p, c.rows, 0, c.tensor_core, c.reported_sm, &log);
    EXPECT_EQ(UsedTensorCore(log), c.expect_tc) << log;
  }
}

#endif  // USE_FPA_INTB_GEMM
