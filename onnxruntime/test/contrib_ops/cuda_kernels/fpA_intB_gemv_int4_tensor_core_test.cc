// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Tests of the tensor-core INT4 GEMV (fpA_intB_gemv/int4_tc_gemv.cuh, BF16 and FP16 activations) through
// fpA_intB_gemv::kernel_launcher:
//  ./onnxruntime_provider_test --gtest_filter=Int4TensorCoreGemvTest.*
#if USE_FPA_INTB_GEMM
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include "contrib_ops/cuda/llm/fpA_intB_gemv/fpA_intB_gemv.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace wo = onnxruntime::llm::kernels::fpA_intB_gemv;

namespace {

using bf16 = __nv_bfloat16;
using f16 = __half;

// Host conversions and the kernel type of an activation type.
template <typename T>
struct Act;

template <>
struct Act<bf16> {
  static float ToFloat(bf16 v) { return __bfloat162float(v); }
  static bf16 FromFloat(float v) { return __float2bfloat16(v); }
  static constexpr wo::KernelType kType = wo::KernelType::BF16Int4Groupwise;
};

template <>
struct Act<f16> {
  static float ToFloat(f16 v) { return __half2float(v); }
  static f16 FromFloat(float v) { return __float2half(v); }
  static constexpr wo::KernelType kType = wo::KernelType::FP16Int4Groupwise;
};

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

// A BF16 / FP16 x symmetric INT4 group-32 problem with up to 16 activation rows. The weight bytes are random: the
// scalar kernel defines what a byte of the interleaved layout means, and the tensor-core kernel has to read the same
// weights.
template <typename T>
struct ProblemT {
  // `short_scales_`: the scales' two lowest bits are zero, so that the one-FMA dequantization applies.
  ProblemT(int m_, int n_, int k_, uint32_t seed, bool short_scales_ = false)
      : short_scales(short_scales_),
        m(m_),
        n(n_),
        k(k_),
        act(static_cast<size_t>(m_) * k_),
        weight(static_cast<size_t>(n_) * k_ / 2),
        scales(static_cast<size_t>(k_ / kGroupSize) * n_),
        d_act(act.size() * sizeof(T)),
        d_weight(weight.size()),
        d_scales(scales.size() * sizeof(T)),
        d_out(static_cast<size_t>(m_) * n_ * sizeof(T)) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> act_dist(-1.f, 1.f);
    std::uniform_real_distribution<float> scale_dist(0.05f, 1.5f);
    for (T& v : act) {
      v = Act<T>::FromFloat(act_dist(gen));
    }
    for (uint8_t& v : weight) {
      v = static_cast<uint8_t>(gen() & 0xFF);
    }
    for (T& s : scales) {
      s = Act<T>::FromFloat(((gen() & 1) != 0 ? 1.f : -1.f) * scale_dist(gen));
      if (short_scales) {
        uint16_t bits;
        std::memcpy(&bits, &s, sizeof(bits));
        bits &= 0xFFFC;
        std::memcpy(static_cast<void*>(&s), &bits, sizeof(bits));
      }
    }
    d_weight.Upload(weight.data());
    d_scales.Upload(scales.data());
    d_act.Upload(act.data());
  }

  // Row t becomes 1 at K position first + t (zero elsewhere), for all rows.
  void SetOneHotActivations(int first) {
    std::fill(act.begin(), act.end(), Act<T>::FromFloat(0.f));
    for (int t = 0; t < m; ++t) {
      act[static_cast<size_t>(t) * k + first + t] = Act<T>::FromFloat(1.f);
    }
    d_act.Upload(act.data());
  }

  bool short_scales;
  int m, n, k;
  std::vector<T> act;           // [m][k]
  std::vector<uint8_t> weight;  // interleaved, n * k / 2 bytes
  std::vector<T> scales;        // [k / 32][n]
  DeviceBuffer d_act, d_weight, d_scales, d_out;
};

using Problem = ProblemT<bf16>;

struct Shape {
  int n, k;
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
  template <typename T>
  std::vector<T> Run(ProblemT<T>& p, int rows, int first_row, bool tensor_core, int reported_sm = kTensorCoreSm,
                     std::string* log = nullptr, bool swiglu = false) {
    wo::Params params(static_cast<const T*>(p.d_act.data()) + static_cast<size_t>(first_row) * p.k, nullptr,
                      p.d_weight.data(), p.d_scales.data(), nullptr, nullptr, p.d_out.data(), 1.f, rows, p.n, p.k,
                      kGroupSize, Act<T>::kType);
    params.device_sm = reported_sm;
    params.device_sm_count = prop_.multiProcessorCount;
    params.tensor_core = tensor_core;
    params.swiglu = swiglu;
    params.short_scales = p.short_scales;
    params.programmatic_launch = overlap_;
    params.debug = log != nullptr;
    // Start from a NaN pattern so that an output that is never written cannot match by accident.
    CheckCuda(cudaMemsetAsync(p.d_out.data(), 0xFF, p.d_out.bytes(), stream_));
    if (log != nullptr) {
      testing::internal::CaptureStdout();
    }
    try {
      if (rows > 16) {
        // MatMulNBits calls the 17..32-row kernels itself.
        if (!wo::LaunchBf16Int4TcGemvWide(params, stream_)) {
          throw std::runtime_error("the wide tensor-core GEMV did not launch");
        }
      } else {
        wo::kernel_launcher(kPackingArch, params, stream_);
      }
      EXPECT_EQ(params.overlapped, overlap_ && MustOverlap());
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
    std::vector<T> out(static_cast<size_t>(rows) * (swiglu ? p.n / 2 : p.n));
    CheckCuda(cudaMemcpy(out.data(), p.d_out.data(), out.size() * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
  }

  static bool UsedTensorCore(const std::string& log) { return log.find("int4 tensor_core=1") != std::string::npos; }

  // Whether the launches that ask for it must overlap the previous kernel here.
  bool MustOverlap() const {
#ifdef HAS_SM90_OR_LATER
    return prop_.major >= 9;
#else
    return false;
#endif
  }

  // The scalar kernel's output for rows [0, rows), launched eight rows at a time (it serves at most 15 rows).
  template <typename T>
  std::vector<T> RunScalar(ProblemT<T>& p, int rows) {
    std::vector<T> out;
    for (int first = 0; first < rows; first += 8) {
      const std::vector<T> part = Run(p, std::min(8, rows - first), first, false);
      out.insert(out.end(), part.begin(), part.end());
    }
    return out;
  }

  // The dequantized weights [n][k] as the scalar kernel reads the weight bytes: a one-hot activation row makes an
  // output the single product T((q - 8) * scale), so probing every K position recovers the whole matrix.
  template <typename T>
  std::vector<float> ProbeWeights(ProblemT<T>& p) {
    const std::vector<T> saved = p.act;
    std::vector<float> w(static_cast<size_t>(p.n) * p.k);
    for (int first = 0; first < p.k; first += p.m) {
      p.SetOneHotActivations(first);
      const std::vector<T> out = RunScalar(p, p.m);
      for (int t = 0; t < p.m; ++t) {
        for (int c = 0; c < p.n; ++c) {
          w[static_cast<size_t>(c) * p.k + first + t] = Act<T>::ToFloat(out[static_cast<size_t>(t) * p.n + c]);
        }
      }
    }
    p.act = saved;
    p.d_act.Upload(p.act.data());
    return w;
  }

  // One-hot activation rows at every K position (m per launch): the tensor-core output has to equal the scalar
  // kernel's, since both round (q - 8) * scale to the activation type once and multiply it by one.
  template <typename T>
  void ExpectOneHotMatchesScalarKernel(ProblemT<T>& p) {
    for (int first = 0; first < p.k; first += p.m) {
      p.SetOneHotActivations(first);
      const std::vector<T> scalar = RunScalar(p, p.m);
      std::string log;
      const std::vector<T> tc = Run(p, p.m, 0, true, kTensorCoreSm, first == 0 ? &log : nullptr);
      if (first == 0) {
        ASSERT_TRUE(UsedTensorCore(log)) << log;
      }
      int mismatches = 0;
      for (size_t i = 0; i < tc.size(); ++i) {
        if (Act<T>::ToFloat(tc[i]) != Act<T>::ToFloat(scalar[i]) && mismatches++ < 3) {
          ADD_FAILURE() << "K positions " << first << ".." << first + p.m - 1 << ", row " << i / p.n << ", column "
                        << i % p.n << ": tensor core " << Act<T>::ToFloat(tc[i]) << ", scalar "
                        << Act<T>::ToFloat(scalar[i]);
        }
      }
      ASSERT_EQ(mismatches, 0);
    }
  }

  // The tensor-core output of `rows` rows against a double-precision reference of the probed weights `w`.
  template <typename T>
  void ExpectMatchesReference(ProblemT<T>& p, const std::vector<float>& w, int rows) {
    std::string log;
    const std::vector<T> out = Run(p, rows, 0, true, kTensorCoreSm, &log);
    ASSERT_TRUE(rows > 16 || UsedTensorCore(log)) << log;
    ExpectOutputMatchesReference(p, w, rows, out);
  }

  template <typename T>
  void ExpectOutputMatchesReference(const ProblemT<T>& p, const std::vector<float>& w, int rows,
                                    const std::vector<T>& out) {
    int bad = 0;
    for (int t = 0; t < rows; ++t) {
      const T* a = &p.act[static_cast<size_t>(t) * p.k];
      for (int c = 0; c < p.n; ++c) {
        const float* wc = &w[static_cast<size_t>(c) * p.k];
        double ref = 0.0;
        double abs_sum = 0.0;
        for (int i = 0; i < p.k; ++i) {
          const double term = static_cast<double>(wc[i]) * static_cast<double>(Act<T>::ToFloat(a[i]));
          ref += term;
          abs_sum += std::abs(term);
        }
        const double got = static_cast<double>(Act<T>::ToFloat(out[static_cast<size_t>(t) * p.n + c]));
        // The bf16 / fp16 rounding of the output plus the fp32 accumulation error.
        if (!(std::abs(got - ref) <= 0.0042 * std::abs(ref) + 1e-6 * abs_sum) && bad++ < 5) {
          ADD_FAILURE() << "rows " << rows << ", row " << t << ", column " << c << ": got " << got << ", reference "
                        << ref;
        }
      }
    }
    ASSERT_EQ(bad, 0) << "rows=" << rows;
  }

  // Whether the short GEMM must overlap the previous kernel here if that is requested: with up to 16 rows, and only if its
  // blocks of 16 columns fit on the device at once (three per SM with up to eight rows, else two).
  bool ShortGemmMustOverlap(int rows, int n) const {
    return MustOverlap() && rows <= 16 && n / 16 <= (rows <= 8 ? 3 : 2) * prop_.multiProcessorCount;
  }

  // The BF16 short GEMM that MatMulNBits launches on SM 12.x runs on any SM 8.0+ device. `act` is [rows][p.k].
  void LaunchShortGemm(Problem& p, const void* act, void* out, int rows, int prefetch_steps, bool overlap) {
    wo::Params params(act, nullptr, p.d_weight.data(), p.d_scales.data(), nullptr, nullptr, out, 1.f, rows, p.n, p.k,
                      kGroupSize, Act<bf16>::kType);
    params.device_sm = prop_.major * 10 + prop_.minor;
    params.device_sm_count = prop_.multiProcessorCount;
    params.programmatic_launch = overlap;
    params.prefetch_steps = prefetch_steps;
    if (!wo::LaunchBf16Int4ShortGemm(params, stream_, /*max_m=*/32)) {
      throw std::runtime_error("the short GEMM did not launch");
    }
    CheckCuda(cudaGetLastError());
    EXPECT_EQ(params.overlapped, overlap && ShortGemmMustOverlap(rows, p.n)) << "rows=" << rows << " n=" << p.n;
  }

  std::vector<bf16> Download(const DeviceBuffer& buffer, size_t count) {
    CheckCuda(cudaStreamSynchronize(stream_));
    std::vector<bf16> out(count);
    CheckCuda(cudaMemcpy(out.data(), buffer.data(), count * sizeof(bf16), cudaMemcpyDeviceToHost));
    return out;
  }

  cudaDeviceProp prop_{};
  cudaStream_t stream_ = nullptr;
  bool overlap_ = true;  // whether Run() asks for launches that overlap the previous kernel
};

}  // namespace

// Probing every K position checks the weight layout (the K order inside a 128-wide step, the interleaved column
// quads, the column pairs g / g + 8 and the scale rows) for one row tile (8 rows) and two (16 rows), for the
// two-column-tile kernel (N % 32 == 0) and the single-column-tile kernel (N = 496), and for K shorter than the
// eight warps' K split (K = 128, 384).
TEST_F(Int4TensorCoreGemvTest, OneHotActivationsMatchScalarKernel) {
  for (int rows : {8, 16}) {
    for (int n : {496, 512}) {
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
  for (const Shape& shape : {Shape{496, 640}, Shape{2048, 1024}, Shape{1024, 4096}}) {
    SCOPED_TRACE(testing::Message() << "n=" << shape.n << " k=" << shape.k);
    Problem p(16, shape.n, shape.k, 2);
    const std::vector<float> w = ProbeWeights(p);
    for (int rows = 2; rows <= 16; ++rows) {
      ASSERT_NO_FATAL_FAILURE(ExpectMatchesReference(p, w, rows));
    }
  }
}

// 9..16 rows pick the tile configuration by shape (wide N, deep K, mid K with a narrow N); each against the reference,
// for BF16 and FP16 activations. The deep K (K = 16384) takes the two-way cluster split-K on SM 9.x.
TEST_F(Int4TensorCoreGemvTest, TwoRowTileShapeConfigurationsMatchReference) {
  for (const Shape& shape : {Shape{32832, 256}, Shape{512, 16384}, Shape{1024, 4224}}) {
    SCOPED_TRACE(testing::Message() << "n=" << shape.n << " k=" << shape.k);
    Problem p(16, shape.n, shape.k, 5);
    const std::vector<float> w = ProbeWeights(p);
    ProblemT<f16> p16(16, shape.n, shape.k, 5);
    const std::vector<float> w16 = ProbeWeights(p16);
    for (int rows : {9, 16}) {
      ASSERT_NO_FATAL_FAILURE(ExpectMatchesReference(p, w, rows));
      ASSERT_NO_FATAL_FAILURE(ExpectMatchesReference(p16, w16, rows));
    }
  }
}

// 2..8 rows pick the tile configuration by shape too (N >= 65536 like an LM head, N >= 32768 like gate/up,
// 4096 < K < 16384, and K >= 16384 with the two-way cluster split-K on SM 9.x); each against the reference, for BF16
// and FP16 activations.
TEST_F(Int4TensorCoreGemvTest, OneRowTileShapeConfigurationsMatchReference) {
  for (const Shape& shape : {Shape{65536, 256}, Shape{32832, 256}, Shape{512, 4224}, Shape{512, 16384}}) {
    SCOPED_TRACE(testing::Message() << "n=" << shape.n << " k=" << shape.k);
    Problem p(8, shape.n, shape.k, 7);
    const std::vector<float> w = ProbeWeights(p);
    ProblemT<f16> p16(8, shape.n, shape.k, 7);
    const std::vector<float> w16 = ProbeWeights(p16);
    for (int rows : {2, 8}) {
      ASSERT_NO_FATAL_FAILURE(ExpectMatchesReference(p, w, rows));
      ASSERT_NO_FATAL_FAILURE(ExpectMatchesReference(p16, w16, rows));
    }
  }
}

// FP16 activations (an FP16 LM head) take the same kernel with FP16 dequantization and MMA: the weight layout check
// of OneHotActivationsMatchScalarKernel, and random activations against the reference at every row count.
TEST_F(Int4TensorCoreGemvTest, Fp16ActivationsMatchScalarKernelAndReference) {
  for (int rows : {8, 16}) {
    for (int n : {496, 512}) {
      SCOPED_TRACE(testing::Message() << "rows=" << rows << " n=" << n);
      ProblemT<f16> p(rows, n, 384, 6);
      ASSERT_NO_FATAL_FAILURE(ExpectOneHotMatchesScalarKernel(p));
    }
  }
  ProblemT<f16> p(16, 1024, 1024, 8);
  const std::vector<float> w = ProbeWeights(p);
  for (int rows = 2; rows <= 16; ++rows) {
    ASSERT_NO_FATAL_FAILURE(ExpectMatchesReference(p, w, rows));
  }
}

template <typename T>
bool ScalesAreShort(const std::vector<T>& scales, cudaStream_t stream) {
  DeviceBuffer d_scales(scales.size() * sizeof(T));
  d_scales.Upload(scales.data());
  DeviceBuffer scratch(sizeof(int));
  const auto type = std::is_same_v<T, bf16> ? wo::KernelType::BF16Int4Groupwise : wo::KernelType::FP16Int4Groupwise;
  bool is_short = false;
  CheckCuda(wo::Int4ScalesAreShort(d_scales.data(), type, static_cast<int64_t>(scales.size()),
                                   static_cast<int*>(scratch.data()), stream, is_short));
  return is_short;
}

// Scales with few significant bits (Params::short_scales) dequantize with one FMA to the same weights, in every tile
// configuration, and a single longer scale is detected.
template <typename T>
void ExpectShortScalesDetected(ProblemT<T>& p, cudaStream_t stream) {
  EXPECT_TRUE(ScalesAreShort(p.scales, stream));
  std::vector<T> scales = p.scales;
  uint16_t bits;
  std::memcpy(&bits, &scales.back(), sizeof(bits));
  bits |= 1;
  std::memcpy(static_cast<void*>(&scales.back()), &bits, sizeof(bits));
  EXPECT_FALSE(ScalesAreShort(scales, stream));
}

// The one-FMA offset is -24 s: a short scale whose offset overflows, or that is not finite, keeps the other dequantization.
TEST_F(Int4TensorCoreGemvTest, ShortScalesNeedARepresentableOffset) {
  const auto fp16_short = [&](float scale) {
    std::vector<f16> scales(1000, Act<f16>::FromFloat(1.0f));
    scales[777] = Act<f16>::FromFloat(scale);
    return ScalesAreShort(scales, stream_);
  };
  const auto bf16_short = [&](float scale) {
    std::vector<bf16> scales(1000, Act<bf16>::FromFloat(1.0f));
    scales[777] = Act<bf16>::FromFloat(scale);
    return ScalesAreShort(scales, stream_);
  };
  const float inf = std::numeric_limits<float>::infinity();
  EXPECT_TRUE(fp16_short(2728.0f));   // -24 s = -65472
  EXPECT_FALSE(fp16_short(2736.0f));  // -65664 is beyond FP16's 65504
  EXPECT_FALSE(fp16_short(-4096.0f));
  EXPECT_FALSE(fp16_short(inf));
  EXPECT_TRUE(bf16_short(4096.0f));
  EXPECT_TRUE(bf16_short(std::ldexp(1.0f, 123)));
  EXPECT_FALSE(bf16_short(std::ldexp(1.0f, 124)));
  EXPECT_FALSE(bf16_short(inf));
}

TEST_F(Int4TensorCoreGemvTest, ShortScalesDequantizeToTheSameWeights) {
  for (int rows : {8, 16}) {
    for (int n : {496, 512}) {
      SCOPED_TRACE(testing::Message() << "rows=" << rows << " n=" << n);
      Problem p(rows, n, 384, 12, /*short_scales_=*/true);
      ExpectShortScalesDetected(p, stream_);
      ASSERT_NO_FATAL_FAILURE(ExpectOneHotMatchesScalarKernel(p));
      ProblemT<f16> p16(rows, n, 384, 12, /*short_scales_=*/true);
      ExpectShortScalesDetected(p16, stream_);
      ASSERT_NO_FATAL_FAILURE(ExpectOneHotMatchesScalarKernel(p16));
    }
  }
  for (const Shape& shape : {Shape{65536, 256}, Shape{32832, 256}, Shape{8192, 4224}, Shape{512, 4224}, Shape{512, 16384}}) {
    SCOPED_TRACE(testing::Message() << "n=" << shape.n << " k=" << shape.k);
    Problem p(16, shape.n, shape.k, 13, /*short_scales_=*/true);
    const std::vector<float> w = ProbeWeights(p);
    for (int rows : {2, 8, 16}) {
      ASSERT_NO_FATAL_FAILURE(ExpectMatchesReference(p, w, rows));
    }
  }
}

// 17..32 rows of a narrow, mid-K projection (LaunchBf16Int4TcGemvWide): three and four row tiles.
TEST_F(Int4TensorCoreGemvTest, WideRowCountsMatchReference) {
  if (prop_.major != 9) {
    GTEST_SKIP() << "The 17..32-row kernels run on SM 9.0";
  }
  for (bool short_scales : {false, true}) {
    Problem p(32, 512, 4224, 14, short_scales);
    const std::vector<float> w = ProbeWeights(p);
    for (int rows : {17, 24, 25, 32}) {
      ASSERT_NO_FATAL_FAILURE(ExpectMatchesReference(p, w, rows));
    }
  }
  Problem p(32, 512, 4096, 15);
  EXPECT_THROW(Run(p, 32, 0, true), std::runtime_error);  // K is not above 4096: left to CUTLASS
}

// Every route overlaps the previous kernel on request, with the same output: the scalar kernel, one and two row tiles,
// the K split over clusters and the wide row counts. Run() checks how each launch was made.
TEST_F(Int4TensorCoreGemvTest, EveryRouteOverlapsOnRequest) {
  struct Route {
    int rows, n, k;
    bool tensor_core;
  };
  for (const Route& r : {Route{1, 512, 2048, false}, Route{8, 512, 2048, true}, Route{16, 512, 2048, true},
                         Route{8, 512, 16384, true}, Route{24, 512, 4224, true}}) {
    SCOPED_TRACE(testing::Message() << "rows=" << r.rows << " k=" << r.k);
    Problem p(r.rows, r.n, r.k, 18);
    overlap_ = false;
    const std::vector<bf16> plain = Run(p, r.rows, 0, r.tensor_core);
    overlap_ = true;
    const std::vector<bf16> overlapping = Run(p, r.rows, 0, r.tensor_core);
    EXPECT_EQ(std::memcmp(overlapping.data(), plain.data(), plain.size() * sizeof(bf16)), 0);
  }
}

// The short GEMM shares the MMA steps of the tensor-core GEMV: one, two and four row tiles, eight and four K-split warps,
// and K steps that do not fill the pipeline of every warp. Launches that overlap the previous kernel run another depth of
// that pipeline than plain launches, with the same output.
TEST_F(Int4TensorCoreGemvTest, ShortGemmMatchesReference) {
  const int sms = prop_.multiProcessorCount;
  const int eight_rows_overlap_n = 64 * (sms / 2 + 1);  // two to three 16-column tiles per SM
  const int never_overlaps_n = 64 * (3 * sms / 4 + 1);  // more than three
  for (const Shape& shape : {Shape{256, 128}, Shape{256, 2432}, Shape{eight_rows_overlap_n, 384},
                             Shape{never_overlaps_n, 1408}}) {
    Problem p(32, shape.n, shape.k, 16);
    const std::vector<float> w = ProbeWeights(p);
    for (int rows : {1, 8, 9, 16, 17, 32}) {
      const auto run = [&](int prefetch_steps, bool overlap) {
        CheckCuda(cudaMemsetAsync(p.d_out.data(), 0xFF, p.d_out.bytes(), stream_));
        LaunchShortGemm(p, p.d_act.data(), p.d_out.data(), rows, prefetch_steps, overlap);
        return Download(p.d_out, static_cast<size_t>(rows) * p.n);
      };
      SCOPED_TRACE(testing::Message() << "n=" << p.n << " k=" << p.k);
      const std::vector<bf16> plain = run(0, /*overlap=*/false);
      ASSERT_NO_FATAL_FAILURE(ExpectOutputMatchesReference(p, w, rows, plain));
      for (int prefetch_steps : {0, 4, -1, std::numeric_limits<int>::max()}) {
        const std::vector<bf16> overlapping = run(prefetch_steps, /*overlap=*/true);
        ASSERT_EQ(std::memcmp(overlapping.data(), plain.data(), plain.size() * sizeof(bf16)), 0)
            << "rows=" << rows << " prefetch_steps=" << prefetch_steps;
      }
    }
  }
}

// A short GEMM may start while the one that computes its activations still runs. Activations read before that one has
// finished are the NaN pattern of the buffer.
TEST_F(Int4TensorCoreGemvTest, OverlappingShortGemmsReadFinishedActivations) {
  if (prop_.major < 9) {
    GTEST_SKIP() << "Programmatic dependent launch needs SM 9.0 or newer";
  }
  // One to two 16-column tiles per SM. With 16 rows, they need all blocks of an SM, and the kernel releases its successor
  // at the start. With eight rows, it does that at the end. With 32 rows, all launches are plain.
  const int width = 128 * (prop_.multiProcessorCount / 8 + 1);
  Problem p(32, width, width, 17);
  DeviceBuffer d_second(p.d_out.bytes());
  for (int rows : {8, 16, 32}) {
    const auto run_chain = [&](bool first_overlaps, bool second_overlaps) {
      CheckCuda(cudaMemsetAsync(p.d_out.data(), 0xFF, p.d_out.bytes(), stream_));
      CheckCuda(cudaMemsetAsync(d_second.data(), 0xFF, d_second.bytes(), stream_));
      LaunchShortGemm(p, p.d_act.data(), p.d_out.data(), rows, /*prefetch_steps=*/0, first_overlaps);
      LaunchShortGemm(p, p.d_out.data(), d_second.data(), rows, /*prefetch_steps=*/0, second_overlaps);
      return Download(d_second, static_cast<size_t>(rows) * p.n);
    };
    const std::vector<bf16> expected = run_chain(false, false);
    ASSERT_TRUE(std::isfinite(Act<bf16>::ToFloat(expected[0])));
    for (int run = 0; run < 30; ++run) {
      const bool first_overlaps = run % 3 != 2;
      const bool second_overlaps = run % 3 != 1;
      const std::vector<bf16> out = run_chain(first_overlaps, second_overlaps);
      ASSERT_EQ(std::memcmp(out.data(), expected.data(), out.size() * sizeof(bf16)), 0)
          << "rows=" << rows << " first_overlaps=" << first_overlaps << " second_overlaps=" << second_overlaps;
    }
  }
}

// The large-M MatMulNBits route dequantizes the INT4 weights into [n_cols][k] column slices (dequantize_int4_interleaved)
// and runs cuBLAS on them. Every slice, including ones at a nonzero column offset whose scales keep the full
// matrix's row stride, has to reproduce the weights the scalar GEMV reads.
template <typename T>
void ExpectDequantizedSlicesMatchProbedWeights(ProblemT<T>& p, const std::vector<float>& w, cudaStream_t stream) {
  const int slice = std::max(64, wo::dequantize_int4_slice_columns());
  ASSERT_EQ(p.n % slice, 0);
  DeviceBuffer d_out(static_cast<size_t>(p.n) * p.k * sizeof(T));
  for (int cols : {p.n, slice}) {
    for (int c0 = 0; c0 < p.n; c0 += cols) {
      SCOPED_TRACE(testing::Message() << "slice columns " << c0 << ".." << c0 + cols - 1);
      CheckCuda(cudaMemsetAsync(d_out.data(), 0xFF, d_out.bytes(), stream));
      const auto* weight = static_cast<const uint8_t*>(p.d_weight.data()) + static_cast<size_t>(c0) * p.k / 2;
      const T* scales = static_cast<const T*>(p.d_scales.data()) + c0;
      ASSERT_TRUE(wo::dequantize_int4_interleaved(Act<T>::kType, weight, scales, d_out.data(), cols, p.k, kGroupSize,
                                                  p.n, stream));
      CheckCuda(cudaStreamSynchronize(stream));
      std::vector<T> out(static_cast<size_t>(cols) * p.k);
      CheckCuda(cudaMemcpy(out.data(), d_out.data(), out.size() * sizeof(T), cudaMemcpyDeviceToHost));
      int bad = 0;
      for (int c = 0; c < cols; ++c) {
        for (int i = 0; i < p.k; ++i) {
          const float ref = w[static_cast<size_t>(c0 + c) * p.k + i];
          const float got = Act<T>::ToFloat(out[static_cast<size_t>(c) * p.k + i]);
          // Both round (q - 8) * scale to the activation type once; allow one unit in the last place.
          if (!(std::abs(got - ref) <= 0.008f * std::abs(ref)) && bad++ < 5) {
            ADD_FAILURE() << "column " << c0 + c << ", k " << i << ": dequantized " << got << ", GEMV weight " << ref;
          }
        }
      }
      ASSERT_EQ(bad, 0);
    }
  }
  // A scale stride narrower than the slice is rejected without a launch.
  EXPECT_FALSE(wo::dequantize_int4_interleaved(Act<T>::kType, p.d_weight.data(), p.d_scales.data(), d_out.data(), p.n,
                                               p.k, kGroupSize, p.n - slice, stream));
}

TEST_F(Int4TensorCoreGemvTest, DequantizedColumnSlicesMatchGemvWeights) {
  {
    SCOPED_TRACE("bf16");
    Problem p(16, 256, 384, 9);
    const std::vector<float> w = ProbeWeights(p);
    ASSERT_NO_FATAL_FAILURE(ExpectDequantizedSlicesMatchProbedWeights(p, w, stream_));
  }
  {
    SCOPED_TRACE("fp16");
    ProblemT<f16> p(16, 256, 384, 10);
    const std::vector<float> w = ProbeWeights(p);
    ASSERT_NO_FATAL_FAILURE(ExpectDequantizedSlicesMatchProbedWeights(p, w, stream_));
  }
}

// A row's result does not depend on the other rows of the launch: every MMA output is contracted on its own, and for
// these shapes the one- and two-row-tile kernels split K the same way and add the partial sums in the same order
// (including the two-way cluster split-K of N = 8192, K = 4224 on SM 9.x). (Shapes whose two-row-tile configuration splits K
// differently round the sum differently above eight rows.)
TEST_F(Int4TensorCoreGemvTest, RowResultsDoNotDependOnRowCount) {
  for (const Shape& shape : {Shape{2048, 2048}, Shape{8192, 4224}}) {
    SCOPED_TRACE(testing::Message() << "n=" << shape.n << " k=" << shape.k);
    Problem p(16, shape.n, shape.k, 3);
    const std::vector<bf16> all = Run(p, 16, 0, true);
    for (int rows : {2, 3, 7, 8, 9, 15}) {
      const std::vector<bf16> part = Run(p, rows, 0, true);
      EXPECT_EQ(std::memcmp(part.data(), all.data(), part.size() * sizeof(bf16)), 0) << "rows=" << rows;
    }
    for (int first_row : {1, 6, 8, 14}) {
      const std::vector<bf16> part = Run(p, 2, first_row, true);
      EXPECT_EQ(
          std::memcmp(part.data(), all.data() + static_cast<size_t>(first_row) * p.n, part.size() * sizeof(bf16)), 0)
          << "first_row=" << first_row;
    }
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

// On SM 8.9 the tensor-core kernel serves 1..8 rows (BF16 and FP16, with or without fused SwiGLU and short scales),
// using eight K-split warps and one 16-column tile per block.
TEST_F(Int4TensorCoreGemvTest, Sm89RowsAndActivationTypesMatchReference) {
  constexpr int kSm89 = 89;
  for (int n : {496, 512}) {
    for (int k : {128, 384, 640}) {
      SCOPED_TRACE(testing::Message() << "n=" << n << " k=" << k);
      for (bool short_scales : {false, true}) {
        Problem p(8, n, k, 20 + short_scales, short_scales);
        const std::vector<float> w = ProbeWeights(p);
        ProblemT<f16> p16(8, n, k, 20 + short_scales, short_scales);
        const std::vector<float> w16 = ProbeWeights(p16);
        for (int rows : {1, 2, 4, 8}) {
          std::string log;
          const std::vector<bf16> out = Run(p, rows, 0, true, kSm89, &log);
          ASSERT_TRUE(UsedTensorCore(log)) << log;
          ASSERT_NO_FATAL_FAILURE(ExpectOutputMatchesReference(p, w, rows, out));

          std::string log16;
          const std::vector<f16> out16 = Run(p16, rows, 0, true, kSm89, &log16);
          ASSERT_TRUE(UsedTensorCore(log16)) << log16;
          ASSERT_NO_FATAL_FAILURE(ExpectOutputMatchesReference(p16, w16, rows, out16));
        }
      }
    }
  }
  // Fused SwiGLU on SM 8.9 at 1..8 rows (BF16 and FP16) matches the unfused outputs.
  for (int n : {480, 512}) {
    Problem p(8, n, 512, 23);
    for (int rows : {1, 4, 8}) {
      SCOPED_TRACE(testing::Message() << "swiglu n=" << n << " rows=" << rows);
      const std::vector<bf16> plain = Run(p, rows, 0, true, kSm89);
      std::string log;
      const std::vector<bf16> fused = Run(p, rows, 0, true, kSm89, &log, /*swiglu=*/true);
      EXPECT_TRUE(UsedTensorCore(log)) << log;
      int bad = 0;
      for (int t = 0; t < rows; ++t) {
        for (int j = 0; j < n / 8; ++j) {
          for (int i = 0; i < 4; ++i) {
            const float gate = __bfloat162float(plain[static_cast<size_t>(t) * n + 8 * j + i]);
            const float up = __bfloat162float(plain[static_cast<size_t>(t) * n + 8 * j + 4 + i]);
            const float expected = __bfloat162float(__float2bfloat16(gate / (1.0f + std::exp(-gate)) * up));
            const float got = __bfloat162float(fused[static_cast<size_t>(t) * (n / 2) + 4 * j + i]);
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
  // K not divisible by 128 cleanly falls back to the scalar kernel on SM 8.9.
  {
    Problem p(8, 512, 64, 24);
    std::string log;
    Run(p, 4, 0, true, kSm89, &log);
    EXPECT_FALSE(UsedTensorCore(log)) << log;
  }
}

// The tensor-core kernel serves 2..16 rows on SM 9.x and 1..8 rows on SM 8.9 when allowed; other row counts,
// architectures and tensor_core = false keep the scalar kernel.
TEST_F(Int4TensorCoreGemvTest, DispatchFollowsRowsArchitectureAndOption) {
  Problem p(16, 512, 512, 4);
  struct Case {
    int rows;
    bool tensor_core;
    int reported_sm;
    bool expect_tc;
  };
  for (const Case& c : {Case{2, true, 90, true}, Case{16, true, 90, true}, Case{1, true, 90, false},
                        Case{8, false, 90, false}, Case{1, true, 89, true}, Case{8, true, 89, true},
                        Case{9, true, 89, false}, Case{8, false, 89, false}, Case{8, true, 80, false},
                        Case{8, true, 86, false}, Case{8, true, 100, false}, Case{8, true, 120, false}}) {
    SCOPED_TRACE(testing::Message() << "rows=" << c.rows << " tensor_core=" << c.tensor_core
                                    << " sm=" << c.reported_sm);
    std::string log;
    Run(p, c.rows, 0, c.tensor_core, c.reported_sm, &log);
    EXPECT_EQ(UsedTensorCore(log), c.expect_tc) << log;
  }
}

#endif  // USE_FPA_INTB_GEMM
