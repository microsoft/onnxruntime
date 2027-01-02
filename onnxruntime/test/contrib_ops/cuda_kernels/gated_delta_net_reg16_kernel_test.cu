// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Whether the register-resident prompt scan of GatedDeltaNet computes a chunk in FP32 or in FP64. Each warp decides that
// for its 8 value columns, so the test counts the decisions on the device. gated_delta_net_op_test.cc checks the results
// of the operator for the same inputs. Chunks with a NaN or an overflow are only here: the tokens before it must not
// change.

#include "contrib_ops/cuda/bert/gated_delta_net_reg16_impl.cuh"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "test/contrib_ops/gated_delta_net_test_inputs.h"

namespace onnxruntime::test {

namespace gated_delta_net {

__device__ uint32_t scan_path_counts[2];

struct ScanPathCounter {
  __device__ static void Record(bool wide) { atomicAdd(&scan_path_counts[wide ? 1 : 0], 1u); }
};

}  // namespace gated_delta_net

namespace {

namespace gdn = contrib::cuda::gated_delta_net;
using namespace gated_delta_net;

constexpr int kDim = 128;
constexpr int kWarpsPerHead = kDim / 8;

void CheckCuda(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
}

template <typename T>
auto Allocate(size_t bytes) {
  T* ptr = nullptr;
  CheckCuda(cudaMalloc(&ptr, bytes));
  return std::unique_ptr<T, decltype(&cudaFree)>(ptr, cudaFree);
}

template <typename T>
auto Upload(const std::vector<T>& src) {
  auto ptr = Allocate<T>(src.size() * sizeof(T));
  CheckCuda(cudaMemcpy(ptr.get(), src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
  return ptr;
}

auto UploadBf16(const std::vector<float>& src) {
  std::vector<__nv_bfloat16> narrowed(src.size());
  for (size_t i = 0; i < src.size(); ++i) narrowed[i] = __float2bfloat16(src[i]);
  return Upload(narrowed);
}

class GatedDeltaNetReg16ScanTest : public testing::Test {
 protected:
  void SetUp() override {
    int device = 0;
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    ASSERT_EQ(cudaGetDeviceProperties(&device_, device), cudaSuccess);
#ifdef HAS_SM80_OR_LATER
    const bool build_has_scan = true;
#else
    const bool build_has_scan = false;
#endif
    if (!build_has_scan || device_.major < 8) {
      GTEST_SKIP() << "the scan needs an SM 8.0 device and SM 8.0 code in the build";
    }
    ASSERT_TRUE(gdn::reg16::Reg16KernelImageReady());
  }

  // Expects that `wide` of the chunks of all warps take the FP64 path. Leaves the bits of the output in output_.
  void CheckPaths(const Geometry& g, const Inputs& in, uint32_t wide) {
    gdn::Descriptor desc{};
    desc.total_tokens = g.total_tokens;
    desc.batch = g.batch;
    desc.num_heads_q = desc.num_heads_k = g.hq;
    desc.num_heads_v = g.hv;
    desc.head_size_qk = g.dk;
    desc.head_size_v = g.dv;
    desc.io_type = gdn::IoType::kBFloat16;
    desc.bf16_precision = gdn::Bf16Precision::kBf16;
    desc.sm_major = device_.major;
    desc.sm_minor = device_.minor;
    // The launcher only needs the size of the workspace. SelectPlan would leave out devices that can run the scan, because
    // the split kernels for the other precisions do not fit the shared memory of SM 8.6.
    const uint32_t chunks = (g.total_tokens + gdn::reg16::kCK - 1) / gdn::reg16::kCK;
    gdn::Plan plan{};
    plan.engine = gdn::Engine::kChunkedSplit;
    plan.workspace_bytes =
        512 + chunks * (g.hq * sizeof(gdn::reg16::QkChunk) + g.hv * sizeof(gdn::reg16::Control));

    const auto query = UploadBf16(in.q);
    const auto key = UploadBf16(in.k);
    const auto value = UploadBf16(in.v);
    const auto decay = Upload(in.decay);
    const auto beta = Upload(in.beta);
    const auto state = Upload(in.state0);
    const auto output = Allocate<__nv_bfloat16>(in.v.size() * sizeof(__nv_bfloat16));
    const auto workspace = Allocate<uint8_t>(plan.workspace_bytes);
    gdn::VariantPack<__nv_bfloat16> pack{};
    pack.query = query.get();
    pack.key = key.get();
    pack.value = value.get();
    pack.decay = decay.get();
    pack.beta = beta.get();
    pack.initial_state = pack.final_state = state.get();
    pack.output = output.get();
    pack.workspace = workspace.get();

    uint32_t counts[2] = {0, 0};
    CheckCuda(cudaMemcpyToSymbol(scan_path_counts, counts, sizeof(counts)));
    const float scale = 1.0f / std::sqrt(static_cast<float>(g.dk));
    const cudaStream_t stream = cudaStreamPerThread;
    const auto status = gdn::reg16::LaunchGatedDeltaNetReg16Split<ScanPathCounter>(desc, plan, pack, scale, stream);
    ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
    CheckCuda(cudaStreamSynchronize(stream));
    CheckCuda(cudaMemcpyFromSymbol(counts, scan_path_counts, sizeof(counts)));
    EXPECT_EQ(counts[0] + counts[1], chunks * g.hv * kWarpsPerHead);
    EXPECT_EQ(counts[1], wide);
    output_.resize(in.v.size());
    CheckCuda(cudaMemcpy(output_.data(), output.get(), in.v.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
  }

  cudaDeviceProp device_{};
  std::vector<uint16_t> output_;
};

TEST_F(GatedDeltaNetReg16ScanTest, UnderflowsNextToOrdinaryValuesStayInFp32) {
  // The last chunk has 5 tokens, so its other rows have zero deltas and outputs.
  const Geometry g{149, 1, 1, 3, kDim, kDim};
  Inputs in = FastDecayInputs(g);
  CheckPaths(g, in, 0);

  // Nor do the zeros of an unused value channel ask for FP64.
  for (size_t i = 5; i < in.v.size(); i += kDim) in.v[i] = 0.0f;
  for (int head = 0; head < g.hv; ++head) {
    const auto column = in.state0.begin() + (static_cast<ptrdiff_t>(head) * kDim + 5) * kDim;
    std::fill(column, column + kDim, 0.0f);
  }
  CheckPaths(g, in, 0);
}

TEST_F(GatedDeltaNetReg16ScanTest, UnderflowsThatMatterTakeFp64) {
  // Only the warp of the first value columns has a state, and only its first chunk decays it.
  const Geometry g{64, 1, 1, 1, kDim, kDim};
  {
    SCOPED_TRACE("history");
    CheckPaths(g, UnderflowedHistoryInputs(g), 1);
  }
  {
    SCOPED_TRACE("prediction");
    CheckPaths(g, UnderflowedPredictionInputs(g), 1);
  }
  {
    SCOPED_TRACE("prediction behind values that cancel in the solve");
    CheckPaths(g, CancelledValuesInputs(g), 1);
  }
}

TEST_F(GatedDeltaNetReg16ScanTest, ProductsOutsideTheFp32RangeTakeFp64) {
  const Geometry g{64, 1, 1, 1, kDim, kDim};
  {
    SCOPED_TRACE("state with elements too far apart for one scale");
    Inputs in = IdleInputs(g);
    in.state0[0] = 0x1p126f;
    in.state0[1] = 1.0f;
    CheckPaths(g, in, 4);
  }
  {
    SCOPED_TRACE("overflow");
    Inputs in = IdleInputs(g);
    in.state0[0] = 0x1p20f;
    in.q[kDim] = 0x1p33f;
    in.decay[0] = -80.0f;
    in.decay[1] = 80.0f;
    CheckPaths(g, in, 1);
  }
  {
    SCOPED_TRACE("tiny product with a large state");
    Inputs in = IdleInputs(g);
    in.state0[0] = 0x1p126f;
    in.q[kDim] = 0x1p-90f;
    in.decay[1] = -80.0f;
    CheckPaths(g, in, 1);
  }
}

TEST_F(GatedDeltaNetReg16ScanTest, TokensBeforeANanAreComputedAsWithoutIt) {
  const Geometry g{64, 1, 1, 1, kDim, kDim};
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  // In the first chunk, behind the token that needs FP64 in the second case.
  constexpr size_t kToken = 9;
  constexpr size_t kChannel = 5;
  const auto check = [&](const Inputs& in, uint32_t wide) {
    CheckPaths(g, in, wide);
    const std::vector<uint16_t> want = output_;
    const auto check_input = [&](const char* name, std::vector<float> Inputs::* input, size_t index, float value) {
      SCOPED_TRACE(testing::Message() << name << " " << value);
      Inputs changed = in;
      (changed.*input)[index] = value;
      CheckPaths(g, changed, wide);
      EXPECT_TRUE(std::equal(want.begin(), want.begin() + kToken * kDim, output_.begin()));
      EXPECT_FALSE(std::isfinite(__bfloat162float(__ushort_as_bfloat16(output_[kToken * kDim + kChannel]))));
    };
    for (const float value : {nan, inf}) {
      check_input("query", &Inputs::q, kToken * kDim + kChannel, value);
      check_input("key", &Inputs::k, kToken * kDim + kChannel, value);
      check_input("value", &Inputs::v, kToken * kDim + kChannel, value);
      check_input("beta", &Inputs::beta, kToken, value);
    }
    check_input("decay", &Inputs::decay, kToken, nan);
  };
  {
    SCOPED_TRACE("FP32");
    check(FastDecayInputs(g), 0);
  }
  {
    SCOPED_TRACE("FP64");
    check(UnderflowedPredictionInputs(g), 1);
  }
}

TEST_F(GatedDeltaNetReg16ScanTest, TokensBeforeADeltaThatOverflowsStayFinite) {
  // Tokens 8 and 9 have the same key and opposite values, so the delta of token 9 is twice its value. With a state this
  // small no underflow matters, so nothing else asks for FP64.
  const Geometry g{64, 1, 1, 1, kDim, kDim};
  Inputs in = IdleInputs(g);
  in.state0[0] = 0x1p-20f;
  for (const size_t token : {size_t{8}, size_t{9}}) {
    in.q[token * kDim] = in.k[token * kDim] = in.beta[token] = 1.0f;
    in.v[token * kDim] = token == 8 ? -3e38f : 3e38f;
  }
  CheckPaths(g, in, 1);
  for (size_t token = 0; token < 10; ++token) {
    EXPECT_EQ(std::isfinite(__bfloat162float(__ushort_as_bfloat16(output_[token * kDim]))), token < 9) << token;
  }
}

}  // namespace
}  // namespace onnxruntime::test
