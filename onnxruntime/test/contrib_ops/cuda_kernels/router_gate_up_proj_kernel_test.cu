// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/math/router_gate_up_proj_kernel.cuh"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace onnxruntime::test {
namespace {

namespace rg = contrib::cuda::router_gate_up;

void CheckCuda(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
}

template <typename T>
auto Allocate(size_t count) {
  T* ptr = nullptr;
  CheckCuda(cudaMalloc(&ptr, count * sizeof(T)));
  return std::unique_ptr<T, decltype(&cudaFree)>(ptr, cudaFree);
}

template <typename T>
auto Upload(const std::vector<T>& src) {
  auto ptr = Allocate<T>(src.size());
  CheckCuda(cudaMemcpy(ptr.get(), src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
  return ptr;
}

template <typename T>
void FillRandom(std::vector<T>& values, std::mt19937& gen, auto dist, auto convert) {
  for (auto& v : values) {
    v = convert(dist(gen));
  }
}

template <bool kBf16>
void CheckTileParity() {
  constexpr int kRows = 8, kK = 2560, kRouter = 1024, kInter = 512, kN = kRouter + 2 * kInter;
  constexpr int kIters = kK / rg::kKSplit / rg::kKPerIter;
  constexpr int kPreloadIters = 2;
  constexpr int kWideBlocks = (kRouter / rg::kRouterUnit + kInter / rg::kGatedUnit) * rg::kKSplit;
  // Use the same input at the dispatch boundary and force each kernel, keeping partial preload on the wide path.
  const auto wide_kernel = rg::RouterGateUpProjKernel<kIters, kBf16, kPreloadIters>;
  const auto narrow_kernel = rg::RouterGateUpProjKernel32<kIters, kBf16, false>;
  const auto requesting_kernel = rg::RouterGateUpProjKernel32<kIters, kBf16, true>;
  int device = 0, sm_major = 0;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, device), cudaSuccess);
  if (sm_major < 9) {
    GTEST_SKIP() << "RouterGateUpProj fused kernels require SM 9.0+";
  }
  cudaFuncAttributes attrs{};
  ASSERT_EQ(cudaFuncGetAttributes(&attrs, wide_kernel), cudaSuccess);
  if (attrs.ptxVersion < 90) {
    GTEST_SKIP() << "This build does not provide the SM 9.0+ fused kernel image";
  }
  for (const auto kernel : {narrow_kernel, requesting_kernel}) {
    ASSERT_EQ(cudaFuncGetAttributes(&attrs, kernel), cudaSuccess);
    ASSERT_GE(attrs.ptxVersion, 90);
  }

  std::mt19937 gen(7);
  auto to_bits = [](float v) {
    if constexpr (kBf16) {
      return __bfloat16_as_ushort(__float2bfloat16(v));
    } else {
      return __half_as_ushort(__float2half(v));
    }
  };
  std::vector<uint16_t> x(kRows * kK);
  FillRandom(x, gen, std::uniform_real_distribution<float>(-1.f, 1.f), to_bits);
  const auto d_x = Upload(x);
  const auto d_router = Allocate<uint16_t>(kRows * kRouter);
  const auto d_act = Allocate<uint16_t>(kRows * kInter);

  for (bool packed : {false, true}) {
    SCOPED_TRACE(packed ? "Q8 shared expert" : "dense weights");
    std::vector<uint16_t> w(kK * (packed ? kRouter : kN));
    FillRandom(w, gen, std::uniform_real_distribution<float>(-0.1f, 0.1f), to_bits);
    const auto d_w = Upload(w);
    auto params = rg::Params{d_x.get(), d_w.get(), nullptr, nullptr, d_router.get(), d_act.get(),
                             kRows, kK, kN, kRouter, kInter, 0.5f, 1.702f, 1.0f, /*resident_units=*/0,
                             /*pre_reduce=*/true};

    std::unique_ptr<int8_t, decltype(&cudaFree)> d_q(nullptr, cudaFree);
    std::unique_ptr<__half, decltype(&cudaFree)> d_s(nullptr, cudaFree);
    if (packed) {
      std::vector<int8_t> q(kK * 2 * kInter);
      FillRandom(q, gen, std::uniform_int_distribution<int>(-127, 127),
                 [](int v) { return static_cast<int8_t>(v); });
      std::vector<__half> s(kK / 32 * 2 * kInter);
      FillRandom(s, gen, std::uniform_real_distribution<float>(0.f, 0.001f),
                 [](float v) { return __float2half(v); });
      d_q = Upload(q);
      d_s = Upload(s);
      params.w_shexp_q8 = d_q.get();
      params.s_shexp_f16 = d_s.get();
    }

    auto run = [&](auto kernel, int blocks, int prefill, std::vector<uint16_t>& router, std::vector<uint16_t>& act) {
      const size_t router_bytes = router.size() * sizeof(uint16_t);
      const size_t act_bytes = act.size() * sizeof(uint16_t);
      CheckCuda(cudaMemset(d_router.get(), prefill, router_bytes));
      CheckCuda(cudaMemset(d_act.get(), prefill, act_bytes));
      cudaLaunchConfig_t config{};
      config.gridDim = dim3(blocks);
      config.blockDim = dim3(rg::kThreads);
      CheckCuda(cudaLaunchKernelEx(&config, kernel, params));
      CheckCuda(cudaMemcpy(router.data(), d_router.get(), router_bytes, cudaMemcpyDeviceToHost));
      CheckCuda(cudaMemcpy(act.data(), d_act.get(), act_bytes, cudaMemcpyDeviceToHost));
    };

    std::vector<uint16_t> router_wide(kRows * kRouter), router_narrow(kRows * kRouter);
    std::vector<uint16_t> act_wide(kRows * kInter), act_narrow(kRows * kInter);
    run(wide_kernel, kWideBlocks, 0xFF, router_wide, act_wide);
    // There are 16 router and 16 gated clusters. With 12 resident ones, the running clusters request the Q8 weights of
    // all gated ones. With 22, the first requested line also holds two running clusters.
    for (int resident_units : packed ? std::vector<int>{0, 12, 22} : std::vector<int>{0}) {
      SCOPED_TRACE(resident_units);
      params.resident_units = resident_units;
      run(resident_units > 0 ? requesting_kernel : narrow_kernel, 2 * kWideBlocks, 0xFE, router_narrow, act_narrow);
      const auto router_mismatch = std::mismatch(router_wide.begin(), router_wide.end(), router_narrow.begin());
      const auto act_mismatch = std::mismatch(act_wide.begin(), act_wide.end(), act_narrow.begin());
      EXPECT_EQ(router_mismatch.first, router_wide.end())
          << "router element " << router_mismatch.first - router_wide.begin();
      EXPECT_EQ(act_mismatch.first, act_wide.end()) << "activated element " << act_mismatch.first - act_wide.begin();
    }
  }
}

TEST(RouterGateUpProjKernelTest, Float16TileWidthsAreBitwiseEqual) { CheckTileParity<false>(); }
TEST(RouterGateUpProjKernelTest, BFloat16TileWidthsAreBitwiseEqual) { CheckTileParity<true>(); }

// Running clusters must request exactly the lines with the gate and up columns of the clusters that wait for them,
// wherever the first waiting cluster falls in its line.
TEST(RouterGateUpProjKernelTest, RunningClustersRequestTheLinesOfWaitingOnes) {
  for (int router_units : {2, 4, 8, 16}) {
    for (int gated_units = 2; gated_units <= 32; gated_units += 2) {
      const int units = router_units + gated_units;
      for (int resident_units = 1; resident_units <= units + rg::kGatedUnitsPerLine; ++resident_units) {
        std::vector<int> gate, up;
        for (int unit = 0; unit < std::min(units, resident_units); ++unit) {
          const rg::Q8Lines lines = rg::RequestedQ8Lines(unit, resident_units, router_units, gated_units);
          if (lines.gate >= 0) gate.push_back(lines.gate);
          if (lines.up >= 0) up.push_back(lines.up);
        }
        std::set<int> expected_gate, expected_up;
        for (int unit = std::max(resident_units, router_units); unit < std::min(units, 2 * resident_units); ++unit) {
          const int gated = unit - router_units;
          expected_gate.insert(gated / rg::kGatedUnitsPerLine);
          expected_up.insert((gated_units + gated) / rg::kGatedUnitsPerLine);
        }
        SCOPED_TRACE(::testing::Message() << "router_units=" << router_units << " gated_units=" << gated_units
                                          << " resident_units=" << resident_units);
        EXPECT_EQ(gate, std::vector<int>(expected_gate.begin(), expected_gate.end()));
        EXPECT_EQ(up, std::vector<int>(expected_up.begin(), expected_up.end()));
      }
    }
  }
}

__global__ void ProduceActivationsAfterLaunchSignal(uint16_t* x, int count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  // Give the dependent grid time to reach its wait while X still contains zeros.
  const auto start = clock64();
  while (clock64() - start < 20'000'000) {
    __nanosleep(1000);
  }
#endif
  for (int i = threadIdx.x; i < count; i += blockDim.x) {
    x[i] = __bfloat16_as_ushort(__float2bfloat16(1.0f));
  }
}

TEST(RouterGateUpProjKernelTest, NarrowTileWaitsForActivationProducer) {
  // The small grid selects the 32-column kernel through the production launcher.
  constexpr int kRows = 8, kK = 2560, kRouter = 128, kInter = 64, kN = kRouter + 2 * kInter;
  constexpr int kIters = kK / rg::kKSplit / rg::kKPerIter;
  int device = 0, sm_major = 0;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, device), cudaSuccess);
  if (sm_major < 9) {
    GTEST_SKIP() << "Programmatic dependent launch requires SM 9.0+";
  }
  cudaFuncAttributes attrs{};
  ASSERT_EQ(cudaFuncGetAttributes(&attrs, rg::RouterGateUpProjKernel32<kIters, true, false>), cudaSuccess);
  if (attrs.ptxVersion < 90) {
    GTEST_SKIP() << "This build does not provide the SM 9.0+ fused kernel image";
  }

  constexpr int kRouterElements = kRows * kRouter;
  constexpr int kOutputElements = kRows * (kRouter + kInter);
  const auto d_x = Allocate<uint16_t>(kRows * kK);
  const auto d_w = Upload(std::vector<uint16_t>(kK * kN, __bfloat16_as_ushort(__float2bfloat16(1.0f / 256.0f))));
  const auto d_output = Allocate<uint16_t>(kOutputElements);
  const rg::Params params{d_x.get(), d_w.get(), nullptr, nullptr, d_output.get(), d_output.get() + kRouterElements,
                          kRows, kK, kN, kRouter, kInter, 0.0f, 1.0f, 0.0f, /*resident_units=*/0,
                          /*pre_reduce=*/true};
  const cudaStream_t stream = cudaStreamPerThread;
  auto run = [&](bool use_pdl) {
    CheckCuda(cudaMemsetAsync(d_x.get(), 0, kRows * kK * sizeof(uint16_t), stream));
    CheckCuda(cudaMemsetAsync(d_output.get(), use_pdl ? 0xFE : 0xFF, kOutputElements * sizeof(uint16_t), stream));
    // Submit both launches together so host launch timing does not prevent overlap.
    CheckCuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    ProduceActivationsAfterLaunchSignal<<<1, 128, 0, stream>>>(d_x.get(), kRows * kK);
    CheckCuda(cudaGetLastError());
    CheckCuda(rg::Launch(params, stream, use_pdl, /*is_bf16=*/true, /*preload_iters=*/2));
    cudaGraph_t graph = nullptr;
    CheckCuda(cudaStreamEndCapture(stream, &graph));
    const std::unique_ptr<std::remove_pointer_t<cudaGraph_t>, decltype(&cudaGraphDestroy)> graph_owner(graph,
                                                                                                       cudaGraphDestroy);
    cudaGraphExec_t executable = nullptr;
    CheckCuda(cudaGraphInstantiate(&executable, graph, 0));
    const std::unique_ptr<std::remove_pointer_t<cudaGraphExec_t>, decltype(&cudaGraphExecDestroy)> executable_owner(
        executable, cudaGraphExecDestroy);
    CheckCuda(cudaGraphLaunch(executable, stream));
    CheckCuda(cudaStreamSynchronize(stream));
    std::vector<uint16_t> out(kOutputElements);
    CheckCuda(cudaMemcpy(out.data(), d_output.get(), out.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    return out;
  };

  const auto serialized = run(false);
  ASSERT_EQ(serialized.front(), __bfloat16_as_ushort(__float2bfloat16(10.0f)));
  const auto pdl = run(true);
  const auto mismatch = std::mismatch(serialized.begin(), serialized.end(), pdl.begin());
  EXPECT_EQ(mismatch.first, serialized.end()) << "output element " << mismatch.first - serialized.begin();
}

}  // namespace
}  // namespace onnxruntime::test
