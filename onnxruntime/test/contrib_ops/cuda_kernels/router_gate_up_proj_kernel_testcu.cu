// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "test/contrib_ops/cuda_kernels/router_gate_up_proj_kernel_test.h"

#include "contrib_ops/cuda/math/router_gate_up_proj_kernel.cuh"

#include <memory>
#include <random>
#include <stdexcept>
#include <type_traits>

namespace onnxruntime::test::router_gate_up_proj {
namespace {

namespace rg = contrib::cuda::router_gate_up;

constexpr int kRows = 8, kK = 2560;
constexpr int kIters = kK / rg::kKSplit / rg::kKPerIter;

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

int DeviceSmMajor() {
  int device = 0, sm_major = 0;
  CheckCuda(cudaGetDevice(&device));
  CheckCuda(cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, device));
  return sm_major;
}

template <typename Kernel>
int PtxVersion(Kernel kernel) {
  cudaFuncAttributes attrs{};
  CheckCuda(cudaFuncGetAttributes(&attrs, kernel));
  return attrs.ptxVersion;
}

template <bool kBf16>
std::string TileParitySkipReasonImpl() {
  if (DeviceSmMajor() < 9) {
    return "RouterGateUpProj fused kernels require SM 9.0+";
  }
  if (PtxVersion(rg::RouterGateUpProjKernel<kIters, kBf16, 2>) < 90) {
    return "This build does not provide the SM 9.0+ fused kernel image";
  }
  if (PtxVersion(rg::RouterGateUpProjKernel32<kIters, kBf16>) < 90) {
    throw std::runtime_error("Narrow RouterGateUpProj kernel lacks the SM 9.0+ image provided for the wide kernel");
  }
  return {};
}

template <bool kBf16>
std::array<TileParityOutputs, 2> RunTileParityImpl() {
  constexpr int kRouter = 1024, kInter = 512, kN = kRouter + 2 * kInter;
  constexpr int kPreloadIters = 2;
  constexpr int kWideBlocks = (kRouter / rg::kRouterUnit + kInter / rg::kGatedUnit) * rg::kKSplit;
  // Use the same input at the dispatch boundary and force each kernel, keeping partial preload on the wide path.
  const auto wide_kernel = rg::RouterGateUpProjKernel<kIters, kBf16, kPreloadIters>;
  const auto narrow_kernel = rg::RouterGateUpProjKernel32<kIters, kBf16>;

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

  std::array<TileParityOutputs, 2> results;
  for (bool packed : {false, true}) {
    std::vector<uint16_t> w(kK * (packed ? kRouter : kN));
    FillRandom(w, gen, std::uniform_real_distribution<float>(-0.1f, 0.1f), to_bits);
    const auto d_w = Upload(w);
    auto params = rg::Params{d_x.get(), d_w.get(), nullptr, nullptr, d_router.get(), d_act.get(),
                             kRows, kK, kN, kRouter, kInter, 0.5f, 1.702f, 1.0f, true};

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

    auto run = [&](auto kernel, int blocks, int prefill) {
      TileOutputs out{std::vector<uint16_t>(kRows * kRouter), std::vector<uint16_t>(kRows * kInter)};
      const size_t router_bytes = out.router.size() * sizeof(uint16_t);
      const size_t act_bytes = out.activated.size() * sizeof(uint16_t);
      CheckCuda(cudaMemset(d_router.get(), prefill, router_bytes));
      CheckCuda(cudaMemset(d_act.get(), prefill, act_bytes));
      cudaLaunchConfig_t config{};
      config.gridDim = dim3(blocks);
      config.blockDim = dim3(rg::kThreads);
      CheckCuda(cudaLaunchKernelEx(&config, kernel, params));
      CheckCuda(cudaMemcpy(out.router.data(), d_router.get(), router_bytes, cudaMemcpyDeviceToHost));
      CheckCuda(cudaMemcpy(out.activated.data(), d_act.get(), act_bytes, cudaMemcpyDeviceToHost));
      return out;
    };

    auto& result = results[packed ? 1 : 0];
    result.wide = run(wide_kernel, kWideBlocks, 0xFF);
    result.narrow = run(narrow_kernel, 2 * kWideBlocks, 0xFE);
  }
  return results;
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

}  // namespace

std::string TileParitySkipReason(bool bf16) {
  return bf16 ? TileParitySkipReasonImpl<true>() : TileParitySkipReasonImpl<false>();
}

std::array<TileParityOutputs, 2> RunTileParity(bool bf16) {
  return bf16 ? RunTileParityImpl<true>() : RunTileParityImpl<false>();
}

std::string ProgrammaticDependentLaunchSkipReason() {
  if (DeviceSmMajor() < 9) {
    return "Programmatic dependent launch requires SM 9.0+";
  }
  if (PtxVersion(rg::RouterGateUpProjKernel32<kIters, true>) < 90) {
    return "This build does not provide the SM 9.0+ fused kernel image";
  }
  return {};
}

std::vector<uint16_t> RunNarrowTileAfterProducer(bool use_pdl) {
  // The small grid selects the 32-column kernel through the production launcher.
  constexpr int kRouter = 128, kInter = 64, kN = kRouter + 2 * kInter;
  constexpr int kRouterElements = kRows * kRouter;
  constexpr int kOutputElements = kRows * (kRouter + kInter);
  const auto d_x = Allocate<uint16_t>(kRows * kK);
  const auto d_w = Upload(std::vector<uint16_t>(kK * kN, __bfloat16_as_ushort(__float2bfloat16(1.0f / 256.0f))));
  const auto d_output = Allocate<uint16_t>(kOutputElements);
  const rg::Params params{d_x.get(), d_w.get(), nullptr, nullptr, d_output.get(), d_output.get() + kRouterElements,
                          kRows, kK, kN, kRouter, kInter, 0.0f, 1.0f, 0.0f, true};
  const cudaStream_t stream = cudaStreamPerThread;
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
}

uint16_t BFloat16Bits(float value) {
  return __bfloat16_as_ushort(__float2bfloat16(value));
}

}  // namespace onnxruntime::test::router_gate_up_proj
