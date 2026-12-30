// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <utility>

#include "contrib_ops/cuda/llm/common/cuda_runtime_utils.h"
#include "contrib_ops/cuda/llm/moe_gemm/moe_gemm_profiler.h"
#include "contrib_ops/cuda/moe/qmoe_gemm_types.h"
#include "core/framework/allocator_utils.h"
#include "core/providers/cuda/cuda_allocator.h"

namespace onnxruntime::test {
namespace {

using contrib::cuda::qmoe::ProfiledGemmTypes;
using llm::kernels::cutlass_kernels::ActivationType;
using llm::kernels::cutlass_kernels::CutlassMoeFCRunner;
using llm::kernels::cutlass_kernels::MoeGemmId;
using llm::kernels::cutlass_kernels::MoeGemmProfiler;
using llm::kernels::cutlass_kernels::MOEParallelismConfig;
using llm::kernels::weight_only::GemmDims;
using llm::nvinfer::DataType;
using Runner = CutlassMoeFCRunner<half, cutlass::uint4b_t>;

// A shape no other test in this binary profiles. Every profiler also takes an expert count no earlier profiler used,
// so a profiling result shared across profilers (or kept from an earlier --gtest_repeat iteration) cannot skip a run.
constexpr int kTopK = 2;
constexpr int64_t kHidden = 256;
constexpr int64_t kInter = 160;
constexpr int64_t kGroupSize = 128;

void Configure(MoeGemmProfiler& profiler, const AllocatorPtr& arena, int sm) {
  static int next_num_experts = 6;
  profiler.setAllocator(arena);
  profiler.setProfilerParams(next_num_experts++, kTopK, kHidden, kInter, kGroupSize, ActivationType::Swiglu,
                             /*bias=*/false, /*need_weights=*/true, MOEParallelismConfig{}, sm);
}

MoeGemmId Fc1() {
  return MoeGemmId(static_cast<int>(2 * kInter), static_cast<int>(kHidden), llm::nvinfer::DataType::kHALF,
                   llm::nvinfer::DataType::kINT4, MoeGemmId::GemmType::Gemm1);
}

AllocatorStats Stats(IAllocator& allocator) {
  AllocatorStats stats;
  allocator.GetStats(&stats);
  return stats;
}

class ScopedStream {
 public:
  ScopedStream() { ORT_ENFORCE(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) == cudaSuccess); }
  ~ScopedStream() {
    cudaStreamSynchronize(stream_);
    cudaStreamDestroy(stream_);
  }
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(ScopedStream);
  cudaStream_t Get() const { return stream_; }

 private:
  cudaStream_t stream_ = nullptr;
};

// Once failing, throws as CUDAAllocator does when cudaMalloc runs out of memory.
class FailingCUDAAllocator : public CUDAAllocator {
 public:
  explicit FailingCUDAAllocator(OrtDevice::DeviceId device) : CUDAAllocator(device, CUDA) {}
  void* Alloc(size_t size) override {
    if (failing_) {
      ORT_THROW("simulated cudaMalloc out of memory allocating ", size, " bytes");
    }
    return CUDAAllocator::Alloc(size);
  }
  void StartFailing() { failing_ = true; }

 private:
  bool failing_ = false;
};

constexpr int kNvfp4Experts = 4;
constexpr int64_t kNvfp4BlockSize = 16;
constexpr std::pair<int64_t, int64_t> kNvfp4Shapes[] = {{2048, 512}, {512, 2048}};  // hidden_size, inter_size

// Bytes that the profiler reserves for `name` when QMoE profiles a GEMM of its native NVFP4 runner with SwiGLU.
size_t Nvfp4ProfilerBuffer(const char* name, MoeGemmId::GemmType gemm, int rows, int64_t hidden_size, int64_t inter_size,
                           int sm) {
  const auto types = ProfiledGemmTypes({.quant_type = "nvfp4", .is_fp16 = true, .native_fp4 = true});
  MoeGemmProfiler profiler;
  profiler.setProfilerParams(kNvfp4Experts, kTopK, hidden_size, inter_size, kNvfp4BlockSize, ActivationType::Swiglu,
                             /*bias=*/false, /*need_weights=*/true, MOEParallelismConfig{}, sm);
  const bool is_fc1 = gemm == MoeGemmId::GemmType::Gemm1;
  const MoeGemmId id(static_cast<int>(is_fc1 ? 2 * inter_size : hidden_size),
                     static_cast<int>(is_fc1 ? hidden_size : inter_size), types.activation, types.weight, gemm);
  Runner runner(sm, ActivationType::Swiglu, /*normalize_routing_weights=*/true, /*use_sparse_mixer=*/false);
  auto backend = profiler.BackendForTesting(&runner, id);
  EXPECT_TRUE(backend.mOType == DataType::kHALF || backend.mOType == DataType::kBF16)
      << "FP4 x FP4 GEMMs output FP16 or BF16, not " << static_cast<int>(backend.mOType);
  backend.mSM = 120;  // The native NVFP4 runner's device. Below SM 9.0 the backend sizes the W4A16 scales instead.
  return backend.getProfilerWorkspaces(rows, /*is_tma_ws=*/true).at(name).first;
}

}  // namespace

// Profiling scratch is needed once per (node, M bucket). It must be returned to the device when profiling ends instead
// of growing the session arena, which keeps every region it grows for the life of the session.
TEST(MoeGemmProfilerTest, ProfilingScratchDoesNotGrowArena) {
  const int sm = llm::common::getSMVersion();
  if (sm < 80) {
    GTEST_SKIP() << "MoE GEMM requires SM80 or later";
  }
  int device = 0;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  AllocatorCreationInfo arena_info({[](OrtDevice::DeviceId id) { return std::make_unique<CUDAAllocator>(id, CUDA); },
                                    static_cast<OrtDevice::DeviceId>(device)});
  AllocatorPtr arena = CreateAllocator(arena_info);
  ASSERT_EQ(arena->Info().alloc_type, OrtArenaAllocator);

  Runner runner(sm, ActivationType::Swiglu, /*normalize_routing_weights=*/true, /*use_sparse_mixer=*/false);
  ScopedStream stream;

  const AllocatorStats before = Stats(*arena);
  int64_t profiled = 0;
  // Several nodes and M buckets profile one after another, as the MoE layers of one model do.
  for (int node = 0; node < 3; ++node) {
    MoeGemmProfiler profiler;
    Configure(profiler, arena, sm);
    for (const int64_t m : {int64_t{16}, int64_t{256}}) {
      profiler.profileTactics(&runner, GemmDims(m, m, 2 * kInter, kHidden), Fc1(), stream.Get());
      ASSERT_TRUE(profiler.getBestConfig(static_cast<int>(m), Fc1()).has_value());
      ++profiled;
    }
  }
  const AllocatorStats after = Stats(*arena);

  EXPECT_EQ(after.num_reserves - before.num_reserves, profiled) << "each node and M bucket reserves its own scratch";
  EXPECT_EQ(after.num_arena_extensions, before.num_arena_extensions);
  EXPECT_EQ(after.total_allocated_bytes, before.total_allocated_bytes) << "profiling grew the arena";
  EXPECT_EQ(after.bytes_in_use, before.bytes_in_use);
  EXPECT_EQ(cudaStreamSynchronize(stream.Get()), cudaSuccess);
}

// On the built-in CUDA EP, BFCArena::Reserve() goes straight to the device allocator, which throws when cudaMalloc runs
// out of memory even while the arena still holds free chunks. Profiling must then fall back to no config instead of
// failing the node, and leave the arena as it was.
TEST(MoeGemmProfilerTest, ReserveFailureFallsBackWithoutGrowingArena) {
  const int sm = llm::common::getSMVersion();
  if (sm < 80) {
    GTEST_SKIP() << "MoE GEMM requires SM80 or later";
  }
  int device = 0;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  FailingCUDAAllocator* device_allocator = nullptr;
  AllocatorCreationInfo arena_info({[&device_allocator](OrtDevice::DeviceId id) {
                                      auto allocator = std::make_unique<FailingCUDAAllocator>(id);
                                      device_allocator = allocator.get();
                                      return allocator;
                                    },
                                    static_cast<OrtDevice::DeviceId>(device)});
  AllocatorPtr arena = CreateAllocator(arena_info);
  ASSERT_EQ(arena->Info().alloc_type, OrtArenaAllocator);
  ASSERT_NE(device_allocator, nullptr);
  void* held = arena->Alloc(1 << 20);  // Memory the session already holds in the arena.
  ASSERT_NE(held, nullptr);
  device_allocator->StartFailing();

  Runner runner(sm, ActivationType::Swiglu, /*normalize_routing_weights=*/true, /*use_sparse_mixer=*/false);
  ScopedStream stream;
  MoeGemmProfiler profiler;
  Configure(profiler, arena, sm);

  const AllocatorStats before = Stats(*arena);
  EXPECT_NO_THROW(profiler.profileTactics(&runner, GemmDims(16, 16, 2 * kInter, kHidden), Fc1(), stream.Get()));
  EXPECT_FALSE(profiler.getBestConfig(16, Fc1()).has_value());
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  const AllocatorStats after = Stats(*arena);

  EXPECT_EQ(after.num_reserves, before.num_reserves);
  EXPECT_EQ(after.num_arena_extensions, before.num_arena_extensions);
  EXPECT_EQ(after.total_allocated_bytes, before.total_allocated_bytes);
  EXPECT_EQ(after.bytes_in_use, before.bytes_in_use);
  arena->Free(held);
}

// The profiler sizes its buffers by these types, so they have to describe what the kernels of the route read. The native
// NVFP4 runner, for example, quantizes the activations as well.
TEST(MoeGemmProfilerTest, QMoEProfilesTheTypesItsRouteMultiplies) {
  using contrib::cuda::qmoe::GroupedGemmRoute;
  struct Case {
    GroupedGemmRoute route;
    DataType activation;
    DataType weight;
  };
  for (const bool fp16 : {true, false}) {
    const DataType dense = fp16 ? DataType::kHALF : DataType::kBF16;
    const Case cases[] = {
        {{.quant_type = "nvfp4", .is_fp16 = fp16, .native_fp4 = true}, DataType::kFP4, DataType::kFP4},
        {{.quant_type = "nvfp4", .is_fp16 = fp16}, dense, dense},
        {{.quant_type = "fp4", .is_fp16 = fp16, .native_fp4 = true}, dense, DataType::kFP4},
        {{.quant_type = "fp4", .is_fp16 = fp16, .fp4_sm80 = true}, dense, DataType::kINT4},
        {{.quant_type = "fp4", .is_fp16 = fp16}, dense, dense},
        {{.quant_type = "wfp4afp8", .is_fp16 = fp16}, DataType::kFP8, DataType::kFP4},
        {{.quant_type = "wfp4afp8", .is_fp16 = fp16, .dequantized = true}, dense, dense},
        {{.quant_type = "fp8", .is_fp16 = fp16}, dense, DataType::kFP8},
        {{.quant_type = "fp8", .is_fp16 = fp16, .dequantized = true}, dense, dense},
        {{.quant_type = "int", .weight_bits = 4, .is_fp16 = fp16}, dense, DataType::kINT4},
        {{.quant_type = "int", .weight_bits = 8, .is_fp16 = fp16}, dense, DataType::kINT8},
        {{.quant_type = "int", .weight_bits = 2, .is_fp16 = fp16, .dequantized = true}, dense, dense},
    };
    for (const Case& c : cases) {
      SCOPED_TRACE(MakeString(c.route.quant_type, " fp16=", fp16, " weight_bits=", c.route.weight_bits, " native_fp4=",
                              c.route.native_fp4, " fp4_sm80=", c.route.fp4_sm80, " dequantized=", c.route.dequantized));
      const auto types = ProfiledGemmTypes(c.route);
      EXPECT_EQ(types.activation, c.activation);
      EXPECT_EQ(types.weight, c.weight);
    }
  }
}

// The profiler runs FC2 with the finalize step, which writes a row for every token.
TEST(MoeGemmProfilerTest, Fc2OutputHoldsARowPerToken) {
  const int sm = llm::common::getSMVersion();
  if (sm < 80) {
    GTEST_SKIP() << "MoE GEMM requires SM80 or later";
  }
  MoeGemmProfiler profiler;
  Configure(profiler, /*arena=*/nullptr, sm);
  Runner runner(sm, ActivationType::Swiglu, /*normalize_routing_weights=*/true, /*use_sparse_mixer=*/false);
  const MoeGemmId fc2(static_cast<int>(kHidden), static_cast<int>(kInter), DataType::kHALF, DataType::kINT4,
                      MoeGemmId::GemmType::Gemm2);
  auto backend = profiler.BackendForTesting(&runner, fc2);
  for (const int rows : {1, 64}) {
    EXPECT_GE(backend.getProfilerWorkspaces(rows, /*is_tma_ws=*/sm >= 90).at("output").first,
              rows * static_cast<size_t>(kHidden) * sizeof(half));
  }
}

// The next three tests cover the block scales of the native NVFP4 GEMMs, one per 16 values. A read past a buffer that is
// too small need not fault, so they check the sizes that the profiler reserves.

// FC1 has the outputs of both halves of the gated activation.
TEST(MoeGemmProfilerTest, Nvfp4Fc1WeightScalesCoverTheWeights) {
  const int sm = llm::common::getSMVersion();
  if (sm < 80) {
    GTEST_SKIP() << "MoE GEMM requires SM80 or later";
  }
  for (const auto& [hidden_size, inter_size] : kNvfp4Shapes) {
    EXPECT_GE(Nvfp4ProfilerBuffer("quant_2", MoeGemmId::GemmType::Gemm1, /*rows=*/1, hidden_size, inter_size, sm),
              static_cast<size_t>(kNvfp4Experts * 2 * inter_size * hidden_size / kNvfp4BlockSize));
  }
}

TEST(MoeGemmProfilerTest, Nvfp4Fc2WeightScalesCoverTheWeights) {
  const int sm = llm::common::getSMVersion();
  if (sm < 80) {
    GTEST_SKIP() << "MoE GEMM requires SM80 or later";
  }
  for (const auto& [hidden_size, inter_size] : kNvfp4Shapes) {
    EXPECT_GE(Nvfp4ProfilerBuffer("quant_5", MoeGemmId::GemmType::Gemm2, /*rows=*/1, hidden_size, inter_size, sm),
              static_cast<size_t>(kNvfp4Experts * hidden_size * inter_size / kNvfp4BlockSize));
  }
}

// One buffer holds the scales of the activations that FC1 reads (hidden_size wide) and then those of the activations that
// it passes to FC2 (inter_size wide). Every expert has whole tiles of 128 rows of scales in it, so a single row needs more
// than its own scales.
TEST(MoeGemmProfilerTest, Nvfp4ActivationScalesCoverTheActivations) {
  const int sm = llm::common::getSMVersion();
  if (sm < 80) {
    GTEST_SKIP() << "MoE GEMM requires SM80 or later";
  }
  constexpr int64_t kScaleTileRows = 128;
  for (const auto& [hidden_size, inter_size] : kNvfp4Shapes) {
    for (const int rows : {1, 1024}) {
      SCOPED_TRACE(MakeString("hidden_size=", hidden_size, " inter_size=", inter_size, " rows=", rows));
      const int64_t scale_rows = std::max<int64_t>(rows * kTopK, kNvfp4Experts * kScaleTileRows);
      EXPECT_GE(Nvfp4ProfilerBuffer("fp4_act_scale_flat", MoeGemmId::GemmType::Gemm1, rows, hidden_size, inter_size, sm),
                static_cast<size_t>(scale_rows * std::max(hidden_size, inter_size) / kNvfp4BlockSize));
      EXPECT_GE(Nvfp4ProfilerBuffer("fp4_act_scale_flat", MoeGemmId::GemmType::Gemm2, rows, hidden_size, inter_size, sm),
                static_cast<size_t>(scale_rows * inter_size / kNvfp4BlockSize));
    }
  }
}

}  // namespace onnxruntime::test
