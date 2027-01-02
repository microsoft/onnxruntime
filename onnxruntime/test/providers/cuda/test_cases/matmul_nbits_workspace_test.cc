// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Unit tests for the two-level (partition-time + kernel-instance) MatMulNBits workspace estimation
// pilot (Phase-A memory roadmap, issue microsoft/onnxruntime#29775).
//
// This translation unit holds:
//   1. Pure host-side unit tests (MatMulNBitsWorkspace.Formula* / EffectiveArch* / Eligibility*)
//      that exercise the stateless building blocks and DO NOT strictly require a CUDA device:
//        - ComputeFpAIntBGemmWorkspaceSize : the shared workspace-size formula (single source of truth);
//        - EffectiveFpAIntBWorkspaceSm     : the device_sm/weight_prepacked -> effective-arch mapping;
//        - CheckFpAIntBEligibility         : the shared fpA_intB eligibility decision.
//      They live in this CUDA-only test target because they reach into CUDA-provider internals, but
//      no kernel launch happens. Tests EffectiveArchSelection and Eligibility* are the regression
//      guard against the Level-1 / constructor drift described in the issue.
//   2. GetMatMulNBitsLastComputeWorkspaceBytes(): a small provider-world probe used by the companion
//      end-to-end test (matmul_nbits_e2e_workspace_test.cc) to read the runtime workspace request off
//      a constructed MatMulNBits<MLFloat16> kernel. GetTacticProfilerScratchBytes() is another one, for the
//      scratch of the tactic profiler.
//
// This is a plain .cc (host-compiled), NOT a .cu: it contains no device code, and including
// matmul_nbits.h drags in gtest's re2-backed regex support, which the CUDA front-end (nvcc) cannot
// parse. The end-to-end test that actually runs a session lives in a SEPARATE file because that one
// needs the core framework headers, which cannot coexist with the shared-provider bridge headers
// pulled in here (both define the same logging macros / ONNX enums).

#include "gtest/gtest.h"

#if !defined(USE_CUDA_MINIMAL) && !defined(DISABLE_CONTRIB_OPS)

#include <cstring>
#include <limits>

// NOTE: do NOT include core/graph/onnx_protobuf.h here. matmul_nbits.h pulls in the CUDA-provider
// shared-provider bridge (provider_api.h), which defines its own copies of the ONNX enums
// (ONNX_NAMESPACE::TensorProto_DataType / AttributeProto_AttributeType). Including the real ONNX
// protobuf headers as well would redefine those enums and fail to compile. The enum constants used
// below (TensorProto_DataType_FLOAT16 etc.) come from provider_api.h via matmul_nbits.h.
#if USE_FPA_INTB_GEMM
#include "contrib_ops/cuda/llm/fpA_intB_gemm/fpA_intB_gemm.h"
#endif
#include "contrib_ops/cuda/quantization/matmul_nbits.h"
#include "contrib_ops/cuda/quantization/matmul_nbits.cuh"
#include "test/providers/cuda/test_cases/matmul_nbits_workspace_test_probe.h"

namespace onnxruntime {
namespace test {

using onnxruntime::contrib::cuda::ComputeMatMulNBitsLegacyWorkspacePlan;

#if USE_FPA_INTB_GEMM
using onnxruntime::contrib::cuda::CheckFpAIntBEligibility;
using onnxruntime::contrib::cuda::ComputeMatMulNBitsFpAIntBChunkMinRows;
using onnxruntime::contrib::cuda::ComputeMatMulNBitsPrepackMemoryEstimate;
using onnxruntime::contrib::cuda::ComputeMatMulNBitsW8A8MinM;
using onnxruntime::contrib::cuda::EffectiveFpAIntBWorkspaceSm;
using onnxruntime::contrib::cuda::FpAIntBProfileSafeMCap;
using onnxruntime::contrib::cuda::kMatMulNBitsWeightNotPrepacked;
using onnxruntime::contrib::cuda::kMatMulNBitsWeightPrepackedSm80;
using onnxruntime::contrib::cuda::kMatMulNBitsWeightPrepackedSm90;
using onnxruntime::contrib::cuda::MatMulNBits;
using onnxruntime::contrib::cuda::MatMulNBitsFpAIntBMaxRowsPerLaunch;
using onnxruntime::contrib::cuda::MatMulNBitsFpAIntBRowsPerLaunch;
using onnxruntime::contrib::cuda::SelectW8A8Kernel;
using onnxruntime::contrib::cuda::W8A8Kernel;
using onnxruntime::llm::kernels::cutlass_kernels::ComputeFpAIntBGemmWorkspaceSize;
using onnxruntime::llm::kernels::weight_only::ComputeWeightOnlyGemmProfilerScratchSize;
using onnxruntime::llm::kernels::weight_only::GetProfileTimedRuns;
using onnxruntime::llm::kernels::weight_only::GetWeightOnlyGemmSelectionTime;
using onnxruntime::llm::kernels::weight_only::RoundUpProfileM;
using onnxruntime::llm::kernels::weight_only::WeightOnlyGroupwiseQuantGemmPluginProfiler;

namespace {
constexpr int32_t kFp16 = ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
constexpr int32_t kBf16 = ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16;
constexpr int32_t kFp32 = ONNX_NAMESPACE::TensorProto_DataType_FLOAT;
#if USE_COMPACT_FPA_INTB_GEMM
constexpr int64_t kDefaultBits = 8;
#else
constexpr int64_t kDefaultBits = 4;
#endif

// A representative eligible configuration: fp16/bf16, block_size 32, aligned N/K, unprepacked,
// fpA_intB option ON, SM80. Returns true iff the node is fpA_intB-eligible.
bool CheckDefault(int32_t elem_type = kFp16, int64_t N = 256, int64_t K = 1024,
                  int64_t nbits = kDefaultBits, int64_t block_size = 32,
                  int64_t weight_prepacked = kMatMulNBitsWeightNotPrepacked,
                  bool has_g_idx = false, int device_sm = 80, int option = 1,
                  bool has_zero_points = false, bool has_bias = false) {
  return CheckFpAIntBEligibility(elem_type, N, K, nbits, block_size, weight_prepacked,
                                 has_zero_points, has_g_idx, has_bias, device_sm, option);
}
}  // namespace

TEST(MatMulNBitsWorkspace, DeterministicTacticsIgnoreProfiledCache) {
  using namespace onnxruntime::llm::cutlass_extensions;
  using namespace onnxruntime::llm::kernels::weight_only;
  using onnxruntime::llm::kernels::cutlass_kernels::CutlassFpAIntBGemmRunner;
  using Runner = CutlassFpAIntBGemmRunner<half, uint8_t,
                                          cutlass::WeightOnlyQuantOp::FINEGRAINED_SCALE_ONLY>;

  class TestProfiler : public WeightOnlyGroupwiseQuantGemmPluginProfiler {
   public:
    TestProfiler() {
      mRunner = std::make_shared<Runner>();
      mRunner->setArch(80);
      setCudaKernelType({}, 80);
    }
  } profiler;

  const GemmIdCore gemm_id(640, 2560, onnxruntime::llm::nvinfer::DataType::kHALF, 80);
  auto cache = std::make_shared<TestProfiler::MNKProfileMap>();
  cache->createMProfileMap(gemm_id);
  profiler.setSelectionTactics(cache);

  const auto decode = profiler.getDeterministicConfig(1);
  const auto prefill = profiler.getDeterministicConfig(77);
  ASSERT_TRUE(decode.has_value());
  ASSERT_TRUE(prefill.has_value());
  EXPECT_TRUE(decode->enableCudaKernel);
  EXPECT_FALSE(prefill->enableCudaKernel);
  EXPECT_EQ(prefill->split_k_style, SplitKStyle::NO_SPLIT_K);
  EXPECT_EQ(prefill->split_k_factor, 1);

  for (int split_k : {2, 5}) {
    const CutlassGemmConfig timed(CutlassTileConfig::CtaShape32x128x64_WarpShape32x32x64,
                                  SplitKStyle::SPLIT_K_SERIAL, split_k, 3);
    for (int rows : {1, 77}) {
      (*cache->getMProfileMap(gemm_id))[rows] = timed;
      ASSERT_TRUE(profiler.getBestConfig(rows, gemm_id).has_value());
      EXPECT_EQ(profiler.getBestConfig(rows, gemm_id)->split_k_factor, split_k);
      const auto selected = profiler.getDeterministicConfig(rows);
      ASSERT_TRUE(selected.has_value());
      EXPECT_EQ(selected->toString(), (rows == 1 ? decode : prefill)->toString());
    }
  }
}

TEST(MatMulNBitsWorkspace, DeterministicTacticsUseSupportedStages) {
  using namespace onnxruntime::llm::cutlass_extensions;
  using onnxruntime::llm::kernels::cutlass_kernels::CutlassFpAIntBGemmRunner;
  using Runner = CutlassFpAIntBGemmRunner<half, uint8_t,
                                          cutlass::WeightOnlyQuantOp::FINEGRAINED_SCALE_ONLY>;

  class TestProfiler : public WeightOnlyGroupwiseQuantGemmPluginProfiler {
   public:
    explicit TestProfiler(int arch) {
      mRunner = std::make_shared<Runner>();
      mRunner->setArch(arch);
      setCudaKernelType({}, arch);
    }
  };

  for (int arch : {75, 80, 86, 89, 90}) {
    SCOPED_TRACE(arch);
    TestProfiler profiler(arch);
    for (int rows : {16, 77}) {
      const auto config = profiler.getDeterministicConfig(rows);
      ASSERT_TRUE(config.has_value());
      EXPECT_FALSE(config->enableCudaKernel);
      EXPECT_EQ(config->split_k_style, SplitKStyle::NO_SPLIT_K);
      if (config->is_tma_warp_specialized) {
        EXPECT_EQ(arch, 90);
        EXPECT_EQ(config->sm_version, 90);
        EXPECT_NE(config->tile_config_sm90, CutlassTileConfigSM90::Undefined);
        EXPECT_NE(config->tile_config_sm90, CutlassTileConfigSM90::ChooseWithHeuristic);
        // Native SM90 tactics do not use the legacy split-K factor or pipeline-stage count.
        EXPECT_EQ(config->split_k_factor, -1);
        EXPECT_EQ(config->stages, -1);
      } else {
        EXPECT_LT(config->sm_version, 90);
        EXPECT_EQ(config->split_k_factor, 1);
        EXPECT_GE(config->stages, arch < 89 ? 2 : 3);
        EXPECT_LE(config->stages, arch < 80 ? 2 : 4);
      }
    }
  }
}

TEST(MatMulNBitsWorkspace, SingleRowInt4GemvShapeEligibility) {
  using onnxruntime::contrib::cuda::IsSupportedSingleRowGemvShape;
  EXPECT_TRUE(IsSupportedSingleRowGemvShape(false, 1, 248320, 2560, 32));
  EXPECT_TRUE(IsSupportedSingleRowGemvShape(false, 1, 32, 2880, 32));
  EXPECT_TRUE(IsSupportedSingleRowGemvShape(false, 1, 32, 2880, 64));
  EXPECT_FALSE(IsSupportedSingleRowGemvShape(true, 1, 248320, 2560, 32));
  EXPECT_FALSE(IsSupportedSingleRowGemvShape(true, 1, 32, 2880, 32));
  for (int rows : {0, 2, 8}) {
    EXPECT_FALSE(IsSupportedSingleRowGemvShape(false, rows, 248320, 2560, 32));
  }
  for (int columns : {248288, 248319, 248321, 248352}) {
    EXPECT_FALSE(IsSupportedSingleRowGemvShape(false, 1, columns, 2560, 32));
  }
  for (int reduction : {2528, 2559, 2561, 2592}) {
    EXPECT_FALSE(IsSupportedSingleRowGemvShape(false, 1, 248320, reduction, 32));
  }
  for (int block_size : {16, 64, 128}) {
    EXPECT_FALSE(IsSupportedSingleRowGemvShape(false, 1, 248320, 2560, block_size));
  }
}

// ---------------------------------------------------------------------------
// Shared workspace-size formula (ComputeFpAIntBGemmWorkspaceSize).
// The non-SM90 branch is device-independent so it can be asserted with exact values.
// ---------------------------------------------------------------------------
TEST(MatMulNBitsWorkspace, FormulaNonSm90ExactValues) {
  // ceil_div(m, 16) * ceil_div(n, 64) * SPLIT_K_LIMIT(7) * 4 bytes.
  // m=16, n=64 -> 1 * 1 * 7 * 4 = 28.
  auto ws = ComputeFpAIntBGemmWorkspaceSize(/*m=*/16, /*n=*/64, /*k=*/1024, /*sm=*/80, /*mpc=*/100);
  ASSERT_TRUE(ws.has_value());
  EXPECT_EQ(*ws, static_cast<size_t>(28));

  // m=17, n=65 -> ceil(17/16)=2, ceil(65/64)=2 -> 2*2*7*4 = 112.
  ws = ComputeFpAIntBGemmWorkspaceSize(17, 65, 0, 80, 100);
  ASSERT_TRUE(ws.has_value());
  EXPECT_EQ(*ws, static_cast<size_t>(112));

  // k is unused by the formula: two different k values must give the same result.
  EXPECT_EQ(ComputeFpAIntBGemmWorkspaceSize(128, 512, 1, 80, 8),
            ComputeFpAIntBGemmWorkspaceSize(128, 512, 999999, 80, 8));
}

#ifndef EXCLUDE_SM_90
TEST(MatMulNBitsWorkspace, FormulaSm90DependsOnMultiProcessorCount) {
  // sk_tiles = 2*mpc; sk_units = mpc; scaled = 2*(2*mpc)+mpc = 5*mpc.
  // bytes = 5*mpc * MAX_M_TILE_SM90(128) * MAX_N_TILE_SM90(256) * sizeof(float)(4).
  const size_t mpc = 10;
  const size_t expected = 5 * mpc * 128 * 256 * 4;  // 6,553,600
  auto ws = ComputeFpAIntBGemmWorkspaceSize(/*m=*/512, /*n=*/512, /*k=*/1, /*sm=*/90,
                                            static_cast<int>(mpc));
  ASSERT_TRUE(ws.has_value());
  EXPECT_EQ(*ws, expected);

  // On SM90 the result is independent of m and n (only mpc drives it).
  EXPECT_EQ(ComputeFpAIntBGemmWorkspaceSize(1, 1, 0, 90, 20),
            ComputeFpAIntBGemmWorkspaceSize(9999, 9999, 0, 90, 20));
}

#endif

TEST(MatMulNBitsWorkspace, FormulaEmptyOutputIsZeroBeforeSm90Math) {
  // The native SM90 formula normally depends only on the SM count. Empty output must be handled
  // first so it cannot reserve the multi-megabyte stream-K workspace. Keep this test enabled when
  // SM90 kernels are excluded: the shared early guard is intentionally architecture-independent.
  EXPECT_EQ(ComputeFpAIntBGemmWorkspaceSize(/*m=*/0, /*n=*/256, /*k=*/1024,
                                            /*sm=*/90, /*mpc=*/132),
            std::optional<size_t>{0});
  EXPECT_EQ(ComputeFpAIntBGemmWorkspaceSize(/*m=*/256, /*n=*/0, /*k=*/1024,
                                            /*sm=*/90, /*mpc=*/132),
            std::optional<size_t>{0});
}

TEST(MatMulNBitsWorkspace, FormulaReturnsNulloptOnInvalidNegativeDim) {
  // A negative dimension cannot be represented as an unsigned size and must yield nullopt (not throw).
  EXPECT_FALSE(ComputeFpAIntBGemmWorkspaceSize(-1, 64, 0, 80, 100).has_value());
  EXPECT_FALSE(ComputeFpAIntBGemmWorkspaceSize(64, -1, 0, 80, 100).has_value());
#ifndef EXCLUDE_SM_90
  EXPECT_FALSE(ComputeFpAIntBGemmWorkspaceSize(-1, 64, 0, 90, 100).has_value());
  EXPECT_FALSE(ComputeFpAIntBGemmWorkspaceSize(64, -1, 0, 90, 100).has_value());
#endif
}

#endif  // USE_FPA_INTB_GEMM

TEST(MatMulNBitsWorkspace, LegacyWorkspacePlanMatchesRuntimeChunkPolicy) {
  const auto full = ComputeMatMulNBitsLegacyWorkspacePlan(
      /*n=*/256, /*k=*/1024, /*block_size=*/32,
      sizeof(uint16_t), /*can_chunk=*/true,
      /*force_chunked=*/false, /*chunk_target_rows=*/64);
  ASSERT_TRUE(full.has_value());
  EXPECT_FALSE(full->use_chunked);
  EXPECT_EQ(full->k_padded, 1024);
  EXPECT_EQ(full->scratch_rows, 256);
  EXPECT_EQ(full->workspace_bytes, size_t{256 * 1024 * 2});

  const auto forced = ComputeMatMulNBitsLegacyWorkspacePlan(
      /*n=*/256, /*k=*/1000, /*block_size=*/32,
      sizeof(uint16_t), /*can_chunk=*/true,
      /*force_chunked=*/true, /*chunk_target_rows=*/64);
  ASSERT_TRUE(forced.has_value());
  EXPECT_TRUE(forced->use_chunked);
  EXPECT_EQ(forced->k_padded, 1024);
  EXPECT_EQ(forced->scratch_rows, 64);
  EXPECT_EQ(forced->workspace_bytes, size_t{64 * 1024 * 2});

  const auto cannot_chunk = ComputeMatMulNBitsLegacyWorkspacePlan(
      /*n=*/256, /*k=*/1000, /*block_size=*/32,
      sizeof(uint16_t), /*can_chunk=*/false,
      /*force_chunked=*/true, /*chunk_target_rows=*/64);
  ASSERT_TRUE(cannot_chunk.has_value());
  EXPECT_FALSE(cannot_chunk->use_chunked);
  EXPECT_EQ(cannot_chunk->workspace_bytes, size_t{256 * 1024 * 2});

  EXPECT_FALSE(ComputeMatMulNBitsLegacyWorkspacePlan(
                   std::numeric_limits<int64_t>::max(),
                   std::numeric_limits<int64_t>::max(),
                   /*block_size=*/32, sizeof(float),
                   /*can_chunk=*/false, /*force_chunked=*/false,
                   /*chunk_target_rows=*/64)
                   .has_value());
}

#if USE_FPA_INTB_GEMM

TEST(MatMulNBitsWorkspace, FpAIntBWorkspaceRowsHonorChunkPolicy) {
  EXPECT_EQ(MatMulNBitsFpAIntBRowsPerLaunch(
                /*m=*/8192, /*m_chunk_size=*/4096,
                /*m_chunk_min_rows=*/512, /*force_chunked=*/false),
            4096);
  EXPECT_EQ(MatMulNBitsFpAIntBRowsPerLaunch(
                /*m=*/512, /*m_chunk_size=*/256,
                /*m_chunk_min_rows=*/1024, /*force_chunked=*/false),
            512);
  EXPECT_EQ(MatMulNBitsFpAIntBRowsPerLaunch(
                /*m=*/512, /*m_chunk_size=*/256,
                /*m_chunk_min_rows=*/1024, /*force_chunked=*/true),
            256);
  EXPECT_EQ(MatMulNBitsFpAIntBMaxRowsPerLaunch(
                /*max_m=*/8192, /*m_chunk_size=*/256,
                /*m_chunk_min_rows=*/1024, /*force_chunked=*/false),
            1024);
  EXPECT_EQ(MatMulNBitsFpAIntBMaxRowsPerLaunch(
                /*max_m=*/8192, /*m_chunk_size=*/256,
                /*m_chunk_min_rows=*/1024, /*force_chunked=*/true),
            256);
  EXPECT_EQ(ComputeMatMulNBitsFpAIntBChunkMinRows(
                /*n=*/256, /*k=*/1024, sizeof(uint16_t)),
            104857);
}

TEST(MatMulNBitsWorkspace, PrepackMemorySeparatesPersistentAndTemporaryBytes) {
  // B: 256*1024*4/8 = 131072 bytes.
  // Scale: 256*(1024/32)*sizeof(fp16) = 16384 bytes.
  const auto estimate = ComputeMatMulNBitsPrepackMemoryEstimate(
      /*n=*/256, /*k=*/1024, /*nbits=*/4, /*block_size=*/32,
      kMatMulNBitsWeightNotPrepacked, /*has_zero_points=*/false);
  ASSERT_TRUE(estimate.has_value());
  EXPECT_FALSE(estimate->runtime_workspace_bytes.has_value());
  EXPECT_EQ(estimate->persistent_prepack_bytes, size_t{131072 + 16384});
  EXPECT_EQ(estimate->initialization_scratch_bytes, size_t{131072 + 32 * sizeof(int32_t)});

  const auto with_zero_points = ComputeMatMulNBitsPrepackMemoryEstimate(
      /*n=*/256, /*k=*/1024, /*nbits=*/4, /*block_size=*/32,
      kMatMulNBitsWeightNotPrepacked, /*has_zero_points=*/true);
  ASSERT_TRUE(with_zero_points.has_value());
  EXPECT_EQ(with_zero_points->persistent_prepack_bytes, size_t{131072 + 2 * 16384});

  const auto two_bit = ComputeMatMulNBitsPrepackMemoryEstimate(
      /*n=*/256, /*k=*/1024, /*nbits=*/2, /*block_size=*/64,
      kMatMulNBitsWeightNotPrepacked, /*has_zero_points=*/false);
  ASSERT_TRUE(two_bit.has_value());
  EXPECT_EQ(two_bit->persistent_prepack_bytes,
            size_t{65536 + 8192});

  const auto offline_prepacked = ComputeMatMulNBitsPrepackMemoryEstimate(
      /*n=*/256, /*k=*/1024, /*nbits=*/4, /*block_size=*/32,
      kMatMulNBitsWeightPrepackedSm80, /*has_zero_points=*/false);
  ASSERT_TRUE(offline_prepacked.has_value());
  // The CUDA initializer already holds the offline-prepacked weight and is
  // reused in place. Only the transposed scale destination is newly allocated.
  EXPECT_EQ(offline_prepacked->persistent_prepack_bytes, size_t{16384});
  EXPECT_EQ(offline_prepacked->initialization_scratch_bytes, size_t{0});
}

TEST(MatMulNBitsWorkspace, PrepackMemoryRejectsInvalidMetadata) {
  EXPECT_FALSE(ComputeMatMulNBitsPrepackMemoryEstimate(
                   /*n=*/0, /*k=*/1024, /*nbits=*/4, /*block_size=*/32,
                   kMatMulNBitsWeightNotPrepacked, /*has_zero_points=*/false)
                   .has_value());
  EXPECT_FALSE(ComputeMatMulNBitsPrepackMemoryEstimate(
                   /*n=*/256, /*k=*/1024, /*nbits=*/3, /*block_size=*/32,
                   kMatMulNBitsWeightNotPrepacked, /*has_zero_points=*/false)
                   .has_value());
}

TEST(MatMulNBitsWorkspace, TacticProfilerScratchIncludesAllAlignedBuffers) {
  // A=4096, B=131072, scales=zeros=16384 each, bias=512, C=1024,
  // runner workspace=1000 aligned to 1024.
  const auto scratch = ComputeWeightOnlyGemmProfilerScratchSize(
      /*max_m=*/2, /*packed_n=*/64, /*k=*/1024, /*quant_bits=*/4,
      /*group_size=*/32, /*runner_workspace_bytes=*/1000);
  ASSERT_TRUE(scratch.has_value());
  EXPECT_EQ(*scratch, size_t{170496});

  // A staged SwiGLU also writes activated rows of half C's width.
  EXPECT_EQ(ComputeWeightOnlyGemmProfilerScratchSize(
                /*max_m=*/2, /*packed_n=*/64, /*k=*/1024, /*quant_bits=*/4,
                /*group_size=*/32, /*runner_workspace_bytes=*/1000,
                /*streaming_l2_bytes=*/0, /*swiglu=*/true),
            *scratch + 512);

  EXPECT_FALSE(ComputeWeightOnlyGemmProfilerScratchSize(
                   /*max_m=*/2, /*packed_n=*/64, /*k=*/1024, /*quant_bits=*/3,
                   /*group_size=*/32, /*runner_workspace_bytes=*/1000)
                   .has_value());
}

TEST(MatMulNBitsWorkspace, TacticProfilerMaxMRoundingMatchesRuntime) {
  EXPECT_EQ(RoundUpProfileM(1, 8192), 1);
  EXPECT_EQ(RoundUpProfileM(3000, 8192), 4096);
  EXPECT_EQ(RoundUpProfileM(std::numeric_limits<int>::max(), 8192), 8192);
}

// Profiler buffers must support sizes beyond INT32 and reject overflow of size_t arithmetic.
TEST(MatMulNBitsWorkspace, TacticProfilerBufferOffsetsExceedInt32) {
  const auto buffers = llm::kernels::weight_only::ComputeWeightOnlyGemmProfilerBufferSizes(
      8192, 65536, 1536, 4, 32, 1024);
  ASSERT_TRUE(buffers.has_value());
  EXPECT_EQ((*buffers)[4], size_t{262144} * sizeof(uint16_t));
  EXPECT_EQ((*buffers)[5], size_t{8192} * 262144 * sizeof(uint16_t));
  EXPECT_GT((*buffers)[5], static_cast<size_t>(std::numeric_limits<int32_t>::max()));
  size_t total = 0;
  for (size_t bytes : *buffers) {
    total += bytes;
  }
  EXPECT_EQ(ComputeWeightOnlyGemmProfilerScratchSize(8192, 65536, 1536, 4, 32, 1024), total);
  EXPECT_FALSE(llm::kernels::weight_only::ComputeWeightOnlyGemmProfilerBufferSizes(
                   std::numeric_limits<size_t>::max(), 65536, 1536, 4, 32, 1024)
                   .has_value());
}

TEST(MatMulNBitsWorkspace, TacticProfilerMCapStaysWithinScratchLimit) {
  EXPECT_EQ(FpAIntBProfileSafeMCap(529), 512);
  EXPECT_EQ(FpAIntBProfileSafeMCap(5957), 4096);
  EXPECT_EQ(FpAIntBProfileSafeMCap(8191), 4096);
  EXPECT_EQ(FpAIntBProfileSafeMCap(8192), 8192);
  EXPECT_EQ(FpAIntBProfileSafeMCap(9000), 9000);

  for (const int64_t limit : {529, 5957, 8191, 8192, 9000}) {
    const int64_t cap = FpAIntBProfileSafeMCap(limit);
    EXPECT_LE(RoundUpProfileM(static_cast<int>(cap), 8192), limit) << "limit=" << limit;
  }
}

TEST(MatMulNBitsWorkspace, InitialProfileBucketsMatchOverrideAndDefaultRules) {
  EXPECT_EQ(WeightOnlyGroupwiseQuantGemmPluginProfiler::GetInitialProfileMBuckets(
                /*min_m=*/1, /*max_m=*/256, {}),
            (std::vector<int>{1, 2, 4, 8, 16, 32, 64, 128, 256}));
  EXPECT_EQ(WeightOnlyGroupwiseQuantGemmPluginProfiler::GetInitialProfileMBuckets(
                /*min_m=*/1, /*max_m=*/256, {8, 64}),
            (std::vector<int>{1, 8, 64, 256}));
}

TEST(MatMulNBitsWorkspace, TacticProfilerTimedRunsPruneOnlyExpensiveSlowTactics) {
  constexpr float kNoBest = std::numeric_limits<float>::max();
  // Cheap launches keep the full average even when slower than the best.
  EXPECT_EQ(GetProfileTimedRuns(0.01f, kNoBest), 10);
  EXPECT_EQ(GetProfileTimedRuns(2.0f, 0.1f), 10);
  // Expensive launches are averaged within a fixed budget while they can still win.
  EXPECT_EQ(GetProfileTimedRuns(4.0f, kNoBest), 5);
  EXPECT_EQ(GetProfileTimedRuns(30.0f, 26.0f), 1);
  EXPECT_EQ(GetProfileTimedRuns(39.0f, 26.0f), 1);
  // Expensive launches clearly slower than the best cannot win and are not averaged.
  EXPECT_EQ(GetProfileTimedRuns(40.0f, 26.0f), 0);
  EXPECT_EQ(GetProfileTimedRuns(4.0f, 2.0f), 0);
}

TEST(MatMulNBitsWorkspace, TacticSelectionPenalizesCutlassOnlyForSmallMAndL2ResidentWeights) {
  constexpr size_t kL2 = 32 << 20;
  // Small M, weight fits in L2: CUTLASS is biased, the GEMV is not.
  EXPECT_FLOAT_EQ(GetWeightOnlyGemmSelectionTime(1, kL2, kL2, /*is_cuda_kernel=*/false, 1.0f), 1.1f);
  EXPECT_FLOAT_EQ(GetWeightOnlyGemmSelectionTime(1, kL2, kL2, /*is_cuda_kernel=*/true, 1.0f), 1.0f);
  // Weight larger than L2 is already timed from DRAM.
  EXPECT_FLOAT_EQ(GetWeightOnlyGemmSelectionTime(1, kL2 + 1, kL2, false, 1.0f), 1.0f);
  // Unknown L2 size and large M keep the measured time.
  EXPECT_FLOAT_EQ(GetWeightOnlyGemmSelectionTime(1, 1024, 0, false, 1.0f), 1.0f);
  EXPECT_FLOAT_EQ(GetWeightOnlyGemmSelectionTime(16, 1024, kL2, false, 1.0f), 1.0f);
}

TEST(MatMulNBitsWorkspace, TacticProfilerStreamsInt8DecodeWeightsNearL2FromDram) {
  using llm::kernels::weight_only::ComputeWeightOnlyGemmProfilerBufferSizes;
  using llm::kernels::weight_only::GetProfilerStreamingL2Bytes;
  using llm::kernels::weight_only::WeightStreamingTraits;
  constexpr size_t kL2 = 24 << 20;
  const WeightStreamingTraits int8{KernelType::BF16Int8Groupwise, /*group_size=*/32, /*sm80_layout=*/true,
                                   /*has_zero_points=*/false, /*has_bias=*/false, /*device_sm=*/89,
                                   /*tensor_core_gemv=*/true, kL2};
  // K = 2048, N = 12352 INT8: 24.1 MiB of weights, just above L2, must still rotate through more than 2x L2.
  for (const int m : {1, 2, 8}) {
    const auto sizes = ComputeWeightOnlyGemmProfilerBufferSizes(
        m, 12352 / 2, 2048, 8, 32, 0, GetProfilerStreamingL2Bytes(int8, m));
    ASSERT_TRUE(sizes.has_value());
    EXPECT_GT((*sizes)[1] + (*sizes)[2], 2 * kL2) << "m=" << m;
  }
  EXPECT_EQ(GetProfilerStreamingL2Bytes(int8, 16), 0u);  // prefill rows

  // Without the tensor-core GEMV, and in the other quantization layouts, the profiler replays one matrix.
  const auto streams_with = [&int8](auto change) {
    WeightStreamingTraits traits = int8;
    change(traits);
    return GetProfilerStreamingL2Bytes(traits, 8) != 0;
  };
  EXPECT_TRUE(streams_with([](auto& t) { t.device_sm = 120; }));
  EXPECT_FALSE(streams_with([](auto& t) { t.device_sm = 86; }));
  EXPECT_FALSE(streams_with([](auto& t) { t.kernel_type = KernelType::FP16Int8Groupwise; }));
  EXPECT_FALSE(streams_with([](auto& t) { t.tensor_core_gemv = false; }));
  EXPECT_FALSE(streams_with([](auto& t) { t.group_size = 64; }));
  EXPECT_FALSE(streams_with([](auto& t) { t.sm80_layout = false; }));
  EXPECT_FALSE(streams_with([](auto& t) { t.has_zero_points = true; }));
  EXPECT_FALSE(streams_with([](auto& t) { t.has_bias = true; }));

  // INT4 keeps its single-row rule, on every device.
  for (const KernelType type : {KernelType::FP16Int4Groupwise, KernelType::BF16Int4Groupwise}) {
    WeightStreamingTraits int4 = int8;
    int4.kernel_type = type;
    int4.device_sm = 80;
    int4.tensor_core_gemv = false;
    EXPECT_EQ(GetProfilerStreamingL2Bytes(int4, 1), kL2);
    EXPECT_EQ(GetProfilerStreamingL2Bytes(int4, 8), 0u);
  }
}

// ---------------------------------------------------------------------------
// Test A: EffectiveFpAIntBWorkspaceSm drift guard.
// Native SM90 arch only when device is SM90 AND weights were prepacked for the Hopper layout.
// ---------------------------------------------------------------------------
TEST(MatMulNBitsWorkspace, EffectiveArchSelection) {
  EXPECT_EQ(EffectiveFpAIntBWorkspaceSm(90, kMatMulNBitsWeightPrepackedSm90), 90);
  EXPECT_EQ(EffectiveFpAIntBWorkspaceSm(90, kMatMulNBitsWeightPrepackedSm80), 80);
  EXPECT_EQ(EffectiveFpAIntBWorkspaceSm(90, kMatMulNBitsWeightNotPrepacked), 80);
  EXPECT_EQ(EffectiveFpAIntBWorkspaceSm(80, kMatMulNBitsWeightPrepackedSm90), 80);
  EXPECT_EQ(EffectiveFpAIntBWorkspaceSm(80, kMatMulNBitsWeightNotPrepacked), 80);
  EXPECT_EQ(EffectiveFpAIntBWorkspaceSm(86, kMatMulNBitsWeightNotPrepacked), 80);
  EXPECT_EQ(EffectiveFpAIntBWorkspaceSm(89, kMatMulNBitsWeightNotPrepacked), 80);
  EXPECT_EQ(EffectiveFpAIntBWorkspaceSm(100, kMatMulNBitsWeightNotPrepacked), 80);
  EXPECT_EQ(EffectiveFpAIntBWorkspaceSm(120, kMatMulNBitsWeightNotPrepacked), 80);
  EXPECT_EQ(EffectiveFpAIntBWorkspaceSm(75, kMatMulNBitsWeightNotPrepacked), 80);
}

// ---------------------------------------------------------------------------
// Test C: CheckFpAIntBEligibility single-source-of-truth guard.
// ---------------------------------------------------------------------------
TEST(MatMulNBitsWorkspace, EligibilityBasic) {
  EXPECT_TRUE(CheckDefault());
#if USE_COMPACT_FPA_INTB_GEMM
  EXPECT_TRUE(CheckDefault(kBf16));
#else
  EXPECT_TRUE(CheckDefault(kBf16));
#endif
}

TEST(MatMulNBitsWorkspace, EligibilityRejectsFp32) {
  // CUDA registers an FP32 MatMulNBits variant that must never be reported as fpA_intB-eligible.
  EXPECT_FALSE(CheckDefault(kFp32));
}

TEST(MatMulNBitsWorkspace, EligibilityBf16RequiresSm80) {
  EXPECT_FALSE(CheckDefault(kBf16, 256, 1024, /*nbits*/ 2, 64,
                            kMatMulNBitsWeightNotPrepacked, false, /*sm*/ 75));
  EXPECT_TRUE(CheckDefault(kBf16, 256, 1024, /*nbits*/ 2, 64,
                           kMatMulNBitsWeightNotPrepacked, false, /*sm*/ 80));
  EXPECT_FALSE(CheckDefault(kBf16, 256, 1024, /*nbits*/ 4, 32,
                            kMatMulNBitsWeightNotPrepacked, false, /*sm*/ 75));
  EXPECT_TRUE(CheckDefault(kBf16, 256, 1024, /*nbits*/ 4, 32,
                           kMatMulNBitsWeightNotPrepacked, false, /*sm*/ 80));
  EXPECT_FALSE(CheckDefault(kBf16, 256, 1024, /*nbits*/ 8, 32,
                            kMatMulNBitsWeightNotPrepacked, false, /*sm*/ 75));
  EXPECT_TRUE(CheckDefault(kBf16, 256, 1024, /*nbits*/ 8, 32,
                           kMatMulNBitsWeightNotPrepacked, false, /*sm*/ 80));
}

TEST(MatMulNBitsWorkspace, EligibilityOptionGate) {
  // Unprepacked + option OFF -> not eligible.
  EXPECT_FALSE(CheckDefault(kFp16, 256, 1024, kDefaultBits, 32,
                            kMatMulNBitsWeightNotPrepacked, false, 80, 0));
  // Prepacked weights force the path ON regardless of the option.
  EXPECT_TRUE(CheckDefault(kFp16, 256, 1024, kDefaultBits, 32,
                           kMatMulNBitsWeightPrepackedSm80, false, 80, 0));
}

TEST(MatMulNBitsWorkspace, EligibilityRejectsUnsupportedShapesAndAttrs) {
  EXPECT_FALSE(CheckDefault(kFp16, 256, 1024, 4, 32, kMatMulNBitsWeightNotPrepacked, /*g_idx*/ true));
  EXPECT_FALSE(CheckDefault(kFp16, 256, 1024, /*nbits*/ 3));
  EXPECT_FALSE(CheckDefault(kFp16, 256, 1024, 4, /*block_size*/ 256));
  // int4 requires N % 64 == 0.
  EXPECT_FALSE(CheckDefault(kFp16, /*N*/ 100, 1024, 4, 32));
  // K must be a multiple of block_size.
  EXPECT_FALSE(CheckDefault(kFp16, 256, /*K*/ 1000, 4, 32));
  // Device below SM75.
  EXPECT_FALSE(CheckDefault(kFp16, 256, 1024, 4, 32, kMatMulNBitsWeightNotPrepacked, false, /*sm*/ 70));
}

TEST(MatMulNBitsWorkspace, EligibilityInt8Alignment) {
  // int8 requires N % 32 == 0 (looser than int4's N % 64).
  EXPECT_TRUE(CheckDefault(kFp16, /*N*/ 32, 1024, /*nbits*/ 8, 32));
  EXPECT_FALSE(CheckDefault(kFp16, /*N*/ 16, 1024, /*nbits*/ 8, 32));
}

#if USE_COMPACT_FPA_INTB_GEMM
TEST(MatMulNBitsWorkspace, CompactEligibilityMatchesRcContract) {
  EXPECT_TRUE(CheckDefault(kFp16, 256, 1024, /*nbits*/ 4));
  EXPECT_TRUE(CheckDefault(kFp16, 256, 1024, /*nbits*/ 8));
  EXPECT_TRUE(CheckDefault(kBf16, 256, 1024, /*nbits*/ 4));
  EXPECT_TRUE(CheckDefault(kBf16, 256, 1024, /*nbits*/ 8));
  EXPECT_TRUE(CheckDefault(kBf16, 256, 1024, /*nbits*/ 2, /*block_size*/ 64));
  EXPECT_FALSE(CheckDefault(kBf16, 256, 1024, /*nbits*/ 2, /*block_size*/ 128));
  EXPECT_FALSE(CheckDefault(kFp16, 256, 1024, /*nbits*/ 8, /*block_size*/ 64));
  EXPECT_FALSE(CheckDefault(kFp16, 256, 1024, 8, 32, kMatMulNBitsWeightPrepackedSm90));
  EXPECT_FALSE(CheckDefault(kFp16, 256, 1024, 8, 32, kMatMulNBitsWeightNotPrepacked,
                            false, 80, 1, /*zero_points*/ true));
  EXPECT_FALSE(CheckDefault(kFp16, 256, 1024, 8, 32, kMatMulNBitsWeightNotPrepacked,
                            false, 80, 1, false, /*bias*/ true));
  EXPECT_FALSE(CheckDefault(kFp16, 256, 1024, 8, 32, kMatMulNBitsWeightNotPrepacked,
                            false, /*sm*/ 70));
  EXPECT_TRUE(CheckDefault(kFp16, 256, 1024, 8, 32, kMatMulNBitsWeightNotPrepacked,
                           false, /*sm*/ 75));
  EXPECT_TRUE(CheckDefault(kFp16, 256, 1024, 8, 32, kMatMulNBitsWeightNotPrepacked,
                           false, /*sm*/ 100));
  EXPECT_TRUE(CheckDefault(kFp16, 256, 1024, 8, 32, kMatMulNBitsWeightNotPrepacked,
                           false, /*sm*/ 120));
}
#else
TEST(MatMulNBitsWorkspace, EligibilitySm90PrepackedConstraints) {
  // weight_prepacked=2 requires an SM90 device and block_size in {64,128}.
  EXPECT_FALSE(CheckDefault(kFp16, 256, 1024, 4, 64, kMatMulNBitsWeightPrepackedSm90, false, /*sm*/ 80));
  EXPECT_FALSE(CheckDefault(kFp16, 256, 1024, 4, /*block*/ 32, kMatMulNBitsWeightPrepackedSm90, false, 90));
  EXPECT_TRUE(CheckDefault(kFp16, 256, 1024, 4, /*block*/ 64, kMatMulNBitsWeightPrepackedSm90, false, 90));
  EXPECT_TRUE(CheckDefault(kFp16, 256, 1024, 4, /*block*/ 128, kMatMulNBitsWeightPrepackedSm90, false, 90));
}
#endif

// The kernel and both workspace estimates share ComputeMatMulNBitsW8A8MinM. Only the fused SM 12.x kernel stages the
// [rows, N] product for activation="swiglu"; the cuBLAS route writes all N columns, so it must not take those nodes.
TEST(MatMulNBitsWorkspace, W8A8SwiGluOnlyOnFusedRoute) {
  const auto min_m = [](int device_sm, int64_t nbits, bool fused, bool swiglu) {
    return ComputeMatMulNBitsW8A8MinM(/*min_m_env*/ -1, device_sm, /*packing_sm*/ 80, /*n*/ 256, /*k*/ 1024, nbits,
                                      /*accuracy_level*/ 0, /*w8a8_prefill*/ "2", fused,
                                      /*has_zero_points*/ false, /*has_bias*/ false, swiglu);
  };
  // Fused SM 12.0 kernel: 4- and 8-bit weights, with or without the SwiGLU epilogue.
  EXPECT_EQ(min_m(120, 4, /*fused*/ true, /*swiglu*/ false), 512);
  EXPECT_EQ(min_m(120, 4, /*fused*/ true, /*swiglu*/ true), 512);
  EXPECT_EQ(min_m(120, 8, /*fused*/ true, /*swiglu*/ true), 512);
  // cuBLAS route (no fused kernel, e.g. SM 8.9): 8-bit only, and never with SwiGLU.
  EXPECT_EQ(min_m(89, 8, /*fused*/ false, /*swiglu*/ false), 512);
  EXPECT_EQ(min_m(89, 8, /*fused*/ false, /*swiglu*/ true), 0);
  EXPECT_EQ(min_m(120, 8, /*fused*/ false, /*swiglu*/ true), 0);
  EXPECT_EQ(min_m(120, 4, /*fused*/ false, /*swiglu*/ true), 0);
  // Ampere has no W8A8 route.
  EXPECT_EQ(min_m(86, 8, /*fused*/ false, /*swiglu*/ false), 0);
  EXPECT_EQ(min_m(86, 8, /*fused*/ false, /*swiglu*/ true), 0);
}

// The route starts at 512 rows on SM 12.0 and SM 8.9 and is off on the others. ORT_FPA_INTB_W8A8_MIN_M replaces both.
TEST(MatMulNBitsWorkspace, W8A8MinimumRowsByDevice) {
  const auto min_m = [](int min_m_env, int device_sm) {
    return ComputeMatMulNBitsW8A8MinM(min_m_env, device_sm, /*packing_sm*/ 80, /*n*/ 256, /*k*/ 1024, /*nbits*/ 8,
                                      /*accuracy_level*/ 4, /*w8a8_prefill*/ "", /*fused*/ false,
                                      /*has_zero_points*/ false, /*has_bias*/ false, /*swiglu*/ false);
  };
  for (const int device_sm : {80, 86, 89, 90, 100, 120, 121}) {
    SCOPED_TRACE(device_sm);
    EXPECT_EQ(min_m(/*min_m_env*/ -1, device_sm), device_sm == 120 || device_sm == 89 ? 512 : 0);
    EXPECT_EQ(min_m(/*min_m_env*/ 100, device_sm), 100);
    EXPECT_EQ(min_m(/*min_m_env*/ 0, device_sm), 0);
  }
}

// Tensors that are not aligned enough for the fused kernel take the cuBLAS route, which is for 8-bit weights only.
TEST(MatMulNBitsWorkspace, W8A8KernelFollowsTensorAlignment) {
  const auto select = [](bool fused, int64_t nbits, uintptr_t a_offset, uintptr_t y_offset) {
    constexpr uintptr_t kAligned = 4096;
    return SelectW8A8Kernel(fused, nbits, /*n*/ 256, /*k*/ 1024, /*swiglu*/ false,
                            reinterpret_cast<const void*>(kAligned + a_offset),
                            reinterpret_cast<const void*>(kAligned + y_offset));
  };
  EXPECT_EQ(select(true, 8, 32, 64), W8A8Kernel::kFused);
  EXPECT_EQ(select(true, 4, 32, 64), W8A8Kernel::kFused);
  EXPECT_EQ(select(true, 8, 16, 0), W8A8Kernel::kCublas);
  EXPECT_EQ(select(true, 8, 0, 8), W8A8Kernel::kCublas);
  EXPECT_EQ(select(false, 8, 0, 0), W8A8Kernel::kCublas);
  EXPECT_EQ(select(true, 8, 8, 0), W8A8Kernel::kNone);
  EXPECT_EQ(select(true, 8, 0, 2), W8A8Kernel::kNone);
  EXPECT_EQ(select(true, 4, 16, 0), W8A8Kernel::kNone);
  EXPECT_EQ(select(false, 4, 0, 0), W8A8Kernel::kNone);
}

// The fused kernel takes up to 512M weights, the cuBLAS route's INT8 weight copy 128M. A fused node whose tensors are
// not aligned for the fused kernel must not take the cuBLAS route above its cap, nor with activation="swiglu", whose
// epilogue only the fused kernel has.
TEST(MatMulNBitsWorkspace, W8A8FallbackKeepsCublasLimits) {
  const auto select = [](int64_t n, bool swiglu, uintptr_t a_offset, uintptr_t y_offset) {
    constexpr uintptr_t kAligned = 4096;
    return SelectW8A8Kernel(/*fused*/ true, /*nbits*/ 8, n, /*k*/ 2048, swiglu,
                            reinterpret_cast<const void*>(kAligned + a_offset),
                            reinterpret_cast<const void*>(kAligned + y_offset));
  };
  // N * K = 128M is the cuBLAS limit; 16 more columns exceed it.
  constexpr int64_t kAtCap = 65536, kAboveCap = 65552;
  for (const bool swiglu : {false, true}) {
    SCOPED_TRACE(swiglu ? "swiglu" : "no activation");
    EXPECT_EQ(select(kAtCap, swiglu, 0, 0), W8A8Kernel::kFused);
    EXPECT_EQ(select(kAboveCap, swiglu, 0, 0), W8A8Kernel::kFused);
    const W8A8Kernel fallback = swiglu ? W8A8Kernel::kNone : W8A8Kernel::kCublas;
    EXPECT_EQ(select(kAtCap, swiglu, 16, 0), fallback);
    EXPECT_EQ(select(kAtCap, swiglu, 0, 8), fallback);
    EXPECT_EQ(select(kAboveCap, swiglu, 16, 0), W8A8Kernel::kNone);
    EXPECT_EQ(select(kAboveCap, swiglu, 0, 8), W8A8Kernel::kNone);
  }
  // Without the fused kernel, the cuBLAS route has the same limits.
  const auto select_unfused = [](int64_t n, bool swiglu) {
    constexpr uintptr_t kAligned = 4096;
    return SelectW8A8Kernel(/*fused*/ false, /*nbits*/ 8, n, /*k*/ 2048, swiglu, reinterpret_cast<const void*>(kAligned),
                            reinterpret_cast<const void*>(kAligned));
  };
  EXPECT_EQ(select_unfused(kAtCap, false), W8A8Kernel::kCublas);
  EXPECT_EQ(select_unfused(kAboveCap, false), W8A8Kernel::kNone);
  EXPECT_EQ(select_unfused(kAtCap, true), W8A8Kernel::kNone);
}

// ---------------------------------------------------------------------------
// Provider-world probe (Major 1). The end-to-end test that proves Level 1 == Level 2 == runtime
// lives in matmul_nbits_e2e_workspace_test.cc, which runs a real InferenceSession and therefore
// must include core framework headers. Those headers cannot coexist in one translation unit with
// the CUDA-provider headers pulled in above (the shared-provider bridge redefines logging macros),
// so this small helper is the only piece that needs the concrete MatMulNBits type. It reaches the
// per-kernel runtime workspace record via a narrow declaration in the probe header (no core headers
// here, no provider headers there). MatMulNBits<MLFloat16> is single, non-virtual inheritance from
// OpKernel, so the downcast is a fixed offset; the caller guarantees the kernel is a fp16
// MatMulNBits before calling.
// ---------------------------------------------------------------------------
size_t GetMatMulNBitsLastComputeWorkspaceBytes(const OpKernel* kernel) {
  const auto* mm_kernel = static_cast<const MatMulNBits<MLFloat16>*>(kernel);
  return mm_kernel->LastComputeWorkspaceBytes();
}

size_t GetTacticProfilerScratchBytes(const TacticProfilerProblem& problem, int m) {
  class TestProfiler : public WeightOnlyGroupwiseQuantGemmPluginProfiler {
   public:
    explicit TestProfiler(const TacticProfilerProblem& p) {
      using onnxruntime::llm::kernels::cutlass_kernels::CutlassFpAIntBGemmRunner;
      // The workspace of the runner does not depend on its types.
      mRunner = std::make_shared<CutlassFpAIntBGemmRunner<half, uint8_t,
                                                          cutlass::WeightOnlyQuantOp::FINEGRAINED_SCALE_ONLY>>();
      mRunner->setArch(80);
      setCudaKernelType(p.bits == 8 ? (p.bf16 ? KernelType::BF16Int8Groupwise : KernelType::FP16Int8Groupwise)
                                    : (p.bf16 ? KernelType::BF16Int4Groupwise : KernelType::FP16Int4Groupwise),
                        80);
      setTensorCoreGemv(p.tensor_core_gemv);
      setL2CacheBytes(p.l2_cache_bytes);
      setDeviceInfo(p.device_sm, /*smCount=*/108);
      setQuant(p.bits, /*has_bias=*/false, /*has_zeros=*/false);
      setGroupSize(32);
      setDecodeInterleave(4);
    }
    using WeightOnlyGroupwiseQuantGemmPluginProfiler::computeTmpSize;
  };
  return TestProfiler(problem).computeTmpSize(m, problem.n / (16 / problem.bits), problem.k);
}

bool HasFusedW8A8Kernel(int device_id, int device_sm) {
  return contrib::cuda::HasFusedW8A8Kernel(device_id, device_sm);
}

#endif  // USE_FPA_INTB_GEMM

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(USE_CUDA_MINIMAL) && !defined(DISABLE_CONTRIB_OPS)
