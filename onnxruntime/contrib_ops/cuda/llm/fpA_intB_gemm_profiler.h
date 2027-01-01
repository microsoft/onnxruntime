/*
 * SPDX-FileCopyrightText: Copyright (c) 1993-2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once

#include <cutlass/numeric_types.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "contrib_ops/cuda/llm/gemm_profiler.h"
#include "contrib_ops/cuda/llm/fpA_intB_gemm/fpA_intB_gemm.h"
#include "contrib_ops/cuda/llm/fpA_intB_gemv/fpA_intB_gemv.h"
#include "contrib_ops/cuda/llm/gemm_tactic_cache.h"

using WeightOnlyGemmRunner = onnxruntime::llm::kernels::cutlass_kernels::CutlassFpAIntBGemmRunnerInterface;
using WeightOnlyGemmRunnerPtr = std::shared_ptr<WeightOnlyGemmRunner>;
using KernelType = onnxruntime::llm::kernels::fpA_intB_gemv::KernelType;

namespace onnxruntime::llm::kernels::weight_only {
enum class WeightTypeId {
  INT8 = 1,
  INT4 = 2,
};

constexpr int32_t FP16_BITS = 16;
constexpr int32_t INT8_BITS = 8;
constexpr int32_t INT4_BITS = 4;
constexpr int32_t INT2_BITS = 2;

// Comma-separated list of M buckets to profile for MatMulNBits/fpA_intB. Overrides the default
// reduced bucket set. Example: ORT_FPA_INTB_PROFILE_M="1,8,64,512".
constexpr const char* kEnvProfileM = "ORT_FPA_INTB_PROFILE_M";
constexpr const char* kEnvLargeMReuseMinM = "ORT_FPA_INTB_LARGE_M_REUSE_MIN_M";

// Default top M that bounds the initial profile sweep when no override is given. Larger runtime
// M values are handled by lazy single-bucket profiling.
constexpr int kDefaultProfileMaxM = 2048;

// Maps a measured tactic time to the value compared during tactic selection. For small M, CUTLASS
// must beat the CUDA GEMV by 10% when the weight fits in L2, because the profiler then times it
// L2-resident while decode streams it from DRAM.
float GetWeightOnlyGemmSelectionTime(int m, size_t weight_bytes, size_t l2_cache_bytes,
                                     bool is_cuda_kernel, float time);

// What decides whether the profiler streams the weights of a node from DRAM.
struct WeightStreamingTraits {
  KernelType kernel_type = KernelType::FP16Int4Groupwise;  // activation type and weight bits
  int group_size = 0;
  bool sm80_layout = false;  // false for the SM90 weight layout
  bool has_zero_points = false;
  bool has_bias = false;
  int device_sm = 0;
  bool tensor_core_gemv = false;  // not disabled by ep.cuda.disable_fpa_intb_gemv_tc
  size_t l2_cache_bytes = 0;
};

// L2 capacity that the profiled weights must overflow, or 0 to replay one weight matrix. Decode streams every weight
// matrix from DRAM once per step, so small-M candidates are timed on rotating weight copies instead of an L2-resident
// matrix. INT8 weights up to twice the L2 size rotate as well: a matrix slightly above L2 replays mostly from L2.
// The profiler and the partition-time memory estimate both call this, so that a node is charged for the copies exactly
// when the profiler allocates them.
size_t GetProfilerStreamingL2Bytes(const WeightStreamingTraits& traits, int m);

// Computes the single temporary CUDA allocation used while profiling tactics.
// `packed_n` is the number of 16-bit elements that hold one packed weight row.
// The last buffer receives the activated rows of a staged SwiGLU and is empty without `swiglu`.
// Shared with partition-time memory estimation so the allocation formulas cannot drift.
std::optional<std::array<size_t, 8>> ComputeWeightOnlyGemmProfilerBufferSizes(
    size_t max_m, size_t packed_n, size_t k, int quant_bits,
    size_t group_size, size_t runner_workspace_bytes, size_t streaming_l2_bytes = 0, bool swiglu = false);

std::optional<size_t> ComputeWeightOnlyGemmProfilerScratchSize(
    size_t max_m, size_t packed_n, size_t k, int quant_bits,
    size_t group_size, size_t runner_workspace_bytes, size_t streaming_l2_bytes = 0, bool swiglu = false);

class WeightOnlyGroupwiseQuantGemmPluginProfiler
    : public GemmPluginProfiler<onnxruntime::llm::cutlass_extensions::CutlassGemmConfig, WeightOnlyGemmRunnerPtr,
                                GemmIdCore, GemmIdCoreHash> {
 public:
  using Config = onnxruntime::llm::cutlass_extensions::CutlassGemmConfig;

  std::optional<Config> getDeterministicConfig(int m) const;

  // Parses a comma-separated list of M buckets (e.g. "1,8,64,512") into a sorted, de-duplicated,
  // positive list (empty when the string is empty/blank). Used for the ep.cuda.fpa_intb_profile_m
  // session-config key and the ORT_FPA_INTB_PROFILE_M env var, both resolved by the kernel.
  static std::vector<int> ParseProfileMList(const std::string& value);

  // Returns the exact initial bucket set used by construction-time profiling.
  static std::vector<int> GetInitialProfileMBuckets(
      int min_m, int max_m, const std::vector<int>& profile_m_override);

  // Overrides the initial profile M-bucket set for this profiler instance (per session). An empty
  // list keeps the built-in default bucket set. Resolved by the kernel from session config / env.
  void setProfileMOverride(std::vector<int> ms) {
    mProfileMOverride = std::move(ms);
  }

  void setQuant(int bits, bool has_bias, bool has_zeros) {
    mQuantBits = bits;
    mHasBiases = has_bias;
    mHasZeros = has_zeros;
  }

  void setGroupSize(int groupSize) {
    mGroupSize = groupSize;
  }

  void setDecodeInterleave(int interleave) {
    mDecodeInterleave = interleave;
  }

  void setCudaKernelType(KernelType cudaKernelType, int arch) {
    mCudaKernelType = cudaKernelType;
    mArch = arch;
  }

  void setL2CacheBytes(size_t l2CacheBytes) {
    mL2CacheBytes = l2CacheBytes;
  }

  // Device that runs the profiled launches. The GEMV dispatcher keys its M = 8 tile windows on it, so the
  // profiler times the same tile that MatMulNBits launches.
  void setDeviceInfo(int sm, int smCount) {
    mDeviceSm = sm;
    mDeviceSmCount = smCount;
  }

  // Attaches the process-global persistent tactic cache. A nullptr keeps the
  // in-process-only behavior (no disk reads/writes). A non-null `session_profile_map` replaces the
  // process-global profile map so this profiler deduplicates shapes within its own session while
  // using `cache` for cross-session persistence (and re-tuning without mutating live sessions).
  void setPersistentCache(std::shared_ptr<onnxruntime::llm::gemm_cache::MatMulNBitsTacticCache> cache,
                          onnxruntime::llm::gemm_cache::CacheAccess access = {},
                          MNKProfileMapPtr session_profile_map = nullptr) {
    mCache = std::move(cache);
    mCacheAccess = access;
    if (session_profile_map != nullptr) {
      setSelectionTactics(session_profile_map);
    }
  }

  void setTuningResultsCache(std::shared_ptr<onnxruntime::llm::gemm_cache::MatMulNBitsTacticCache> cache) {
    mTuningResultsCache = std::move(cache);
  }

  // Paired-K fp16 int4 GEMV tactic for the M = 8 bucket (M = 5..8 at run time). Mode 1 adds it as an extra
  // candidate, so it is kept only where it beats the default GEMV and the CUTLASS kernels; mode 2 offers
  // only that tactic (testing and benchmarking); mode 0 disables it.
  void setPairedGemvMode(int mode) {
    mPairedGemvMode = mode;
  }

  void setTensorCoreGemv(bool enabled) { mTensorCoreGemv = enabled; }

  // MatMulNBits activation="swiglu". Tactics are timed as they run then: the GEMV with its fused epilogue, a CUTLASS
  // kernel followed by the staged activation. The paired-K GEMV has no such epilogue, so no paired-K mode applies.
  void setSwiGlu(bool enabled) { mSwiGlu = enabled; }
  // Times the tensor-core GEMV with the one-FMA dequantization that a node with short scales runs.
  void setShortScales(bool short_scales) { mShortScales = short_scales; }
  // Times the GEMV like the node launches it: overlapping the previous launch or not. The fastest GEMV tactic depends on
  // that, so the ID of the problem must tell the two apart (GemmIdCore::overlapped).
  void setProgrammaticLaunch(bool enabled) { mProgrammaticLaunch = enabled; }

  void setWaveAwareGemv(bool enabled) {
    mWaveAwareGemv = enabled;
  }

 protected:
  int pairedGemvMode() const { return mSwiGlu ? 0 : mPairedGemvMode; }

  bool canProfileInt4Decode(int m) const {
    return m == 1 && mDecodeInterleave == 4 && mQuantBits == INT4_BITS && mGroupSize == 32 &&
           !mHasBiases && !mHasZeros &&
           (mCudaKernelType == KernelType::FP16Int4Groupwise ||
            mCudaKernelType == KernelType::BF16Int4Groupwise);
  }

  size_t streamingL2Bytes(int m) const {
    return GetProfilerStreamingL2Bytes({mCudaKernelType, mGroupSize, /*sm80_layout=*/mDecodeInterleave == 4, mHasZeros,
                                        mHasBiases, mDeviceSm, mTensorCoreGemv, mL2CacheBytes},
                                       m);
  }

  // The BF16 / FP16 INT4 tensor-core GEMV (fpA_intB_gemv/int4_tc_gemv.cuh) also serves M = 16, the row count of a
  // 16-token speculative verify step, which the scalar GEMV does not support. n is the profiler's packed width (16-bit
  // elements of one packed weight row), so the output width is n * 16 / bits.
  bool canUseInt4TensorCoreGemv(int m, int n, int k) const {
    const int64_t out_n = static_cast<int64_t>(n) * (FP16_BITS / INT4_BITS);
    return m >= 2 && m <= 16 && mTensorCoreGemv && mQuantBits == INT4_BITS && mGroupSize == 32 && !mHasBiases &&
           !mHasZeros &&
           (mCudaKernelType == KernelType::BF16Int4Groupwise || mCudaKernelType == KernelType::FP16Int4Groupwise) &&
           mArch == 80 && mDeviceSm >= 90 && mDeviceSm < 100 && out_n % 16 == 0 && k >= 128 && k % 128 == 0;
  }

  void runTactic(int m, int n, int k, Config const& tactic,
                 char* workspace, cudaStream_t const& stream) override;

  size_t computeTmpSize(size_t maxM, size_t n, size_t k) override;

  void initTmpData(int m, int n, int k, char* workspace, size_t size, cudaStream_t stream) override;

  std::vector<Config> getTactics(int m, int n, int k) const override;

  bool checkTactic(int m, int n, int k, Config const& tactic) const override;

  float getSelectionTime(int m, int n, int k, Config const& tactic, float time) const override;

  std::vector<int> getProfileMBuckets(int minM, int maxM, bool hasWeightOnlyCudaKernel) const override;

  void loadPersistentCache(GemmIdCore const& gemmId, MProfileMap& map,
                           bool hasWeightOnlyCudaKernel) override;

  // Records buckets in `map` that are new or differ from the cache in memory (no disk write).
  void stagePersistentCache(GemmIdCore const& gemmId, MProfileMap const& map,
                            bool hasWeightOnlyCudaKernel) override;

 private:
  onnxruntime::llm::gemm_cache::MatMulNBitsKey makeCacheKey(GemmIdCore const& gemmId,
                                                            bool hasWeightOnlyCudaKernel) const;

  // Populates the in-memory cache with any buckets in `map` not already recorded (no disk write).
  // Returns true if at least one new bucket was staged.
  bool stageProfiledTactics(GemmIdCore const& gemmId, MProfileMap const& map,
                            bool hasWeightOnlyCudaKernel);

  bool mHasBiases = false;
  bool mHasZeros = false;
  int mQuantBits = 0;
  int mGroupSize = 0;
  KernelType mCudaKernelType = KernelType::FP16Int4Groupwise;
  int mArch = 0;
  int mDecodeInterleave = 0;
  size_t mL2CacheBytes = 0;
  int mDeviceSm = 0;
  int mDeviceSmCount = 0;
  std::atomic<size_t> mProfileWeightIndex{0};
  int mPairedGemvMode = 0;
  std::shared_ptr<onnxruntime::llm::gemm_cache::MatMulNBitsTacticCache> mCache;
  onnxruntime::llm::gemm_cache::CacheAccess mCacheAccess;
  std::shared_ptr<onnxruntime::llm::gemm_cache::MatMulNBitsTacticCache> mTuningResultsCache;
  bool mWaveAwareGemv = false;
  bool mTensorCoreGemv = true;
  bool mSwiGlu = false;
  bool mShortScales = false;
  bool mProgrammaticLaunch = true;
  std::vector<int> mProfileMOverride;
};

}  // namespace onnxruntime::llm::kernels::weight_only
