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
#if USE_FPA_INTB_GEMM
#include "contrib_ops/cuda/llm/fpA_intB_gemm_profiler.h"

#include <algorithm>
#include <set>
#include <string>
#include <vector>

#include "contrib_ops/cuda/llm/common/workspace.h"
#include "contrib_ops/cuda/math/swiglu_impl.h"
#include "core/common/safeint.h"
#include "core/common/parse_string.h"
#include "core/common/string_utils.h"

using namespace onnxruntime::llm::common;
using namespace onnxruntime::llm::kernels::cutlass_kernels;

namespace {
// Compares tactics by their persisted representation, which is exactly what a cache hit stores.
bool SameConfigColumns(const std::optional<onnxruntime::llm::cutlass_extensions::CutlassGemmConfig>& a,
                       const std::optional<onnxruntime::llm::cutlass_extensions::CutlassGemmConfig>& b) {
  std::vector<std::string> columns_a;
  std::vector<std::string> columns_b;
  onnxruntime::llm::gemm_cache::AppendConfigColumns(columns_a, a);
  onnxruntime::llm::gemm_cache::AppendConfigColumns(columns_b, b);
  return columns_a == columns_b;
}
}  // namespace

namespace onnxruntime::llm::kernels::weight_only {

size_t GetProfilerStreamingL2Bytes(const WeightStreamingTraits& traits, int m) {
  if (m < 1 || !traits.sm80_layout || traits.group_size != 32 || traits.has_zero_points || traits.has_bias) {
    return 0;
  }
  switch (traits.kernel_type) {
    case KernelType::FP16Int4Groupwise:
    case KernelType::BF16Int4Groupwise:
      return m == 1 ? traits.l2_cache_bytes : 0;
    case KernelType::BF16Int8Groupwise:
      // Rows and devices of the tensor-core INT8 GEMV.
      if (m <= 8 && traits.tensor_core_gemv && traits.device_sm >= 89) {
        return SafeInt<size_t>(traits.l2_cache_bytes) * 2;
      }
      return 0;
    default:
      return 0;
  }
}

std::optional<std::array<size_t, 8>> ComputeWeightOnlyGemmProfilerBufferSizes(
    size_t max_m, size_t packed_n, size_t k, int quant_bits,
    size_t group_size, size_t runner_workspace_bytes, size_t streaming_l2_bytes, bool swiglu) {
  if (max_m == 0 || packed_n == 0 || k == 0 ||
      (quant_bits != INT2_BITS && quant_bits != INT4_BITS && quant_bits != INT8_BITS) || group_size == 0) {
    return std::nullopt;
  }

  try {
    const SafeInt<size_t> original_n =
        SafeInt<size_t>(packed_n) * (FP16_BITS / quant_bits);
    constexpr size_t kElementBytes = sizeof(uint16_t);
    const SafeInt<size_t> weight_bytes = SafeInt<size_t>(k) * packed_n * kElementBytes;
    const SafeInt<size_t> scale_bytes = SafeInt<size_t>(k) * original_n * kElementBytes / group_size;
    const SafeInt<size_t> matrix_bytes = weight_bytes + scale_bytes;
    const size_t copies = streaming_l2_bytes != 0 && matrix_bytes <= streaming_l2_bytes
                              ? static_cast<size_t>(SafeInt<size_t>(streaming_l2_bytes) * 2 / matrix_bytes + 1)
                              : 1;
    const size_t output_bytes = static_cast<size_t>(SafeInt<size_t>(max_m) * original_n * kElementBytes);
    return std::array<size_t, 8>{
        static_cast<size_t>(SafeInt<size_t>(max_m) * k * kElementBytes),
        static_cast<size_t>(weight_bytes * copies),
        static_cast<size_t>(scale_bytes * copies),
        static_cast<size_t>(scale_bytes),
        static_cast<size_t>(original_n * kElementBytes),
        output_bytes,
        runner_workspace_bytes,
        swiglu ? output_bytes / 2 : 0};
  } catch (const OnnxRuntimeException&) {
    return std::nullopt;
  }
}

std::optional<size_t> ComputeWeightOnlyGemmProfilerScratchSize(
    size_t max_m, size_t packed_n, size_t k, int quant_bits,
    size_t group_size, size_t runner_workspace_bytes, size_t streaming_l2_bytes, bool swiglu) {
  const auto workspaces = ComputeWeightOnlyGemmProfilerBufferSizes(
      max_m, packed_n, k, quant_bits, group_size, runner_workspace_bytes, streaming_l2_bytes, swiglu);
  if (!workspaces) {
    return std::nullopt;
  }
  try {
    SafeInt<size_t> total = 0;
    for (const size_t workspace : *workspaces) {
      SafeInt<size_t> aligned_workspace = workspace;
      const size_t remainder = workspace % kCudaMemAlign;
      if (remainder != 0) {
        aligned_workspace += kCudaMemAlign - remainder;
      }
      total += aligned_workspace;
    }
    return static_cast<size_t>(total);
  } catch (const OnnxRuntimeException&) {
    return std::nullopt;
  }
}

void WeightOnlyGroupwiseQuantGemmPluginProfiler::runTactic(
    int m, int n, int k,
    WeightOnlyGroupwiseQuantGemmPluginProfiler::Config const& tactic, char* workspace, cudaStream_t const& stream) {
  int const originalN = n * (FP16_BITS / mQuantBits);
  const auto buffer_sizes = ComputeWeightOnlyGemmProfilerBufferSizes(
      m, n, k, mQuantBits, mGroupSize, 0, streamingL2Bytes(m), mSwiGlu);
  ORT_ENFORCE(buffer_sizes.has_value(), "Failed to compute fpA_intB tactic-profiler buffer sizes.");
  const auto& sizes = *buffer_sizes;
  half* actPtr = reinterpret_cast<half*>(workspace);
  void* weightPtr = nextWorkspacePtr(reinterpret_cast<int8_t*>(actPtr), sizes[0]);
  half* inputScalesPtr = reinterpret_cast<half*>(nextWorkspacePtr(reinterpret_cast<int8_t*>(weightPtr), sizes[1]));
  half* zerosPtr = reinterpret_cast<half*>(
      nextWorkspacePtr(reinterpret_cast<int8_t*>(inputScalesPtr), sizes[2]));
  half* biasesPtr = reinterpret_cast<half*>(
      nextWorkspacePtr(reinterpret_cast<int8_t*>(zerosPtr), sizes[3]));
  half* outputPtr = reinterpret_cast<half*>(nextWorkspacePtr(reinterpret_cast<int8_t*>(biasesPtr), sizes[4]));
  half* activatedPtr = reinterpret_cast<half*>(nextWorkspacePtr(reinterpret_cast<int8_t*>(outputPtr), sizes[5]));
  char* workspacePtr = reinterpret_cast<char*>(nextWorkspacePtr(reinterpret_cast<int8_t*>(activatedPtr), sizes[7]));

  if (streamingL2Bytes(m) != 0) {
    const size_t weight_bytes = static_cast<size_t>(k) * n * sizeof(half);
    const size_t scale_bytes = static_cast<size_t>(k) * originalN * sizeof(half) / mGroupSize;
    const size_t copies = sizes[1] / weight_bytes;
    const size_t index = mProfileWeightIndex.fetch_add(1, std::memory_order_relaxed) % copies;
    weightPtr = static_cast<char*>(weightPtr) + index * weight_bytes;
    inputScalesPtr = reinterpret_cast<half*>(reinterpret_cast<char*>(inputScalesPtr) + index * scale_bytes);
  }

  if (!mHasZeros) {
    zerosPtr = nullptr;
  }

  if (!mHasBiases) {
    biasesPtr = nullptr;
  }

  if (tactic.enableCudaKernel) {
    // run CUDA kernel
    void const* pre_quant_scale_ptr = nullptr;
    bool apply_alpha_in_advance = false;
    float alpha = 1.0f;
    onnxruntime::llm::kernels::fpA_intB_gemv::Params params(
        actPtr, pre_quant_scale_ptr, weightPtr,
        inputScalesPtr, zerosPtr,
        biasesPtr, outputPtr,
        alpha, m, originalN, k, mGroupSize, mCudaKernelType, apply_alpha_in_advance);
    params.decode_variant = tactic.cudaKernelVariant >= 2 ? tactic.cudaKernelVariant : 0;
    params.paired_k = tactic.cudaKernelVariant == 1;
    params.swiglu = mSwiGlu;
    params.wave_aware = mWaveAwareGemv;
    params.tensor_core = mTensorCoreGemv;
    params.short_scales = mShortScales;
    params.programmatic_launch = mProgrammaticLaunch;
    params.device_sm = mDeviceSm;
    params.device_sm_count = mDeviceSmCount;
    onnxruntime::llm::kernels::fpA_intB_gemv::kernel_launcher(mArch, params, stream);
  } else {
    // run CUTLASS kernel
    int const wsSize = static_cast<int>(mRunner->getWorkspaceSize(m, originalN, k));
    if (mQuantBits == INT8_BITS) {
      mRunner->gemm(actPtr, reinterpret_cast<int8_t*>(weightPtr), inputScalesPtr, zerosPtr, biasesPtr, outputPtr,
                    m, originalN, k, mGroupSize, tactic, workspacePtr, wsSize, stream);
    } else if (mQuantBits == INT2_BITS) {
      mRunner->gemm(actPtr, reinterpret_cast<cutlass::uint2b_t*>(weightPtr), inputScalesPtr, zerosPtr, biasesPtr,
                    outputPtr, m, originalN, k, mGroupSize, tactic, workspacePtr, wsSize, stream);
    } else {
      mRunner->gemm(actPtr, reinterpret_cast<cutlass::uint4b_t*>(weightPtr), inputScalesPtr, zerosPtr, biasesPtr,
                    outputPtr, m, originalN, k, mGroupSize, tactic, workspacePtr, wsSize, stream);
    }
    if (mSwiGlu) {
      const auto activate = [&](auto element) {
        using T = decltype(element);
        ORT_THROW_IF_ERROR(onnxruntime::contrib::cuda::LaunchSwiGLUBlock4<T>(
            stream, m, originalN, reinterpret_cast<const T*>(outputPtr), originalN, reinterpret_cast<T*>(activatedPtr),
            originalN / 2));
      };
      if (mCudaKernelType == KernelType::BF16Int4Groupwise) {
        activate(BFloat16{});
      } else {
        activate(MLFloat16{});
      }
    }
  }
}

size_t WeightOnlyGroupwiseQuantGemmPluginProfiler::computeTmpSize(size_t maxM, size_t n, size_t k) {
  maxM = std::max<size_t>(1, maxM);
  const int original_n = static_cast<int>(n * (FP16_BITS / mQuantBits));
  const auto scratch_size = ComputeWeightOnlyGemmProfilerScratchSize(
      maxM, n, k, mQuantBits, mGroupSize,
      mRunner->getWorkspaceSize(static_cast<int>(maxM), original_n, static_cast<int>(k)),
      streamingL2Bytes(static_cast<int>(maxM)), mSwiGlu);
  ORT_ENFORCE(scratch_size.has_value(), "Failed to compute fpA_intB tactic-profiler scratch size.");
  return *scratch_size;
}

void WeightOnlyGroupwiseQuantGemmPluginProfiler::initTmpData(
    int m, int /*n*/, int /*k*/, char* workspace, size_t size, cudaStream_t stream) {
  if (streamingL2Bytes(m) != 0) {
    CUDA_CALL_THROW(cudaMemsetAsync(workspace, 0, size, stream));
    mProfileWeightIndex.store(0, std::memory_order_relaxed);
  }
}

std::vector<WeightOnlyGroupwiseQuantGemmPluginProfiler::Config> WeightOnlyGroupwiseQuantGemmPluginProfiler::getTactics(
    int m, int n, int k) const {
  auto tactics = mRunner->getConfigs();
  if (canProfileInt4Decode(m)) {
    const auto default_gemv = std::find_if(tactics.begin(), tactics.end(), [](const auto& tactic) {
      return tactic.enableCudaKernel && tactic.cudaKernelVariant == 0;
    });
    if (default_gemv != tactics.end()) {
      const auto base = *default_gemv;
      const int original_n = SafeInt<int>(n) * (FP16_BITS / mQuantBits);
      for (int variant = 2; variant <= 7; ++variant) {
        if (fpA_intB_gemv::IsInt4DecodeGeometryLegal(variant, original_n, k, mDecodeInterleave)) {
          auto decode = base;
          decode.cudaKernelVariant = variant;
          tactics.push_back(decode);
        }
      }
    }
  }
  if (pairedGemvMode() != 0 && m >= 5 && m <= 8) {
    for (auto const& tactic : tactics) {
      if (tactic.enableCudaKernel) {
        auto paired = tactic;
        paired.cudaKernelVariant = 1;
        if (pairedGemvMode() == 2) {
          return {paired};
        }
        tactics.push_back(paired);
        break;
      }
    }
  }
  return tactics;
}

std::optional<WeightOnlyGroupwiseQuantGemmPluginProfiler::Config>
WeightOnlyGroupwiseQuantGemmPluginProfiler::getDeterministicConfig(int m) const {
  const auto configs = mRunner->getConfigs();
  if (m < 16) {
    for (const auto& config : configs) {
      if (config.enableCudaKernel) {
        return config;
      }
    }
  }
  for (const auto& config : configs) {
    if (!config.enableCudaKernel && config.split_k_style == cutlass_extensions::SplitKStyle::NO_SPLIT_K &&
        (mArch < 89 || config.stages != 2)) {
      return config;
    }
  }
  return std::nullopt;
}

bool WeightOnlyGroupwiseQuantGemmPluginProfiler::checkTactic(int m, int n, int k, Config const& tactic) const {
  // stop to profile Cuda kernel for m >= 16
  if (tactic.enableCudaKernel) {
    if (tactic.cudaKernelVariant >= 2) {
      return canProfileInt4Decode(m) &&
             fpA_intB_gemv::IsInt4DecodeGeometryLegal(tactic.cudaKernelVariant,
                                                      SafeInt<int>(n) * (FP16_BITS / mQuantBits), k, mDecodeInterleave);
    }
    const bool paired_bucket = m >= 5 && m <= 8;
    if (tactic.cudaKernelVariant == 1) {
      return pairedGemvMode() != 0 && paired_bucket;
    }
    return tactic.cudaKernelVariant == 0 && (m < 16 || canUseInt4TensorCoreGemv(m, n, k)) &&
           !(pairedGemvMode() == 2 && paired_bucket);
  }
  if (pairedGemvMode() == 2 && m >= 5 && m <= 8) {
    return false;
  }
  return true;
}

float GetWeightOnlyGemmSelectionTime(int m, size_t weight_bytes, size_t l2_cache_bytes,
                                     bool is_cuda_kernel, float time) {
  // The profiler replays one synthetic weight matrix back to back, so a matrix that fits in L2 is
  // timed L2-resident. In decode every weight matrix streams from DRAM once per step, where the CUDA
  // GEMV (a pure weight stream) keeps its measured speed but the CUTLASS kernels lose much of their
  // L2 advantage. A matrix larger than L2 is already timed from DRAM, so no bias is applied.
  constexpr float kCutlassPenaltyWhenGemvEligible = 1.1f;
  if (!is_cuda_kernel && m < 16 && weight_bytes <= l2_cache_bytes) {
    return time * kCutlassPenaltyWhenGemvEligible;
  }
  return time;
}

float WeightOnlyGroupwiseQuantGemmPluginProfiler::getSelectionTime(int m, int n, int k, Config const& tactic,
                                                                   float time) const {
  if (streamingL2Bytes(m) != 0) {
    return time;  // Already timed from DRAM.
  }
  // n counts the 16-bit elements of one packed weight row (see runTactic).
  const size_t weight_bytes = SafeInt<size_t>(n) * k * sizeof(half);
  // INT8 weights that do not rotate, for example those of group size 64: back-to-back replays keep a matrix slightly
  // above L2 mostly resident, which favors CUTLASS over the streaming GEMV.
  const size_t effective_l2 =
      (mTensorCoreGemv && mQuantBits == 8 && m <= 8 && mDeviceSm >= 89) ? (mL2CacheBytes * 2) : mL2CacheBytes;
  // M = 16 competes with the tensor-core GEMV when it applies, so it gets the same decode-streaming bias as M < 16.
  const int gemv_m = (m == 16 && canUseInt4TensorCoreGemv(m, n, k)) ? 15 : m;
  return GetWeightOnlyGemmSelectionTime(gemv_m, weight_bytes, effective_l2, tactic.enableCudaKernel, time);
}

std::vector<int> WeightOnlyGroupwiseQuantGemmPluginProfiler::ParseProfileMList(const std::string& value) {
  std::vector<int> result;
  if (value.empty()) {
    return result;
  }
  std::set<int> unique;
  for (const auto token : onnxruntime::utils::SplitString(value, ",", true)) {
    const std::string trimmed_token = onnxruntime::utils::TrimString(token);
    if (trimmed_token.empty()) {
      continue;
    }
    int m = 0;
    if (TryParseStringWithClassicLocale(trimmed_token, m) && m > 0) {
      unique.insert(m);
    }
  }
  result.assign(unique.begin(), unique.end());
  return result;
}

std::vector<int> WeightOnlyGroupwiseQuantGemmPluginProfiler::getProfileMBuckets(
    int minM, int maxM, bool /*hasWeightOnlyCudaKernel*/) const {
  return GetInitialProfileMBuckets(minM, maxM, mProfileMOverride);
}

std::vector<int> WeightOnlyGroupwiseQuantGemmPluginProfiler::GetInitialProfileMBuckets(
    int min_m, int max_m, const std::vector<int>& profile_m_override) {
  int const lo = std::max(1, min_m);
  int const hi = std::max(lo, max_m);

  std::set<int> buckets;

  if (!profile_m_override.empty()) {
    for (int m : profile_m_override) {
      buckets.insert(std::min(std::max(lo, m), hi));
    }
  } else {
    // Small default bucket set clamped to [lo, hi].
    static const int kDefault[] = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048};
    for (int m : kDefault) {
      if (m >= lo && m <= hi) {
        buckets.insert(m);
      }
    }
  }

  // Always include the decode bucket (M=1) and the top bucket so both extremes are tuned.
  buckets.insert(lo);
  buckets.insert(hi);

  return std::vector<int>(buckets.begin(), buckets.end());
}

onnxruntime::llm::gemm_cache::MatMulNBitsKey WeightOnlyGroupwiseQuantGemmPluginProfiler::makeCacheKey(
    GemmIdCore const& gemmId, bool hasWeightOnlyCudaKernel) const {
  onnxruntime::llm::gemm_cache::MatMulNBitsKey key;
  key.n_16b = gemmId.n;
  key.k = gemmId.k;
  key.activation_dtype = (gemmId.dtype == onnxruntime::llm::nvinfer::DataType::kBF16) ? "bfloat16" : "half";
  key.weight_type = (mQuantBits == INT8_BITS)   ? "uint8_t"
                    : (mQuantBits == INT2_BITS) ? "uint2b_t"
                                                : "uint4b_t";
  key.bits = mQuantBits;
  key.block_size = mGroupSize;
  key.has_zero_points = mHasZeros;
  key.zero_point_dtype = mHasZeros ? key.weight_type : "none";
  key.gemv_enabled = hasWeightOnlyCudaKernel;
  key.has_bias = mHasBiases;
  key.packing_sm = mArch;
  key.paired_gemv_mode = gemmId.tag;
  key.wave_aware_gemv = gemmId.wave_aware;
  key.tensor_core_gemv = gemmId.tensor_core;
  key.swiglu = gemmId.swiglu;
  key.short_scales = gemmId.short_scales;
  key.overlapped_gemv = gemmId.overlapped;
  return key;
}

void WeightOnlyGroupwiseQuantGemmPluginProfiler::loadPersistentCache(
    GemmIdCore const& gemmId, MProfileMap& map, bool hasWeightOnlyCudaKernel) {
  if (mCache == nullptr || !mCacheAccess.load) {
    return;
  }
  auto key = makeCacheKey(gemmId, hasWeightOnlyCudaKernel);
  auto buckets = mCache->GetAll(key);
  if (buckets.empty()) {
    return;
  }

  // Validate tactics loaded from disk against the tactics this runner can actually dispatch. A
  // parseable-but-incompatible cache row (e.g. hand-edited, or written by a build whose signature
  // happens to match but whose tactic set differs) would otherwise be handed straight to the kernel.
  // Rejected rows are dropped so the bucket is re-profiled (and the stale row overwritten on staging).
  // The CUDA-GEMV tactic is only dispatchable when this runner has a GEMV kernel, so it is rejected
  // otherwise, regardless of what the row's key claims.
  auto const valid_configs = getTactics(0, gemmId.n, gemmId.k);
  auto is_valid_cutlass = [&valid_configs](Config const& c) {
    for (auto const& v : valid_configs) {
      if (v.sm_version == c.sm_version && v.is_tma_warp_specialized == c.is_tma_warp_specialized &&
          v.tile_config_sm80 == c.tile_config_sm80 && v.tile_config_sm90 == c.tile_config_sm90 &&
          v.tile_config_sm100 == c.tile_config_sm100 && v.tile_config_sm120 == c.tile_config_sm120 &&
          v.split_k_style == c.split_k_style && v.split_k_factor == c.split_k_factor &&
          v.stages == c.stages && v.cluster_shape == c.cluster_shape &&
          v.mainloop_schedule == c.mainloop_schedule && v.epilogue_schedule == c.epilogue_schedule) {
        return true;
      }
    }
    return false;
  };

  size_t accepted = 0;
  for (auto const& [m, config] : buckets) {
    if (!config.has_value() || m <= 0 || m > getMaxProfileM() || map.count(m) != 0) {
      continue;
    }
    if (!checkTactic(m, gemmId.n, gemmId.k, *config)) {
      ORT_LLM_LOG_WARNING("Dropping unsupported cached fpA_intB tactic from the tactic cache; re-profiling.");
      continue;
    }
    if (config->enableCudaKernel && !hasWeightOnlyCudaKernel) {
      ORT_LLM_LOG_WARNING("Dropping cached fpA_intB CUDA-GEMV tactic: no GEMV kernel is available; re-profiling.");
      continue;
    }
    if (!config->enableCudaKernel && !is_valid_cutlass(*config)) {
      ORT_LLM_LOG_WARNING("Dropping incompatible cached fpA_intB tactic from the tactic cache; re-profiling.");
      continue;
    }
    if (!validatePersistentTactic(m, gemmId.n, gemmId.k, *config)) {
      continue;
    }
    // Do not clobber tactics already selected in-process this session.
    if (map.emplace(m, config).second) {
      markCacheBucketStaged(mCache.get(), gemmId, m);
    }
    ++accepted;
  }
  if (accepted != 0) {
    ORT_LLM_LOG_INFO("Loaded " + std::to_string(accepted) + " validated fpA_intB tactics from " + mCache->FilePath());
  }
}

bool WeightOnlyGroupwiseQuantGemmPluginProfiler::stageProfiledTactics(
    GemmIdCore const& gemmId, MProfileMap const& map, bool hasWeightOnlyCudaKernel) {
  if (mCache == nullptr && mTuningResultsCache == nullptr) {
    return false;
  }
  auto key = makeCacheKey(gemmId, hasWeightOnlyCudaKernel);
  bool added = false;
  for (auto const& [m, config] : map) {
    if (!config.has_value()) {
      continue;
    }
    if (mTuningResultsCache != nullptr &&
        markCacheBucketStaged(mTuningResultsCache.get(), gemmId, m)) {
      mTuningResultsCache->Put(key, m, config);
    }
    if (mCache == nullptr || !mCacheAccess.save) {
      continue;
    }
    if (!markCacheBucketStaged(mCache.get(), gemmId, m)) {
      continue;
    }
    // Skip buckets already recorded with the same tactic (cache hits). A row rejected on load is still
    // in the cache, so it must be overwritten by the freshly profiled tactic.
    auto const cached = mCache->Get(key, m);
    if (cached.has_value() && SameConfigColumns(*cached, config)) {
      continue;
    }
    mCache->Put(key, m, config);
    added = true;
  }
  return added;
}

void WeightOnlyGroupwiseQuantGemmPluginProfiler::stagePersistentCache(
    GemmIdCore const& gemmId, MProfileMap const& map, bool hasWeightOnlyCudaKernel) {
  // Construction and lazy/shared-hit paths stage only. The staged tactics are written to disk at
  // CUDA EP teardown (FlushMatMulNBitsTacticCaches in matmul_nbits.cc).
  stageProfiledTactics(gemmId, map, hasWeightOnlyCudaKernel);
}
}  // namespace onnxruntime::llm::kernels::weight_only
#endif
