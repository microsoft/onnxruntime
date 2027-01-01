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

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "contrib_ops/cuda/llm/nv_infer_datatype.h"
#include "core/common/common.h"
#include "core/framework/allocator.h"
#include "contrib_ops/cuda/llm/common/logger.h"
#include "core/providers/cuda/shared_inc/cuda_call.h"
#include "contrib_ops/cuda/llm/cutlass_extensions/gemm_configs.h"

namespace onnxruntime::llm::kernels::weight_only {

constexpr int kMaxProfileM = 8192;

constexpr int RoundUpProfileM(int value, int max_profile_m) {
  if (value <= 0 || max_profile_m <= 0) {
    return 0;
  }

  int rounded = 1;
  while (rounded < value && rounded < max_profile_m) {
    rounded *= 2;
  }
  return std::min(rounded, max_profile_m);
}

// Number of averaged launches for a tactic whose single warm launch took probe_ms, given the best
// average so far. Cheap tactics keep the full average. Expensive ones get a fixed time budget, and
// zero (skip) when they are already clearly slower than the best, since they cannot win.
inline int GetProfileTimedRuns(float probe_ms, float best_ms) {
  constexpr int kMaxRuns = 10;
  constexpr float kTimedBudgetMs = 20.0f;
  constexpr float kPruneRatio = 1.5f;
  if (probe_ms * kMaxRuns <= kTimedBudgetMs) {
    return kMaxRuns;
  }
  // best_ms can be FLT_MAX when no tactic has been profiled yet.
  if (probe_ms > kPruneRatio * static_cast<double>(best_ms)) {
    return 0;
  }
  return std::max(1, static_cast<int>(kTimedBudgetMs / probe_ms));
}

struct GemmDims {
  int64_t minM;
  int64_t maxM;
  int64_t n;
  int64_t k;

  GemmDims()
      : minM(-1), maxM(-1), n(-1), k(-1) {
  }

  GemmDims(int64_t minM_, int64_t maxM_, int64_t n_, int64_t k_)
      : minM(minM_), maxM(maxM_), n(n_), k(k_) {
  }

  [[nodiscard]] bool isInitialized() const {
    return minM >= 0 && maxM >= 0 && n >= 0 && k >= 0;
  }
};

// Unique ID of GEMM
// In our case GEMM is uniquely identified by N and K, plus the target SM architecture (so the
// SM80-compatibility and native SM90 kernels for the same shape do not share profiled configs).
// The quantization fields keep the process-global profile map aligned with the persistent cache key:
// kernels with different bits/group size/zero points/bias/GEMV support must not share tactics.
// device_name separates GPUs that share a packing SM (e.g. RTX 4090 and RTX 4060) so a tactic profiled
// on one device is never reused, or written to a disk cache, for another.
// device_id also isolates profiling state and allocator context on identical GPUs.
class GemmIdCore {
 public:
  int n;
  int k;
  nvinfer::DataType dtype;
  int sm;
  int quant_bits;
  int device_id;
  int group_size;
  bool has_zeros;
  bool gemv_enabled;
  bool has_bias;
  std::string device_name;
  // Distinguishes optional GEMV tactic sets and launch heuristics for the same shape.
  bool wave_aware = false;
  bool tensor_core = false;
  bool swiglu = false;        // MatMulNBits activation="swiglu"
  bool short_scales = false;  // fpA_intB_gemv::Params::short_scales
  bool overlapped = false;    // GEMV launches overlap the previous kernel
  int tag = 0;

  GemmIdCore(int n_, int k_, nvinfer::DataType const& dtype_, int sm_ = 0, int bits_ = 0, int group_size_ = 0,
             bool has_zeros_ = false, bool gemv_enabled_ = false, bool has_bias_ = false,
             std::string device_name_ = std::string(), bool wave_aware_ = false, int tag_ = 0, int device_id_ = 0)
      : n(n_),
        k(k_),
        dtype(dtype_),
        sm(sm_),
        quant_bits(bits_),
        device_id(device_id_),
        group_size(group_size_),
        has_zeros(has_zeros_),
        gemv_enabled(gemv_enabled_),
        has_bias(has_bias_),
        device_name(std::move(device_name_)),
        wave_aware(wave_aware_),
        tag(tag_) {
  }

  GemmIdCore()
      : n(-1), k(-1), dtype(nvinfer::DataType::kFLOAT),  // dtype does not matter here
        sm(0),
        quant_bits(0),
        device_id(0),
        group_size(0),
        has_zeros(false),
        gemv_enabled(false),
        has_bias(false) {
  }

  bool operator==(GemmIdCore const& id) const {
    return isEqual(id);
  }

  friend std::ostream& operator<<(std::ostream& out, GemmIdCore const& id) {
    out << "(N;K)=(" << id.n << ";" << id.k << "),";
    out << " type=" << static_cast<int>(id.dtype);
    out << " sm=" << id.sm;
    out << " bits=" << id.quant_bits << " group_size=" << id.group_size;
    out << " has_zeros=" << id.has_zeros << " gemv=" << id.gemv_enabled << " has_bias=" << id.has_bias;
    out << " device=" << id.device_name << " device_id=" << id.device_id;
    out << " tag=" << id.tag;
    out << " wave_aware=" << id.wave_aware << " tensor_core=" << id.tensor_core;
    out << " swiglu=" << id.swiglu;
    out << " short_scales=" << id.short_scales;
    out << " overlapped=" << id.overlapped;
    return out;
  }

 protected:
  bool isEqual(GemmIdCore const& id) const {
    return n == id.n && k == id.k && dtype == id.dtype && sm == id.sm && quant_bits == id.quant_bits &&
           group_size == id.group_size && has_zeros == id.has_zeros && gemv_enabled == id.gemv_enabled &&
           has_bias == id.has_bias && device_name == id.device_name && device_id == id.device_id && tag == id.tag &&
           wave_aware == id.wave_aware && tensor_core == id.tensor_core && swiglu == id.swiglu &&
           short_scales == id.short_scales && overlapped == id.overlapped;
  }
};

// Hash of GemmId
struct GemmIdCoreHash {
  std::size_t operator()(GemmIdCore const& id) const {
    auto h1 = std::hash<int>{}(id.n);
    auto h2 = std::hash<int>{}(id.k);
    auto h3 = std::hash<int>{}(static_cast<int>(id.dtype));
    auto h4 = std::hash<int>{}(id.sm);
    auto h5 = std::hash<int>{}((id.quant_bits << 16) ^ (id.group_size << 3) ^ (id.has_bias ? 4 : 0) ^
                               (id.has_zeros ? 2 : 0) ^ (id.gemv_enabled ? 1 : 0));
    auto h6 = std::hash<std::string>{}(id.device_name);
    auto h7 = std::hash<int>{}(id.tag);
    auto h8 = std::hash<bool>{}(id.wave_aware);
    auto h9 = std::hash<int>{}(id.device_id);
    return h1 ^ h2 ^ h3 ^ h4 ^ h5 ^ h6 ^ h7 ^ h8 ^ h9 ^ (std::hash<bool>{}(id.tensor_core) << 1) ^
           (std::hash<bool>{}(id.short_scales) << 2) ^ (std::hash<bool>{}(id.swiglu) << 3) ^
           (std::hash<bool>{}(id.overlapped) << 4);
  }
};

template <typename Config, typename RunnerPtr, typename GemmIdType, typename GemmIdHashType>
class GemmPluginProfiler {
 public:
  // Map for single GEMM for different Ms (GEMM dimension) to the best config for particular M
  using MProfileMap = std::unordered_map<int, std::optional<Config>>;
  using MProfileMapPtr = std::shared_ptr<MProfileMap>;

  // requires shared ownership to read from *this
  using reader_lock = std::shared_lock<std::shared_timed_mutex>;
  // requires exclusive ownership to write to *this
  using writer_lock = std::unique_lock<std::shared_timed_mutex>;

  // Struct of continuing map if GEMMs to the best profiles for different Ms
  struct MNKProfileMap {
    // Mutex guarding map
    std::shared_timed_mutex mutex;
    // Map from GEMM Id to profile for particular GEMM
    std::unordered_map<GemmIdType, MProfileMapPtr, GemmIdHashType> profileMap;

    bool existsMProfileMap(GemmIdType const& id) {
      auto const iter = profileMap.find(id);
      return iter != profileMap.end();
    }

    void createMProfileMap(GemmIdType const& id) {
      profileMap[id] = std::make_shared<MProfileMap>();
    }

    MProfileMapPtr getMProfileMap(GemmIdType const& id) {
      auto const iter = profileMap.find(id);
      if (iter == profileMap.end()) {
        ORT_THROW("Cannot find ID (", id, ") in the profile map. Abort.");
      }
      return iter->second;
    }

    std::mutex stagedMutex;
    std::unordered_map<const void*, std::unordered_map<GemmIdType, std::unordered_set<int>, GemmIdHashType>>
        stagedCacheBuckets;

    bool markCacheBucketStaged(const void* cache_id, GemmIdType const& id, int m) {
      if (cache_id == nullptr) {
        return true;
      }
      std::lock_guard<std::mutex> lock(stagedMutex);
      return stagedCacheBuckets[cache_id][id].insert(m).second;
    }
  };

  using MNKProfileMapPtr = std::shared_ptr<MNKProfileMap>;

  GemmPluginProfiler();

  virtual ~GemmPluginProfiler() = default;

  // void serialize(char*& buffer, GemmIdType const& gemmId) const;

  // void deserialize(char const*& data, GemmDims& dims, GemmIdType const& gemmId);
  // size_t getSerializationSize(GemmIdType const& gemmId) const;

  void profileTactics(RunnerPtr const& runner, nvinfer::DataType const& type, GemmDims const& dims,
                      GemmIdType const& gemmId, bool hasWeightOnlyCudaKernel = false);

  void setSelectionTactics(MNKProfileMapPtr const& map) {
    mMNKProfileMap = map;
    std::lock_guard<std::mutex> staged_lock(mStagedBucketsMutex);
    mStagedBuckets.clear();
    mStagedBucketCount.store(0, std::memory_order_release);
  }

  void setSkip(bool skip) {
    mSkip = mSkip || skip;
  }

  void setAllocator(onnxruntime::AllocatorPtr allocator) {
    mAllocator = std::move(allocator);
  }

  std::optional<Config> getBestConfig(int m, GemmIdType const& gemmId);

  // Like getBestConfig, but if the requested M bucket has not been profiled yet, profiles it
  // lazily (single bucket) and inserts it into the in-process map. This briefly blocks the caller
  // but guarantees a tuned tactic for any runtime M, which is what makes the reduced first-time M
  // sweep safe. A newly profiled bucket is staged into the persistent cache in memory only; it
  // reaches disk at CUDA EP teardown, never on the inference path. Must not be called while the
  // compute stream is being captured into a CUDA graph (the caller is responsible for using
  // getBestConfig instead during capture).
  std::optional<Config> getBestConfigOrProfile(int m, GemmIdType const& gemmId);

  virtual int getMaxProfileM() const;

  void setMaxProfileM(int max_m) {
    ORT_ENFORCE(max_m > 0, "The GEMM launch limit must be positive.");
    mMaxProfileM = std::min(max_m, kMaxProfileM);
  }

  // 0 disables. See kOrtSessionOptionsCudaFpAIntBLargeMReuseMinM.
  void setLargeMReuseMinM(int min_m) {
    mLargeMReuseMinM = std::max(0, min_m);
  }

 protected:
  // Large-M reuse: a runtime bucket above every profiled bucket reuses the tactic of the largest profiled bucket
  // when that bucket is >= mLargeMReuseMinM. The tactic is returned without being recorded, so it never enters the
  // persistent cache as a tuned row. Host-only, so it is safe during CUDA graph capture. Caller holds the map lock.
  std::optional<Config> findLargeMReuseConfig(MProfileMap const& profileMap, int target) const {
    if (mLargeMReuseMinM <= 0 || !mDims.isInitialized()) {
      return std::nullopt;
    }
    int largest_m = 0;
    std::optional<Config> const* largest_config = nullptr;
    for (auto const& [bucket_m, config] : profileMap) {
      if (bucket_m > largest_m && config.has_value()) {
        largest_m = bucket_m;
        largest_config = &config;
      }
    }
    if (largest_config != nullptr && largest_m >= mLargeMReuseMinM && largest_m < target &&
        checkTactic(target, static_cast<int>(mDims.n), static_cast<int>(mDims.k), **largest_config)) {
      return *largest_config;
    }
    return std::nullopt;
  }

  // An untimed launch checks the runner's problem-specific constraints and compiled kernel support.
  // This is used only during construction, before a disk tactic can enter the shared profile map.
  virtual bool validatePersistentTactic(int m, int n, int k, Config const& tactic) {
    onnxruntime::IAllocatorUniquePtr<char> workspace{nullptr};
    struct Stream {
      cudaStream_t value = nullptr;
      ~Stream() {
        if (value != nullptr) {
          cudaStreamSynchronize(value);
          cudaStreamDestroy(value);
        }
      }
    } stream;
    try {
      const size_t bytes = computeTmpSize(m, n, k);
      workspace = onnxruntime::IAllocator::MakeUniquePtr<char>(mAllocator, bytes, true);
      CUDA_CALL_THROW(cudaStreamCreate(&stream.value));
      CUDA_CALL_THROW(cudaMemsetAsync(workspace.get(), 0, bytes, stream.value));
      initTmpData(m, n, k, workspace.get(), bytes, stream.value);
      runTactic(m, n, k, tactic, workspace.get(), stream.value);
      CUDA_CALL_THROW(cudaStreamSynchronize(stream.value));
      return true;
    } catch (const std::exception& e) {
      cudaGetLastError();
      ORT_LLM_LOG_WARNING(std::string("Rejecting cached GEMM tactic: ") + e.what());
      return false;
    }
  }

  virtual void runTactic(int m, int n, int k, Config const& tactic, char* workspace, cudaStream_t const& stream) = 0;

  virtual size_t computeTmpSize(size_t maxM, size_t n, size_t k) = 0;

  virtual bool checkTactic(int /*m*/, int /*n*/, int /*k*/, Config const& /*tactic*/) const {
    return true;
  }

  // Maps a measured tactic time to the value compared when choosing the best tactic. Subclasses
  // can bias the choice toward tactics the synthetic profiling setup is known to under-rate.
  virtual float getSelectionTime(int /*m*/, int /*n*/, int /*k*/, Config const& /*tactic*/, float time) const {
    return time;
  }

  virtual std::vector<Config> getTactics(int m, int n, int k) const = 0;

  virtual void initTmpData(int m, int n, int k, char* workspace, size_t size, cudaStream_t stream);

  // Returns the ordered set of M buckets to profile during the initial sweep, given the
  // (rounded) profile range [minM, maxM]. The default reproduces the historical dense sweep.
  // Subclasses may override to profile a smaller, configurable bucket set.
  virtual std::vector<int> getProfileMBuckets(int minM, int maxM, bool hasWeightOnlyCudaKernel) const;

  // Optional persistent (disk) tactic cache hooks. Default implementations are no-ops, which
  // preserves the in-process-only behavior. Subclasses may override them to load matching
  // tactics before the M sweep (populating `map` so profiling is skipped) and to stage profiled
  // tactics in memory. Both are invoked while holding the profile-map writer lock. Staged tactics
  // reach disk only when the session closes (CUDA EP teardown), never during session creation or
  // inference.
  virtual void loadPersistentCache(GemmIdType const& /*gemmId*/, MProfileMap& /*map*/,
                                   bool /*hasWeightOnlyCudaKernel*/) {}

  virtual void stagePersistentCache(GemmIdType const& /*gemmId*/, MProfileMap const& /*map*/,
                                    bool /*hasWeightOnlyCudaKernel*/) {}

  virtual bool hasRunnerContext() const {
    return mRunner != nullptr;
  }

  bool markCacheBucketStaged(const void* cache_id, GemmIdType const& gemmId, int m) {
    return mMNKProfileMap == nullptr || mMNKProfileMap->markCacheBucketStaged(cache_id, gemmId, m);
  }

 private:
  void stageNewPersistentBuckets(GemmIdType const& gemmId, MProfileMap const& map) {
    // Profile maps only grow. A shared-map addition is staged once per attached profiler,
    // including exact and rounded hits discovered by a different session. Only newly
    // selected buckets are published so previously staged buckets cannot overwrite later
    // retuned choices in a shared persistent cache.
    if (mStagedBucketCount.load(std::memory_order_acquire) == map.size()) {
      return;
    }
    std::lock_guard<std::mutex> staged_lock(mStagedBucketsMutex);
    auto& staged = mStagedBuckets[gemmId];
    MProfileMap new_buckets;
    for (auto const& [m, config] : map) {
      if (staged.insert(m).second) {
        new_buckets.emplace(m, config);
      }
    }
    if (!new_buckets.empty()) {
      stagePersistentCache(gemmId, new_buckets, mHasWeightOnlyCudaKernel);
    }
    if (mStagedBuckets.size() == 1) {
      mStagedBucketCount.store(staged.size(), std::memory_order_release);
    }
  }

  std::atomic<size_t> mStagedBucketCount{0};
  std::mutex mStagedBucketsMutex;
  std::unordered_map<GemmIdType, std::unordered_set<int>, GemmIdHashType> mStagedBuckets;

  std::optional<Config> profileTacticsForProblem(int m, int n, int k, std::vector<Config> const& tactics,
                                                 char* workspace, cudaStream_t stream);

  float profileTacticForProblem(int m, int n, int k, Config const& tactic, char* workspace, cudaStream_t stream,
                                float best_time);

 protected:
  RunnerPtr mRunner{nullptr};

  nvinfer::DataType mType{};

 private:
  MNKProfileMapPtr mMNKProfileMap{};

  GemmDims mDims{};

  bool mSkip{false};

  int mMaxProfileM{kMaxProfileM};

  int mLargeMReuseMinM{0};

  // Remembered from the initial profileTactics call so lazy single-bucket profiling can
  // reproduce the same tactic candidate set and cache key.
  bool mHasWeightOnlyCudaKernel{false};

  onnxruntime::AllocatorPtr mAllocator;
};

template <typename GemmPluginProfilerType>
class GemmPluginProfilerManager {
 public:
  using MNKProfileMap = typename GemmPluginProfilerType::MNKProfileMap;
  using MNKProfileMapPtr = typename GemmPluginProfilerType::MNKProfileMapPtr;
  using GemmPluginProfilerPtr = std::shared_ptr<GemmPluginProfilerType>;

  GemmPluginProfilerManager() {
    mMNKProfileMap = std::make_shared<MNKProfileMap>();
  }

  GemmPluginProfilerPtr createGemmPluginProfiler(bool inference, bool skip = false) {
    auto profiler = std::make_shared<GemmPluginProfilerType>();
    profiler->setSkip(skip);
    // If the profiler is created during the engine build,
    // mMNKProfileMap is shared between different profilers to minimize the time spent on the profiling
    // and do not repeat profiling for the GEMMs of the same shape.
    if (!inference) {
      profiler->setSelectionTactics(mMNKProfileMap);
    }
    return profiler;
  }

  // Returns a profile map private to `session_key` (any address that is stable while the session lives).
  // Profilers of the same session share one map, so identical shapes are profiled once per session,
  // but the map is never shared with the process-global one or with other sessions. The map is dropped
  // when the last profiler holding it goes away, so a later session reusing the key starts empty.
  MNKProfileMapPtr getSessionProfileMap(const void* session_key) {
    std::lock_guard<std::mutex> lock(mSessionMapsMutex);
    for (auto it = mSessionMaps.begin(); it != mSessionMaps.end();) {
      it = it->second.expired() ? mSessionMaps.erase(it) : std::next(it);
    }
    auto& weak_map = mSessionMaps[session_key];
    auto map = weak_map.lock();
    if (map == nullptr) {
      map = std::make_shared<MNKProfileMap>();
      weak_map = map;
    }
    return map;
  }

 private:
  MNKProfileMapPtr mMNKProfileMap{};
  std::mutex mSessionMapsMutex;
  std::unordered_map<const void*, std::weak_ptr<MNKProfileMap>> mSessionMaps;
};

}  // namespace onnxruntime::llm::kernels::weight_only

namespace onnxruntime::llm::kernels::weight_only {

template <typename Config, typename RunnerPtr, typename GemmIdType, typename GemmIdHashType>
GemmPluginProfiler<Config, RunnerPtr, GemmIdType, GemmIdHashType>::GemmPluginProfiler() {
  mMNKProfileMap = std::make_shared<MNKProfileMap>();
}

template <typename Config, typename RunnerPtr, typename GemmIdType, typename GemmIdHashType>
int GemmPluginProfiler<Config, RunnerPtr, GemmIdType, GemmIdHashType>::getMaxProfileM() const {
  return mMaxProfileM;
}

template <typename Config, typename RunnerPtr, typename GemmIdType, typename GemmIdHashType>
void GemmPluginProfiler<Config, RunnerPtr, GemmIdType, GemmIdHashType>::initTmpData(
    int /*m*/, int /*n*/, int /*k*/, char* /*workspace*/, size_t /*size*/, cudaStream_t /*stream*/) {
  /* Do nothing */
}

template <typename Config, typename RunnerPtr, typename GemmIdType, typename GemmIdHashType>
void GemmPluginProfiler<Config, RunnerPtr, GemmIdType, GemmIdHashType>::profileTactics(
    RunnerPtr const& runner, nvinfer::DataType const& type, GemmDims const& dims, GemmIdType const& gemmId,
    bool hasWeightOnlyCudaKernel) {
  ORT_LLM_LOG_ENTRY();
  writer_lock lock(mMNKProfileMap->mutex);

  if (!dims.isInitialized()) {
    return;
  }

  mRunner = runner;
  mType = type;
  mDims = dims;
  mHasWeightOnlyCudaKernel = hasWeightOnlyCudaKernel;

  const int max_profile_m = getMaxProfileM();
  const int maxM = dims.maxM <= 1
                       ? 1
                   : dims.maxM >= max_profile_m
                       ? max_profile_m
                       : RoundUpProfileM(static_cast<int>(dims.maxM), max_profile_m);

  size_t workspace_bytes = 0;
  for (int profile_m : getProfileMBuckets(static_cast<int>(dims.minM), maxM, hasWeightOnlyCudaKernel)) {
    workspace_bytes = std::max(workspace_bytes, computeTmpSize(profile_m, dims.n, dims.k));
  }

  if (!mMNKProfileMap->existsMProfileMap(gemmId)) {
    // Create map for GEMM ID
    mMNKProfileMap->createMProfileMap(gemmId);
  }

  if (mSkip) {
    return;
  }

  auto mProfileMap = mMNKProfileMap->getMProfileMap(gemmId);
  bool isAllocated{false};
  onnxruntime::IAllocatorUniquePtr<char> workspace_tmp{nullptr};
  cudaStream_t stream;

  // Populate from the persistent cache (if any) so already-tuned M buckets are skipped below.
  loadPersistentCache(gemmId, *mProfileMap, hasWeightOnlyCudaKernel);

  auto profileTactics = [&](int m, int n, int k) {
    if (mProfileMap->count(m) == 0) {
      if (!isAllocated) {
        workspace_tmp = onnxruntime::IAllocator::MakeUniquePtr<char>(mAllocator, workspace_bytes, true);
#if ORT_LLM_VERBOSE
        AllocatorStats stats;
        this->mAllocator->GetStats(&stats);
        std::cout << "Allocator state after " << workspace_bytes << " bytes gemm profiler workspace:" << std::endl
                  << stats.DebugString() << std::endl;
#endif
        isAllocated = true;
      }

      initTmpData(m, n, k, workspace_tmp.get(), workspace_bytes, stream);

      auto tactics = this->getTactics(m, n, k);
      // Profile different tactics for particular m and insert best config to the map
      mProfileMap->insert({m, this->profileTacticsForProblem(m, n, k, tactics, workspace_tmp.get(), stream)});
    }
  };

  CUDA_CALL_THROW(cudaStreamCreate(&stream));

  // Profile the (possibly reduced) set of M buckets. Any unprofiled runtime M is handled
  // later by lazy single-bucket profiling in getBestConfigOrProfile.
  for (int m : getProfileMBuckets(static_cast<int>(dims.minM), maxM, hasWeightOnlyCudaKernel)) {
    profileTactics(m, static_cast<int>(dims.n), static_cast<int>(dims.k));
  }

  if (isAllocated) {
    // Free tmp data
    workspace_tmp.reset();
  }
  CUDA_CALL_THROW(cudaStreamDestroy(stream));

  // Stage only. EP teardown batches disk writes without holding the profile-map lock.
  stageNewPersistentBuckets(gemmId, *mProfileMap);
}

template <typename Config, typename RunnerPtr, typename GemmIdType, typename GemmIdHashType>
std::optional<Config> GemmPluginProfiler<Config, RunnerPtr, GemmIdType, GemmIdHashType>::getBestConfig(
    int m, GemmIdType const& gemmId) {
  ORT_LLM_LOG_ENTRY();
  reader_lock lock(mMNKProfileMap->mutex);

  if (mSkip) {
    ORT_LLM_LOG_DEBUG("Skip is set, no best config is set for this instance");
    return std::nullopt;
  }

  int const mRounded = RoundUpProfileM(std::max(1, m), getMaxProfileM());
  fflush(stdout);

  // Capture-time hits may observe buckets added by another session after construction.
  // Staging touches only host memory, never CUDA APIs or the filesystem.
  stageNewPersistentBuckets(gemmId, *mMNKProfileMap->getMProfileMap(gemmId));

  if (mMNKProfileMap->getMProfileMap(gemmId)->count(m) > 0) {
    return mMNKProfileMap->getMProfileMap(gemmId)->at(m);
  } else if (mMNKProfileMap->getMProfileMap(gemmId)->count(mRounded) > 0) {
    return mMNKProfileMap->getMProfileMap(gemmId)->at(mRounded);
  } else if (auto reused = findLargeMReuseConfig(*mMNKProfileMap->getMProfileMap(gemmId), mRounded)) {
    // Same reuse as getBestConfigOrProfile, so a capture after a warmup that reused a tactic finds it too.
    return reused;
  } else {
    std::ostringstream msg;
    msg << "Cannot find best tactic for m=" << m << " and GEMM ID " << gemmId;
    ORT_LLM_LOG_WARNING(msg.str());
    return std::nullopt;
  }
}

template <typename Config, typename RunnerPtr, typename GemmIdType, typename GemmIdHashType>
std::vector<int> GemmPluginProfiler<Config, RunnerPtr, GemmIdType, GemmIdHashType>::getProfileMBuckets(
    int minM, int maxM, bool hasWeightOnlyCudaKernel) const {
  // Default: reproduce the historical dense sweep so any other users of this template keep
  // their behavior. Subclasses may override this to profile a smaller bucket set.
  std::vector<int> buckets;
  if (hasWeightOnlyCudaKernel) {
    for (int m = std::max(1, minM); m < std::min(16, maxM); m += 1) {
      buckets.push_back(m);
    }
    for (int m = 16; m < maxM; m *= 2) {
      buckets.push_back(m);
    }
  } else {
    for (int m = std::max(1, RoundUpProfileM(minM, getMaxProfileM())); m < maxM; m *= 2) {
      buckets.push_back(m);
    }
  }
  buckets.push_back(maxM);
  return buckets;
}

template <typename Config, typename RunnerPtr, typename GemmIdType, typename GemmIdHashType>
std::optional<Config> GemmPluginProfiler<Config, RunnerPtr, GemmIdType, GemmIdHashType>::getBestConfigOrProfile(
    int m, GemmIdType const& gemmId) {
  if (mSkip) {
    return std::nullopt;
  }

  int const target = RoundUpProfileM(std::max(1, m), getMaxProfileM());

  // Fast path: an already-profiled (exact or rounded) bucket under a shared read lock.
  {
    reader_lock lock(mMNKProfileMap->mutex);
    if (mMNKProfileMap->existsMProfileMap(gemmId)) {
      auto mProfileMap = mMNKProfileMap->getMProfileMap(gemmId);
      stageNewPersistentBuckets(gemmId, *mProfileMap);
      if (mProfileMap->count(m) > 0) {
        return mProfileMap->at(m);
      }
      if (mProfileMap->count(target) > 0) {
        return mProfileMap->at(target);
      }
      if (auto reused = findLargeMReuseConfig(*mProfileMap, target)) {
        return reused;
      }
    }
  }

  // We can only profile lazily if the profiling context from construction is available.
  if (!hasRunnerContext() || mAllocator == nullptr || !mDims.isInitialized()) {
    ORT_LLM_LOG_WARNING("Cannot lazily profile an unprofiled M bucket: profiler context is unavailable.");
    return std::nullopt;
  }

  int const n = static_cast<int>(mDims.n);
  int const k = static_cast<int>(mDims.k);
  size_t const workspace_bytes = computeTmpSize(target, n, k);

  cudaStream_t stream;
  CUDA_CALL_THROW(cudaStreamCreate(&stream));
  auto workspace_tmp = onnxruntime::IAllocator::MakeUniquePtr<char>(mAllocator, workspace_bytes, true);
  initTmpData(target, n, k, workspace_tmp.get(), workspace_bytes, stream);

  auto tactics = this->getTactics(target, n, k);
  auto best = this->profileTacticsForProblem(target, n, k, tactics, workspace_tmp.get(), stream);

  workspace_tmp.reset();
  CUDA_CALL_THROW(cudaStreamDestroy(stream));

  writer_lock lock(mMNKProfileMap->mutex);
  if (!mMNKProfileMap->existsMProfileMap(gemmId)) {
    mMNKProfileMap->createMProfileMap(gemmId);
  }
  auto mProfileMap = mMNKProfileMap->getMProfileMap(gemmId);

  stageNewPersistentBuckets(gemmId, *mProfileMap);
  if (mProfileMap->count(m) > 0) {
    return mProfileMap->at(m);
  }
  if (mProfileMap->count(target) > 0) {
    return mProfileMap->at(target);
  }

  mProfileMap->insert({target, best});

  // In-memory staging only; the disk write happens at CUDA EP teardown, off the inference path.
  stageNewPersistentBuckets(gemmId, *mProfileMap);
  return best;
}

template <typename Config, typename RunnerPtr, typename GemmIdType, typename GemmIdHashType>
std::optional<Config> GemmPluginProfiler<Config, RunnerPtr, GemmIdType, GemmIdHashType>::profileTacticsForProblem(
    int m, int n, int k, std::vector<Config> const& tactics, char* workspace, cudaStream_t stream) {
  ORT_LLM_LOG_ENTRY();

  float bestTime = std::numeric_limits<float>::max();
  Config bestConfig;
  bool foundOne = false;

#if ORT_LLM_VERBOSE > 1
  std::cout << "Total configs to profile:" << tactics.size() << std::endl;
#endif

  // Iterate over all tactics for given M, N and K
  for (size_t ii = 0; ii < tactics.size(); ++ii) {
    Config const& candidateConfig = tactics[ii];
    float time = std::numeric_limits<float>::max();
    try {
      if (!checkTactic(m, n, k, candidateConfig)) {
        continue;
      }
      // Profile particular tactic for given M, N and K
      time = getSelectionTime(m, n, k, candidateConfig,
                              profileTacticForProblem(m, n, k, candidateConfig, workspace, stream, bestTime));

#if ORT_LLM_VERBOSE > 1
      if constexpr (std::is_same_v<Config, onnxruntime::llm::cutlass_extensions::CutlassGemmConfig>) {
        std::cout << "Time=" << time << " for config: " << candidateConfig.toString() << std::endl;
      }
#endif

      foundOne = true;
    } catch (std::exception const& e) {
      std::ostringstream msg;
      msg << "Cannot profile configuration " << ii;
      if constexpr (std::is_same_v<Config, onnxruntime::llm::cutlass_extensions::CutlassGemmConfig>) {
        msg << ": " << candidateConfig.toString();
      }
      msg << "\n (for"
          << " m=" << m << ", n=" << n << ", k=" << k << ")"
          << ", reason: \"" << e.what() << "\". Skipped";
      ORT_LLM_LOG_DEBUG(msg.str());
      cudaGetLastError();  // Reset the last cudaError to cudaSuccess.
      continue;
    }

    // Choose the fastest tactic
    if (time < bestTime) {
      bestConfig = candidateConfig;
      bestTime = time;
    }
  }

  if (!foundOne) {
    std::ostringstream msg;
    msg << "Have not found any valid GEMM config for shape ("
        << "m=" << m << ", n=" << n << ", k=" << k << "). Will try to use default or fail at runtime";
    ORT_LLM_LOG_WARNING(msg.str());
    return std::nullopt;
  }

#if ORT_LLM_VERBOSE > 1
  std::cout << "Best config:" << bestConfig.toString() << std::endl;
#endif

  return {bestConfig};
}

template <typename Config, typename RunnerPtr, typename GemmIdType, typename GemmIdHashType>
float GemmPluginProfiler<Config, RunnerPtr, GemmIdType, GemmIdHashType>::profileTacticForProblem(
    int m, int n, int k, Config const& tactic, char* workspace, cudaStream_t stream, float best_time) {
  // The untimed launch absorbs first-launch costs such as lazy module loading.
  runTactic(m, n, k, tactic, workspace, stream);

  struct Events {
    cudaEvent_t start{};
    cudaEvent_t stop{};
    ~Events() {
      if (start != nullptr) cudaEventDestroy(start);
      if (stop != nullptr) cudaEventDestroy(stop);
    }
  } events;
  CUDA_CALL_THROW(cudaEventCreate(&events.start));
  CUDA_CALL_THROW(cudaEventCreate(&events.stop));

  auto time_runs = [&](int runs) {
    CUDA_CALL_THROW(cudaEventRecord(events.start, stream));
    for (int i = 0; i < runs; ++i) {
      runTactic(m, n, k, tactic, workspace, stream);
    }
    CUDA_CALL_THROW(cudaEventRecord(events.stop, stream));
    CUDA_CALL_THROW(cudaEventSynchronize(events.stop));
    float elapsed = 0.0f;
    CUDA_CALL_THROW(cudaEventElapsedTime(&elapsed, events.start, events.stop));
    return elapsed / runs;
  };

  const float probe = time_runs(1);
  const int runs = GetProfileTimedRuns(probe, best_time);
  return runs == 0 ? probe : time_runs(runs);
}

}  // namespace onnxruntime::llm::kernels::weight_only
