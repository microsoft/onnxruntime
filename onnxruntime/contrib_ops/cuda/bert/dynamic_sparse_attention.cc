// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/bert/dynamic_sparse_attention.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include "contrib_ops/cuda/bert/dynamic_sparse_attention_impl.h"
#include "core/common/safeint.h"
#include "core/framework/kv_cache_format.h"
#include "core/platform/env_var_utils.h"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_type_conversion.h"
#include "core/providers/cuda/decode_active_rows.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

using namespace onnxruntime::cuda;

#if defined(USE_FP8_KV_CACHE) && !defined(DISABLE_FLOAT8_TYPES) && defined(USE_INT4_KV_CACHE)
#define DSA_DYNAMIC_CACHE_TYPES , Float8E4M3FN, uint8_t
#define DSA_DYNAMIC_SCALE_TYPES , MLFloat16, uint8_t, Float8E4M3FN
#elif defined(USE_INT4_KV_CACHE)
#define DSA_DYNAMIC_CACHE_TYPES , uint8_t
#define DSA_DYNAMIC_SCALE_TYPES , MLFloat16, uint8_t
#elif defined(USE_FP8_KV_CACHE) && !defined(DISABLE_FLOAT8_TYPES)
#define DSA_DYNAMIC_CACHE_TYPES , Float8E4M3FN
#define DSA_DYNAMIC_SCALE_TYPES , MLFloat16, Float8E4M3FN
#else
#define DSA_DYNAMIC_CACHE_TYPES
#define DSA_DYNAMIC_SCALE_TYPES
#endif

#define REGISTER_KERNEL_TYPED(T, ...)                                                                  \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                                                       \
      DynamicSparseAttention,                                                                          \
      kMSDomain,                                                                                       \
      1,                                                                                               \
      T,                                                                                               \
      kCudaExecutionProvider,                                                                          \
      (*KernelDefBuilder::Create())                                                                    \
          .TypeConstraint("T", DataTypeImpl::GetTensorType<T>())                                       \
          .TypeConstraint("TRotary", BuildKernelDefConstraints<T, float>())                            \
          .TypeConstraint("TNorm", BuildKernelDefConstraints<T, float>())                              \
          .TypeConstraint("TQuery", BuildKernelDefConstraints<T, MLFloat16>())                         \
          .TypeConstraint("TValue", BuildKernelDefConstraints<T, MLFloat16>())                         \
          .TypeConstraint("TCacheK", BuildKernelDefConstraints<__VA_ARGS__ DSA_DYNAMIC_CACHE_TYPES>()) \
          .TypeConstraint("TCacheV", BuildKernelDefConstraints<__VA_ARGS__ DSA_DYNAMIC_CACHE_TYPES>()) \
          .TypeConstraint("SK", BuildKernelDefConstraints<float DSA_DYNAMIC_SCALE_TYPES>())            \
          .TypeConstraint("SV", BuildKernelDefConstraints<float DSA_DYNAMIC_SCALE_TYPES>())            \
          .TypeConstraint("M", DataTypeImpl::GetTensorType<int32_t>())                                 \
          .MayInplace(3, 1)                                                                            \
          .MayInplace(4, 2)                                                                            \
          .MayInplace(18, 4)                                                                           \
          .MayInplace(19, 5)                                                                           \
          .InputMemoryType(OrtMemTypeCPUInput, 10),                                                    \
      DynamicSparseAttention<T>);

REGISTER_KERNEL_TYPED(float, float, MLFloat16, int8_t)
REGISTER_KERNEL_TYPED(MLFloat16, MLFloat16, int8_t)
REGISTER_KERNEL_TYPED(BFloat16, BFloat16, MLFloat16, int8_t)

#undef REGISTER_KERNEL_TYPED
#undef DSA_DYNAMIC_CACHE_TYPES
#undef DSA_DYNAMIC_SCALE_TYPES

namespace {

// Enables synchronous device metadata checks for diagnosing malformed standalone inputs.
constexpr const char* kStrictValidation = "ORT_DYNAMIC_SPARSE_ATTENTION_STRICT_VALIDATION";

DynamicSparseAttentionMode ParseAttentionMode(const std::string& value) {
  ORT_ENFORCE(value == "selected_only" || value == "local_plus_selected",
              "DynamicSparseAttention: attention_mode must be selected_only or local_plus_selected.");
  return value == "selected_only" ? DynamicSparseAttentionMode::kSelectedOnly
                                  : DynamicSparseAttentionMode::kLocalPlusSelected;
}

DynamicSparseAttentionKvSource ParseKvSource(const std::string& value) {
  ORT_ENFORCE(value == "main" || value == "auxiliary",
              "DynamicSparseAttention: selected_kv_source must be main or auxiliary.");
  return value == "main" ? DynamicSparseAttentionKvSource::kMain
                         : DynamicSparseAttentionKvSource::kAuxiliary;
}

bool ParseBoolAttribute(const OpKernelInfo& info, const char* name, int64_t default_value) {
  const int64_t value = info.GetAttrOrDefault<int64_t>(name, default_value);
  ORT_ENFORCE(value == 0 || value == 1, "DynamicSparseAttention: ", name, " must be 0 or 1.");
  return value != 0;
}

}  // namespace

struct DsaKvHotCacheSlot {
  int device_id = -1;
  int allocated_blocks = 0;
  int allocated_slots = 0;
  size_t allocated_kv_bytes = 0;
  const void* bound_present_key = nullptr;
  const void* bound_present_value = nullptr;
  void* hot_key_buf = nullptr;
  void* hot_val_buf = nullptr;
  int32_t* meta_buf = nullptr;
  DsaKvHotCacheMap map{};
  cudaStream_t last_stream = nullptr;
  bool has_last_stream = false;
  cudaStream_t captured_stream = nullptr;
  cudaEvent_t ready_event = nullptr;
  bool used_in_capture = false;

  void ReleaseBuffers() noexcept;
  ~DsaKvHotCacheSlot();
};

struct DsaKvHotCacheState {
  int device_id = -1;
  bool registered_with_stage_pool = false;
  std::vector<std::unique_ptr<DsaKvHotCacheSlot>> slots;

  ~DsaKvHotCacheState();
};

struct DsaCptcDenseCacheState {
  int device_id = -1;
  int allocated_batch = 0;
  int capacity = 0;
  int head_size = 0;
  int kv_heads = 0;
  std::array<const void*, 4> binding{};
  DsaCptcDenseCache cache{};
  cudaEvent_t ready = nullptr;
  bool recorded = false;
  bool usable = true;

  static void FreeCache(int dev_id, DsaCptcDenseCache& c) noexcept {
    int prev = 0;
    const bool restore = (dev_id >= 0 && cudaGetDevice(&prev) == cudaSuccess && prev != dev_id);
    if (restore) static_cast<void>(cudaSetDevice(dev_id));
    auto safe_free = [](void*& p) {
      if (p != nullptr) {
        if (cudaFree(p) != cudaSuccess) static_cast<void>(cudaGetLastError());
        p = nullptr;
      }
    };
    safe_free(c.sink_key);
    safe_free(c.sink_value);
    safe_free(c.ring_key);
    safe_free(c.ring_value);
    auto safe_free_int = [&](int32_t*& p) {
      void* raw = p;
      safe_free(raw);
      p = nullptr;
    };
    safe_free_int(c.sealed_end);
    safe_free_int(c.committed_length);
    if (restore) static_cast<void>(cudaSetDevice(prev));
  }

  void ReleaseCurrent() noexcept {
    FreeCache(device_id, cache);
    allocated_batch = 0;
  }

  ~DsaCptcDenseCacheState() {
    ReleaseCurrent();
    if (ready != nullptr) static_cast<void>(CUDA_CALL(cudaEventDestroy(ready)));
  }
};

namespace {

struct DevicePrefillStageEntry {
  std::mutex mu;
  size_t active_users = 0;
  size_t allocated_kv_bytes = 0;
  int allocated_blocks = 0;
  void* stage_key = nullptr;
  void* stage_value = nullptr;
  uint32_t* block_bitmap = nullptr;
  int32_t* stage_list = nullptr;
  cudaStream_t last_stream = nullptr;
  bool has_last_stream = false;
  cudaEvent_t ready_event = nullptr;

  void FreeUnlocked(int dev_id) noexcept {
    int prev = 0;
    const bool restore = (cudaGetDevice(&prev) == cudaSuccess && prev != dev_id);
    if (restore) static_cast<void>(cudaSetDevice(dev_id));
    if (ready_event != nullptr) {
      if (cudaEventDestroy(ready_event) != cudaSuccess) static_cast<void>(cudaGetLastError());
      ready_event = nullptr;
    }
    auto safe_free = [](void*& p) {
      if (p != nullptr) {
        if (cudaFree(p) != cudaSuccess) static_cast<void>(cudaGetLastError());
        p = nullptr;
      }
    };
    safe_free(stage_key);
    safe_free(stage_value);
    void* bm = block_bitmap;
    safe_free(bm);
    block_bitmap = nullptr;
    void* sl = stage_list;
    safe_free(sl);
    stage_list = nullptr;
    allocated_kv_bytes = 0;
    allocated_blocks = 0;
    last_stream = nullptr;
    has_last_stream = false;
    if (restore) static_cast<void>(cudaSetDevice(prev));
  }
};

class SharedDsaPrefillStagePool {
 public:
  static SharedDsaPrefillStagePool& Instance() {
    static SharedDsaPrefillStagePool* pool = new SharedDsaPrefillStagePool();
    return *pool;
  }

  DevicePrefillStageEntry& EntryForDevice(int dev_id) {
    std::lock_guard<std::mutex> lock(map_mu_);
    auto& ptr = entries_[dev_id];
    if (!ptr) ptr = std::make_unique<DevicePrefillStageEntry>();
    return *ptr;
  }

  void Retain(int dev_id) {
    DevicePrefillStageEntry& entry = EntryForDevice(dev_id);
    std::lock_guard<std::mutex> lock(entry.mu);
    ++entry.active_users;
  }

  void Release(int dev_id) noexcept {
    DevicePrefillStageEntry* entry_ptr = nullptr;
    {
      std::lock_guard<std::mutex> lock(map_mu_);
      auto it = entries_.find(dev_id);
      if (it == entries_.end() || !it->second) return;
      entry_ptr = it->second.get();
    }
    std::lock_guard<std::mutex> lock(entry_ptr->mu);
    if (entry_ptr->active_users > 0 && --entry_ptr->active_users == 0) {
      entry_ptr->FreeUnlocked(dev_id);
    }
  }

  Status EnsureLocked(DevicePrefillStageEntry& entry, size_t kv_bytes, int n_blocks, cudaStream_t stream,
                      DsaKvPrefillStage& out, bool* out_available) {
    *out_available = false;
    const size_t bitmap_words = static_cast<size_t>((n_blocks + 31) / 32);
    const size_t bitmap_bytes = std::max<size_t>(1, bitmap_words) * sizeof(uint32_t);
    const size_t stage_list_bytes = static_cast<size_t>(n_blocks + 1) * sizeof(int32_t);
    const size_t needed_total_bytes = 2 * kv_bytes + bitmap_bytes + stage_list_bytes;

    // Enforce an explicit staging budget (`ORT_DSA_PREFILL_STAGE_MAX_BYTES`) or, by default, keep new staging
    // allocations within half of currently free VRAM so long contexts fall back cleanly to host-backed reads.
    const int64_t env_max_bytes =
        ParseEnvironmentVariableWithDefault<int64_t>("ORT_DSA_PREFILL_STAGE_MAX_BYTES", 0);
    if (env_max_bytes < 0 || (env_max_bytes > 0 && needed_total_bytes > static_cast<size_t>(env_max_bytes))) {
      return Status::OK();
    }
    if (env_max_bytes == 0 && (kv_bytes > entry.allocated_kv_bytes || n_blocks > entry.allocated_blocks)) {
      size_t free_bytes = 0;
      size_t total_bytes = 0;
      if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
        const size_t current_held =
            2 * entry.allocated_kv_bytes +
            (entry.allocated_blocks > 0
                 ? (std::max<size_t>(1, static_cast<size_t>((entry.allocated_blocks + 31) / 32)) * sizeof(uint32_t) +
                    static_cast<size_t>(entry.allocated_blocks + 1) * sizeof(int32_t))
                 : 0);
        const size_t effective_free = free_bytes + current_held;
        if (needed_total_bytes > effective_free / 2) {
          return Status::OK();
        }
      } else {
        static_cast<void>(cudaGetLastError());
      }
    }

    if (entry.ready_event == nullptr) {
      CUDA_RETURN_IF_ERROR(cudaEventCreateWithFlags(&entry.ready_event, cudaEventDisableTiming));
    }
    if (entry.has_last_stream && entry.last_stream != stream) {
      CUDA_RETURN_IF_ERROR(cudaStreamWaitEvent(stream, entry.ready_event, 0));
    }
    if (kv_bytes > entry.allocated_kv_bytes) {
      if (entry.has_last_stream && entry.ready_event != nullptr) {
        CUDA_RETURN_IF_ERROR(cudaEventSynchronize(entry.ready_event));
      }
      entry.allocated_kv_bytes = 0;
      if (entry.stage_key != nullptr) {
        CUDA_RETURN_IF_ERROR(cudaFree(entry.stage_key));
        entry.stage_key = nullptr;
      }
      if (entry.stage_value != nullptr) {
        CUDA_RETURN_IF_ERROR(cudaFree(entry.stage_value));
        entry.stage_value = nullptr;
      }
      const cudaError_t k_err = cudaMalloc(&entry.stage_key, kv_bytes);
      if (k_err != cudaSuccess) {
        entry.stage_key = nullptr;
        if (k_err == cudaErrorMemoryAllocation) {
          static_cast<void>(cudaGetLastError());
          return Status::OK();
        }
        return CUDA_CALL(k_err);
      }
      const cudaError_t v_err = cudaMalloc(&entry.stage_value, kv_bytes);
      if (v_err != cudaSuccess) {
        static_cast<void>(cudaFree(entry.stage_key));
        entry.stage_key = nullptr;
        entry.stage_value = nullptr;
        if (v_err == cudaErrorMemoryAllocation) {
          static_cast<void>(cudaGetLastError());
          return Status::OK();
        }
        return CUDA_CALL(v_err);
      }
      entry.allocated_kv_bytes = kv_bytes;
    }
    if (n_blocks > entry.allocated_blocks) {
      if (entry.has_last_stream && entry.ready_event != nullptr) {
        CUDA_RETURN_IF_ERROR(cudaEventSynchronize(entry.ready_event));
      }
      entry.allocated_blocks = 0;
      if (entry.block_bitmap != nullptr) {
        CUDA_RETURN_IF_ERROR(cudaFree(entry.block_bitmap));
        entry.block_bitmap = nullptr;
      }
      if (entry.stage_list != nullptr) {
        CUDA_RETURN_IF_ERROR(cudaFree(entry.stage_list));
        entry.stage_list = nullptr;
      }
      const cudaError_t bm_err = cudaMalloc(&entry.block_bitmap, bitmap_bytes);
      if (bm_err != cudaSuccess) {
        entry.block_bitmap = nullptr;
        if (bm_err == cudaErrorMemoryAllocation) {
          static_cast<void>(cudaGetLastError());
          return Status::OK();
        }
        return CUDA_CALL(bm_err);
      }
      const cudaError_t sl_err = cudaMalloc(&entry.stage_list, stage_list_bytes);
      if (sl_err != cudaSuccess) {
        static_cast<void>(cudaFree(entry.block_bitmap));
        entry.block_bitmap = nullptr;
        entry.stage_list = nullptr;
        if (sl_err == cudaErrorMemoryAllocation) {
          static_cast<void>(cudaGetLastError());
          return Status::OK();
        }
        return CUDA_CALL(sl_err);
      }
      entry.allocated_blocks = n_blocks;
    }
    out.stage_key = entry.stage_key;
    out.stage_value = entry.stage_value;
    out.block_bitmap = entry.block_bitmap;
    out.stage_list = entry.stage_list;
    out.n_blocks = n_blocks;
    *out_available = true;
    return Status::OK();
  }

 private:
  std::mutex map_mu_;
  std::map<int, std::unique_ptr<DevicePrefillStageEntry>> entries_;
};

Status EnsureDsaHotCacheSlot(DsaKvHotCacheSlot& slot, int dev_id, int n_blocks, int n_slots,
                             size_t kv_elem_bytes, int kv_num_heads, int head_size, cudaStream_t stream,
                             bool* out_reset = nullptr) {
  if (out_reset != nullptr) *out_reset = false;
  const int hot_capacity = n_slots * kDsaKvHotPageTokens;
  const size_t hot_kv_bytes =
      SafeInt<size_t>(kv_num_heads) * static_cast<size_t>(hot_capacity) * static_cast<size_t>(head_size) * kv_elem_bytes;
  if (slot.hot_key_buf != nullptr && slot.allocated_blocks == n_blocks &&
      slot.allocated_slots == n_slots && slot.allocated_kv_bytes == hot_kv_bytes) {
    return Status::OK();
  }

  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  CUDA_RETURN_IF_ERROR(cudaStreamIsCapturing(stream, &cap_status));
  ORT_RETURN_IF_NOT(cap_status == cudaStreamCaptureStatusNone,
                    "DynamicSparseAttention: cannot allocate or resize KV hot cache during CUDA graph capture.");

  if (slot.hot_key_buf != nullptr && slot.has_last_stream && slot.ready_event != nullptr) {
    CUDA_RETURN_IF_ERROR(cudaEventSynchronize(slot.ready_event));
  }
  slot.device_id = dev_id;
  slot.ReleaseBuffers();

  // Pad `ctl` to an even int32 index (8-byte boundary) so 64-bit telemetry counters at `ctl + 6` stay 8-byte aligned.
  const size_t ctl_offset = (static_cast<size_t>(n_blocks) + static_cast<size_t>(n_slots) * 5 + 1u) & ~size_t{1u};
  const size_t meta_ints = ctl_offset + static_cast<size_t>(kDsaKvHotCtlInts);
  CUDA_RETURN_IF_ERROR(cudaMalloc(&slot.hot_key_buf, hot_kv_bytes));
  cudaError_t err = cudaMalloc(&slot.hot_val_buf, hot_kv_bytes);
  if (err != cudaSuccess) {
    slot.ReleaseBuffers();
    return CUDA_CALL(err);
  }
  err = cudaMalloc(&slot.meta_buf, meta_ints * sizeof(int32_t));
  if (err != cudaSuccess) {
    slot.ReleaseBuffers();
    return CUDA_CALL(err);
  }

  slot.allocated_blocks = n_blocks;
  slot.allocated_slots = n_slots;
  slot.allocated_kv_bytes = hot_kv_bytes;

  int32_t* cur = slot.meta_buf;
  slot.map.hot_key = slot.hot_key_buf;
  slot.map.hot_value = slot.hot_val_buf;
  slot.map.page_table = cur;
  cur += n_blocks;
  slot.map.slot_block = cur;
  cur += n_slots;
  slot.map.slot_stamp = cur;
  cur += n_slots;
  slot.map.slot_ref = cur;
  cur += n_slots;
  slot.map.miss_block = cur;
  cur += n_slots;
  slot.map.miss_slot = cur;
  slot.map.ctl = slot.meta_buf + ctl_offset;
  slot.map.n_blocks = n_blocks;
  slot.map.n_slots = n_slots;
  slot.map.hot_capacity = hot_capacity;

  if (out_reset != nullptr) *out_reset = true;
  return ResetDsaKvHotCacheMap(stream, slot.map);
}

}  // namespace

void DsaKvHotCacheSlot::ReleaseBuffers() noexcept {
  int prev = 0;
  const bool restore = (device_id >= 0 && cudaGetDevice(&prev) == cudaSuccess && prev != device_id);
  if (restore) static_cast<void>(cudaSetDevice(device_id));
  auto safe_free = [](void*& p) {
    if (p != nullptr) {
      if (cudaFree(p) != cudaSuccess) static_cast<void>(cudaGetLastError());
      p = nullptr;
    }
  };
  safe_free(hot_key_buf);
  safe_free(hot_val_buf);
  void* m = meta_buf;
  safe_free(m);
  meta_buf = nullptr;
  map = DsaKvHotCacheMap{};
  allocated_blocks = 0;
  allocated_slots = 0;
  allocated_kv_bytes = 0;
  if (restore) static_cast<void>(cudaSetDevice(prev));
}

DsaKvHotCacheSlot::~DsaKvHotCacheSlot() {
  if (ready_event != nullptr) {
    int prev = 0;
    const bool restore = (device_id >= 0 && cudaGetDevice(&prev) == cudaSuccess && prev != device_id);
    if (restore) static_cast<void>(cudaSetDevice(device_id));
    if (cudaEventDestroy(ready_event) != cudaSuccess) static_cast<void>(cudaGetLastError());
    ready_event = nullptr;
    last_stream = nullptr;
    has_last_stream = false;
    if (restore) static_cast<void>(cudaSetDevice(prev));
  }
  ReleaseBuffers();
}

DsaKvHotCacheState::~DsaKvHotCacheState() {
  slots.clear();
  if (registered_with_stage_pool && device_id >= 0) {
    SharedDsaPrefillStagePool::Instance().Release(device_id);
    registered_with_stage_pool = false;
  }
}

template <typename T>
DynamicSparseAttention<T>::DynamicSparseAttention(const OpKernelInfo& info)
    : CudaKernel(info) {
  int64_t num_heads = 0;
  int64_t kv_num_heads = 0;
  ORT_ENFORCE(info.GetAttr("num_heads", &num_heads).IsOK() &&
                  num_heads > 0 && num_heads <= std::numeric_limits<int>::max(),
              "DynamicSparseAttention: num_heads must be a positive int.");
  ORT_ENFORCE(info.GetAttr("kv_num_heads", &kv_num_heads).IsOK() &&
                  kv_num_heads > 0 && kv_num_heads <= std::numeric_limits<int>::max() &&
                  num_heads % kv_num_heads == 0,
              "DynamicSparseAttention: kv_num_heads must be positive and divide num_heads.");
  num_heads_ = static_cast<int>(num_heads);
  kv_num_heads_ = static_cast<int>(kv_num_heads);

  const int64_t is_causal = info.GetAttrOrDefault<int64_t>("is_causal", 1);
  ORT_ENFORCE(is_causal == 1, "DynamicSparseAttention only supports is_causal=1.");

  const int64_t local_window_size = info.GetAttrOrDefault<int64_t>("local_window_size", -1);
  ORT_ENFORCE(local_window_size == -1 ||
                  (local_window_size > 0 && local_window_size <= std::numeric_limits<int>::max()),
              "DynamicSparseAttention: local_window_size must be -1 or a positive int.");
  local_window_size_ = static_cast<int>(local_window_size);

  const int64_t rotary_offset = info.GetAttrOrDefault<int64_t>("rotary_offset", 0);
  ORT_ENFORCE(rotary_offset >= 0 && rotary_offset <= std::numeric_limits<int>::max(),
              "DynamicSparseAttention: rotary_offset must be a nonnegative int.");
  rotary_offset_ = static_cast<int>(rotary_offset);

  scale_ = 0.0f;
  has_scale_ = info.GetAttr("scale", &scale_).IsOK();
  qk_norm_epsilon_ = info.GetAttrOrDefault<float>("qk_norm_epsilon", 1e-6f);
  do_rotary_ = ParseBoolAttribute(info, "do_rotary", 0);
  rotary_interleaved_ = ParseBoolAttribute(info, "rotary_interleaved", 0);
  use_smooth_softmax_ = ParseBoolAttribute(info, "smooth_softmax", 0);
  auxiliary_kv_shared_ = ParseBoolAttribute(info, "auxiliary_kv_shared", 0);
  prefill_kernel_ = ReadCudaSessionSwitch(info, kOrtSessionOptionsCudaDsaPrefillKernel, "ORT_DSA_PREFILL_KERNEL", true);
  // Enable the tensor-core INT8-cache prefill and decode kernels by default on supported architectures (can still be
  // overridden via session options or ORT_DSA_PREFILL_INT8_TC / ORT_DSA_DECODE_INT8_TC).
  prefill_int8_tc_ =
      ReadCudaSessionSwitch(info, kOrtSessionOptionsCudaDsaPrefillInt8Tc, "ORT_DSA_PREFILL_INT8_TC", true);
  decode_int8_tc_ = ReadCudaSessionSwitch(info, kOrtSessionOptionsCudaDsaDecodeInt8Tc, "ORT_DSA_DECODE_INT8_TC", true);
  decode_int8_tc_tiles_per_split_ =
      ReadCudaSessionOption(info, kOrtSessionOptionsCudaDsaDecodeInt8TcTilesPerSplit,
                            "ORT_DSA_DECODE_INT8_TC_TILES_PER_SPLIT", 0, 0, std::numeric_limits<int>::max());
  kv_hot_cache_tokens_ = ConfigureKvBlockStore(info, GetKvBlockStore().get());
  {
    // Runtime KV formats: native (activation type or fp16), per-channel int8, k8v4, and nvfp4_g16.
    constexpr int32_t kIoType = std::is_same_v<T, BFloat16>    ? kv_cache::kDataTypeBFloat16
                                : std::is_same_v<T, MLFloat16> ? kv_cache::kDataTypeFloat16
                                                               : kv_cache::kDataTypeFloat;
    const std::string k_spec = info.GetAttrOrDefault<std::string>("k_cache_format", "");
    const std::string v_spec = info.GetAttrOrDefault<std::string>("v_cache_format", "");
    kv_cache::KvFormat k_fmt;
    kv_cache::KvFormat v_fmt;
    std::string err;
    if (!k_spec.empty()) {
      ORT_ENFORCE(kv_cache::ParseKvFormat(k_spec, k_fmt, err), "DynamicSparseAttention: invalid k_cache_format '",
                  k_spec, "': ", err);
    }
    if (!v_spec.empty()) {
      ORT_ENFORCE(kv_cache::ParseKvFormat(v_spec, v_fmt, err), "DynamicSparseAttention: invalid v_cache_format '",
                  v_spec, "': ", err);
    }
    if (!k_fmt.IsAuto() || !v_fmt.IsAuto()) {
      const auto k_codec = kv_cache::ClassifyKvSideCodec(k_fmt, kIoType);
      const auto v_codec = kv_cache::ClassifyKvSideCodec(v_fmt, kIoType);
      const bool is_k8v4 = k_codec.kind == kv_cache::KvSideCodecKind::kFp8PerTokenHeadFp16 && k_codec.rotate_hadamard &&
                           v_codec.kind == kv_cache::KvSideCodecKind::kNvfp4G16Fp8 && v_codec.rotate_hadamard;
      const bool is_nvfp4 = k_codec.kind == kv_cache::KvSideCodecKind::kNvfp4G16Fp8 && k_codec.rotate_hadamard &&
                            v_codec.kind == kv_cache::KvSideCodecKind::kNvfp4G16Fp8 && v_codec.rotate_hadamard;
      const bool is_k4v4_cptc = k_codec.kind == kv_cache::KvSideCodecKind::kCptc4L10Bms16Fp16 && k_codec.rotate_rht &&
                                v_codec.kind == kv_cache::KvSideCodecKind::kCptc4L10Bms16Fp16 && v_codec.rotate_rht;
      const bool is_k4v2_cptc = k_codec.kind == kv_cache::KvSideCodecKind::kCptc4L10Bms16Fp16 && k_codec.rotate_rht &&
                                v_codec.kind == kv_cache::KvSideCodecKind::kCptc2L10Bms16Fp16 && v_codec.rotate_rht;
      const bool is_k2v2_cptc = k_codec.kind == kv_cache::KvSideCodecKind::kCptc2L10Bms16Fp16 && k_codec.rotate_rht &&
                                v_codec.kind == kv_cache::KvSideCodecKind::kCptc2L10Bms16Fp16 && v_codec.rotate_rht;
#if !(defined(USE_FP8_KV_CACHE) && !defined(DISABLE_FLOAT8_TYPES) && defined(USE_INT4_KV_CACHE))
      if (is_k8v4) {
        ORT_NOT_IMPLEMENTED(
            "DynamicSparseAttention (CUDA): k8v4 needs FP8 and packed 4-bit KV caches, which are not "
            "enabled in this build.");
      }
#endif
#if !defined(USE_INT4_KV_CACHE)
      if (is_nvfp4 || is_k4v4_cptc || is_k4v2_cptc || is_k2v2_cptc) {
        ORT_NOT_IMPLEMENTED(
            "DynamicSparseAttention (CUDA): nvfp4_g16 / CPTC presets need packed KV caches, which are not "
            "enabled in this build.");
      }
#endif
      if (is_k8v4) {
        dynamic_kv_mode_ = DsaDynamicKvMode::kK8V4;
      } else if (is_nvfp4) {
        dynamic_kv_mode_ = DsaDynamicKvMode::kNvfp4G16;
      } else if (is_k4v4_cptc) {
        dynamic_kv_mode_ = DsaDynamicKvMode::kK4V4Cptc;
      } else if (is_k4v2_cptc) {
        dynamic_kv_mode_ = DsaDynamicKvMode::kK4V2Cptc;
      } else if (is_k2v2_cptc) {
        dynamic_kv_mode_ = DsaDynamicKvMode::kK2V2Cptc;
      } else {
        auto side_ok = [&](const kv_cache::KvSideCodecInfo& codec) {
          const int32_t storage = kv_cache::KvSideCodecStorageType(codec.kind);
          return !codec.rotate_hadamard && !codec.rotate_rht &&
                 ((codec.kind == kv_cache::KvSideCodecKind::kInt8StaticFp32 && codec.static_per_channel) ||
                  storage == kIoType || storage == kv_cache::kDataTypeFloat16);
        };
        if ((!k_fmt.IsAuto() && !side_ok(k_codec)) || (!v_fmt.IsAuto() && !side_ok(v_codec))) {
          ORT_NOT_IMPLEMENTED("DynamicSparseAttention (CUDA): k_cache_format='", k_spec, "' v_cache_format='", v_spec,
                              "' is not implemented; supported formats are native (activation type or fp16), "
                              "int8 with fp32 PER_CHANNEL scales, k8v4, nvfp4_g16, k4v4_cptc, k4v2_cptc, ",
                              "and k2v2_cptc.");
        }
        if (!k_fmt.IsAuto()) expected_k_storage_type_ = kv_cache::KvSideCodecStorageType(k_codec.kind);
        if (!v_fmt.IsAuto()) expected_v_storage_type_ = kv_cache::KvSideCodecStorageType(v_codec.kind);
      }
    }
    // k_cache_dtype / v_cache_dtype must agree with the format; without a format they constrain the bound cache.
    for (auto [dtype_attr, format_spec, expected] :
         {std::tuple{"k_cache_dtype", &k_spec, &expected_k_storage_type_},
          std::tuple{"v_cache_dtype", &v_spec, &expected_v_storage_type_}}) {
      int32_t dtype_storage = kv_cache::kDataTypeUndefined;
      ORT_ENFORCE(kv_cache::ResolveKvCacheStorageType(info.GetAttrOrDefault<std::string>(dtype_attr, ""), *format_spec,
                                                      dtype_storage, err),
                  "DynamicSparseAttention: invalid ", dtype_attr, ": ", err);
      if (*expected == kv_cache::kDataTypeUndefined && dynamic_kv_mode_ == DsaDynamicKvMode::kNone) {
        *expected = dtype_storage;
      }
    }
  }
  if (dynamic_kv_mode_ == DsaDynamicKvMode::kNone) {
    // Only the dynamic KV formats update per-row scales. A static-scale cache would merely copy its calibration
    // vectors into these outputs, so reject them as PagedAttention does.
    const auto& node = this->Node();
    const auto has_output = [&](size_t index) {
#ifdef BUILD_CUDA_EP_AS_PLUGIN
      return node.OutputExists(index);
#else
      const auto& outputs = node.OutputDefs();
      return index < outputs.size() && outputs[index]->Exists();
#endif
    };
    ORT_ENFORCE(!has_output(4) && !has_output(5),
                "DynamicSparseAttention: present_key_side / present_value_side are produced only by the dynamic KV "
                "formats (k8v4, nvfp4_g16, k4v4_cptc, k4v2_cptc, k2v2_cptc).");
  }
  kv_stream_log_ =
      ParseEnvironmentVariableWithDefault<int>("ORT_DSA_KV_STREAM_LOG", 0) != 0 ||
      ParseEnvironmentVariableWithDefault<int>("ORT_QMOE_SHARED_RESIDENT_LOG", 0) != 0;
  strict_validation_ = ParseEnvironmentVariableWithDefault<bool>(kStrictValidation, false);
  // ORT_DSA_VALIDATION_SIDE_STREAM=0 keeps the input validation on the op's stream in captured graphs.
  validation_side_stream_ = ParseEnvironmentVariableWithDefault<int>("ORT_DSA_VALIDATION_SIDE_STREAM", 1) != 0;
  attention_mode_ = ParseAttentionMode(
      info.GetAttrOrDefault<std::string>("attention_mode", "selected_only"));
  selected_kv_source_ = ParseKvSource(
      info.GetAttrOrDefault<std::string>("selected_kv_source", "main"));
  // Admission runs before the first binding. Only a DSA node eligible for the selective host-cache
  // path, with a nonzero declared pinned host pool, may relax the Windows device memory reserve.
  if (dynamic_kv_mode_ == DsaDynamicKvMode::kNone &&
      selected_kv_source_ == DynamicSparseAttentionKvSource::kMain && kv_hot_cache_tokens_ > 0) {
    if (auto controller = GetQMoESessionController(); controller && controller->StreamedHostKvBytes() > 0) {
      controller->SetKvHotCacheStreaming(true);
    }
  }
}

template <typename T>
DynamicSparseAttention<T>::~DynamicSparseAttention() {
  if (kv_stream_log_ && hot_cache_state_) {
    for (const auto& slot : hot_cache_state_->slots) {
      if (!slot || slot->map.ctl == nullptr) continue;
      const DsaKvHotCacheCounters c = ReadDsaKvHotCacheCounters(slot->map);
      if (c.decode_calls > 0 || c.prefill_staged_blocks > 0) {
        const double hit_pct =
            c.block_lookups > 0
                ? (100.0 * static_cast<double>(c.block_lookups > c.h2d_miss_blocks ? c.block_lookups - c.h2d_miss_blocks : 0) /
                   static_cast<double>(c.block_lookups))
                : 100.0;
        std::fprintf(stderr,
                     "DSA_KV_STREAM hot_tokens=%d hot_slots=%d decode_calls=%llu block_lookups=%llu "
                     "h2d_miss_blocks=%llu hit_pct=%.2f prefill_staged_blocks=%llu overflow=%d\n",
                     slot->map.hot_capacity, slot->map.n_slots,
                     static_cast<unsigned long long>(c.decode_calls),
                     static_cast<unsigned long long>(c.block_lookups),
                     static_cast<unsigned long long>(c.h2d_miss_blocks),
                     hit_pct,
                     static_cast<unsigned long long>(c.prefill_staged_blocks),
                     c.overflow ? 1 : 0);
      }
    }
  }
}

template <typename T>
Status DynamicSparseAttention<T>::ComputeInternal(OpKernelContext* context) const {
  const Tensor* query = context->Input<Tensor>(0);
  const Tensor* key = context->Input<Tensor>(1);
  const Tensor* value = context->Input<Tensor>(2);
  const Tensor* past_key = context->Input<Tensor>(3);
  const Tensor* past_value = context->Input<Tensor>(4);
  const Tensor* auxiliary_key = context->Input<Tensor>(5);
  const Tensor* auxiliary_value = context->Input<Tensor>(6);
  const Tensor* selected_indices = context->Input<Tensor>(7);
  const Tensor* selected_counts = context->Input<Tensor>(8);
  const Tensor* seqlens_k = context->Input<Tensor>(9);
  const Tensor* total_sequence_length = context->Input<Tensor>(10);
  const Tensor* cos_cache = context->Input<Tensor>(11);
  const Tensor* sin_cache = context->Input<Tensor>(12);
  const Tensor* position_ids = context->Input<Tensor>(13);
  const Tensor* q_norm_weight = context->Input<Tensor>(14);
  const Tensor* k_norm_weight = context->Input<Tensor>(15);
  const Tensor* head_sink = context->Input<Tensor>(16);
  const Tensor* committed_length =
      context->InputCount() > 17 ? context->Input<Tensor>(17) : nullptr;
  const Tensor* key_scale = context->InputCount() > 18 ? context->Input<Tensor>(18) : nullptr;
  const Tensor* value_scale = context->InputCount() > 19 ? context->Input<Tensor>(19) : nullptr;
  const Tensor* output_gate = context->InputCount() > 20 ? context->Input<Tensor>(20) : nullptr;
  const Tensor* row_offsets = context->InputCount() > 21 ? context->Input<Tensor>(21) : nullptr;
  const bool dynamic_kv = dynamic_kv_mode_ != DsaDynamicKvMode::kNone;
  const bool quantized_cache = !dynamic_kv && past_key != nullptr && past_key->IsDataType<int8_t>();
  // Without past inputs, the schema infers the present cache type from query.
  const bool fp16_cache = !dynamic_kv && !std::is_same_v<T, MLFloat16> &&
                          (past_key != nullptr ? past_key->IsDataType<MLFloat16>() : query->IsDataType<MLFloat16>());
  const bool query_fp16 = !std::is_same_v<T, MLFloat16> &&
                          query != nullptr && query->IsDataType<MLFloat16>();
  const bool key_fp16 = !std::is_same_v<T, MLFloat16> &&
                        key != nullptr && key->IsDataType<MLFloat16>();
  const bool value_fp16 = !std::is_same_v<T, MLFloat16> &&
                          value != nullptr && value->IsDataType<MLFloat16>();
  const bool rotary_fp32 = !std::is_same_v<T, float> &&
                           cos_cache != nullptr && cos_cache->IsDataType<float>();
  const bool norm_fp32 = !std::is_same_v<T, float> &&
                         q_norm_weight != nullptr && q_norm_weight->IsDataType<float>();
  ORT_RETURN_IF_NOT(cos_cache == nullptr || sin_cache == nullptr ||
                        cos_cache->GetElementType() == sin_cache->GetElementType(),
                    "DynamicSparseAttention: cos_cache and sin_cache must have the same element type.");
  ORT_RETURN_IF_NOT(cos_cache == nullptr || cos_cache->IsDataType<T>() || cos_cache->IsDataType<float>(),
                    "DynamicSparseAttention: rotary caches must have type T or float32.");
  ORT_RETURN_IF_NOT(q_norm_weight == nullptr || k_norm_weight == nullptr ||
                        q_norm_weight->GetElementType() == k_norm_weight->GetElementType(),
                    "DynamicSparseAttention: q_norm_weight and k_norm_weight must have the same element type.");
  ORT_RETURN_IF_NOT(q_norm_weight == nullptr || q_norm_weight->IsDataType<T>() || q_norm_weight->IsDataType<float>(),
                    "DynamicSparseAttention: Q/K RMSNorm weights must have type T or float32.");
  ORT_RETURN_IF_NOT(output_gate == nullptr || output_gate->IsDataType<T>(),
                    "DynamicSparseAttention: output_gate must have type T.");
  ORT_RETURN_IF_NOT((key_scale != nullptr) == (value_scale != nullptr),
                    "DynamicSparseAttention: key_scale and value_scale must be provided together.");
  if (dynamic_kv) {
    ORT_RETURN_IF_NOT(past_key != nullptr && past_value != nullptr && key_scale != nullptr && value_scale != nullptr,
                      "DynamicSparseAttention: dynamic KV formats require past_key, past_value, key_side, and value_side.");
    if (dynamic_kv_mode_ == DsaDynamicKvMode::kK8V4) {
      ORT_RETURN_IF_NOT(past_key->GetElementType() == ONNX_NAMESPACE::TensorProto_DataType_FLOAT8E4M3FN &&
                            past_value->IsDataType<uint8_t>() &&
                            key_scale->IsDataType<MLFloat16>() && value_scale->IsDataType<uint8_t>(),
                        "DynamicSparseAttention: k8v4 requires FP8 past_key, uint8 past_value, FP16 key_side, uint8 value_side.");
    } else {
      ORT_RETURN_IF_NOT(past_key->IsDataType<uint8_t>() && past_value->IsDataType<uint8_t>() &&
                            key_scale->IsDataType<uint8_t>() && value_scale->IsDataType<uint8_t>(),
                        "DynamicSparseAttention: nvfp4_g16 and the CPTC formats require uint8 past_key, past_value, ",
                        "key_side, value_side.");
    }
    ORT_RETURN_IF_NOT((query->IsDataType<T>() || query_fp16) &&
                          (key == nullptr || key->IsDataType<T>() || key_fp16) &&
                          (value == nullptr || value->IsDataType<T>() || value_fp16),
                      "DynamicSparseAttention: query, key, and value types must match T or FP16.");
  } else {
    ORT_RETURN_IF_NOT(quantized_cache == (key_scale != nullptr),
                      "DynamicSparseAttention: INT8 caches require per-channel key_scale and value_scale.");
    ORT_RETURN_IF_NOT((past_key == nullptr || past_key->IsDataType<T>() || quantized_cache || fp16_cache) &&
                          (past_value == nullptr || (quantized_cache ? past_value->IsDataType<int8_t>()
                                                     : fp16_cache    ? past_value->IsDataType<MLFloat16>()
                                                                     : past_value->IsDataType<T>())),
                      "DynamicSparseAttention: cache types must match activations or both be FP16 or INT8.");
    ORT_RETURN_IF_NOT((query->IsDataType<T>() || ((fp16_cache || quantized_cache) && query_fp16)) &&
                          (key == nullptr || key->IsDataType<T>() || ((fp16_cache || quantized_cache) && key_fp16)) &&
                          (value == nullptr || value->IsDataType<T>() || ((fp16_cache || quantized_cache) && value_fp16)),
                      "DynamicSparseAttention: query, key, and value types must match T or FP16/INT8 cache.");
    const int32_t actual_k_type = past_key != nullptr ? past_key->GetElementType() : query->GetElementType();
    const int32_t actual_v_type = past_value != nullptr ? past_value->GetElementType() : query->GetElementType();
    ORT_RETURN_IF(expected_k_storage_type_ != 0 && actual_k_type != expected_k_storage_type_,
                  "DynamicSparseAttention: k_cache_format / k_cache_dtype do not match the key-cache element type.");
    ORT_RETURN_IF(expected_v_storage_type_ != 0 && actual_v_type != expected_v_storage_type_,
                  "DynamicSparseAttention: v_cache_format / v_cache_dtype do not match the value-cache element type.");
  }

  int expected_past_key_width = 0;
  int expected_past_value_width = 0;
  if (dynamic_kv && query != nullptr && query->Shape().NumDimensions() == 3) {
    const int64_t q_width = query->Shape()[2];
    const int64_t denom = key == nullptr ? (static_cast<int64_t>(num_heads_) + 2LL * kv_num_heads_) : num_heads_;
    if (denom > 0 && q_width % denom == 0) {
      const int hs = static_cast<int>(q_width / denom);
      expected_past_key_width = (dynamic_kv_mode_ == DsaDynamicKvMode::kK8V4)       ? hs
                                : (dynamic_kv_mode_ == DsaDynamicKvMode::kK2V2Cptc) ? (hs / 4)
                                                                                    : (hs / 2);
      expected_past_value_width = (dynamic_kv_mode_ == DsaDynamicKvMode::kK4V2Cptc ||
                                   dynamic_kv_mode_ == DsaDynamicKvMode::kK2V2Cptc)
                                      ? (hs / 4)
                                      : (hs / 2);
    }
  }

  DynamicSparseAttentionParameters parameters;
  ORT_RETURN_IF_ERROR(dynamic_sparse_attention_helper::CheckInputs(
      query, key, value, past_key, past_value, auxiliary_key, auxiliary_value,
      selected_indices, selected_counts, seqlens_k, total_sequence_length,
      cos_cache, sin_cache, position_ids, q_norm_weight, k_norm_weight, head_sink,
      num_heads_, kv_num_heads_, local_window_size_, rotary_offset_, do_rotary_,
      auxiliary_kv_shared_, attention_mode_, selected_kv_source_, scale_, has_scale_,
      qk_norm_epsilon_, parameters, expected_past_key_width, expected_past_value_width));
  parameters.rotary_interleaved = rotary_interleaved_;
  parameters.use_smooth_softmax = use_smooth_softmax_ || head_sink != nullptr;
  if (quantized_cache) {
    ORT_RETURN_IF_NOT(key_scale->IsDataType<float>() && value_scale->IsDataType<float>(),
                      "DynamicSparseAttention: INT8 cache scales must be FP32.");
    ORT_RETURN_IF_NOT(past_value != nullptr &&
                          key_scale->Shape() == TensorShape({parameters.kv_num_heads * parameters.head_size}) &&
                          value_scale->Shape() == key_scale->Shape(),
                      "DynamicSparseAttention: INT8 cache scales must have shape [kv_num_heads * head_size].");
  }
  if (dynamic_kv) {
    ORT_RETURN_IF_NOT(parameters.head_size == 32 || parameters.head_size == 64 ||
                          parameters.head_size == 128 || parameters.head_size == 256,
                      "DynamicSparseAttention: dynamic KV formats require head_size in {32, 64, 128, 256}.");
    auto cptc_side_extent = [](int hs) -> int64_t {
      const int64_t block_bytes = static_cast<int64_t>(kDsaCptcBlockSize) * 2 + (hs / 2) + 4;
      const int64_t per_row = (block_bytes + kDsaCptcBlockSize - 1) / kDsaCptcBlockSize;
      return (per_row + 3) & ~int64_t{3};
    };
    const int64_t k_side_extent =
        (dynamic_kv_mode_ == DsaDynamicKvMode::kK8V4) ? 1
        : IsDsaCptcMode(dynamic_kv_mode_)             ? cptc_side_extent(parameters.head_size)
                                                      : (parameters.head_size / 16);
    const int64_t v_side_extent =
        IsDsaCptcMode(dynamic_kv_mode_) ? cptc_side_extent(parameters.head_size)
                                        : (parameters.head_size / 16);
    const TensorShape expected_k_side({parameters.batch_size, parameters.kv_num_heads,
                                       parameters.cache_capacity, k_side_extent});
    const TensorShape expected_v_side({parameters.batch_size, parameters.kv_num_heads,
                                       parameters.cache_capacity, v_side_extent});
    ORT_RETURN_IF_NOT(key_scale->Shape() == expected_k_side && value_scale->Shape() == expected_v_side,
                      "DynamicSparseAttention: dynamic KV side-plane shapes do not match cache geometry.");
  }

  ORT_RETURN_IF_NOT(parameters.head_size <= GetDeviceProp().maxThreadsPerBlock,
                    "DynamicSparseAttention: head_size exceeds the CUDA device thread-block limit.");
  ORT_RETURN_IF(committed_length != nullptr &&
                    committed_length->Shape().Size() != 1 &&
                    committed_length->Shape().Size() != parameters.batch_size,
                "DynamicSparseAttention: committed_length must have 1 or batch_size int32 elements.");

  TensorShape output_shape({parameters.batch_size, parameters.sequence_length,
                            parameters.query_hidden_size});
  if (output_gate != nullptr) {
    ORT_RETURN_IF_NOT(output_gate->Shape() == output_shape,
                      "DynamicSparseAttention: output_gate must have shape [B, S, num_heads * head_size].");
  }
  Tensor* output = context->Output(0, output_shape);
  ORT_RETURN_IF_NOT(output != nullptr, "DynamicSparseAttention: output is required.");

  const int64_t present_key_width =
      dynamic_kv ? ((dynamic_kv_mode_ == DsaDynamicKvMode::kK8V4)       ? parameters.head_size
                    : (dynamic_kv_mode_ == DsaDynamicKvMode::kK2V2Cptc) ? (parameters.head_size / 4)
                                                                        : (parameters.head_size / 2))
                 : parameters.head_size;
  const int64_t present_value_width =
      dynamic_kv ? ((dynamic_kv_mode_ == DsaDynamicKvMode::kK4V2Cptc ||
                     dynamic_kv_mode_ == DsaDynamicKvMode::kK2V2Cptc)
                        ? (parameters.head_size / 4)
                        : (parameters.head_size / 2))
                 : parameters.head_size;
  TensorShape present_key_shape({parameters.batch_size, parameters.kv_num_heads,
                                 parameters.cache_capacity, present_key_width});
  TensorShape present_value_shape({parameters.batch_size, parameters.kv_num_heads,
                                   parameters.cache_capacity, present_value_width});
  Tensor* present_key_output = context->OutputCount() > 1 ? context->Output(1, present_key_shape) : nullptr;
  Tensor* present_value_output = context->OutputCount() > 2 ? context->Output(2, present_value_shape) : nullptr;
  Tensor* validation_status_output =
      context->OutputCount() > 3 ? context->Output(3, TensorShape({1})) : nullptr;
  Tensor* key_side_output =
      context->OutputCount() > 4 ? context->Output(4, key_scale != nullptr ? key_scale->Shape() : TensorShape({0}))
                                 : nullptr;
  Tensor* value_side_output =
      context->OutputCount() > 5 ? context->Output(5, value_scale != nullptr ? value_scale->Shape() : TensorShape({0}))
                                 : nullptr;
  ORT_RETURN_IF((key_side_output != nullptr && key_scale == nullptr) ||
                    (value_side_output != nullptr && value_scale == nullptr),
                "DynamicSparseAttention: present_key_side / present_value_side require key_scale / value_scale.");
  const size_t query_elements = SafeInt<size_t>(parameters.batch_size) *
                                parameters.sequence_length * parameters.query_hidden_size;
  auto prepared_query = GetScratchBuffer<T>(query_elements, GetComputeStream(context));

  const size_t key_cache_elements = SafeInt<size_t>(parameters.batch_size) *
                                    parameters.kv_num_heads * parameters.cache_capacity *
                                    present_key_width;
  const size_t value_cache_elements = SafeInt<size_t>(parameters.batch_size) *
                                      parameters.kv_num_heads * parameters.cache_capacity *
                                      present_value_width;
  const size_t cache_element_bytes =
      (quantized_cache || dynamic_kv) ? 1 : (fp16_cache ? sizeof(MLFloat16) : sizeof(T));
  const size_t key_cache_bytes = SafeInt<size_t>(key_cache_elements) * cache_element_bytes;
  const size_t value_cache_bytes = SafeInt<size_t>(value_cache_elements) * cache_element_bytes;
  const size_t cache_bytes = std::max(key_cache_bytes, value_cache_bytes);
  IAllocatorUniquePtr<uint8_t> key_cache_scratch;
  IAllocatorUniquePtr<uint8_t> value_cache_scratch;
  void* key_cache = present_key_output == nullptr ? nullptr : present_key_output->MutableDataRaw();
  void* value_cache = present_value_output == nullptr ? nullptr : present_value_output->MutableDataRaw();
  if (key_cache == nullptr) {
    key_cache_scratch = GetScratchBuffer<uint8_t>(key_cache_bytes, GetComputeStream(context));
    key_cache = key_cache_scratch.get();
  }
  if (value_cache == nullptr) {
    value_cache_scratch = GetScratchBuffer<uint8_t>(value_cache_bytes, GetComputeStream(context));
    value_cache = value_cache_scratch.get();
  }

  using CudaT = typename OrtToCudaType<T>::type;
  DynamicSparseAttentionData<CudaT> data;
  data.prefill_kernel = prefill_kernel_;
  data.prefill_int8_tc = prefill_int8_tc_;
  data.decode_int8_tc = decode_int8_tc_;
  data.decode_int8_tc_tiles_per_split = decode_int8_tc_tiles_per_split_;
  data.query = reinterpret_cast<const CudaT*>(query->DataRaw());
  data.key = key == nullptr ? nullptr : reinterpret_cast<const CudaT*>(key->DataRaw());
  data.value = value == nullptr ? nullptr : reinterpret_cast<const CudaT*>(value->DataRaw());
  data.past_key = past_key == nullptr ? nullptr : reinterpret_cast<const CudaT*>(past_key->DataRaw());
  data.past_value = past_value == nullptr ? nullptr : reinterpret_cast<const CudaT*>(past_value->DataRaw());
  data.quantized_cache = quantized_cache;
  data.fp16_cache = fp16_cache;
  data.query_fp16 = query_fp16;
  data.key_fp16 = key_fp16;
  data.value_fp16 = value_fp16;
  data.rotary_fp32 = rotary_fp32;
  data.norm_fp32 = norm_fp32;
  data.dynamic_kv_mode = dynamic_kv_mode_;
  data.key_scale = (dynamic_kv || key_scale == nullptr) ? nullptr : key_scale->Data<float>();
  data.value_scale = (dynamic_kv || value_scale == nullptr) ? nullptr : value_scale->Data<float>();
  data.key_side = (dynamic_kv && key_scale != nullptr) ? const_cast<void*>(key_scale->DataRaw()) : nullptr;
  data.value_side = (dynamic_kv && value_scale != nullptr) ? const_cast<void*>(value_scale->DataRaw()) : nullptr;
  data.auxiliary_key =
      auxiliary_key == nullptr ? nullptr : reinterpret_cast<const CudaT*>(auxiliary_key->Data<T>());
  data.auxiliary_value = auxiliary_value == nullptr
                             ? data.auxiliary_key
                             : reinterpret_cast<const CudaT*>(auxiliary_value->Data<T>());
  data.selected_indices = selected_indices->Data<int32_t>();
  data.selected_counts = selected_counts->Data<int32_t>();
  data.seqlens_k = seqlens_k->Data<int32_t>();
  data.cos_cache = cos_cache == nullptr ? nullptr : reinterpret_cast<const CudaT*>(cos_cache->DataRaw());
  data.sin_cache = sin_cache == nullptr ? nullptr : reinterpret_cast<const CudaT*>(sin_cache->DataRaw());
  data.position_ids = position_ids == nullptr ? nullptr : position_ids->Data<int64_t>();
  data.q_norm_weight =
      q_norm_weight == nullptr ? nullptr : reinterpret_cast<const CudaT*>(q_norm_weight->DataRaw());
  data.k_norm_weight =
      k_norm_weight == nullptr ? nullptr : reinterpret_cast<const CudaT*>(k_norm_weight->DataRaw());
  data.head_sink = head_sink == nullptr ? nullptr : reinterpret_cast<const CudaT*>(head_sink->Data<T>());
  data.output_gate = output_gate == nullptr ? nullptr : reinterpret_cast<const CudaT*>(output_gate->Data<T>());
  data.prepared_query = reinterpret_cast<CudaT*>(prepared_query.get());
  data.present_key = reinterpret_cast<CudaT*>(key_cache);
  data.present_value = reinterpret_cast<CudaT*>(value_cache);
  data.output = reinterpret_cast<CudaT*>(output->MutableData<T>());
  if (row_offsets != nullptr) {
    ORT_RETURN_IF_NOT(row_offsets->Shape() == TensorShape({static_cast<int64_t>(parameters.batch_size) + 1}),
                      "DynamicSparseAttention: row_offsets must have shape (batch_size + 1).");
    // One request, or prompts: every request has sequence_length rows.
    if (parameters.batch_size > 1 && parameters.sequence_length <= 8) data.row_offsets = row_offsets->Data<int32_t>();
  }
  // A batch-1 verify window only needs the rows the MoE offload computes (see DynamicSparseAttentionData). The QSA
  // indexer skips the same rows under the same switch, so their selections are never read.
  static const bool use_active_rows = ParseEnvironmentVariableWithDefault<int>("ORT_QSA_ACTIVE_ROWS", 1) != 0;
  if (use_active_rows && parameters.batch_size == 1 && parameters.sequence_length >= 2 &&
      parameters.sequence_length <= 8) {
    data.active_rows = CapturedDecodeActiveRows(Stream(context));
  }

  cudaStream_t stream = Stream(context);
  // Side-plane outputs carry the updated per-token scales forward. When ORT did not alias them with the inputs,
  // start from the past planes; the append kernel then writes the new tokens' scales into the present planes.
  auto prepare_side_output = [&](const Tensor* side_in, Tensor* side_out) -> Status {
    if (side_out == nullptr || side_out->MutableDataRaw() == side_in->DataRaw() || side_in->SizeInBytes() == 0) {
      return Status::OK();
    }
    CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(side_out->MutableDataRaw(), side_in->DataRaw(), side_in->SizeInBytes(),
                                         cudaMemcpyDeviceToDevice, stream));
    return Status::OK();
  };
  ORT_RETURN_IF_ERROR(prepare_side_output(key_scale, key_side_output));
  ORT_RETURN_IF_ERROR(prepare_side_output(value_scale, value_side_output));
  IAllocatorUniquePtr<uint8_t> key_side_scratch;
  IAllocatorUniquePtr<uint8_t> value_side_scratch;
  if (dynamic_kv) {
    // The new tokens' payload and their scales must land in the same place: both in the present outputs, or both in
    // scratch when the present outputs are omitted. Never update the caller's key_scale / value_scale inputs unless
    // the runtime aliased them with the side outputs.
    ORT_RETURN_IF((present_key_output != nullptr) != (key_side_output != nullptr) ||
                      (present_value_output != nullptr) != (value_side_output != nullptr),
                  "DynamicSparseAttention: dynamic KV formats require present_key_side / present_value_side exactly "
                  "when present_key / present_value are produced.");
    auto side_target = [&](const Tensor* side_in, Tensor* side_out, IAllocatorUniquePtr<uint8_t>& scratch,
                           void*& target) -> Status {
      if (side_out != nullptr) {
        target = side_out->MutableDataRaw();
        return Status::OK();
      }
      scratch = GetScratchBuffer<uint8_t>(side_in->SizeInBytes(), GetComputeStream(context));
      if (side_in->SizeInBytes() > 0) {
        CUDA_RETURN_IF_ERROR(cudaMemcpyAsync(scratch.get(), side_in->DataRaw(), side_in->SizeInBytes(),
                                             cudaMemcpyDeviceToDevice, stream));
      }
      target = scratch.get();
      return Status::OK();
    };
    ORT_RETURN_IF_ERROR(side_target(key_scale, key_side_output, key_side_scratch, data.key_side));
    ORT_RETURN_IF_ERROR(side_target(value_scale, value_side_output, value_side_scratch, data.value_side));
  }
  if (strict_validation_) {
    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    CUDA_RETURN_IF_ERROR(cudaStreamIsCapturing(stream, &capture_status));
    ORT_RETURN_IF_NOT(capture_status == cudaStreamCaptureStatusNone,
                      "DynamicSparseAttention strict validation is not supported during CUDA graph capture.");
  }

  IAllocatorUniquePtr<int32_t> validation_error_scratch;
  int32_t* validation_error = nullptr;
  if (validation_status_output != nullptr) {
    validation_error = validation_status_output->MutableData<int32_t>();
  } else if (strict_validation_) {
    validation_error_scratch = GetScratchBuffer<int32_t>(1, GetComputeStream(context));
    validation_error = validation_error_scratch.get();
  }
  // Nothing in this op reads the validation status: it is an output (aggregated over the layers and checked when
  // the speculative prefix is committed). So in captured graphs, which replay every decode step, its two kernels run
  // on a side stream next to the attention and join this stream before the op ends. The workspace stays allocated
  // until then.
  IAllocatorUniquePtr<uint32_t> validation_workspace;
  const CudaSideLane* validation_lane = nullptr;
  struct LaneJoin {
    cudaStream_t stream;
    const CudaSideLane* lane = nullptr;
    ~LaneJoin() {
      if (lane != nullptr) {
        static_cast<void>(cudaEventRecord(lane->join, lane->stream));
        static_cast<void>(cudaStreamWaitEvent(stream, lane->join, 0));
      }
    }
  } lane_join{stream};
  if (validation_error != nullptr) {
    const size_t validation_workspace_elements =
        GetDynamicSparseAttentionValidationWorkspaceSize(
            parameters, GetDeviceProp().sharedMemPerBlock);
    validation_workspace = GetScratchBuffer<uint32_t>(validation_workspace_elements, GetComputeStream(context));
    const int committed_length_stride =
        (committed_length != nullptr && committed_length->Shape().Size() == parameters.batch_size &&
         parameters.batch_size > 1)
            ? 1
            : 0;
    cudaStream_t validation_stream = stream;
    if (validation_side_stream_ && !strict_validation_) {
      // A thread whose first run captures has no lane yet and keeps the validation in line.
      validation_lane = validation_lanes_.Get(stream);
      cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
      CUDA_RETURN_IF_ERROR(cudaStreamIsCapturing(stream, &capture_status));
      if (validation_lane != nullptr && capture_status == cudaStreamCaptureStatusActive) {
        CUDA_RETURN_IF_ERROR(cudaEventRecord(validation_lane->fork, stream));
        CUDA_RETURN_IF_ERROR(cudaStreamWaitEvent(validation_lane->stream, validation_lane->fork, 0));
        lane_join.lane = validation_lane;
        validation_stream = validation_lane->stream;
      }
    }
    ORT_RETURN_IF_ERROR(ValidateDynamicSparseAttentionOnDevice(
        validation_stream, data.selected_indices, data.selected_counts, data.seqlens_k,
        data.position_ids, parameters, validation_error, validation_workspace.get(),
        GetDeviceProp().sharedMemPerBlock, strict_validation_, data.key_scale, data.value_scale,
        committed_length == nullptr ? nullptr : committed_length->Data<int32_t>(),
        committed_length_stride, data.active_rows, data.row_offsets));
  }

  const bool initialize_key_cache = data.past_key != data.present_key;
  const bool initialize_value_cache = data.past_value != data.present_value;

  // Streamed KV hot-cache / prefill-stage path when configured (`ep.cuda.dsa_kv_hot_cache_tokens` > 0) and
  // `cache_capacity` exceeds the hot-cache window for single-batch main-KV attention.
  // Hold `hc_lock` across the full enqueue sequence, retain per-binding/geometry slots once captured into a CUDA
  // graph (so resizing or alternating graph bindings never frees or aliases another graph's hot cache), and invalidate
  // tracked residency whenever a bypassed run overwrites the same backing present buffers.
  DsaKvPrefillStage prefill_stage_desc{};
  DevicePrefillStageEntry* locked_stage_entry = nullptr;
  DsaKvHotCacheSlot* active_hot_slot = nullptr;
  std::unique_lock<std::mutex> hc_lock;
  std::unique_lock<std::mutex> stage_lock;
  cudaStreamCaptureStatus stream_cap_status = cudaStreamCaptureStatusNone;
  CUDA_RETURN_IF_ERROR(cudaStreamIsCapturing(stream, &stream_cap_status));
  const bool eligible_for_hot_cache =
      !dynamic_kv && kv_hot_cache_tokens_ > 0 &&
      parameters.batch_size == 1 &&
      parameters.selected_kv_source == DynamicSparseAttentionKvSource::kMain &&
      !initialize_key_cache && !initialize_value_cache;
  bool used_hot_cache_path = false;
  if (eligible_for_hot_cache) {
    const int64_t n_blocks_64 =
        (static_cast<int64_t>(parameters.cache_capacity) + kDsaKvHotPageTokens - 1) / kDsaKvHotPageTokens;
    int64_t n_slots_64 = std::max<int64_t>(
        16, (static_cast<int64_t>(kv_hot_cache_tokens_) + kDsaKvHotPageTokens - 1) / kDsaKvHotPageTokens);
    // Enforce >= 8 * (max_selected / 4 + 2) slots (4,112 slots = 16,448 tokens for S=8, budget=2048) on full-scale
    // QSA layers (`max_selected >= 512`) so 8-row speculative verification never overflows its hot cache.
    if (parameters.max_selected >= 512) {
      const int64_t min_s8_slots =
          8 * ((static_cast<int64_t>(parameters.max_selected) + kDsaKvHotPageTokens - 1) / kDsaKvHotPageTokens + 2);
      n_slots_64 = std::max(n_slots_64, min_s8_slots);
    }
    if (n_slots_64 < n_blocks_64) {
      const int n_blocks = static_cast<int>(n_blocks_64);
      const int n_slots = static_cast<int>(n_slots_64);
      auto is_host_ptr = [](const void* ptr) -> bool {
        if (ptr == nullptr) return false;
        cudaPointerAttributes attr{};
        const cudaError_t attr_err = cudaPointerGetAttributes(&attr, ptr);
        if (attr_err != cudaSuccess) {
          static_cast<void>(cudaGetLastError());
          return false;
        }
        return attr.type != cudaMemoryTypeDevice;
      };
      const bool is_host_backed_kv = is_host_ptr(data.present_key) || is_host_ptr(data.present_value);
      if (is_host_backed_kv) {
        int dev_id = 0;
        CUDA_RETURN_IF_ERROR(cudaGetDevice(&dev_id));
        const int hot_capacity = n_slots * kDsaKvHotPageTokens;
        const size_t hot_kv_bytes = SafeInt<size_t>(parameters.kv_num_heads) *
                                    static_cast<size_t>(hot_capacity) *
                                    static_cast<size_t>(parameters.head_size) * cache_element_bytes;

        hc_lock = std::unique_lock<std::mutex>(hot_cache_mutex_);
        if (!hot_cache_state_) hot_cache_state_ = std::make_unique<DsaKvHotCacheState>();
        if (!hot_cache_state_->registered_with_stage_pool) {
          hot_cache_state_->device_id = dev_id;
          SharedDsaPrefillStagePool::Instance().Retain(dev_id);
          hot_cache_state_->registered_with_stage_pool = true;
        }

        // Each hot-cache map caches blocks of the KV buffers it is bound to, so a second map over the same buffer
        // would keep serving blocks that this run overwrites. Keep at most one live map per KV buffer. A map owned
        // by a CUDA graph captured on another stream cannot be invalidated in order with this run (ready_event only
        // tracks eager submissions, not graph replays), so reject that conflicting use before writing any KV.
        const auto aliases_binding = [&](const DsaKvHotCacheSlot& s) {
          return (data.present_key != nullptr && s.bound_present_key == data.present_key) ||
                 (data.present_value != nullptr && s.bound_present_value == data.present_value);
        };
        for (const auto& s : hot_cache_state_->slots) {
          if (s && s->used_in_capture && s->captured_stream != stream && aliases_binding(*s)) {
            return ORT_MAKE_STATUS(
                ONNXRUNTIME, FAIL,
                "DynamicSparseAttention: cannot use KV buffers whose hot cache is owned by a CUDA graph captured on "
                "another stream (replays of that graph would keep reading stale hot-cache blocks).");
          }
        }

        // Locate a slot bound to the exact (present_key, present_value, geometry). Any captured slot left here was
        // captured on this stream.
        DsaKvHotCacheSlot* matched_slot = nullptr;
        DsaKvHotCacheSlot* reusable_eager_slot = nullptr;
        for (auto& s : hot_cache_state_->slots) {
          if (!s) continue;
          const bool same_binding =
              (s->bound_present_key == data.present_key && s->bound_present_value == data.present_value);
          const bool same_geom =
              (s->hot_key_buf != nullptr && s->allocated_blocks == n_blocks &&
               s->allocated_slots == n_slots && s->allocated_kv_bytes == hot_kv_bytes);
          if (same_binding && same_geom) {
            matched_slot = s.get();
            break;
          }
          if (!s->used_in_capture && reusable_eager_slot == nullptr) {
            reusable_eager_slot = s.get();
          }
        }

        if (matched_slot == nullptr) {
          if (stream_cap_status != cudaStreamCaptureStatusNone) {
            return ORT_MAKE_STATUS(
                ONNXRUNTIME, FAIL,
                "DynamicSparseAttention: cannot allocate or resize KV hot cache during CUDA graph capture.");
          }
          if (reusable_eager_slot != nullptr) {
            matched_slot = reusable_eager_slot;
          } else {
            hot_cache_state_->slots.push_back(std::make_unique<DsaKvHotCacheSlot>());
            matched_slot = hot_cache_state_->slots.back().get();
          }
        }

        // Invalidate every other eager map over these KV buffers in stream order and unbind it so it can be reused.
        // A captured map cannot coexist with a second map: its replays update only their own map and never run the
        // host code that would invalidate the other one.
        for (auto& s : hot_cache_state_->slots) {
          if (!s || s.get() == matched_slot || s->map.ctl == nullptr || !aliases_binding(*s)) continue;
          if (s->used_in_capture) {
            return ORT_MAKE_STATUS(
                ONNXRUNTIME, FAIL,
                "DynamicSparseAttention: cannot create a second hot-cache map for KV buffers cached by a captured "
                "CUDA graph (bind the same present_key/present_value pair and cache geometry as the capture).");
          }
          if (stream_cap_status != cudaStreamCaptureStatusNone) {
            return ORT_MAKE_STATUS(
                ONNXRUNTIME, FAIL,
                "DynamicSparseAttention: cannot capture hot-cache execution while another hot-cache map caches "
                "the same KV buffers.");
          }
          if (s->ready_event == nullptr) {
            CUDA_RETURN_IF_ERROR(cudaEventCreateWithFlags(&s->ready_event, cudaEventDisableTiming));
          }
          if (s->has_last_stream && s->last_stream != stream) {
            CUDA_RETURN_IF_ERROR(cudaStreamWaitEvent(stream, s->ready_event, 0));
          }
          ORT_RETURN_IF_ERROR(ResetDsaKvHotCacheMap(stream, s->map));
          CUDA_RETURN_IF_ERROR(cudaEventRecord(s->ready_event, stream));
          s->last_stream = stream;
          s->has_last_stream = true;
          s->bound_present_key = nullptr;
          s->bound_present_value = nullptr;
        }

        const bool binding_changed =
            (matched_slot->bound_present_key != data.present_key ||
             matched_slot->bound_present_value != data.present_value);
        const bool had_prior_binding =
            (matched_slot->bound_present_key != nullptr || matched_slot->bound_present_value != nullptr);

        if (stream_cap_status == cudaStreamCaptureStatusNone) {
          if (matched_slot->ready_event == nullptr) {
            CUDA_RETURN_IF_ERROR(cudaEventCreateWithFlags(&matched_slot->ready_event, cudaEventDisableTiming));
          }
          if (matched_slot->has_last_stream && matched_slot->last_stream != stream) {
            CUDA_RETURN_IF_ERROR(cudaStreamWaitEvent(stream, matched_slot->ready_event, 0));
          }
        } else if (matched_slot->has_last_stream && matched_slot->last_stream != stream &&
                   matched_slot->ready_event != nullptr) {
          const cudaError_t q_err = cudaEventQuery(matched_slot->ready_event);
          if (q_err == cudaSuccess) {
            matched_slot->last_stream = nullptr;
            matched_slot->has_last_stream = false;
          } else {
            if (q_err != cudaErrorNotReady) static_cast<void>(cudaGetLastError());
            return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL,
                                   "DynamicSparseAttention: cannot capture hot-cache execution on a different stream "
                                   "while prior stream work on the shared hot cache is still in flight.");
          }
        }

        bool state_was_reset = false;
        ORT_RETURN_IF_ERROR(EnsureDsaHotCacheSlot(
            *matched_slot, dev_id, n_blocks, n_slots, cache_element_bytes,
            parameters.kv_num_heads, parameters.head_size, stream, &state_was_reset));
        matched_slot->bound_present_key = data.present_key;
        matched_slot->bound_present_value = data.present_value;
        if (binding_changed && had_prior_binding && !state_was_reset) {
          ORT_RETURN_IF_ERROR(ResetDsaKvHotCacheMap(stream, matched_slot->map));
        }
        if (stream_cap_status != cudaStreamCaptureStatusNone) {
          matched_slot->used_in_capture = true;
          matched_slot->captured_stream = stream;
        }
        active_hot_slot = matched_slot;
        data.hot_cache = &matched_slot->map;
        used_hot_cache_path = true;

        const int eff_local =
            (parameters.attention_mode == DynamicSparseAttentionMode::kLocalPlusSelected && parameters.local_window_size > 0)
                ? std::min(parameters.local_window_size, parameters.cache_capacity)
                : 0;
        const int single_row_blocks =
            (std::min(parameters.max_selected, parameters.cache_capacity) + kDsaKvHotPageTokens - 1) / kDsaKvHotPageTokens +
            (eff_local + kDsaKvHotPageTokens - 1) / kDsaKvHotPageTokens + 2;
        const bool fits_decode_hot_cache =
            parameters.sequence_length <= 8 &&
            n_slots >= single_row_blocks + 2 * parameters.sequence_length;
        if (fits_decode_hot_cache) {
          data.use_hot_cache_decode = true;
        } else {
          ORT_RETURN_IF_NOT(stream_cap_status == cudaStreamCaptureStatusNone,
                            "DynamicSparseAttention: prefill KV staging is only supported outside CUDA graph capture.");
          locked_stage_entry = &SharedDsaPrefillStagePool::Instance().EntryForDevice(dev_id);
          stage_lock = std::unique_lock<std::mutex>(locked_stage_entry->mu);
          bool stage_available = false;
          ORT_RETURN_IF_ERROR(SharedDsaPrefillStagePool::Instance().EnsureLocked(
              *locked_stage_entry, cache_bytes, n_blocks, stream, prefill_stage_desc, &stage_available));
          if (stage_available) {
            data.prefill_stage = &prefill_stage_desc;
          } else {
            // Budget exceeded or VRAM allocation failed: fall back directly to the mapped host-backed KV cache
            // and clear the hot-cache residency map so later decode runs re-populate cleanly from host KV.
            stage_lock.unlock();
            locked_stage_entry = nullptr;
            ORT_RETURN_IF_ERROR(ResetDsaKvHotCacheMap(stream, matched_slot->map));
            data.hot_cache = nullptr;
          }
        }
      }
    }
  }

  // If this run bypassed the hot-cache path (e.g. out-of-place initialization or larger batch) while modifying
  // present buffers tracked by any hot-cache slot, invalidate those slots in stream order so later in-place runs
  // cannot read stale hot-cache residency. Reject before any map reset or cache write if a matching slot is owned
  // by a CUDA graph captured on another stream (ready_event only tracks eager work, not graph replays).
  if (!used_hot_cache_path && kv_hot_cache_tokens_ > 0) {
    std::lock_guard<std::mutex> inv_lock(hot_cache_mutex_);
    if (hot_cache_state_) {
      for (const auto& s : hot_cache_state_->slots) {
        if (!s || s->map.ctl == nullptr) continue;
        const bool aliases_present =
            (data.present_key != nullptr && s->bound_present_key == data.present_key) ||
            (data.present_value != nullptr && s->bound_present_value == data.present_value);
        if (!aliases_present) continue;
        if (s->used_in_capture && s->captured_stream != stream) {
          return ORT_MAKE_STATUS(
              ONNXRUNTIME, FAIL,
              "DynamicSparseAttention: cannot bypass hot-cache execution on a different CUDA stream for KV buffers "
              "currently owned by a captured CUDA graph (graph replays on another stream cannot be synchronized via "
              "eager events).");
        }
      }
      for (auto& s : hot_cache_state_->slots) {
        if (!s || s->map.ctl == nullptr) continue;
        const bool aliases_present =
            (data.present_key != nullptr && s->bound_present_key == data.present_key) ||
            (data.present_value != nullptr && s->bound_present_value == data.present_value);
        if (!aliases_present) continue;
        if (stream_cap_status == cudaStreamCaptureStatusNone) {
          if (s->ready_event == nullptr) {
            CUDA_RETURN_IF_ERROR(cudaEventCreateWithFlags(&s->ready_event, cudaEventDisableTiming));
          }
          if (s->has_last_stream && s->last_stream != stream) {
            CUDA_RETURN_IF_ERROR(cudaStreamWaitEvent(stream, s->ready_event, 0));
          }
        }
        ORT_RETURN_IF_ERROR(ResetDsaKvHotCacheMap(stream, s->map));
        if (stream_cap_status == cudaStreamCaptureStatusNone && s->ready_event != nullptr) {
          if (cudaEventRecord(s->ready_event, stream) != cudaSuccess) {
            static_cast<void>(cudaGetLastError());
          }
          s->last_stream = stream;
          s->has_last_stream = true;
        }
      }
    }
  }

  std::unique_lock<std::mutex> cptc_lock;
  IAllocatorUniquePtr<int32_t> cptc_effective_seqlens;
  if (IsDsaCptcMode(dynamic_kv_mode_)) {
    ORT_RETURN_IF_NOT(stream_cap_status == cudaStreamCaptureStatusNone,
                      "DynamicSparseAttention: SealKV CPTC does not support CUDA graph capture.");
    ORT_RETURN_IF_NOT(data.past_key == data.present_key && data.past_value == data.present_value &&
                          key_scale->DataRaw() == data.key_side && value_scale->DataRaw() == data.value_side,
                      "DynamicSparseAttention: SealKV CPTC requires in-place K/V and side-plane bindings.");
    cptc_lock = std::unique_lock<std::mutex>(hot_cache_mutex_);
    if (!cptc_dense_state_) {
      cptc_dense_state_ = std::make_unique<DsaCptcDenseCacheState>();
    }
    auto& st = *cptc_dense_state_;
    ORT_RETURN_IF_NOT(st.usable, "DynamicSparseAttention: SealKV CPTC completion event failed.");
    int dev_id = 0;
    CUDA_RETURN_IF_ERROR(cudaGetDevice(&dev_id));
    if (st.ready == nullptr) {
      CUDA_RETURN_IF_ERROR(cudaEventCreateWithFlags(&st.ready, cudaEventDisableTiming));
      st.device_id = dev_id;
    }
    ORT_RETURN_IF_NOT(st.device_id == dev_id, "DynamicSparseAttention: SealKV CPTC cannot change devices.");
    if (st.recorded) CUDA_RETURN_IF_ERROR(cudaStreamWaitEvent(stream, st.ready, 0));
    const std::array<const void*, 4> binding{data.past_key, data.past_value, data.key_side, data.value_side};
    const bool same_cache = st.allocated_batch == parameters.batch_size && st.device_id == dev_id &&
                            st.binding == binding && st.capacity == parameters.cache_capacity &&
                            st.head_size == parameters.head_size && st.kv_heads == parameters.kv_num_heads;
    const size_t row_bytes = SafeInt<size_t>(parameters.batch_size) * sizeof(int32_t);
    if (!same_cache) {
      st.ReleaseCurrent();
      st.device_id = dev_id;
      const int alloc_batch = parameters.batch_size;
      const size_t sink_bytes = SafeInt<size_t>(alloc_batch) * parameters.kv_num_heads *
                                kDsaCptcSinkTokens * parameters.head_size * sizeof(BFloat16);
      const size_t ring_bytes = SafeInt<size_t>(alloc_batch) * parameters.kv_num_heads *
                                kDsaCptcRingTokens * parameters.head_size * sizeof(BFloat16);
      auto alloc_or_fail = [&](void** ptr, size_t bytes) -> Status {
        const cudaError_t err = cudaMalloc(ptr, bytes);
        if (err != cudaSuccess) {
          st.ReleaseCurrent();
          return CUDA_CALL(err);
        }
        return Status::OK();
      };
      ORT_RETURN_IF_ERROR(alloc_or_fail(&st.cache.sink_key, sink_bytes));
      ORT_RETURN_IF_ERROR(alloc_or_fail(&st.cache.sink_value, sink_bytes));
      ORT_RETURN_IF_ERROR(alloc_or_fail(&st.cache.ring_key, ring_bytes));
      ORT_RETURN_IF_ERROR(alloc_or_fail(&st.cache.ring_value, ring_bytes));
      void* se_ptr = nullptr;
      ORT_RETURN_IF_ERROR(alloc_or_fail(&se_ptr, row_bytes));
      st.cache.sealed_end = reinterpret_cast<int32_t*>(se_ptr);
      void* committed_ptr = nullptr;
      ORT_RETURN_IF_ERROR(alloc_or_fail(&committed_ptr, row_bytes));
      st.cache.committed_length = reinterpret_cast<int32_t*>(committed_ptr);
      // -1 marks every row uninitialized, so only a step starting at position zero is accepted.
      const cudaError_t init_err = cudaMemsetAsync(st.cache.committed_length, 0xFF, row_bytes, stream);
      if (init_err != cudaSuccess) {
        st.ReleaseCurrent();
        return CUDA_CALL(init_err);
      }

      st.allocated_batch = alloc_batch;
      st.capacity = parameters.cache_capacity;
      st.head_size = parameters.head_size;
      st.kv_heads = parameters.kv_num_heads;
      st.binding = binding;
    }
    // Lifecycle and rollback checks run on the device so a step never waits for the host. A rejected row keeps its
    // window and cursor, and its output is NaN (and validation_status, when connected, reports the error).
    cptc_effective_seqlens = GetScratchBuffer<int32_t>(parameters.batch_size, GetComputeStream(context));
    ORT_RETURN_IF_ERROR(LaunchDsaCptcPreflight(
        stream, st.cache, data.seqlens_k, cptc_effective_seqlens.get(), validation_error, parameters.batch_size,
        parameters.sequence_length, parameters.kv_num_heads, parameters.head_size, parameters.cache_capacity,
        /*require_all_rows_valid=*/strict_validation_));
    if (strict_validation_) {
      ORT_RETURN_IF_ERROR(ReadDynamicSparseAttentionValidationStatus(stream, validation_error));
    }
    data.seqlens_k = cptc_effective_seqlens.get();
    data.cptc_dense_cache = &st.cache;
  }

  const size_t attention_workspace_elements =
      GetDynamicSparseAttentionWorkspaceSize(
          parameters, sizeof(CudaT), GetDeviceProp().sharedMemPerBlock, quantized_cache, fp16_cache,
          data.use_hot_cache_decode, dynamic_kv_mode_, std::is_same_v<T, BFloat16>, data.head_sink != nullptr);
  auto attention_workspace =
      GetScratchBuffer<float>(attention_workspace_elements, GetComputeStream(context));
  data.attention_workspace = attention_workspace.get();

  IAllocatorUniquePtr<uint8_t> union_workspace;
  static const bool enable_int8_union =
      ParseEnvironmentVariableWithDefault<int>("ORT_DSA_INT8_UNION_PREFILL", 1) != 0;
  std::function<void*(size_t)> allocate_union_workspace;
  if (enable_int8_union) {
    allocate_union_workspace = [&](size_t bytes) {
      union_workspace = GetScratchBuffer<uint8_t>(bytes, GetComputeStream(context));
      return union_workspace.get();
    };
  }

  Status launch_status = LaunchDynamicSparseAttention<CudaT>(
      stream, parameters, data, initialize_key_cache, initialize_value_cache, GetDeviceProp(),
      allocate_union_workspace);
  if (cptc_lock.owns_lock()) {
    auto& st = *cptc_dense_state_;
    Status commit_status;
    if (launch_status.IsOK()) {
      commit_status = LaunchDsaCptcCommit<CudaT>(
          stream, st.cache, cptc_effective_seqlens.get(), data.output, parameters.batch_size,
          SafeInt<int64_t>(parameters.sequence_length) * parameters.query_hidden_size, data.active_rows,
          parameters.sequence_length);
    }
    if (!launch_status.IsOK() || !commit_status.IsOK()) {
      // A partially enqueued step leaves the window undefined; require the next step to restart at position zero.
      const size_t row_bytes = SafeInt<size_t>(parameters.batch_size) * sizeof(int32_t);
      if (cudaMemsetAsync(st.cache.committed_length, 0xFF, row_bytes, stream) != cudaSuccess) {
        static_cast<void>(cudaGetLastError());
        st.usable = false;
      }
    }
    const auto completion = cudaEventRecord(st.ready, stream);
    st.usable = st.usable && completion == cudaSuccess;
    if (completion == cudaSuccess) {
      st.recorded = true;
    } else {
      static_cast<void>(CUDA_CALL(cudaStreamSynchronize(stream)));
    }
    CUDA_RETURN_IF_ERROR(completion);
    ORT_RETURN_IF_ERROR(commit_status);
  }
  if (locked_stage_entry != nullptr) {
    if (cudaEventRecord(locked_stage_entry->ready_event, stream) != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
    }
    locked_stage_entry->last_stream = stream;
    locked_stage_entry->has_last_stream = true;
  }
  if (hc_lock.owns_lock() && active_hot_slot != nullptr && active_hot_slot->ready_event != nullptr &&
      stream_cap_status == cudaStreamCaptureStatusNone) {
    if (cudaEventRecord(active_hot_slot->ready_event, stream) != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
    }
    active_hot_slot->last_stream = stream;
    active_hot_slot->has_last_stream = true;
  }
  return launch_status;
}

template class DynamicSparseAttention<float>;
template class DynamicSparseAttention<MLFloat16>;
template class DynamicSparseAttention<BFloat16>;

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
