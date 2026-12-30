// SharedExpertBlockV1 and NVFP4 RowMajor CPU/GPU shared expert layouts and kernels.
// See dev/docs/qmoe_offload_design_v3.md (Sections 5, 6, 8, and F12).
// This header is intentionally independent of ORT internal headers so it can be unit-tested standalone.
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(_MSC_VER) && (defined(_M_AMD64) || defined(_M_IX86))
#include <intrin.h>
#endif

namespace onnxruntime {
namespace contrib {
namespace qmoe_shared {

constexpr int64_t kBlockSize = 32;          // K values per FP16 scale (SharedExpertBlockV1 INT4)
constexpr int64_t kNvfp4BlockSize = 16;     // K values per Float8E4M3FN scale (NVFP4)
constexpr int64_t kMxfp4BlockSize = 32;     // K values per Float8E8M0 scale (MXFP4)
constexpr int64_t kColumnsInterleaved = 4;  // ColumnMajorTileInterleave<64,4>
constexpr int64_t kRowsPerTile = 64;        // K values per interleave tile
constexpr size_t kBankAlignment = 256;
constexpr int kMaxRowsPerCall = 8;

constexpr int64_t kRequiredWeightsPrepacked = 1;
constexpr const char* kSharedLayoutId = "ort.qmoe.w4a16.block32.shared.v1";
constexpr const char* kNvfp4RowMajorLayoutId = "ort.qmoe.nvfp4.block16.rowmajor.v1";
constexpr const char* kNvfp4SharedLayoutId = "ort.qmoe.nvfp4.block16.shared.v1";
constexpr const char* kMxfp4RowMajorLayoutId = "ort.qmoe.mxfp4.block32.rowmajor.v1";
constexpr const char* kMxfp4SharedLayoutId = "ort.qmoe.mxfp4.block32.shared.v1";

bool IsAcceptedPrepackContract(int64_t weights_prepacked, int64_t block_size);
bool IsAcceptedNvfp4PrepackContract(int64_t weights_prepacked, int64_t block_size);
bool IsAcceptedMxfp4PrepackContract(int64_t weights_prepacked, int64_t block_size);

// Standalone checked arithmetic helpers (F12).
inline bool CheckedMulSize(size_t a, size_t b, size_t* out) noexcept {
  if (out == nullptr) return false;
  if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
  *out = a * b;
  return true;
}

inline bool CheckedAddSize(size_t a, size_t b, size_t* out) noexcept {
  if (out == nullptr) return false;
  if (b > std::numeric_limits<size_t>::max() - a) return false;
  *out = a + b;
  return true;
}

inline bool CheckedAlignUp(size_t v, size_t alignment, size_t* out) noexcept {
  if (out == nullptr || alignment == 0 || (alignment & (alignment - 1)) != 0) return false;
  const size_t mask = alignment - 1;
  if (v > std::numeric_limits<size_t>::max() - mask) return false;
  *out = (v + mask) & ~mask;
  return true;
}

// Validates that E * stride and external [offset, offset + length) cannot overflow (F12).
bool ValidateExpertStorageRange(int64_t num_experts, size_t stride, uint64_t external_offset,
                                uint64_t external_length, size_t* total_bytes = nullptr) noexcept;

// Returns true only when [data, data + bytes) is a verified read-only regular-file mapping
// whose pages can be safely discarded and reloaded from the underlying file.
bool IsFileBackedReadOnlyMapping(const void* data, size_t bytes) noexcept;

// Evicts whole OS pages inside [data, data + bytes) only when the range is a verified
// read-only regular-file mapping; returns the number of evicted bytes (0 for heap/anonymous memory).
size_t EvictFileBackedHostPages(const void* data, size_t bytes) noexcept;

// Lease descriptor recording actual pointer alignment alongside length and optional owner (F12 & Section 6).
struct ExpertBlockLease {
  const uint8_t* data = nullptr;
  size_t length = 0;
  size_t alignment = 0;
  uint64_t content_id = 0;
};

struct ExpertKey {
  uint64_t model_content_id = 0;
  int64_t layer_index = 0;
  int32_t expert_id = 0;
  int64_t layout_version = 1;
  uint64_t weight_revision = 0;
};

// Each store represents one layer, layout version, and weight revision. Keyed lookup
// checks the model content ID (when both IDs are nonzero) and expert ID only;
// callers must select the store for the other key fields.
// Zero-copy tensor-backed ExpertStore seam (v3 Section 6).
class TensorExpertStore {
 public:
  TensorExpertStore() = default;
  bool Initialize(const void* base_ptr, size_t total_bytes, int64_t num_experts, size_t expert_stride,
                  size_t min_required_alignment = 2, uint64_t model_content_id = 0) noexcept;

  bool AcquireReady(int32_t expert_id, ExpertBlockLease* out_lease) const noexcept;
  bool AcquireReady(const ExpertKey& key, ExpertBlockLease* out_lease) const noexcept {
    if (key.model_content_id != 0 && model_content_id_ != 0 && key.model_content_id != model_content_id_) {
      return false;
    }
    return AcquireReady(key.expert_id, out_lease);
  }
  bool Prefetch(const int32_t* expert_ids, size_t count, uint64_t generation) const noexcept;

  const ExpertBlockLease& FullStoreLease() const noexcept { return store_lease_; }
  int64_t NumExperts() const noexcept { return num_experts_; }
  size_t ExpertStride() const noexcept { return expert_stride_; }
  uint64_t ContentId() const noexcept { return model_content_id_; }

 private:
  ExpertBlockLease store_lease_{};
  int64_t num_experts_ = 0;
  size_t expert_stride_ = 0;
  size_t min_alignment_ = 2;
  uint64_t model_content_id_ = 0;
};

// Asynchronous SSD-backed ExpertStore with bounded host RAM LRU cache, pin-counted leases,
// and background generation-tagged prefetch worker (v3 Section 6, Section 10 & P3).
class FileExpertStore {
 public:
  static constexpr int kLoadChunksPerExpert = 4;
  struct MappedBank {
    const void* data = nullptr;
    size_t expert_bytes = 0;
    size_t block_offset = 0;
    // When supplied, data must equal the immutable file bytes at file_offset for
    // the lifetime of the store, including when the bank is small and kept resident.
    const char* file_path = nullptr;
    uint64_t file_offset = 0;
  };
  FileExpertStore() = default;
  ~FileExpertStore() noexcept;
  FileExpertStore(const FileExpertStore&) = delete;
  FileExpertStore& operator=(const FileExpertStore&) = delete;

  bool Initialize(const char* file_path, uint64_t file_offset, int64_t num_experts, size_t expert_stride,
                  size_t cache_slots, size_t min_required_alignment = 256,
                  uint64_t model_content_id = 0) noexcept;
  void Shutdown() noexcept;

  // Linux file-backed banks, read directly into the cache without repacking a second weight file.
  // Banks must remain immutable during initialization. Without an explicit file path, read-only
  // mappings are discovered via /proc/self/maps; heap banks up to 4 MiB are copied into owned backing.
  bool InitializeMapped(const MappedBank* banks, size_t bank_count, int64_t num_experts,
                        size_t expert_stride, size_t cache_slots,
                        uint64_t model_content_id = 0) noexcept;
  bool Evict(int32_t expert_id) noexcept;
  // Reassigns the Ready, unpinned cache slot of `old_id` to `new_id` without touching storage. Returns the slot
  // payload for the caller to fill (the slot is Loading, so readers of `new_id` wait), or nullptr if the slot
  // cannot be taken. Every successful call must be followed by FinishReplace(new_id, ok).
  uint8_t* BeginReplace(int32_t old_id, int32_t new_id) noexcept;
  void FinishReplace(int32_t new_id, bool ok) noexcept;
  // Multi-threaded miss loading: returns 0 if already Ready (fills out_ready_lease), 1 if a victim slot was
  // reserved in kLoading state (fills *out_slot_dst for kLoadChunksPerExpert parallel LoadExpertChunk calls
  // followed by FinishLoadExpert), or -1 if caller should fall back to AcquireReady.
  int BeginLoadExpert(int32_t expert_id, uint8_t** out_slot_dst, ExpertBlockLease* out_ready_lease) noexcept;
  bool LoadExpertChunk(int32_t expert_id, uint8_t* slot_dst, int chunk_idx) noexcept;
  bool FinishLoadExpert(int32_t expert_id, bool ok, ExpertBlockLease* out_lease) noexcept;
  bool TryAcquireCached(int32_t expert_id, ExpertBlockLease* out_lease) noexcept;
  bool ReadExpertDirect(int32_t expert_id, uint8_t* dst) noexcept;
  bool TryAcquireGroupCached(const int32_t* expert_ids, size_t count, ExpertBlockLease* out_leases) noexcept;
  bool AcquireGroupReady(const int32_t* expert_ids, size_t count, ExpertBlockLease* out_leases) noexcept;
  void ReleaseGroupLeases(const int32_t* expert_ids, size_t count) noexcept;
  void SnapshotExpertToSlot(int32_t* out_slots, int32_t max_experts) const noexcept;

  bool AcquireReady(int32_t expert_id, ExpertBlockLease* out_lease) noexcept;
  bool AcquireReady(const ExpertKey& key, ExpertBlockLease* out_lease) noexcept {
    if (key.model_content_id != 0 && model_content_id_ != 0 && key.model_content_id != model_content_id_) {
      return false;
    }
    return AcquireReady(key.expert_id, out_lease);
  }
  void ReleaseLease(int32_t expert_id) noexcept;
  bool Prefetch(const int32_t* expert_ids, size_t count, uint64_t generation) noexcept;
  void WaitPrefetchIdle() noexcept;

  bool IsInitialized() const noexcept { return initialized_; }
  int64_t NumExperts() const noexcept { return num_experts_; }
  size_t ExpertStride() const noexcept { return expert_stride_; }
  size_t CacheSlots() const noexcept { return cache_slots_; }
  uint8_t* CacheBase() const noexcept;
  size_t CacheBytes() const noexcept { return cache_slots_ * expert_stride_; }
  size_t ResidentBackingBytes() const noexcept;
  bool IsBankFileBacked(size_t bank_index) const noexcept;
  bool AreAllBanksFileBacked() const noexcept;
  uint64_t ContentId() const noexcept { return model_content_id_; }
  uint64_t CacheHits() const noexcept;
  uint64_t PrefetchHits() const noexcept;
  uint64_t SsdMisses() const noexcept;
  uint64_t BytesReadFromSsd() const noexcept;
  uint64_t BytesCopiedFromMemory() const noexcept;
  uint64_t ReadNanoseconds() const noexcept;
  void ResetStats() noexcept;

 private:
  bool InitializeStorage(const char* file_path, uint64_t file_offset, int64_t num_experts, size_t expert_stride,
                         size_t cache_slots, size_t min_required_alignment, uint64_t model_content_id,
                         const MappedBank* banks, size_t bank_count) noexcept;
  struct Impl;
  Impl* impl_ = nullptr;
  bool initialized_ = false;
  int64_t num_experts_ = 0;
  size_t expert_stride_ = 0;
  size_t cache_slots_ = 0;
  uint64_t model_content_id_ = 0;
};

size_t ComputePointerAlignment(const void* ptr) noexcept;
bool MakeExpertBlockLease(const void* ptr, size_t length, size_t min_required_alignment,
                          ExpertBlockLease* lease) noexcept;

struct ExpertLeaseGroup {
  const int32_t* expert_ids;
  size_t count;
};

using ExpertLeaseDeviceReadBarrier = bool (*)(void* context) noexcept;

inline bool ReleaseExpertLeaseGroupsAfterDeviceReads(FileExpertStore& store, const ExpertLeaseGroup* groups,
                                                     size_t group_count, ExpertLeaseDeviceReadBarrier barrier,
                                                     void* context) noexcept {
  if (group_count == 0) return true;
  if (groups == nullptr || barrier == nullptr || !barrier(context)) return false;
  for (size_t i = 0; i < group_count; ++i) {
    store.ReleaseGroupLeases(groups[i].expert_ids, groups[i].count);
  }
  return true;
}

// Owns one pin of a FileExpertStore cache entry and drops it on every exit path, including early returns and
// exceptions. A pinned entry cannot be evicted, so a leaked pin permanently removes a slot from a bounded cache.
//
// Device copies that read straight from the leased block must complete before the pin is dropped, otherwise the slot
// could be refilled under an in-flight read. Register the completion barrier with SetDeviceReadBarrier and call
// MarkDeviceReadsQueued before issuing the first such copy. If the barrier cannot confirm completion the pin is kept
// (quarantined) instead of being released.
class ScopedExpertLease {
 public:
  using DeviceReadBarrier = ExpertLeaseDeviceReadBarrier;

  ScopedExpertLease() noexcept = default;
  ScopedExpertLease(const ScopedExpertLease&) = delete;
  ScopedExpertLease& operator=(const ScopedExpertLease&) = delete;
  ~ScopedExpertLease() noexcept { static_cast<void>(Release()); }

  bool AcquireReady(FileExpertStore& store, int32_t expert_id, ExpertBlockLease* out_lease) noexcept {
    if (store_ != nullptr || !store.AcquireReady(expert_id, out_lease)) return false;
    Adopt(store, expert_id);
    return true;
  }

  bool TryAcquireCached(FileExpertStore& store, int32_t expert_id, ExpertBlockLease* out_lease) noexcept {
    if (store_ != nullptr || !store.TryAcquireCached(expert_id, out_lease)) return false;
    Adopt(store, expert_id);
    return true;
  }

  void SetDeviceReadBarrier(DeviceReadBarrier barrier, void* context) noexcept {
    barrier_ = barrier;
    barrier_context_ = context;
  }

  void MarkDeviceReadsQueued() noexcept { device_reads_queued_ = true; }

  // For callers that already synchronized the stream themselves and handled its error.
  void MarkDeviceReadsComplete() noexcept { device_reads_queued_ = false; }
  bool held() const noexcept { return store_ != nullptr; }

  // Drops the pin once queued device reads are confirmed complete. Returns false, keeping the pin, when completion
  // cannot be confirmed. Safe to call again.
  bool Release() noexcept {
    if (store_ == nullptr) return true;
    if (device_reads_queued_) {
      if (barrier_ == nullptr || !barrier_(barrier_context_)) return false;
      device_reads_queued_ = false;
    }
    store_->ReleaseLease(expert_id_);
    store_ = nullptr;
    return true;
  }

 private:
  void Adopt(FileExpertStore& store, int32_t expert_id) noexcept {
    store_ = &store;
    expert_id_ = expert_id;
    device_reads_queued_ = false;
  }

  FileExpertStore* store_ = nullptr;
  int32_t expert_id_ = -1;
  bool device_reads_queued_ = false;
  DeviceReadBarrier barrier_ = nullptr;
  void* barrier_context_ = nullptr;
};

// Stable ready-first slot permutation: places initially ready slots (slot_ready[s] >= ready_done_val)
// before demand-loading slots (slot_ready[s] < ready_done_val), preserving relative slot order within each partition.
// Returns true iff at least one ready slot appeared after a demand-loading slot (so the order changed).
template <typename PaddedAtomicIntT>
inline bool BuildReadyFirstSlotOrder(int group_size, const PaddedAtomicIntT* slot_ready,
                                     int ready_done_val, int* out_slot_order,
                                     int* out_ready_count = nullptr) noexcept {
  int write_idx = 0;
  bool seen_miss = false;
  bool reordered = false;
  for (int s = 0; s < group_size; ++s) {
    if (slot_ready[s].value.load(std::memory_order_relaxed) >= ready_done_val) {
      out_slot_order[write_idx++] = s;
      reordered |= seen_miss;
    } else {
      seen_miss = true;
    }
  }
  if (out_ready_count) *out_ready_count = write_idx;
  for (int s = 0; s < group_size; ++s) {
    if (slot_ready[s].value.load(std::memory_order_relaxed) < ready_done_val) {
      out_slot_order[write_idx++] = s;
    }
  }
  return reordered;
}

template <size_t MaxGroupSlots, typename PaddedAtomicIntT, typename OnSlotLeaseReadyFn,
          typename Fc1SlotTileFn, typename Fc2SlotTileFn, typename ParallelRunner>
inline bool RunReadyFirstFusedColdExpertGroup(
    FileExpertStore& store, int group_size, const int32_t* group_expert_ids,
    const int* miss_load_slots, size_t miss_load_count, uint8_t* const* slot_load_dst,
    ExpertBlockLease* group_ssd_leases, uint8_t* lease_held, int fc1_tasks, int fc2_tasks,
    PaddedAtomicIntT* slot_ready, PaddedAtomicIntT* fc1_done,
    OnSlotLeaseReadyFn&& on_slot_lease_ready,
    Fc1SlotTileFn&& fc1_task_for_slot, Fc2SlotTileFn&& fc2_task_for_slot,
    ParallelRunner&& run_parallel) {
  constexpr int kReadyDoneVal = FileExpertStore::kLoadChunksPerExpert + 1;
  const ptrdiff_t total_load =
      static_cast<ptrdiff_t>(miss_load_count) * FileExpertStore::kLoadChunksPerExpert;
  const ptrdiff_t total_fc1 = static_cast<ptrdiff_t>(group_size) * fc1_tasks;
  const ptrdiff_t total_fc2 = static_cast<ptrdiff_t>(group_size) * fc2_tasks;
  std::array<int, MaxGroupSlots> compute_slot_order;
  const bool reorder_slots =
      miss_load_count > 0 && group_size > 1 && static_cast<size_t>(group_size) <= MaxGroupSlots &&
      BuildReadyFirstSlotOrder(group_size, slot_ready, kReadyDoneVal, compute_slot_order.data());
  std::atomic<bool> load_failed{false};
  auto fused_task = [&](ptrdiff_t task) {
    if (task < total_load) {
      const int m_idx = static_cast<int>(task) / FileExpertStore::kLoadChunksPerExpert;
      const int chunk_idx = static_cast<int>(task) % FileExpertStore::kLoadChunksPerExpert;
      const int slot = miss_load_slots[m_idx];
      const int32_t exp_id = group_expert_ids[slot];
      if (!store.LoadExpertChunk(exp_id, slot_load_dst[slot], chunk_idx)) {
        load_failed.store(true, std::memory_order_release);
      }
      if (slot_ready[slot].value.fetch_add(1, std::memory_order_acq_rel) + 1 ==
          FileExpertStore::kLoadChunksPerExpert) {
        const bool ok = !load_failed.load(std::memory_order_acquire) &&
                        store.FinishLoadExpert(exp_id, true, &group_ssd_leases[slot]);
        if (!ok) {
          static_cast<void>(store.FinishLoadExpert(exp_id, false, nullptr));
          lease_held[slot] = 0;
          load_failed.store(true, std::memory_order_release);
        }
        for (int s = slot; s < group_size; ++s) {
          if (group_expert_ids[s] == exp_id) {
            if (s != slot) {
              group_ssd_leases[s] = group_ssd_leases[slot];
            }
            if (ok) {
              on_slot_lease_ready(s, group_ssd_leases[slot]);
            }
            slot_ready[s].value.store(kReadyDoneVal, std::memory_order_release);
          }
        }
      }
    } else if (task < total_load + total_fc1) {
      const ptrdiff_t fc1_idx = task - total_load;
      const int ord = static_cast<int>(fc1_idx) / fc1_tasks;
      const int col_tile = static_cast<int>(fc1_idx) % fc1_tasks;
      const int slot = reorder_slots ? compute_slot_order[static_cast<size_t>(ord)] : ord;
      while (slot_ready[slot].value.load(std::memory_order_acquire) < kReadyDoneVal) {
#if defined(_MSC_VER) && (defined(_M_AMD64) || defined(_M_IX86))
        _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#endif
      }
      if (!load_failed.load(std::memory_order_acquire)) {
        fc1_task_for_slot(slot, col_tile);
      }
      fc1_done[slot].value.fetch_add(1, std::memory_order_acq_rel);
    } else {
      const ptrdiff_t fc2_idx = task - total_load - total_fc1;
      const int ord = static_cast<int>(fc2_idx) / fc2_tasks;
      const int col_tile = static_cast<int>(fc2_idx) % fc2_tasks;
      const int slot = reorder_slots ? compute_slot_order[static_cast<size_t>(ord)] : ord;
      while (fc1_done[slot].value.load(std::memory_order_acquire) < fc1_tasks) {
#if defined(_MSC_VER) && (defined(_M_AMD64) || defined(_M_IX86))
        _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#endif
      }
      if (!load_failed.load(std::memory_order_acquire)) {
        fc2_task_for_slot(slot, col_tile);
      }
    }
  };
  run_parallel(total_load + total_fc1 + total_fc2, fused_task);
  return !load_failed.load(std::memory_order_acquire);
}

// Byte offsets of the six banks inside one SharedExpertBlockV1 expert block.
// FC1 is the fused interleaved gate/up projection [2I,H]; FC2 is [H,I].
// Scales are FP16 block-major [K/32,N]; biases are FP16 [N].
struct ExpertBlockLayout {
  int64_t hidden = 0;
  int64_t inter = 0;
  size_t fc1_weights = 0;
  size_t fc1_scales = 0;
  size_t fc1_bias = 0;
  size_t fc2_weights = 0;
  size_t fc2_scales = 0;
  size_t fc2_bias = 0;
  size_t stride = 0;
};

// Returns false if the shape cannot use the layout or any intermediate product overflows (F12).
bool MakeExpertBlockLayout(int64_t hidden, int64_t inter, ExpertBlockLayout* layout);

// Byte offsets inside a contiguous NVFP4 row-major expert block (optional packed block mode).
struct Nvfp4ExpertBlockLayout {
  int64_t hidden = 0;
  int64_t inter = 0;
  size_t fc1_weights = 0;       // [2I, H/2] uint8 E2M1 row-major
  size_t fc1_scales = 0;        // [2I, H/16] uint8 Float8E4M3FN row-major
  size_t fc1_global_scale = 0;  // [1] float
  size_t fc2_weights = 0;       // [H, I/2] uint8 E2M1 row-major
  size_t fc2_scales = 0;        // [H, I/16] uint8 Float8E4M3FN row-major
  size_t fc2_global_scale = 0;  // [1] float
  size_t stride = 0;
};

bool MakeNvfp4ExpertBlockLayout(int64_t hidden, int64_t inter, Nvfp4ExpertBlockLayout* layout);
// fc1_mult is the FC1 output width in units of inter: 2 for SwiGLU, 1 for relu2.
bool MakeMxfp4ExpertBlockLayout(int64_t hidden, int64_t inter, Nvfp4ExpertBlockLayout* layout, int64_t fc1_mult = 2);
bool MakeInt3ExpertBlockLayout(int64_t hidden, int64_t inter, int64_t block_size, Nvfp4ExpertBlockLayout* layout);
bool MakeInt2ExpertBlockLayout(int64_t hidden, int64_t inter, int64_t block_size, Nvfp4ExpertBlockLayout* layout);

// Zero-copy view of one INT2 expert (SM80 prepacked weights_prepacked == 1 or raw weights_prepacked == 0,
// block_size in {32, 64, 128}).
struct Int2ExpertView {
  const uint8_t* fc1_weights = nullptr;  // [2*inter, hidden/4] (SM80 prepacked [K, N/4] or raw row-major [N, K/4])
  const uint16_t* fc1_scales = nullptr;  // [2*inter, hidden/block_size] row-major or [hidden/block_size, 2*inter] block-major
  const uint16_t* fc1_bias = nullptr;    // optional [2*inter] in FP16, BF16, or FP32
  const uint8_t* fc2_weights = nullptr;  // [hidden, inter/4] (SM80 prepacked [K, N/4] or raw row-major [N, K/4])
  const uint16_t* fc2_scales = nullptr;  // [hidden, inter/block_size] row-major or [inter/block_size, hidden] block-major
  const uint16_t* fc2_bias = nullptr;    // optional [hidden] in FP16, BF16, or FP32
  int64_t block_size = 64;               // 32, 64, or 128
  bool scales_are_block_major = false;   // false = canonical QMoE [N, K/block_size]; true = [K/block_size, N]
  bool weights_are_prepacked = true;     // true = SM80 ColumnMajorTileInterleave<64,8>; false = raw ONNX [N, K/4]
  bool scale_is_bf16 = true;
  bool bias_is_bf16 = true;
  bool scale_is_fp32 = false;
  bool bias_is_fp32 = false;
};

// Zero-copy view of one raw INT3 expert (weights_prepacked == 0, block_size in {32, 64, 128}).
struct Int3ExpertView {
  const uint8_t* fc1_weights = nullptr;  // [2*inter, (hidden*3)/8] raw row-major
  const uint16_t* fc1_scales = nullptr;  // [2*inter, hidden/block_size] row-major in FP16, BF16, or FP32
  const uint16_t* fc1_bias = nullptr;    // optional [2*inter] in FP16, BF16, or FP32
  const uint8_t* fc2_weights = nullptr;  // [hidden, (inter*3)/8] raw row-major
  const uint16_t* fc2_scales = nullptr;  // [hidden, inter/block_size] row-major in FP16, BF16, or FP32
  const uint16_t* fc2_bias = nullptr;    // optional [hidden] in FP16, BF16, or FP32
  int64_t block_size = 32;               // 32, 64, or 128
  bool scale_is_bf16 = true;
  bool bias_is_bf16 = true;
  bool scale_is_fp32 = false;
  bool bias_is_fp32 = false;
  // Unless deferred_scale is true, round dequantized weights to the activation type.
  // -1 follows scale type; 0 = FP16, 1 = BF16, 2 = FP32.
  int weight_type = -1;
  bool deferred_scale = false;
};

// Zero-copy view of one INT4 expert (works with canonical com.microsoft::QMoE bank tensors
// or a contiguous ExpertBlockLayout block).
struct Int4ExpertView {
  const uint8_t* fc1_weights = nullptr;  // [2*inter, hidden/2] (SM80 prepacked or raw row-major)
  const uint16_t* fc1_scales = nullptr;  // [2*inter, hidden/block_size] row-major or [hidden/block_size, 2*inter] block-major
  const uint16_t* fc1_bias = nullptr;    // optional [2*inter] in FP16, BF16, or FP32
  const uint8_t* fc2_weights = nullptr;  // [hidden, inter/2] (SM80 prepacked or raw row-major)
  const uint16_t* fc2_scales = nullptr;  // [hidden, inter/block_size] row-major or [inter/block_size, hidden] block-major
  const uint16_t* fc2_bias = nullptr;    // optional [hidden] in FP16, BF16, or FP32
  int64_t block_size = kBlockSize;       // 32, 64, or 128
  bool scales_are_block_major = false;   // false = canonical QMoE [N, K/block_size]; true = SharedExpertBlockV1 [K/block_size, N]
  bool weights_are_prepacked = true;     // true = SM80 ColumnMajorTileInterleave<64,4>; false = raw ONNX [N, K/2]
  bool scale_is_bf16 = false;
  bool bias_is_bf16 = false;
  bool scale_is_fp32 = false;
  bool bias_is_fp32 = false;
  // Integer-only scaling policy, also used by CPU offload callers of these helpers.
  // -1 follows scale type; 0 = FP16, 1 = BF16, 2 = FP32.
  int weight_type = -1;
  bool deferred_scale = false;
};

// Zero-copy view of one NVFP4 or MXFP4 expert (works with either separate bank tensors or a contiguous block).
struct Nvfp4ExpertView {
  const uint8_t* fc1_weights = nullptr;  // [2*inter, hidden/2]
  const uint8_t* fc1_scales = nullptr;   // [2*inter, hidden/16] E4M3 (NVFP4) or [2*inter, hidden/32] E8M0 (MXFP4)
  float fc1_global_scale = 1.0f;
  const uint16_t* fc1_bias = nullptr;    // optional [2*inter] in BF16, FP16, or FP32
  const uint8_t* fc2_weights = nullptr;  // [hidden, inter/2]
  const uint8_t* fc2_scales = nullptr;   // [hidden, inter/16] E4M3 (NVFP4) or [hidden, inter/32] E8M0 (MXFP4)
  float fc2_global_scale = 1.0f;
  const uint16_t* fc2_bias = nullptr;  // optional [hidden] in BF16, FP16, or FP32
  bool bias_is_bf16 = true;
  bool bias_is_fp32 = false;
  bool is_mxfp4 = false;
};

// Original K offset (0..31) of the low nibble of byte b (0..15) of a 32-K block; the high nibble
// holds that offset plus 8.
inline int LowNibbleK(int b) { return (b >> 1) + 16 * (b & 1); }

// Natural-order index -> index in the [low16 | high16] arrangement used by the INT4 CPU kernels.
int ReorderedPosition(int k_offset_in_block);

// Reorders one activation row (length k, multiple of 32) into the per-block INT4 decode order.
void ReorderActivationRow(const float* src, float* dst, int64_t k);

// Natural-order index (0..31) -> index in the raw ONNX INT4 [even16 | odd16] arrangement.
inline int RawInt4ReorderedPosition(int k_offset_in_block) {
  return ((k_offset_in_block & 1) << 4) + (k_offset_in_block >> 1);
}

// Reorders one activation row (length k, multiple of 32) into the raw ONNX INT4 [even16 | odd16] decode order.
void ReorderRawInt4ActivationRow(const float* src, float* dst, int64_t k);

// Natural-order index (0..63) -> index in the SM80 prepacked INT2 64-element tile decode order.
inline int Int2ReorderedPosition(int k_offset_in_64) {
  return ((k_offset_in_64 & 31) << 1) | ((k_offset_in_64 >> 5) & 1);
}

// Natural-order index (0..63) -> index in the raw ONNX INT2 64-element tile decode order.
inline int RawInt2ReorderedPosition(int k_offset_in_64) {
  return ((k_offset_in_64 & 3) << 4) | ((k_offset_in_64 >> 2) & 15);
}

// Reorders one activation row (length k, multiple of 64) into the SM80 prepacked INT2 decode order.
void ReorderInt2ActivationRow(const float* src, float* dst, int64_t k);

// Reorders one activation row (length k, multiple of 64) into the raw ONNX INT2 decode order.
void ReorderRawInt2ActivationRow(const float* src, float* dst, int64_t k);

// Converts between raw ONNX row-major INT4 [n_total, k_total/2] and SM80 ColumnMajorTileInterleave<64,4> INT4.
void PackSm80Int4Weights(const uint8_t* raw_weights, uint8_t* sm80_weights, int64_t n_total, int64_t k_total);
void UnpackSm80Int4Weights(const uint8_t* sm80_weights, uint8_t* raw_weights, int64_t n_total, int64_t k_total);
void TransposeInt4Scales(const uint16_t* src, uint16_t* dst, int64_t rows, int64_t cols);

// Natural-order index (0..31) -> index in the NVFP4 32-element pair-of-16-blocks arrangement:
// lanes 0..7 = even K of block 0, lanes 8..15 = even K of block 1,
// lanes 16..23 = odd K of block 0, lanes 24..31 = odd K of block 1.
inline int Nvfp4ReorderedPosition(int k_offset_in_32) {
  const int blk = (k_offset_in_32 >> 4) & 1;
  const int pos = k_offset_in_32 & 15;
  return ((pos & 1) << 4) + (blk << 3) + (pos >> 1);
}

// Reorders one activation row (length k, multiple of 32) into the NVFP4 AVX-512 decode order.
void ReorderNvfp4ActivationRow(const float* src, float* dst, int64_t k);

struct SwiGluParams {
  float alpha = 1.0f;
  float beta = 0.0f;
  float limit = std::numeric_limits<float>::infinity();
  bool is_situ = false;
};

uint8_t WeightCodeAt(const uint8_t* weights, int64_t n_total, int64_t k_total, int64_t n, int64_t k);

float HalfToFloat(uint16_t h);
uint16_t FloatToHalf(float f);
float BFloat16ToFloat(uint16_t b);
uint16_t FloatToBFloat16(float f);
float DecodeFp4E2M1(uint8_t code);
float DecodeFloat8E4M3FN(uint8_t code);
float DecodeFloat8E8M0(uint8_t code);

void HalfBitsToFloatRow(const uint16_t* src, float* dst, int64_t count, bool force_scalar = false);
void FloatToHalfBitsRow(const float* src, uint16_t* dst, int64_t count, bool force_scalar = false);
void BFloat16BitsToFloatRow(const uint16_t* src, float* dst, int64_t count, bool force_scalar = false);
void FloatToBFloat16BitsRow(const float* src, uint16_t* dst, int64_t count, bool force_scalar = false);

// Ranges use [n_begin, n_end); out points at the first requested column, with out_stride between rows.
void GemmRange(const uint8_t* weights, const uint16_t* scales, const uint16_t* bias, int64_t n_total,
               int64_t k, const float* a, int64_t m, float* out, int64_t out_stride, int64_t n_begin,
               int64_t n_end, bool force_scalar = false);

void Fc1SwiGluRange(const ExpertBlockLayout& layout, const uint8_t* block, const float* x_reordered,
                    int64_t m, const SwiGluParams& swiglu, float* inter_reordered, int64_t n_begin,
                    int64_t n_end, bool force_scalar = false, bool fp16_boundaries = false);

void Fc2Range(const ExpertBlockLayout& layout, const uint8_t* block, const float* inter_reordered,
              int64_t m, float* out, int64_t n_begin, int64_t n_end, bool force_scalar = false,
              bool apply_bias = true);

// Convenience forward with owned scratch allocations. Inference callers should use the range
// kernels above with preallocated activation buffers.
bool ExpertForward(const ExpertBlockLayout& layout, const uint8_t* block, const float* x, int64_t m,
                   const SwiGluParams& swiglu, float* out, bool force_scalar = false, bool apply_fc2_bias = true,
                   bool fp16_boundaries = false);

// Canonical INT4 QMoE CPU kernels (supports both row-major [N, K/32] and block-major [K/32, N] scales,
// both SM80 prepacked and raw row-major [N, K/2] INT4 weights, and both FP16 and BF16 scales/biases/boundaries).
void Int4GemmRange(const uint8_t* weights, const uint16_t* scales, const uint16_t* bias,
                   bool scales_are_block_major, bool weights_are_prepacked,
                   bool scale_is_bf16, bool bias_is_bf16,
                   int64_t n_total, int64_t k, const float* a_reordered, int64_t m,
                   float* out, int64_t out_stride, int64_t n_begin, int64_t n_end,
                   bool force_scalar = false, bool deferred_scale = false);

void Int4Fc1SwiGluRange(int64_t hidden, int64_t inter, const Int4ExpertView& view,
                        const float* x_reordered, int64_t m, const SwiGluParams& swiglu,
                        float* inter_reordered, int64_t n_begin, int64_t n_end,
                        bool force_scalar = false, bool bf16_boundaries = false,
                        bool fp16_boundaries = false);

void Int4Fc2Range(int64_t hidden, int64_t inter, const Int4ExpertView& view,
                  const float* inter_reordered, int64_t m, float* out,
                  int64_t n_begin, int64_t n_end, bool force_scalar = false,
                  bool apply_bias = false);

bool Int4ExpertForward(int64_t hidden, int64_t inter, const Int4ExpertView& view,
                       const float* x, int64_t m, const SwiGluParams& swiglu, float* out,
                       bool force_scalar = false, bool apply_fc2_bias = false,
                       bool bf16_boundaries = false, bool fp16_boundaries = false);

// Raw INT3 QMoE CPU kernels (weights_prepacked == 0, block_size in {32, 64, 128}, natural activation order).
void Int3GemmRange(const uint8_t* weights, const uint16_t* scales, const uint16_t* bias,
                   int64_t block_size, bool scale_is_bf16, bool bias_is_bf16,
                   int64_t n_total, int64_t k, const float* a_natural, int64_t m,
                   float* out, int64_t out_stride, int64_t n_begin, int64_t n_end,
                   bool force_scalar = false, bool deferred_scale = false);

void Int3Fc1SwiGluRange(int64_t hidden, int64_t inter, const Int3ExpertView& view,
                        const float* x_natural, int64_t m, const SwiGluParams& swiglu,
                        float* inter_natural, int64_t n_begin, int64_t n_end,
                        bool force_scalar = false, bool bf16_boundaries = false,
                        bool fp16_boundaries = false);

void Int3Fc2Range(int64_t hidden, int64_t inter, const Int3ExpertView& view,
                  const float* inter_natural, int64_t m, float* out,
                  int64_t n_begin, int64_t n_end, bool force_scalar = false,
                  bool apply_bias = false);

bool Int3ExpertForward(int64_t hidden, int64_t inter, const Int3ExpertView& view,
                       const float* x, int64_t m, const SwiGluParams& swiglu, float* out,
                       bool force_scalar = false, bool apply_fc2_bias = false,
                       bool bf16_boundaries = false, bool fp16_boundaries = false);

// INT2 QMoE CPU kernels (supports both SM80 prepacked and raw [N, K/4] INT2 weights, block_size in {32, 64, 128},
// both row-major and block-major scales, and both FP16 and BF16 scales/biases/boundaries).
enum class Int2GemmBackend { Auto,
                             Avx2 };

void Int2GemmRange(const uint8_t* weights, const uint16_t* scales, const uint16_t* bias,
                   int64_t block_size, bool scales_are_block_major, bool weights_are_prepacked,
                   bool scale_is_bf16, bool bias_is_bf16,
                   int64_t n_total, int64_t k, const float* a_reordered, int64_t m,
                   float* out, int64_t out_stride, int64_t n_begin, int64_t n_end,
                   bool force_scalar = false, Int2GemmBackend backend = Int2GemmBackend::Auto);

// Bounds must contain complete gate/up pairs. Returns false without writing output for invalid ranges or row counts.
bool Int2Fc1SwiGluRange(int64_t hidden, int64_t inter, const Int2ExpertView& view,
                        const float* x_reordered, int64_t m, const SwiGluParams& swiglu,
                        float* inter_reordered, int64_t n_begin, int64_t n_end,
                        bool force_scalar = false, bool bf16_boundaries = false,
                        bool fp16_boundaries = false);

void Int2Fc2Range(int64_t hidden, int64_t inter, const Int2ExpertView& view,
                  const float* inter_reordered, int64_t m, float* out,
                  int64_t n_begin, int64_t n_end, bool force_scalar = false,
                  bool apply_bias = false);

bool Int2ExpertForward(int64_t hidden, int64_t inter, const Int2ExpertView& view,
                       const float* x, int64_t m, const SwiGluParams& swiglu, float* out,
                       bool force_scalar = false, bool apply_fc2_bias = false,
                       bool bf16_boundaries = false, bool fp16_boundaries = false);

// NVFP4 and MXFP4 row-major CPU kernels (supports both BF16 and FP16 scale/boundary rounding).
void Nvfp4GemmRange(const uint8_t* weights, const uint8_t* block_scales, float global_scale,
                    const uint16_t* bias, bool bias_is_bf16, int64_t n_total, int64_t k,
                    const float* a_reordered, int64_t m, float* out, int64_t out_stride,
                    int64_t n_begin, int64_t n_end, bool force_scalar = false,
                    bool round_scale_bf16 = true);

void Mxfp4GemmRange(const uint8_t* weights, const uint8_t* block_scales, float global_scale,
                    const uint16_t* bias, bool bias_is_bf16, int64_t n_total, int64_t k,
                    const float* a_reordered, int64_t m, float* out, int64_t out_stride,
                    int64_t n_begin, int64_t n_end, bool force_scalar = false,
                    bool round_scale_bf16 = true);

void Nvfp4Fc1SwiGluRange(int64_t hidden, int64_t inter, const Nvfp4ExpertView& view,
                         const float* x_reordered, int64_t m, const SwiGluParams& swiglu,
                         float* inter_reordered, int64_t n_begin, int64_t n_end,
                         bool force_scalar = false, bool bf16_boundaries = true,
                         bool fp16_boundaries = false);

void Nvfp4Fc2Range(int64_t hidden, int64_t inter, const Nvfp4ExpertView& view,
                   const float* inter_reordered, int64_t m, float* out,
                   int64_t n_begin, int64_t n_end, bool force_scalar = false,
                   bool apply_bias = false, bool round_scale_bf16 = true);

// Convenience forward with owned scratch allocations, not for the allocation-free inference path.
bool Nvfp4ExpertForward(int64_t hidden, int64_t inter, const Nvfp4ExpertView& view,
                        const float* x, int64_t m, const SwiGluParams& swiglu, float* out,
                        bool force_scalar = false, bool apply_fc2_bias = false,
                        bool bf16_boundaries = true, bool fp16_boundaries = false);

bool CompilerHasAvx512() noexcept;
bool CpuHasAvx512();
// Test-only toggle exposed alongside SetFp4Group8MaskForTesting so onnxruntime_test_all and the
// ctypes-loaded test_qmoe_shared_layout.py suite can control AVX-512 in-process.
void SetDisableAvx512ForTesting(bool disable) noexcept;
bool IsAvx512DisabledForTesting() noexcept;

struct ScopedDisableAvx512ForTesting {
  ScopedDisableAvx512ForTesting() noexcept : previous_(IsAvx512DisabledForTesting()) {
    SetDisableAvx512ForTesting(true);
  }
  ~ScopedDisableAvx512ForTesting() noexcept {
    SetDisableAvx512ForTesting(previous_);
  }
  ScopedDisableAvx512ForTesting(const ScopedDisableAvx512ForTesting&) = delete;
  ScopedDisableAvx512ForTesting& operator=(const ScopedDisableAvx512ForTesting&) = delete;

 private:
  bool previous_;
};

bool CompilerHasAvx2() noexcept;
bool CpuHasAvx2FmaF16c();
void SetFp4Group8MaskForTesting(int mask) noexcept;

}  // namespace qmoe_shared
}  // namespace contrib
}  // namespace onnxruntime

#if defined(_WIN32) && defined(QMOE_SHARED_STANDALONE_DLL)
#define QMOE_SHARED_EXPORT __declspec(dllexport)
#else
#define QMOE_SHARED_EXPORT
#endif

extern "C" {
QMOE_SHARED_EXPORT int qmoe_shared_expert_forward(const uint8_t* block, int64_t hidden, int64_t inter, const float* x,
                                                  int64_t m, float* out, float alpha, float beta, float limit,
                                                  int force_scalar);
QMOE_SHARED_EXPORT int qmoe_shared_expert_contribution(const uint8_t* block, int64_t hidden, int64_t inter, const float* x,
                                                       int64_t m, float* out, float alpha, float beta, float limit,
                                                       int force_scalar);
QMOE_SHARED_EXPORT int qmoe_shared_expert_contribution_fp16(const uint8_t* block, int64_t hidden, int64_t inter, const float* x,
                                                            int64_t m, float* out, float alpha, float beta, float limit,
                                                            int force_scalar);
QMOE_SHARED_EXPORT int64_t qmoe_shared_block_bytes(int64_t hidden, int64_t inter);
QMOE_SHARED_EXPORT int qmoe_shared_cpu_has_avx512(void);
QMOE_SHARED_EXPORT int qmoe_shared_cpu_has_avx2(void);
// C entry point for the test-only AVX-512 toggle shared by the C++ and ctypes-loaded Python suites.
QMOE_SHARED_EXPORT void qmoe_shared_set_disable_avx512_for_testing(int disable);
QMOE_SHARED_EXPORT int qmoe_shared_accepts_prepack_contract(int64_t weights_prepacked, int64_t block_size);
QMOE_SHARED_EXPORT int qmoe_shared_weight_code_at(const uint8_t* weights, int64_t n_total, int64_t k_total, int64_t n,
                                                  int64_t k);
QMOE_SHARED_EXPORT int qmoe_int4_expert_contribution(const uint8_t* fc1_w, const uint16_t* fc1_s, const uint16_t* fc1_b,
                                                     const uint8_t* fc2_w, const uint16_t* fc2_s, const uint16_t* fc2_b,
                                                     int64_t hidden, int64_t inter, const float* x, int64_t m,
                                                     float* out, float alpha, float beta, float limit,
                                                     int weights_prepacked, int is_bf16, int apply_fc2_bias, int force_scalar);
QMOE_SHARED_EXPORT int qmoe_int3_expert_contribution(const uint8_t* fc1_w, const uint16_t* fc1_s, const uint16_t* fc1_b,
                                                     const uint8_t* fc2_w, const uint16_t* fc2_s, const uint16_t* fc2_b,
                                                     int64_t hidden, int64_t inter, int64_t block_size,
                                                     const float* x, int64_t m, float* out,
                                                     float alpha, float beta, float limit,
                                                     int is_bf16, int apply_fc2_bias, int force_scalar);
QMOE_SHARED_EXPORT int qmoe_int2_expert_contribution(const uint8_t* fc1_w, const uint16_t* fc1_s, const uint16_t* fc1_b,
                                                     const uint8_t* fc2_w, const uint16_t* fc2_s, const uint16_t* fc2_b,
                                                     int64_t hidden, int64_t inter, int64_t block_size,
                                                     const float* x, int64_t m, float* out,
                                                     float alpha, float beta, float limit,
                                                     int weights_prepacked, int is_bf16, int apply_fc2_bias, int force_scalar);
QMOE_SHARED_EXPORT int64_t qmoe_int3_block_bytes(int64_t hidden, int64_t inter, int64_t block_size);
QMOE_SHARED_EXPORT int qmoe_nvfp4_expert_contribution_bf16(const uint8_t* fc1_w, const uint8_t* fc1_s, float fc1_g,
                                                           const uint8_t* fc2_w, const uint8_t* fc2_s, float fc2_g,
                                                           int64_t hidden, int64_t inter, const float* x, int64_t m,
                                                           float* out, float alpha, float beta, float limit,
                                                           int force_scalar);
QMOE_SHARED_EXPORT int64_t qmoe_nvfp4_block_bytes(int64_t hidden, int64_t inter);
QMOE_SHARED_EXPORT int qmoe_mxfp4_expert_contribution_bf16(const uint8_t* fc1_w, const uint8_t* fc1_s, float fc1_g,
                                                           const uint8_t* fc2_w, const uint8_t* fc2_s, float fc2_g,
                                                           int64_t hidden, int64_t inter, const float* x, int64_t m,
                                                           float* out, float alpha, float beta, float limit,
                                                           int force_scalar);
QMOE_SHARED_EXPORT int64_t qmoe_mxfp4_block_bytes(int64_t hidden, int64_t inter);
QMOE_SHARED_EXPORT void qmoe_shared_half_bits_to_float_row(const uint16_t* src, float* dst, int64_t count, int force_scalar);
QMOE_SHARED_EXPORT int qmoe_shared_is_file_backed_mapping(const void* data, size_t bytes);
QMOE_SHARED_EXPORT size_t qmoe_shared_evict_file_backed_pages(const void* data, size_t bytes);
QMOE_SHARED_EXPORT int qmoe_file_store_test_heap_eviction_safety(void);
}
