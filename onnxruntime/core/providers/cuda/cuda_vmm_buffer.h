// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Dynamic CUDA Driver Virtual Memory Management (VMM) multi-bank slab buffer.
// Resolves cuMem* entry points dynamically from nvcuda.dll / libcuda.so.1 so neither built-in
// nor plugin CUDA EPs take a link-time dependency on the CUDA driver stub library.
//
// Each bank reserves a 2 MiB-aligned virtual address subrange so its base pointer remains fixed
// across the lifetime of the session (preserving captured CUDA Graphs without recapture), while
// tail physical 2 MiB pages above `min_slots` can be unmapped (zero-D2H eviction) and remapped
// on demand as sequence KV cache watermarks grow and reset.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <cuda.h>
#include <cuda_runtime.h>

#include "core/providers/cuda/cuda_device_memory_budget.h"

namespace onnxruntime::cuda {

struct CudaDriverVmmApi {
  using FnCuInit = CUresult(CUDAAPI*)(unsigned int);
  using FnGetGranularity = CUresult(CUDAAPI*)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags);
  using FnAddressReserve = CUresult(CUDAAPI*)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long);
  using FnAddressFree = CUresult(CUDAAPI*)(CUdeviceptr, size_t);
  using FnMemCreate = CUresult(CUDAAPI*)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*,
                                         unsigned long long);
  using FnMemRelease = CUresult(CUDAAPI*)(CUmemGenericAllocationHandle);
  using FnMemMap = CUresult(CUDAAPI*)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
  using FnMemUnmap = CUresult(CUDAAPI*)(CUdeviceptr, size_t);
  using FnMemSetAccess = CUresult(CUDAAPI*)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t);

  FnCuInit cu_init = nullptr;
  FnGetGranularity get_granularity = nullptr;
  FnAddressReserve address_reserve = nullptr;
  FnAddressFree address_free = nullptr;
  FnMemCreate mem_create = nullptr;
  FnMemRelease mem_release = nullptr;
  FnMemMap mem_map = nullptr;
  FnMemUnmap mem_unmap = nullptr;
  FnMemSetAccess mem_set_access = nullptr;
  bool available = false;

  static const CudaDriverVmmApi& Instance() noexcept {
    static const CudaDriverVmmApi api = Load();
    return api;
  }

 private:
  static CudaDriverVmmApi Load() noexcept {
    CudaDriverVmmApi out{};
#if defined(_WIN32)
    HMODULE mod = GetModuleHandleA("nvcuda.dll");
    if (!mod) mod = LoadLibraryExA("nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!mod) return out;
    auto sym = [mod](const char* name) -> void* {
      return reinterpret_cast<void*>(GetProcAddress(mod, name));
    };
#else
    void* mod = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!mod) mod = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
    if (!mod) return out;
    auto sym = [mod](const char* name) -> void* { return dlsym(mod, name); };
#endif
    out.cu_init = reinterpret_cast<FnCuInit>(sym("cuInit"));
    out.get_granularity = reinterpret_cast<FnGetGranularity>(sym("cuMemGetAllocationGranularity"));
    out.address_reserve = reinterpret_cast<FnAddressReserve>(sym("cuMemAddressReserve"));
    out.address_free = reinterpret_cast<FnAddressFree>(sym("cuMemAddressFree"));
    out.mem_create = reinterpret_cast<FnMemCreate>(sym("cuMemCreate"));
    out.mem_release = reinterpret_cast<FnMemRelease>(sym("cuMemRelease"));
    out.mem_map = reinterpret_cast<FnMemMap>(sym("cuMemMap"));
    out.mem_unmap = reinterpret_cast<FnMemUnmap>(sym("cuMemUnmap"));
    out.mem_set_access = reinterpret_cast<FnMemSetAccess>(sym("cuMemSetAccess"));
    if (out.cu_init && out.get_granularity && out.address_reserve && out.address_free &&
        out.mem_create && out.mem_release && out.mem_map && out.mem_unmap && out.mem_set_access) {
      if (out.cu_init(0) == CUDA_SUCCESS) {
        out.available = true;
      }
    }
    return out;
  }
};

class CudaVmmMultiBankBuffer {
 public:
  static constexpr size_t kMaxBanks = 8;

  CudaVmmMultiBankBuffer() = default;
  CudaVmmMultiBankBuffer(const CudaVmmMultiBankBuffer&) = delete;
  CudaVmmMultiBankBuffer& operator=(const CudaVmmMultiBankBuffer&) = delete;

  ~CudaVmmMultiBankBuffer() {
    ReleaseAll();
  }

  static std::unique_ptr<CudaVmmMultiBankBuffer> TryCreate(
      int device_id,
      const size_t* bank_slot_bytes,
      size_t num_banks,
      int32_t max_slots,
      int32_t min_slots,
      std::shared_ptr<SessionBudgetAccount> budget_account = nullptr,
      int32_t initial_slots = -1) noexcept {
    return TryCreateWithApi(CudaDriverVmmApi::Instance(), device_id, bank_slot_bytes, num_banks, max_slots, min_slots,
                            std::move(budget_account), /*manage_cuda_device=*/true, initial_slots);
  }

  // Maps `initial_slots` slots at creation (all `max_slots` when negative); creation fails if they cannot be mapped.
  static std::unique_ptr<CudaVmmMultiBankBuffer> TryCreateWithApi(
      const CudaDriverVmmApi& api,
      int device_id,
      const size_t* bank_slot_bytes,
      size_t num_banks,
      int32_t max_slots,
      int32_t min_slots,
      std::shared_ptr<SessionBudgetAccount> budget_account = nullptr,
      bool manage_cuda_device = true,
      int32_t initial_slots = -1) noexcept {
    if (device_id < 0 || !bank_slot_bytes || num_banks == 0 || num_banks > kMaxBanks || max_slots <= 0) {
      return nullptr;
    }
    if (!api.available) return nullptr;

    int prev_dev = -1;
    bool restore_dev = false;
    if (manage_cuda_device) {
      const bool have_prev_dev = (cudaGetDevice(&prev_dev) == cudaSuccess);
      if (!have_prev_dev || prev_dev != device_id) {
        if (cudaSetDevice(device_id) != cudaSuccess) {
          static_cast<void>(cudaGetLastError());
          return nullptr;
        }
      }
      restore_dev = have_prev_dev && prev_dev != device_id;
      // Ensure CUDA runtime primary context is initialized on `device_id`.
      static_cast<void>(cudaFree(nullptr));
    }

    auto restore = [&]() noexcept {
      if (restore_dev) static_cast<void>(cudaSetDevice(prev_dev));
    };

    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_id;

    size_t gran = 0;
    if (api.get_granularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || gran == 0) {
      restore();
      return nullptr;
    }

    try {
      auto buf = std::make_unique<CudaVmmMultiBankBuffer>();
      buf->api_ = &api;
      buf->manage_cuda_device_ = manage_cuda_device;
      buf->device_id_ = device_id;
      buf->num_banks_ = num_banks;
      buf->max_slots_ = max_slots;
      buf->min_slots_ = std::clamp<int32_t>(min_slots, 0, max_slots);
      buf->granularity_ = gran;
      buf->budget_account_ = std::move(budget_account);
      buf->prop_ = prop;
      buf->access_desc_.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
      buf->access_desc_.location.id = device_id;
      buf->access_desc_.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

      size_t total_va = 0;
      size_t total_pages = 0;
      const size_t max_slots_sz = static_cast<size_t>(max_slots);
      for (size_t b = 0; b < num_banks; ++b) {
        if (bank_slot_bytes[b] > (std::numeric_limits<size_t>::max() - (gran - 1)) / max_slots_sz) {
          restore();
          return nullptr;
        }
        buf->bank_slot_bytes_[b] = bank_slot_bytes[b];
        buf->bank_va_offsets_[b] = total_va;
        const size_t raw_bytes = bank_slot_bytes[b] * max_slots_sz;
        const size_t pages = (raw_bytes + gran - 1) / gran;
        if (pages > (std::numeric_limits<size_t>::max() - total_va) / gran) {
          restore();
          return nullptr;
        }
        buf->bank_max_pages_[b] = pages;
        buf->bank_handles_[b].assign(pages, 0);
        buf->bank_accessible_[b].assign(pages, 0);
        buf->bank_foreign_[b].assign(pages, 0);
        total_va += pages * gran;
        total_pages += pages;
      }
      if (total_va == 0) {
        restore();
        return nullptr;
      }
      // Pre-reserve retry storage before allocating any physical handles so a failed cuMemRelease can always be
      // retained without throwing or losing the handle/budget charge.
      buf->pending_release_handles_.reserve(total_pages);

      CUdeviceptr va = 0;
      if (api.address_reserve(&va, total_va, gran, 0, 0) != CUDA_SUCCESS || va == 0) {
        restore();
        return nullptr;
      }
      buf->va_base_ = va;
      buf->total_va_bytes_ = total_va;

      const int32_t initial = initial_slots < 0 ? max_slots
                                                : std::clamp<int32_t>(initial_slots, buf->min_slots_, max_slots);
      if (buf->GrowToSlotsLocked(initial) < initial) {
        buf->ReleaseAllLocked();
        restore();
        return nullptr;
      }

      restore();
      return buf;
    } catch (...) {
      restore();
      return nullptr;
    }
  }

  uint8_t* BasePtr() const noexcept {
    return reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(va_base_));
  }

  uint8_t* BankPtr(size_t bank_idx) const noexcept {
    return BasePtr() + bank_va_offsets_[bank_idx];
  }

  size_t BankOffset(size_t bank_idx) const noexcept {
    return bank_va_offsets_[bank_idx];
  }

  size_t Granularity() const noexcept { return granularity_; }
  int32_t MaxSlots() const noexcept { return max_slots_; }
  int32_t MinSlots() const noexcept { return min_slots_; }
  int32_t ActiveSlots() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return active_slots_;
  }
  size_t MappedBytes() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return mapped_bytes_;
  }
  size_t MaxMappedBytes() const noexcept { return total_va_bytes_; }
  // Bytes mapped from another buffer's pages (GrowToSlotsAliased); not included in MappedBytes().
  size_t AliasedBytes() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return aliased_bytes_;
  }

  // Handles of this buffer's own mapped pages that lie wholly at or above `min_slots_` slots (the elastic tail).
  std::vector<CUmemGenericAllocationHandle> TailPageHandles() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<CUmemGenericAllocationHandle> out;
    for (size_t b = 0; b < num_banks_; ++b) {
      const size_t first = (bank_slot_bytes_[b] * static_cast<size_t>(min_slots_) + granularity_ - 1) / granularity_;
      for (size_t p = first; p < bank_handles_[b].size(); ++p) {
        if (bank_handles_[b][p] != 0 && bank_accessible_[b][p] != 0 && bank_foreign_[b][p] == 0) {
          out.push_back(bank_handles_[b][p]);
        }
      }
    }
    return out;
  }

  // Handles of the pages this buffer currently maps from another buffer (GrowToSlotsAliased).
  std::vector<CUmemGenericAllocationHandle> ForeignHandles() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<CUmemGenericAllocationHandle> out;
    for (size_t b = 0; b < num_banks_; ++b) {
      for (size_t p = 0; p < bank_handles_[b].size(); ++p) {
        if (bank_handles_[b][p] != 0 && bank_foreign_[b][p] != 0) out.push_back(bank_handles_[b][p]);
      }
    }
    return out;
  }

  // Like GrowToSlots, but backs unmapped pages with `donors` (popped from the back) before creating new ones. A donor
  // page is another buffer's physical page mapped here as well: it is shared, so it is neither charged to the budget
  // nor released by this buffer, which only unmaps it. The caller keeps the two buffers from using it at once.
  int32_t GrowToSlotsAliased(int32_t target_slots, std::vector<CUmemGenericAllocationHandle>& donors) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (va_base_ == 0) return 0;
    int prev_dev = -1;
    bool restore_dev = false;
    if (manage_cuda_device_) {
      restore_dev = (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != device_id_);
      if (restore_dev && cudaSetDevice(device_id_) != cudaSuccess) return active_slots_;
    }
    const int32_t res = GrowToSlotsLocked(target_slots, &donors);
    if (restore_dev) static_cast<void>(cudaSetDevice(prev_dev));
    return res;
  }

  size_t EvictedBytes() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return total_va_bytes_ >= mapped_bytes_ ? (total_va_bytes_ - mapped_bytes_) : 0;
  }

  // Computes the highest slot count `< active_slots_` (and `>= min_slots_`) that frees at least `min_bytes_to_free`
  // of 2 MiB VMM physical pages across all banks (or `min_slots_` if freeing all elastic pages is needed).
  int32_t ChooseTargetSlotsForFreeBytes(size_t min_bytes_to_free) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (min_bytes_to_free == 0 || active_slots_ <= min_slots_) return active_slots_;
    const size_t current_mapped = mapped_bytes_;
    for (int32_t cand = active_slots_ - 1; cand >= min_slots_; --cand) {
      size_t cand_mapped = 0;
      for (size_t b = 0; b < num_banks_; ++b) {
        const size_t req = bank_slot_bytes_[b] * static_cast<size_t>(cand);
        const size_t pages = (req + granularity_ - 1) / granularity_;
        cand_mapped += pages * granularity_;
      }
      if (current_mapped >= cand_mapped && (current_mapped - cand_mapped) >= min_bytes_to_free) {
        return cand;
      }
    }
    return min_slots_;
  }

  // Unmaps and releases tail physical pages above `new_slots` (`>= min_slots_`).
  // Caller MUST have updated device routing tables and synchronized active GPU streams first.
  // If `out_all_unmapped != nullptr`, sets `*out_all_unmapped = false` if any page failed to unmap.
  size_t ShrinkToSlots(int32_t new_slots, bool* out_all_unmapped = nullptr) noexcept {
    if (out_all_unmapped) *out_all_unmapped = true;
    std::lock_guard<std::mutex> lk(mu_);
    new_slots = std::clamp<int32_t>(new_slots, min_slots_, max_slots_);
    // Allow equal-target calls (`new_slots == active_slots_`) so callers can retry unmapping any tail pages
    // retained from an earlier transient unmap failure (including when already at `min_slots_`).
    if (new_slots > active_slots_ || va_base_ == 0) return 0;

    const auto& api = *api_;
    int prev_dev = -1;
    bool restore_dev = false;
    if (manage_cuda_device_) {
      restore_dev = (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != device_id_);
      if (restore_dev && cudaSetDevice(device_id_) != cudaSuccess) {
        if (out_all_unmapped) *out_all_unmapped = false;
        return 0;
      }
    }

    size_t freed = DrainPendingReleasesLocked(api);
    bool all_unmapped = pending_release_handles_.empty();
    for (size_t b = 0; b < num_banks_; ++b) {
      const size_t needed_bytes = bank_slot_bytes_[b] * static_cast<size_t>(new_slots);
      const size_t needed_pages = (needed_bytes + granularity_ - 1) / granularity_;
      auto& handles = bank_handles_[b];
      auto& accessible = bank_accessible_[b];
      auto& foreign = bank_foreign_[b];
      for (size_t p = needed_pages; p < handles.size(); ++p) {
        if (handles[p] != 0) {
          const CUdeviceptr page_va = va_base_ + bank_va_offsets_[b] + p * granularity_;
          const bool was_foreign = foreign[p] != 0;
          bool unmapped = false;
          if (!UnmapAndReleasePageLocked(api, page_va, handles[p], &unmapped, &foreign[p])) {
            if (unmapped) accessible[p] = 0;
            all_unmapped = false;
            continue;
          }
          accessible[p] = 0;
          if (!was_foreign) freed += granularity_;
        }
      }
    }
    active_slots_ = new_slots;
    if (out_all_unmapped) *out_all_unmapped = all_unmapped;
    if (restore_dev) static_cast<void>(cudaSetDevice(prev_dev));
    return freed;
  }

  // Maps physical pages up to `target_slots` (`<= max_slots_`). Returns the slot count fully backed across all banks.
  int32_t GrowToSlots(int32_t target_slots) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (va_base_ == 0) return 0;
    int prev_dev = -1;
    bool restore_dev = false;
    if (manage_cuda_device_) {
      restore_dev = (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != device_id_);
      if (restore_dev && cudaSetDevice(device_id_) != cudaSuccess) return active_slots_;
    }
    const int32_t res = GrowToSlotsLocked(target_slots);
    if (restore_dev) static_cast<void>(cudaSetDevice(prev_dev));
    return res;
  }

  void ReleaseAll() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (va_base_ == 0 && pending_release_handles_.empty()) return;
    int prev_dev = -1;
    bool restore_dev = false;
    if (manage_cuda_device_) {
      restore_dev = (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != device_id_);
      if (restore_dev) static_cast<void>(cudaSetDevice(device_id_));
    }
    ReleaseAllLocked();
    if (restore_dev) static_cast<void>(cudaSetDevice(prev_dev));
  }

  size_t PendingReleaseCount() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return pending_release_handles_.size();
  }

 private:
  // Ensures `pending_release_handles_` has capacity for at least one additional handle without reallocating on failure.
  bool ReserveRetrySlotLocked() noexcept {
    if (pending_release_handles_.capacity() > pending_release_handles_.size()) {
      return true;
    }
    try {
      pending_release_handles_.reserve(pending_release_handles_.size() + 1);
      return true;
    } catch (...) {
      return false;
    }
  }

  // Retries cuMemRelease for any handles whose prior cuMemUnmap succeeded (or whose setup failed) but cuMemRelease failed.
  size_t DrainPendingReleasesLocked(const CudaDriverVmmApi& api) noexcept {
    size_t freed = 0;
    size_t write = 0;
    for (size_t i = 0; i < pending_release_handles_.size(); ++i) {
      const CUmemGenericAllocationHandle h = pending_release_handles_[i];
      if (budget_account_) budget_account_->BeginFree(granularity_);
      const bool rel_ok = (api.mem_release(h) == CUDA_SUCCESS);
      if (budget_account_) budget_account_->FinishFree(granularity_, rel_ok);
      if (rel_ok) {
        if (mapped_bytes_ >= granularity_) mapped_bytes_ -= granularity_;
        freed += granularity_;
      } else {
        pending_release_handles_[write++] = h;
      }
    }
    pending_release_handles_.resize(write);
    return freed;
  }

  // Unified cleanup helper for releasing a physical handle (either an uncommitted handle from a failed map/access path
  // or an already-committed handle after unmap). If `cuMemRelease` fails, retains the handle in
  // `pending_release_handles_` and keeps the budget & `mapped_bytes_` charge active until a later release succeeds.
  bool ReleaseOrRetainHandleLocked(const CudaDriverVmmApi& api,
                                   CUmemGenericAllocationHandle h,
                                   SessionBudgetAccount::CombinedReservation* uncommitted_res) noexcept {
    if (h == 0) return true;
    if (uncommitted_res != nullptr) {
      if (api.mem_release(h) == CUDA_SUCCESS) {
        return true;
      }
      // Release failed on a newly created handle: commit the reservation and charge `mapped_bytes_` so budget
      // accounting stays truthful until DrainPendingReleasesLocked() frees the handle.
      if (uncommitted_res->Active()) uncommitted_res->Commit();
      mapped_bytes_ += granularity_;
      pending_release_handles_.push_back(h);
      return false;
    }
    if (budget_account_) budget_account_->BeginFree(granularity_);
    const bool rel_ok = (api.mem_release(h) == CUDA_SUCCESS);
    if (budget_account_) budget_account_->FinishFree(granularity_, rel_ok);
    if (!rel_ok) {
      pending_release_handles_.push_back(h);
      return false;
    }
    if (mapped_bytes_ >= granularity_) mapped_bytes_ -= granularity_;
    return true;
  }

  // Unmaps `page_va` and releases `handle`. Only counts physical reclamation (updates `mapped_bytes_` and returns
  // true) when BOTH `cuMemUnmap` and `cuMemRelease` succeed; if `cuMemUnmap` succeeds but `cuMemRelease` fails, the
  // handle is retained in `pending_release_handles_` for retry so VRAM reclamation is never overestimated.
  bool UnmapAndReleasePageLocked(const CudaDriverVmmApi& api,
                                 CUdeviceptr page_va,
                                 CUmemGenericAllocationHandle& handle,
                                 bool* out_unmapped = nullptr,
                                 uint8_t* foreign = nullptr) noexcept {
    if (out_unmapped) *out_unmapped = false;
    if (handle == 0) {
      if (out_unmapped) *out_unmapped = true;
      return true;
    }
    if (foreign != nullptr && *foreign != 0) {
      // Another buffer owns the page: unmap the alias only.
      if (api.mem_unmap(page_va, granularity_) != CUDA_SUCCESS) return false;
      if (out_unmapped) *out_unmapped = true;
      handle = 0;
      *foreign = 0;
      if (aliased_bytes_ >= granularity_) aliased_bytes_ -= granularity_;
      return true;
    }
    if (!ReserveRetrySlotLocked()) {
      return false;
    }
    if (api.mem_unmap(page_va, granularity_) != CUDA_SUCCESS) {
      // Page remains mapped; keep `handle` and `mapped_bytes_` intact so future growth does not re-map the VA
      // and future shrink/teardown can retry cleanup.
      return false;
    }
    if (out_unmapped) *out_unmapped = true;
    const CUmemGenericAllocationHandle h = handle;
    handle = 0;
    return ReleaseOrRetainHandleLocked(api, h, /*uncommitted_res=*/nullptr);
  }

  int32_t GrowToSlotsLocked(int32_t target_slots,
                            std::vector<CUmemGenericAllocationHandle>* donors = nullptr) noexcept {
    target_slots = std::clamp<int32_t>(target_slots, active_slots_, max_slots_);
    const auto& api = *api_;
    static_cast<void>(DrainPendingReleasesLocked(api));
    bool oom = false;
    for (size_t b = 0; b < num_banks_ && !oom; ++b) {
      const size_t needed_bytes = bank_slot_bytes_[b] * static_cast<size_t>(target_slots);
      const size_t needed_pages = std::min(bank_max_pages_[b], (needed_bytes + granularity_ - 1) / granularity_);
      auto& handles = bank_handles_[b];
      auto& accessible = bank_accessible_[b];
      for (size_t p = 0; p < needed_pages; ++p) {
        const CUdeviceptr page_va = va_base_ + bank_va_offsets_[b] + p * granularity_;
        if (handles[p] != 0) {
          if (accessible[p] != 0) continue;
          // Retry granting access on a previously mapped page whose access setup failed.
          if (api.mem_set_access(page_va, granularity_, &access_desc_, 1) != CUDA_SUCCESS) {
            oom = true;
            break;
          }
          accessible[p] = 1;
          continue;
        }
        if (donors != nullptr && !donors->empty()) {
          const CUmemGenericAllocationHandle d = donors->back();
          if (api.mem_map(page_va, granularity_, 0, d, 0) == CUDA_SUCCESS) {
            donors->pop_back();
            handles[p] = d;
            bank_foreign_[b][p] = 1;
            aliased_bytes_ += granularity_;
            if (api.mem_set_access(page_va, granularity_, &access_desc_, 1) != CUDA_SUCCESS) {
              accessible[p] = 0;
              oom = true;
              break;
            }
            accessible[p] = 1;
            continue;
          }
          // Not mappable here: fall back to a new page.
          donors->clear();
        }
        // Reserve retry storage BEFORE allocating the physical handle so cleanup can never lose a handle on OOM.
        if (!ReserveRetrySlotLocked()) {
          oom = true;
          break;
        }
        SessionBudgetAccount::CombinedReservation page_res;
        if (budget_account_) {
          try {
            page_res = budget_account_->Reserve(granularity_);
          } catch (...) {
            oom = true;
            break;
          }
        }
        CUmemGenericAllocationHandle h = 0;
        if (api.mem_create(&h, granularity_, &prop_, 0) != CUDA_SUCCESS || h == 0) {
          oom = true;
          break;
        }
        if (api.mem_map(page_va, granularity_, 0, h, 0) != CUDA_SUCCESS) {
          static_cast<void>(ReleaseOrRetainHandleLocked(api, h, &page_res));
          oom = true;
          break;
        }
        if (api.mem_set_access(page_va, granularity_, &access_desc_, 1) != CUDA_SUCCESS) {
          if (api.mem_unmap(page_va, granularity_) == CUDA_SUCCESS) {
            static_cast<void>(ReleaseOrRetainHandleLocked(api, h, &page_res));
          } else {
            // Unmap failed after map; retain handle and commit charge so VA/budget accounting remains truthful,
            // while keeping `accessible[p] == 0` so the page is excluded from usable capacity until access succeeds.
            if (page_res.Active()) page_res.Commit();
            handles[p] = h;
            accessible[p] = 0;
            mapped_bytes_ += granularity_;
          }
          oom = true;
          break;
        }
        if (page_res.Active()) page_res.Commit();
        handles[p] = h;
        accessible[p] = 1;
        mapped_bytes_ += granularity_;
      }
    }
    if (!oom) {
      active_slots_ = target_slots;
      return active_slots_;
    }
    // Compute highest slot count completely covered by accessible mapped pages across every bank, and trim above it.
    int32_t safe_slots = max_slots_;
    for (size_t b = 0; b < num_banks_; ++b) {
      if (bank_slot_bytes_[b] == 0) continue;
      size_t contiguous_pages = 0;
      while (contiguous_pages < bank_handles_[b].size() && bank_handles_[b][contiguous_pages] != 0 &&
             bank_accessible_[b][contiguous_pages] != 0) {
        ++contiguous_pages;
      }
      const size_t covered_bytes = contiguous_pages * granularity_;
      const int32_t covered_slots = static_cast<int32_t>(
          std::min<size_t>(static_cast<size_t>(max_slots_), covered_bytes / bank_slot_bytes_[b]));
      safe_slots = std::min(safe_slots, covered_slots);
    }
    safe_slots = std::max(safe_slots, active_slots_);
    for (size_t b = 0; b < num_banks_; ++b) {
      const size_t keep_pages = (bank_slot_bytes_[b] * static_cast<size_t>(safe_slots) + granularity_ - 1) / granularity_;
      for (size_t p = keep_pages; p < bank_handles_[b].size(); ++p) {
        if (bank_handles_[b][p] != 0) {
          const CUdeviceptr page_va = va_base_ + bank_va_offsets_[b] + p * granularity_;
          if (UnmapAndReleasePageLocked(api, page_va, bank_handles_[b][p], nullptr, &bank_foreign_[b][p])) {
            bank_accessible_[b][p] = 0;
          }
        }
      }
    }
    active_slots_ = safe_slots;
    return active_slots_;
  }

  void ReleaseAllLocked() noexcept {
    if (!api_) return;
    const auto& api = *api_;
    static_cast<void>(DrainPendingReleasesLocked(api));
    if (va_base_ == 0) return;
    bool any_still_mapped = false;
    for (size_t b = 0; b < num_banks_; ++b) {
      for (size_t p = 0; p < bank_handles_[b].size(); ++p) {
        if (bank_handles_[b][p] != 0) {
          const CUdeviceptr page_va = va_base_ + bank_va_offsets_[b] + p * granularity_;
          bool unmapped = false;
          if (!UnmapAndReleasePageLocked(api, page_va, bank_handles_[b][p], &unmapped, &bank_foreign_[b][p])) {
            if (!unmapped) {
              any_still_mapped = true;
            } else {
              bank_accessible_[b][p] = 0;
            }
          } else {
            bank_accessible_[b][p] = 0;
          }
        }
      }
      if (!any_still_mapped) {
        bank_handles_[b].clear();
        bank_accessible_[b].clear();
        bank_foreign_[b].clear();
      }
    }
    if (!any_still_mapped) {
      static_cast<void>(api.address_free(va_base_, total_va_bytes_));
      va_base_ = 0;
      total_va_bytes_ = 0;
      if (pending_release_handles_.empty()) {
        mapped_bytes_ = 0;
      }
    }
    active_slots_ = 0;
  }

  mutable std::mutex mu_;
  const CudaDriverVmmApi* api_{&CudaDriverVmmApi::Instance()};
  bool manage_cuda_device_{true};
  int device_id_{-1};
  size_t num_banks_{0};
  int32_t max_slots_{0};
  int32_t min_slots_{0};
  int32_t active_slots_{0};
  size_t granularity_{0};
  std::shared_ptr<SessionBudgetAccount> budget_account_;
  CUdeviceptr va_base_{0};
  size_t total_va_bytes_{0};
  size_t mapped_bytes_{0};
  CUmemAllocationProp prop_{};
  CUmemAccessDesc access_desc_{};
  std::array<size_t, kMaxBanks> bank_slot_bytes_{};
  std::array<size_t, kMaxBanks> bank_va_offsets_{};
  std::array<size_t, kMaxBanks> bank_max_pages_{};
  std::array<std::vector<CUmemGenericAllocationHandle>, kMaxBanks> bank_handles_{};
  std::array<std::vector<uint8_t>, kMaxBanks> bank_accessible_{};
  std::array<std::vector<uint8_t>, kMaxBanks> bank_foreign_{};  // page mapped from another buffer's handle
  size_t aliased_bytes_{0};
  std::vector<CUmemGenericAllocationHandle> pending_release_handles_;
};

}  // namespace onnxruntime::cuda
